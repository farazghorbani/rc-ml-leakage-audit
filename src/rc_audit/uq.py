"""Layer 4 uncertainty quantification calibration audit and strain-heteroscedastic CQR."""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from rc_audit.config import RANDOM_SEED
from rc_audit.metrics import monotonicity_violation_rate
from rc_audit.models import (
    DEFAULT_PRETEST_FEATURES,
    _darendeli_prior_from_df,
    build_model,
    prepare_feature_frame,
)
from rc_audit.physics import project_specimen_monotonicity

TargetType = Literal["g_gmax", "damping"]

STRAIN_BIN_ORDER: list[str] = [
    "overall",
    "<1e-3%",
    "1e-3 to 1e-2%",
    "1e-2 to 1e-1%",
    ">=1e-1%",
]


def assign_strain_bin(gamma_pct: np.ndarray) -> np.ndarray:
    """Assign cyclic shear strain (%) values to standardized Phase 2 diagnostic strata."""
    g = np.asarray(gamma_pct, dtype=float)
    labels = np.empty(len(g), dtype=object)
    labels[g < 1e-3] = "<1e-3%"
    labels[(g >= 1e-3) & (g < 1e-2)] = "1e-3 to 1e-2%"
    labels[(g >= 1e-2) & (g < 1e-1)] = "1e-2 to 1e-1%"
    labels[g >= 1e-1] = ">=1e-1%"
    return labels


def winkler_interval_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Compute pointwise Winkler / Interval Score (smaller is better)."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    width = hi - lo
    penalty_lo = (2.0 / alpha) * np.maximum(lo - y, 0.0)
    penalty_hi = (2.0 / alpha) * np.maximum(y - hi, 0.0)
    return width + penalty_lo + penalty_hi


def clip_interval_bounds(
    lower: np.ndarray,
    upper: np.ndarray,
    target_type: TargetType,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip prediction bounds to physical domain ([0, 1] for G/Gmax, >=0 for Damping)."""
    hi_cap = 1.0 if target_type == "g_gmax" else 100.0
    lo = np.clip(np.asarray(lower, dtype=float), 0.0, hi_cap)
    hi = np.clip(np.asarray(upper, dtype=float), 0.0, hi_cap)
    lo_safe = np.minimum(lo, hi)
    hi_safe = np.maximum(lo, hi)
    return lo_safe, hi_safe


def _finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute standard split-conformal finite-sample (1 - alpha) quantile."""
    s = np.asarray(scores, dtype=float)
    n = len(s)
    if n == 0:
        return 0.0
    q_level = min(1.0, float(math.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(s, q_level, method="higher"))


def generate_three_way_site_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    n_repeats: int = 5,
    cal_frac: float = 0.20,
    seed: int = RANDOM_SEED,
    group_col: str = "Site",
    specimen_col: str = "Specimen_ID",
) -> list[dict[str, Any]]:
    """Generate strict 3-way site-disjoint (proper-train / calibration / test) outer CV splits."""
    sites_arr = df[group_col].to_numpy()
    unique_sites = np.array(sorted(set(sites_arr)))
    if len(unique_sites) < max(3, n_splits):
        raise ValueError(
            f"Need at least max(3, n_splits={n_splits}) distinct sites; got {len(unique_sites)}"
        )

    splits: list[dict[str, Any]] = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        perm_sites = rng.permutation(unique_sites)
        site_folds = [list(chunk) for chunk in np.array_split(perm_sites, n_splits)]
        for fold_idx, test_site_list in enumerate(site_folds):
            test_sites = set(test_site_list)
            trainval_sites = np.array(
                [s for f_i, chunk in enumerate(site_folds) if f_i != fold_idx for s in chunk]
            )
            rng_cal = np.random.default_rng(seed + 1000 * rep + fold_idx)
            perm_tv = rng_cal.permutation(trainval_sites)
            n_cal = max(1, min(len(perm_tv) - 1, int(round(len(perm_tv) * cal_frac))))
            cal_sites = set(perm_tv[:n_cal])
            proper_train_sites = set(perm_tv[n_cal:])

            assert proper_train_sites.isdisjoint(cal_sites)
            assert proper_train_sites.isdisjoint(test_sites)
            assert cal_sites.isdisjoint(test_sites)
            assert proper_train_sites | cal_sites | test_sites == set(unique_sites)

            tr_idx = np.flatnonzero(np.isin(sites_arr, list(proper_train_sites)))
            ca_idx = np.flatnonzero(np.isin(sites_arr, list(cal_sites)))
            te_idx = np.flatnonzero(np.isin(sites_arr, list(test_sites)))

            if specimen_col in df.columns:
                sp_tr = set(df.iloc[tr_idx][specimen_col])
                sp_ca = set(df.iloc[ca_idx][specimen_col])
                sp_te = set(df.iloc[te_idx][specimen_col])
                assert sp_tr.isdisjoint(sp_ca)
                assert sp_tr.isdisjoint(sp_te)
                assert sp_ca.isdisjoint(sp_te)

            splits.append(
                {
                    "repeat": rep,
                    "fold": fold_idx,
                    "proper_train_idx": tr_idx,
                    "cal_idx": ca_idx,
                    "test_idx": te_idx,
                    "proper_train_sites": proper_train_sites,
                    "cal_sites": cal_sites,
                    "test_sites": test_sites,
                }
            )
    return splits


class ResidualMultiQuantileCQRModel:
    """CatBoost MultiQuantile learner on Darendeli residuals + Additive/Scaled CQR + isotonic bounds."""

    def __init__(
        self,
        target_type: TargetType,
        alpha: float = 0.05,
        feature_cols: list[str] | None = None,
        seed: int = RANDOM_SEED,
        iterations: int = 350,
        stabilize_floor: bool = True,
    ) -> None:
        self.target_type = target_type
        self.alpha = float(alpha)
        self.feature_cols = feature_cols or list(DEFAULT_PRETEST_FEATURES)
        self.seed = seed
        self.iterations = iterations
        self.stabilize_floor = stabilize_floor
        self.base_scale_floor = 1e-3 if target_type == "g_gmax" else 0.05
        self.scale_floor = self.base_scale_floor
        tau_lo = self.alpha / 2.0
        tau_hi = 1.0 - self.alpha / 2.0
        self.estimator = CatBoostRegressor(
            loss_function=f"MultiQuantile:alpha={tau_lo:.6f},{tau_hi:.6f}",
            iterations=iterations,
            learning_rate=0.05,
            depth=6,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        )
        self.s_cal_: float = 0.0
        self.q_add_: float = 0.0

    def fit_quantiles(self, train_df: pd.DataFrame, y_train: np.ndarray) -> "ResidualMultiQuantileCQRModel":
        X_tr = prepare_feature_frame(train_df, self.feature_cols).to_numpy(dtype=float)
        dar_tr = _darendeli_prior_from_df(train_df, self.target_type)
        res_tr = np.asarray(y_train, dtype=float) - dar_tr
        self.estimator.fit(X_tr, res_tr)
        if self.stabilize_floor:
            q_tr = np.asarray(self.estimator.predict(X_tr), dtype=float)
            tr_spread = np.maximum(np.maximum(q_tr[:, 0], q_tr[:, 1]) - np.minimum(q_tr[:, 0], q_tr[:, 1]), 0.0)
            self.scale_floor = max(self.base_scale_floor, float(np.quantile(tr_spread, 0.25)))
        return self

    def predict_raw_quantiles(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_num = prepare_feature_frame(df, self.feature_cols).to_numpy(dtype=float)
        dar = _darendeli_prior_from_df(df, self.target_type)
        q_hat = np.asarray(self.estimator.predict(X_num), dtype=float)
        q_lo = dar + q_hat[:, 0]
        q_hi = dar + q_hat[:, 1]
        lo = np.minimum(q_lo, q_hi)
        hi = np.maximum(q_lo, q_hi)
        scales = np.maximum(hi - lo, self.scale_floor)
        return lo, hi, scales

    def calibrate_scores(self, cal_df: pd.DataFrame, y_cal: np.ndarray) -> np.ndarray:
        lo_cal, hi_cal, scales_cal = self.predict_raw_quantiles(cal_df)
        y = np.asarray(y_cal, dtype=float)
        return np.maximum(lo_cal - y, y - hi_cal) / scales_cal

    def calibrate_additive_scores(self, cal_df: pd.DataFrame, y_cal: np.ndarray) -> np.ndarray:
        lo_cal, hi_cal, _ = self.predict_raw_quantiles(cal_df)
        y = np.asarray(y_cal, dtype=float)
        return np.maximum(lo_cal - y, y - hi_cal)

    def calibrate(self, cal_df: pd.DataFrame, y_cal: np.ndarray) -> float:
        scores = self.calibrate_scores(cal_df, y_cal)
        self.s_cal_ = _finite_sample_conformal_quantile(scores, self.alpha)
        return self.s_cal_

    def calibrate_additive(self, cal_df: pd.DataFrame, y_cal: np.ndarray) -> float:
        scores = self.calibrate_additive_scores(cal_df, y_cal)
        self.q_add_ = _finite_sample_conformal_quantile(scores, self.alpha)
        return self.q_add_

    def _project_and_clip(
        self, df: pd.DataFrame, lo_raw: np.ndarray, hi_raw: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        mid = 0.5 * (lo_raw + hi_raw)
        lo_safe = np.minimum(lo_raw, mid)
        hi_safe = np.maximum(hi_raw, mid)
        sid_col = "Specimen_ID" if "Specimen_ID" in df.columns else "curve_id"
        gamma_col = "Shear_Strain_pct" if "Shear_Strain_pct" in df.columns else "gamma_pct"
        sids = df[sid_col].to_numpy()
        gammas = df[gamma_col].to_numpy(dtype=float)

        lo_iso = project_specimen_monotonicity(sids, gammas, lo_safe, self.target_type)
        hi_iso = project_specimen_monotonicity(sids, gammas, hi_safe, self.target_type)
        return clip_interval_bounds(lo_iso, hi_iso, self.target_type)

    def predict_intervals(
        self,
        df: pd.DataFrame,
        s_factor: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_val = self.s_cal_ if s_factor is None else float(s_factor)
        s_eff = max(s_val, -0.45)
        lo_raw, hi_raw, scales = self.predict_raw_quantiles(df)
        lo_clip, hi_clip = self._project_and_clip(df, lo_raw - s_eff * scales, hi_raw + s_eff * scales)
        return lo_clip, hi_clip, scales

    def predict_additive_intervals(
        self,
        df: pd.DataFrame,
        q_factor: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        q_val = self.q_add_ if q_factor is None else float(q_factor)
        lo_raw, hi_raw, _ = self.predict_raw_quantiles(df)
        return self._project_and_clip(df, lo_raw - q_val, hi_raw + q_val)


def fit_predict_additive_cqr(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    cal_df: pd.DataFrame,
    y_cal: np.ndarray,
    test_df: pd.DataFrame,
    target_type: TargetType,
    alpha: float = 0.05,
    feature_cols: list[str] | None = None,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Darendeli-residual MultiQuantile Additive CQR (Romano et al., 2019) + isotonic projection."""
    cqr = ResidualMultiQuantileCQRModel(
        target_type=target_type,
        alpha=alpha,
        feature_cols=feature_cols,
        seed=seed,
    )
    cqr.fit_quantiles(train_df, y_train)
    cqr.calibrate_additive(cal_df, y_cal)
    return cqr.predict_additive_intervals(test_df)


def fit_predict_scaled_cqr(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    cal_df: pd.DataFrame,
    y_cal: np.ndarray,
    test_df: pd.DataFrame,
    target_type: TargetType,
    alpha: float = 0.05,
    feature_cols: list[str] | None = None,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Darendeli-residual MultiQuantile CQR on proper-train, scale-calibrate on cal, predict on test."""
    cqr = ResidualMultiQuantileCQRModel(
        target_type=target_type,
        alpha=alpha,
        feature_cols=feature_cols,
        seed=seed,
    )
    cqr.fit_quantiles(train_df, y_train)
    cqr.calibrate(cal_df, y_cal)
    return cqr.predict_intervals(test_df)


def _summarize_interval_predictions(
    pred_df: pd.DataFrame,
    target_col: str,
    target_type: TargetType,
    nominal_level: float,
    alpha: float,
    protocol: str,
) -> list[dict[str, Any]]:
    """Compute overall and strain-stratified UQ metrics including sharpness ratio & monotonicity."""
    y = pred_df["y_true"].to_numpy(dtype=float)
    lo = pred_df["lower"].to_numpy(dtype=float)
    hi = pred_df["upper"].to_numpy(dtype=float)
    gammas = pred_df["Shear_Strain_pct"].to_numpy(dtype=float)
    bins = assign_strain_bin(gammas)
    scores = winkler_interval_score(y, lo, hi, alpha=alpha)
    covered = (y >= lo) & (y <= hi)
    widths = hi - lo

    # Compute overall monotonicity violation rates per repeat-specimen key so OOF repeats remain unmixed
    if "repeat" in pred_df.columns:
        mono_sids = (
            pred_df["repeat"].astype(str) + "__" + pred_df["Specimen_ID"].astype(str)
        ).to_numpy()
    else:
        mono_sids = pred_df["Specimen_ID"].to_numpy()
    lo_mono = monotonicity_violation_rate(mono_sids, gammas, lo, target_type=target_type)
    hi_mono = monotonicity_violation_rate(mono_sids, gammas, hi, target_type=target_type)

    small_mask = bins == "<1e-3%"
    large_mask = bins == ">=1e-1%"
    mpiw_small = float(np.mean(widths[small_mask])) if np.any(small_mask) else float("nan")
    mpiw_large = float(np.mean(widths[large_mask])) if np.any(large_mask) else float("nan")
    sharpness_small_to_large = (
        mpiw_small / mpiw_large if mpiw_large > 1e-12 else float("nan")
    )
    sharpness_large_to_small = (
        mpiw_large / mpiw_small if mpiw_small > 1e-12 else float("nan")
    )

    rows: list[dict[str, Any]] = []
    for stratum in STRAIN_BIN_ORDER:
        mask = np.ones(len(pred_df), dtype=bool) if stratum == "overall" else (bins == stratum)
        if not np.any(mask):
            continue
        picp = float(np.mean(covered[mask]))
        mpiw = float(np.mean(widths[mask]))
        winkler = float(np.mean(scores[mask]))
        rows.append(
            {
                "target": target_col,
                "target_type": target_type,
                "nominal_level": nominal_level,
                "alpha": alpha,
                "protocol": protocol,
                "strain_bin": stratum,
                "n_eval_rows": int(mask.sum()),
                "picp": picp,
                "coverage_error": picp - nominal_level,
                "mpiw": mpiw,
                "winkler_score": winkler,
                "sharpness_ratio_small_to_large": (
                    sharpness_small_to_large if stratum == "overall" else float("nan")
                ),
                "sharpness_ratio_large_to_small": (
                    sharpness_large_to_small if stratum == "overall" else float("nan")
                ),
                "lower_mono_pair_violation_pct": lo_mono["pair_violation_pct"],
                "lower_mono_curve_violation_pct": lo_mono["curve_violation_pct"],
                "upper_mono_pair_violation_pct": hi_mono["pair_violation_pct"],
                "upper_mono_curve_violation_pct": hi_mono["curve_violation_pct"],
            }
        )
    return rows


def run_experiment_d_uq_audit(
    df: pd.DataFrame,
    backbone_name: str = "CatBoost-PhysRes-TotalIso",
    alphas: tuple[float, ...] = (0.05, 0.32),
    n_splits: int = 5,
    n_repeats: int = 5,
    cal_frac: float = 0.20,
    feature_cols: list[str] | None = None,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit Layer 4 UQ protocols across Repeated 5-Fold 3-way Site-Disjoint CV."""
    fcols = feature_cols or list(DEFAULT_PRETEST_FEATURES)
    targets: list[tuple[str, TargetType, pd.DataFrame]] = [
        ("G_Gmax", "g_gmax", df.reset_index(drop=True)),
        ("Damping_Ratio_pct", "damping", df[df["D_is_measured"]].reset_index(drop=True)),
    ]

    summary_rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []

    for target_col, target_type, sub_df in targets:
        y_all = sub_df[target_col].to_numpy(dtype=float)
        sids_all = sub_df["Specimen_ID"].to_numpy()
        gammas_all = sub_df["Shear_Strain_pct"].to_numpy(dtype=float)
        splits = generate_three_way_site_splits(
            sub_df, n_splits=n_splits, n_repeats=n_repeats, cal_frac=cal_frac, seed=seed
        )

        # Step A: Compute point predictions once per fold for both trainval->test (Leaked OOF)
        # and proper_train->(cal, test) (Site-Disjoint Split Conformal & Laplacian)
        t0 = time.perf_counter()
        point_cache: list[dict[str, Any]] = []
        for sp in splits:
            fold_seed = seed + 100 * sp["repeat"] + sp["fold"]
            tv_idx = np.sort(np.concatenate([sp["proper_train_idx"], sp["cal_idx"]]))
            m_tv = build_model(backbone_name, target_type=target_type, feature_cols=fcols, seed=fold_seed)
            m_tv.fit(sub_df.iloc[tv_idx], y_all[tv_idx])
            yhat_te_tv = m_tv.predict(
                sub_df.iloc[sp["test_idx"]],
                specimen_ids=sids_all[sp["test_idx"]],
                gamma_pct=gammas_all[sp["test_idx"]],
            )

            m_pr = build_model(backbone_name, target_type=target_type, feature_cols=fcols, seed=fold_seed)
            m_pr.fit(sub_df.iloc[sp["proper_train_idx"]], y_all[sp["proper_train_idx"]])
            yhat_cal = m_pr.predict(
                sub_df.iloc[sp["cal_idx"]],
                specimen_ids=sids_all[sp["cal_idx"]],
                gamma_pct=gammas_all[sp["cal_idx"]],
            )
            yhat_te_pr = m_pr.predict(
                sub_df.iloc[sp["test_idx"]],
                specimen_ids=sids_all[sp["test_idx"]],
                gamma_pct=gammas_all[sp["test_idx"]],
            )
            point_cache.append(
                {
                    **sp,
                    "yhat_te_tv": yhat_te_tv,
                    "yhat_cal": yhat_cal,
                    "yhat_te_pr": yhat_te_pr,
                }
            )
        if verbose:
            print(
                f"  [ExpD:{target_col}] Point backbones ({len(splits)} folds) ready in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        # Group outer folds by repeat for Pooled-OOF calibration
        by_repeat: dict[int, list[dict[str, Any]]] = {}
        for item in point_cache:
            by_repeat.setdefault(item["repeat"], []).append(item)

        for alpha in alphas:
            nominal_level = 1.0 - alpha
            nominal_pct = round(nominal_level * 100)

            # 1. Leaked Pooled-OOF Fixed Conformal (calibrates q on all pooled OOF residuals including test)
            leaked_chunks: list[pd.DataFrame] = []
            for rep, rep_items in sorted(by_repeat.items()):
                te_idx_rep = np.concatenate([it["test_idx"] for it in rep_items])
                yhat_rep = np.concatenate([it["yhat_te_tv"] for it in rep_items])
                abs_res_rep = np.abs(y_all[te_idx_rep] - yhat_rep)
                # Calibration leakage: test residuals sit inside the pooled calibration vector
                q_leaked = _finite_sample_conformal_quantile(abs_res_rep, alpha)
                lo_l, hi_l = clip_interval_bounds(
                    yhat_rep - q_leaked, yhat_rep + q_leaked, target_type
                )
                chunk = sub_df.iloc[te_idx_rep][
                    ["Specimen_ID", "Site", "Shear_Strain_pct"]
                ].copy()
                chunk["repeat"] = rep
                chunk["fold"] = np.concatenate(
                    [np.full(len(it["test_idx"]), it["fold"]) for it in rep_items]
                )
                chunk["y_true"] = y_all[te_idx_rep]
                chunk["y_pred"] = yhat_rep
                chunk["lower"] = lo_l
                chunk["upper"] = hi_l
                chunk["protocol"] = "Leaked Pooled-OOF Fixed Conformal"
                chunk["nominal_level"] = nominal_level
                chunk["target"] = target_col
                leaked_chunks.append(chunk)
            leaked_df = pd.concat(leaked_chunks, ignore_index=True)
            summary_rows.extend(
                _summarize_interval_predictions(
                    leaked_df, target_col, target_type, nominal_level, alpha,
                    protocol="Leaked Pooled-OOF Fixed Conformal",
                )
            )
            pred_frames.append(leaked_df)

            # 2. Site-Disjoint Fixed / Homoscedastic Conformal (+ Laplacian Fixed Band)
            fixed_chunks: list[pd.DataFrame] = []
            lap_chunks: list[pd.DataFrame] = []
            asym_chunks: list[pd.DataFrame] = []
            for it in point_cache:
                te_idx = it["test_idx"]
                y_cal = y_all[it["cal_idx"]]
                signed_res_cal = y_cal - it["yhat_cal"]
                abs_res_cal = np.abs(signed_res_cal)

                q_fixed = _finite_sample_conformal_quantile(abs_res_cal, alpha)
                lo_f, hi_f = clip_interval_bounds(
                    it["yhat_te_pr"] - q_fixed, it["yhat_te_pr"] + q_fixed, target_type
                )
                c_fix = sub_df.iloc[te_idx][["Specimen_ID", "Site", "Shear_Strain_pct"]].copy()
                c_fix["repeat"] = it["repeat"]
                c_fix["fold"] = it["fold"]
                c_fix["y_true"] = y_all[te_idx]
                c_fix["y_pred"] = it["yhat_te_pr"]
                c_fix["lower"] = lo_f
                c_fix["upper"] = hi_f
                c_fix["protocol"] = "Site-Disjoint Fixed / Homoscedastic Conformal"
                c_fix["nominal_level"] = nominal_level
                c_fix["target"] = target_col
                fixed_chunks.append(c_fix)

                # Symmetric Laplacian band: P(|X| <= q) = 1 - exp(-q / b_mle) => q = -b_mle * ln(alpha)
                b_mle = max(float(np.mean(abs_res_cal)), 1e-8)
                q_lap = -b_mle * math.log(alpha)
                lo_lap, hi_lap = clip_interval_bounds(
                    it["yhat_te_pr"] - q_lap, it["yhat_te_pr"] + q_lap, target_type
                )
                c_lap = c_fix.copy()
                c_lap["lower"] = lo_lap
                c_lap["upper"] = hi_lap
                c_lap["protocol"] = "Site-Disjoint Laplacian Constant Band"
                lap_chunks.append(c_lap)

                # Asymmetric Empirical Signed Quantile Band (direct Borderon SDEE 2026 -0.056/+0.037 analogue)
                d_lo = float(np.quantile(signed_res_cal, alpha / 2.0))
                d_hi = float(np.quantile(signed_res_cal, 1.0 - alpha / 2.0))
                lo_as, hi_as = clip_interval_bounds(
                    it["yhat_te_pr"] + d_lo, it["yhat_te_pr"] + d_hi, target_type
                )
                c_asym = c_fix.copy()
                c_asym["lower"] = lo_as
                c_asym["upper"] = hi_as
                c_asym["protocol"] = "Site-Disjoint Asymmetric Signed Band"
                asym_chunks.append(c_asym)

            fixed_df = pd.concat(fixed_chunks, ignore_index=True)
            lap_df = pd.concat(lap_chunks, ignore_index=True)
            asym_df = pd.concat(asym_chunks, ignore_index=True)
            summary_rows.extend(
                _summarize_interval_predictions(
                    fixed_df, target_col, target_type, nominal_level, alpha,
                    protocol="Site-Disjoint Fixed / Homoscedastic Conformal",
                )
            )
            summary_rows.extend(
                _summarize_interval_predictions(
                    lap_df, target_col, target_type, nominal_level, alpha,
                    protocol="Site-Disjoint Laplacian Constant Band",
                )
            )
            summary_rows.extend(
                _summarize_interval_predictions(
                    asym_df, target_col, target_type, nominal_level, alpha,
                    protocol="Site-Disjoint Asymmetric Signed Band",
                )
            )
            pred_frames.extend([fixed_df, lap_df, asym_df])

            # 3. Site-Disjoint Additive CQR (Romano et al., 2019) & Stabilized Scaled CQR
            t1 = time.perf_counter()
            add_chunks: list[pd.DataFrame] = []
            cqr_chunks: list[pd.DataFrame] = []
            for it in point_cache:
                fold_seed = seed + 100 * it["repeat"] + it["fold"]
                tr_df = sub_df.iloc[it["proper_train_idx"]]
                ca_df = sub_df.iloc[it["cal_idx"]]
                te_df = sub_df.iloc[it["test_idx"]]

                cqr_m = ResidualMultiQuantileCQRModel(
                    target_type=target_type,
                    alpha=alpha,
                    feature_cols=fcols,
                    seed=fold_seed,
                    stabilize_floor=True,
                )
                cqr_m.fit_quantiles(tr_df, y_all[it["proper_train_idx"]])
                cqr_m.calibrate(ca_df, y_all[it["cal_idx"]])
                cqr_m.calibrate_additive(ca_df, y_all[it["cal_idx"]])

                lo_add, hi_add = cqr_m.predict_additive_intervals(te_df)
                lo_cqr, hi_cqr, _ = cqr_m.predict_intervals(te_df)

                c_add = te_df[["Specimen_ID", "Site", "Shear_Strain_pct"]].copy()
                c_add["repeat"] = it["repeat"]
                c_add["fold"] = it["fold"]
                c_add["y_true"] = y_all[it["test_idx"]]
                c_add["y_pred"] = it["yhat_te_pr"]
                c_add["lower"] = lo_add
                c_add["upper"] = hi_add
                c_add["protocol"] = "Site-Disjoint Additive CQR"
                c_add["nominal_level"] = nominal_level
                c_add["target"] = target_col
                add_chunks.append(c_add)

                c_cqr = c_add.copy()
                c_cqr["lower"] = lo_cqr
                c_cqr["upper"] = hi_cqr
                c_cqr["protocol"] = "Site-Disjoint Scaled CQR"
                cqr_chunks.append(c_cqr)

            add_df = pd.concat(add_chunks, ignore_index=True)
            cqr_df = pd.concat(cqr_chunks, ignore_index=True)
            # Enforce strict zero monotonicity violations on both Additive & Scaled CQR bounds
            add_rows = _summarize_interval_predictions(
                add_df, target_col, target_type, nominal_level, alpha,
                protocol="Site-Disjoint Additive CQR",
            )
            cqr_rows = _summarize_interval_predictions(
                cqr_df, target_col, target_type, nominal_level, alpha,
                protocol="Site-Disjoint Scaled CQR",
            )
            assert add_rows[0]["lower_mono_pair_violation_pct"] == 0.0
            assert add_rows[0]["upper_mono_pair_violation_pct"] == 0.0
            assert cqr_rows[0]["lower_mono_pair_violation_pct"] == 0.0
            assert cqr_rows[0]["upper_mono_pair_violation_pct"] == 0.0
            summary_rows.extend(add_rows)
            summary_rows.extend(cqr_rows)
            pred_frames.extend([add_df, cqr_df])

            if verbose:
                ov_fix = [r for r in summary_rows if r["target"] == target_col and r["alpha"] == alpha and r["strain_bin"] == "overall"]
                print(
                    f"  [ExpD:{target_col}@{nominal_pct}%] CQR completed in {time.perf_counter()-t1:.1f}s | "
                    + " | ".join(
                        f"{r['protocol'].split()[0]}:{r['protocol'].split()[1]} PICP={r['picp']:.3f} MPIW={r['mpiw']:.4f} Win={r['winkler_score']:.4f}"
                        for r in ov_fix
                    ),
                    flush=True,
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_df["backbone"] = backbone_name
    preds_all_df = pd.concat(pred_frames, ignore_index=True)
    return summary_df, preds_all_df
