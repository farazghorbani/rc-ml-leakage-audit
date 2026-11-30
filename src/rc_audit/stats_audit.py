"""Experiment F: Non-parametric site-cluster bootstrap CIs, Wilcoxon tests, and rank-reversal permutation inference."""

from __future__ import annotations

import pathlib
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, wilcoxon

from rc_audit.config import RANDOM_SEED, RESULTS_DIR
from rc_audit.data_loaders import load_ciancimino, load_facciorusso
from rc_audit.external_eval import (
    COMMON_FEATURES_NO_OCR,
    EXTERNAL_BENCHMARK_MODELS,
    _filter_valid_target_rows,
    _fit_frozen_suite,
    harmonize_external_dataframe,
)
from rc_audit.models import build_model
from rc_audit.physics import project_specimen_monotonicity
from rc_audit.uq import (
    ResidualMultiQuantileCQRModel,
    _finite_sample_conformal_quantile,
    clip_interval_bounds,
    winkler_interval_score,
)

PHASE3_DIR: pathlib.Path = RESULTS_DIR / "phase3"


def holm_bonferroni(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Apply exact step-down Holm-Bonferroni family-wise error correction."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for i, idx in enumerate(order):
        val = (m - i) * p[idx]
        running_max = max(running_max, val)
        adjusted_sorted[i] = min(running_max, 1.0)
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted


def _bca_interval(
    point_est: float,
    boot_vals: np.ndarray,
    jack_vals: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute bias-corrected and accelerated (BCa) bootstrap confidence interval."""
    valid_b = boot_vals[np.isfinite(boot_vals)]
    valid_j = jack_vals[np.isfinite(jack_vals)]
    if len(valid_b) < 20:
        return float("nan"), float("nan")
    lo_pct = float(np.quantile(valid_b, alpha / 2.0))
    hi_pct = float(np.quantile(valid_b, 1.0 - alpha / 2.0))
    if not np.isfinite(point_est) or len(valid_j) < 3:
        return lo_pct, hi_pct

    n_b = len(valid_b)
    prop_less = float(np.mean(valid_b < point_est))
    prop_less = float(np.clip(prop_less, 1.0 / (2.0 * n_b), 1.0 - 1.0 / (2.0 * n_b)))
    z0 = float(norm.ppf(prop_less))

    theta_dot = float(np.mean(valid_j))
    diff = theta_dot - valid_j
    denom = float(np.sum(diff**2)) ** 1.5
    acc = float(np.sum(diff**3) / (6.0 * denom)) if denom > 1e-18 else 0.0

    z_lo = float(norm.ppf(alpha / 2.0))
    z_hi = float(norm.ppf(1.0 - alpha / 2.0))

    def _adj_q(z_a: float) -> float:
        d = 1.0 - acc * (z0 + z_a)
        if abs(d) < 1e-12:
            return float(norm.cdf(z_a))
        return float(np.clip(norm.cdf(z0 + (z0 + z_a) / d), 1.0 / (2.0 * n_b), 1.0 - 1.0 / (2.0 * n_b)))

    q_lo = _adj_q(z_lo)
    q_hi = _adj_q(z_hi)
    if q_lo > q_hi:
        q_lo, q_hi = q_hi, q_lo
    return float(np.quantile(valid_b, q_lo)), float(np.quantile(valid_b, q_hi))


def cluster_bootstrap_regression(
    clusters: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    boot_weights: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute vectorized cluster-bootstrap (percentile & BCa) CIs for R^2, MAE, and RMSE."""
    c_arr = np.asarray(clusters)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    abs_err = np.abs(err)
    sq_err = err**2

    _, inv = np.unique(c_arr, return_inverse=True)
    n_clusters = int(inv.max() + 1)
    n_c = np.bincount(inv, minlength=n_clusters).astype(float)
    sum_y_c = np.bincount(inv, weights=yt, minlength=n_clusters)
    sum_y2_c = np.bincount(inv, weights=yt**2, minlength=n_clusters)
    sum_ae_c = np.bincount(inv, weights=abs_err, minlength=n_clusters)
    sum_se_c = np.bincount(inv, weights=sq_err, minlength=n_clusters)

    def _metrics_from_weights(W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_b = W @ n_c
        sy = W @ sum_y_c
        sy2 = W @ sum_y2_c
        sae = W @ sum_ae_c
        sse = W @ sum_se_c
        ss_tot = sy2 - (sy**2) / np.maximum(n_b, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.where(ss_tot > 1e-12, 1.0 - sse / ss_tot, np.nan)
            mae = sae / np.maximum(n_b, 1.0)
            rmse = np.sqrt(sse / np.maximum(n_b, 1.0))
        return r2, mae, rmse

    W_pt = np.ones((1, n_clusters), dtype=float)
    r2_pt, mae_pt, rmse_pt = [float(v[0]) for v in _metrics_from_weights(W_pt)]
    r2_b, mae_b, rmse_b = _metrics_from_weights(boot_weights)
    W_jack = 1.0 - np.eye(n_clusters, dtype=float)
    r2_j, mae_j, rmse_j = _metrics_from_weights(W_jack)

    out: dict[str, dict[str, float]] = {}
    for m_name, pt, bv, jv in [
        ("r2", r2_pt, r2_b, r2_j),
        ("mae", mae_pt, mae_b, mae_j),
        ("rmse", rmse_pt, rmse_b, rmse_j),
    ]:
        lo_bca, hi_bca = _bca_interval(pt, bv, jv)
        out[m_name] = {
            "point_estimate": pt,
            "boot_mean": float(np.nanmean(bv)),
            "boot_se": float(np.nanstd(bv, ddof=1)),
            "ci_low_pct": float(np.nanquantile(bv, 0.025)),
            "ci_high_pct": float(np.nanquantile(bv, 0.975)),
            "ci_low_bca": lo_bca,
            "ci_high_bca": hi_bca,
        }
    return out


def cluster_bootstrap_uq(
    clusters: np.ndarray,
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
    boot_weights: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute vectorized cluster-bootstrap CIs for Winkler score, PICP, and MPIW."""
    c_arr = np.asarray(clusters)
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)

    winkler_rows = winkler_interval_score(yt, lo, hi, alpha=alpha)
    cov_rows = ((yt >= lo) & (yt <= hi)).astype(float)
    width_rows = hi - lo

    _, inv = np.unique(c_arr, return_inverse=True)
    n_clusters = int(inv.max() + 1)
    n_c = np.bincount(inv, minlength=n_clusters).astype(float)
    sw_c = np.bincount(inv, weights=winkler_rows, minlength=n_clusters)
    sc_c = np.bincount(inv, weights=cov_rows, minlength=n_clusters)
    sm_c = np.bincount(inv, weights=width_rows, minlength=n_clusters)

    def _metrics_from_weights(W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_b = np.maximum(W @ n_c, 1.0)
        return (W @ sw_c) / n_b, (W @ sc_c) / n_b, (W @ sm_c) / n_b

    W_pt = np.ones((1, n_clusters), dtype=float)
    w_pt, p_pt, m_pt = [float(v[0]) for v in _metrics_from_weights(W_pt)]
    w_b, p_b, m_b = _metrics_from_weights(boot_weights)
    W_jack = 1.0 - np.eye(n_clusters, dtype=float)
    w_j, p_j, m_j = _metrics_from_weights(W_jack)

    out: dict[str, dict[str, float]] = {}
    for m_name, pt, bv, jv in [
        ("winkler_score", w_pt, w_b, w_j),
        ("picp", p_pt, p_b, p_j),
        ("mpiw", m_pt, m_b, m_j),
    ]:
        lo_bca, hi_bca = _bca_interval(pt, bv, jv)
        out[m_name] = {
            "point_estimate": pt,
            "boot_mean": float(np.nanmean(bv)),
            "boot_se": float(np.nanstd(bv, ddof=1)),
            "ci_low_pct": float(np.nanquantile(bv, 0.025)),
            "ci_high_pct": float(np.nanquantile(bv, 0.975)),
            "ci_low_bca": lo_bca,
            "ci_high_bca": hi_bca,
        }
    return out


def make_cluster_boot_weights(
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, int]:
    """Generate deterministic multinomial cluster-resampling weight matrix (n_boot x n_clusters)."""
    unique_c = np.unique(np.asarray(clusters))
    n_clusters = len(unique_c)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    weights = np.zeros((n_boot, n_clusters), dtype=float)
    for b in range(n_boot):
        weights[b] = np.bincount(draws[b], minlength=n_clusters)
    return weights, n_clusters


def paired_wilcoxon_cluster_test(
    clusters: np.ndarray,
    loss_a: np.ndarray,
    loss_b: np.ndarray,
) -> dict[str, Any]:
    """Run paired two-sided Wilcoxon signed-rank test on cluster-mean losses (A vs B)."""
    df_tmp = pd.DataFrame(
        {"cluster": clusters, "loss_a": np.asarray(loss_a, dtype=float), "loss_b": np.asarray(loss_b, dtype=float)}
    )
    agg = df_tmp.groupby("cluster", sort=True)[["loss_a", "loss_b"]].mean()
    va = agg["loss_a"].to_numpy(dtype=float)
    vb = agg["loss_b"].to_numpy(dtype=float)
    diff = va - vb
    nz_mask = np.abs(diff) > 1e-12
    n_pairs = len(diff)
    n_nonzero = int(np.sum(nz_mask))

    if n_nonzero == 0:
        return {
            "n_pairs": n_pairs,
            "n_nonzero": 0,
            "mean_a": float(np.mean(va)),
            "mean_b": float(np.mean(vb)),
            "mean_diff_a_minus_b": 0.0,
            "median_diff_a_minus_b": 0.0,
            "wilcoxon_stat": 0.0,
            "p_value": 1.0,
            "rank_biserial_r": 0.0,
        }

    res = wilcoxon(va, vb, zero_method="wilcox", alternative="two-sided")
    d_nz = diff[nz_mask]
    ranks = pd.Series(np.abs(d_nz)).rank(method="average").to_numpy(dtype=float)
    w_pos = float(np.sum(ranks[d_nz > 0]))
    w_neg = float(np.sum(ranks[d_nz < 0]))
    r_rb = (w_pos - w_neg) / (w_pos + w_neg) if (w_pos + w_neg) > 0 else 0.0

    return {
        "n_pairs": n_pairs,
        "n_nonzero": n_nonzero,
        "mean_a": float(np.mean(va)),
        "mean_b": float(np.mean(vb)),
        "mean_diff_a_minus_b": float(np.mean(diff)),
        "median_diff_a_minus_b": float(np.median(diff)),
        "wilcoxon_stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "rank_biserial_r": float(r_rb),
    }


def _reconstruct_polito_rc_predictions(
    alphas: tuple[float, ...] = (0.05, 0.32),
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Recompute deterministic frozen PoliTO RC point and UQ row predictions (never modifies Phase 2 CSVs)."""
    fac_raw = load_facciorusso(include_xlsx_metadata=True)
    cian_pts, _ = load_ciancimino()
    fac_no_ocr, fac_medians = harmonize_external_dataframe(
        fac_raw, "facciorusso", ocr_mode="default_1", freq_mode="default_1hz"
    )
    cian_fg_raw = cian_pts[cian_pts["is_fine_grained"]].copy()
    cian_no_ocr, _ = harmonize_external_dataframe(
        cian_fg_raw, "ciancimino", ocr_mode="default_1", freq_mode="default_1hz", fit_medians=fac_medians
    )

    point_frames: dict[str, pd.DataFrame] = {}
    uq_frames: list[pd.DataFrame] = []

    for target_col, target_type in [("G_Gmax", "g_gmax"), ("Damping_Ratio_pct", "damping")]:
        src_df = _filter_valid_target_rows(
            fac_no_ocr, target_col, require_measured_flag=(target_type == "damping")
        )
        ext_df = _filter_valid_target_rows(cian_no_ocr, target_col)
        rc_df = ext_df[ext_df["test_type"] == "RC"].reset_index(drop=True)
        y_src = src_df[target_col].to_numpy(dtype=float)
        y_rc = rc_df[target_col].to_numpy(dtype=float)
        sids_rc = rc_df["Specimen_ID"].to_numpy()
        gammas_rc = rc_df["Shear_Strain_pct"].to_numpy(dtype=float)

        fitted = _fit_frozen_suite(
            src_df, target_col, target_type, COMMON_FEATURES_NO_OCR, EXTERNAL_BENCHMARK_MODELS, seed=seed
        )
        pt_frame = rc_df[["Specimen_ID", "Shear_Strain_pct"]].copy()
        pt_frame["y_true"] = y_rc
        for m_name, model in fitted.items():
            pt_frame[f"pred__{m_name}"] = model.predict(rc_df, specimen_ids=sids_rc, gamma_pct=gammas_rc)
        point_frames[target_col] = pt_frame

        # Replicate 5 balanced site folds strictly on Facciorusso for frozen PoliTO UQ
        sites_arr = src_df["Site"].to_numpy()
        unique_sites = np.array(sorted(set(sites_arr)))
        rng = np.random.default_rng(seed)
        site_folds = [set(chunk) for chunk in np.array_split(rng.permutation(unique_sites), 5)]
        splits = [
            (
                np.flatnonzero(~np.isin(sites_arr, list(sf))),
                np.flatnonzero(np.isin(sites_arr, list(sf))),
            )
            for sf in site_folds
        ]
        oof_abs_res_list: list[np.ndarray] = []
        for f_i, (tr_idx, val_idx) in enumerate(splits):
            m = build_model(
                "CatBoost-PhysRes-TotalIso",
                target_type=target_type,
                feature_cols=COMMON_FEATURES_NO_OCR,
                seed=seed + f_i,
            )
            m.fit(src_df.iloc[tr_idx], y_src[tr_idx])
            oof_abs_res_list.append(np.abs(y_src[val_idx] - m.predict(src_df.iloc[val_idx])))
        oof_abs_res = np.concatenate(oof_abs_res_list)
        yhat_rc_pt = pt_frame["pred__CatBoost-PhysRes-TotalIso"].to_numpy(dtype=float)

        for alpha in alphas:
            nominal_level = 1.0 - alpha
            q_fixed = _finite_sample_conformal_quantile(oof_abs_res, alpha)
            lo_f, hi_f = clip_interval_bounds(yhat_rc_pt - q_fixed, yhat_rc_pt + q_fixed, target_type)
            f_df = rc_df[["Specimen_ID", "Shear_Strain_pct"]].copy()
            f_df["target"] = target_col
            f_df["target_type"] = target_type
            f_df["nominal_level"] = nominal_level
            f_df["alpha"] = alpha
            f_df["protocol"] = "Frozen Site-Disjoint Fixed Conformal"
            f_df["y_true"] = y_rc
            f_df["y_pred"] = yhat_rc_pt
            f_df["lower"] = lo_f
            f_df["upper"] = hi_f
            uq_frames.append(f_df)

            fold_cqr_models: list[ResidualMultiQuantileCQRModel] = []
            oof_scaled_scores: list[np.ndarray] = []
            oof_add_scores: list[np.ndarray] = []
            for f_i, (tr_idx, val_idx) in enumerate(splits):
                cqr_m = ResidualMultiQuantileCQRModel(
                    target_type=target_type,
                    alpha=alpha,
                    feature_cols=COMMON_FEATURES_NO_OCR,
                    seed=seed + f_i,
                    stabilize_floor=True,
                )
                cqr_m.fit_quantiles(src_df.iloc[tr_idx], y_src[tr_idx])
                oof_scaled_scores.append(cqr_m.calibrate_scores(src_df.iloc[val_idx], y_src[val_idx]))
                oof_add_scores.append(cqr_m.calibrate_additive_scores(src_df.iloc[val_idx], y_src[val_idx]))
                fold_cqr_models.append(cqr_m)

            s_cal = max(_finite_sample_conformal_quantile(np.concatenate(oof_scaled_scores), alpha), -0.45)
            q_add = _finite_sample_conformal_quantile(np.concatenate(oof_add_scores), alpha)
            lo_sc_sum = np.zeros(len(rc_df), dtype=float)
            hi_sc_sum = np.zeros(len(rc_df), dtype=float)
            lo_ad_sum = np.zeros(len(rc_df), dtype=float)
            hi_ad_sum = np.zeros(len(rc_df), dtype=float)
            for cqr_m in fold_cqr_models:
                lo_r, hi_r, sc_r = cqr_m.predict_raw_quantiles(rc_df)
                mid_r = 0.5 * (lo_r + hi_r)
                lo_sc_sum += lo_r - s_cal * sc_r
                hi_sc_sum += hi_r + s_cal * sc_r
                lo_ad_sum += np.minimum(lo_r - q_add, mid_r)
                hi_ad_sum += np.maximum(hi_r + q_add, mid_r)

            for proto_name, lo_avg, hi_avg in [
                ("Frozen Site-Disjoint Additive CQR", lo_ad_sum / len(fold_cqr_models), hi_ad_sum / len(fold_cqr_models)),
                ("Frozen Site-Disjoint Scaled CQR", lo_sc_sum / len(fold_cqr_models), hi_sc_sum / len(fold_cqr_models)),
            ]:
                lo_iso = project_specimen_monotonicity(sids_rc, gammas_rc, lo_avg, target_type)
                hi_iso = project_specimen_monotonicity(sids_rc, gammas_rc, hi_avg, target_type)
                lo_c, hi_c = clip_interval_bounds(lo_iso, hi_iso, target_type)
                c_df = rc_df[["Specimen_ID", "Shear_Strain_pct"]].copy()
                c_df["target"] = target_col
                c_df["target_type"] = target_type
                c_df["nominal_level"] = nominal_level
                c_df["alpha"] = alpha
                c_df["protocol"] = proto_name
                c_df["y_true"] = y_rc
                c_df["y_pred"] = yhat_rc_pt
                c_df["lower"] = lo_c
                c_df["upper"] = hi_c
                uq_frames.append(c_df)

    return point_frames, pd.concat(uq_frames, ignore_index=True)


def run_experiment_f_statistical_audit(
    n_boot: int = 2000,
    n_perm: int = 20000,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Experiment F: 2,000 site-cluster bootstrap CIs, Wilcoxon+Holm tests, and Spearman rank tests."""
    oof_dir = RESULTS_DIR / "oof_predictions"
    ci_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    ml_11_models = [
        "GPR",
        "ExtraTrees",
        "BaggedTrees",
        "LightGBM",
        "XGBoost",
        "CatBoost",
        "LightGBM-PhysRes",
        "XGBoost-PhysRes",
        "ExtraTrees-PhysRes",
        "CatBoost-PhysRes",
        "Physics-Constrained Ensemble",
    ]
    focus_models = [
        "Exact Darendeli (2001)",
        "GPR",
        "ExtraTrees",
        "BaggedTrees",
        "LightGBM",
        "XGBoost",
        "CatBoost",
        "CatBoost-PhysRes",
        "ExtraTrees-PhysRes",
        "LightGBM-PhysRes",
        "XGBoost-PhysRes",
        "Physics-Constrained Ensemble",
        "CatBoost-PhysRes-TotalIso",
        "ExtraTrees-PhysRes-TotalIso",
        "LightGBM-PhysRes-TotalIso",
        "XGBoost-PhysRes-TotalIso",
        "Ensemble-PhysRes-TotalIso",
    ]

    # 1. Load Facciorusso Rung 0 & Rung 2 (+ Exp A2 TotalIso Rung 2)
    fac_oof: dict[tuple[str, str], pd.DataFrame] = {}
    for t_col in ("G_Gmax", "Damping_Ratio_pct"):
        r0 = pd.read_csv(oof_dir / f"oof_{t_col}_rung0_row_random.csv")
        r2 = pd.read_csv(oof_dir / f"oof_{t_col}_rung2_site_loso.csv")
        a2 = pd.read_csv(oof_dir / f"oof_a2_{t_col}_rung2_site_loso.csv")
        assert np.array_equal(r2["Specimen_ID"].to_numpy(), a2["Specimen_ID"].to_numpy())
        for c in a2.columns:
            if c.startswith("pred__") and c not in r2.columns:
                r2[c] = a2[c].to_numpy()
        fac_oof[(t_col, "rung0_row_random")] = r0
        fac_oof[(t_col, "rung2_site_loso")] = r2

        # Site-cluster bootstrap CIs on Facciorusso R0 and R2 (N=55 sites)
        for rung in ("rung0_row_random", "rung2_site_loso"):
            df_r = fac_oof[(t_col, rung)]
            sites = df_r["Site"].to_numpy()
            yt = df_r["y_true"].to_numpy(dtype=float)
            weights, n_clusters = make_cluster_boot_weights(sites, n_boot=n_boot, seed=seed)
            for m_name in focus_models:
                col = f"pred__{m_name}"
                if col not in df_r.columns:
                    continue
                res = cluster_bootstrap_regression(sites, yt, df_r[col].to_numpy(dtype=float), weights)
                for met_name, stats_dict in res.items():
                    ci_rows.append(
                        {
                            "benchmark": "Facciorusso (55 Sites)",
                            "eval_unit": "Site",
                            "n_clusters": n_clusters,
                            "n_points": len(df_r),
                            "n_boot": n_boot,
                            "regime": rung,
                            "target": t_col,
                            "model_or_protocol": m_name,
                            "metric": met_name,
                            **stats_dict,
                        }
                    )

        # Spearman rank correlation between Rung 0 and Rung 2 across 11 ML models
        r0_df = fac_oof[(t_col, "rung0_row_random")]
        r2_df = fac_oof[(t_col, "rung2_site_loso")]
        w0, n_c0 = make_cluster_boot_weights(r0_df["Site"].to_numpy(), n_boot=n_boot, seed=seed)
        w2, n_c2 = make_cluster_boot_weights(r2_df["Site"].to_numpy(), n_boot=n_boot, seed=seed + 101)
        assert n_c0 == 55 and n_c2 == 55
        r0_pt_r2s: list[float] = []
        r2_pt_r2s: list[float] = []
        r0_boot_mat = np.empty((n_boot, len(ml_11_models)), dtype=float)
        r2_boot_mat = np.empty((n_boot, len(ml_11_models)), dtype=float)
        for j, m_name in enumerate(ml_11_models):
            col = f"pred__{m_name}"
            # Compute point and boot R^2 cleanly
            b0 = cluster_bootstrap_regression(r0_df["Site"].to_numpy(), r0_df["y_true"].to_numpy(dtype=float), r0_df[col].to_numpy(dtype=float), w0)
            b2 = cluster_bootstrap_regression(r2_df["Site"].to_numpy(), r2_df["y_true"].to_numpy(dtype=float), r2_df[col].to_numpy(dtype=float), w2)
            r0_pt_r2s.append(b0["r2"]["point_estimate"])
            r2_pt_r2s.append(b2["r2"]["point_estimate"])
            # Direct boot vector via helper
            _, inv0 = np.unique(r0_df["Site"].to_numpy(), return_inverse=True)
            yt0 = r0_df["y_true"].to_numpy(dtype=float)
            se0 = (yt0 - r0_df[col].to_numpy(dtype=float)) ** 2
            n0_c = np.bincount(inv0, minlength=55).astype(float)
            sy0_c = np.bincount(inv0, weights=yt0, minlength=55)
            sy20_c = np.bincount(inv0, weights=yt0**2, minlength=55)
            sse0_c = np.bincount(inv0, weights=se0, minlength=55)
            tot0 = (w0 @ sy20_c) - ((w0 @ sy0_c) ** 2) / np.maximum(w0 @ n0_c, 1.0)
            r0_boot_mat[:, j] = 1.0 - (w0 @ sse0_c) / np.maximum(tot0, 1e-12)

            _, inv2 = np.unique(r2_df["Site"].to_numpy(), return_inverse=True)
            yt2 = r2_df["y_true"].to_numpy(dtype=float)
            se2 = (yt2 - r2_df[col].to_numpy(dtype=float)) ** 2
            n2_c = np.bincount(inv2, minlength=55).astype(float)
            sy2_c = np.bincount(inv2, weights=yt2, minlength=55)
            sy22_c = np.bincount(inv2, weights=yt2**2, minlength=55)
            sse2_c = np.bincount(inv2, weights=se2, minlength=55)
            tot2 = (w2 @ sy22_c) - ((w2 @ sy2_c) ** 2) / np.maximum(w2 @ n2_c, 1.0)
            r2_boot_mat[:, j] = 1.0 - (w2 @ sse2_c) / np.maximum(tot2, 1e-12)

        rho_pt = float(spearmanr(r0_pt_r2s, r2_pt_r2s).statistic)
        rho_boot = np.array(
            [float(spearmanr(r0_boot_mat[b], r2_boot_mat[b]).statistic) for b in range(n_boot)],
            dtype=float,
        )
        rng_perm = np.random.default_rng(seed)
        r0_arr = np.asarray(r0_pt_r2s, dtype=float)
        r2_arr = np.asarray(r2_pt_r2s, dtype=float)
        perm_rhos = np.array(
            [float(spearmanr(r0_arr, rng_perm.permutation(r2_arr)).statistic) for _ in range(n_perm)],
            dtype=float,
        )
        perm_p = float((1.0 + np.sum(np.abs(perm_rhos) >= abs(rho_pt))) / (1.0 + n_perm))

        ci_rows.append(
            {
                "benchmark": "Facciorusso Rank Reversal (11 ML Models)",
                "eval_unit": "Site",
                "n_clusters": 55,
                "n_points": len(r2_df),
                "n_boot": n_boot,
                "regime": "rung0_vs_rung2",
                "target": t_col,
                "model_or_protocol": "11 ML Models (Exp A)",
                "metric": "spearman_rho",
                "point_estimate": rho_pt,
                "boot_mean": float(np.mean(rho_boot)),
                "boot_se": float(np.std(rho_boot, ddof=1)),
                "ci_low_pct": float(np.quantile(rho_boot, 0.025)),
                "ci_high_pct": float(np.quantile(rho_boot, 0.975)),
                "ci_low_bca": float(np.quantile(rho_boot, 0.025)),
                "ci_high_bca": float(np.quantile(rho_boot, 0.975)),
            }
        )
        test_rows.append(
            {
                "test_family": "spearman_rank_reversal",
                "test_type": "spearman_permutation",
                "benchmark": "Facciorusso (11 ML Models)",
                "regime": "rung0_vs_rung2",
                "target": t_col,
                "unit": "11_models_55_sites_boot",
                "metric_tested": "spearman_rho",
                "model_a": "Rung 0 Rankings",
                "model_b": "Rung 2 Rankings",
                "n_pairs": len(ml_11_models),
                "n_nonzero": len(ml_11_models),
                "mean_a": rho_pt,
                "mean_b": float(np.mean(rho_boot)),
                "mean_diff_a_minus_b": rho_pt,
                "median_diff_a_minus_b": float(np.quantile(rho_boot, 0.5)),
                "wilcoxon_stat": float("nan"),
                "p_value": perm_p,
                "rank_biserial_r": rho_pt,
                "ci_low_pct": float(np.quantile(rho_boot, 0.025)),
                "ci_high_pct": float(np.quantile(rho_boot, 0.975)),
            }
        )

    # 2. Facciorusso UQ CIs (repeat==0, 55 sites)
    uq_preds = pd.read_csv(oof_dir / "exp_d_uq_sample_preds.csv")
    for t_col in ("G_Gmax", "Damping_Ratio_pct"):
        for nom in (0.95, 0.68):
            alpha = round(1.0 - nom, 2)
            sub = uq_preds[(uq_preds["target"] == t_col) & (np.isclose(uq_preds["nominal_level"], nom))]
            for proto in sub["protocol"].unique():
                sp = sub[sub["protocol"] == proto]
                sites = sp["Site"].to_numpy()
                w_uq, n_c = make_cluster_boot_weights(sites, n_boot=n_boot, seed=seed)
                res = cluster_bootstrap_uq(
                    sites,
                    sp["y_true"].to_numpy(dtype=float),
                    sp["lower"].to_numpy(dtype=float),
                    sp["upper"].to_numpy(dtype=float),
                    alpha=alpha,
                    boot_weights=w_uq,
                )
                for met_name, stats_dict in res.items():
                    ci_rows.append(
                        {
                            "benchmark": "Facciorusso UQ (55 Sites)",
                            "eval_unit": "Site",
                            "n_clusters": n_c,
                            "n_points": len(sp),
                            "n_boot": n_boot,
                            "regime": f"uq_site_disjoint_{int(round(nom * 100))}",
                            "target": t_col,
                            "model_or_protocol": proto,
                            "metric": met_name,
                            **stats_dict,
                        }
                    )

    # 3. External PoliTO RC point & UQ reconstructions + specimen-cluster bootstrap (104 curves)
    if verbose:
        print("  [ExpF] Computing frozen PoliTO RC point & UQ predictions for specimen-cluster inference...", flush=True)
    rc_pts, rc_uq = _reconstruct_polito_rc_predictions(alphas=(0.05, 0.32), seed=seed)

    for t_col, pt_df in rc_pts.items():
        sids = pt_df["Specimen_ID"].to_numpy()
        yt = pt_df["y_true"].to_numpy(dtype=float)
        w_rc, n_c_rc = make_cluster_boot_weights(sids, n_boot=n_boot, seed=seed)
        for col in [c for c in pt_df.columns if c.startswith("pred__")]:
            m_name = col.replace("pred__", "")
            res = cluster_bootstrap_regression(sids, yt, pt_df[col].to_numpy(dtype=float), w_rc)
            for met_name, stats_dict in res.items():
                ci_rows.append(
                    {
                        "benchmark": "PoliTO RC External (104 Curves)",
                        "eval_unit": "Specimen_ID",
                        "n_clusters": n_c_rc,
                        "n_points": len(pt_df),
                        "n_boot": n_boot,
                        "regime": "external_r3lab_polito",
                        "target": t_col,
                        "model_or_protocol": m_name,
                        "metric": met_name,
                        **stats_dict,
                    }
                )

    for t_col in ("G_Gmax", "Damping_Ratio_pct"):
        for nom in (0.95, 0.68):
            alpha = round(1.0 - nom, 2)
            sub = rc_uq[(rc_uq["target"] == t_col) & (np.isclose(rc_uq["nominal_level"], nom))]
            for proto in sub["protocol"].unique():
                sp = sub[sub["protocol"] == proto]
                sids = sp["Specimen_ID"].to_numpy()
                w_rc_u, n_c_rc = make_cluster_boot_weights(sids, n_boot=n_boot, seed=seed)
                res = cluster_bootstrap_uq(
                    sids,
                    sp["y_true"].to_numpy(dtype=float),
                    sp["lower"].to_numpy(dtype=float),
                    sp["upper"].to_numpy(dtype=float),
                    alpha=alpha,
                    boot_weights=w_rc_u,
                )
                for met_name, stats_dict in res.items():
                    ci_rows.append(
                        {
                            "benchmark": "PoliTO RC External UQ (104 Curves)",
                            "eval_unit": "Specimen_ID",
                            "n_clusters": n_c_rc,
                            "n_points": len(sp),
                            "n_boot": n_boot,
                            "regime": f"external_uq_polito_{int(round(nom * 100))}",
                            "target": t_col,
                            "model_or_protocol": proto,
                            "metric": met_name,
                            **stats_dict,
                        }
                    )

    # 4. Paired two-sided Wilcoxon tests across required comparisons
    def _add_reg_wilcoxon(
        fam: str,
        bench: str,
        regime: str,
        target_col: str,
        unit: str,
        cluster_col: np.ndarray,
        y_true: np.ndarray,
        pred_a: np.ndarray,
        pred_b: np.ndarray,
        model_a: str,
        model_b: str,
    ) -> None:
        w = paired_wilcoxon_cluster_test(
            cluster_col,
            np.abs(y_true - pred_a),
            np.abs(y_true - pred_b),
        )
        test_rows.append(
            {
                "test_family": fam,
                "test_type": "wilcoxon_two_sided",
                "benchmark": bench,
                "regime": regime,
                "target": target_col,
                "unit": unit,
                "metric_tested": f"{unit}_mae",
                "model_a": model_a,
                "model_b": model_b,
                **w,
                "ci_low_pct": float("nan"),
                "ci_high_pct": float("nan"),
            }
        )

    for t_col in ("G_Gmax", "Damping_Ratio_pct"):
        # Family 1: Selection reversal — GPR vs robust peers (Rung 0, Rung 2 Site-LOSO, External PoliTO RC)
        peers = ["ExtraTrees", "CatBoost", "CatBoost-PhysRes-TotalIso", "Ensemble-PhysRes-TotalIso"]
        for rung_lbl, oof_key in [("rung0_row_random", (t_col, "rung0_row_random")), ("rung2_site_loso", (t_col, "rung2_site_loso"))]:
            df_r = fac_oof[oof_key]
            yt = df_r["y_true"].to_numpy(dtype=float)
            for peer in peers:
                if f"pred__{peer}" not in df_r.columns:
                    continue
                _add_reg_wilcoxon(
                    "selection_reversal_gpr_vs_peers",
                    "Facciorusso (55 Sites)",
                    rung_lbl,
                    t_col,
                    "site",
                    df_r["Site"].to_numpy(),
                    yt,
                    df_r["pred__GPR"].to_numpy(dtype=float),
                    df_r[f"pred__{peer}"].to_numpy(dtype=float),
                    "GPR",
                    peer,
                )

        pt_rc = rc_pts[t_col]
        yt_rc = pt_rc["y_true"].to_numpy(dtype=float)
        for peer in peers:
            _add_reg_wilcoxon(
                "selection_reversal_gpr_vs_peers",
                "PoliTO RC External (104 Curves)",
                "external_r3lab_polito",
                t_col,
                "curve",
                pt_rc["Specimen_ID"].to_numpy(),
                yt_rc,
                pt_rc["pred__GPR"].to_numpy(dtype=float),
                pt_rc[f"pred__{peer}"].to_numpy(dtype=float),
                "GPR",
                peer,
            )

        # Family 2: Residual monotonicity fix (PhysRes-TotalIso vs PhysRes-MonoResid on Rung 2 LOSO)
        df_r2 = fac_oof[(t_col, "rung2_site_loso")]
        yt2 = df_r2["y_true"].to_numpy(dtype=float)
        for total_m, mono_m in [
            ("CatBoost-PhysRes-TotalIso", "CatBoost-PhysRes"),
            ("LightGBM-PhysRes-TotalIso", "LightGBM-PhysRes"),
            ("XGBoost-PhysRes-TotalIso", "XGBoost-PhysRes"),
            ("ExtraTrees-PhysRes-TotalIso", "ExtraTrees-PhysRes"),
            ("Ensemble-PhysRes-TotalIso", "Physics-Constrained Ensemble"),
        ]:
            for unit_lbl, c_vec in [("site", df_r2["Site"].to_numpy()), ("curve", df_r2["Specimen_ID"].to_numpy())]:
                _add_reg_wilcoxon(
                    "physres_totaliso_vs_monoresid",
                    f"Facciorusso ({unit_lbl} paired)",
                    "rung2_site_loso",
                    t_col,
                    unit_lbl,
                    c_vec,
                    yt2,
                    df_r2[f"pred__{total_m}"].to_numpy(dtype=float),
                    df_r2[f"pred__{mono_m}"].to_numpy(dtype=float),
                    total_m,
                    mono_m,
                )

        # Family 3: Accuracy cost of zero-violation physics regularization (PhysRes-TotalIso vs Direct Black-Box)
        for total_m, direct_m in [
            ("CatBoost-PhysRes-TotalIso", "CatBoost"),
            ("LightGBM-PhysRes-TotalIso", "LightGBM"),
            ("XGBoost-PhysRes-TotalIso", "XGBoost"),
            ("ExtraTrees-PhysRes-TotalIso", "ExtraTrees"),
        ]:
            _add_reg_wilcoxon(
                "physres_totaliso_vs_direct",
                "Facciorusso (55 Sites)",
                "rung2_site_loso",
                t_col,
                "site",
                df_r2["Site"].to_numpy(),
                yt2,
                df_r2[f"pred__{total_m}"].to_numpy(dtype=float),
                df_r2[f"pred__{direct_m}"].to_numpy(dtype=float),
                total_m,
                direct_m,
            )
            if f"pred__{total_m}" in pt_rc.columns and f"pred__{direct_m}" in pt_rc.columns:
                _add_reg_wilcoxon(
                    "physres_totaliso_vs_direct",
                    "PoliTO RC External (104 Curves)",
                    "external_r3lab_polito",
                    t_col,
                    "curve",
                    pt_rc["Specimen_ID"].to_numpy(),
                    yt_rc,
                    pt_rc[f"pred__{total_m}"].to_numpy(dtype=float),
                    pt_rc[f"pred__{direct_m}"].to_numpy(dtype=float),
                    total_m,
                    direct_m,
                )

    # Family 4: UQ Winkler Score comparisons (Scaled & Additive CQR vs Homoscedastic Fixed)
    for t_col in ("G_Gmax", "Damping_Ratio_pct"):
        for nom in (0.95, 0.68):
            alpha = round(1.0 - nom, 2)
            # Internal Facciorusso (Site paired)
            sub_fac = uq_preds[(uq_preds["target"] == t_col) & (np.isclose(uq_preds["nominal_level"], nom))]
            fix_df = sub_fac[sub_fac["protocol"] == "Site-Disjoint Fixed / Homoscedastic Conformal"].reset_index(drop=True)
            for cqr_proto in ("Site-Disjoint Scaled CQR", "Site-Disjoint Additive CQR"):
                cqr_df = sub_fac[sub_fac["protocol"] == cqr_proto].reset_index(drop=True)
                assert np.array_equal(fix_df["Specimen_ID"].to_numpy(), cqr_df["Specimen_ID"].to_numpy())
                w_fix = winkler_interval_score(fix_df["y_true"], fix_df["lower"], fix_df["upper"], alpha=alpha)
                w_cqr = winkler_interval_score(cqr_df["y_true"], cqr_df["lower"], cqr_df["upper"], alpha=alpha)
                w = paired_wilcoxon_cluster_test(cqr_df["Site"].to_numpy(), w_cqr, w_fix)
                test_rows.append(
                    {
                        "test_family": "uq_winkler_cqr_vs_fixed",
                        "test_type": "wilcoxon_two_sided",
                        "benchmark": "Facciorusso UQ (55 Sites)",
                        "regime": f"uq_site_disjoint_{int(round(nom * 100))}",
                        "target": t_col,
                        "unit": "site",
                        "metric_tested": "site_winkler_score",
                        "model_a": cqr_proto,
                        "model_b": "Site-Disjoint Fixed / Homoscedastic Conformal",
                        **w,
                        "ci_low_pct": float("nan"),
                        "ci_high_pct": float("nan"),
                    }
                )
            # External PoliTO RC (Curve paired)
            sub_ext = rc_uq[(rc_uq["target"] == t_col) & (np.isclose(rc_uq["nominal_level"], nom))]
            fix_ext = sub_ext[sub_ext["protocol"] == "Frozen Site-Disjoint Fixed Conformal"].reset_index(drop=True)
            for cqr_proto in ("Frozen Site-Disjoint Scaled CQR", "Frozen Site-Disjoint Additive CQR"):
                cqr_ext = sub_ext[sub_ext["protocol"] == cqr_proto].reset_index(drop=True)
                assert np.array_equal(fix_ext["Specimen_ID"].to_numpy(), cqr_ext["Specimen_ID"].to_numpy())
                w_fix_e = winkler_interval_score(fix_ext["y_true"], fix_ext["lower"], fix_ext["upper"], alpha=alpha)
                w_cqr_e = winkler_interval_score(cqr_ext["y_true"], cqr_ext["lower"], cqr_ext["upper"], alpha=alpha)
                w = paired_wilcoxon_cluster_test(cqr_ext["Specimen_ID"].to_numpy(), w_cqr_e, w_fix_e)
                test_rows.append(
                    {
                        "test_family": "uq_winkler_cqr_vs_fixed",
                        "test_type": "wilcoxon_two_sided",
                        "benchmark": "PoliTO RC External UQ (104 Curves)",
                        "regime": f"external_uq_polito_{int(round(nom * 100))}",
                        "target": t_col,
                        "unit": "curve",
                        "metric_tested": "curve_winkler_score",
                        "model_a": cqr_proto,
                        "model_b": "Frozen Site-Disjoint Fixed Conformal",
                        **w,
                        "ci_low_pct": float("nan"),
                        "ci_high_pct": float("nan"),
                    }
                )

    ci_df = pd.DataFrame(ci_rows)
    tests_df = pd.DataFrame(test_rows)
    # Apply Holm-Bonferroni within each hypothesis family AND globally
    tests_df["p_holm_family"] = np.nan
    for fam, grp in tests_df.groupby("test_family"):
        tests_df.loc[grp.index, "p_holm_family"] = holm_bonferroni(grp["p_value"].to_numpy(dtype=float))
    tests_df["p_holm_global"] = holm_bonferroni(tests_df["p_value"].to_numpy(dtype=float))
    tests_df["sig_05_holm_family"] = tests_df["p_holm_family"] < 0.05
    tests_df["sig_05_holm_global"] = tests_df["p_holm_global"] < 0.05

    if verbose:
        sp = tests_df[tests_df["test_type"] == "spearman_permutation"]
        for _, r in sp.iterrows():
            print(
                f"  [ExpF:Spearman] {r['target']} rho={r['rank_biserial_r']:.3f} "
                f"(95% CI [{r['ci_low_pct']:.3f}, {r['ci_high_pct']:.3f}], perm p={r['p_value']:.4f})",
                flush=True,
            )
    return ci_df, tests_df
