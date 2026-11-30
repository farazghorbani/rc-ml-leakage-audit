"""Experiment G: Neural Network (MLP/FFN) leakage ladder & [L1.1] selection / [L1.2] preprocessing audit."""

from __future__ import annotations

import itertools
import os
import pathlib
import time
import warnings
from typing import Any, Literal

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBRegressor

from rc_audit.config import RANDOM_SEED, RESULTS_DIR
from rc_audit.data_loaders import load_ciancimino, load_facciorusso, load_gaudiosi
from rc_audit.external_eval import (
    COMMON_FEATURES_NO_OCR,
    _filter_valid_target_rows,
    build_clean_gaudiosi_masks,
    harmonize_external_dataframe,
)
from rc_audit.leakage_ladder import generate_rung_splits
from rc_audit.metrics import evaluate_predictions
from rc_audit.models import (
    DEFAULT_PRETEST_FEATURES,
    _darendeli_prior_from_df,
    prepare_feature_frame,
)
from rc_audit.physics import project_specimen_monotonicity

PHASE3_DIR: pathlib.Path = RESULTS_DIR / "phase3"
TargetType = Literal["g_gmax", "damping"]


def _resolve_n_jobs(n_jobs: int | None) -> int:
    """Resolve worker count deterministically without over-allocating logical CPUs."""
    cpu_cnt = os.cpu_count() or 1
    if n_jobs is None:
        return max(1, min(10, cpu_cnt - 2 if cpu_cnt > 2 else cpu_cnt))
    if n_jobs < 0:
        return max(1, cpu_cnt + 1 + n_jobs)
    return max(1, min(n_jobs, cpu_cnt))


def _fit_predict_mlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    prior_tr: np.ndarray | None,
    prior_te: np.ndarray | None,
    sids_te: np.ndarray | None,
    gammas_te: np.ndarray | None,
    target_type: TargetType,
    hidden_layer_sizes: tuple[int, ...],
    alpha_l2: float,
    lr_init: float,
    physres: bool,
    seed: int,
) -> np.ndarray:
    """Deterministic worker: standardize strictly within fold, fit MLP, optionally add prior + isotonic project."""
    scaler = StandardScaler()
    Xs_tr = scaler.fit_transform(X_tr)
    Xs_te = scaler.transform(X_te)
    y_fit = (y_tr - prior_tr) if (physres and prior_tr is not None) else y_tr

    mlp = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=alpha_l2,
        learning_rate_init=lr_init,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        max_iter=800,
        tol=1e-4,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp.fit(Xs_tr, y_fit)
    raw = np.asarray(mlp.predict(Xs_te), dtype=float)
    if not physres or prior_te is None:
        return raw
    total = raw + prior_te
    assert sids_te is not None and gammas_te is not None
    return project_specimen_monotonicity(sids_te, gammas_te, total, target_type)


class _MLPWrapper:
    """Standardized Feedforward Neural Network (MLPRegressor), direct or Darendeli-residual + TotalIso."""

    def __init__(
        self,
        name: str,
        target_type: TargetType,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        alpha_l2: float = 1e-3,
        learning_rate_init: float = 1e-3,
        feature_cols: list[str] | None = None,
        physres: bool = False,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.name = name
        self.target_type = target_type
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha_l2 = alpha_l2
        self.learning_rate_init = learning_rate_init
        self.feature_cols = feature_cols or list(DEFAULT_PRETEST_FEATURES)
        self.physres = physres
        self.seed = seed
        self.paradigm = "Physics-Residual + Total Isotonic" if physres else "Direct Black-Box"
        self.scaler = StandardScaler()
        self.mlp = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=alpha_l2,
            learning_rate_init=learning_rate_init,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            max_iter=800,
            tol=1e-4,
            random_state=seed,
        )

    def fit(self, X_df: pd.DataFrame, y: np.ndarray) -> "_MLPWrapper":
        X_num = prepare_feature_frame(X_df, self.feature_cols).to_numpy(dtype=float)
        X_scaled = self.scaler.fit_transform(X_num)
        y_arr = np.asarray(y, dtype=float)
        y_fit = y_arr - _darendeli_prior_from_df(X_df, self.target_type) if self.physres else y_arr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.mlp.fit(X_scaled, y_fit)
        return self

    def predict(
        self,
        X_df: pd.DataFrame,
        specimen_ids: np.ndarray | None = None,
        gamma_pct: np.ndarray | None = None,
    ) -> np.ndarray:
        X_num = prepare_feature_frame(X_df, self.feature_cols).to_numpy(dtype=float)
        X_scaled = self.scaler.transform(X_num)
        raw = np.asarray(self.mlp.predict(X_scaled), dtype=float)
        if not self.physres:
            return raw
        total = raw + _darendeli_prior_from_df(X_df, self.target_type)
        if specimen_ids is not None:
            sids = specimen_ids
        elif "Specimen_ID" in X_df.columns:
            sids = X_df["Specimen_ID"].to_numpy()
        else:
            sids = X_df["curve_id"].to_numpy()
        if gamma_pct is None:
            g_col = "Shear_Strain_pct" if "Shear_Strain_pct" in X_df.columns else "gamma_pct"
            gammas = X_df[g_col].to_numpy(dtype=float)
        else:
            gammas = gamma_pct
        return project_specimen_monotonicity(sids, gammas, total, self.target_type)


def _mlp_configs() -> list[tuple[str, tuple[int, ...], bool, str]]:
    """Standard Shallow & Deep Direct vs PhysRes-TotalIso MLP specs."""
    return [
        ("MLP-Shallow (32)", (32,), False, "Direct Black-Box"),
        ("MLP-Deep (64,32)", (64, 32), False, "Direct Black-Box"),
        ("MLP-Shallow-PhysRes-TotalIso", (32,), True, "Physics-Residual + Total Isotonic"),
        ("MLP-Deep-PhysRes-TotalIso", (64, 32), True, "Physics-Residual + Total Isotonic"),
    ]


def run_experiment_g1_mlp_audit(
    fac_df: pd.DataFrame | None = None,
    seed: int = RANDOM_SEED,
    n_jobs: int | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Experiment G1: Audit Direct & PhysRes-TotalIso MLPs across R0-R3 and external R3-LAB benchmarks."""
    fac_raw = fac_df if fac_df is not None else load_facciorusso(include_xlsx_metadata=True)
    cian_pts, _ = load_ciancimino()
    gau_pts, gau_cur, _ = load_gaudiosi()
    gau_dedup = pd.read_csv(RESULTS_DIR / "gaudiosi_curves_dedup.csv")
    gau_masks = build_clean_gaudiosi_masks(gau_cur, gau_dedup)
    workers = _resolve_n_jobs(n_jobs)

    rows: list[dict[str, Any]] = []
    rungs = [
        "rung0_row_random",
        "rung1_specimen_gkf",
        "rung2_site_loso",
        "rung3_ood_high_stress",
        "rung3_ood_high_pi",
    ]
    specs = _mlp_configs()

    with Parallel(n_jobs=workers) as parallel:
        # 1. Internal Leakage Ladder (R0 -> R3) on Facciorusso
        for target_col, target_type, sub_df in [
            ("G_Gmax", "g_gmax", fac_raw.reset_index(drop=True)),
            ("Damping_Ratio_pct", "damping", fac_raw[fac_raw["D_is_measured"]].reset_index(drop=True)),
        ]:
            X_all = prepare_feature_frame(sub_df, DEFAULT_PRETEST_FEATURES).to_numpy(dtype=float)
            y_all = sub_df[target_col].to_numpy(dtype=float)
            prior_all = _darendeli_prior_from_df(sub_df, target_type)
            sids = sub_df["Specimen_ID"].to_numpy()
            gammas = sub_df["Shear_Strain_pct"].to_numpy(dtype=float)

            for rung in rungs:
                splits = generate_rung_splits(sub_df, rung=rung, seed=seed)
                eval_idx = np.concatenate([te for _, te in splits])
                for m_name, hl, physres, paradigm in specs:
                    t0 = time.perf_counter()
                    preds = parallel(
                        delayed(_fit_predict_mlp_fold)(
                            X_all[tr],
                            y_all[tr],
                            X_all[te],
                            prior_all[tr] if physres else None,
                            prior_all[te] if physres else None,
                            sids[te],
                            gammas[te],
                            target_type,
                            hl,
                            1e-3,
                            1e-3,
                            physres,
                            seed,
                        )
                        for tr, te in splits
                    )
                    y_pred = np.concatenate(preds)
                    m = evaluate_predictions(sids[eval_idx], gammas[eval_idx], y_all[eval_idx], y_pred, target_type)
                    rows.append(
                        {
                            "scope": "Internal Facciorusso",
                            "regime": rung,
                            "target": target_col,
                            "model": m_name,
                            "paradigm": paradigm,
                            **m,
                        }
                    )
                    if verbose and rung in ("rung0_row_random", "rung2_site_loso"):
                        print(
                            f"  [ExpG1:{target_col}:{rung}] {m_name:28s} | R2={m['r2']:.4f} MAE={m['mae']:.4f} MonoCurve={m['mono_curve_violation_pct']:.1f}% ({time.perf_counter()-t0:.1f}s)",
                            flush=True,
                        )

    # 2. Frozen External R3-LAB (Ciancimino PoliTO RC & UniRoma1 CDSDSS + Clean Gaudiosi FG)
    fac_harm, fac_medians = harmonize_external_dataframe(fac_raw, "facciorusso", ocr_mode="default_1", freq_mode="default_1hz")
    cian_fg_raw = cian_pts[cian_pts["is_fine_grained"]].copy()
    cian_harm, _ = harmonize_external_dataframe(
        cian_fg_raw, "ciancimino", ocr_mode="default_1", freq_mode="default_1hz", fit_medians=fac_medians
    )
    gau_harm, _ = harmonize_external_dataframe(
        gau_pts, "gaudiosi", ocr_mode="default_1", freq_mode="default_1hz", fit_medians=fac_medians
    )

    for target_col, target_type in [("G_Gmax", "g_gmax"), ("Damping_Ratio_pct", "damping")]:
        fac_tr = _filter_valid_target_rows(fac_harm, target_col, require_measured_flag=(target_type == "damping"))
        c_sub = _filter_valid_target_rows(cian_harm, target_col)
        g_sub = _filter_valid_target_rows(gau_harm, target_col)

        ext_slices = [
            ("External Ciancimino", "PoliTO RC Fine-Grained (104)", c_sub[c_sub["test_type"] == "RC"].reset_index(drop=True)),
            ("External Ciancimino", "UniRoma1 CDSDSS Fine-Grained (127)", c_sub[c_sub["test_type"] == "CDSDSS"].reset_index(drop=True)),
            ("External Gaudiosi FG", "Gaudiosi FG Clean Deduplicated (275)", g_sub[g_sub["Specimen_ID"].isin(gau_masks["fg_clean_dedup"])].reset_index(drop=True)),
            ("External Gaudiosi FG", "Gaudiosi FG Contaminated Full (317)", g_sub[g_sub["Specimen_ID"].isin(gau_masks["fg_all"])].reset_index(drop=True)),
            ("External Gaudiosi FG", "Gaudiosi FG: 10 Facciorusso Duplicates", g_sub[g_sub["Specimen_ID"].isin(gau_masks["dups_fac_fg"])].reset_index(drop=True)),
        ]
        y_tr = fac_tr[target_col].to_numpy(dtype=float)
        for m_name, hl, physres, paradigm in specs:
            mod = _MLPWrapper(m_name, target_type, hl, 1e-3, 1e-3, COMMON_FEATURES_NO_OCR, physres, seed)
            mod.fit(fac_tr, y_tr)
            for scope_lbl, reg_lbl, e_df in ext_slices:
                sids_e = e_df["Specimen_ID"].to_numpy()
                gammas_e = e_df["Shear_Strain_pct"].to_numpy(dtype=float)
                y_pred = mod.predict(e_df, specimen_ids=sids_e, gamma_pct=gammas_e)
                m = evaluate_predictions(sids_e, gammas_e, e_df[target_col].to_numpy(dtype=float), y_pred, target_type)
                rows.append(
                    {
                        "scope": scope_lbl,
                        "regime": reg_lbl,
                        "target": target_col,
                        "model": m_name,
                        "paradigm": paradigm,
                        **m,
                    }
                )
        if verbose:
            pol_rows = [r for r in rows if r["regime"] == "PoliTO RC Fine-Grained (104)" and r["target"] == target_col]
            print(
                f"  [ExpG1:External:{target_col}] " + " | ".join(f"{r['model']}: R2={r['r2']:.4f}" for r in pol_rows),
                flush=True,
            )

    return pd.DataFrame(rows)


def _balanced_site_folds(df: pd.DataFrame, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic balanced site-disjoint folds."""
    sites_arr = df["Site"].to_numpy()
    unique_sites = np.array(sorted(set(sites_arr)))
    rng = np.random.default_rng(seed)
    site_chunks = [set(c) for c in np.array_split(rng.permutation(unique_sites), n_splits)]
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for chunk in site_chunks:
        te = np.flatnonzero(np.isin(sites_arr, list(chunk)))
        tr = np.flatnonzero(~np.isin(sites_arr, list(chunk)))
        assert set(df.iloc[tr]["Site"]).isdisjoint(set(df.iloc[te]["Site"]))
        folds.append((tr, te))
    return folds


def _candidate_grid(family: str) -> list[dict[str, Any]]:
    """Return exact 24 hyperparameter candidates for MLP or XGBoost."""
    if family == "MLP":
        layers = [(16,), (32,), (64,), (32, 16), (64, 32), (128, 64)]
        alphas = [1e-4, 1e-2]
        lrs = [1e-3, 5e-3]
        return [
            {"id": i, "hidden_layer_sizes": hl, "alpha": a, "learning_rate_init": lr, "desc": f"hl={hl},a={a},lr={lr}"}
            for i, (hl, a, lr) in enumerate(itertools.product(layers, alphas, lrs))
        ]
    if family == "XGBoost":
        depths = [3, 4, 6, 8]
        lrs = [0.02, 0.05, 0.10]
        lams = [1.0, 10.0]
        return [
            {"id": i, "max_depth": md, "learning_rate": lr, "reg_lambda": rl, "desc": f"d={md},lr={lr},l2={rl}"}
            for i, (md, lr, rl) in enumerate(itertools.product(depths, lrs, lams))
        ]
    raise ValueError(f"Unknown family {family}")


def _fit_predict_candidate(
    family: str,
    cfg: dict[str, Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Fit single hyperparameter candidate strictly inside fold and predict test array."""
    if family == "MLP":
        scaler = StandardScaler()
        Xs_tr = scaler.fit_transform(X_tr)
        Xs_te = scaler.transform(X_te)
        mlp = MLPRegressor(
            hidden_layer_sizes=cfg["hidden_layer_sizes"],
            activation="relu",
            solver="adam",
            alpha=cfg["alpha"],
            learning_rate_init=cfg["learning_rate_init"],
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            max_iter=800,
            tol=1e-4,
            random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            mlp.fit(Xs_tr, y_tr)
        return np.asarray(mlp.predict(Xs_te), dtype=float)
    reg = XGBRegressor(
        n_estimators=300,
        max_depth=cfg["max_depth"],
        learning_rate=cfg["learning_rate"],
        reg_lambda=cfg["reg_lambda"],
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=1,
        random_state=seed,
        verbosity=0,
    )
    reg.fit(X_tr, y_tr)
    return np.asarray(reg.predict(X_te), dtype=float)


def run_experiment_g2_l11_selection_bias(
    fac_df: pd.DataFrame | None = None,
    seed: int = RANDOM_SEED,
    n_jobs: int | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Experiment G2: Quantify [L1.1] test-assisted 24-config selection bias vs 5x3 nested site-grouped CV."""
    fac_raw = fac_df if fac_df is not None else load_facciorusso(include_xlsx_metadata=True)
    workers = _resolve_n_jobs(n_jobs)
    rows: list[dict[str, Any]] = []

    with Parallel(n_jobs=workers) as parallel:
        for target_col, target_type in [("G_Gmax", "g_gmax"), ("Damping_Ratio_pct", "damping")]:
            df_t = fac_raw if target_type == "g_gmax" else fac_raw[fac_raw["D_is_measured"]].reset_index(drop=True)
            X_all = prepare_feature_frame(df_t, DEFAULT_PRETEST_FEATURES).to_numpy(dtype=float)
            y_all = df_t[target_col].to_numpy(dtype=float)
            sids_all = df_t["Specimen_ID"].to_numpy()
            gammas_all = df_t["Shear_Strain_pct"].to_numpy(dtype=float)
            outer_folds = _balanced_site_folds(df_t, n_splits=5, seed=seed)

            for family in ("MLP", "XGBoost"):
                t0 = time.perf_counter()
                cands = _candidate_grid(family)

                # Precompute all inner folds per outer fold and run all outer + inner fits in one parallel batch
                inner_folds_map = [
                    _balanced_site_folds(df_t.iloc[tr].reset_index(drop=True), n_splits=3, seed=seed + 10 * k)
                    for k, (tr, _) in enumerate(outer_folds)
                ]
                jobs = []
                job_keys = []
                for k, (tr_idx, te_idx) in enumerate(outer_folds):
                    X_tr_k, y_tr_k = X_all[tr_idx], y_all[tr_idx]
                    for c in cands:
                        jobs.append(delayed(_fit_predict_candidate)(family, c, X_tr_k, y_tr_k, X_all[te_idx], seed + k))
                        job_keys.append(("outer", k, c["id"], -1))
                        for i_f, (i_tr, i_te) in enumerate(inner_folds_map[k]):
                            jobs.append(
                                delayed(_fit_predict_candidate)(
                                    family, c, X_tr_k[i_tr], y_tr_k[i_tr], X_tr_k[i_te], seed + 100 + k
                                )
                            )
                            job_keys.append(("inner", k, c["id"], i_f))

                outputs = parallel(jobs)
                outer_res: dict[tuple[int, int], np.ndarray] = {}
                inner_res: dict[tuple[int, int, int], np.ndarray] = {}
                for key, pred in zip(job_keys, outputs):
                    if key[0] == "outer":
                        outer_res[(key[1], key[2])] = pred
                    else:
                        inner_res[(key[1], key[2], key[3])] = pred

                cand_outer_preds: dict[int, list[np.ndarray]] = {c["id"]: [] for c in cands}
                nested_outer_preds: list[np.ndarray] = []
                nested_inner_preds_all: list[np.ndarray] = []
                nested_inner_true_all: list[np.ndarray] = []
                nested_inner_sids_all: list[np.ndarray] = []
                nested_inner_gammas_all: list[np.ndarray] = []
                perfold_leaked_preds: list[np.ndarray] = []

                for k, (tr_idx, te_idx) in enumerate(outer_folds):
                    fold_k_test_r2s: list[float] = []
                    fold_k_test_preds: list[np.ndarray] = []
                    for c in cands:
                        yp_k = outer_res[(k, c["id"])]
                        cand_outer_preds[c["id"]].append(yp_k)
                        m_k = evaluate_predictions(sids_all[te_idx], gammas_all[te_idx], y_all[te_idx], yp_k, target_type)
                        fold_k_test_r2s.append(m_k["r2"])
                        fold_k_test_preds.append(yp_k)

                    perfold_leaked_preds.append(fold_k_test_preds[int(np.argmax(fold_k_test_r2s))])

                    i_folds = inner_folds_map[k]
                    inner_eval_idx = np.concatenate([i_te for _, i_te in i_folds])
                    y_tr_k, s_tr_k, g_tr_k = y_all[tr_idx], sids_all[tr_idx], gammas_all[tr_idx]
                    inner_r2s: list[float] = []
                    inner_oof_cands: dict[int, np.ndarray] = {}
                    for c in cands:
                        i_oof = np.concatenate([inner_res[(k, c["id"], i_f)] for i_f in range(len(i_folds))])
                        inner_oof_cands[c["id"]] = i_oof
                        m_in = evaluate_predictions(s_tr_k[inner_eval_idx], g_tr_k[inner_eval_idx], y_tr_k[inner_eval_idx], i_oof, target_type)
                        inner_r2s.append(m_in["r2"])

                    best_inner_cid = int(np.argmax(inner_r2s))
                    nested_inner_preds_all.append(inner_oof_cands[best_inner_cid])
                    nested_inner_true_all.append(y_tr_k[inner_eval_idx])
                    nested_inner_sids_all.append(s_tr_k[inner_eval_idx])
                    nested_inner_gammas_all.append(g_tr_k[inner_eval_idx])
                    nested_outer_preds.append(fold_k_test_preds[best_inner_cid])

                eval_all_idx = np.concatenate([te for _, te in outer_folds])
                y_eval, s_eval, g_eval = y_all[eval_all_idx], sids_all[eval_all_idx], gammas_all[eval_all_idx]

                cand_pooled_preds = {c["id"]: np.concatenate(cand_outer_preds[c["id"]]) for c in cands}
                cand_pooled_r2 = [
                    evaluate_predictions(s_eval, g_eval, y_eval, cand_pooled_preds[c["id"]], target_type)["r2"] for c in cands
                ]
                best_global_cid = int(np.argmax(cand_pooled_r2))
                median_cid = int(np.argsort(cand_pooled_r2)[len(cands) // 2])
                worst_global_cid = int(np.argmin(cand_pooled_r2))

                protocols = [
                    ("Strict Nested Site-CV (5x3 Outer Test)", s_eval, g_eval, y_eval, np.concatenate(nested_outer_preds), "Selected strictly inside 3-fold site inner CV"),
                    ("Strict Nested Site-CV (3-Fold Inner Val)", np.concatenate(nested_inner_sids_all), np.concatenate(nested_inner_gammas_all), np.concatenate(nested_inner_true_all), np.concatenate(nested_inner_preds_all), "Pooled inner validation winners (optimistic if reported without outer fold)"),
                    ("Leaked Global-Best on Test ([L1.1] Top-1/24)", s_eval, g_eval, y_eval, cand_pooled_preds[best_global_cid], cands[best_global_cid]["desc"]),
                    ("Leaked Per-Fold Best on Test ([L1.1] Fold-Hacking)", s_eval, g_eval, y_eval, np.concatenate(perfold_leaked_preds), "Argmax candidate selected per outer test fold"),
                    ("Median Candidate (Baseline across 24)", s_eval, g_eval, y_eval, cand_pooled_preds[median_cid], cands[median_cid]["desc"]),
                    ("Worst Candidate (across 24)", s_eval, g_eval, y_eval, cand_pooled_preds[worst_global_cid], cands[worst_global_cid]["desc"]),
                ]
                m_nested = evaluate_predictions(s_eval, g_eval, y_eval, np.concatenate(nested_outer_preds), target_type)
                for p_name, ps, pg, py, pyp, note in protocols:
                    m = evaluate_predictions(ps, pg, py, pyp, target_type)
                    rows.append(
                        {
                            "target": target_col,
                            "family": family,
                            "n_candidates": len(cands),
                            "protocol": p_name,
                            "note": note,
                            **m,
                            "delta_r2_vs_nested_outer": m["r2"] - m_nested["r2"],
                            "delta_mae_vs_nested_outer": m["mae"] - m_nested["mae"],
                        }
                    )
                if verbose:
                    g_m = [r for r in rows if r["target"] == target_col and r["family"] == family and "Global-Best" in r["protocol"]][0]
                    pf_m = [r for r in rows if r["target"] == target_col and r["family"] == family and "Per-Fold Best" in r["protocol"]][0]
                    print(
                        f"  [ExpG2:{target_col}:{family}] Nested={m_nested['r2']:.4f} | GlobalBest={g_m['r2']:.4f} ({g_m['delta_r2_vs_nested_outer']:+.4f}) | "
                        f"PerFoldBest={pf_m['r2']:.4f} ({pf_m['delta_r2_vs_nested_outer']:+.4f}) | {time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

    return pd.DataFrame(rows)


def _fit_predict_prescaled(
    model_family: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Fit already-scaled/imputed GPR or MLP-Deep without internal re-scaling."""
    if model_family == "GPR":
        base_kernel = ConstantKernel(1.0) * Matern(1.0, nu=2.5) + WhiteKernel(noise_level=0.05)
        if len(X_tr) > 400:
            rng = np.random.default_rng(seed)
            si = rng.choice(len(X_tr), size=400, replace=False)
            hp = GaussianProcessRegressor(
                kernel=base_kernel, normalize_y=True, n_restarts_optimizer=0, random_state=seed
            )
            hp.fit(X_tr[si], y_tr[si])
            gpr = GaussianProcessRegressor(
                kernel=hp.kernel_, optimizer=None, normalize_y=True, copy_X_train=False, random_state=seed
            )
        else:
            gpr = GaussianProcessRegressor(
                kernel=base_kernel, optimizer="fmin_l_bfgs_b", normalize_y=True, copy_X_train=False, random_state=seed
            )
        gpr.fit(X_tr, y_tr)
        return np.asarray(gpr.predict(X_te), dtype=float)

    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        learning_rate_init=1e-3,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        max_iter=800,
        tol=1e-4,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp.fit(X_tr, y_tr)
    return np.asarray(mlp.predict(X_te), dtype=float)


def _g3_fold_worker(
    X_raw: np.ndarray,
    X_global: np.ndarray | None,
    y_all: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    model_family: str,
    preproc_name: str,
    mode_lbl: str,
    seed: int,
) -> np.ndarray:
    """Execute one preprocessing + model fold cleanly inside worker."""
    if mode_lbl == "clean_within_fold":
        if preproc_name in ("StandardScaler", "MinMaxScaler"):
            sc = StandardScaler() if preproc_name == "StandardScaler" else MinMaxScaler()
            X_tr = sc.fit_transform(X_raw[tr_idx])
            X_te = sc.transform(X_raw[te_idx])
        else:
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_raw[tr_idx])
            X_te_s = sc.transform(X_raw[te_idx])
            imp = SimpleImputer(strategy="median") if preproc_name == "MedianImputer" else KNNImputer(n_neighbors=5)
            X_tr = imp.fit_transform(X_tr_s)
            X_te = imp.transform(X_te_s)
    else:
        assert X_global is not None
        X_tr = X_global[tr_idx]
        X_te = X_global[te_idx]
    return _fit_predict_prescaled(model_family, X_tr, y_all[tr_idx], X_te, seed)


def run_experiment_g3_l12_preprocessing_leakage(
    fac_df: pd.DataFrame | None = None,
    seed: int = RANDOM_SEED,
    n_jobs: int | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Experiment G3: Quantify [L1.2] preprocessing leakage (global scaling & global imputation vs within-fold)."""
    fac_raw = fac_df if fac_df is not None else load_facciorusso(include_xlsx_metadata=True)
    workers = _resolve_n_jobs(n_jobs)
    rows: list[dict[str, Any]] = []

    imp_df = fac_raw.copy()
    imp_df["log10_gamma_l"] = np.log10(np.maximum(imp_df["gamma_l_pct"].to_numpy(dtype=float), 1e-12))
    gv = imp_df["gamma_v_pct"].to_numpy(dtype=float)
    imp_df["log10_gamma_v"] = np.where(np.isnan(gv), np.nan, np.log10(np.maximum(gv, 1e-12)))
    imp_feats = list(DEFAULT_PRETEST_FEATURES) + ["log10_gamma_l", "log10_gamma_v"]

    with Parallel(n_jobs=workers) as parallel:
        for audit_type, feat_label, df_base, feature_cols, preprocs in [
            ("Global Scaling [L1.2a]", "pretest_only", fac_raw, DEFAULT_PRETEST_FEATURES, ("StandardScaler", "MinMaxScaler")),
            ("Global Imputation+Scaling [L1.2b]", "with_gl_gv_real_missingness", imp_df, imp_feats, ("MedianImputer", "KNNImputer_k5")),
        ]:
            for target_col, target_type, sub_df in [
                ("G_Gmax", "g_gmax", df_base.reset_index(drop=True)),
                ("Damping_Ratio_pct", "damping", df_base[df_base["D_is_measured"]].reset_index(drop=True)),
            ]:
                X_raw = prepare_feature_frame(sub_df, feature_cols).to_numpy(dtype=float)
                y_all = sub_df[target_col].to_numpy(dtype=float)
                sids = sub_df["Specimen_ID"].to_numpy()
                gammas = sub_df["Shear_Strain_pct"].to_numpy(dtype=float)

                # Precompute global transforms for leaked mode
                globals_map: dict[str, np.ndarray] = {}
                for p_name in preprocs:
                    if p_name == "StandardScaler":
                        globals_map[p_name] = StandardScaler().fit_transform(X_raw)
                    elif p_name == "MinMaxScaler":
                        globals_map[p_name] = MinMaxScaler().fit_transform(X_raw)
                    else:
                        X_gs = StandardScaler().fit_transform(X_raw)
                        imp = SimpleImputer(strategy="median") if p_name == "MedianImputer" else KNNImputer(n_neighbors=5)
                        globals_map[p_name] = imp.fit_transform(X_gs)

                for rung in ("rung2_site_loso", "rung3_ood_high_stress"):
                    splits = generate_rung_splits(sub_df, rung=rung, seed=seed)
                    eval_idx = np.concatenate([te for _, te in splits])
                    for m_fam in ("GPR", "MLP-Deep"):
                        for p_name in preprocs:
                            mode_res: dict[str, dict[str, Any]] = {}
                            for mode_lbl in ("clean_within_fold", "leaked_global_all_data"):
                                X_g = globals_map[p_name] if mode_lbl == "leaked_global_all_data" else None
                                preds = parallel(
                                    delayed(_g3_fold_worker)(
                                        X_raw, X_g, y_all, tr, te, m_fam, p_name, mode_lbl, seed
                                    )
                                    for tr, te in splits
                                )
                                mode_res[mode_lbl] = evaluate_predictions(
                                    sids[eval_idx], gammas[eval_idx], y_all[eval_idx], np.concatenate(preds), target_type
                                )
                            clean_m, leak_m = mode_res["clean_within_fold"], mode_res["leaked_global_all_data"]
                            for mode_lbl in ("clean_within_fold", "leaked_global_all_data"):
                                m = mode_res[mode_lbl]
                                rows.append(
                                    {
                                        "audit_type": audit_type,
                                        "feature_set": feat_label,
                                        "preprocessor": p_name,
                                        "regime": rung,
                                        "target": target_col,
                                        "model": m_fam,
                                        "mode": mode_lbl,
                                        **m,
                                        "delta_r2_leaked_minus_clean": (leak_m["r2"] - clean_m["r2"]) if mode_lbl == "leaked_global_all_data" else 0.0,
                                        "delta_mae_leaked_minus_clean": (leak_m["mae"] - clean_m["mae"]) if mode_lbl == "leaked_global_all_data" else 0.0,
                                    }
                                )

    out_df = pd.DataFrame(rows)
    if verbose:
        for _, r in out_df[out_df["mode"] == "leaked_global_all_data"].iterrows():
            print(
                f"  [ExpG3:{r['audit_type']}] {r['target']} {r['regime']} {r['model']} ({r['preprocessor']}): "
                f"R2={r['r2']:.4f} (Delta={r['delta_r2_leaked_minus_clean']:+.4f})",
                flush=True,
            )
    return out_df
