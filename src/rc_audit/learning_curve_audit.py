"""Experiment I: Independent site-count learning curve (K = 5..45 sites across 10 seeds)."""

from __future__ import annotations

import pathlib
import time
from typing import Any, Literal

import numpy as np
import pandas as pd

from rc_audit.config import RANDOM_SEED, RESULTS_DIR
from rc_audit.data_loaders import load_ciancimino, load_facciorusso
from rc_audit.external_eval import (
    COMMON_FEATURES_NO_OCR,
    _filter_valid_target_rows,
    harmonize_external_dataframe,
)
from rc_audit.metrics import evaluate_predictions
from rc_audit.models import build_model
from rc_audit.physics import project_specimen_monotonicity

PHASE3_DIR: pathlib.Path = RESULTS_DIR / "phase3"
TargetType = Literal["g_gmax", "damping"]


def run_experiment_i_site_learning_curve(
    k_values: tuple[int, ...] = (5, 10, 15, 20, 30, 40, 45),
    n_seeds: int = 10,
    n_holdout_sites: int = 10,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on nested subsets of K random Facciorusso sites across 10 seeds; evaluate on held-out sites & PoliTO RC."""
    fac_raw = load_facciorusso(include_xlsx_metadata=True)
    cian_pts, _ = load_ciancimino()
    fac_harm, fac_medians = harmonize_external_dataframe(
        fac_raw, "facciorusso", ocr_mode="default_1", freq_mode="default_1hz"
    )
    cian_fg = cian_pts[cian_pts["is_fine_grained"]].copy()
    cian_harm, _ = harmonize_external_dataframe(
        cian_fg, "ciancimino", ocr_mode="default_1", freq_mode="default_1hz", fit_medians=fac_medians
    )

    models_single = [
        "GPR",
        "ExtraTrees",
        "CatBoost",
        "CatBoost-PhysRes-TotalIso",
        "ExtraTrees-PhysRes-TotalIso",
        "LightGBM-PhysRes-TotalIso",
    ]
    report_models = [
        "GPR",
        "ExtraTrees",
        "CatBoost",
        "CatBoost-PhysRes-TotalIso",
        "Ensemble-PhysRes-TotalIso",
    ]

    seed_rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for target_col, target_type in [("G_Gmax", "g_gmax"), ("Damping_Ratio_pct", "damping")]:
        fac_t = _filter_valid_target_rows(fac_harm, target_col, require_measured_flag=(target_type == "damping"))
        rc_t = _filter_valid_target_rows(cian_harm, target_col)
        rc_t = rc_t[rc_t["test_type"] == "RC"].reset_index(drop=True)

        unique_sites = np.array(sorted(fac_t["Site"].unique()))
        assert len(unique_sites) == 55
        assert max(k_values) + n_holdout_sites <= len(unique_sites)

        y_rc = rc_t[target_col].to_numpy(dtype=float)
        sids_rc = rc_t["Specimen_ID"].to_numpy()
        gammas_rc = rc_t["Shear_Strain_pct"].to_numpy(dtype=float)

        for s_idx in range(n_seeds):
            rng = np.random.default_rng(seed + 1000 * s_idx)
            perm = rng.permutation(unique_sites)
            holdout_sites = set(perm[:n_holdout_sites])
            pool_sites = perm[n_holdout_sites:]

            hold_df = fac_t[fac_t["Site"].isin(holdout_sites)].reset_index(drop=True)
            y_hold = hold_df[target_col].to_numpy(dtype=float)
            sids_hold = hold_df["Specimen_ID"].to_numpy()
            gammas_hold = hold_df["Shear_Strain_pct"].to_numpy(dtype=float)

            for k in k_values:
                tr_sites = set(pool_sites[:k])
                assert tr_sites.isdisjoint(holdout_sites)
                tr_df = fac_t[fac_t["Site"].isin(tr_sites)].reset_index(drop=True)
                y_tr = tr_df[target_col].to_numpy(dtype=float)
                assert set(tr_df["Specimen_ID"]).isdisjoint(set(hold_df["Specimen_ID"]))

                hold_preds: dict[str, np.ndarray] = {}
                rc_preds: dict[str, np.ndarray] = {}
                for m_name in models_single:
                    mod = build_model(m_name, target_type=target_type, feature_cols=COMMON_FEATURES_NO_OCR, seed=seed + s_idx)
                    mod.fit(tr_df, y_tr)
                    hold_preds[m_name] = mod.predict(hold_df, specimen_ids=sids_hold, gamma_pct=gammas_hold)
                    rc_preds[m_name] = mod.predict(rc_t, specimen_ids=sids_rc, gamma_pct=gammas_rc)

                hold_preds["Ensemble-PhysRes-TotalIso"] = project_specimen_monotonicity(
                    sids_hold,
                    gammas_hold,
                    0.40 * hold_preds["CatBoost-PhysRes-TotalIso"]
                    + 0.35 * hold_preds["ExtraTrees-PhysRes-TotalIso"]
                    + 0.25 * hold_preds["LightGBM-PhysRes-TotalIso"],
                    target_type,
                )
                rc_preds["Ensemble-PhysRes-TotalIso"] = project_specimen_monotonicity(
                    sids_rc,
                    gammas_rc,
                    0.40 * rc_preds["CatBoost-PhysRes-TotalIso"]
                    + 0.35 * rc_preds["ExtraTrees-PhysRes-TotalIso"]
                    + 0.25 * rc_preds["LightGBM-PhysRes-TotalIso"],
                    target_type,
                )

                for m_name in report_models:
                    for eval_domain, edf, yt, yp, sids_e, g_e in [
                        ("Internal 10-Site Held-Out", hold_df, y_hold, hold_preds[m_name], sids_hold, gammas_hold),
                        ("External PoliTO RC (104)", rc_t, y_rc, rc_preds[m_name], sids_rc, gammas_rc),
                    ]:
                        met = evaluate_predictions(sids_e, g_e, yt, yp, target_type)
                        seed_rows.append(
                            {
                                "target": target_col,
                                "eval_domain": eval_domain,
                                "seed_idx": s_idx,
                                "n_train_sites": int(k),
                                "n_train_curves": int(tr_df["Specimen_ID"].nunique()),
                                "n_train_points": int(len(tr_df)),
                                "model": m_name,
                                **met,
                            }
                        )

    seed_df = pd.DataFrame(seed_rows)
    agg = (
        seed_df.groupby(["target", "eval_domain", "n_train_sites", "model"], sort=False)
        .agg(
            n_seeds=("seed_idx", "count"),
            mean_train_curves=("n_train_curves", "mean"),
            mean_train_points=("n_train_points", "mean"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            r2_median=("r2", "median"),
            r2_q25=("r2", lambda s: float(np.quantile(s, 0.25))),
            r2_q75=("r2", lambda s: float(np.quantile(s, 0.75))),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            mono_curve_violation_mean=("mono_curve_violation_pct", "mean"),
        )
        .reset_index()
    )
    if verbose:
        print(f"  [ExpI] Completed {n_seeds} seeds x {len(k_values)} K values in {time.perf_counter()-t_all:.1f}s", flush=True)
        for k_show in (5, 15, 45):
            sub = agg[(agg["target"] == "Damping_Ratio_pct") & (agg["n_train_sites"] == k_show) & (agg["eval_domain"] == "Internal 10-Site Held-Out")]
            summary_str = " | ".join(f"{r['model']}={r['r2_mean']:.3f}+-{r['r2_std']:.3f}" for _, r in sub.iterrows())
            print(f"  [ExpI:Damping:Internal K={k_show:2d}] {summary_str}", flush=True)
    return agg, seed_df
