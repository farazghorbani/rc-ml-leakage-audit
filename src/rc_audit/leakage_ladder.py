"""Controlled multi-layer data leakage experiments (Experiments A, B1, B2, and C)."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut

from rc_audit.config import RANDOM_SEED
from rc_audit.metrics import evaluate_predictions
from rc_audit.models import DEFAULT_PRETEST_FEATURES, PHYS_TOTAL_ISO_MODELS, build_model
from rc_audit.physics import project_specimen_monotonicity

TargetType = Literal["g_gmax", "damping", "g_mpa"]


def generate_rung_splits(
    df: pd.DataFrame,
    rung: str,
    seed: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate deterministic train/test index pairs for each validation rung."""
    n = len(df)
    idx = np.arange(n)

    if rung == "rung0_row_random":
        splitter = KFold(n_splits=5, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in splitter.split(idx)]

    if rung == "row_random_10fold":
        splitter = KFold(n_splits=10, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in splitter.split(idx)]

    if rung == "rung1_specimen_gkf":
        splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        groups = df["Specimen_ID"].to_numpy()
        splits = [(tr, te) for tr, te in splitter.split(idx, groups=groups)]
        for tr, te in splits:
            assert set(df.iloc[tr]["Specimen_ID"]).isdisjoint(set(df.iloc[te]["Specimen_ID"]))
        return splits

    if rung in ("rung2_site_loso", "site_loso"):
        splitter = LeaveOneGroupOut()
        groups = df["Site"].to_numpy()
        splits = [(tr, te) for tr, te in splitter.split(idx, groups=groups)]
        for tr, te in splits:
            assert set(df.iloc[tr]["Site"]).isdisjoint(set(df.iloc[te]["Site"]))
            assert set(df.iloc[tr]["Specimen_ID"]).isdisjoint(set(df.iloc[te]["Specimen_ID"]))
        return splits

    if rung == "rung3_ood_high_stress":
        test_mask = df["Confining_Pressure_kPa"].to_numpy(dtype=float) > 250.0
    elif rung == "rung3_ood_high_pi":
        test_mask = df["PI_pct"].to_numpy(dtype=float) > 30.0
    else:
        raise ValueError(f"Unknown rung name: {rung!r}")

    test_sites = set(df.loc[test_mask, "Site"])
    train_mask = (~test_mask) & (~df["Site"].isin(test_sites))
    tr_idx = np.flatnonzero(train_mask)
    te_idx = np.flatnonzero(test_mask)
    assert set(df.iloc[tr_idx]["Site"]).isdisjoint(set(df.iloc[te_idx]["Site"]))
    assert set(df.iloc[tr_idx]["Specimen_ID"]).isdisjoint(set(df.iloc[te_idx]["Specimen_ID"]))
    return [(tr_idx, te_idx)]


def run_oof_evaluation(
    df: pd.DataFrame,
    target_col: str,
    target_type: TargetType,
    splits: list[tuple[np.ndarray, np.ndarray]],
    model_names: list[str],
    feature_cols: list[str] | None = None,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
    context_label: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run matched-split out-of-fold evaluation for a list of models."""
    y_all = df[target_col].to_numpy(dtype=float)
    sid_col = "Specimen_ID" if "Specimen_ID" in df.columns else "curve_id"
    gamma_col = "Shear_Strain_pct" if "Shear_Strain_pct" in df.columns else "gamma_pct"
    sids_all = df[sid_col].to_numpy()
    gamma_all = df[gamma_col].to_numpy(dtype=float)

    eval_indices = np.concatenate([te for _, te in splits])
    keep_meta_cols = [c for c in [sid_col, "Site", gamma_col, "Confining_Pressure_kPa", "p_eff_kpa", "PI_pct"] if c in df.columns]
    oof_frame = df.iloc[eval_indices][keep_meta_cols + [target_col]].copy()
    if "D_is_measured" in df.columns:
        oof_frame["D_is_measured"] = df.iloc[eval_indices]["D_is_measured"].to_numpy()
    oof_frame = oof_frame.rename(columns={target_col: "y_true"})

    summary_rows: list[dict[str, Any]] = []
    cached_preds: dict[str, np.ndarray] = {}
    for name in model_names:
        t0 = time.perf_counter()
        if (
            name == "Physics-Constrained Ensemble"
            and all(
                k in cached_preds
                for k in ("CatBoost-PhysRes", "ExtraTrees-PhysRes", "LightGBM-PhysRes")
            )
        ):
            paradigm = "Physics-Residual + Monotonic"
            blend = (
                0.40 * cached_preds["CatBoost-PhysRes"]
                + 0.35 * cached_preds["ExtraTrees-PhysRes"]
                + 0.25 * cached_preds["LightGBM-PhysRes"]
            )
            y_pred_eval = project_specimen_monotonicity(
                sids_all[eval_indices], gamma_all[eval_indices], blend, target_type
            )
        elif (
            name == "Ensemble-PhysRes-TotalIso"
            and all(
                k in cached_preds
                for k in (
                    "CatBoost-PhysRes-TotalIso",
                    "ExtraTrees-PhysRes-TotalIso",
                    "LightGBM-PhysRes-TotalIso",
                )
            )
        ):
            paradigm = "Physics-Residual + Total Isotonic"
            blend = (
                0.40 * cached_preds["CatBoost-PhysRes-TotalIso"]
                + 0.35 * cached_preds["ExtraTrees-PhysRes-TotalIso"]
                + 0.25 * cached_preds["LightGBM-PhysRes-TotalIso"]
            )
            y_pred_eval = project_specimen_monotonicity(
                sids_all[eval_indices], gamma_all[eval_indices], blend, target_type
            )
        else:
            preds_chunks: list[np.ndarray] = []
            paradigm = None
            for tr_idx, te_idx in splits:
                tr_df = df.iloc[tr_idx]
                te_df = df.iloc[te_idx]
                model = build_model(
                    name, target_type=target_type, feature_cols=feature_cols, seed=seed
                )
                paradigm = model.paradigm
                model.fit(tr_df, y_all[tr_idx])
                pred = model.predict(
                    te_df,
                    specimen_ids=sids_all[te_idx],
                    gamma_pct=gamma_all[te_idx],
                )
                preds_chunks.append(pred)
            y_pred_eval = np.concatenate(preds_chunks)

        cached_preds[name] = y_pred_eval
        oof_frame[f"pred__{name}"] = y_pred_eval

        metrics = evaluate_predictions(
            specimen_ids=sids_all[eval_indices],
            gamma_pct=gamma_all[eval_indices],
            y_true=y_all[eval_indices],
            y_pred=y_pred_eval,
            target_type=target_type,
        )
        if verbose:
            print(
                f"  [{context_label}] {name:30s} | R2={metrics['r2']:.4f} | MAE={metrics['mae']:.4f} | MonoPair={metrics['mono_pair_violation_pct']:.2f}% | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        summary_rows.append(
            {
                "model": name,
                "paradigm": paradigm,
                "target": target_col,
                "target_type": target_type,
                "n_folds": len(splits),
                **metrics,
            }
        )

    return pd.DataFrame(summary_rows), oof_frame


EXPERIMENT_A_MODELS: list[str] = [
    "Exact Darendeli (2001)",
    "Zhang et al. (2005) — Quaternary",
    "Ishibashi & Zhang (1993)",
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


def _add_rung_rankings(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Assign R^2 ranks within each (target, rung) across all models and across learned ML models."""
    out = summary_df.copy()
    out["rank_all"] = out.groupby(["target", "rung"])["r2"].rank(ascending=False, method="min").astype(int)
    ml_mask = out["paradigm"] != "Analytical Baseline"
    out["rank_ml"] = pd.NA
    out.loc[ml_mask, "rank_ml"] = (
        out[ml_mask].groupby(["target", "rung"])["r2"].rank(ascending=False, method="min").astype(int)
    )
    return out


def compute_model_selection_reversal(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Quantify rank inversion and R^2 collapse between Rung 0 and Rung 1/2/3."""
    ml = summary_df[summary_df["paradigm"] != "Analytical Baseline"].copy()
    piv_r2 = ml.pivot(index=["target", "model", "paradigm"], columns="rung", values="r2")
    piv_rk = ml.pivot(index=["target", "model", "paradigm"], columns="rung", values="rank_ml")

    records: list[dict[str, Any]] = []
    for key in piv_r2.index:
        target, model, paradigm = key
        r0_r2 = float(piv_r2.loc[key, "rung0_row_random"])
        r1_r2 = float(piv_r2.loc[key, "rung1_specimen_gkf"])
        r2_r2 = float(piv_r2.loc[key, "rung2_site_loso"])
        r3s_r2 = float(piv_r2.loc[key, "rung3_ood_high_stress"])
        r3p_r2 = float(piv_r2.loc[key, "rung3_ood_high_pi"])

        rk0 = int(piv_rk.loc[key, "rung0_row_random"])
        rk1 = int(piv_rk.loc[key, "rung1_specimen_gkf"])
        rk2 = int(piv_rk.loc[key, "rung2_site_loso"])
        rk3s = int(piv_rk.loc[key, "rung3_ood_high_stress"])
        rk3p = int(piv_rk.loc[key, "rung3_ood_high_pi"])

        records.append(
            {
                "target": target,
                "model": model,
                "paradigm": paradigm,
                "r2_rung0": r0_r2,
                "r2_rung1": r1_r2,
                "r2_rung2": r2_r2,
                "r2_rung3_stress": r3s_r2,
                "r2_rung3_pi": r3p_r2,
                "r2_drop_r0_to_r2": r0_r2 - r2_r2,
                "rank_rung0": rk0,
                "rank_rung1": rk1,
                "rank_rung2": rk2,
                "rank_rung3_stress": rk3s,
                "rank_rung3_pi": rk3p,
                "rank_shift_r0_to_r2": rk0 - rk2,  # positive = improved rank under site-disjoint evaluation
                "rank_shift_r0_to_r3_stress": rk0 - rk3s,
                "rank_shift_r0_to_r3_pi": rk0 - rk3p,
            }
        )
    return pd.DataFrame(records).sort_values(["target", "rank_rung2"]).reset_index(drop=True)


def run_experiment_a(
    df: pd.DataFrame,
    model_names: list[str] | None = None,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    """Run Experiment A across all 4 validation rungs and both targets (G/Gmax and measured D)."""
    models = model_names or EXPERIMENT_A_MODELS
    rungs = [
        "rung0_row_random",
        "rung1_specimen_gkf",
        "rung2_site_loso",
        "rung3_ood_high_stress",
        "rung3_ood_high_pi",
    ]
    targets: list[tuple[str, TargetType, pd.DataFrame]] = [
        ("G_Gmax", "g_gmax", df.reset_index(drop=True)),
        ("Damping_Ratio_pct", "damping", df[df["D_is_measured"]].reset_index(drop=True)),
    ]

    all_rows: list[pd.DataFrame] = []
    oof_store: dict[tuple[str, str], pd.DataFrame] = {}

    for target_col, target_type, sub_df in targets:
        for rung in rungs:
            splits = generate_rung_splits(sub_df, rung=rung, seed=seed)
            res_df, oof_df = run_oof_evaluation(
                df=sub_df,
                target_col=target_col,
                target_type=target_type,
                splits=splits,
                model_names=models,
                feature_cols=DEFAULT_PRETEST_FEATURES,
                seed=seed,
                verbose=verbose,
                context_label=f"ExpA:{target_col}:{rung}",
            )
            res_df["rung"] = rung
            all_rows.append(res_df)
            oof_store[(target_col, rung)] = oof_df

    summary_df = _add_rung_rankings(pd.concat(all_rows, ignore_index=True))
    reversal_df = compute_model_selection_reversal(summary_df)
    return summary_df, reversal_df, oof_store


def run_experiment_b1_threshold_leakage(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> pd.DataFrame:
    """Reproduce Almarzooqi et al. (2025) [L2] threshold leakage on the 132 complete-(gl, gv) specimens."""
    sub = df[df["gamma_l_pct"].notna() & df["gamma_v_pct"].notna()].reset_index(drop=True).copy()
    sub["log10_gamma_l"] = np.log10(np.maximum(sub["gamma_l_pct"].to_numpy(dtype=float), 1e-12))
    sub["log10_gamma_v"] = np.log10(np.maximum(sub["gamma_v_pct"].to_numpy(dtype=float), 1e-12))

    sub_d = sub[sub["D_is_measured"]].reset_index(drop=True)
    targets: list[tuple[str, TargetType, pd.DataFrame]] = [
        ("Shear_Modulus_MPa", "g_mpa", sub),
        ("G_Gmax", "g_gmax", sub),
        ("Damping_Ratio_pct", "damping", sub_d),
    ]
    feature_sets = {
        "pretest_only": list(DEFAULT_PRETEST_FEATURES),
        "with_posttest_thresholds_L2": list(DEFAULT_PRETEST_FEATURES) + ["log10_gamma_l", "log10_gamma_v"],
    }
    models = ["GPR", "BaggedTrees", "CatBoost"]
    regimes = ["row_random_10fold", "site_loso"]

    rows: list[pd.DataFrame] = []
    for target_col, target_type, t_df in targets:
        for regime in regimes:
            splits = generate_rung_splits(t_df, rung=regime, seed=seed)
            for feat_name, fcols in feature_sets.items():
                res_df, _ = run_oof_evaluation(
                    df=t_df,
                    target_col=target_col,
                    target_type=target_type,
                    splits=splits,
                    model_names=models,
                    feature_cols=fcols,
                    seed=seed,
                    verbose=verbose,
                    context_label=f"ExpB1:{target_col}:{regime}:{feat_name}",
                )
                res_df["regime"] = regime
                res_df["feature_set"] = feat_name
                res_df["n_specimens"] = int(t_df["Specimen_ID"].nunique())
                res_df["n_sites"] = int(t_df["Site"].nunique())
                rows.append(res_df)
    return pd.concat(rows, ignore_index=True)


def run_experiment_b2_damping_ggmax_leakage(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> pd.DataFrame:
    """Audit Lendo-Siwicka (2023) / Borderon (2025b) damping leakage using lab-measured G/Gmax."""
    d_meas = df[df["D_is_measured"]].reset_index(drop=True)
    feature_sets = {
        "pretest_only": list(DEFAULT_PRETEST_FEATURES),
        "with_lab_GGmax_L2": list(DEFAULT_PRETEST_FEATURES) + ["G_Gmax"],
    }
    models = ["GPR", "BaggedTrees", "ExtraTrees", "LightGBM", "XGBoost", "CatBoost"]
    regimes = ["rung0_row_random", "rung2_site_loso"]

    rows: list[pd.DataFrame] = []
    for regime in regimes:
        splits = generate_rung_splits(d_meas, rung=regime, seed=seed)
        for feat_name, fcols in feature_sets.items():
            res_df, _ = run_oof_evaluation(
                df=d_meas,
                target_col="Damping_Ratio_pct",
                target_type="damping",
                splits=splits,
                model_names=models,
                feature_cols=fcols,
                seed=seed,
                verbose=verbose,
                context_label=f"ExpB2:{regime}:{feat_name}",
            )
            res_df["regime"] = regime
            res_df["feature_set"] = feat_name
            rows.append(res_df)
    return pd.concat(rows, ignore_index=True)


def run_experiment_c_backfilled_damping(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> pd.DataFrame:
    """Audit target-artifact inflation from 190 backfilled small-strain damping rows."""
    df_all = df.reset_index(drop=True)
    models = [
        "Exact Darendeli (2001)",
        "CatBoost",
        "LightGBM",
        "CatBoost-PhysRes",
        "ExtraTrees-PhysRes",
        "LightGBM-PhysRes",
        "Physics-Constrained Ensemble",
    ]
    regimes = ["rung1_specimen_gkf", "rung2_site_loso"]
    records: list[dict[str, Any]] = []

    for regime in regimes:
        splits = generate_rung_splits(df_all, rung=regime, seed=seed)
        eval_indices = np.concatenate([te for _, te in splits])
        eval_base = df_all.iloc[eval_indices].copy()
        for train_filter in ("all_2863", "measured_only_2673"):
            cached_preds: dict[str, np.ndarray] = {}
            for name in models:
                t0 = time.perf_counter()
                if (
                    name == "Physics-Constrained Ensemble"
                    and all(
                        k in cached_preds
                        for k in ("CatBoost-PhysRes", "ExtraTrees-PhysRes", "LightGBM-PhysRes")
                    )
                ):
                    paradigm = "Physics-Residual + Monotonic"
                    blend = (
                        0.40 * cached_preds["CatBoost-PhysRes"]
                        + 0.35 * cached_preds["ExtraTrees-PhysRes"]
                        + 0.25 * cached_preds["LightGBM-PhysRes"]
                    )
                    y_pred_eval = project_specimen_monotonicity(
                        eval_base["Specimen_ID"].to_numpy(),
                        eval_base["Shear_Strain_pct"].to_numpy(dtype=float),
                        blend,
                        "damping",
                    )
                else:
                    preds_chunks: list[np.ndarray] = []
                    paradigm = None
                    for tr_idx, te_idx in splits:
                        tr_df = df_all.iloc[tr_idx]
                        if train_filter == "measured_only_2673":
                            tr_df = tr_df[tr_df["D_is_measured"]]
                        te_df = df_all.iloc[te_idx]
                        model = build_model(
                            name, target_type="damping", feature_cols=DEFAULT_PRETEST_FEATURES, seed=seed
                        )
                        paradigm = model.paradigm
                        model.fit(tr_df, tr_df["Damping_Ratio_pct"].to_numpy(dtype=float))
                        pred = model.predict(
                            te_df,
                            specimen_ids=te_df["Specimen_ID"].to_numpy(),
                            gamma_pct=te_df["Shear_Strain_pct"].to_numpy(dtype=float),
                        )
                        preds_chunks.append(pred)
                    y_pred_eval = np.concatenate(preds_chunks)

                cached_preds[name] = y_pred_eval
                eval_df = eval_base.copy()
                eval_df["y_pred"] = y_pred_eval

                slices = [
                    ("all_points_incl_backfill", np.ones(len(eval_df), dtype=bool)),
                    ("measured_only", eval_df["D_is_measured"].to_numpy(dtype=bool)),
                    (
                        "small_strain_all_lt_1e-3",
                        (eval_df["Shear_Strain_pct"] < 1e-3).to_numpy(dtype=bool),
                    ),
                    (
                        "small_strain_measured_lt_1e-3",
                        ((eval_df["Shear_Strain_pct"] < 1e-3) & eval_df["D_is_measured"]).to_numpy(
                            dtype=bool
                        ),
                    ),
                    (
                        "backfilled_190_only",
                        (~eval_df["D_is_measured"]).to_numpy(dtype=bool),
                    ),
                ]
                for slice_name, mask in slices:
                    if int(mask.sum()) < 5:
                        continue
                    sub_eval = eval_df.loc[mask]
                    m = evaluate_predictions(
                        specimen_ids=sub_eval["Specimen_ID"].to_numpy(),
                        gamma_pct=sub_eval["Shear_Strain_pct"].to_numpy(dtype=float),
                        y_true=sub_eval["Damping_Ratio_pct"].to_numpy(dtype=float),
                        y_pred=sub_eval["y_pred"].to_numpy(dtype=float),
                        target_type="damping",
                    )
                    records.append(
                        {
                            "regime": regime,
                            "model": name,
                            "paradigm": paradigm,
                            "train_set": train_filter,
                            "eval_slice": slice_name,
                            **m,
                        }
                    )
                if verbose:
                    print(
                        f"  [ExpC:{regime}:{train_filter}] {name:30s} | {time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

    return pd.DataFrame(records)


def _infer_family_and_variant(model_name: str) -> tuple[str, str]:
    """Map model name into standardized (family, variant) for Experiment A2."""
    if model_name == "Physics-Constrained Ensemble":
        return "Ensemble", "PhysRes-MonoResid"
    if model_name == "Ensemble-PhysRes-TotalIso":
        return "Ensemble", "PhysRes-TotalIso"
    if model_name.endswith("-PhysRes-TotalIso"):
        return model_name.replace("-PhysRes-TotalIso", ""), "PhysRes-TotalIso"
    if model_name.endswith("-PhysRes"):
        return model_name.replace("-PhysRes", ""), "PhysRes-MonoResid"
    return model_name, "Direct Black-Box"


def run_experiment_a2_physres_ablation(
    df: pd.DataFrame,
    existing_summary_df: pd.DataFrame | None = None,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
    return_oof: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    """Run matched ablation comparing Direct Black-Box, PhysRes-MonoResid, and PhysRes-TotalIso."""
    rungs = [
        "rung1_specimen_gkf",
        "rung2_site_loso",
        "rung3_ood_high_stress",
        "rung3_ood_high_pi",
    ]
    targets: list[tuple[str, TargetType, pd.DataFrame]] = [
        ("G_Gmax", "g_gmax", df.reset_index(drop=True)),
        ("Damping_Ratio_pct", "damping", df[df["D_is_measured"]].reset_index(drop=True)),
    ]
    baseline_names = [
        "LightGBM",
        "XGBoost",
        "ExtraTrees",
        "CatBoost",
        "LightGBM-PhysRes",
        "XGBoost-PhysRes",
        "ExtraTrees-PhysRes",
        "CatBoost-PhysRes",
        "Physics-Constrained Ensemble",
    ]

    rows: list[pd.DataFrame] = []
    oof_store: dict[tuple[str, str], pd.DataFrame] = {}
    if existing_summary_df is not None:
        base_sub = existing_summary_df[
            existing_summary_df["rung"].isin(rungs)
            & existing_summary_df["model"].isin(baseline_names)
        ].copy()
        expected_n = len(rungs) * len(targets) * len(baseline_names)
        if len(base_sub) != expected_n:
            raise ValueError(
                f"Expected {expected_n} matched baseline rows in existing_summary_df, got {len(base_sub)}"
            )
        rows.append(base_sub)
        models_to_run = list(PHYS_TOTAL_ISO_MODELS)
    else:
        models_to_run = baseline_names + list(PHYS_TOTAL_ISO_MODELS)

    for target_col, target_type, sub_df in targets:
        for rung in rungs:
            splits = generate_rung_splits(sub_df, rung=rung, seed=seed)
            res_df, oof_df = run_oof_evaluation(
                df=sub_df,
                target_col=target_col,
                target_type=target_type,
                splits=splits,
                model_names=models_to_run,
                feature_cols=DEFAULT_PRETEST_FEATURES,
                seed=seed,
                verbose=verbose,
                context_label=f"ExpA2:{target_col}:{rung}",
            )
            res_df["rung"] = rung
            rows.append(res_df)
            oof_store[(target_col, rung)] = oof_df

    combined = pd.concat(rows, ignore_index=True)
    fam_var = combined["model"].apply(_infer_family_and_variant)
    combined["family"] = [fv[0] for fv in fam_var]
    combined["variant"] = [fv[1] for fv in fam_var]

    # Strict zero-violation assertion for PhysRes-TotalIso
    total_iso_rows = combined[combined["variant"] == "PhysRes-TotalIso"]
    assert (total_iso_rows["mono_pair_violation_pct"] == 0.0).all()
    assert (total_iso_rows["mono_curve_violation_pct"] == 0.0).all()

    # Attach paired delta R^2 vs Direct Black-Box and PhysRes-MonoResid within each (target, rung, family)
    piv = combined.pivot(index=["target", "rung", "family"], columns="variant", values="r2")
    direct_map = piv.get("Direct Black-Box", pd.Series(dtype=float)).to_dict()
    mono_map = piv.get("PhysRes-MonoResid", pd.Series(dtype=float)).to_dict()
    combined["delta_r2_vs_direct"] = [
        r2 - direct_map.get((t, r, f), float("nan"))
        for r2, t, r, f in zip(combined["r2"], combined["target"], combined["rung"], combined["family"])
    ]
    combined["delta_r2_vs_monoresid"] = [
        r2 - mono_map.get((t, r, f), float("nan"))
        for r2, t, r, f in zip(combined["r2"], combined["target"], combined["rung"], combined["family"])
    ]

    variant_order = {"Direct Black-Box": 0, "PhysRes-MonoResid": 1, "PhysRes-TotalIso": 2}
    combined["_vord"] = combined["variant"].map(variant_order)
    combined = (
        combined.sort_values(["target", "rung", "family", "_vord"])
        .drop(columns=["_vord"])
        .reset_index(drop=True)
    )
    if return_oof:
        return combined, oof_store
    return combined
