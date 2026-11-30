import numpy as np

from rc_audit.config import RANDOM_SEED
from rc_audit.data_loaders import load_facciorusso
from rc_audit.leakage_ladder import EXPERIMENT_A_MODELS, generate_rung_splits, run_oof_evaluation
from rc_audit.metrics import monotonicity_violation_rate


def test_all_physics_residual_models_guarantee_zero_monotonicity_violations():
    df = load_facciorusso(include_xlsx_metadata=True)
    # Deterministic subset of 10 specimens (~170 rows) across 2 splits for fast unit verification
    keep_specs = sorted(df["Specimen_ID"].unique())[:10]
    sub = df[df["Specimen_ID"].isin(keep_specs)].reset_index(drop=True)
    splits = generate_rung_splits(sub, rung="rung1_specimen_gkf", seed=RANDOM_SEED)

    phys_models = [
        "Exact Darendeli (2001)",
        "Zhang et al. (2005) — Quaternary",
        "Ishibashi & Zhang (1993)",
        "LightGBM-PhysRes",
        "XGBoost-PhysRes",
        "ExtraTrees-PhysRes",
        "CatBoost-PhysRes",
        "Physics-Constrained Ensemble",
    ]
    for target_col, target_type in [("G_Gmax", "g_gmax"), ("Damping_Ratio_pct", "damping")]:
        t_df = sub if target_type == "g_gmax" else sub[sub["D_is_measured"]].reset_index(drop=True)
        t_splits = generate_rung_splits(t_df, rung="rung1_specimen_gkf", seed=RANDOM_SEED)[:2]
        summary_df, oof_df = run_oof_evaluation(
            df=t_df,
            target_col=target_col,
            target_type=target_type,
            splits=t_splits,
            model_names=phys_models,
            seed=RANDOM_SEED,
        )
        assert (summary_df["mono_pair_violation_pct"] == 0.0).all()
        assert (summary_df["mono_curve_violation_pct"] == 0.0).all()

        # Verify directly on raw OOF predictions
        sids = oof_df["Specimen_ID"].to_numpy()
        gammas = oof_df["Shear_Strain_pct"].to_numpy(dtype=float)
        for m in phys_models:
            rates = monotonicity_violation_rate(
                sids, gammas, oof_df[f"pred__{m}"].to_numpy(dtype=float), target_type=target_type
            )
            assert rates["pair_violation_pct"] == 0.0
            assert rates["curve_violation_pct"] == 0.0


def test_experiment_a_model_catalog_fits_cleanly():
    df = load_facciorusso(include_xlsx_metadata=True)
    keep_specs = sorted(df["Specimen_ID"].unique())[:6]
    sub = df[df["Specimen_ID"].isin(keep_specs)].reset_index(drop=True)
    splits = generate_rung_splits(sub, rung="rung0_row_random", seed=RANDOM_SEED)[:1]
    summary_df, _ = run_oof_evaluation(
        df=sub,
        target_col="G_Gmax",
        target_type="g_gmax",
        splits=splits,
        model_names=EXPERIMENT_A_MODELS,
        seed=RANDOM_SEED,
    )
    assert len(summary_df) == len(EXPERIMENT_A_MODELS)
    assert np.all(np.isfinite(summary_df["r2"].to_numpy(dtype=float)))
