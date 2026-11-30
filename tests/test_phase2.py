"""Phase 2 TDD tests: PhysRes-TotalIso, Layer 4 CQR UQ bounds, and Layer 5 external R3-LAB masks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rc_audit.config import RANDOM_SEED
from rc_audit.data_loaders import load_ciancimino, load_facciorusso, load_gaudiosi
from rc_audit.leakage_ladder import generate_rung_splits, run_oof_evaluation
from rc_audit.metrics import monotonicity_violation_rate
from rc_audit.models import PHYS_TOTAL_ISO_MODELS, build_model


def test_physres_total_iso_zero_monotonicity_and_bounds():
    """PhysRes-TotalIso must train unconstrained residuals then guarantee 0.00% monotonicity violations."""
    df = load_facciorusso(include_xlsx_metadata=True)
    keep_specs = sorted(df["Specimen_ID"].unique())[:10]
    sub = df[df["Specimen_ID"].isin(keep_specs)].reset_index(drop=True)

    for target_col, target_type in [("G_Gmax", "g_gmax"), ("Damping_Ratio_pct", "damping")]:
        t_df = sub if target_type == "g_gmax" else sub[sub["D_is_measured"]].reset_index(drop=True)
        splits = generate_rung_splits(t_df, rung="rung1_specimen_gkf", seed=RANDOM_SEED)[:2]
        summary_df, oof_df = run_oof_evaluation(
            df=t_df,
            target_col=target_col,
            target_type=target_type,
            splits=splits,
            model_names=PHYS_TOTAL_ISO_MODELS,
            seed=RANDOM_SEED,
        )
        assert len(summary_df) == len(PHYS_TOTAL_ISO_MODELS)
        assert (summary_df["mono_pair_violation_pct"] == 0.0).all()
        assert (summary_df["mono_curve_violation_pct"] == 0.0).all()

        sids = oof_df["Specimen_ID"].to_numpy()
        gammas = oof_df["Shear_Strain_pct"].to_numpy(dtype=float)
        for m in PHYS_TOTAL_ISO_MODELS:
            preds = oof_df[f"pred__{m}"].to_numpy(dtype=float)
            assert np.all(np.isfinite(preds))
            if target_type == "g_gmax":
                assert np.all((preds >= 0.0) & (preds <= 1.0))
            else:
                assert np.all(preds >= 0.0)
            rates = monotonicity_violation_rate(sids, gammas, preds, target_type=target_type)
            assert rates["pair_violation_pct"] == 0.0
            assert rates["curve_violation_pct"] == 0.0

    # Verify determinism with seed=42
    m1 = build_model("CatBoost-PhysRes-TotalIso", target_type="damping", seed=RANDOM_SEED)
    m2 = build_model("CatBoost-PhysRes-TotalIso", target_type="damping", seed=RANDOM_SEED)
    d_df = sub[sub["D_is_measured"]].reset_index(drop=True)
    m1.fit(d_df, d_df["Damping_Ratio_pct"].to_numpy(dtype=float))
    m2.fit(d_df, d_df["Damping_Ratio_pct"].to_numpy(dtype=float))
    p1 = m1.predict(d_df)
    p2 = m2.predict(d_df)
    np.testing.assert_allclose(p1, p2, atol=1e-12)


def test_three_way_site_splits_and_scaled_cqr_invariants():
    """Experiment D must enforce disjoint 3-way site splits and 0.00% monotonic CQR bounds."""
    from rc_audit.uq import fit_predict_scaled_cqr, generate_three_way_site_splits

    df = load_facciorusso(include_xlsx_metadata=True)
    # Use 15 sites (~25 curves) for fast deterministic test
    keep_sites = sorted(df["Site"].unique())[:15]
    sub = df[df["Site"].isin(keep_sites)].reset_index(drop=True)

    splits = generate_three_way_site_splits(sub, n_splits=3, n_repeats=2, cal_frac=0.25, seed=RANDOM_SEED)
    assert len(splits) == 6
    for sp in splits:
        s_tr = set(sub.iloc[sp["proper_train_idx"]]["Site"])
        s_ca = set(sub.iloc[sp["cal_idx"]]["Site"])
        s_te = set(sub.iloc[sp["test_idx"]]["Site"])
        assert s_tr and s_ca and s_te
        assert s_tr.isdisjoint(s_ca)
        assert s_tr.isdisjoint(s_te)
        assert s_ca.isdisjoint(s_te)
        assert s_tr | s_ca | s_te == set(sub["Site"])

        sp_tr = set(sub.iloc[sp["proper_train_idx"]]["Specimen_ID"])
        sp_ca = set(sub.iloc[sp["cal_idx"]]["Specimen_ID"])
        sp_te = set(sub.iloc[sp["test_idx"]]["Specimen_ID"])
        assert sp_tr.isdisjoint(sp_ca)
        assert sp_tr.isdisjoint(sp_te)
        assert sp_ca.isdisjoint(sp_te)

    from rc_audit.uq import fit_predict_additive_cqr

    sp0 = splits[0]
    for target_col, target_type in [("G_Gmax", "g_gmax"), ("Damping_Ratio_pct", "damping")]:
        tr_df = sub.iloc[sp0["proper_train_idx"]].reset_index(drop=True)
        ca_df = sub.iloc[sp0["cal_idx"]].reset_index(drop=True)
        te_df = sub.iloc[sp0["test_idx"]].reset_index(drop=True)
        if target_type == "damping":
            tr_df = tr_df[tr_df["D_is_measured"]].reset_index(drop=True)
            ca_df = ca_df[ca_df["D_is_measured"]].reset_index(drop=True)
            te_df = te_df[te_df["D_is_measured"]].reset_index(drop=True)

        lo, hi, scales = fit_predict_scaled_cqr(
            train_df=tr_df,
            y_train=tr_df[target_col].to_numpy(dtype=float),
            cal_df=ca_df,
            y_cal=ca_df[target_col].to_numpy(dtype=float),
            test_df=te_df,
            target_type=target_type,
            alpha=0.05,
            seed=RANDOM_SEED,
        )
        assert np.all(scales > 0.0)
        lo_a, hi_a = fit_predict_additive_cqr(
            train_df=tr_df,
            y_train=tr_df[target_col].to_numpy(dtype=float),
            cal_df=ca_df,
            y_cal=ca_df[target_col].to_numpy(dtype=float),
            test_df=te_df,
            target_type=target_type,
            alpha=0.05,
            seed=RANDOM_SEED,
        )

        sids = te_df["Specimen_ID"].to_numpy()
        gammas = te_df["Shear_Strain_pct"].to_numpy(dtype=float)
        for lo_b, hi_b in [(lo, hi), (lo_a, hi_a)]:
            assert lo_b.shape == hi_b.shape == (len(te_df),)
            assert np.all(np.isfinite(lo_b)) and np.all(np.isfinite(hi_b))
            assert np.all(lo_b <= hi_b + 1e-12)
            if target_type == "g_gmax":
                assert np.all((lo_b >= 0.0) & (hi_b <= 1.0))
            else:
                assert np.all(lo_b >= 0.0)
            lo_mono = monotonicity_violation_rate(sids, gammas, lo_b, target_type=target_type)
            hi_mono = monotonicity_violation_rate(sids, gammas, hi_b, target_type=target_type)
            assert lo_mono["pair_violation_pct"] == 0.0
            assert lo_mono["curve_violation_pct"] == 0.0
            assert hi_mono["pair_violation_pct"] == 0.0
            assert hi_mono["curve_violation_pct"] == 0.0


def test_external_harmonization_and_gaudiosi_clean_masks():
    """Experiment E harmonization must eliminate zero-overlap confusion and apply missing-OCR rules cleanly."""
    from rc_audit.external_eval import (
        COMMON_FEATURES_NO_OCR,
        build_clean_gaudiosi_masks,
        harmonize_external_dataframe,
    )

    fac = load_facciorusso(include_xlsx_metadata=True)
    c_pts, c_cur = load_ciancimino()
    g_pts, g_cur, _ = load_gaudiosi()
    g_dedup = pd.read_csv("results/gaudiosi_curves_dedup.csv")

    fac_h, fac_medians = harmonize_external_dataframe(fac, "facciorusso", ocr_mode="default_1")
    assert set(COMMON_FEATURES_NO_OCR).issubset(fac_h.columns)
    assert np.all(fac_h["OCR_darendeli"] == 1.0)

    # Check UnitWeight conversion matches Facciorusso density
    np.testing.assert_allclose(fac_h["UnitWeight_kN_m3"], fac["Density_Mg_m3"] * 9.80665, rtol=1e-6)

    # Verify Ciancimino PoliTO RC count & 252_POLITO exclusion
    rc_fg = c_pts[(c_pts["is_fine_grained"]) & (c_pts["test_type"] == "RC")].copy()
    assert rc_fg["Specimen_ID"].nunique() == 104
    assert "252_POLITO" in set(rc_fg["Specimen_ID"])
    rc_h, _ = harmonize_external_dataframe(rc_fg, "ciancimino", ocr_mode="default_1", fit_medians=fac_medians)
    for col in COMMON_FEATURES_NO_OCR:
        assert rc_h[col].notna().all(), f"NaN found in harmonized Ciancimino feature {col}"

    # Verify Gaudiosi DSDSS converts vertical stress using CDSDSS K0=0.5 (2/3)
    g_h, _ = harmonize_external_dataframe(g_pts, "gaudiosi", ocr_mode="default_1", fit_medians=fac_medians)
    borbona = g_h[g_h["curve_id"] == "GAU_026_Borbona"]
    assert len(borbona) > 0
    np.testing.assert_allclose(borbona["p_eff_kpa"].iloc[0], 80.0 * (2.0 / 3.0), rtol=1e-6)

    # Verify zero overlap between duplicates and clean Gaudiosi masks
    masks = build_clean_gaudiosi_masks(g_cur, g_dedup)
    assert len(masks["dups_fac_all"]) == 11
    assert len(masks["dups_fac_fg"]) == 10
    assert len(masks["dups_any_fg"]) == 42
    assert masks["dups_any_fg"].isdisjoint(masks["fg_clean_dedup"])
    assert masks["dups_fac_fg"].isdisjoint(masks["fg_minus_fac"])
    assert len(masks["fg_all"]) == 325
    assert len(masks["fg_minus_fac"]) == 315
    assert len(masks["fg_clean_dedup"]) == 283


def test_uq_winkler_score_and_strain_bin_partition():
    """Verify exact Winkler Score math and exhaustive strain bin partitioning."""
    from rc_audit.uq import assign_strain_bin, winkler_interval_score

    gammas = np.array([1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 1.0])
    bins = assign_strain_bin(gammas)
    assert list(bins) == [
        "<1e-3%",
        "1e-3 to 1e-2%",
        "1e-3 to 1e-2%",
        "1e-2 to 1e-1%",
        "1e-2 to 1e-1%",
        ">=1e-1%",
        ">=1e-1%",
    ]

    # Point inside vs outside interval at alpha=0.05 (penalty multiplier 2/alpha = 40)
    y = np.array([0.5, 0.2, 0.9])
    lo = np.array([0.4, 0.3, 0.4])
    hi = np.array([0.6, 0.7, 0.7])
    scores = winkler_interval_score(y, lo, hi, alpha=0.05)
    np.testing.assert_allclose(scores, np.array([0.2, 0.4 + 40.0 * 0.1, 0.3 + 40.0 * 0.2]))


def test_experiment_a2_smoke_subset():
    """Verify run_experiment_a2_physres_ablation produces matched Direct/MonoResid/TotalIso rows."""
    from rc_audit.leakage_ladder import run_experiment_a2_physres_ablation

    df = load_facciorusso(include_xlsx_metadata=True)
    # Choose subset containing high-stress (>250 kPa) and high-PI (>30%) rows cleanly
    high_s = set(df.loc[df["Confining_Pressure_kPa"] > 250.0, "Site"])
    high_p = set(df.loc[df["PI_pct"] > 30.0, "Site"])
    other = sorted(set(df["Site"]) - high_s - high_p)[:6]
    keep_sites = sorted(list(high_s)[:2] + list(high_p)[:2] + other)
    sub = df[df["Site"].isin(keep_sites)].reset_index(drop=True)

    ab_df = run_experiment_a2_physres_ablation(sub, existing_summary_df=None, seed=RANDOM_SEED)
    total_iso = ab_df[ab_df["variant"] == "PhysRes-TotalIso"]
    assert len(total_iso) > 0
    assert (total_iso["mono_pair_violation_pct"] == 0.0).all()
    assert (total_iso["mono_curve_violation_pct"] == 0.0).all()
    assert ab_df["delta_r2_vs_monoresid"].notna().all()
    assert ab_df.loc[ab_df["family"] != "Ensemble", "delta_r2_vs_direct"].notna().all()


def test_pooled_borderon_training_not_truncated_and_differs_from_facciorusso():
    """Verify pooled Fac+Cian Borderon training includes >=350 curves / >=4500 pts and diverges from Fac-only."""
    from rc_audit.external_eval import (
        COMMON_FEATURES_NO_OCR,
        _filter_valid_target_rows,
        build_clean_gaudiosi_masks,
        harmonize_external_dataframe,
    )

    fac_raw = load_facciorusso(include_xlsx_metadata=True)
    c_pts, _ = load_ciancimino()
    g_pts, g_cur, _ = load_gaudiosi()
    g_dedup = pd.read_csv("results/gaudiosi_curves_dedup.csv")

    c_fg = c_pts[c_pts["is_fine_grained"]].copy()
    fac_h, fac_med = harmonize_external_dataframe(fac_raw, "facciorusso", ocr_mode="default_1", freq_mode="default_1hz")
    comb_raw = pd.concat([fac_raw, c_fg], ignore_index=True)
    _, comb_med = harmonize_external_dataframe(comb_raw, "combined", ocr_mode="default_1", freq_mode="default_1hz")
    comb_h, _ = harmonize_external_dataframe(comb_raw, "combined", ocr_mode="default_1", freq_mode="default_1hz", fit_medians=comb_med)
    assert comb_h["Shear_Strain_pct"].notna().all()
    assert comb_h["p_eff_kpa"].notna().all()

    fac_tr_g = _filter_valid_target_rows(fac_h, "G_Gmax", require_measured_flag=False)
    comb_tr_g = _filter_valid_target_rows(comb_h, "G_Gmax", require_measured_flag=False)
    comb_tr_d = _filter_valid_target_rows(comb_h, "Damping_Ratio_pct", require_measured_flag=True)

    assert comb_tr_g["Specimen_ID"].nunique() >= 350 and len(comb_tr_g) >= 4500
    assert comb_tr_d["Specimen_ID"].nunique() >= 350 and len(comb_tr_d) >= 4500
    assert comb_tr_g["Specimen_ID"].nunique() == 395
    assert comb_tr_d["Specimen_ID"].nunique() == 395

    # Compare frozen XGBoost predictions on Clean Gaudiosi FG
    masks = build_clean_gaudiosi_masks(g_cur, g_dedup)
    g_clean_fac, _ = harmonize_external_dataframe(g_pts[g_pts["curve_id"].isin(masks["fg_clean_dedup"])], "gaudiosi", ocr_mode="default_1", fit_medians=fac_med)
    g_clean_fac = _filter_valid_target_rows(g_clean_fac, "G_Gmax")
    g_clean_comb, _ = harmonize_external_dataframe(g_pts[g_pts["curve_id"].isin(masks["fg_clean_dedup"])], "gaudiosi", ocr_mode="default_1", fit_medians=comb_med)
    g_clean_comb = _filter_valid_target_rows(g_clean_comb, "G_Gmax")

    m_fac = build_model("XGBoost", target_type="g_gmax", feature_cols=COMMON_FEATURES_NO_OCR, seed=RANDOM_SEED)
    m_comb = build_model("XGBoost", target_type="g_gmax", feature_cols=COMMON_FEATURES_NO_OCR, seed=RANDOM_SEED)
    m_fac.fit(fac_tr_g, fac_tr_g["G_Gmax"].to_numpy(dtype=float))
    m_comb.fit(comb_tr_g, comb_tr_g["G_Gmax"].to_numpy(dtype=float))

    p_fac = m_fac.predict(g_clean_fac)
    p_comb = m_comb.predict(g_clean_comb)
    assert float(np.max(np.abs(p_comb - p_fac))) > 0.01
    assert float(np.mean(np.abs(p_comb - p_fac))) > 1e-3
