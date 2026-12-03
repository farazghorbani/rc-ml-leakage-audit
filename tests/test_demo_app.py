"""Verification tests for the frozen demo bundle, inference helper, and guardrails."""

from __future__ import annotations

import numpy as np
import pytest

from rc_audit.demo_predictor import (
    DEFAULT_BUNDLE_PATH,
    PRIMARY_BACKBONES,
    UQ_METHODS,
    evaluate_on_polito_specimen,
    load_demo_bundle,
    predict_soil_curves,
)
from rc_audit.metrics import monotonicity_violation_rate


@pytest.fixture(scope="module")
def demo_bundle():
    assert DEFAULT_BUNDLE_PATH.exists(), (
        f"Expected frozen bundle at {DEFAULT_BUNDLE_PATH}; run `python scripts/build_demo_bundle.py`."
    )
    return load_demo_bundle(DEFAULT_BUNDLE_PATH)


def _assert_curve_invariants(res: dict, specimen_id: str) -> None:
    df = res["curve_df"]
    gammas = df["gamma_pct"].to_numpy(dtype=float)
    sids = np.array([specimen_id] * len(df))

    for target_type, prefix in (("g_gmax", "G_Gmax"), ("damping", "D_pct")):
        lo = df[f"{prefix}_lo"].to_numpy(dtype=float)
        pred = df[f"{prefix}_pred"].to_numpy(dtype=float)
        hi = df[f"{prefix}_hi"].to_numpy(dtype=float)

        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(pred)) and np.all(np.isfinite(hi))
        assert np.all(lo <= pred + 1e-12)
        assert np.all(pred <= hi + 1e-12)
        if target_type == "g_gmax":
            assert np.all((lo >= 0.0) & (hi <= 1.0))
        else:
            assert np.all(lo >= 0.0)

        for vec in (lo, pred, hi):
            rates = monotonicity_violation_rate(sids, gammas, vec, target_type=target_type)
            assert rates["pair_violation_pct"] == 0.0
            assert rates["curve_violation_pct"] == 0.0

        bb_mono = res["monotonicity"]["backbone"][target_type]
        assert bb_mono["pred_pair_violation_pct"] == 0.0
        assert bb_mono["lo_violated_pairs"] == 0
        assert bb_mono["hi_violated_pairs"] == 0

        if f"{prefix}_fixed_lo" in df.columns:
            f_lo = df[f"{prefix}_fixed_lo"].to_numpy(dtype=float)
            f_hi = df[f"{prefix}_fixed_hi"].to_numpy(dtype=float)
            assert np.all(f_lo <= pred + 1e-12) and np.all(pred <= f_hi + 1e-12)
            assert monotonicity_violation_rate(sids, gammas, f_lo, target_type=target_type)["pair_violation_pct"] == 0.0
            assert monotonicity_violation_rate(sids, gammas, f_hi, target_type=target_type)["pair_violation_pct"] == 0.0


def test_bundle_metadata_and_custom_predictions_all_variants(demo_bundle) -> None:
    meta = demo_bundle["metadata"]
    assert meta["random_seed"] == 42
    assert meta["n_specimens"] == 164
    assert meta["n_g_gmax_points"] == 2863
    assert meta["n_damping_measured_points"] == 2673
    assert len(demo_bundle["polito_specimens"]) == 8

    for backbone in PRIMARY_BACKBONES:
        for uq_method in UQ_METHODS:
            for cov in (95, 68):
                res = predict_soil_curves(
                    bundle=demo_bundle,
                    pi_pct=24.0,
                    ll_pct=45.0,
                    p_eff_kpa=200.0,
                    density_mg_m3=2.00,
                    depth_m=11.3,
                    backbone=backbone,
                    uq_method=uq_method,
                    coverage_pct=cov,
                    include_gpr=(backbone == "CatBoost-PhysRes-TotalIso" and cov == 95),
                    include_extratrees=(backbone == "CatBoost-PhysRes-TotalIso" and cov == 95),
                )
                assert len(res["curve_df"]) == 40
                assert res["guardrail"]["status"] == "In-Domain"
                assert not res["guardrail"]["is_ood"]
                assert np.isfinite(res["gamma_r_pct"]) and res["gamma_r_pct"] > 0.0
                assert np.isfinite(res["d_min_pct"]) and res["d_min_pct"] >= 0.0
                _assert_curve_invariants(res, "CUSTOM_SOIL")


def test_all_eight_unseen_polito_specimens(demo_bundle) -> None:
    sids = list(demo_bundle["polito_specimens"].keys())
    assert len(sids) == 8

    for sid in sids:
        res = evaluate_on_polito_specimen(
            bundle=demo_bundle,
            specimen_id=sid,
            backbone="CatBoost-PhysRes-TotalIso",
            uq_method="Scaled CQR (Monotonic)",
            coverage_pct=95,
            include_gpr=True,
            include_extratrees=True,
        )
        _assert_curve_invariants(res, sid)
        lm = res["lab_metrics"]
        assert lm["n_points"] >= 10
        assert 0.0 <= lm["g_mae"] < 0.25
        assert 0.0 <= lm["d_mae"] < 5.0
        assert 0.0 <= lm["g_picp_pct"] <= 100.0
        assert 0.0 <= lm["d_picp_pct"] <= 100.0


def test_ood_guardrail_flags_extreme_stress_and_plasticity(demo_bundle) -> None:
    res_stress = predict_soil_curves(
        bundle=demo_bundle,
        pi_pct=24.0,
        ll_pct=45.0,
        p_eff_kpa=700.0,
        density_mg_m3=2.00,
        depth_m=11.3,
    )
    assert res_stress["guardrail"]["is_ood"] is True
    assert res_stress["guardrail"]["status"] == "OOD"
    assert any("p'" in msg for msg in res_stress["guardrail"]["ood_messages"])
    _assert_curve_invariants(res_stress, "OOD_STRESS")

    res_pi = predict_soil_curves(
        bundle=demo_bundle,
        pi_pct=95.0,
        ll_pct=130.0,
        p_eff_kpa=200.0,
        density_mg_m3=2.00,
        depth_m=11.3,
    )
    assert res_pi["guardrail"]["is_ood"] is True
    assert res_pi["guardrail"]["status"] == "OOD"
    assert any("PI" in msg for msg in res_pi["guardrail"]["ood_messages"])
    _assert_curve_invariants(res_pi, "OOD_PI")
