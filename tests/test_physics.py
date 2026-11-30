import numpy as np
import pytest

from rc_audit.metrics import monotonicity_violation_rate
from rc_audit.physics import (
    darendeli_2001,
    ishibashi_zhang_1993,
    project_curve_monotonic,
    project_specimen_monotonicity,
    zhang_2005_quaternary,
)


def test_darendeli_2001_physical_properties_and_reference_strain():
    gamma = np.logspace(-5, 0, 50)
    gg0, d = darendeli_2001(gamma, pi_pct=25.0, sigma0_kpa=101.325, ocr=1.0, freq_hz=1.0, n_cycles=10)

    assert gg0.shape == gamma.shape
    assert d.shape == gamma.shape
    assert np.all((gg0 > 0.0) & (gg0 <= 1.0))
    assert np.all(d > 0.0)
    # Monotonically decreasing G/Gmax and monotonically increasing D
    assert np.all(np.diff(gg0) < 0.0)
    assert np.all(np.diff(d) > 0.0)

    # At sigma0 = 1 atm, OCR = 1, PI = 25: gamma_r = 0.0352 + 0.0010*25 = 0.0602%
    gg0_ref, _ = darendeli_2001(np.array([0.0602]), pi_pct=25.0, sigma0_kpa=101.325, ocr=1.0, freq_hz=1.0, n_cycles=10)
    assert np.isclose(gg0_ref[0], 0.5, atol=1e-4)

    # Higher PI -> higher G/Gmax at intermediate strain; higher sigma0 -> higher G/Gmax
    gg0_low_pi, _ = darendeli_2001(np.array([0.05]), pi_pct=10.0, sigma0_kpa=100.0, ocr=1.0)
    gg0_high_pi, _ = darendeli_2001(np.array([0.05]), pi_pct=50.0, sigma0_kpa=100.0, ocr=1.0)
    assert gg0_high_pi[0] > gg0_low_pi[0]

    gg0_low_s, _ = darendeli_2001(np.array([0.05]), pi_pct=25.0, sigma0_kpa=50.0, ocr=1.0)
    gg0_high_s, _ = darendeli_2001(np.array([0.05]), pi_pct=25.0, sigma0_kpa=400.0, ocr=1.0)
    assert gg0_high_s[0] > gg0_low_s[0]


def test_zhang_and_ishibashi_physical_bounds():
    gamma = np.logspace(-4, 0, 30)
    g_z, d_z = zhang_2005_quaternary(gamma, pi_pct=25.0, sigma0_kpa=200.0)
    assert np.all((g_z > 0.0) & (g_z <= 1.0))
    assert np.all(d_z > 0.0)
    assert np.all(np.diff(g_z) <= 1e-12)
    assert np.all(np.diff(d_z) >= -1e-12)

    g_i, d_i = ishibashi_zhang_1993(gamma, pi_pct=25.0, sigma0_kpa=200.0)
    assert np.all((g_i > 0.0) & (g_i <= 1.0))
    assert np.all(d_i > 0.0)
    assert np.all(np.diff(g_i) <= 1e-12)
    assert np.all(np.diff(d_i) >= -1e-12)


def test_isotonic_projection_enforces_zero_violations_on_unsorted_and_noisy_curves():
    # Intentionally unsorted strain grid with severe monotonicity violations
    gamma = np.array([0.1, 0.001, 0.01, 0.5, 0.0001, 0.05])
    noisy_gg0 = np.array([0.55, 1.03, 0.99, 0.25, 0.98, 0.80])
    noisy_d = np.array([7.5, 2.8, 2.2, 14.0, 3.1, 5.0])

    proj_g = project_curve_monotonic(gamma, noisy_gg0, target_type="g_gmax")
    proj_d = project_curve_monotonic(gamma, noisy_d, target_type="damping")

    assert np.all((proj_g >= 0.0) & (proj_g <= 1.0))
    assert np.all(proj_d >= 0.0)

    sids = np.array(["S1"] * len(gamma))
    rates_g = monotonicity_violation_rate(sids, gamma, proj_g, target_type="g_gmax")
    rates_d = monotonicity_violation_rate(sids, gamma, proj_d, target_type="damping")
    assert rates_g["pair_violation_pct"] == 0.0
    assert rates_g["curve_violation_pct"] == 0.0
    assert rates_d["pair_violation_pct"] == 0.0
    assert rates_d["curve_violation_pct"] == 0.0

    # Multi-specimen projection preserves exact alignment
    sids_multi = np.array(["S1", "S1", "S1", "S2", "S2", "S2"])
    g_multi = np.array([0.001, 0.01, 0.1, 0.001, 0.01, 0.1])
    y_multi = np.array([0.95, 0.99, 0.4, 0.90, 0.92, 0.5])
    proj_multi = project_specimen_monotonicity(sids_multi, g_multi, y_multi, target_type="g_gmax")
    rates_m = monotonicity_violation_rate(sids_multi, g_multi, proj_multi, target_type="g_gmax")
    assert rates_m["pair_violation_pct"] == 0.0
    assert rates_m["curve_violation_pct"] == 0.0
