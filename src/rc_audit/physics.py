"""Empirical geotechnical physics baselines and isotonic monotonicity projections."""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression

from rc_audit.config import (
    DARENDELI_DEFAULT_FREQ_HZ,
    DARENDELI_DEFAULT_N_CYCLES,
    PATM_KPA,
)

TargetType = Literal["g_gmax", "damping"]


def _masing_damping_hyperbolic(x: np.ndarray) -> np.ndarray:
    """Compute exact Masing damping (%) for standard hyperbolic curve (a=1) with x = gamma / gamma_r."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x, dtype=float)
    small = x < 1e-4
    if np.any(small):
        xs = x[small]
        # 4 * (1 + x) / x^2 * (x - ln(1 + x)) - 2 Taylor series avoids cancellation
        out[small] = (100.0 / np.pi) * (
            (2.0 / 3.0) * xs
            - (1.0 / 3.0) * xs**2
            + (1.0 / 5.0) * xs**3
            - (2.0 / 15.0) * xs**4
            + (2.0 / 21.0) * xs**5
        )
    if np.any(~small):
        xl = x[~small]
        ratio = (1.0 + xl) / (xl**2) * (xl - np.log1p(xl))
        out[~small] = (100.0 / np.pi) * (4.0 * ratio - 2.0)
    return np.maximum(out, 0.0)


def darendeli_2001(
    gamma_pct: np.ndarray | float,
    pi_pct: np.ndarray | float,
    sigma0_kpa: np.ndarray | float,
    ocr: np.ndarray | float = 1.0,
    freq_hz: np.ndarray | float = DARENDELI_DEFAULT_FREQ_HZ,
    n_cycles: int | float = DARENDELI_DEFAULT_N_CYCLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact Darendeli (2001) G/Gmax and D (%) equations.

    Parameters
    ----------
    gamma_pct : cyclic shear strain amplitude (%)
    pi_pct : plasticity index (%)
    sigma0_kpa : mean effective confining stress (kPa), internally converted to atm
    ocr : overconsolidation ratio (>= 1)
    freq_hz : loading frequency (Hz), default 1.0 Hz
    n_cycles : number of loading cycles, default 10
    """
    gamma = np.maximum(np.asarray(gamma_pct, dtype=float), 1e-12)
    pi = np.maximum(np.asarray(pi_pct, dtype=float), 0.0)
    sigma_atm = np.maximum(np.asarray(sigma0_kpa, dtype=float), 1e-6) / PATM_KPA
    ocr_arr = np.maximum(np.asarray(ocr, dtype=float), 1.0)
    freq = np.maximum(np.asarray(freq_hz, dtype=float), 1e-6)

    # Darendeli (2001) Table 6.1 regression constants
    phi1, phi2, phi3, phi4 = 0.0352, 0.0010, 0.3246, 0.3483
    a = 0.9190  # phi5
    phi6, phi7, phi8, phi9, phi10 = 0.8005, 0.0129, -0.1069, -0.2889, 0.2919
    phi11, phi12 = 0.6329, -0.0057

    gamma_r = (phi1 + phi2 * pi * (ocr_arr**phi3)) * (sigma_atm**phi4)
    g_gmax = 1.0 / (1.0 + (gamma / gamma_r) ** a)

    d_min = (
        (phi6 + phi7 * pi * (ocr_arr**phi8))
        * (sigma_atm**phi9)
        * (1.0 + phi10 * np.log(freq))
    )

    d_masing_a1 = _masing_damping_hyperbolic(gamma / gamma_r)
    c1 = -1.1143 * a**2 + 1.8618 * a + 0.2523
    c2 = 0.0805 * a**2 - 0.0710 * a - 0.0095
    c3 = -0.0005 * a**2 + 0.0002 * a + 0.0003
    d_masing = c1 * d_masing_a1 + c2 * (d_masing_a1**2) + c3 * (d_masing_a1**3)

    b = phi11 + phi12 * np.log(max(float(n_cycles), 1.0))
    damping_pct = b * (g_gmax**0.1) * d_masing + d_min
    return g_gmax, np.maximum(damping_pct, 0.0)


def zhang_2005_quaternary(
    gamma_pct: np.ndarray | float,
    pi_pct: np.ndarray | float,
    sigma0_kpa: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Zhang, Andrus & Juang (2005) Quaternary soil model for G/Gmax and D (%)."""
    gamma = np.maximum(np.asarray(gamma_pct, dtype=float), 1e-12)
    pi = np.maximum(np.asarray(pi_pct, dtype=float), 0.0)
    sigma_kpa = np.maximum(np.asarray(sigma0_kpa, dtype=float), 1e-3)

    # Continuous regressions matching Table 2 Quaternary recommended values (p_a = 100 kPa)
    gamma_r1 = 0.00111 * pi + 0.0749
    k = 0.316 * np.exp(-0.0142 * pi)
    alpha = 0.0021 * pi + 0.834
    d_min1 = 0.0081 * pi + 0.820

    stress_ratio = sigma_kpa / 100.0
    gamma_r = gamma_r1 * (stress_ratio**k)
    g_gmax = 1.0 / (1.0 + (gamma / gamma_r) ** alpha)

    d_min = d_min1 * (stress_ratio ** (-k / 2.0))
    d_hyst = 10.6 * (g_gmax**2) - 31.6 * g_gmax + 21.0
    damping_pct = np.maximum(d_min + d_hyst, 0.0)
    return g_gmax, damping_pct


def ishibashi_zhang_1993(
    gamma_pct: np.ndarray | float,
    pi_pct: np.ndarray | float,
    sigma0_kpa: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Ishibashi & Zhang (1993) unified sand/clay model for G/Gmax and D (%)."""
    gamma_dec = np.maximum(np.asarray(gamma_pct, dtype=float) / 100.0, 1e-12)
    pi = np.maximum(np.asarray(pi_pct, dtype=float), 0.0)
    sigma_kpa = np.maximum(np.asarray(sigma0_kpa, dtype=float), 1e-3)

    n_pi = np.where(
        pi <= 0.0,
        0.0,
        np.where(
            pi <= 15.0,
            3.37e-6 * (pi**1.404),
            np.where(
                pi <= 70.0,
                7.0e-7 * (pi**1.976),
                2.7e-5 * (pi**1.115),
            ),
        ),
    )

    k_val = 0.5 * (1.0 + np.tanh(0.492 * np.log((0.000102 + n_pi) / gamma_dec)))
    m_diff = (
        0.272
        * (1.0 - np.tanh(0.4 * np.log(0.000556 / gamma_dec)))
        * np.exp(-0.0145 * (pi**1.3))
    )
    g_gmax = np.clip(k_val * (sigma_kpa**m_diff), 0.0, 1.0)

    plasticity_factor = 0.5 * (1.0 + np.exp(-0.0145 * (pi**1.3)))
    damping_pct = (
        33.3
        * plasticity_factor
        * (0.586 * (g_gmax**2) - 1.547 * g_gmax + 1.0)
    )
    return g_gmax, np.maximum(damping_pct, 0.0)


def project_curve_monotonic(
    gamma_pct: np.ndarray,
    values: np.ndarray,
    target_type: TargetType,
) -> np.ndarray:
    """Project a single specimen curve onto monotonic physical manifold using PAVA isotonic regression."""
    gamma = np.asarray(gamma_pct, dtype=float)
    vals = np.asarray(values, dtype=float)
    if len(gamma) <= 1:
        if target_type == "g_gmax":
            return np.clip(vals, 0.0, 1.0)
        return np.clip(vals, 0.0, 100.0)

    order = np.argsort(gamma, kind="mergesort")
    gamma_sorted = gamma[order]
    vals_sorted = vals[order]

    iso = IsotonicRegression(
        increasing=(target_type == "damping"),
        out_of_bounds="clip",
    )
    projected_sorted = iso.fit_transform(gamma_sorted, vals_sorted)
    if target_type == "g_gmax":
        projected_sorted = np.clip(projected_sorted, 0.0, 1.0)
    else:
        projected_sorted = np.clip(projected_sorted, 0.0, 100.0)

    restored = np.empty_like(projected_sorted)
    restored[order] = projected_sorted
    return restored


def project_specimen_monotonicity(
    specimen_ids: np.ndarray,
    gamma_pct: np.ndarray,
    values: np.ndarray,
    target_type: TargetType,
) -> np.ndarray:
    """Apply specimen-wise isotonic monotonicity projection across a stacked prediction vector."""
    sids = np.asarray(specimen_ids)
    gamma = np.asarray(gamma_pct, dtype=float)
    vals = np.asarray(values, dtype=float)
    out = np.empty_like(vals, dtype=float)

    unique_sids = np.unique(sids)
    for sid in unique_sids:
        mask = sids == sid
        out[mask] = project_curve_monotonic(gamma[mask], vals[mask], target_type)
    return out
