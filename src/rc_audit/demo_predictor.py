"""Reusable inference and guardrail helpers for the interactive RC/CTS demo app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from rc_audit.config import DARENDELI_DEFAULT_FREQ_HZ, DARENDELI_DEFAULT_N_CYCLES, REPO_ROOT
from rc_audit.metrics import monotonicity_violation_rate
from rc_audit.physics import darendeli_2001
from rc_audit.uq import clip_interval_bounds

GRAVITY_KPA_PER_MG: float = 9.80665
DEFAULT_BUNDLE_PATH: Path = REPO_ROOT / "artifacts" / "rc_demo_bundle.joblib"

PRIMARY_BACKBONES: tuple[str, ...] = (
    "CatBoost-PhysRes-TotalIso",
    "Ensemble-PhysRes-TotalIso",
)
BLACKBOX_OVERLAYS: tuple[str, ...] = ("GPR", "ExtraTrees")
UQ_METHODS: tuple[str, ...] = (
    "Scaled CQR (Monotonic)",
    "Additive CQR (Monotonic)",
    "Compare vs. Fixed Homoscedastic Band",
)

OPERATIONAL_BOUNDARY_NOTE: str = (
    "Normalized G/Gmax and D curves only. Do NOT use laboratory G0 directly for site response: "
    "paired Ciancimino records (N=55) show G0,lab / G0,field = 0.359 (median 0.291, 96.4% below field). "
    "Multiply predicted G/Gmax(gamma) by in-situ geophysical G0,field = rho * Vs^2."
)

GUARDRAIL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("PI_pct", "PI", "%"),
    ("LL_pct", "LL", "%"),
    ("p_eff_kpa", "p'", "kPa"),
    ("Density_Mg_m3", "rho", "Mg/m3"),
    ("depth_m", "z", "m"),
)


def load_demo_bundle(bundle_path: Path | str | None = None) -> dict[str, Any]:
    """Load pre-trained frozen model and conformal UQ bundle from disk."""
    path = Path(bundle_path) if bundle_path is not None else DEFAULT_BUNDLE_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Demo bundle not found at {path}. Run `python scripts/build_demo_bundle.py` first."
        )
    return joblib.load(path)


def build_strain_grid(
    gamma_min_pct: float = 1e-4,
    gamma_max_pct: float = 1.0,
    n_points: int = 40,
) -> np.ndarray:
    """Return sorted log-spaced cyclic shear strain grid (%)."""
    g_lo = max(float(gamma_min_pct), 1e-6)
    g_hi = max(float(gamma_max_pct), g_lo * 1.05)
    return np.geomspace(g_lo, g_hi, int(n_points))


def build_query_dataframe(
    pi_pct: float,
    ll_pct: float,
    p_eff_kpa: float,
    density_mg_m3: float,
    depth_m: float,
    gamma_grid: np.ndarray,
    specimen_id: str = "CUSTOM_SOIL",
) -> pd.DataFrame:
    """Build harmonized single-specimen query DataFrame aligned with external_eval.py."""
    gammas = np.asarray(gamma_grid, dtype=float)
    n = len(gammas)
    p_val = max(float(p_eff_kpa), 1e-3)
    rho_val = float(density_mg_m3)
    unit_weight = rho_val * GRAVITY_KPA_PER_MG
    return pd.DataFrame(
        {
            "Specimen_ID": [specimen_id] * n,
            "curve_id": [specimen_id] * n,
            "Shear_Strain_pct": gammas,
            "gamma_pct": gammas,
            "Confining_Pressure_kPa": np.full(n, p_val, dtype=float),
            "p_eff_kpa": np.full(n, p_val, dtype=float),
            "log10_gamma": np.log10(np.maximum(gammas, 1e-12)),
            "log10_p_eff": np.full(n, np.log10(p_val), dtype=float),
            "PI_pct": np.full(n, float(pi_pct), dtype=float),
            "LL_pct": np.full(n, float(ll_pct), dtype=float),
            "Density_Mg_m3": np.full(n, rho_val, dtype=float),
            "UnitWeight_kN_m3": np.full(n, unit_weight, dtype=float),
            "depth_m": np.full(n, float(depth_m), dtype=float),
            "OCR": np.full(n, np.nan, dtype=float),
            "OCR_darendeli": np.ones(n, dtype=float),
            "darendeli_freq_hz": np.full(n, DARENDELI_DEFAULT_FREQ_HZ, dtype=float),
        }
    )


def check_ood_status(
    pi_pct: float,
    ll_pct: float,
    p_eff_kpa: float,
    density_mg_m3: float,
    depth_m: float,
    feature_ranges: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Evaluate soil parameters against Facciorusso empirical min/P05/P95/max bounds."""
    values = {
        "PI_pct": float(pi_pct),
        "LL_pct": float(ll_pct),
        "p_eff_kpa": float(p_eff_kpa),
        "Density_Mg_m3": float(density_mg_m3),
        "depth_m": float(depth_m),
    }
    ood_messages: list[str] = []
    tail_messages: list[str] = []

    for col, label, unit in GUARDRAIL_SPECS:
        if col not in feature_ranges:
            continue
        stats = feature_ranges[col]
        val = values[col]
        if val < stats["min"]:
            ood_messages.append(f"{label} = {val:.2f} {unit} < train min ({stats['min']:.2f} {unit})")
        elif val > stats["max"]:
            ood_messages.append(f"{label} = {val:.2f} {unit} > train max ({stats['max']:.2f} {unit})")
        elif val < stats["p05"]:
            tail_messages.append(f"{label} = {val:.2f} {unit} < P05 ({stats['p05']:.2f} {unit})")
        elif val > stats["p95"]:
            tail_messages.append(f"{label} = {val:.2f} {unit} > P95 ({stats['p95']:.2f} {unit})")

    if ood_messages:
        status = "OOD"
    elif tail_messages:
        status = "Tail"
    else:
        status = "In-Domain"

    return {
        "is_ood": bool(ood_messages),
        "is_tail_warning": bool(tail_messages) and not bool(ood_messages),
        "status": status,
        "ood_messages": ood_messages,
        "tail_messages": tail_messages,
    }


def compute_gamma_r(gamma_pct: np.ndarray, g_gmax: np.ndarray) -> float:
    """Estimate reference strain gamma_r (%) at G/Gmax = 0.5 via log-strain interpolation."""
    g = np.asarray(gamma_pct, dtype=float)
    y = np.asarray(g_gmax, dtype=float)
    order = np.argsort(g)
    g = g[order]
    y = y[order]

    if len(g) < 2 or y[0] < 0.5 or y[-1] > 0.5:
        return float("nan")

    for idx in range(len(g) - 1):
        y0, y1 = y[idx], y[idx + 1]
        if (y0 >= 0.5 >= y1) or (y0 <= 0.5 <= y1):
            if abs(y1 - y0) < 1e-12:
                return float(g[idx])
            frac = (0.5 - y0) / (y1 - y0)
            log_g = np.log10(g[idx]) + frac * (np.log10(g[idx + 1]) - np.log10(g[idx]))
            return float(10.0**log_g)
    return float("nan")


def _compute_target_intervals(
    cal_entry: dict[str, Any],
    query_df: pd.DataFrame,
    y_pred: np.ndarray,
    backbone: str,
    uq_method: str,
    target_type: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute primary (lo, hi) and optional fixed-band comparison (lo_fix, hi_fix)."""
    cqr = cal_entry["cqr_model"]
    if uq_method == "Additive CQR (Monotonic)":
        lo_raw, hi_raw = cqr.predict_additive_intervals(query_df)
    else:
        lo_raw, hi_raw, _ = cqr.predict_intervals(query_df)

    # Guarantee lower <= pred <= upper while preserving 0.00% monotonicity and physical bounds
    lo = np.minimum(lo_raw, y_pred)
    hi = np.maximum(hi_raw, y_pred)
    lo, hi = clip_interval_bounds(lo, hi, target_type)  # type: ignore[arg-type]

    if uq_method == "Compare vs. Fixed Homoscedastic Band":
        q_fixed = float(cal_entry["fixed_q"][backbone])
        lo_fix, hi_fix = clip_interval_bounds(y_pred - q_fixed, y_pred + q_fixed, target_type)  # type: ignore[arg-type]
        return lo, hi, lo_fix, hi_fix

    return lo, hi, None, None


def _predict_on_query_df(
    bundle: dict[str, Any],
    query_df: pd.DataFrame,
    backbone: str,
    uq_method: str,
    coverage_pct: int,
    include_gpr: bool,
    include_extratrees: bool,
) -> dict[str, Any]:
    """Run point, UQ, baseline, and monotonicity diagnostics on a prepared query DataFrame."""
    if backbone not in PRIMARY_BACKBONES:
        raise ValueError(f"Unsupported backbone={backbone!r}; expected one of {PRIMARY_BACKBONES}")
    if uq_method not in UQ_METHODS:
        raise ValueError(f"Unsupported uq_method={uq_method!r}; expected one of {UQ_METHODS}")
    level_key = str(int(coverage_pct))
    if level_key not in ("68", "95"):
        raise ValueError(f"Unsupported coverage_pct={coverage_pct!r}; expected 68 or 95")

    sids = query_df["Specimen_ID"].to_numpy()
    gammas = query_df["Shear_Strain_pct"].to_numpy(dtype=float)

    dar_g, dar_d = darendeli_2001(
        gamma_pct=gammas,
        pi_pct=query_df["PI_pct"].to_numpy(dtype=float),
        sigma0_kpa=query_df["p_eff_kpa"].to_numpy(dtype=float),
        ocr=query_df["OCR_darendeli"].to_numpy(dtype=float),
        freq_hz=query_df["darendeli_freq_hz"].to_numpy(dtype=float),
        n_cycles=DARENDELI_DEFAULT_N_CYCLES,
    )

    curve_data: dict[str, Any] = {"gamma_pct": gammas}
    monotonicity: dict[str, dict[str, dict[str, float]]] = {"backbone": {}}

    target_specs = (
        ("g_gmax", "G_Gmax"),
        ("damping", "D_pct"),
    )
    for target_type, prefix in target_specs:
        model = bundle["models"][target_type][backbone]
        y_pred = model.predict(query_df, specimen_ids=sids, gamma_pct=gammas)
        if target_type == "g_gmax":
            y_pred = np.clip(y_pred, 0.0, 1.0)
        else:
            y_pred = np.clip(y_pred, 0.0, 100.0)

        cal_entry = bundle["uq_calibrators"][target_type][level_key]
        lo, hi, lo_fix, hi_fix = _compute_target_intervals(
            cal_entry=cal_entry,
            query_df=query_df,
            y_pred=y_pred,
            backbone=backbone,
            uq_method=uq_method,
            target_type=target_type,
        )

        curve_data[f"{prefix}_pred"] = y_pred
        curve_data[f"{prefix}_lo"] = lo
        curve_data[f"{prefix}_hi"] = hi
        if lo_fix is not None and hi_fix is not None:
            curve_data[f"{prefix}_fixed_lo"] = lo_fix
            curve_data[f"{prefix}_fixed_hi"] = hi_fix

        mono_pred = monotonicity_violation_rate(sids, gammas, y_pred, target_type=target_type)
        mono_lo = monotonicity_violation_rate(sids, gammas, lo, target_type=target_type)
        mono_hi = monotonicity_violation_rate(sids, gammas, hi, target_type=target_type)
        monotonicity["backbone"][target_type] = {
            "pred_violated_pairs": int(mono_pred["violated_pairs"]),
            "pred_pair_violation_pct": float(mono_pred["pair_violation_pct"]),
            "lo_violated_pairs": int(mono_lo["violated_pairs"]),
            "hi_violated_pairs": int(mono_hi["violated_pairs"]),
            "total_pairs": int(mono_pred["total_pairs"]),
        }

    curve_data["Darendeli_G_Gmax"] = dar_g
    curve_data["Darendeli_D"] = dar_d

    active_overlays: list[tuple[str, bool]] = [
        ("GPR", include_gpr),
        ("ExtraTrees", include_extratrees),
    ]
    for ov_name, enabled in active_overlays:
        if not enabled:
            continue
        monotonicity[ov_name] = {}
        for target_type, prefix in target_specs:
            ov_model = bundle["models"][target_type][ov_name]
            ov_pred = ov_model.predict(query_df)
            curve_data[f"{ov_name}_{prefix}"] = ov_pred
            ov_mono = monotonicity_violation_rate(sids, gammas, ov_pred, target_type=target_type)
            monotonicity[ov_name][target_type] = {
                "violated_pairs": int(ov_mono["violated_pairs"]),
                "pair_violation_pct": float(ov_mono["pair_violation_pct"]),
                "total_pairs": int(ov_mono["total_pairs"]),
            }

    curve_df = pd.DataFrame(curve_data)
    gamma_r_pct = compute_gamma_r(curve_df["gamma_pct"].to_numpy(), curve_df["G_Gmax_pred"].to_numpy())
    d_min_pct = float(curve_df["D_pct_pred"].iloc[0])

    return {
        "curve_df": curve_df,
        "gamma_r_pct": gamma_r_pct,
        "d_min_pct": d_min_pct,
        "monotonicity": monotonicity,
    }


def predict_soil_curves(
    bundle: dict[str, Any],
    pi_pct: float,
    ll_pct: float,
    p_eff_kpa: float,
    density_mg_m3: float,
    depth_m: float,
    backbone: str = "CatBoost-PhysRes-TotalIso",
    uq_method: str = "Scaled CQR (Monotonic)",
    coverage_pct: int = 95,
    gamma_min_pct: float = 1e-4,
    gamma_max_pct: float = 1.0,
    n_points: int = 40,
    include_gpr: bool = False,
    include_extratrees: bool = False,
    specimen_id: str = "CUSTOM_SOIL",
) -> dict[str, Any]:
    """Predict G/Gmax and D curves with conformal intervals and OOD guardrails."""
    gamma_grid = build_strain_grid(
        gamma_min_pct=gamma_min_pct,
        gamma_max_pct=gamma_max_pct,
        n_points=n_points,
    )
    query_df = build_query_dataframe(
        pi_pct=pi_pct,
        ll_pct=ll_pct,
        p_eff_kpa=p_eff_kpa,
        density_mg_m3=density_mg_m3,
        depth_m=depth_m,
        gamma_grid=gamma_grid,
        specimen_id=specimen_id,
    )
    result = _predict_on_query_df(
        bundle=bundle,
        query_df=query_df,
        backbone=backbone,
        uq_method=uq_method,
        coverage_pct=coverage_pct,
        include_gpr=include_gpr,
        include_extratrees=include_extratrees,
    )
    result["guardrail"] = check_ood_status(
        pi_pct=pi_pct,
        ll_pct=ll_pct,
        p_eff_kpa=p_eff_kpa,
        density_mg_m3=density_mg_m3,
        depth_m=depth_m,
        feature_ranges=bundle["feature_ranges"],
    )
    return result


def evaluate_on_polito_specimen(
    bundle: dict[str, Any],
    specimen_id: str,
    backbone: str = "CatBoost-PhysRes-TotalIso",
    uq_method: str = "Scaled CQR (Monotonic)",
    coverage_pct: int = 95,
    gamma_min_pct: float = 1e-4,
    gamma_max_pct: float = 1.0,
    n_points: int = 40,
    include_gpr: bool = False,
    include_extratrees: bool = False,
) -> dict[str, Any]:
    """Predict smooth curves AND evaluate exact MAE/PICP on an unseen PoliTO RC specimen."""
    spec_map = bundle["polito_specimens"]
    if specimen_id not in spec_map:
        raise KeyError(f"Unknown PoliTO RC specimen_id={specimen_id!r}")

    spec = spec_map[specimen_id]
    meta = spec["metadata"]
    lab_df = spec["lab_points"].sort_values("gamma_pct").reset_index(drop=True)

    # Extend grid bounds cleanly if experimental points lie slightly outside slider defaults
    g_lo = min(float(gamma_min_pct), float(lab_df["gamma_pct"].min()))
    g_hi = max(float(gamma_max_pct), float(lab_df["gamma_pct"].max()))
    grid_res = predict_soil_curves(
        bundle=bundle,
        pi_pct=meta["PI_pct"],
        ll_pct=meta["LL_pct"],
        p_eff_kpa=meta["p_eff_kpa"],
        density_mg_m3=meta["Density_Mg_m3"],
        depth_m=meta["depth_m"],
        backbone=backbone,
        uq_method=uq_method,
        coverage_pct=coverage_pct,
        gamma_min_pct=g_lo,
        gamma_max_pct=g_hi,
        n_points=n_points,
        include_gpr=include_gpr,
        include_extratrees=include_extratrees,
        specimen_id=specimen_id,
    )

    # Evaluate exact point-matched MAE and PICP at the specimen's real laboratory strains
    lab_query_df = build_query_dataframe(
        pi_pct=meta["PI_pct"],
        ll_pct=meta["LL_pct"],
        p_eff_kpa=meta["p_eff_kpa"],
        density_mg_m3=meta["Density_Mg_m3"],
        depth_m=meta["depth_m"],
        gamma_grid=lab_df["gamma_pct"].to_numpy(dtype=float),
        specimen_id=specimen_id,
    )
    lab_res = _predict_on_query_df(
        bundle=bundle,
        query_df=lab_query_df,
        backbone=backbone,
        uq_method=uq_method,
        coverage_pct=coverage_pct,
        include_gpr=False,
        include_extratrees=False,
    )
    lab_pred = lab_res["curve_df"]
    y_g = lab_df["G_Gmax"].to_numpy(dtype=float)
    y_d = lab_df["Damping_Ratio_pct"].to_numpy(dtype=float)

    g_mae = float(np.mean(np.abs(y_g - lab_pred["G_Gmax_pred"].to_numpy())))
    d_mae = float(np.mean(np.abs(y_d - lab_pred["D_pct_pred"].to_numpy())))
    g_picp = float(
        100.0
        * np.mean(
            (y_g >= lab_pred["G_Gmax_lo"].to_numpy() - 1e-12)
            & (y_g <= lab_pred["G_Gmax_hi"].to_numpy() + 1e-12)
        )
    )
    d_picp = float(
        100.0
        * np.mean(
            (y_d >= lab_pred["D_pct_lo"].to_numpy() - 1e-12)
            & (y_d <= lab_pred["D_pct_hi"].to_numpy() + 1e-12)
        )
    )

    grid_res["specimen_metadata"] = meta
    grid_res["lab_points"] = lab_df
    grid_res["lab_metrics"] = {
        "n_points": int(len(lab_df)),
        "g_mae": g_mae,
        "d_mae": d_mae,
        "g_picp_pct": g_picp,
        "d_picp_pct": d_picp,
    }
    return grid_res
