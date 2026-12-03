"""Build and freeze the pre-trained model + conformal UQ bundle for the live Streamlit demo."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from rc_audit.config import RANDOM_SEED, REPO_ROOT
from rc_audit.data_loaders import load_ciancimino, load_facciorusso
from rc_audit.demo_predictor import DEFAULT_BUNDLE_PATH, GRAVITY_KPA_PER_MG, PRIMARY_BACKBONES
from rc_audit.external_eval import (
    COMMON_FEATURES_NO_OCR,
    _filter_valid_target_rows,
    harmonize_external_dataframe,
)
from rc_audit.models import build_model
from rc_audit.uq import ResidualMultiQuantileCQRModel, _finite_sample_conformal_quantile

FEATURE_NAMES_TO_TRAIN: tuple[str, ...] = (
    "CatBoost-PhysRes-TotalIso",
    "Ensemble-PhysRes-TotalIso",
    "ExtraTrees",
    "GPR",
)

POLITO_SPECIMEN_SHOWCASE: list[tuple[str, str]] = [
    ("019_POLITO", "Low-PI Silt (PI=3.6%, p'=150 kPa, HPB)"),
    ("021_POLITO", "Low-PI Sandy Lean Clay (PI=7.9%, p'=60 kPa, FVD)"),
    ("048_POLITO", "Med-PI Lean Clay (PI=14.0%, p'=158 kPa, RF)"),
    ("073_POLITO", "Med-PI Silt (PI=19.0%, p'=169 kPa, FVD)"),
    ("083_POLITO", "Med-PI Lean Clay w/ Sand (PI=19.3%, p'=282 kPa, HPB)"),
    ("211_POLITO", "High-PI Fat Clay (PI=39.0%, p'=123 kPa, RF)"),
    ("240_POLITO", "High-PI Elastic Silt (PI=49.0%, p'=150 kPa, FVD)"),
    ("198_POLITO", "High-Stress OOD Fat Clay (PI=33.5%, p'=698 kPa, HPB)"),
]


def _split_sites_80_20(
    df: pd.DataFrame,
    cal_frac: float = 0.20,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, set[str], set[str]]:
    """Deterministic strict 80/20 site-disjoint proper-train vs. calibration split."""
    sites_arr = df["Site"].to_numpy()
    unique_sites = np.array(sorted(set(sites_arr)))
    rng = np.random.default_rng(seed)
    perm_sites = rng.permutation(unique_sites)
    n_cal = max(1, min(len(perm_sites) - 1, int(round(len(perm_sites) * cal_frac))))
    cal_sites = set(perm_sites[:n_cal])
    proper_train_sites = set(perm_sites[n_cal:])

    assert proper_train_sites.isdisjoint(cal_sites)
    tr_idx = np.flatnonzero(np.isin(sites_arr, list(proper_train_sites)))
    ca_idx = np.flatnonzero(np.isin(sites_arr, list(cal_sites)))

    sp_tr = set(df.iloc[tr_idx]["Specimen_ID"])
    sp_ca = set(df.iloc[ca_idx]["Specimen_ID"])
    assert sp_tr.isdisjoint(sp_ca)
    return tr_idx, ca_idx, proper_train_sites, cal_sites


def _compute_feature_ranges(fac_g: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute empirical min, P05, median, P95, max across Facciorusso training data."""
    spec_df = fac_g.drop_duplicates(subset=["Specimen_ID"]).copy()
    if "Density_Mg_m3" not in spec_df.columns or spec_df["Density_Mg_m3"].isna().any():
        spec_df["Density_Mg_m3"] = spec_df["UnitWeight_kN_m3"] / GRAVITY_KPA_PER_MG

    ranges: dict[str, dict[str, float]] = {}
    for col in ("PI_pct", "LL_pct", "p_eff_kpa", "Density_Mg_m3", "UnitWeight_kN_m3", "depth_m"):
        vals = pd.to_numeric(spec_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        ranges[col] = {
            "min": float(np.min(vals)),
            "p05": float(np.quantile(vals, 0.05)),
            "median": float(np.median(vals)),
            "p95": float(np.quantile(vals, 0.95)),
            "max": float(np.max(vals)),
        }

    gamma_vals = pd.to_numeric(fac_g["Shear_Strain_pct"], errors="coerce").dropna().to_numpy(dtype=float)
    ranges["Shear_Strain_pct"] = {
        "min": float(np.min(gamma_vals)),
        "p05": float(np.quantile(gamma_vals, 0.05)),
        "median": float(np.median(gamma_vals)),
        "p95": float(np.quantile(gamma_vals, 0.95)),
        "max": float(np.max(gamma_vals)),
    }
    return ranges


def _extract_polito_showcase(fac_medians: dict[str, float]) -> dict[str, dict[str, Any]]:
    """Extract 8 diverse unseen PoliTO RC specimens with zero overlap with Facciorusso."""
    cian_pts, cian_cur = load_ciancimino()
    dedup_path = REPO_ROOT / "results" / "ciancimino_curves_dedup.csv"
    if dedup_path.exists():
        dedup_df = pd.read_csv(dedup_path)
        dup_ids = set(dedup_df.loc[dedup_df["is_duplicate_of_facciorusso"].fillna(False), "curve_id"])
    else:
        dup_ids = set()

    showcase: dict[str, dict[str, Any]] = {}
    for sid, tag in POLITO_SPECIMEN_SHOWCASE:
        assert sid not in dup_ids, f"{sid} overlaps Facciorusso!"
        c_row = cian_cur[cian_cur["Specimen_ID"] == sid]
        assert len(c_row) == 1, f"Expected 1 metadata row for {sid}, found {len(c_row)}"
        row = c_row.iloc[0]
        assert row["test_type"] == "RC" and bool(row["is_fine_grained"])

        pts_raw = cian_pts[cian_pts["Specimen_ID"] == sid].copy()
        pts_harm, _ = harmonize_external_dataframe(
            pts_raw,
            "ciancimino",
            ocr_mode="default_1",
            freq_mode="default_1hz",
            fit_medians=fac_medians,
        )
        pts_harm = pts_harm.sort_values("gamma_pct").reset_index(drop=True)

        ll_val = float(row["LL_pct"]) if pd.notna(row["LL_pct"]) else float(fac_medians["LL_pct"])
        uw_val = (
            float(row["UnitWeight_kN_m3"])
            if pd.notna(row["UnitWeight_kN_m3"])
            else float(fac_medians["UnitWeight_kN_m3"])
        )
        depth_val = float(row["depth_m"]) if pd.notna(row["depth_m"]) else float(fac_medians["depth_m"])
        rho_val = uw_val / GRAVITY_KPA_PER_MG

        showcase[sid] = {
            "label": f"{sid} — {tag}",
            "metadata": {
                "Specimen_ID": sid,
                "tag": tag,
                "PI_pct": float(row["PI_pct"]),
                "LL_pct": ll_val,
                "p_eff_kpa": float(row["p_eff_kpa"]),
                "UnitWeight_kN_m3": uw_val,
                "Density_Mg_m3": float(rho_val),
                "depth_m": depth_val,
                "D_method_code": str(row["D_method_code"]),
                "D_method": str(row["D_method"]),
                "Municipality": str(row["Municipality"]),
                "Soil_material": str(row["Soil_material"]) if row["Soil_material"] else "Fine-grained",
                "OCR": float(row["OCR"]) if pd.notna(row["OCR"]) else float("nan"),
                "n_points": int(len(pts_harm)),
            },
            "lab_points": pts_harm[
                ["gamma_pct", "G_Gmax", "Damping_Ratio_pct"]
            ].copy(),
        }
    return showcase


def build_bundle(out_path: Path = DEFAULT_BUNDLE_PATH) -> dict[str, Any]:
    """Train frozen point + UQ models on Facciorusso 164 and save compact joblib bundle."""
    t0 = time.perf_counter()
    fac_raw = load_facciorusso(include_xlsx_metadata=True)
    fac_harm, fac_medians = harmonize_external_dataframe(
        fac_raw, "facciorusso", ocr_mode="default_1", freq_mode="default_1hz"
    )
    fac_g = _filter_valid_target_rows(fac_harm, "G_Gmax", require_measured_flag=False)
    fac_d = _filter_valid_target_rows(fac_harm, "Damping_Ratio_pct", require_measured_flag=True)

    assert fac_g["Specimen_ID"].nunique() == 164 and len(fac_g) == 2863
    assert fac_d["Specimen_ID"].nunique() == 164 and len(fac_d) == 2673

    models: dict[str, dict[str, Any]] = {"g_gmax": {}, "damping": {}}
    uq_calibrators: dict[str, dict[str, dict[str, Any]]] = {"g_gmax": {}, "damping": {}}

    for target_type, target_col, train_df in (
        ("g_gmax", "G_Gmax", fac_g),
        ("damping", "Damping_Ratio_pct", fac_d),
    ):
        y_all = train_df[target_col].to_numpy(dtype=float)
        for model_name in FEATURE_NAMES_TO_TRAIN:
            m = build_model(
                model_name,
                target_type=target_type,  # type: ignore[arg-type]
                feature_cols=COMMON_FEATURES_NO_OCR,
                seed=RANDOM_SEED,
            )
            m.fit(train_df, y_all)
            models[target_type][model_name] = m

        # Strict 80/20 site-disjoint proper-train vs. calibration split
        tr_idx, ca_idx, prop_sites, cal_sites = _split_sites_80_20(
            train_df, cal_frac=0.20, seed=RANDOM_SEED
        )
        prop_df = train_df.iloc[tr_idx].reset_index(drop=True)
        cal_df = train_df.iloc[ca_idx].reset_index(drop=True)
        y_prop = y_all[tr_idx]
        y_cal = y_all[ca_idx]

        # Fit primary backbones on proper-train for homoscedastic fixed conformal baseline
        fixed_abs_residuals: dict[str, np.ndarray] = {}
        for bb in PRIMARY_BACKBONES:
            m_prop = build_model(
                bb,
                target_type=target_type,  # type: ignore[arg-type]
                feature_cols=COMMON_FEATURES_NO_OCR,
                seed=RANDOM_SEED,
            )
            m_prop.fit(prop_df, y_prop)
            yhat_cal = m_prop.predict(cal_df)
            fixed_abs_residuals[bb] = np.abs(y_cal - yhat_cal)

        for alpha, level_key in ((0.05, "95"), (0.32, "68")):
            cqr = ResidualMultiQuantileCQRModel(
                target_type=target_type,  # type: ignore[arg-type]
                alpha=alpha,
                feature_cols=COMMON_FEATURES_NO_OCR,
                seed=RANDOM_SEED,
                stabilize_floor=True,
            )
            cqr.fit_quantiles(prop_df, y_prop)
            s_cal = cqr.calibrate(cal_df, y_cal)
            q_add = cqr.calibrate_additive(cal_df, y_cal)
            fixed_q = {
                bb: _finite_sample_conformal_quantile(res_arr, alpha)
                for bb, res_arr in fixed_abs_residuals.items()
            }
            uq_calibrators[target_type][level_key] = {
                "alpha": alpha,
                "cqr_model": cqr,
                "s_cal": float(s_cal),
                "q_add": float(q_add),
                "fixed_q": fixed_q,
                "n_proper_sites": len(prop_sites),
                "n_cal_sites": len(cal_sites),
                "n_proper_specimens": int(prop_df["Specimen_ID"].nunique()),
                "n_cal_specimens": int(cal_df["Specimen_ID"].nunique()),
                "n_cal_points": int(len(cal_df)),
            }

    feature_ranges = _compute_feature_ranges(fac_g)
    polito_specimens = _extract_polito_showcase(fac_medians)

    bundle: dict[str, Any] = {
        "metadata": {
            "random_seed": RANDOM_SEED,
            "training_archive": "Facciorusso (164 specimens)",
            "n_specimens": 164,
            "n_sites": int(fac_g["Site"].nunique()),
            "n_g_gmax_points": int(len(fac_g)),
            "n_damping_measured_points": int(len(fac_d)),
            "feature_cols": list(COMMON_FEATURES_NO_OCR),
            "ocr_regime": "Common-Feature (OCR=1.0)",
            "darendeli_freq_hz": 1.0,
            "fac_medians": fac_medians,
            "build_seconds": round(time.perf_counter() - t0, 2),
        },
        "models": models,
        "uq_calibrators": uq_calibrators,
        "feature_ranges": feature_ranges,
        "polito_specimens": polito_specimens,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path, compress=0)
    return bundle


def main() -> None:
    t0 = time.perf_counter()
    bundle = build_bundle(DEFAULT_BUNDLE_PATH)
    size_mb = DEFAULT_BUNDLE_PATH.stat().st_size / (1024.0 * 1024.0)
    print(
        f"Saved bundle to {DEFAULT_BUNDLE_PATH} ({size_mb:.2f} MB) in {time.perf_counter() - t0:.2f}s"
    )
    print(
        f"Training: {bundle['metadata']['n_specimens']} specimens, "
        f"{bundle['metadata']['n_g_gmax_points']} G/Gmax pts, "
        f"{bundle['metadata']['n_damping_measured_points']} measured D pts"
    )
    for tgt in ("g_gmax", "damping"):
        for lvl in ("95", "68"):
            cal = bundle["uq_calibrators"][tgt][lvl]
            print(
                f"  UQ[{tgt}@{lvl}%]: cal={cal['n_cal_sites']} sites / {cal['n_cal_specimens']} curves | "
                f"s_cal={cal['s_cal']:.3f}, q_add={cal['q_add']:.4f}, "
                f"q_fixed(CB)={cal['fixed_q']['CatBoost-PhysRes-TotalIso']:.4f}"
            )
    print(f"PoliTO RC showcase specimens: {len(bundle['polito_specimens'])}")


if __name__ == "__main__":
    main()
