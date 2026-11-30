"""Data loaders for the Facciorusso, Ciancimino, and Gaudiosi Italian RC/CTS databases."""

from __future__ import annotations

import io
import math
import pathlib
import re
import zipfile
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import scipy.io

from rc_audit.config import (
    CDSDSS_K0,
    CIANCIMINO_MAT,
    DARENDELI_DEFAULT_FREQ_HZ,
    FACCIORUSSO_CSV,
    FACCIORUSSO_XLSX,
    GAUDIOSI_ZIP,
)

FINE_GRAINED_USCS = {"CL", "CH", "ML", "MH", "CL-ML"}
SAND_MATERIAL_PATTERNS = ("(SM)", "(SC)", "(SC-SM)", "SILTY SAND", "CLAYEY SAND")

D_METHOD_CODES = {
    "Free Vibration Decay": "FVD",
    "Half-power Bandwidth": "HPB",
    "Resonance Factor": "RF",
}


def _to_scalar(val: Any) -> float:
    """Convert MATLAB-loaded scalar or empty ndarray to Python float (NaN if empty)."""
    if val is None:
        return float("nan")
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return float("nan")
        return float(val.flat[0])
    if isinstance(val, (list, tuple)):
        if len(val) == 0:
            return float("nan")
        return float(val[0])
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _to_str(val: Any) -> str | None:
    """Convert MATLAB-loaded string or empty ndarray to stripped string or None."""
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return None
        val = val.flat[0]
    s = str(val).strip()
    return s if s else None


def _utm33n_to_latlon(easting: float, northing: float) -> tuple[float, float]:
    """Convert WGS84 UTM Zone 33N (meters) to (lat, lon) in decimal degrees."""
    if np.isnan(easting) or np.isnan(northing):
        return float("nan"), float("nan")
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)

    x = easting - 500000.0
    y = northing
    m = y / k0
    mu = m / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * math.sin(8.0 * mu)
    )
    sin_p = math.sin(phi1)
    cos_p = math.cos(phi1)
    tan_p = math.tan(phi1)

    n1 = a / math.sqrt(1.0 - e2 * sin_p**2)
    t1 = tan_p**2
    c1 = ep2 * cos_p**2
    r1 = a * (1.0 - e2) / ((1.0 - e2 * sin_p**2) ** 1.5)
    d = x / (n1 * k0)

    lat = phi1 - (n1 * tan_p / r1) * (
        d**2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1**2 - 9.0 * ep2) * d**4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1**2 - 252.0 * ep2 - 3.0 * c1**2)
        * d**6
        / 720.0
    )
    lon0 = math.radians(15.0)  # UTM Zone 33 central meridian
    lon = lon0 + (
        d
        - (1.0 + 2.0 * t1 + c1) * d**3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1**2 + 8.0 * ep2 + 24.0 * t1**2)
        * d**5
        / 120.0
    ) / cos_p
    return math.degrees(lat), math.degrees(lon)


def _parse_facciorusso_xlsx_dataset() -> pd.DataFrame:
    """Extract specimen-level metadata (Site, coordinates, thresholds gl/gv) from Excel Dataset sheet."""
    wb = openpyxl.load_workbook(FACCIORUSSO_XLSX, read_only=True, data_only=True)
    ws = wb["Dataset"]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    records: list[dict[str, Any]] = []
    for r in rows[3:]:
        if r[0] not in (None, "") and isinstance(r[0], (int, float)):
            no_val = int(r[0])
            records.append(
                {
                    "Specimen_ID": f"SPEC_{no_val:03d}",
                    "Site": str(r[1]).strip() if r[1] is not None else "",
                    "BH": str(r[2]).strip() if r[2] is not None else "",
                    "lat": pd.to_numeric(r[3], errors="coerce"),
                    "lon": pd.to_numeric(r[4], errors="coerce"),
                    "Sample": str(r[6]).strip() if r[6] is not None else "",
                    "Test": str(r[7]).strip() if r[7] is not None else "",
                    "depth_m": pd.to_numeric(r[8], errors="coerce"),
                    "Gs": pd.to_numeric(r[9], errors="coerce"),
                    "preconsolidation_kpa": pd.to_numeric(r[16], errors="coerce"),
                    "gamma_l_pct": pd.to_numeric(r[19], errors="coerce"),
                    "gamma_v_pct": pd.to_numeric(r[20], errors="coerce"),
                }
            )
    return pd.DataFrame(records)


def load_facciorusso(include_xlsx_metadata: bool = True) -> pd.DataFrame:
    """Load the Facciorusso (2020/2021) Italian clays RC/CTS archive."""
    df = pd.read_csv(FACCIORUSSO_CSV)
    if include_xlsx_metadata and FACCIORUSSO_XLSX.exists():
        meta = _parse_facciorusso_xlsx_dataset()
        df = df.merge(meta, on="Specimen_ID", how="left", validate="many_to_one")
    else:
        df["Site"] = df["Specimen_ID"]
        df["lat"] = np.nan
        df["lon"] = np.nan
        df["depth_m"] = np.nan
        df["Test"] = "RC"
        df["gamma_l_pct"] = np.nan
        df["gamma_v_pct"] = np.nan

    df["dataset"] = "facciorusso"
    df["curve_id"] = df["Specimen_ID"]
    df["gamma_pct"] = df["Shear_Strain_pct"].astype(float)
    df["p_eff_kpa"] = df["Confining_Pressure_kPa"].astype(float)
    df["UnitWeight_kN_m3"] = df["Density_Mg_m3"].astype(float) * 9.80665
    df["freq_hz"] = DARENDELI_DEFAULT_FREQ_HZ
    df["is_fine_grained"] = True
    df["site_or_municipality"] = df["Site"].astype(str).str.strip()
    return df


def _is_ciancimino_fine_grained(pi_pct: float, soil_material: str | None) -> bool:
    """Flag fine-grained specimens: PI > 0 and excluding SM/SC sands."""
    if np.isnan(pi_pct) or pi_pct <= 0.0:
        return False
    if soil_material:
        upper = soil_material.upper()
        if any(pat in upper for pat in SAND_MATERIAL_PATTERNS):
            return False
    return True


def load_ciancimino() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all 252 specimens from Ciancimino et al. (2023) MAT database."""
    mat = scipy.io.loadmat(CIANCIMINO_MAT, simplify_cells=True)
    data = mat["Data"]

    curve_records: list[dict[str, Any]] = []
    point_frames: list[pd.DataFrame] = []

    for item in data:
        sid = str(item["ID"]).strip()
        gi = item["General_info"]
        pp = item["Physical_properties"]
        ip = pp["Index_properties"]
        psd = pp["PSD"]
        td = item["Testing_Data"]

        if isinstance(td.get("RC"), dict):
            test_type = "RC"
        elif isinstance(td.get("CDSDSS"), dict):
            test_type = "CDSDSS"
        else:
            raise ValueError(f"Unknown test structure for Ciancimino ID {sid}")

        sub = td[test_type]
        p_kpa = _to_scalar(td.get("p_kPa"))
        sigma_v_kpa = _to_scalar(td.get("sigma_v_kPa"))
        if test_type == "RC":
            p_eff_kpa = p_kpa
        else:
            p_eff_kpa = ((1.0 + 2.0 * CDSDSS_K0) / 3.0) * sigma_v_kpa

        d_method_full = _to_str(sub.get("D_method"))
        d_method_code = D_METHOD_CODES.get(d_method_full, d_method_full)
        f_hz_arr = sub.get("f_Hz")
        if isinstance(f_hz_arr, np.ndarray) and f_hz_arr.size > 0:
            f_hz_curve = float(np.nanmedian(f_hz_arr.astype(float)))
            f_hz_pts = f_hz_arr.astype(float)
        else:
            f_hz_curve = _to_scalar(f_hz_arr)
            f_hz_pts = None

        g_arr = np.atleast_1d(sub["g_perc"]).astype(float)
        g_mpa_arr = np.atleast_1d(sub["G_MPa"]).astype(float)
        g_g0_arr = np.atleast_1d(sub["G_G0"]).astype(float)
        d_arr = np.atleast_1d(sub["D_perc"]).astype(float)

        g0_lab_mpa = float(g_mpa_arr[0]) if len(g_mpa_arr) > 0 else float("nan")
        g0_field_mpa = _to_scalar(gi.get("G0_field_MPa"))
        soil_material = _to_str(gi.get("Soil_material"))
        pi_pct = _to_scalar(ip.get("PI_perc"))
        fine_flag = _is_ciancimino_fine_grained(pi_pct, soil_material)
        municipality = _to_str(gi.get("Municipality")) or ""
        lat = _to_scalar(gi.get("Latitude_degree"))
        lon = _to_scalar(gi.get("Longitude_degree"))
        depth_m = _to_scalar(gi.get("Depth_m"))
        ocr = _to_scalar(td.get("OCR"))

        ll_pct = _to_scalar(ip.get("wl_perc"))
        unit_weight = _to_scalar(pp.get("UnitWeight_kN_m3"))

        curve_meta = {
            "dataset": "ciancimino",
            "curve_id": sid,
            "Specimen_ID": sid,
            "test_type": test_type,
            "D_method": d_method_full,
            "D_method_code": d_method_code,
            "f_Hz": f_hz_curve,
            "G0_field_MPa": g0_field_mpa,
            "G0_lab_MPa": g0_lab_mpa,
            "p_kPa": p_kpa,
            "sigma_v_kPa": sigma_v_kpa,
            "p_eff_kpa": p_eff_kpa,
            "OCR": ocr,
            "PI_pct": pi_pct,
            "LL_pct": ll_pct,
            "wn_pct": _to_scalar(ip.get("wn_perc")),
            "ei": _to_scalar(td.get("ei")),
            "ec": _to_scalar(td.get("ec")),
            "UnitWeight_kN_m3": unit_weight,
            "depth_m": depth_m,
            "Municipality": municipality,
            "site_or_municipality": municipality,
            "lat": lat,
            "lon": lon,
            "Soil_material": soil_material or "",
            "Gravel_perc": _to_scalar(psd.get("Gravel_perc")),
            "Sand_perc": _to_scalar(psd.get("Sand_perc")),
            "Silt_perc": _to_scalar(psd.get("Silt_perc")),
            "Clay_perc": _to_scalar(psd.get("Clay_perc")),
            "is_fine_grained": fine_flag,
            "n_points": len(g_arr),
        }
        curve_records.append(curve_meta)

        pts = pd.DataFrame(
            {
                "dataset": "ciancimino",
                "curve_id": sid,
                "Specimen_ID": sid,
                "test_type": test_type,
                "D_method": d_method_full,
                "D_method_code": d_method_code,
                "gamma_pct": g_arr,
                "G_MPa": g_mpa_arr,
                "G_Gmax": g_g0_arr,
                "Damping_Ratio_pct": d_arr,
                "f_Hz": f_hz_pts if f_hz_pts is not None else f_hz_curve,
                "p_eff_kpa": p_eff_kpa,
                "OCR": ocr,
                "PI_pct": pi_pct,
                "LL_pct": ll_pct,
                "UnitWeight_kN_m3": unit_weight,
                "depth_m": depth_m,
                "site_or_municipality": municipality,
                "lat": lat,
                "lon": lon,
                "is_fine_grained": fine_flag,
            }
        )
        point_frames.append(pts)

    curves_df = pd.DataFrame(curve_records)
    points_df = pd.concat(point_frames, ignore_index=True)
    return points_df, curves_df


def _parse_freq_numeric(val: Any) -> float:
    """Parse Gaudiosi loading frequency string (single float or range like '0.15-0.35')."""
    if pd.isna(val):
        return float("nan")
    s = str(val).strip()
    if not s:
        return float("nan")
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    if not nums:
        return float("nan")
    return float(np.mean(nums))


def _resolve_gaudiosi_raw_paths(
    meta: pd.DataFrame, raw_csvs: list[str]
) -> tuple[list[str], list[str], dict[str, int]]:
    """Bijectively match all 485 Gaudiosi metadata rows to raw CSV paths inside the zip."""
    # Index raw CSVs by (eg_unit, stem) and by stem
    by_stem: dict[str, list[str]] = {}
    by_unit_stem: dict[tuple[str, str], str] = {}
    for p in raw_csvs:
        parts = p.split("/")
        eg_folder = parts[1].strip()
        stem = pathlib.Path(p).stem
        by_stem.setdefault(stem, []).append(p)
        by_unit_stem[(eg_folder, stem)] = p

    used: set[str] = set()
    matched_paths: list[str] = [""] * len(meta)
    match_modes: list[str] = [""] * len(meta)

    # 1) Disambiguate duplicate Root_of_the_Filename rows ordered by confining pressure
    dup_groups = meta[meta.duplicated("Root_of_the_Filename", keep=False)].groupby(
        "Root_of_the_Filename", sort=False
    )
    dup_overrides: dict[int, str] = {}
    for root_name, grp in dup_groups:
        grp_sorted = grp.sort_values("p' or s'a or s'r (kPa)")
        indices = list(grp_sorted.index)
        base_prefix = re.sub(r"_?2$", "", str(root_name).strip())
        # Candidate stems in zip for _1 and _2
        for idx, suffix_num in zip(indices, [1, 2]):
            eg = str(meta.loc[idx, "eg-unit SM"]).strip()
            candidates = [
                f"{base_prefix}_{suffix_num}",
                f"{base_prefix}{suffix_num}",
            ]
            chosen = None
            for cand in candidates:
                if (eg, cand) in by_unit_stem:
                    chosen = by_unit_stem[(eg, cand)]
                    break
                if cand in by_stem and len(by_stem[cand]) == 1:
                    chosen = by_stem[cand][0]
                    break
            if chosen is not None:
                dup_overrides[idx] = chosen

    exact_count = 0
    norm_count = 0

    # Explicit normalized overrides for remaining naming discrepancies
    explicit_stem_map = {
        "Colmurano_RC": "Colmurano_RC_DHP",
        "Colmurano_RC_RC1": "Colmurano_RC_DRF",
        "Monte_Rinaldo": "MonteRinaldo",
        "Camporotondo_di_Fiastrone_RC": "Camporotondo_di_Fiastrone_RC_",
        "San_Severino_Marche_S1_C2": "San_Severino_Marche_S1_C2_1",
    }

    for idx, row in meta.iterrows():
        raw_root = str(row["Root_of_the_Filename"])
        stripped_root = raw_root.strip()
        eg = str(row["eg-unit SM"]).strip()

        if idx in dup_overrides:
            p = dup_overrides[idx]
            mode = "normalized_dup"
            norm_count += 1
        elif (eg, raw_root) in by_unit_stem and by_unit_stem[(eg, raw_root)] not in used:
            p = by_unit_stem[(eg, raw_root)]
            mode = "exact"
            exact_count += 1
        elif raw_root in by_stem and len(by_stem[raw_root]) == 1 and by_stem[raw_root][0] not in used:
            p = by_stem[raw_root][0]
            mode = "exact"
            exact_count += 1
        elif raw_root == "LAquila_MA2_S2_1_C2_RC" and (eg, "LAquila_MA2_S2_1_C1_RC") in by_unit_stem:
            # CL folder contains a duplicate copy of C1 mislabeled for the C2 row
            p = by_unit_stem[(eg, "LAquila_MA2_S2_1_C1_RC")]
            mode = "normalized_folder"
            norm_count += 1
        else:
            cand_stem = explicit_stem_map.get(stripped_root)
            if cand_stem is None:
                # e.g. Belforte_del_Chienti_RC1 -> Belforte_del_Chienti_RC_1
                cand_stem = re.sub(r"_RC(\d+)$", r"_RC_\1", stripped_root)
            if (eg, cand_stem) in by_unit_stem and by_unit_stem[(eg, cand_stem)] not in used:
                p = by_unit_stem[(eg, cand_stem)]
            elif cand_stem in by_stem:
                avail = [c for c in by_stem[cand_stem] if c not in used]
                if not avail:
                    raise RuntimeError(f"Gaudiosi file already consumed for {raw_root!r}")
                p = avail[0]
            else:
                raise RuntimeError(f"Could not resolve raw CSV for Gaudiosi row {idx}: {raw_root!r}")
            mode = "normalized"
            norm_count += 1

        used.add(p)
        matched_paths[idx] = p
        match_modes[idx] = mode

    stats = {
        "total_metadata_rows": len(meta),
        "total_raw_csvs": len(raw_csvs),
        "matched_curves": len(used),
        "exact_matches": exact_count,
        "normalized_matches": norm_count,
    }
    return matched_paths, match_modes, stats


def load_gaudiosi() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Load Gaudiosi et al. (2023) MS studies metadata and all 485 raw CSV curves."""
    with zipfile.ZipFile(GAUDIOSI_ZIP) as zf:
        with zf.open(
            "MS_STUDIES_G_G0_AND_D_CURVES_WITH_EG-UNIT_ver3/metadata_file_ver3.xlsx"
        ) as f:
            meta = pd.read_excel(io.BytesIO(f.read()), sheet_name="Foglio1", engine="openpyxl")

        raw_csvs = sorted(
            n for n in zf.namelist() if "/raw/" in n and n.lower().endswith(".csv")
        )
        matched_paths, match_modes, stats = _resolve_gaudiosi_raw_paths(meta, raw_csvs)

        curve_records: list[dict[str, Any]] = []
        point_frames: list[pd.DataFrame] = []

        for idx, row in meta.iterrows():
            raw_path = matched_paths[idx]
            uscs_raw = row["USCS classification"]
            uscs = str(uscs_raw).strip() if pd.notna(uscs_raw) else None
            eg_unit = str(row["eg-unit SM"]).strip() if pd.notna(row["eg-unit SM"]) else ""
            macroarea = str(row["Macroeare of the Seismic Microzonation Studies"]).strip()
            municipality = (
                str(row["Municipality"]).strip() if pd.notna(row["Municipality"]) else ""
            )
            test_type = (
                str(row["Type of laboratory test"]).strip()
                if pd.notna(row["Type of laboratory test"])
                else ""
            )
            top_d = pd.to_numeric(
                row["top depth of the sample [m from the s.l.]"], errors="coerce"
            )
            bot_d = pd.to_numeric(
                row["bottom depth  of the sample [m from the s.l.]"], errors="coerce"
            )
            depth_m = float(np.nanmean([top_d, bot_d])) if not (np.isnan(top_d) and np.isnan(bot_d)) else float("nan")

            x_utm = pd.to_numeric(row["X [WGS84 - UTM 33N; m]"], errors="coerce")
            y_utm = pd.to_numeric(row["Y  [WGS84 - UTM 33N; m]"], errors="coerce")
            lat, lon = _utm33n_to_latlon(float(x_utm), float(y_utm))

            pi_pct = pd.to_numeric(row["PI\n (%)"], errors="coerce")
            ll_pct = pd.to_numeric(row["wL\n (%)"], errors="coerce")
            unit_weight = pd.to_numeric(row["γ [kN/m3]"], errors="coerce")
            p_eff_kpa = pd.to_numeric(row["p' or s'a or s'r (kPa)"], errors="coerce")
            ocr = pd.to_numeric(row["OCR"], errors="coerce")
            g0_mpa = pd.to_numeric(row["G at the lowest strain level (MPa)"], errors="coerce")
            f_hz = _parse_freq_numeric(row["loading frequency (Hz)"])
            fine_flag = bool(uscs in FINE_GRAINED_USCS)

            stem = pathlib.Path(raw_path).stem
            curve_id = f"GAU_{idx:03d}_{stem}"

            with zf.open(raw_path) as cf:
                raw_df = pd.read_csv(cf)
            raw_df.columns = [c.strip() for c in raw_df.columns]
            gamma_vals = pd.to_numeric(raw_df.iloc[:, 0], errors="coerce")
            gg0_vals = pd.to_numeric(raw_df.iloc[:, 1], errors="coerce")
            d_vals = pd.to_numeric(raw_df.iloc[:, 2], errors="coerce")

            valid_mask = gamma_vals.notna() & gg0_vals.notna()
            gamma_vals = gamma_vals[valid_mask].to_numpy(dtype=float)
            gg0_vals = gg0_vals[valid_mask].to_numpy(dtype=float)
            d_vals = d_vals[valid_mask].to_numpy(dtype=float)

            curve_records.append(
                {
                    "dataset": "gaudiosi",
                    "curve_id": curve_id,
                    "meta_index": idx,
                    "Root_of_the_Filename": str(row["Root_of_the_Filename"]).strip(),
                    "raw_csv_path": raw_path,
                    "match_mode": match_modes[idx],
                    "Macroarea": macroarea,
                    "Municipality": municipality,
                    "site_or_municipality": f"{macroarea} | {municipality}",
                    "test_type": test_type,
                    "USCS": uscs,
                    "eg_unit": eg_unit,
                    "is_fine_grained": fine_flag,
                    "depth_m": depth_m,
                    "p_eff_kpa": float(p_eff_kpa),
                    "PI_pct": float(pi_pct),
                    "LL_pct": float(ll_pct),
                    "UnitWeight_kN_m3": float(unit_weight),
                    "OCR": float(ocr),
                    "f_Hz": f_hz,
                    "G0_lowest_MPa": float(g0_mpa),
                    "lat": lat,
                    "lon": lon,
                    "n_points": len(gamma_vals),
                    "n_valid_d": int(np.sum(~np.isnan(d_vals))),
                }
            )

            pts = pd.DataFrame(
                {
                    "dataset": "gaudiosi",
                    "curve_id": curve_id,
                    "Macroarea": macroarea,
                    "Municipality": municipality,
                    "site_or_municipality": municipality,
                    "test_type": test_type,
                    "USCS": uscs,
                    "is_fine_grained": fine_flag,
                    "gamma_pct": gamma_vals,
                    "G_Gmax": gg0_vals,
                    "Damping_Ratio_pct": d_vals,
                    "f_Hz": f_hz,
                    "p_eff_kpa": float(p_eff_kpa),
                    "PI_pct": float(pi_pct),
                    "LL_pct": float(ll_pct),
                    "UnitWeight_kN_m3": float(unit_weight),
                    "OCR": float(ocr),
                    "depth_m": depth_m,
                    "lat": lat,
                    "lon": lon,
                }
            )
            point_frames.append(pts)

    curves_df = pd.DataFrame(curve_records)
    points_df = pd.concat(point_frames, ignore_index=True)
    return points_df, curves_df, stats
