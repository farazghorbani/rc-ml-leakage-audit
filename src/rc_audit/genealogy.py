"""Cross-database curve genealogy overlap detector and empirical G0 field-vs-lab audit."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from rc_audit.config import CDSDSS_K0


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance (km) between two WGS84 points."""
    if any(np.isnan([lat1, lon1, lat2, lon2])):
        return float("nan")
    radius_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return float(2.0 * radius_km * math.asin(math.sqrt(a)))


def _prepare_curve_dict(pts_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Index point-level curve tables by curve_id for fast pairwise comparisons."""
    curves: dict[str, dict[str, Any]] = {}
    for cid, grp in pts_df.groupby("curve_id", sort=False):
        g = grp.sort_values("gamma_pct")
        gamma = np.maximum(g["gamma_pct"].to_numpy(dtype=float), 1e-12)
        first = g.iloc[0]
        curves[str(cid)] = {
            "gamma": gamma,
            "log_g": np.log10(gamma),
            "gg0": g["G_Gmax"].to_numpy(dtype=float),
            "d": g["Damping_Ratio_pct"].to_numpy(dtype=float),
            "pi": float(first["PI_pct"]) if "PI_pct" in g.columns and pd.notna(first["PI_pct"]) else float("nan"),
            "p": float(first["p_eff_kpa"]) if "p_eff_kpa" in g.columns and pd.notna(first["p_eff_kpa"]) else float("nan"),
            "depth": float(first["depth_m"]) if "depth_m" in g.columns and pd.notna(first["depth_m"]) else float("nan"),
            "site": str(first["site_or_municipality"]) if "site_or_municipality" in g.columns else "",
            "macroarea": str(first["Macroarea"]) if "Macroarea" in g.columns and pd.notna(first["Macroarea"]) else "",
            "lat": float(first["lat"]) if "lat" in g.columns and pd.notna(first["lat"]) else float("nan"),
            "lon": float(first["lon"]) if "lon" in g.columns and pd.notna(first["lon"]) else float("nan"),
            "test_type": str(first["test_type"]) if "test_type" in g.columns and pd.notna(first["test_type"]) else "",
            "n": len(g),
        }
    return curves


def _pressure_compatible(pa: float, pb: float) -> bool:
    """Check whether effective confining pressures match directly or via K0=0.5 CDSDSS factor (2/3)."""
    if np.isnan(pa) or np.isnan(pb) or pa <= 0 or pb <= 0:
        return True
    if abs(pa - pb) / max(pa, pb) <= 0.06:
        return True
    ratio = min(pa, pb) / max(pa, pb)
    return abs(ratio - (2.0 / 3.0)) <= 0.04


def find_pairwise_curve_overlaps(
    pts_a: pd.DataFrame,
    pts_b: pd.DataFrame,
    db_a: str,
    db_b: str,
) -> pd.DataFrame:
    """Detect exact and re-processed specimen duplicates between two harmonized curve tables."""
    ca = _prepare_curve_dict(pts_a)
    cb = _prepare_curve_dict(pts_b)
    records: list[dict[str, Any]] = []

    for ka, va in ca.items():
        if va["n"] < 3:
            continue
        va_min, va_max = va["log_g"][0], va["log_g"][-1]
        for kb, vb in cb.items():
            if vb["n"] < 3:
                continue
            vb_min, vb_max = vb["log_g"][0], vb["log_g"][-1]
            # Fast strain-interval overlap rejection
            if va_max < vb_min - 0.05 or vb_max < va_min - 0.05:
                continue

            p_ok = _pressure_compatible(va["p"], vb["p"])
            if not p_ok:
                continue

            dist_km = _haversine_km(va["lat"], va["lon"], vb["lat"], vb["lon"])
            spatial_ok = np.isnan(dist_km) or dist_km <= 5.0
            if not spatial_ok:
                continue

            dz = (
                abs(va["depth"] - vb["depth"])
                if not (np.isnan(va["depth"]) or np.isnan(vb["depth"]))
                else float("nan")
            )
            depth_ok = np.isnan(dz) or dz <= 1.0
            if not depth_ok:
                continue

            dpi = (
                abs(va["pi"] - vb["pi"])
                if not (np.isnan(va["pi"]) or np.isnan(vb["pi"]))
                else float("nan")
            )
            pi_ok = np.isnan(dpi) or dpi <= 5.0
            if not pi_ok:
                continue

            # Compute closest point matches in log10(gamma) space only for compatible candidates
            diffs_log = np.abs(va["log_g"][:, None] - vb["log_g"][None, :])
            min_idx = np.argmin(diffs_log, axis=1)
            min_dlog = diffs_log[np.arange(va["n"]), min_idx]
            close = min_dlog <= 0.03
            n_close = int(close.sum())
            min_len = min(va["n"], vb["n"])
            matched_frac = n_close / min_len if min_len > 0 else 0.0

            mean_dg = (
                float(np.mean(np.abs(va["gg0"][close] - vb["gg0"][min_idx[close]])))
                if n_close > 0
                else float("nan")
            )
            if n_close > 0:
                da, db_vals = va["d"][close], vb["d"][min_idx[close]]
                both_d = (~np.isnan(da)) & (~np.isnan(db_vals))
                mean_dd = (
                    float(np.mean(np.abs(da[both_d] - db_vals[both_d])))
                    if both_d.any()
                    else float("nan")
                )
            else:
                mean_dd = float("nan")

            is_tier1 = (
                n_close >= 4
                and matched_frac >= 0.75
                and not np.isnan(mean_dg)
                and mean_dg <= 0.005
                and (np.isnan(mean_dd) or mean_dd <= 0.25)
            )

            is_tier2_meta = (
                (not is_tier1)
                and (not np.isnan(dist_km) and dist_km <= 2.0)
                and (not np.isnan(dz) and dz <= 0.25)
                and (np.isnan(dpi) or dpi <= 1.0)
            )
            if not (is_tier1 or is_tier2_meta):
                continue

            # Interpolated curve RMSE across shared strain overlap
            g_min = max(va["gamma"][0], vb["gamma"][0])
            g_max = min(va["gamma"][-1], vb["gamma"][-1])
            if g_max > g_min:
                grid = np.geomspace(g_min, g_max, 20)
                ga_i = np.interp(np.log10(grid), va["log_g"], va["gg0"])
                gb_i = np.interp(np.log10(grid), vb["log_g"], vb["gg0"])
                interp_rmse_g = float(np.sqrt(np.mean((ga_i - gb_i) ** 2)))
            else:
                interp_rmse_g = float("nan")

            is_tier2 = is_tier2_meta and (
                not np.isnan(interp_rmse_g) and interp_rmse_g <= 0.04
            )

            if is_tier1 or is_tier2:
                records.append(
                    {
                        "db_a": db_a,
                        "db_b": db_b,
                        "curve_id_a": ka,
                        "curve_id_b": kb,
                        "match_tier": "exact_curve_duplicate" if is_tier1 else "reprocessed_specimen_duplicate",
                        "n_matched_pts": n_close,
                        "min_curve_len": min_len,
                        "matched_frac": round(matched_frac, 4),
                        "mean_abs_dG": round(mean_dg, 6) if not np.isnan(mean_dg) else np.nan,
                        "mean_abs_dD": round(mean_dd, 4) if not np.isnan(mean_dd) else np.nan,
                        "interp_rmse_G": round(interp_rmse_g, 6) if not np.isnan(interp_rmse_g) else np.nan,
                        "distance_km": round(dist_km, 3) if not np.isnan(dist_km) else np.nan,
                        "depth_diff_m": round(dz, 3) if not np.isnan(dz) else np.nan,
                        "PI_a": va["pi"],
                        "PI_b": vb["pi"],
                        "p_eff_a_kPa": va["p"],
                        "p_eff_b_kPa": vb["p"],
                        "site_a": va["site"],
                        "site_b": vb["site"],
                        "macroarea_b": vb["macroarea"],
                    }
                )

    df = pd.DataFrame(records)
    if df.empty:
        return df

    # Enforce strict 1-to-1 curve assignment: Tier 1 exact curve matches take precedence,
    # followed by Tier 2 re-processed specimen matches sorted by curve similarity.
    df["_tier_prio"] = np.where(df["match_tier"] == "exact_curve_duplicate", 0, 1)
    df = df.sort_values(
        ["_tier_prio", "mean_abs_dG", "interp_rmse_G"], na_position="last"
    ).reset_index(drop=True)

    used_a: set[str] = set()
    used_b: set[str] = set()
    keep_rows: list[int] = []
    for idx, row in df.iterrows():
        ka = str(row["curve_id_a"])
        kb = str(row["curve_id_b"])
        if ka not in used_a and kb not in used_b:
            used_a.add(ka)
            used_b.add(kb)
            keep_rows.append(idx)

    df = df.loc[keep_rows].drop(columns=["_tier_prio"]).reset_index(drop=True)
    return df


def run_three_db_genealogy_audit(
    fac_df: pd.DataFrame,
    cia_pts: pd.DataFrame,
    cia_curves: pd.DataFrame,
    gau_pts: pd.DataFrame,
    gau_curves: pd.DataFrame,
) -> dict[str, Any]:
    """Run all three pairwise audits and attach deduplicated external masks."""
    ov_fc = find_pairwise_curve_overlaps(fac_df, cia_pts, "facciorusso", "ciancimino")
    ov_fg = find_pairwise_curve_overlaps(fac_df, gau_pts, "facciorusso", "gaudiosi")
    ov_cg = find_pairwise_curve_overlaps(cia_pts, gau_pts, "ciancimino", "gaudiosi")

    all_overlaps = pd.concat([ov_fc, ov_fg, ov_cg], ignore_index=True)

    cia_dup_of_fac = set(ov_fc["curve_id_b"].tolist()) if not ov_fc.empty else set()
    gau_dup_of_fac = set(ov_fg["curve_id_b"].tolist()) if not ov_fg.empty else set()
    gau_dup_of_cia = set(ov_cg["curve_id_b"].tolist()) if not ov_cg.empty else set()

    cia_curves_out = cia_curves.copy()
    cia_curves_out["is_duplicate_of_facciorusso"] = cia_curves_out["curve_id"].isin(cia_dup_of_fac)
    cia_curves_out["is_duplicate_of_ciancimino"] = False

    gau_curves_out = gau_curves.copy()
    gau_curves_out["is_duplicate_of_facciorusso"] = gau_curves_out["curve_id"].isin(gau_dup_of_fac)
    gau_curves_out["is_duplicate_of_ciancimino"] = gau_curves_out["curve_id"].isin(gau_dup_of_cia)

    return {
        "overlaps_df": all_overlaps,
        "ov_fac_cia": ov_fc,
        "ov_fac_gau": ov_fg,
        "ov_cia_gau": ov_cg,
        "ciancimino_curves": cia_curves_out,
        "gaudiosi_curves": gau_curves_out,
    }


def compute_g0_field_vs_lab_audit(cia_curves: pd.DataFrame) -> pd.DataFrame:
    """Summarize G0_lab / G0_field discrepancy across Ciancimino paired specimens (N=55)."""
    paired = cia_curves[
        cia_curves["G0_field_MPa"].notna() & cia_curves["G0_lab_MPa"].notna()
    ].copy()
    paired["G0_ratio_lab_over_field"] = paired["G0_lab_MPa"] / paired["G0_field_MPa"]
    paired["rel_underestimation_pct"] = (
        100.0 * (paired["G0_field_MPa"] - paired["G0_lab_MPa"]) / paired["G0_field_MPa"]
    )
    paired["abs_gap_MPa"] = paired["G0_field_MPa"] - paired["G0_lab_MPa"]

    rows: list[dict[str, Any]] = []
    groups = [("ALL", paired)] + [
        (tt, grp) for tt, grp in paired.groupby("test_type", sort=True)
    ]
    for group_name, grp in groups:
        for metric_name, col in [
            ("G0_lab_over_G0_field", "G0_ratio_lab_over_field"),
            ("rel_underestimation_pct", "rel_underestimation_pct"),
            ("abs_gap_MPa", "abs_gap_MPa"),
            ("G0_field_MPa", "G0_field_MPa"),
            ("G0_lab_MPa", "G0_lab_MPa"),
        ]:
            vals = grp[col].to_numpy(dtype=float)
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            rows.append(
                {
                    "stratum": group_name,
                    "n_specimens": int(len(vals)),
                    "metric": metric_name,
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "median": float(q50),
                    "q25": float(q25),
                    "q75": float(q75),
                    "iqr": float(q75 - q25),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "pct_lab_below_field": float(100.0 * np.mean(grp["G0_lab_MPa"] < grp["G0_field_MPa"])),
                }
            )
    return pd.DataFrame(rows)
