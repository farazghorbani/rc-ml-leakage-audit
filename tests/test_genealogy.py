import numpy as np
import pandas as pd

from rc_audit.data_loaders import load_ciancimino, load_facciorusso, load_gaudiosi
from rc_audit.genealogy import (
    compute_g0_field_vs_lab_audit,
    find_pairwise_curve_overlaps,
    run_three_db_genealogy_audit,
)


def test_genealogy_detects_exact_and_near_exact_curve_duplicates():
    g = np.array([0.001, 0.005, 0.01, 0.05, 0.1, 0.3])
    gg0 = np.array([0.99, 0.95, 0.89, 0.65, 0.45, 0.22])
    d = np.array([2.1, 2.8, 3.6, 6.2, 9.1, 13.5])

    pts_a = pd.DataFrame({
        "curve_id": ["A1"] * 6 + ["A2"] * 6,
        "gamma_pct": np.concatenate([g, g]),
        "G_Gmax": np.concatenate([gg0, gg0 * 0.8]),
        "Damping_Ratio_pct": np.concatenate([d, d + 4.0]),
        "PI_pct": [25.0] * 6 + [10.0] * 6,
        "p_eff_kpa": [200.0] * 6 + [100.0] * 6,
        "site_or_municipality": ["Roma"] * 6 + ["Parma"] * 6,
        "lat": [41.9] * 6 + [44.8] * 6,
        "lon": [12.5] * 6 + [10.3] * 6,
    })
    pts_b = pd.DataFrame({
        "curve_id": ["B1"] * 6 + ["B2"] * 6,
        "gamma_pct": np.concatenate([g * 1.001, g]),
        "G_Gmax": np.concatenate([gg0 + 0.0005, np.array([0.98, 0.80, 0.60, 0.35, 0.20, 0.10])]),
        "Damping_Ratio_pct": np.concatenate([d, np.array([1.2, 3.0, 5.5, 9.5, 14.0, 18.0])]),
        "PI_pct": [25.0] * 6 + [40.0] * 6,
        "p_eff_kpa": [200.0] * 6 + [400.0] * 6,
        "site_or_municipality": ["Roma"] * 6 + ["Milano"] * 6,
        "lat": [41.9] * 6 + [45.4] * 6,
        "lon": [12.5] * 6 + [9.2] * 6,
    })

    overlaps = find_pairwise_curve_overlaps(pts_a, pts_b, db_a="DB_A", db_b="DB_B")
    assert len(overlaps) == 1
    assert overlaps.iloc[0]["curve_id_a"] == "A1"
    assert overlaps.iloc[0]["curve_id_b"] == "B1"


def test_real_three_database_genealogy_and_g0_audit():
    fac = load_facciorusso(include_xlsx_metadata=True)
    cia_pts, cia_cur = load_ciancimino()
    gau_pts, gau_cur, _ = load_gaudiosi()

    res = run_three_db_genealogy_audit(fac, cia_pts, cia_cur, gau_pts, gau_cur)
    assert len(res["ov_fac_cia"]) == 0
    assert len(res["ov_fac_gau"]) == 11
    assert len(res["ov_cia_gau"]) == 41
    # Verify strict 1-to-1 matching (no curve matched to multiple partners within a pair)
    assert res["ov_fac_gau"]["curve_id_a"].is_unique
    assert res["ov_fac_gau"]["curve_id_b"].is_unique
    assert res["ov_cia_gau"]["curve_id_a"].is_unique
    assert res["ov_cia_gau"]["curve_id_b"].is_unique
    assert "is_duplicate_of_facciorusso" in res["gaudiosi_curves"].columns
    assert "is_duplicate_of_ciancimino" in res["gaudiosi_curves"].columns

    g0_df = compute_g0_field_vs_lab_audit(cia_cur)
    all_rows = g0_df[g0_df["stratum"] == "ALL"]
    assert int(all_rows["n_specimens"].iloc[0]) == 55
