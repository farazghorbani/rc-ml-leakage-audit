from rc_audit.config import RANDOM_SEED, collect_raw_file_hashes
from rc_audit.data_loaders import load_ciancimino, load_facciorusso, load_gaudiosi


def test_raw_file_hashes_present():
    assert RANDOM_SEED == 42
    hashes = collect_raw_file_hashes()
    assert len(hashes) == 4
    for rec in hashes:
        assert len(rec["sha256"]) == 64
        assert rec["size_bytes"] > 0


def test_load_facciorusso_integrity():
    df = load_facciorusso(include_xlsx_metadata=True)
    assert len(df) == 2863
    assert df["Specimen_ID"].nunique() == 164
    assert df["Site"].nunique() == 55
    assert int(df["D_is_measured"].sum()) == 2673
    assert int((~df["D_is_measured"]).sum()) == 190
    spec_df = df.groupby("Specimen_ID").first()
    assert int(spec_df["gamma_l_pct"].notna().sum()) == 164
    assert int(spec_df["gamma_v_pct"].notna().sum()) == 132


def test_load_ciancimino_integrity():
    pts, curves = load_ciancimino()
    assert len(curves) == 252
    assert len(pts) == 2642
    assert int((curves["test_type"] == "RC").sum()) == 110
    assert int((curves["test_type"] == "CDSDSS").sum()) == 142
    paired = curves[curves["G0_field_MPa"].notna() & curves["G0_lab_MPa"].notna()]
    assert len(paired) == 55
    # Effective stress check: CDSDSS = 2/3 * sigma_v_kPa
    cd = curves[curves["test_type"] == "CDSDSS"].iloc[0]
    assert abs(cd["p_eff_kpa"] - (2.0 / 3.0) * cd["sigma_v_kPa"]) < 1e-6
    rc = curves[curves["test_type"] == "RC"].iloc[0]
    assert abs(rc["p_eff_kpa"] - rc["p_kPa"]) < 1e-6
    assert int(curves["is_fine_grained"].sum()) == 231


def test_load_gaudiosi_integrity():
    pts, curves, stats = load_gaudiosi()
    assert len(curves) == 485
    assert stats["total_metadata_rows"] == 485
    assert stats["matched_curves"] == 485
    assert stats["exact_matches"] + stats["normalized_matches"] == 485
    assert curves["raw_csv_path"].nunique() == 485
    assert len(pts) > 7600
    # Verify whitespace-trimmed CL is captured in fine-grained flag
    assert curves["USCS"].dropna().str.endswith(" ").sum() == 0
    assert int(curves["is_fine_grained"].sum()) > 300
