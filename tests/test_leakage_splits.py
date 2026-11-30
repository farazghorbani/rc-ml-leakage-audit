import numpy as np

from rc_audit.config import RANDOM_SEED
from rc_audit.data_loaders import load_facciorusso
from rc_audit.leakage_ladder import generate_rung_splits
from rc_audit.models import build_model


def test_leakage_ladder_split_zero_overlap():
    df = load_facciorusso(include_xlsx_metadata=True)

    # Rung 0: row-random has intentional intra-curve leakage
    r0 = generate_rung_splits(df, rung="rung0_row_random", seed=RANDOM_SEED)
    assert len(r0) == 5

    # Rung 1: 5-fold GroupKFold by Specimen_ID -> zero specimen overlap
    r1 = generate_rung_splits(df, rung="rung1_specimen_gkf", seed=RANDOM_SEED)
    assert len(r1) == 5
    for tr_idx, te_idx in r1:
        tr_specs = set(df.iloc[tr_idx]["Specimen_ID"])
        te_specs = set(df.iloc[te_idx]["Specimen_ID"])
        assert tr_specs.isdisjoint(te_specs)

    # Rung 2: 55-Site LOSO -> exactly 55 folds, zero site & zero specimen overlap
    r2 = generate_rung_splits(df, rung="rung2_site_loso", seed=RANDOM_SEED)
    assert len(r2) == 55
    for tr_idx, te_idx in r2:
        tr_sites = set(df.iloc[tr_idx]["Site"])
        te_sites = set(df.iloc[te_idx]["Site"])
        tr_specs = set(df.iloc[tr_idx]["Specimen_ID"])
        te_specs = set(df.iloc[te_idx]["Specimen_ID"])
        assert tr_sites.isdisjoint(te_sites)
        assert tr_specs.isdisjoint(te_specs)

    # Rung 3a/3b: site-disjoint OOD regimes
    for rung_name in ["rung3_ood_high_stress", "rung3_ood_high_pi"]:
        r3 = generate_rung_splits(df, rung=rung_name, seed=RANDOM_SEED)
        assert len(r3) == 1
        tr_idx, te_idx = r3[0]
        assert len(tr_idx) > 500
        assert len(te_idx) > 500
        tr_sites = set(df.iloc[tr_idx]["Site"])
        te_sites = set(df.iloc[te_idx]["Site"])
        assert tr_sites.isdisjoint(te_sites)


def test_model_reproducibility_with_seed_42():
    df = load_facciorusso(include_xlsx_metadata=True).iloc[:400].copy()
    X_tr = df.iloc[:300]
    y_tr = df["G_Gmax"].iloc[:300].to_numpy()
    X_te = df.iloc[300:]

    m1 = build_model("LightGBM-PhysRes", target_type="g_gmax", seed=RANDOM_SEED)
    m2 = build_model("LightGBM-PhysRes", target_type="g_gmax", seed=RANDOM_SEED)
    m1.fit(X_tr, y_tr)
    m2.fit(X_tr, y_tr)
    p1 = m1.predict(X_te)
    p2 = m2.predict(X_te)
    assert np.allclose(p1, p2)
