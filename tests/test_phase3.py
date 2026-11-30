"""Unit and invariant tests for Phase 3 statistical, MLP/[L1.1]/[L1.2], SHAP/stress-sweep, and site-curve modules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rc_audit.ann_and_l1_audit import _MLPWrapper, _balanced_site_folds
from rc_audit.config import RANDOM_SEED
from rc_audit.data_loaders import load_facciorusso
from rc_audit.interpretability_and_physics_audit import (
    _oof_catboost_shap,
    run_experiment_h2_physical_sweeps,
)
from rc_audit.learning_curve_audit import run_experiment_i_site_learning_curve
from rc_audit.metrics import monotonicity_violation_rate
from rc_audit.models import DEFAULT_PRETEST_FEATURES
from rc_audit.stats_audit import (
    cluster_bootstrap_regression,
    holm_bonferroni,
    make_cluster_boot_weights,
    paired_wilcoxon_cluster_test,
)


def _smoke_facciorusso_subset(n_sites: int = 8) -> pd.DataFrame:
    fac = load_facciorusso(include_xlsx_metadata=False)
    keep_sites = sorted(fac["Site"].unique())[:n_sites]
    return fac[fac["Site"].isin(keep_sites)].reset_index(drop=True)


def test_cluster_bootstrap_and_holm_wilcoxon_invariants() -> None:
    sub = _smoke_facciorusso_subset(n_sites=8)
    sites = sub["Site"].to_numpy()
    yt = sub["G_Gmax"].to_numpy(dtype=float)
    rng = np.random.default_rng(RANDOM_SEED)
    pred_better = np.clip(yt + rng.normal(0.0, 0.02, size=len(yt)), 0.0, 1.0)
    pred_worse = np.clip(yt + rng.normal(0.0, 0.10, size=len(yt)), 0.0, 1.0)

    weights, n_c = make_cluster_boot_weights(sites, n_boot=200, seed=RANDOM_SEED)
    assert n_c == 8
    assert weights.shape == (200, 8)
    assert np.all(weights.sum(axis=1) == 8)

    ci_b = cluster_bootstrap_regression(sites, yt, pred_better, weights)
    assert ci_b["r2"]["ci_low_pct"] <= ci_b["r2"]["point_estimate"] <= ci_b["r2"]["ci_high_pct"]
    assert ci_b["mae"]["ci_low_bca"] <= ci_b["mae"]["point_estimate"] <= ci_b["mae"]["ci_high_bca"]

    w_res = paired_wilcoxon_cluster_test(sites, np.abs(yt - pred_better), np.abs(yt - pred_worse))
    assert w_res["n_pairs"] == 8
    assert w_res["mean_diff_a_minus_b"] < 0.0
    assert w_res["rank_biserial_r"] < 0.0

    # Self-comparison yields zero difference and p=1.0
    w_same = paired_wilcoxon_cluster_test(sites, np.abs(yt - pred_better), np.abs(yt - pred_better))
    assert w_same["p_value"] == 1.0

    p_adj = holm_bonferroni([0.001, 0.04, 0.20])
    assert np.allclose(p_adj, [0.003, 0.08, 0.20])


def test_mlp_physres_total_iso_and_balanced_site_folds() -> None:
    sub = _smoke_facciorusso_subset(n_sites=9)
    folds = _balanced_site_folds(sub, n_splits=3, seed=RANDOM_SEED)
    assert len(folds) == 3
    for tr, te in folds:
        assert set(sub.iloc[tr]["Site"]).isdisjoint(set(sub.iloc[te]["Site"]))
        assert set(sub.iloc[tr]["Specimen_ID"]).isdisjoint(set(sub.iloc[te]["Specimen_ID"]))

    tr_df = sub.iloc[folds[0][0]].reset_index(drop=True)
    te_df = sub.iloc[folds[0][1]].reset_index(drop=True)
    mod = _MLPWrapper(
        "MLP-Shallow-PhysRes-TotalIso",
        target_type="g_gmax",
        hidden_layer_sizes=(16,),
        feature_cols=DEFAULT_PRETEST_FEATURES,
        physres=True,
        seed=RANDOM_SEED,
    )
    mod.fit(tr_df, tr_df["G_Gmax"].to_numpy(dtype=float))
    preds = mod.predict(te_df, specimen_ids=te_df["Specimen_ID"].to_numpy(), gamma_pct=te_df["Shear_Strain_pct"].to_numpy(dtype=float))
    assert np.all((preds >= 0.0) & (preds <= 1.0))
    mono = monotonicity_violation_rate(te_df["Specimen_ID"].to_numpy(), te_df["Shear_Strain_pct"].to_numpy(dtype=float), preds, "g_gmax")
    assert mono["pair_violation_pct"] == 0.0


def test_catboost_oof_shap_additivity_and_sum_100pct() -> None:
    sub = _smoke_facciorusso_subset(n_sites=8)
    sh_df, r2_val = _oof_catboost_shap(
        sub,
        target_col="G_Gmax",
        target_type="g_gmax",
        feature_cols=DEFAULT_PRETEST_FEATURES,
        rung="rung2_site_loso",
        seed=RANDOM_SEED,
    )
    assert len(sh_df) == len(DEFAULT_PRETEST_FEATURES)
    assert np.isclose(sh_df["shap_share_pct"].sum(), 100.0, atol=1e-6)
    assert np.isfinite(r2_val)


def test_physical_sweep_darendeli_stress_consistency() -> None:
    sub = _smoke_facciorusso_subset(n_sites=8)
    viol_df, curves_df = run_experiment_h2_physical_sweeps(sub, seed=RANDOM_SEED, verbose=False)
    dar_g = viol_df[(viol_df["target"] == "G_Gmax") & (viol_df["model"] == "Exact Darendeli (2001)")].iloc[0]
    assert dar_g["stress_pair_violation_pct"] == 0.0
    assert dar_g["plasticity_ordering_violation_pct"] == 0.0
    assert len(curves_df) > 0


def test_site_learning_curve_zero_overlap_smoke() -> None:
    agg, seeds_df = run_experiment_i_site_learning_curve(
        k_values=(5, 10),
        n_seeds=2,
        n_holdout_sites=10,
        seed=RANDOM_SEED,
        verbose=False,
    )
    assert len(agg) > 0 and len(seeds_df) > 0
    ti = seeds_df[seeds_df["model"].str.contains("TotalIso")]
    assert (ti["mono_curve_violation_pct"] == 0.0).all()


def test_nested_site_disjoint_cv_zero_overlap() -> None:
    """Verify outer x inner nested site-grouped CV splits have zero site/specimen leakage."""
    sub = _smoke_facciorusso_subset(n_sites=15)
    outer_splits = _balanced_site_folds(sub, n_splits=5, seed=RANDOM_SEED)
    assert len(outer_splits) == 5
    for tr_idx, te_idx in outer_splits:
        tr_df = sub.iloc[tr_idx].reset_index(drop=True)
        te_df = sub.iloc[te_idx].reset_index(drop=True)
        assert set(tr_df["Site"]).isdisjoint(set(te_df["Site"]))
        assert set(tr_df["Specimen_ID"]).isdisjoint(set(te_df["Specimen_ID"]))
        inner_splits = _balanced_site_folds(tr_df, n_splits=3, seed=RANDOM_SEED)
        assert len(inner_splits) == 3
        for itr_idx, ival_idx in inner_splits:
            itr_s = set(tr_df.iloc[itr_idx]["Site"])
            ival_s = set(tr_df.iloc[ival_idx]["Site"])
            assert itr_s.isdisjoint(ival_s)
            assert set(tr_df.iloc[itr_idx]["Specimen_ID"]).isdisjoint(set(tr_df.iloc[ival_idx]["Specimen_ID"]))
            assert itr_s.isdisjoint(set(te_df["Site"])) and ival_s.isdisjoint(set(te_df["Site"]))


def test_latex_tables_and_model_info_sheet_generation(tmp_path) -> None:
    """Verify Table 1-4 LaTeX booktabs and Model Info Sheet generation are non-empty and free of NaNs."""
    import re
    from rc_audit.manuscript_builder import generate_manuscript_artifacts

    paths = generate_manuscript_artifacts(out_dir=tmp_path)
    names = {p.relative_to(tmp_path).as_posix() for p in paths}
    expected = {
        "tables/table1_leakage_ladder.tex",
        "tables/table2_l1_l2_feature_and_backfill_audit.tex",
        "tables/table3_uq_calibration_and_external.tex",
        "tables/table4_external_r3lab_and_genealogy.tex",
        "rc_ml_model_info_sheet.md",
        "rc_ml_model_info_sheet.tex",
        "tables_latex.tex",
        "figure_captions.md",
        "results_and_audit_protocol.md",
    }
    assert expected.issubset(names)
    for p in paths:
        txt = p.read_text(encoding="utf-8")
        assert len(txt) > 500, f"{p.name} unexpectedly short"
        assert not re.search(r"\bnan\b", txt, flags=re.IGNORECASE), f"NaN token found in {p.name}"
        if p.suffix == ".tex":
            assert "\\toprule" in txt and "\\bottomrule" in txt
    sheet_md = (tmp_path / "rc_ml_model_info_sheet.md").read_text(encoding="utf-8")
    for qid in (f"Q{k}" for k in range(1, 22)):
        assert qid in sheet_md
    assert "Bhatti et al." in sheet_md and "Bozorgzadeh & Feng" in sheet_md

