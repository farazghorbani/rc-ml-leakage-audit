"""End-to-end runner for Phase 3 statistical, MLP/[L1.1]/[L1.2], SHAP/stress-sweep, site-learning audits & manuscript builder."""

from __future__ import annotations

import argparse
import pathlib
import time
from typing import Any

import numpy as np
import pandas as pd

from rc_audit.ann_and_l1_audit import (
    run_experiment_g1_mlp_audit,
    run_experiment_g2_l11_selection_bias,
    run_experiment_g3_l12_preprocessing_leakage,
)
from rc_audit.config import RANDOM_SEED, RESULTS_DIR, collect_raw_file_hashes
from rc_audit.data_loaders import load_facciorusso
from rc_audit.interpretability_and_physics_audit import (
    run_experiment_h1_shap_leakage_distortion,
    run_experiment_h2_physical_sweeps,
)
from rc_audit.learning_curve_audit import run_experiment_i_site_learning_curve
from rc_audit.manuscript_builder import generate_manuscript_artifacts
from rc_audit.phase3_plotting import (
    plot_fig6_shap_and_stress_physics,
    plot_fig7_site_learning_curve_and_mlp_audit,
)
from rc_audit.plotting import FIGURES_DIR
from rc_audit.stats_audit import run_experiment_f_statistical_audit

PHASE3_DIR: pathlib.Path = RESULTS_DIR / "phase3"


def _df_to_md(df: pd.DataFrame, max_rows: int = 80, float_fmt: str = ".4f") -> str:
    """Format DataFrame as clean Markdown table without optional tabulate dependency."""
    sub = df.head(max_rows).copy()
    cols = list(sub.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in sub.iterrows():
        cells: list[str] = []
        for c in cols:
            v = row[c]
            if isinstance(v, (bool, np.bool_)):
                cells.append(str(bool(v)))
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                cells.append("NaN" if np.isnan(v) else f"{float(v):{float_fmt}}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _build_phase3_report(
    ci_df: pd.DataFrame,
    tests_df: pd.DataFrame,
    g1_df: pd.DataFrame,
    g2_df: pd.DataFrame,
    g3_df: pd.DataFrame,
    h1_df: pd.DataFrame,
    h2_viol_df: pd.DataFrame,
    i_agg_df: pd.DataFrame,
    fig_paths: list[pathlib.Path],
    elapsed_sec: float,
) -> str:
    """Compile comprehensive Phase 3 statistical, neural, interpretability, physical, and learning-curve report."""
    lines: list[str] = []
    lines.append("# Phase 3 Audit Report: Inference, Neural Networks, `[L1.1]`/`[L1.2]`, SHAP, Physical Sweeps & Learning Curves")
    lines.append("")
    lines.append(
        f"**Settings:** `random_seed = {RANDOM_SEED}` | `100% empirical laboratory training/evaluation data` | "
        f"`zero synthetic SRA` | **Phase 1 & 2 CSVs untouched** | **Elapsed:** `{elapsed_sec:.1f} s`"
    )
    lines.append("")

    hashes = pd.DataFrame(collect_raw_file_hashes())
    lines.append("## 0. Verified Raw Data Integrity (SHA-256)")
    lines.append(_df_to_md(hashes[["dataset_key", "relative_path", "size_bytes", "sha256"]]))
    lines.append("")

    # Section 1: Experiment F
    lines.append("## 1. Experiment F: Site-Cluster Bootstrap (`2,000` Resamples) & Holm-Wilcoxon Significance")
    lines.append("### 1.1 Spearman Rank Reversal Between Rung 0 and Rung 2 (`11` Learned ML Models)")
    sp = tests_df[tests_df["test_type"] == "spearman_permutation"][
        ["target", "rank_biserial_r", "ci_low_pct", "ci_high_pct", "p_value"]
    ].rename(columns={"rank_biserial_r": "spearman_rho"})
    lines.append(_df_to_md(sp))
    lines.append("")

    lines.append("### 1.2 95% Site-Cluster Bootstrap CIs (`Rung 2 LOSO` & `External PoliTO RC`)")
    ci_r2 = ci_df[
        (ci_df["metric"].isin(["r2", "mae", "winkler_score"]))
        & (ci_df["regime"].isin(["rung2_site_loso", "external_r3lab_polito", "uq_site_disjoint_95", "uq_site_disjoint_68", "external_uq_polito_95", "external_uq_polito_68"]))
        & (ci_df["model_or_protocol"].isin([
            "Exact Darendeli (2001)",
            "GPR",
            "ExtraTrees",
            "CatBoost",
            "CatBoost-PhysRes-TotalIso",
            "Ensemble-PhysRes-TotalIso",
            "Site-Disjoint Fixed / Homoscedastic Conformal",
            "Site-Disjoint Additive CQR",
            "Site-Disjoint Scaled CQR",
            "Frozen Site-Disjoint Fixed Conformal",
            "Frozen Site-Disjoint Additive CQR",
            "Frozen Site-Disjoint Scaled CQR",
        ]))
    ][["benchmark", "regime", "target", "model_or_protocol", "metric", "point_estimate", "ci_low_bca", "ci_high_bca"]]
    lines.append(_df_to_md(ci_r2, max_rows=120))
    lines.append("")

    lines.append("### 1.3 Paired Two-Sided Wilcoxon Signed-Rank Tests (Holm-Bonferroni Adjusted)")
    w_show = tests_df[tests_df["test_type"] == "wilcoxon_two_sided"][
        ["test_family", "regime", "target", "unit", "model_a", "model_b", "n_pairs", "mean_diff_a_minus_b", "p_value", "p_holm_family", "rank_biserial_r", "sig_05_holm_family"]
    ]
    lines.append(_df_to_md(w_show, max_rows=100))
    lines.append("")

    # Section 2: Experiment G
    lines.append("## 2. Experiment G: Neural Network (`MLP/FFN`) Audit, `[L1.1]` Selection Bias & `[L1.2]` Preprocessing Leakage")
    lines.append("### 2.1 MLP Across Leakage Ladder (`R0`–`R3`) & Frozen External `R3-LAB` (`G1`)")
    lines.append(_df_to_md(g1_df[["scope", "regime", "target", "model", "n_curves", "n_points", "r2", "mae", "mono_curve_violation_pct"]], max_rows=100))
    lines.append("")

    lines.append("### 2.2 `[L1.1]` Test-Assisted Architecture/HP Selection vs. Strict `5x3` Nested Site-CV (`G2`, `24` Candidates)")
    lines.append(_df_to_md(g2_df[["target", "family", "protocol", "r2", "mae", "delta_r2_vs_nested_outer", "delta_mae_vs_nested_outer", "note"]], max_rows=40))
    lines.append("")

    lines.append("### 2.3 `[L1.2]` Global Scaling & Global Imputation Leakage (`G3`)")
    lines.append(_df_to_md(g3_df[["audit_type", "preprocessor", "regime", "target", "model", "mode", "r2", "mae", "delta_r2_leaked_minus_clean"]], max_rows=80))
    lines.append("")

    # Section 3: Experiment H
    lines.append("## 3. Experiment H: TreeSHAP Attribution Distortion (`H1`) & Physical Stress/Plasticity Sweeps (`H2`)")
    lines.append("### 3.1 Top SHAP Feature Ranks Across Clean Site-LOSO vs. Leaked `[L1]`/`[L2]` Regimes (`H1`)")
    h1_top = h1_df[h1_df["shap_rank"] <= 5].sort_values(["target", "regime", "shap_rank"])
    lines.append(_df_to_md(h1_top[["target", "regime", "model", "oof_r2", "pretest_spearman_vs_clean", "feature", "shap_share_pct", "shap_rank", "rank_shift_vs_clean"]], max_rows=90))
    lines.append("")

    lines.append("### 3.2 Physical Confining-Stress (`25–600 kPa`) & Plasticity (`PI 10–50%`) Sweep Violations (`H2`)")
    lines.append(_df_to_md(h2_viol_df, max_rows=30))
    lines.append("")

    # Section 4: Experiment I
    lines.append("## 4. Experiment I: Site-Count Learning Curve (`K = 5..45` Sites, `10` Random Seeds)")
    lines.append(_df_to_md(i_agg_df[["target", "eval_domain", "n_train_sites", "model", "r2_mean", "r2_std", "mae_mean", "mono_curve_violation_mean"]], max_rows=160))
    lines.append("")

    lines.append("## 5. Publication Figures (`fig6`–`fig7`, 600 DPI PNG + Vector PDF)")
    for p in fig_paths:
        lines.append(f"- `{p.relative_to(RESULTS_DIR.parent).as_posix()}`")
    lines.append("")

    lines.append("## 6. Ready-to-Paste Manuscript Tables (`Table 1`–`Table 4`) & `RC-ML` Model Info Sheet")
    lines.extend(
        [
            "- `manuscript/tables/table1_leakage_ladder.tex` (Exp A + Exp A2 + MLP Ladder + Cluster 95% BCa CIs & Holm-Wilcoxon stars)",
            "- `manuscript/tables/table2_l1_l2_feature_and_backfill_audit.tex` (Exps B1, B2, C, G2 `[L1.1]`, G3 `[L1.2]`)",
            "- `manuscript/tables/table3_uq_calibration_and_external.tex` (Exp D + External `PoliTO RC` UQ + Holm-Wilcoxon stars)",
            "- `manuscript/tables/table4_external_r3lab_and_genealogy.tex` (`Ciancimino` RC/CDSDSS/`D_method` + `Gaudiosi` 395-curve Genealogy + `G0` Domain Gap)",
            "- `manuscript/rc_ml_model_info_sheet.md` & `manuscript/rc_ml_model_info_sheet.tex` (Kapoor & Narayanan 21-Question Checklist + Bhatti R0–R5 + Bozorgzadeh & Feng 3-Phase Protocol)",
            "- `manuscript/figure_captions.md`, `manuscript/results_and_audit_protocol.md`, `manuscript/tables_latex.tex`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 statistical, MLP/[L1.1]/[L1.2], SHAP/stress, site-learning audits & manuscript builder.")
    parser.add_argument("--steps", default="all", help="Comma-separated steps: f,g1,g2,g3,h1,h2,i,figs,manuscript,report or all")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing Phase 3 CSVs where present.")
    parser.add_argument("--n-jobs", type=int, default=10, help="Worker count for parallel MLP sweeps.")
    args = parser.parse_args()

    wanted = set(s.strip().lower() for s in args.steps.split(",")) if args.steps != "all" else {
        "f", "g1", "g2", "g3", "h1", "h2", "i", "figs", "manuscript", "report"
    }

    t0 = time.perf_counter()
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    fac_df = load_facciorusso(include_xlsx_metadata=True)

    p_ci = PHASE3_DIR / "exp_f_bootstrap_cis.csv"
    p_sig = PHASE3_DIR / "exp_f_significance_tests.csv"
    p_g1 = PHASE3_DIR / "exp_g1_mlp_ladder_and_external.csv"
    p_g2 = PHASE3_DIR / "exp_g2_nested_vs_test_selection.csv"
    p_g3 = PHASE3_DIR / "exp_g3_preprocessing_leakage.csv"
    p_h1 = PHASE3_DIR / "exp_h1_shap_leakage_distortion.csv"
    p_h2v = PHASE3_DIR / "exp_h2_physical_sweep_violations.csv"
    p_h2c = PHASE3_DIR / "exp_h2_sweep_curves.csv"
    p_ia = PHASE3_DIR / "exp_i_site_learning_curve.csv"
    p_is = PHASE3_DIR / "exp_i_site_learning_curve_seeds.csv"

    if "f" in wanted and not (args.skip_existing and p_ci.exists() and p_sig.exists()):
        print("=== [Phase 3] Step F: Cluster Bootstrap & Holm-Wilcoxon ===", flush=True)
        ci_df, tests_df = run_experiment_f_statistical_audit(n_boot=2000, n_perm=20000, seed=RANDOM_SEED, verbose=True)
        ci_df.to_csv(p_ci, index=False)
        tests_df.to_csv(p_sig, index=False)
    else:
        ci_df = pd.read_csv(p_ci)
        tests_df = pd.read_csv(p_sig)

    if "g1" in wanted and not (args.skip_existing and p_g1.exists()):
        print("=== [Phase 3] Step G1: MLP Leakage Ladder & External ===", flush=True)
        g1_df = run_experiment_g1_mlp_audit(fac_df, seed=RANDOM_SEED, n_jobs=args.n_jobs, verbose=True)
        g1_df.to_csv(p_g1, index=False)
    else:
        g1_df = pd.read_csv(p_g1)

    if "g2" in wanted and not (args.skip_existing and p_g2.exists()):
        print("=== [Phase 3] Step G2: [L1.1] Selection Bias (24 Cands, 5x3 Nested CV) ===", flush=True)
        g2_df = run_experiment_g2_l11_selection_bias(fac_df, seed=RANDOM_SEED, n_jobs=args.n_jobs, verbose=True)
        g2_df.to_csv(p_g2, index=False)
    else:
        g2_df = pd.read_csv(p_g2)

    if "g3" in wanted and not (args.skip_existing and p_g3.exists()):
        print("=== [Phase 3] Step G3: [L1.2] Global Scaling & Imputation Leakage ===", flush=True)
        g3_df = run_experiment_g3_l12_preprocessing_leakage(fac_df, seed=RANDOM_SEED, n_jobs=args.n_jobs, verbose=True)
        g3_df.to_csv(p_g3, index=False)
    else:
        g3_df = pd.read_csv(p_g3)

    if "h1" in wanted and not (args.skip_existing and p_h1.exists()):
        print("=== [Phase 3] Step H1: TreeSHAP Under Leakage ===", flush=True)
        h1_df = run_experiment_h1_shap_leakage_distortion(fac_df, seed=RANDOM_SEED, verbose=True)
        h1_df.to_csv(p_h1, index=False)
    else:
        h1_df = pd.read_csv(p_h1)

    if "h2" in wanted and not (args.skip_existing and p_h2v.exists() and p_h2c.exists()):
        print("=== [Phase 3] Step H2: Physical Stress & Plasticity Sweeps ===", flush=True)
        h2_viol_df, h2_curves_df = run_experiment_h2_physical_sweeps(fac_df, seed=RANDOM_SEED, verbose=True)
        h2_viol_df.to_csv(p_h2v, index=False)
        h2_curves_df.to_csv(p_h2c, index=False)
    else:
        h2_viol_df = pd.read_csv(p_h2v)
        h2_curves_df = pd.read_csv(p_h2c)

    if "i" in wanted and not (args.skip_existing and p_ia.exists() and p_is.exists()):
        print("=== [Phase 3] Step I: Site-Count Learning Curve (10 Seeds) ===", flush=True)
        i_agg_df, i_seeds_df = run_experiment_i_site_learning_curve(n_seeds=10, seed=RANDOM_SEED, verbose=True)
        i_agg_df.to_csv(p_ia, index=False)
        i_seeds_df.to_csv(p_is, index=False)
    else:
        i_agg_df = pd.read_csv(p_ia)

    fig_paths: list[pathlib.Path] = []
    if "figs" in wanted:
        print("=== [Phase 3] Generating 600 DPI Figures (fig6-fig7) ===", flush=True)
        fig_paths.extend(plot_fig6_shap_and_stress_physics(h1_df, h2_viol_df, h2_curves_df, FIGURES_DIR))
        fig_paths.extend(plot_fig7_site_learning_curve_and_mlp_audit(i_agg_df, g1_df, g2_df, g3_df, FIGURES_DIR))
        for p in fig_paths:
            print(f"  Saved {p.name} ({p.stat().st_size:,} bytes)", flush=True)

    if "manuscript" in wanted:
        print("=== [Phase 3] Building Ready-to-Paste Manuscript Artifacts ===", flush=True)
        m_paths = generate_manuscript_artifacts()
        for p in m_paths:
            print(f"  Saved {p.relative_to(RESULTS_DIR.parent).as_posix()}", flush=True)

    if "report" in wanted:
        elapsed = time.perf_counter() - t0
        rep = _build_phase3_report(
            ci_df, tests_df, g1_df, g2_df, g3_df, h1_df, h2_viol_df, i_agg_df, fig_paths, elapsed
        )
        rep_path = PHASE3_DIR / "phase3_audit_report.md"
        proofing_path = RESULTS_DIR / "phase3_reviewer_proofing_report.md"
        rep_path.write_text(rep, encoding="utf-8")
        proofing_path.write_text(rep, encoding="utf-8")
        print(f"Phase 3 audit complete in {elapsed:.1f}s -> {proofing_path}", flush=True)


if __name__ == "__main__":
    main()
