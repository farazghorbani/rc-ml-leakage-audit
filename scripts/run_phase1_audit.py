"""End-to-end Phase 1 audit runner for rc-ml-leakage-audit."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from rc_audit.config import RANDOM_SEED, RESULTS_DIR, collect_raw_file_hashes
from rc_audit.data_loaders import load_ciancimino, load_facciorusso, load_gaudiosi
from rc_audit.genealogy import compute_g0_field_vs_lab_audit, run_three_db_genealogy_audit
from rc_audit.leakage_ladder import (
    run_experiment_a,
    run_experiment_b1_threshold_leakage,
    run_experiment_b2_damping_ggmax_leakage,
    run_experiment_c_backfilled_damping,
)


def _format_df_md(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Format a DataFrame cleanly as a GitHub-flavored Markdown table."""
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append("NaN" if pd.isna(v) else format(v, float_fmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _build_genealogy_summary_md(
    fac_df: pd.DataFrame,
    cia_pts: pd.DataFrame,
    cia_cur: pd.DataFrame,
    gau_pts: pd.DataFrame,
    gau_cur: pd.DataFrame,
    gau_stats: dict[str, int],
    gen_res: dict,
    g0_df: pd.DataFrame,
) -> str:
    """Build detailed Markdown report for cross-database genealogy and G0 field-vs-lab audit."""
    ov_fc = gen_res["ov_fac_cia"]
    ov_fg = gen_res["ov_fac_gau"]
    ov_cg = gen_res["ov_cia_gau"]
    cia_d = gen_res["ciancimino_curves"]
    gau_d = gen_res["gaudiosi_curves"]

    lines: list[str] = [
        "# Cross-Database Genealogy & Empirical $G_0$ Audit Summary",
        "",
        "## 1. Archive Harmonization Inventory",
        "",
        f"- **Facciorusso (2020/2021):** `{len(fac_df):,}` rows across `{fac_df['Specimen_ID'].nunique()}` specimens and `{fac_df['Site'].nunique()}` geological sites (`{int(fac_df['D_is_measured'].sum()):,}` measured $D$ points vs. `{int((~fac_df['D_is_measured']).sum())}` backfilled small-strain points).",
        f"- **Ciancimino et al. (2023):** `{len(cia_pts):,}` points across `{len(cia_cur)}` specimens (`{int((cia_cur['test_type']=='RC').sum())}` PoliTO RC + `{int((cia_cur['test_type']=='CDSDSS').sum())}` UniRoma1 CDSDSS); `{int(cia_cur['is_fine_grained'].sum())}` fine-grained (`PI > 0`, excluding SM/SC sands).",
        f"- **Gaudiosi et al. (2023):** `{len(gau_pts):,}` raw points across `{len(gau_cur)}` curves (`{gau_stats['matched_curves']}/{gau_stats['total_metadata_rows']}` matched: `{gau_stats['exact_matches']}` exact stem + `{gau_stats['normalized_matches']}` normalized/disambiguated); `{int(gau_cur['is_fine_grained'].sum())}` fine-grained USCS (`CL, CH, ML, MH, CL-ML`).",
        "",
        "## 2. Pairwise Duplicate & Overlap Counts",
        "",
        f"- **Facciorusso × Ciancimino:** `{len(ov_fc)}` duplicate pairs",
        f"- **Facciorusso × Gaudiosi:** `{len(ov_fg)}` duplicate pairs (`{int((ov_fg['match_tier']=='exact_curve_duplicate').sum()) if not ov_fg.empty else 0}` exact curve duplicates + `{int((ov_fg['match_tier']=='reprocessed_specimen_duplicate').sum()) if not ov_fg.empty else 0}` re-processed specimen duplicates)",
        f"- **Ciancimino × Gaudiosi:** `{len(ov_cg)}` duplicate pairs (`{int((ov_cg['match_tier']=='exact_curve_duplicate').sum()) if not ov_cg.empty else 0}` exact curve duplicates + `{int((ov_cg['match_tier']=='reprocessed_specimen_duplicate').sum()) if not ov_cg.empty else 0}` re-processed specimen duplicates)",
        "",
    ]

    if not ov_fg.empty:
        fg_macro = (
            ov_fg.groupby(["macroarea_b", "match_tier"]).size().reset_index(name="n_pairs")
        )
        lines.extend(["### Facciorusso × Gaudiosi Breakdown by Macroarea", "", _format_df_md(fg_macro), ""])

    if not ov_cg.empty:
        cg_macro = (
            ov_cg.groupby(["macroarea_b", "match_tier"]).size().reset_index(name="n_pairs")
        )
        lines.extend(["### Ciancimino × Gaudiosi Breakdown by Macroarea", "", _format_df_md(cg_macro), ""])

    # Deduplicated external test-set counts
    gau_dedup_fg = gau_d[~gau_d["is_duplicate_of_facciorusso"]]
    gau_dedup_both = gau_d[(~gau_d["is_duplicate_of_facciorusso"]) & (~gau_d["is_duplicate_of_ciancimino"])]
    gau_fg_fine = gau_d[gau_d["is_fine_grained"]]
    gau_fg_fine_dedup = gau_dedup_both[gau_dedup_both["is_fine_grained"]]

    lines.extend(
        [
            "## 3. Deduplicated External Evaluation Counts",
            "",
            f"- **Ciancimino deduplicated vs. Facciorusso:** `{int((~cia_d['is_duplicate_of_facciorusso']).sum())}/{len(cia_d)}` curves (`{int(((~cia_d['is_duplicate_of_facciorusso']) & cia_d['is_fine_grained']).sum())}` fine-grained).",
            f"- **Gaudiosi deduplicated vs. Facciorusso only:** `{len(gau_dedup_fg)}/{len(gau_d)}` curves.",
            f"- **Gaudiosi deduplicated vs. both Facciorusso & Ciancimino:** `{len(gau_dedup_both)}/{len(gau_d)}` curves (`{len(gau_fg_fine_dedup)}/{len(gau_fg_fine)}` fine-grained USCS curves).",
            "",
            "## 4. Empirical Field vs. Lab $G_0$ Audit (Ciancimino, $N=55$)",
            "",
            _format_df_md(g0_df),
            "",
        ]
    )
    return "\n".join(lines)


def _build_takeaways_md(
    exp_a_df: pd.DataFrame,
    reversal_df: pd.DataFrame,
    exp_b1_df: pd.DataFrame,
    exp_b2_df: pd.DataFrame,
    exp_c_df: pd.DataFrame,
    gen_res: dict,
    g0_df: pd.DataFrame,
) -> str:
    """Compute exact programmatic takeaways from all Phase 1 tables."""
    lines: list[str] = ["## 10. Key Empirical Takeaways", ""]

    # 1) Model-selection reversal per target
    for target_col in ("G_Gmax", "Damping_Ratio_pct"):
        sub_a = exp_a_df[(exp_a_df["target"] == target_col) & (exp_a_df["paradigm"] != "Analytical Baseline")]
        r0_top = sub_a[sub_a["rung"] == "rung0_row_random"].sort_values("r2", ascending=False).iloc[0]
        r2_top = sub_a[sub_a["rung"] == "rung2_site_loso"].sort_values("r2", ascending=False).iloc[0]
        r3s_top = sub_a[sub_a["rung"] == "rung3_ood_high_stress"].sort_values("r2", ascending=False).iloc[0]
        r3p_top = sub_a[sub_a["rung"] == "rung3_ood_high_pi"].sort_values("r2", ascending=False).iloc[0]
        bb_max_viol = float(
            sub_a[(sub_a["rung"] == "rung2_site_loso") & (sub_a["paradigm"] == "Direct Black-Box")][
                "mono_pair_violation_pct"
            ].max()
        )
        pr_max_viol = float(
            sub_a[(sub_a["rung"] == "rung2_site_loso") & (sub_a["paradigm"] == "Physics-Residual + Monotonic")][
                "mono_pair_violation_pct"
            ].max()
        )
        lines.append(
            f"- **{target_col} Reversal:** Rung 0 winner is `{r0_top['model']}` ($R^2={r0_top['r2']:.4f}$), whereas Rung 2 (55-site LOSO) winner is `{r2_top['model']}` ($R^2={r2_top['r2']:.4f}$). Rung 3 OOD winners: high-stress `{r3s_top['model']}` ($R^2={r3s_top['r2']:.4f}$), high-PI `{r3p_top['model']}` ($R^2={r3p_top['r2']:.4f}$). Max LOSO monotonicity violation rate: `{bb_max_viol:.2f}%` (Black-Box) vs. `{pr_max_viol:.2f}%` (Physics-Residual)."
        )

    # 2) Genealogy & G0
    ov_fc, ov_fg, ov_cg = gen_res["ov_fac_cia"], gen_res["ov_fac_gau"], gen_res["ov_cia_gau"]
    g0_all = g0_df[(g0_df["stratum"] == "ALL") & (g0_df["metric"] == "G0_lab_over_G0_field")].iloc[0]
    g0_under = g0_df[(g0_df["stratum"] == "ALL") & (g0_df["metric"] == "rel_underestimation_pct")].iloc[0]
    lines.append(
        f"- **Cross-Database Genealogy:** Detected `{len(ov_fc)}` Facciorusso×Ciancimino, `{len(ov_fg)}` Facciorusso×Gaudiosi, and `{len(ov_cg)}` Ciancimino×Gaudiosi curve duplicates."
    )
    lines.append(
        f"- **Empirical Field vs. Lab $G_0$ ($N={int(g0_all['n_specimens'])}$):** Mean $G_{{0,\\mathrm{{lab}}}}/G_{{0,\\mathrm{{field}}}}={g0_all['mean']:.3f}$ (median `{g0_all['median']:.3f}`, IQR `{g0_all['iqr']:.3f}`); lab underestimates field $G_0$ in `{g0_all['pct_lab_below_field']:.1f}%` of paired tests (mean underestimation `{g0_under['mean']:.1f}%`)."
    )

    # 3) Exp B1 GPR on G_MPa
    b1_gpr_r10_l2 = exp_b1_df[
        (exp_b1_df["target"] == "Shear_Modulus_MPa")
        & (exp_b1_df["model"] == "GPR")
        & (exp_b1_df["regime"] == "row_random_10fold")
        & (exp_b1_df["feature_set"] == "with_posttest_thresholds_L2")
    ].iloc[0]
    b1_gpr_loso_clean = exp_b1_df[
        (exp_b1_df["target"] == "Shear_Modulus_MPa")
        & (exp_b1_df["model"] == "GPR")
        & (exp_b1_df["regime"] == "site_loso")
        & (exp_b1_df["feature_set"] == "pretest_only")
    ].iloc[0]
    lines.append(
        f"- **Experiment B1 (Almarzooqi Audit on $G$):** GPR achieves $R^2={b1_gpr_r10_l2['r2']:.4f}$ (MAE `{b1_gpr_r10_l2['mae']:.2f}` MPa) under 10-fold random CV with `[L2]` post-test thresholds, collapsing to $R^2={b1_gpr_loso_clean['r2']:.4f}$ (MAE `{b1_gpr_loso_clean['mae']:.2f}` MPa) under site-disjoint LOSO with pre-test inputs only."
    )

    # 4) Exp B2
    b2_cb_r0_l2 = exp_b2_df[
        (exp_b2_df["model"] == "CatBoost")
        & (exp_b2_df["regime"] == "rung0_row_random")
        & (exp_b2_df["feature_set"] == "with_lab_GGmax_L2")
    ].iloc[0]
    b2_cb_r2_clean = exp_b2_df[
        (exp_b2_df["model"] == "CatBoost")
        & (exp_b2_df["regime"] == "rung2_site_loso")
        & (exp_b2_df["feature_set"] == "pretest_only")
    ].iloc[0]
    lines.append(
        f"- **Experiment B2 (Lab $G/G_{{\\max}} \\to D$ Leakage):** CatBoost $R^2$ drops from `{b2_cb_r0_l2['r2']:.4f}` (MAE `{b2_cb_r0_l2['mae']:.3f}%`) under leaked Rung 0 + lab $G/G_{{\\max}}$ to `{b2_cb_r2_clean['r2']:.4f}` (MAE `{b2_cb_r2_clean['mae']:.3f}%`) under clean Rung 2 LOSO."
    )

    # 5) Exp C
    c_ss_all = exp_c_df[
        (exp_c_df["regime"] == "rung2_site_loso")
        & (exp_c_df["model"] == "CatBoost")
        & (exp_c_df["train_set"] == "all_2863")
        & (exp_c_df["eval_slice"] == "small_strain_all_lt_1e-3")
    ].iloc[0]
    c_ss_meas = exp_c_df[
        (exp_c_df["regime"] == "rung2_site_loso")
        & (exp_c_df["model"] == "CatBoost")
        & (exp_c_df["train_set"] == "measured_only_2673")
        & (exp_c_df["eval_slice"] == "small_strain_measured_lt_1e-3")
    ].iloc[0]
    lines.append(
        f"- **Experiment C (Backfilled Damping Artifact):** In the small-strain regime ($\\gamma < 10^{{-3}}\\%$) under 55-site LOSO, CatBoost evaluated with the `190` plateau-backfilled points reports $R^2={c_ss_all['r2']:.4f}$ (MAE `{c_ss_all['mae']:.3f}%`) vs. $R^2={c_ss_meas['r2']:.4f}$ (MAE `{c_ss_meas['mae']:.3f}%`) on strictly measured small-strain points."
    )

    lines.append("")
    return "\n".join(lines)


def _build_phase1_report_md(
    hashes_df: pd.DataFrame,
    gen_md: str,
    exp_a_df: pd.DataFrame,
    reversal_df: pd.DataFrame,
    exp_b1_df: pd.DataFrame,
    exp_b2_df: pd.DataFrame,
    exp_c_df: pd.DataFrame,
    gen_res: dict,
    g0_df: pd.DataFrame,
) -> str:
    """Assemble the complete publication-grade Phase 1 audit report."""
    # Renumber sections cleanly when embedding genealogy summary
    gen_body = gen_md.replace("# Cross-Database Genealogy & Empirical $G_0$ Audit Summary\n\n", "")
    for old_h, new_h in [
        ("## 1. Archive Harmonization Inventory", "## 2. Archive Harmonization Inventory"),
        ("## 2. Pairwise Duplicate & Overlap Counts", "## 3. Pairwise Duplicate & Overlap Counts"),
        ("## 3. Deduplicated External Evaluation Counts", "## 4. Deduplicated External Evaluation Counts"),
        ("## 4. Empirical Field vs. Lab $G_0$ Audit", "## 5. Empirical Field vs. Lab $G_0$ Audit"),
    ]:
        gen_body = gen_body.replace(old_h, new_h)

    takeaways_md = _build_takeaways_md(
        exp_a_df, reversal_df, exp_b1_df, exp_b2_df, exp_c_df, gen_res, g0_df
    )

    lines: list[str] = [
        "# Phase 1 Empirical Audit Report (`rc-ml-leakage-audit`)",
        "",
        f"**Random Seed:** `{RANDOM_SEED}` | **Scope:** 100% Empirical RC/CTS Laboratory Archives (No Synthetic SRA)",
        "",
        "## 1. Raw Data Provenance (SHA-256)",
        "",
        _format_df_md(hashes_df),
        "",
        gen_body,
        "## 6. Experiment A: Core Leakage Ladder & Model-Selection Reversal (Facciorusso)",
        "",
        "### 6.1 Model-Selection Reversal Summary (Rung 0 vs. Rung 2 Site-Disjoint LOSO & Rung 3 OOD)",
        "",
        _format_df_md(
            reversal_df[
                [
                    "target",
                    "model",
                    "paradigm",
                    "r2_rung0",
                    "r2_rung1",
                    "r2_rung2",
                    "r2_rung3_stress",
                    "r2_rung3_pi",
                    "r2_drop_r0_to_r2",
                    "rank_rung0",
                    "rank_rung1",
                    "rank_rung2",
                    "rank_shift_r0_to_r2",
                ]
            ]
        ),
        "",
        "### 6.2 Full Leakage Ladder Metrics Across Rungs 0–3",
        "",
        _format_df_md(
            exp_a_df[
                [
                    "target",
                    "rung",
                    "model",
                    "paradigm",
                    "r2",
                    "mae",
                    "rmse",
                    "a20_pct",
                    "curve_mean_r2",
                    "mono_pair_violation_pct",
                    "mono_curve_violation_pct",
                    "rank_all",
                ]
            ]
        ),
        "",
        "## 7. Experiment B1: Post-Test Threshold Feature Leakage (`[L2]`, Almarzooqi et al. 2025 Audit, $N=132$ Complete `gl+gv` Specimens)",
        "",
        _format_df_md(
            exp_b1_df[
                [
                    "target",
                    "regime",
                    "feature_set",
                    "model",
                    "r2",
                    "mae",
                    "rmse",
                    "a20_pct",
                    "curve_mean_r2",
                    "n_points",
                    "n_specimens",
                ]
            ]
        ),
        "",
        "## 8. Experiment B2: Lab $G/G_{\\max}$ Feature Leakage for Damping $D$ (Lendo-Siwicka 2023 / Borderon 2025b Audit, $N=2,673$ Measured Points)",
        "",
        _format_df_md(
            exp_b2_df[
                [
                    "regime",
                    "feature_set",
                    "model",
                    "r2",
                    "mae",
                    "rmse",
                    "a20_pct",
                    "curve_mean_r2",
                ]
            ]
        ),
        "",
        "## 9. Experiment C: Backfilled Small-Strain Damping Target-Artifact Audit (`190` Backfilled vs. `2,673` Measured Points)",
        "",
        _format_df_md(
            exp_c_df[
                [
                    "regime",
                    "train_set",
                    "eval_slice",
                    "model",
                    "r2",
                    "mae",
                    "rmse",
                    "a20_pct",
                    "n_points",
                ]
            ]
        ),
        "",
        takeaways_md,
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 empirical RC/CTS leakage audit.")
    parser.add_argument(
        "--genealogy-only",
        action="store_true",
        help="Re-run steps 1-3 (hashes, loaders, genealogy, G0) and rebuild report using saved Exp A/B1/B2/C CSVs.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    oof_dir = RESULTS_DIR / "oof_predictions"
    oof_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Recording raw dataset SHA-256 hashes...", flush=True)
    hashes_df = pd.DataFrame(collect_raw_file_hashes())
    hashes_df.to_csv(RESULTS_DIR / "raw_data_hashes.csv", index=False)

    print("[2/6] Loading and harmonizing Facciorusso, Ciancimino, and Gaudiosi archives...", flush=True)
    fac_df = load_facciorusso(include_xlsx_metadata=True)
    cia_pts, cia_cur = load_ciancimino()
    gau_pts, gau_cur, gau_stats = load_gaudiosi()

    print("[3/6] Running three-database genealogy overlap & G0 field-vs-lab audits...", flush=True)
    gen_res = run_three_db_genealogy_audit(fac_df, cia_pts, cia_cur, gau_pts, gau_cur)
    gen_res["overlaps_df"].to_csv(RESULTS_DIR / "genealogy_overlap_pairs.csv", index=False)
    gen_res["ciancimino_curves"].to_csv(RESULTS_DIR / "ciancimino_curves_dedup.csv", index=False)
    gen_res["gaudiosi_curves"].to_csv(RESULTS_DIR / "gaudiosi_curves_dedup.csv", index=False)

    g0_df = compute_g0_field_vs_lab_audit(cia_cur)
    g0_df.to_csv(RESULTS_DIR / "g0_field_vs_lab_audit.csv", index=False)

    gen_md = _build_genealogy_summary_md(
        fac_df, cia_pts, cia_cur, gau_pts, gau_cur, gau_stats, gen_res, g0_df
    )
    (RESULTS_DIR / "genealogy_summary.md").write_text(gen_md, encoding="utf-8")

    if args.genealogy_only:
        print("[4-6/6] Loading saved Experiment A/B1/B2/C CSV tables...", flush=True)
        exp_a_df = pd.read_csv(RESULTS_DIR / "leakage_ladder_summary.csv")
        reversal_df = pd.read_csv(RESULTS_DIR / "model_selection_reversal.csv")
        exp_b1_df = pd.read_csv(RESULTS_DIR / "exp_b1_threshold_leakage.csv")
        exp_b2_df = pd.read_csv(RESULTS_DIR / "exp_b2_damping_ggmax_leakage.csv")
        exp_c_df = pd.read_csv(RESULTS_DIR / "exp_c_backfilled_damping_audit.csv")
    else:
        print("[4/6] Running Experiment A (Core Leakage Ladder & Model-Selection Reversal)...", flush=True)
        exp_a_df, reversal_df, oof_store = run_experiment_a(fac_df, seed=RANDOM_SEED, verbose=True)
        exp_a_df.to_csv(RESULTS_DIR / "leakage_ladder_summary.csv", index=False)
        reversal_df.to_csv(RESULTS_DIR / "model_selection_reversal.csv", index=False)
        for (target_col, rung), oof_df in oof_store.items():
            oof_df.to_csv(oof_dir / f"oof_{target_col}_{rung}.csv", index=False)

        print("[5/6] Running Experiment B1 (Threshold Leakage) and B2 (G/Gmax->D Leakage)...", flush=True)
        exp_b1_df = run_experiment_b1_threshold_leakage(fac_df, seed=RANDOM_SEED, verbose=True)
        exp_b1_df.to_csv(RESULTS_DIR / "exp_b1_threshold_leakage.csv", index=False)

        exp_b2_df = run_experiment_b2_damping_ggmax_leakage(fac_df, seed=RANDOM_SEED, verbose=True)
        exp_b2_df.to_csv(RESULTS_DIR / "exp_b2_damping_ggmax_leakage.csv", index=False)

        print("[6/6] Running Experiment C (Backfilled Damping Target Artifact Audit)...", flush=True)
        exp_c_df = run_experiment_c_backfilled_damping(fac_df, seed=RANDOM_SEED, verbose=True)
        exp_c_df.to_csv(RESULTS_DIR / "exp_c_backfilled_damping_audit.csv", index=False)

    report_md = _build_phase1_report_md(
        hashes_df, gen_md, exp_a_df, reversal_df, exp_b1_df, exp_b2_df, exp_c_df, gen_res, g0_df
    )
    (RESULTS_DIR / "phase1_audit_report.md").write_text(report_md, encoding="utf-8")
    print(f"Phase 1 audit completed in {time.perf_counter() - t_start:.1f}s -> {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
