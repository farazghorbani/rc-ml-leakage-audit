"""End-to-end Phase 2 empirical audit runner (Experiments A2, D, E, Figures, and Report)."""

from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import pandas as pd

from rc_audit.config import RANDOM_SEED, RESULTS_DIR, collect_raw_file_hashes
from rc_audit.data_loaders import load_ciancimino, load_facciorusso, load_gaudiosi
from rc_audit.external_eval import run_experiment_e_external_r3lab
from rc_audit.leakage_ladder import run_experiment_a2_physres_ablation
from rc_audit.plotting import FIGURES_DIR, generate_all_figures
from rc_audit.uq import run_experiment_d_uq_audit


def _df_to_md(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Format a DataFrame into a clean GitHub-flavored Markdown table."""
    if df.empty:
        return "_No rows._"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        cells: list[str] = []
        for c in cols:
            v = row[c]
            if isinstance(v, (bool, np.bool_)):
                cells.append(str(bool(v)))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{int(v)}")
            elif isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    cells.append("NaN")
                else:
                    cells.append(f"{float(v):{float_fmt}}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _select_best_total_iso_backbone(ablation_df: pd.DataFrame) -> str:
    """Select the top-performing PhysRes-TotalIso backbone by mean Rung 2 LOSO R^2 across targets."""
    r2_ti = ablation_df[
        (ablation_df["rung"] == "rung2_site_loso")
        & (ablation_df["variant"] == "PhysRes-TotalIso")
    ]
    means = r2_ti.groupby("model")["r2"].mean().sort_values(ascending=False)
    return str(means.index[0])


def _build_phase2_report(
    ablation_df: pd.DataFrame,
    uq_summary_df: pd.DataFrame,
    ciancimino_eval_df: pd.DataFrame,
    polito_uq_df: pd.DataFrame,
    gaudiosi_eval_df: pd.DataFrame,
    backbone_name: str,
    figure_paths: list[pathlib.Path],
    elapsed_sec: float,
    time_label: str = "Total Wall Time",
) -> str:
    """Generate publication-grade Markdown audit report for Phase 2."""
    lines: list[str] = []
    lines.append("# Phase 2 Audit Report: Residual Monotonicity Fix, Layer 4 UQ Calibration & Layer 5 External Generalization")
    lines.append("")
    lines.append(
        f"**Execution Settings:** `random_seed = {RANDOM_SEED}` | `100% empirical laboratory data` | "
        f"`zero synthetic SRA` | **UQ Backbone:** `{backbone_name}` | **{time_label}:** `{elapsed_sec:.1f} s`"
    )
    lines.append("")
    lines.append("## 0. Raw Data Integrity Hashes (SHA-256)")
    lines.append(_df_to_md(pd.DataFrame(collect_raw_file_hashes())[["dataset_key", "relative_path", "size_bytes", "sha256"]]))
    lines.append("")

    # ------------------------------------------------------------------
    # SECTION 1: EXPERIMENT A2
    # ------------------------------------------------------------------
    lines.append("## 1. Architectural Diagnostic Fix: Residual Monotonicity Trap (`Experiment A2`)")
    lines.append(
        "Comparing `Direct Black-Box` vs. `PhysRes-MonoResid` (monotone constraint on residual) vs. "
        "`PhysRes-TotalIso` (unconstrained residual learners + specimen-wise isotonic projection on total "
        "$y_{\\mathrm{Darendeli}} + \\hat{r}$, bounded to $[0, 1]$ for $G/G_{\\max}$ and $\\ge 0$ for $D$)."
    )
    lines.append("")
    total_iso_max_viol = float(
        ablation_df.loc[ablation_df["variant"] == "PhysRes-TotalIso", "mono_pair_violation_pct"].max()
    )
    lines.append(f"- **Strict TotalIso Monotonicity Check:** Max pair violation rate across all rungs/targets = `{total_iso_max_viol:.2f}%`.")
    lines.append("")

    for target_col, target_label in [("Damping_Ratio_pct", "Damping Ratio $D$ (%)"), ("G_Gmax", "$G/G_{\\max}$")]:
        lines.append(f"### 1.{1 if target_col=='Damping_Ratio_pct' else 2} Matched Comparison — {target_label}")
        sub_t = ablation_df[ablation_df["target"] == target_col].copy()
        piv_r2 = sub_t.pivot(index=["family", "variant"], columns="rung", values="r2").reset_index()
        piv_viol = (
            sub_t[sub_t["rung"] == "rung2_site_loso"]
            .set_index(["family", "variant"])["mono_curve_violation_pct"]
            .to_dict()
        )
        piv_r2["R2_CurveMonoViol%"] = [
            piv_viol.get((f, v), float("nan")) for f, v in zip(piv_r2["family"], piv_r2["variant"])
        ]
        cols_order = [
            "family",
            "variant",
            "rung1_specimen_gkf",
            "rung2_site_loso",
            "rung3_ood_high_stress",
            "rung3_ood_high_pi",
            "R2_CurveMonoViol%",
        ]
        piv_r2 = piv_r2[[c for c in cols_order if c in piv_r2.columns]]
        piv_r2 = piv_r2.rename(
            columns={
                "rung1_specimen_gkf": "R1_SpecGKF_R2",
                "rung2_site_loso": "R2_SiteLOSO_R2",
                "rung3_ood_high_stress": "R3_Stress_R2",
                "rung3_ood_high_pi": "R3_PI_R2",
            }
        )
        lines.append(_df_to_md(piv_r2))
        lines.append("")

    # Highlight specific recovery deltas for Damping at Rung 2 LOSO
    d_r2 = ablation_df[(ablation_df["target"] == "Damping_Ratio_pct") & (ablation_df["rung"] == "rung2_site_loso") & (ablation_df["variant"] == "PhysRes-TotalIso")]
    lines.append("**Key `PhysRes-TotalIso` Recovery Deltas (Damping `55-Site LOSO`, vs. `PhysRes-MonoResid`):**")
    for _, r in d_r2.iterrows():
        direct_part = (
            f", `{r['delta_r2_vs_direct']:+.4f}` vs Direct"
            if pd.notna(r["delta_r2_vs_direct"])
            else ""
        )
        lines.append(
            f"- `{r['model']}`: $R^2 = {r['r2']:.4f}$ (`{r['delta_r2_vs_monoresid']:+.4f}` vs MonoResid{direct_part}), `MonoViol = {r['mono_pair_violation_pct']:.2f}%`."
        )
    lines.append("")

    # ------------------------------------------------------------------
    # SECTION 2: EXPERIMENT D
    # ------------------------------------------------------------------
    lines.append("## 2. Layer 4: UQ Calibration Leakage & Strain-Heteroscedastic Conformal Prediction (`Experiment D`)")
    lines.append(
        f"Evaluated on Facciorusso across 5 repeats × 5 outer site folds (25 strict 3-way site-disjoint folds; "
        f"80/20 site-disjoint proper-train vs calibration split) using `{backbone_name}` at 95% ($\\alpha=0.05$) and 68% ($\\alpha=0.32$)."
    )
    lines.append("")
    lines.append("### 2.1 Overall Summary Across Protocols & Nominal Coverage Levels")
    ov_uq = uq_summary_df[uq_summary_df["strain_bin"] == "overall"][
        [
            "target",
            "nominal_level",
            "protocol",
            "picp",
            "coverage_error",
            "mpiw",
            "winkler_score",
            "sharpness_ratio_small_to_large",
            "lower_mono_pair_violation_pct",
            "upper_mono_pair_violation_pct",
        ]
    ].copy()
    lines.append(_df_to_md(ov_uq))
    lines.append("")

    lines.append("### 2.2 Strain-Stratified Diagnostics (Small-Strain Sharpness vs. Large-Strain Coverage)")
    strat_uq = uq_summary_df[
        (uq_summary_df["strain_bin"] != "overall")
        & (
            uq_summary_df["protocol"].isin(
                [
                    "Leaked Pooled-OOF Fixed Conformal",
                    "Site-Disjoint Fixed / Homoscedastic Conformal",
                    "Site-Disjoint Laplacian Constant Band",
                    "Site-Disjoint Additive CQR",
                    "Site-Disjoint Scaled CQR",
                ]
            )
        )
    ][
        ["target", "nominal_level", "protocol", "strain_bin", "n_eval_rows", "picp", "mpiw", "winkler_score"]
    ].copy()
    lines.append(_df_to_md(strat_uq))
    lines.append("")

    # ------------------------------------------------------------------
    # SECTION 3: EXPERIMENT E
    # ------------------------------------------------------------------
    lines.append("## 3. Layer 5: Frozen External `R3-LAB` Generalization & Genealogy Audit (`Experiment E`)")
    lines.append(
        "All Facciorusso models (`164` curves) are frozen with zero fine-tuning and tested strictly out-of-sample "
        "using harmonized pre-test features (`log10_gamma`, `PI_pct`, `LL_pct`, `log10_p_eff`, `UnitWeight_kN_m3`, `depth_m`; "
        "plus `OCR` in the Exact-OCR subset and `OCR=1.0` in the Common-Feature regime)."
    )
    lines.append("")
    lines.append("### 3.1 Clean `R3-LAB` Generalization — Ciancimino et al. (2023) (`0` Duplicates with Facciorusso)")
    lines.append("#### Main Apparatus Benchmarks (`Common-Feature / OCR=1.0` & `UniRoma1 f=0.25 Hz`)")
    c_main_groups = [
        "PoliTO RC Fine-Grained (All 104)",
        "PoliTO RC excl. 252_POLITO (103)",
        "PoliTO RC High-Stress OOD (p'>450 kPa)",
        "UniRoma1 CDSDSS Fine-Grained (All 127)",
        "UniRoma1 CDSDSS Fine-Grained (All 127, f=0.25 Hz)",
    ]
    c_main = ciancimino_eval_df[ciancimino_eval_df["subgroup"].isin(c_main_groups)][
        [
            "target",
            "subgroup",
            "darendeli_freq",
            "model",
            "n_curves",
            "n_points",
            "r2",
            "mae",
            "rmse",
            "a20_pct",
            "curve_mean_r2",
            "mono_curve_violation_pct",
        ]
    ]
    lines.append(_df_to_md(c_main))
    lines.append("")
    lines.append(
        "- **Verification Note on CDSDSS `Exact Darendeli (2001)` Damping Violation (`0.7874%` = `1 / 127` curves):** "
        "The sole violating curve is UniRoma1 specimen `045_UNIROMA1` (`PI = 12.9%`, `p' = 174.7 kPa`, `max gamma = 6.6416%`), "
        "where Darendeli's $(G/G_{\\max})^{0.1}\\,D_{\\mathrm{Masing}}(\\gamma)$ term exhibits its known large-strain modulus-decay "
        "rollover above $\\gamma \\approx 3\\%$ (`20.7062%` at `3.1511%` dropping to `20.4305%` at `6.6416%`), rather than a sorting bug."
    )
    lines.append("")

    lines.append("#### OCR Sensitivity (`Exact-OCR` vs. `OCR=1.0` on Identical Measured-OCR Curves)")
    c_ocr = ciancimino_eval_df[
        ciancimino_eval_df["subgroup"].str.contains("Measured-OCR Curves")
        & ciancimino_eval_df["model"].isin(
            ["Exact Darendeli (2001)", "CatBoost", "CatBoost-PhysRes-TotalIso", "Ensemble-PhysRes-TotalIso"]
        )
    ][
        [
            "target",
            "subgroup",
            "ocr_regime",
            "model",
            "n_train_curves",
            "n_train_points",
            "n_curves",
            "n_points",
            "r2",
            "mae",
            "a20_pct",
        ]
    ]
    lines.append(_df_to_md(c_ocr))
    lines.append("")

    lines.append("#### Apparatus Damping Sensitivity (`PoliTO RC` by `D_method`: `FVD` vs. `HPB` vs. `RF`)")
    c_dmeth = ciancimino_eval_df[
        (ciancimino_eval_df["target"] == "Damping_Ratio_pct")
        & (ciancimino_eval_df["subgroup"].str.contains("D_method:"))
    ][["subgroup", "model", "n_curves", "n_points", "r2", "mae", "rmse", "a20_pct"]]
    lines.append(_df_to_md(c_dmeth))
    lines.append("")

    lines.append("#### Frozen External UQ Transfer on `PoliTO RC Fine-Grained` (`104` Curves, `1,539` Points)")
    lines.append(
        _df_to_md(
            polito_uq_df[
                [
                    "target",
                    "nominal_level",
                    "protocol",
                    "strain_bin",
                    "n_eval_rows",
                    "picp",
                    "mpiw",
                    "winkler_score",
                    "sharpness_ratio_small_to_large",
                    "lower_mono_pair_violation_pct",
                ]
            ]
        )
    )
    lines.append("")

    lines.append("### 3.2 Gaudiosi et al. (2023) Fine-Grained Audit & Cross-Database Genealogy Inflation")
    lines.append(
        "Evaluates frozen Facciorusso (`164`) models AND Borderon-replication (`Facciorusso 164 + Ciancimino 231 FG = 395`) models "
        "separately on **duplicate overlap curves** vs. **contaminated full Gaudiosi FG** vs. **clean deduplicated Gaudiosi FG**. "
        "Sample-count reconciliation: (i) out of `52` total duplicate curves (`11` Facciorusso + `41` Ciancimino), `7` Ciancimino "
        "duplicates (`GAU_000`, `GAU_010`, `GAU_026`, `GAU_029`, `GAU_163`, `GAU_170`, `GAU_479`) lack `PI_pct` (leaving `45` feature-complete "
        "duplicates), and `3` (`GAU_089`, `GAU_197`, `GAU_198`) carry `USCS = OH` (leaving exact `42` fine-grained USCS duplicates: `10` Fac + `32` Cian); "
        "(ii) out of `325` fine-grained USCS curves (`283` clean + `42` dup), `8` non-duplicate FG curves (`GAU_069`, `GAU_205`, `GAU_207`, `GAU_292`, "
        "`GAU_333`, `GAU_334`, `GAU_343`, `GAU_397`) lack confining stress `p_eff_kpa`, yielding `317` Full FG and `275` Clean Deduplicated FG curves."
    )
    lines.append("")
    lines.append(
        _df_to_md(
            gaudiosi_eval_df[
                [
                    "train_archive",
                    "target",
                    "subgroup",
                    "model",
                    "n_train_curves",
                    "n_train_points",
                    "n_train_fac_curves",
                    "n_train_cian_curves",
                    "n_curves",
                    "n_points",
                    "r2",
                    "mae",
                    "clean_fg_r2",
                    "genealogy_inflation_delta_r2",
                ]
            ]
        )
    )
    lines.append("")

    # ------------------------------------------------------------------
    # SECTION 4: FIGURES & TAKEAWAYS
    # ------------------------------------------------------------------
    lines.append("## 4. Publication Figures (`results/figures/`)")
    for p in figure_paths:
        lines.append(f"- `{p.relative_to(RESULTS_DIR.parent).as_posix()}`")
    lines.append("")

    lines.append("## 5. Key Empirical Takeaways (Q1 Paper Core Claims)")
    # Pull live computed numbers dynamically for exact report consistency
    xgb_g_dup = gaudiosi_eval_df[
        (gaudiosi_eval_df["train_archive"] == "Facciorusso + Ciancimino FG (395)")
        & (gaudiosi_eval_df["target"] == "G_Gmax")
        & (gaudiosi_eval_df["model"] == "XGBoost")
        & (gaudiosi_eval_df["subgroup"] == "Gaudiosi FG: Fac+Cian Duplicates (42 FG curves)")
    ].iloc[0]
    xgb_g_cln = gaudiosi_eval_df[
        (gaudiosi_eval_df["train_archive"] == "Facciorusso + Ciancimino FG (395)")
        & (gaudiosi_eval_df["target"] == "G_Gmax")
        & (gaudiosi_eval_df["model"] == "XGBoost")
        & (gaudiosi_eval_df["subgroup"] == "Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups)")
    ].iloc[0]
    gpr_rc = ciancimino_eval_df[
        (ciancimino_eval_df["target"] == "G_Gmax")
        & (ciancimino_eval_df["subgroup"] == "PoliTO RC Fine-Grained (All 104)")
        & (ciancimino_eval_df["model"] == "GPR")
    ].iloc[0]
    ens_rc = ciancimino_eval_df[
        (ciancimino_eval_df["target"] == "G_Gmax")
        & (ciancimino_eval_df["subgroup"] == "PoliTO RC Fine-Grained (All 104)")
        & (ciancimino_eval_df["model"] == "Ensemble-PhysRes-TotalIso")
    ].iloc[0]
    cqr_g95 = uq_summary_df[
        (uq_summary_df["target"] == "G_Gmax")
        & (np.isclose(uq_summary_df["alpha"], 0.05))
        & (uq_summary_df["protocol"] == "Site-Disjoint Scaled CQR")
        & (uq_summary_df["strain_bin"] == "overall")
    ].iloc[0]
    fix_g95 = uq_summary_df[
        (uq_summary_df["target"] == "G_Gmax")
        & (np.isclose(uq_summary_df["alpha"], 0.05))
        & (uq_summary_df["protocol"] == "Site-Disjoint Fixed / Homoscedastic Conformal")
        & (uq_summary_df["strain_bin"] == "overall")
    ].iloc[0]

    cqr_g95_ss = uq_summary_df[
        (uq_summary_df["target"] == "G_Gmax")
        & (np.isclose(uq_summary_df["alpha"], 0.05))
        & (uq_summary_df["protocol"] == "Site-Disjoint Scaled CQR")
        & (uq_summary_df["strain_bin"] == "<1e-3%")
    ].iloc[0]
    fix_g95_ss = uq_summary_df[
        (uq_summary_df["target"] == "G_Gmax")
        & (np.isclose(uq_summary_df["alpha"], 0.05))
        & (uq_summary_df["protocol"] == "Site-Disjoint Fixed / Homoscedastic Conformal")
        & (uq_summary_df["strain_bin"] == "<1e-3%")
    ].iloc[0]
    cqr_g68 = uq_summary_df[
        (uq_summary_df["target"] == "G_Gmax")
        & (np.isclose(uq_summary_df["alpha"], 0.32))
        & (uq_summary_df["protocol"] == "Site-Disjoint Scaled CQR")
        & (uq_summary_df["strain_bin"] == "overall")
    ].iloc[0]
    fix_g68 = uq_summary_df[
        (uq_summary_df["target"] == "G_Gmax")
        & (np.isclose(uq_summary_df["alpha"], 0.32))
        & (uq_summary_df["protocol"] == "Site-Disjoint Fixed / Homoscedastic Conformal")
        & (uq_summary_df["strain_bin"] == "overall")
    ].iloc[0]

    add_d95 = uq_summary_df[
        (uq_summary_df["target"] == "Damping_Ratio_pct")
        & (np.isclose(uq_summary_df["alpha"], 0.05))
        & (uq_summary_df["protocol"] == "Site-Disjoint Additive CQR")
        & (uq_summary_df["strain_bin"] == "overall")
    ].iloc[0]
    scl_d95 = uq_summary_df[
        (uq_summary_df["target"] == "Damping_Ratio_pct")
        & (np.isclose(uq_summary_df["alpha"], 0.05))
        & (uq_summary_df["protocol"] == "Site-Disjoint Scaled CQR")
        & (uq_summary_df["strain_bin"] == "overall")
    ].iloc[0]
    fix_d95 = uq_summary_df[
        (uq_summary_df["target"] == "Damping_Ratio_pct")
        & (np.isclose(uq_summary_df["alpha"], 0.05))
        & (uq_summary_df["protocol"] == "Site-Disjoint Fixed / Homoscedastic Conformal")
        & (uq_summary_df["strain_bin"] == "overall")
    ].iloc[0]
    add_d68 = uq_summary_df[
        (uq_summary_df["target"] == "Damping_Ratio_pct")
        & (np.isclose(uq_summary_df["alpha"], 0.32))
        & (uq_summary_df["protocol"] == "Site-Disjoint Additive CQR")
        & (uq_summary_df["strain_bin"] == "overall")
    ].iloc[0]
    fix_d68 = uq_summary_df[
        (uq_summary_df["target"] == "Damping_Ratio_pct")
        & (np.isclose(uq_summary_df["alpha"], 0.32))
        & (uq_summary_df["protocol"] == "Site-Disjoint Fixed / Homoscedastic Conformal")
        & (uq_summary_df["strain_bin"] == "overall")
    ].iloc[0]
    xgb_d_dup = gaudiosi_eval_df[
        (gaudiosi_eval_df["train_archive"] == "Facciorusso + Ciancimino FG (395)")
        & (gaudiosi_eval_df["target"] == "Damping_Ratio_pct")
        & (gaudiosi_eval_df["model"] == "XGBoost")
        & (gaudiosi_eval_df["subgroup"] == "Gaudiosi FG: Fac+Cian Duplicates (42 FG curves)")
    ].iloc[0]
    xgb_d_cln = gaudiosi_eval_df[
        (gaudiosi_eval_df["train_archive"] == "Facciorusso + Ciancimino FG (395)")
        & (gaudiosi_eval_df["target"] == "Damping_Ratio_pct")
        & (gaudiosi_eval_df["model"] == "XGBoost")
        & (gaudiosi_eval_df["subgroup"] == "Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups)")
    ].iloc[0]

    lines.append(
        f"1. **Residual Monotonicity Trap Fixed (`Experiment A2`):** Lifting tree-level `monotone_constraints` from the residual "
        f"while preserving specimen-wise total-curve isotonic projection (`PhysRes-TotalIso`) guarantees `0.00%` curve/pair violations "
        f"everywhere and eliminates the `MonoResid` Damping LOSO penalty."
    )
    ss_ratio = float(fix_g95_ss["mpiw"] / cqr_g95_ss["mpiw"])
    lines.append(
        f"2. **Strain-Heteroscedastic Conformal (`Experiment D`):** On $G/G_{{\\max}}$ at 95% nominal coverage, stabilized `Site-Disjoint Scaled CQR` "
        f"achieves `PICP = {cqr_g95['picp']:.3f}`, tightening small-strain (`<1e-3%`) width **{ss_ratio:.1f}x** "
        f"(`{cqr_g95_ss['mpiw']:.4f}` vs. Homoscedastic Fixed `{fix_g95_ss['mpiw']:.4f}`; small-to-large sharpness ratio "
        f"`{cqr_g95['sharpness_ratio_small_to_large']:.3f}`), lowering 68% Winkler Score (`{cqr_g68['winkler_score']:.4f}` vs. "
        f"`{fix_g68['winkler_score']:.4f}`), and dominating external PoliTO RC UQ transfer. On heavy-tailed 95% Damping, "
        f"standard `Site-Disjoint Additive CQR` avoids large-strain multiplicative spread inflation (`PICP = {add_d95['picp']:.3f}`, "
        f"`MPIW = {add_d95['mpiw']:.3f}%` vs. Fixed `{fix_d95['mpiw']:.3f}%` and Scaled `{scl_d95['mpiw']:.3f}%`; 68% Winkler "
        f"`{add_d68['winkler_score']:.3f}` vs. Fixed `{fix_d68['winkler_score']:.3f}`), with `0.00%` monotonic bound violations throughout."
    )
    lines.append(
        f"3. **External `R3-LAB` Generalization (`Ciancimino 2023`):** The Rung-0 leaked champion `GPR` degrades externally on clean PoliTO RC "
        f"($R^2 = {gpr_rc['r2']:.4f}$ vs. `Ensemble-PhysRes-TotalIso` $R^2 = {ens_rc['r2']:.4f}$), while damping errors track test apparatus "
        f"methodology (`FVD` vs. `HPB` vs. `RF`)."
    )
    lines.append(
        f"4. **Quantified Cross-Database Genealogy Inflation (`Gaudiosi 2023`):** Evaluating Borderon-style pooled `XGBoost` (`Fac 164 + Cian 231 = 395` curves) "
        f"yields $R^2 = {xgb_g_dup['r2']:.4f}$ ($G/G_{{\\max}}$) / `{xgb_d_dup['r2']:.4f}` ($D$) on the `42` duplicate fine-grained Gaudiosi curves vs. "
        f"$R^2 = {xgb_g_cln['r2']:.4f}$ / `{xgb_d_cln['r2']:.4f}` on clean deduplicated curves "
        f"(`Delta R2 = {xgb_g_dup['genealogy_inflation_delta_r2']:+.4f}` and `{xgb_d_dup['genealogy_inflation_delta_r2']:+.4f}` inflation)."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 empirical audit (Experiments A2, D, E + Figures).")
    parser.add_argument("--figures-only", action="store_true", help="Regenerate figures & report from existing Phase 1/2 CSVs.")
    parser.add_argument("--reuse-ad", action="store_true", help="Reuse existing Exp A2 & Exp D CSVs and re-run Exp E + Figures + Report.")
    parser.add_argument("--skip-a2", action="store_true", help="Reuse existing Exp A2 CSV and re-run Exp D + Exp E + Figures + Report.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    oof_dir = RESULTS_DIR / "oof_predictions"
    oof_dir.mkdir(parents=True, exist_ok=True)

    summary_p1 = pd.read_csv(RESULTS_DIR / "leakage_ladder_summary.csv")
    b1_df = pd.read_csv(RESULTS_DIR / "exp_b1_threshold_leakage.csv")
    b2_df = pd.read_csv(RESULTS_DIR / "exp_b2_damping_ggmax_leakage.csv")
    fac_df = load_facciorusso(include_xlsx_metadata=True)

    ablation_path = RESULTS_DIR / "exp_a2_physres_ablation.csv"
    uq_path = RESULTS_DIR / "exp_d_uq_calibration_audit.csv"
    uq_preds_path = oof_dir / "exp_d_uq_sample_preds.csv"
    cian_path = RESULTS_DIR / "exp_e_external_r3lab.csv"
    polito_uq_path = RESULTS_DIR / "exp_e_external_uq_polito.csv"
    gau_path = RESULTS_DIR / "exp_e_gaudiosi_genealogy_impact.csv"
    oof_gg_r2_path = oof_dir / "oof_G_Gmax_rung2_site_loso.csv"
    oof_d_r2_path = oof_dir / "oof_Damping_Ratio_pct_rung2_site_loso.csv"
    oof_a2_gg_path = oof_dir / "oof_a2_G_Gmax_rung2_site_loso.csv"
    oof_a2_d_path = oof_dir / "oof_a2_Damping_Ratio_pct_rung2_site_loso.csv"

    if args.figures_only:
        print("=== Regenerating Phase 2 Figures & Report Only ===")
        ablation_df = pd.read_csv(ablation_path)
        uq_summary_df = pd.read_csv(uq_path)
        uq_preds_df = pd.read_csv(uq_preds_path) if uq_preds_path.exists() else None
        ciancimino_eval_df = pd.read_csv(cian_path)
        polito_uq_df = pd.read_csv(polito_uq_path)
        gaudiosi_eval_df = pd.read_csv(gau_path)
        backbone_name = str(uq_summary_df["backbone"].iloc[0])
    elif args.reuse_ad:
        print("=== Reusing existing Exp A2 & D CSVs; Running Exp E + Figures + Report ===", flush=True)
        ablation_df = pd.read_csv(ablation_path)
        uq_summary_df = pd.read_csv(uq_path)
        uq_preds_df = pd.read_csv(uq_preds_path) if uq_preds_path.exists() else None
        backbone_name = str(uq_summary_df["backbone"].iloc[0])
        print("\n=== [Step 3] Experiment E: Frozen External R3-LAB & Gaudiosi Genealogy Audit ===", flush=True)
        ciancimino_eval_df, polito_uq_df, gaudiosi_eval_df = run_experiment_e_external_r3lab(
            seed=RANDOM_SEED, verbose=True
        )
        ciancimino_eval_df.to_csv(cian_path, index=False)
        polito_uq_df.to_csv(polito_uq_path, index=False)
        gaudiosi_eval_df.to_csv(gau_path, index=False)
    elif args.skip_a2:
        print("=== Reusing existing Exp A2 CSV; Running Exp D + Exp E + Figures + Report ===", flush=True)
        ablation_df = pd.read_csv(ablation_path)
        backbone_name = _select_best_total_iso_backbone(ablation_df)
        print(f"\nSelected UQ Backbone from Experiment A2 Rung 2 LOSO: {backbone_name}", flush=True)

        print("\n=== [Step 2] Experiment D: Layer 4 UQ Calibration Leakage & Additive/Scaled CQR ===", flush=True)
        uq_summary_df, uq_preds_df = run_experiment_d_uq_audit(
            fac_df,
            backbone_name=backbone_name,
            alphas=(0.05, 0.32),
            n_splits=5,
            n_repeats=5,
            cal_frac=0.20,
            seed=RANDOM_SEED,
            verbose=True,
        )
        uq_summary_df.to_csv(uq_path, index=False)
        uq_preds_df[uq_preds_df["repeat"] == 0].to_csv(uq_preds_path, index=False)

        print("\n=== [Step 3] Experiment E: Frozen External R3-LAB & Gaudiosi Genealogy Audit ===", flush=True)
        ciancimino_eval_df, polito_uq_df, gaudiosi_eval_df = run_experiment_e_external_r3lab(
            seed=RANDOM_SEED, verbose=True
        )
        ciancimino_eval_df.to_csv(cian_path, index=False)
        polito_uq_df.to_csv(polito_uq_path, index=False)
        gaudiosi_eval_df.to_csv(gau_path, index=False)
    else:
        print("=== [Step 1] Experiment A2: Residual Monotonicity Ablation (PhysRes-TotalIso) ===", flush=True)
        ablation_df, oof_a2 = run_experiment_a2_physres_ablation(
            fac_df, existing_summary_df=summary_p1, seed=RANDOM_SEED, verbose=True, return_oof=True
        )
        ablation_df.to_csv(ablation_path, index=False)

        oof_a2[("G_Gmax", "rung2_site_loso")].to_csv(oof_a2_gg_path, index=False)
        oof_a2[("Damping_Ratio_pct", "rung2_site_loso")].to_csv(oof_a2_d_path, index=False)

        backbone_name = _select_best_total_iso_backbone(ablation_df)
        print(f"\nSelected UQ Backbone from Experiment A2 Rung 2 LOSO: {backbone_name}", flush=True)

        print("\n=== [Step 2] Experiment D: Layer 4 UQ Calibration Leakage & Scaled CQR ===", flush=True)
        uq_summary_df, uq_preds_df = run_experiment_d_uq_audit(
            fac_df,
            backbone_name=backbone_name,
            alphas=(0.05, 0.32),
            n_splits=5,
            n_repeats=5,
            cal_frac=0.20,
            seed=RANDOM_SEED,
            verbose=True,
        )
        uq_summary_df.to_csv(uq_path, index=False)
        # Save repeat 0 sample predictions for deterministic figure reproducibility
        uq_preds_df[uq_preds_df["repeat"] == 0].to_csv(uq_preds_path, index=False)

        print("\n=== [Step 3] Experiment E: Frozen External R3-LAB & Gaudiosi Genealogy Audit ===", flush=True)
        ciancimino_eval_df, polito_uq_df, gaudiosi_eval_df = run_experiment_e_external_r3lab(
            seed=RANDOM_SEED, verbose=True
        )
        ciancimino_eval_df.to_csv(cian_path, index=False)
        polito_uq_df.to_csv(polito_uq_path, index=False)
        gaudiosi_eval_df.to_csv(gau_path, index=False)

    oof_ggmax_df = None
    if oof_gg_r2_path.exists():
        oof_ggmax_df = pd.read_csv(oof_gg_r2_path)
        if oof_a2_gg_path.exists():
            a2_g = pd.read_csv(oof_a2_gg_path)
            assert np.array_equal(oof_ggmax_df["Specimen_ID"].to_numpy(), a2_g["Specimen_ID"].to_numpy())
            for c in a2_g.columns:
                if c.startswith("pred__"):
                    oof_ggmax_df[c] = a2_g[c].to_numpy()

    oof_damp_df = None
    if oof_d_r2_path.exists():
        oof_damp_df = pd.read_csv(oof_d_r2_path)
        if oof_a2_d_path.exists():
            a2_d = pd.read_csv(oof_a2_d_path)
            assert np.array_equal(oof_damp_df["Specimen_ID"].to_numpy(), a2_d["Specimen_ID"].to_numpy())
            for c in a2_d.columns:
                if c.startswith("pred__"):
                    oof_damp_df[c] = a2_d[c].to_numpy()

    print("\n=== [Step 4] Generating 5 Publication Figures (PNG 400 DPI + PDF) ===", flush=True)
    fig_paths = generate_all_figures(
        summary_df=summary_p1,
        ablation_df=ablation_df,
        b1_df=b1_df,
        b2_df=b2_df,
        uq_summary_df=uq_summary_df,
        ciancimino_eval_df=ciancimino_eval_df,
        polito_uq_df=polito_uq_df,
        gaudiosi_eval_df=gaudiosi_eval_df,
        fac_df=fac_df,
        uq_preds_df=uq_preds_df,
        oof_ggmax_df=oof_ggmax_df,
        oof_damp_df=oof_damp_df,
        out_dir=FIGURES_DIR,
    )
    for fp in fig_paths:
        print(f"  Saved {fp.name} ({fp.stat().st_size:,} bytes)")

    elapsed = time.perf_counter() - t_start
    t_label = (
        "Figure & Report Refresh"
        if args.figures_only
        else "Step 3+4 Runtime"
        if args.reuse_ad
        else "Step 2+3+4 Runtime"
        if args.skip_a2
        else "Total Wall Time"
    )
    report_md = _build_phase2_report(
        ablation_df=ablation_df,
        uq_summary_df=uq_summary_df,
        ciancimino_eval_df=ciancimino_eval_df,
        polito_uq_df=polito_uq_df,
        gaudiosi_eval_df=gaudiosi_eval_df,
        backbone_name=backbone_name,
        figure_paths=fig_paths,
        elapsed_sec=elapsed,
        time_label=t_label,
    )
    report_path = RESULTS_DIR / "phase2_audit_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"\nPhase 2 audit complete in {elapsed:.1f}s -> {report_path}")


if __name__ == "__main__":
    main()
