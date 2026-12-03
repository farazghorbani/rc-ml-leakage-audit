#!/usr/bin/env python3
"""Automated PDF forensic annotation script (Model A: native highlights + popups).

Reads the 10 audited dynamic-soil ML papers from ``literature_pdfs/``, locates
specific methodological passages via PyMuPDF text search, applies color-coded
native PDF highlight annotations with standardized English popup comments, and
writes non-destructive copies to ``annotated_pdfs/<original_stem>_AUDITED.pdf``.

Original PDFs in ``literature_pdfs/`` are NEVER modified or overwritten.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover - compatibility fallback
    import fitz  # type: ignore[no-redef]


AUTHOR_TITLE = "RC-ML Leakage Audit (rc-ml-leakage-audit)"

CATEGORIES: dict[str, tuple[tuple[float, float, float], str]] = {
    "L2": (
        (1.0, 0.48, 0.48),
        "[L2] Post-Test / Proxy Feature Leakage",
    ),
    "L3_2": (
        (1.0, 0.74, 0.32),
        "[L3.2] Grouped / Row-Random Split Leakage",
    ),
    "L1_SEL_PREP": (
        (0.80, 0.62, 1.0),
        "[L1.1]/[L1.2] Test-Assisted Selection & Global Preprocessing",
    ),
    "L1_DUP_UQ": (
        (0.48, 0.78, 1.0),
        "[L1.4] Cross-DB Duplicates / Homoscedastic UQ / Discrepancy",
    ),
    "PHYS_OOD": (
        (1.0, 0.94, 0.42),
        "[PHYS/OOD] Monotonicity, Overfitting, or External Collapse",
    ),
    "GOOD": (
        (0.55, 0.90, 0.62),
        "[GOOD] Verified Good Practice (Fairness Note)",
    ),
}


@dataclass(frozen=True)
class AnnotationSpec:
    """Single forensic highlight specification on a specific page."""

    page: int  # 1-based page number
    category: str  # Key in CATEGORIES
    tag: str  # Comment header tag, e.g. 'L2', 'L3.2', 'L1.1', 'L1.2', 'L1.4', 'PHYS/OOD', 'GOOD'
    short_title: str
    needles: tuple[str, ...]  # Candidate verbatim snippets to highlight (first match wins)
    flaw_or_mechanism: str
    correct_practice: str
    audit_evidence: str


@dataclass(frozen=True)
class PaperSpec:
    """Forensic audit annotation suite for one literature PDF."""

    paper_id: str
    citation: str
    stem_patterns: tuple[str, ...]
    title_hints: tuple[str, ...]
    annotations: tuple[AnnotationSpec, ...]


def normalize_text(text: str) -> str:
    """Normalize Persian/Arabic digits, newlines, underscores, and spacing for matching."""
    digit_map = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
    cleaned = text.translate(digit_map)
    cleaned = re.sub(r"[\r\n\t_]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip().lower()


def format_popup_comment(spec: AnnotationSpec) -> str:
    """Format standardized English popup comment for PDF viewers."""
    return (
        f"[{spec.tag}] {spec.short_title}\n"
        f"• FLAW / MECHANISM: {spec.flaw_or_mechanism}\n"
        f"• CORRECT PRACTICE: {spec.correct_practice}\n"
        f"• OUR AUDIT EVIDENCE (rc-ml-leakage-audit): {spec.audit_evidence}"
    )


def build_paper_specs() -> list[PaperSpec]:
    """Return forensic annotation specs for all 9 audited dynamic-soil ML papers."""
    return [
        # 1. Lendo-Siwicka et al. (2023)
        PaperSpec(
            paper_id="LendoSiwicka2023",
            citation="Lendo-Siwicka et al. (2023), Appl. Sci. 13(10):6224",
            stem_patterns=("applsci-13-06224", "applsci 13 06224"),
            title_hints=("damping ratio (d) of clay soils", "lendo-siwicka"),
            annotations=(
                AnnotationSpec(
                    page=4,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Row-Level Pseudorandom 80/20 Split on 15 Specimens",
                    needles=(
                        "Our dataset consists of 1227 examples obtained from testing 15 soil samples.",
                        "1227 examples obtained from testing 15 soil samples",
                    ),
                    flaw_or_mechanism=(
                        "All 1,227 rows come from only 15 Warsaw clay specimens (3 sites), yet the 80/20 "
                        "split is performed pseudorandomly at the individual row level (R0). Adjacent strain "
                        "points from the same Resonant Column curve appear in both training and test sets, "
                        "turning test evaluation into intra-curve interpolation."
                    ),
                    correct_practice=(
                        "Partition strictly by geological site/borehole (R2 LOSO) or at minimum by complete "
                        "specimen curve (R1), and report independent specimen/site counts alongside row totals."
                    ),
                    audit_evidence=(
                        "Across Facciorusso (164 specimens, 55 sites), tightening from R0 row-random to "
                        "55-Site LOSO (R2) drops GPR Damping R2 from 0.962 (95% BCa [0.951, 0.972]) to 0.766 "
                        "([0.618, 0.812]) and reverses model rankings (Spearman rho = 0.309 for D, -0.327 for G/Gmax)."
                    ),
                ),
                AnnotationSpec(
                    page=4,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Pseudorandom Row Sampling Without Specimen Grouping",
                    needles=(
                        "pseudorandom test set every time. The test set accounts for 20% of the total data.",
                        "pseudorandom test set every time",
                    ),
                    flaw_or_mechanism=(
                        "Fixing a random seed on row-level sampling makes the split reproducible, but does "
                        "not prevent curve-level pseudoreplication when multiple strain steps share identical "
                        "index and stress state covariates."
                    ),
                    correct_practice=(
                        "Use GroupKFold or Leave-One-Site-Out grouped by geological site/borehole before "
                        "creating validation or test partitions."
                    ),
                    audit_evidence=(
                        "Exp A & F show that R0 row-random splits inflate every black-box learner on Damping "
                        "(CatBoost 0.954 -> 0.850 at R2 LOSO; GPR 0.962 -> 0.766) and fail to predict "
                        "which model generalizes to unseen sites."
                    ),
                ),
                AnnotationSpec(
                    page=8,
                    category="GOOD",
                    tag="GOOD",
                    short_title="Train-Only Feature Standardization Protocol",
                    needles=(
                        "the scaling functions should be adjusted only to the training data, not to the entire dataset.",
                        "scaling functions should be adjusted only to the training data",
                    ),
                    flaw_or_mechanism=(
                        "Fairness note: the authors explicitly state that Z-score standardization must be "
                        "fitted on the training set only and then applied to test data, avoiding [L1.2] "
                        "scaler leakage (though pre-split boxplot outlier handling remains ambiguous)."
                    ),
                    correct_practice=(
                        "Maintain strict in-fold fitting for all scalers, imputers, and outlier filters "
                        "within nested site-grouped CV."
                    ),
                    audit_evidence=(
                        "Exp G3 confirms that violating this rule with global StandardScaler/MinMaxScaler "
                        "causes extreme R3 high-stress OOD swings in neural networks (MLP-Deep D: +3.4316 / -3.5333 R2)."
                    ),
                ),
                AnnotationSpec(
                    page=11,
                    category="L2",
                    tag="L2",
                    short_title="Lab-Measured G/Gmax Used as Input Predictor for Damping D",
                    needles=(
                        "G/Gmax—the normalized shear modulus;",
                        "the normalized shear modulus;",
                    ),
                    flaw_or_mechanism=(
                        "Measured G/Gmax is a direct laboratory output of the Resonant Column test itself "
                        "(strongly coupled to D via Masing hysteresis; Pearson r = -0.88). Using G/Gmax as "
                        "an input contradicts the goal of replacing RC testing and leaks target information."
                    ),
                    correct_practice=(
                        "Exclude all RC/CTS test-derived outputs (G/Gmax, gamma_l, gamma_v) and predict D "
                        "strictly from pre-test index and consolidation parameters."
                    ),
                    audit_evidence=(
                        "Exp B2 & H1 prove adding lab G/Gmax inflates CatBoost Damping R2 LOSO from 0.8500 "
                        "to 0.8811 (0.9609 under R0+L2) and hijacks 49.7% (#1 rank) of TreeSHAP attribution, "
                        "suppressing shear strain log10(gamma) from 69.9% (#1) to 22.9% (#2)."
                    ),
                ),
                AnnotationSpec(
                    page=11,
                    category="PHYS_OOD",
                    tag="PHYS/OOD",
                    short_title="Unconstrained 7-95-80-1 Deep ANN Without Monotonicity or UQ",
                    needles=(
                        "architecture: 7-95-80-1, which means an artificial neural network with seven inputs and two hidden layers",
                        "7-95-80-1",
                    ),
                    flaw_or_mechanism=(
                        "A two-hidden-layer 95-80 ReLU network trained on 15 specimens (dropout=0) lacks "
                        "strain-monotonicity regularization and predictive uncertainty quantification, while "
                        "headline R2 = 0.976 conflates [L3.2] row leakage with [L2] G/Gmax leakage."
                    ),
                    correct_practice=(
                        "Anchor tabular learners to Darendeli (2001) residuals with specimen-wise total-curve "
                        "isotonic projection (PhysRes-TotalIso) and site-disjoint conformal UQ."
                    ),
                    audit_evidence=(
                        "Exp G1 shows unconstrained MLP-Deep (64,32) drops to D R2 = 0.7709 at R2 LOSO and "
                        "-5.554 at R3 Stress with 68.3% curve violations, whereas CatBoost-PhysRes-TotalIso "
                        "achieves 0.8532 R2 and 0.00% violations."
                    ),
                ),
            ),
        ),
        # 2. Almarzooqi et al. (2025)
        PaperSpec(
            paper_id="Almarzooqi2025",
            citation="Almarzooqi et al. (2025), Buildings 15(22):4188",
            stem_patterns=("buildings-15-04188", "buildings 15 04188"),
            title_hints=("benchmarking conventional machine learning models for dynamic soil",),
            annotations=(
                AnnotationSpec(
                    page=1,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Uniform Row-Level 10-Fold CV on Facciorusso (2,738 Rows / 170 Specimens)",
                    needles=(
                        "trained under uniform 10-fold cross-validation",
                    ),
                    flaw_or_mechanism=(
                        "Applying ordinary 10-fold CV across 2,738 individual rows from only 170 specimens "
                        "(~90 Italian sites) scatters strain steps of the same RC/CTS curve and specimens "
                        "from the same site across training and validation folds (R0)."
                    ),
                    correct_practice=(
                        "Partition strictly by geological site (R2 LOSO or nested Site-Grouped CV) and "
                        "report independent site and specimen counts separately from row totals."
                    ),
                    audit_evidence=(
                        "On the exact same Facciorusso archive (164 cleaned curves, 55 sites), GPR ranks #1 "
                        "at R0 (G/Gmax R2 = 0.998) but collapses to rank #11 at 55-Site LOSO (G/Gmax 0.945, "
                        "D 0.766) and fails R3 Stress (G/Gmax 0.591, D -0.828)."
                    ),
                ),
                AnnotationSpec(
                    page=3,
                    category="L1_SEL_PREP",
                    tag="L1.2",
                    short_title="Pre-Split Data Cleaning, Imputation, and F-Test Screening",
                    needles=(
                        "The data were preprocessed in MATLAB 2024a, addressing missing data and outliers, and were then split into training and testing sets",
                        "addressing missing data and outliers, and were then split",
                    ),
                    flaw_or_mechanism=(
                        "Missing-value handling, outlier deletion, and F-test feature screening were executed "
                        "on the full 2,738-row dataset before cross-validation splitting ([L1.2]/[L1.3]), "
                        "leaking held-out covariate distributions into model pipelines."
                    ),
                    correct_practice=(
                        "Encapsulate imputation, scaling, outlier rules, and feature selection strictly "
                        "inside training folds within nested site-grouped CV."
                    ),
                    audit_evidence=(
                        "Exp G3 confirms global imputation of missing gamma_v_pct (518 rows) and global "
                        "scaling cause massive R3 Stress shifts (GPR MedianImputer D: delta R2 = +1.1501; "
                        "MLP-Deep StandardScaler D: delta R2 = -3.5333)."
                    ),
                ),
                AnnotationSpec(
                    page=4,
                    category="L2",
                    tag="L2",
                    short_title="Post-Test Threshold Strains (gamma_l, gamma_v) Used as Predictors",
                    needles=(
                        "Elastic threshold (%)",
                        "Strain at the onset of elastic behavior",
                    ),
                    flaw_or_mechanism=(
                        "Elastic threshold strain (gamma_l at G/G0 = 0.98) and volumetric threshold strain "
                        "(gamma_v at Delta u/sigma'0 = 1%) are extracted directly from dynamic RC/CTS tests "
                        "and do not exist prior to laboratory testing ([L2] target-proximal proxy leakage)."
                    ),
                    correct_practice=(
                        "Remove gamma_l and gamma_v from forward surrogates; train exclusively on routine "
                        "pre-test index, void ratio, and consolidation stress parameters."
                    ),
                    audit_evidence=(
                        "Exp B1 (132 complete specimens, 46 sites) shows adding (gamma_l, gamma_v) inflates "
                        "GPR G LOSO-46 R2 from 0.7243 to 0.8100 (0.9993 under R0-10F) and distorts CatBoost "
                        "TreeSHAP (Exp H1: PI drops 4 ranks from 5.1% to 1.4%, rank Spearman rho = 0.524)."
                    ),
                ),
                AnnotationSpec(
                    page=17,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Exponential GPR R2 = 0.9983 Driven by Intra-Curve Interpolation",
                    needles=(
                        "exponential GPR and rational quadratic GPR models stand out with exceptionally high R-squared values of 0.9983 and 0.9980",
                        "R-squared values of 0.9983 and 0.9980",
                    ),
                    flaw_or_mechanism=(
                        "Local kernel interpolators (Exponential/Rational Quadratic GPR) achieve near-unity "
                        "R2 under row-level 10-fold CV by interpolating between adjacent strain points on "
                        "already-seen laboratory curves, plus [L2] (gamma_l, gamma_v) leakage."
                    ),
                    correct_practice=(
                        "Benchmark kernel models against tree ensembles and physics-guided surrogates under "
                        "55-Site LOSO and deduplicated external R3-LAB transfer."
                    ),
                    audit_evidence=(
                        "Exp A & F prove GPR beats ExtraTrees at R0 (p_Holm = 2.92e-09) but is significantly "
                        "outperformed by ExtraTrees and CatBoost-PhysRes-TotalIso at R2 LOSO (p_Holm <= 4.96e-05) "
                        "and externally on PoliTO RC (Ensemble-PhysRes-TotalIso p_Holm = 0.0387)."
                    ),
                ),
                AnnotationSpec(
                    page=23,
                    category="GOOD",
                    tag="GOOD",
                    short_title="Explicit Author Acknowledgment of Site-Clustering Optimism",
                    needles=(
                        "multiple specimens per site introduce correlation, making ordinary k-fold cross-validation optimistic for across-site transportability.",
                        "ordinary k-fold cross-validation optimistic",
                    ),
                    flaw_or_mechanism=(
                        "Fairness note: in Section 5.5, the authors candidly recognize that multi-specimen "
                        "site clustering renders their 10-fold CV optimistic and explicitly call for "
                        "grouped/site-wise nested CV with within-fold preprocessing and conformal UQ."
                    ),
                    correct_practice=(
                        "Follow Section 5.5's recommendation operationally using 55-Site LOSO, 5x3 nested CV, "
                        "and site-disjoint CQR calibration."
                    ),
                    audit_evidence=(
                        "Our study executes this exact recommendation on Facciorusso + Ciancimino + Gaudiosi "
                        "and quantifies the R0 -> R2 rank reversal (Spearman rho = -0.327 on G/Gmax)."
                    ),
                ),
                AnnotationSpec(
                    page=24,
                    category="L1_DUP_UQ",
                    tag="L1.4",
                    short_title="Internal Best-Model Contradiction & Uncalibrated GPR Intervals",
                    needles=(
                        "process model achieved the highest accuracy",
                        "For damping ratio, a rational-quadratic",
                    ),
                    flaw_or_mechanism=(
                        "Section 6 states Rational Quadratic GPR achieved the highest Damping accuracy "
                        "(R2 ~ 0.81), contradicting the Abstract and Table 4 (Bagged Trees R2 = 0.8565). "
                        "Additionally, GPR interval calibration (PICP/MPIW) is never evaluated, and Figure 8 "
                        "mislabels G units as [GPa] instead of [MPa]."
                    ),
                    correct_practice=(
                        "Generate manuscript tables/claims directly from immutable CSVs and calibrate "
                        "heteroscedastic conformal intervals (Scaled/Additive CQR) on disjoint sites."
                    ),
                    audit_evidence=(
                        "Exp D shows homoscedastic/uncalibrated intervals under-cover large strains (>=0.1%), "
                        "whereas Site-Disjoint Scaled CQR improves external PoliTO RC D Winkler score from "
                        "26.3567 to 20.2730 (p_Holm = 1.46e-07)."
                    ),
                ),
            ),
        ),
        # 3. Bhatti et al. (2026)
        PaperSpec(
            paper_id="Bhatti2026",
            citation="Bhatti et al. (2026), Buildings 16(22):4488",
            stem_patterns=("buildings-16-04488", "buildings 16 04488"),
            title_hints=("shallow-foundation settlement prediction: a critical systematic review",),
            annotations=(
                AnnotationSpec(
                    page=17,
                    category="GOOD",
                    tag="GOOD",
                    short_title="Distinguishing Nominal Rows from Effective Independent Units",
                    needles=(
                        "Nominal sample size was especially misleading in curve-based studies.",
                        "effective geotechnical unit is therefore the complete test or scenario, not the individual load step.",
                    ),
                    flaw_or_mechanism=(
                        "Verified methodological contribution: exposes how random row splitting on curve-based "
                        "tests leaks adjacent load/strain steps across splits and establishes the evidential "
                        "hierarchy (publication -> provenance -> effective unit -> validation domain)."
                    ),
                    correct_practice=(
                        "Always partition curves by geological site/campaign and report effective independent "
                        "unit counts (sites, specimens) alongside nominal point counts."
                    ),
                    audit_evidence=(
                        "Adopted directly in rc-ml-leakage-audit: 2,863 Facciorusso rows collapse to 164 "
                        "specimens and 55 sites, and 901 harmonized Italian curves reveal 52 cross-archive "
                        "duplicates inflating Gaudiosi R2 by +0.0685 to +0.0775 (Exp E)."
                    ),
                ),
                AnnotationSpec(
                    page=21,
                    category="GOOD",
                    tag="GOOD",
                    short_title="Diagnosing Ordinary CV Failure & Nested Preprocessing Boundaries",
                    needles=(
                        "Ordinary cross-validation can stabilise an estimate within a dataset, but it does not create source independence if related rows, tests or sites occur in several folds.",
                        "Nested cross-validation protects tuning only when preprocessing, duplicate control and feature selection are also confined correctly.",
                    ),
                    flaw_or_mechanism=(
                        "Verified methodological foundation: states that nested CV fails unless preprocessing, "
                        "deduplication, and feature selection are strictly confined inside training folds."
                    ),
                    correct_practice=(
                        "Combine 55-Site LOSO, 5x3 nested site-CV, strictly in-fold scalers/imputers, and "
                        "pre-test feature hygiene."
                    ),
                    audit_evidence=(
                        "Quantified in Exps G2 & G3: outer-test tuning adds up to +0.0517 R2 optimism on MLP "
                        "G/Gmax, while global imputation/scaling shifts R3 Stress D by up to +3.4316 / -3.5333."
                    ),
                ),
                AnnotationSpec(
                    page=32,
                    category="PHYS_OOD",
                    tag="PHYS/OOD",
                    short_title="Qualitative Framework Scope & Shallow-Foundation Domain Gap",
                    needles=(
                        "It is an author-derived evidence framework rather than a validated scoring instrument",
                        "author-derived evidence framework",
                    ),
                    flaw_or_mechanism=(
                        "Scope/limitation note: Bhatti et al. (2026) focus on shallow-foundation settlement "
                        "rather than cyclic dynamic G/Gmax(gamma) and D(gamma) constitutive curves, rely on "
                        "single-reviewer initial screening, and do not re-execute code to quantify leakage."
                    ),
                    correct_practice=(
                        "Operationalize the R0-R5 readiness ladder empirically with executable multi-layer "
                        "ablation audits, physical sweeps, and conformal calibration metrics."
                    ),
                    audit_evidence=(
                        "rc-ml-leakage-audit extends RL0-RL5 to dynamic soils across 901 empirical curves, "
                        "showing CatBoost-PhysRes-TotalIso reaches RL4 external transfer with 0.00% monotone "
                        "violations and RL5 G0_lab/G0_field = 0.359 attenuation disclosure."
                    ),
                ),
                AnnotationSpec(
                    page=33,
                    category="GOOD",
                    tag="GOOD",
                    short_title="R0-R5 Engineering-Readiness Ladder (RL0-RL5 Benchmark Blueprint)",
                    needles=(
                        "Grouped cross-validation or leave-one-group-out evaluation, with complete groups withheld from model development.",
                    ),
                    flaw_or_mechanism=(
                        "Verified best practice: defines R2 (grouped/site holdout) and R3 (fixed pipeline "
                        "tested on genuinely separate physical sources) as prerequisites for deployment claims."
                    ),
                    correct_practice=(
                        "Evaluate dynamic soil surrogates across R0 -> R1 -> R2 LOSO -> R3 OOD -> R3-LAB "
                        "frozen external transfer."
                    ),
                    audit_evidence=(
                        "Mapped in manuscript/rc_ml_model_info_sheet.md: CatBoost-PhysRes-TotalIso attains "
                        "RL2 (0.9728 G/Gmax, 0.8532 D) and RL4 (PoliTO RC 0.9408/0.6665; CDSDSS 0.8939/0.8238)."
                    ),
                ),
                AnnotationSpec(
                    page=35,
                    category="GOOD",
                    tag="GOOD",
                    short_title="15-Item Minimum Reporting Standard (Uncertainty & Physics)",
                    needles=(
                        "Calling RMSE/U95/β an interval",
                        "6. Split and resampling unit",
                    ),
                    flaw_or_mechanism=(
                        "Verified reporting standard: distinguishes true calibrated predictive intervals "
                        "(empirical coverage) from point RMSE and requires physical consistency checks."
                    ),
                    correct_practice=(
                        "Report strain-stratified PICP, MPIW, and Winkler scores alongside physical "
                        "monotonicity rates and stress/plasticity sweeps."
                    ),
                    audit_evidence=(
                        "Operationalized in Exps D & H2: Scaled CQR achieves 0.949 95% G/Gmax PICP with "
                        "0.111 small/large sharpness ratio and 0.00% bound violations."
                    ),
                ),
            ),
        ),
        # 4. Borderon, Dufour & Régnier (2025, Geotechnics)
        PaperSpec(
            paper_id="Borderon2025_Geotechnics",
            citation="Borderon, Dufour & Régnier (2025), Geotechnics 5(3):61",
            stem_patterns=("exploring database quality through shapley values",),
            title_hints=("exploring database quality through shapley values", "geotechnics 2025, 5, 61"),
            annotations=(
                AnnotationSpec(
                    page=7,
                    category="L1_SEL_PREP",
                    tag="L1.2",
                    short_title="Pre-Split Global z-Score > 3 Outlier & Curve Jump Pruning",
                    needles=(
                        "Thus, the outliers were detected and removed using the z-score method, eliminating specimens with a z-score greater than 3.",
                        "eliminating specimens with a z-score greater than 3",
                    ),
                    flaw_or_mechanism=(
                        "Global z-score > 3 outlier removal, dropping tests with <6 points, and deleting "
                        "tests with consecutive G/Gmax rises > 0.075 were applied to the combined databases "
                        "BEFORE holding out the 20% test set, inducing [L1.2] preprocessing leakage and "
                        "[L3.3] optimistic test-curve selection bias."
                    ),
                    correct_practice=(
                        "Leave test curves completely unfiltered by global distribution statistics and enforce "
                        "monotonicity at inference via PhysRes-TotalIso rather than pruning noisy test curves."
                    ),
                    audit_evidence=(
                        "Exp G3 shows global preprocessing causes large R3 Stress R2 swings, while "
                        "PhysRes-TotalIso preserves 0.00% curve violations on all Facciorusso, PoliTO, "
                        "CDSDSS, and Gaudiosi curves without dropping difficult curves."
                    ),
                ),
                AnnotationSpec(
                    page=9,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Unspecified 20% Test-Split Unit & Unaudited Cross-DB Overlap",
                    needles=(
                        "Finally, a test dataset comprising 20% of each database was created and remained constant across all tests for calculating Shapley values",
                        "test dataset comprising 20% of each database",
                    ),
                    flaw_or_mechanism=(
                        "The paper omits whether the 20% test split is row-, test-, or site-grouped, and "
                        "never deduplicates shared UNIFI or Central Italy microzonation specimens across "
                        "Facciorusso, Ciancimino, and Gaudiosi (Section 2)."
                    ),
                    correct_practice=(
                        "Split strictly by geological site (R2 LOSO) and perform deterministic coordinate, "
                        "depth, plasticity, and curve-similarity deduplication before Shapley valuation."
                    ),
                    audit_evidence=(
                        "Exp E detects 52 cross-archive duplicates entering Gaudiosi (11 Fac + 41 Cian; "
                        "42 FG duplicates). Under pooled Fac+Cian FG (395) training, XGBoost achieves "
                        "inflated R2 = 0.9871 (G/Gmax) and 0.7562 (D) on duplicates vs. 0.9186 and 0.6788 "
                        "on 275 clean FG curves (delta R2 = +0.0685 / +0.0775)."
                    ),
                ),
                AnnotationSpec(
                    page=11,
                    category="L2",
                    tag="L2",
                    short_title="Lab G/Gmax Supplied as Predictor for Damping Ratio D",
                    needles=(
                        "for predicting damping ratio D, one scenario incorporated the six variables plus G/Gmax as an additional feature (seven inputs)",
                        "six variables plus G/Gmax as an additional feature",
                    ),
                    flaw_or_mechanism=(
                        "Using laboratory-measured G/Gmax as an input feature to predict D introduces [L2] "
                        "target-proximal leakage because both properties come from the same cyclic test loop."
                    ),
                    correct_practice=(
                        "Remove G/Gmax from damping feature sets and train strictly on pre-test index and "
                        "consolidation inputs."
                    ),
                    audit_evidence=(
                        "Exp B2 & H1 prove lab G/Gmax captures 49.7% (#1) of CatBoost damping TreeSHAP "
                        "attribution and inflates R2 LOSO (0.8500 -> 0.8811). Even with [L2] leakage, "
                        "Borderon's D R2 reaches only 0.779 (Table A1), whereas clean CatBoost-PhysRes-TotalIso "
                        "reaches 0.8532 on 55-Site LOSO."
                    ),
                ),
                AnnotationSpec(
                    page=12,
                    category="L1_DUP_UQ",
                    tag="L1.4",
                    short_title="Text vs. Table A1 Reporting Discrepancy (0.97 vs. 0.958) & No UQ",
                    needles=(
                        "Thus, the best R2 with a value of 0.97, for the prediction of G/Gmax, is obtained by using only the two highest quality datasets",
                        "best R2 with a value of 0.97, for the prediction of G/Gmax",
                    ),
                    flaw_or_mechanism=(
                        "Section 5.2 reports best G/Gmax R2 = 0.97, contradicting Appendix Table A1 (p.14, "
                        "Ciancimino + Facciorusso = 0.958). No MAE/RMSE, cluster CIs, or conformal prediction "
                        "intervals are reported, and code is only 'available upon request'."
                    ),
                    correct_practice=(
                        "Auto-generate tables and text from a single verified result artifact (seed=42) "
                        "including MAE, site-cluster bootstrap CIs, and conformal UQ."
                    ),
                    audit_evidence=(
                        "In rc-ml-leakage-audit, all metrics are tracked with 2,000 site-cluster BCa CIs: "
                        "CatBoost-PhysRes-TotalIso reaches G/Gmax R2 = 0.9728 [0.9636, 0.9792] internally "
                        "and transfers cleanly to 275 deduplicated Gaudiosi FG curves (0.9255)."
                    ),
                ),
                AnnotationSpec(
                    page=13,
                    category="GOOD",
                    tag="GOOD",
                    short_title="Controlled Label-Noise Perturbation Check on Shapley Quality",
                    needles=(
                        "a perturbation analysis was performed by introducing artificial noise in the output variable G/Gmax",
                        "Gaussian noise with a standard deviation σnoise = 0.1",
                    ),
                    flaw_or_mechanism=(
                        "Fairness note: Section 5.3 performs a well-structured sanity check adding Gaussian "
                        "target noise (sigma = 0.1) to verify Shapley valuations respond to label degradation "
                        "(and Section 5.2 thoughtfully documents FVD vs. SSV damping scatter)."
                    ),
                    correct_practice=(
                        "Combine such database-valuation checks with automated cross-archive curve "
                        "deduplication and apparatus stratification (RC vs. CDSDSS; FVD vs. HPB vs. RF)."
                    ),
                    audit_evidence=(
                        "Exp E confirms apparatus and reduction-method stratification on PoliTO RC (RF D MAE "
                        "1.43-1.52%, HPB 1.75-1.84%, FVD 2.63-2.76%) and UniRoma1 CDSDSS (D R2 = 0.8238)."
                    ),
                ),
            ),
        ),
        # 5. Gatto et al. (2024) — main1.pdf / main۲.pdf
        PaperSpec(
            paper_id="Gatto2024",
            citation="Gatto, Castelli, Lentini & Montrasio (2024), Soil Dyn. Earthq. Eng. 187:109009",
            stem_patterns=("main1", "main2", "main", "ai-driven predictions"),
            title_hints=("ai-driven predictions of the dynamic properties of fine-grained soils in south italy",),
            annotations=(
                AnnotationSpec(
                    page=2,
                    category="GOOD",
                    tag="GOOD",
                    short_title="Strict Pre-Test Input Governance (No Threshold or G/Gmax Leakage)",
                    needles=(
                        "based on strain level, PI, OCR and p’0 - all inputs derived from traditional geotechnical characterisation preceding the definition of the geotechnical model.",
                        "all inputs derived from traditional geotechnical characterisation",
                    ),
                    flaw_or_mechanism=(
                        "Fairness note: unlike Lendo-Siwicka (2023), Almarzooqi (2025), and Borderon (2025), "
                        "this study restricts predictors exclusively to pre-test variables (gamma, PI, p'0, OCR) "
                        "without [L2] threshold strains or lab G/Gmax."
                    ),
                    correct_practice=(
                        "Maintain this strict pre-test input discipline while also measuring OCR directly "
                        "(or auditing empirical Kootahi-Mayne OCR estimation errors)."
                    ),
                    audit_evidence=(
                        "Exp B1/B2/H1 confirm pre-test restriction is mandatory for deployable surrogates "
                        "and undistorted TreeSHAP attributions."
                    ),
                ),
                AnnotationSpec(
                    page=7,
                    category="L1_SEL_PREP",
                    tag="L1.2",
                    short_title="Global Min-Max Normalization Fitted Across Entire Dataset Pre-Split",
                    needles=(
                        "where Imin and Imax are the extreme values of the dataset reported in Table 2. The database was finally partitioned into training and test dataset.",
                        "Imin and Imax are the extreme values of the dataset reported in Table 2",
                    ),
                    flaw_or_mechanism=(
                        "Eq. (2) computes global [Imin, Imax] across the full dataset (Table 2) BEFORE the "
                        "70:30 train/test split, leaking held-out test extrema into training normalization ([L1.2])."
                    ),
                    correct_practice=(
                        "Split by geological site first, then fit MinMaxScaler/StandardScaler parameters "
                        "exclusively on training folds."
                    ),
                    audit_evidence=(
                        "Exp G3 demonstrates global MinMaxScaler/StandardScaler preprocessing causes severe "
                        "instability on OOD high-stress Damping in neural networks (MLP-Deep MinMaxScaler "
                        "delta R2 = +3.4316; StandardScaler delta R2 = -3.5333)."
                    ),
                ),
                AnnotationSpec(
                    page=7,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Row-Level 70:30 Split on 461/381 Points from 25 Sicilian Specimens",
                    needles=(
                        "A training/test ratio of 70:30 was used in agreement with other studies on similar topic",
                        "training/test ratio of 70:30 was used",
                    ),
                    flaw_or_mechanism=(
                        "The 70:30 random split operates on 461 (G, D) and 381 (G/G0) rows derived from only "
                        "25 specimens across 11 Sicilian sites, allowing points from the same specimen curve "
                        "and borehole to appear in both training and test sets (R0)."
                    ),
                    correct_practice=(
                        "Hold out complete boreholes/sites via Leave-One-Site-Out (R2) rather than splitting "
                        "points randomly along each curve."
                    ),
                    audit_evidence=(
                        "Exp G1 shows feedforward MLPs drop sharply from R0 row-random (MLP-Deep G/Gmax 0.9912, "
                        "D 0.9359) to 55-Site LOSO (0.8883 and 0.7709), proving R0 overstates neural generalization."
                    ),
                ),
                AnnotationSpec(
                    page=8,
                    category="L1_SEL_PREP",
                    tag="L1.1",
                    short_title="Selecting Best Topology Among 1,350 Networks Directly on Test Set",
                    needles=(
                        "a total number of 1350 models were developed.",
                        "total number of 1350 models were developed",
                    ),
                    flaw_or_mechanism=(
                        "Evaluating 1,350 FFN architectures (1-3 layers, 1-50 neurons, 3 activations) and "
                        "selecting the winning topology 'm' at which R2_test is maximum (Tables 3-5) leaks "
                        "the test set directly into architecture selection ([L1.1] test-assisted selection)."
                    ),
                    correct_practice=(
                        "Select network depth, width, and activation strictly inside nested site-grouped CV "
                        "(e.g., 5x3 nested CV) and evaluate on an untouched outer test fold."
                    ),
                    audit_evidence=(
                        "Exp G2 shows choosing best-of-24 MLP configurations on outer test folds inflates "
                        "5-fold Site-CV G/Gmax R2 by +0.0390 (Global-Best) to +0.0517 (Fold-Hacking) over "
                        "5x3 nested CV (0.9151)."
                    ),
                ),
                AnnotationSpec(
                    page=13,
                    category="PHYS_OOD",
                    tag="PHYS/OOD",
                    short_title="Deep FFN Overfitting Collapse (R2_test 0.9 -> 0.1) & Curve Artifacts",
                    needles=(
                        "model accuracy with networks having more than 10 neurons is drastically reduced, with the coefficient of correlation R2 test going from around 0.9 to 0.1",
                        "R2 test going from around 0.9 to 0.1",
                    ),
                    flaw_or_mechanism=(
                        "With only 25 clustered specimens, multi-layer FFNs (>10 neurons) severely overfit "
                        "training points (R2_train > 0.95 while R2_test collapses to 0.1, MSEtest > 1), "
                        "and unconstrained networks provide no strain-monotonicity guarantee or UQ."
                    ),
                    correct_practice=(
                        "Prefer physics-anchored GBDT residuals with total-curve isotonic projection "
                        "(CatBoost-PhysRes-TotalIso) over unconstrained multi-layer MLPs on small tabular cohorts."
                    ),
                    audit_evidence=(
                        "Exp G1 confirms MLP-Deep (64,32) suffers 76.8% (G/Gmax) and 68.3% (D) curve violations "
                        "at R2 LOSO and collapses on R3 Stress (G/Gmax = 0.324, D = -5.554), whereas "
                        "CatBoost-PhysRes-TotalIso maintains 0.00% violations and R3 Stress D = 0.799."
                    ),
                ),
                AnnotationSpec(
                    page=15,
                    category="PHYS_OOD",
                    tag="PHYS/OOD",
                    short_title="External Validation on 3 Facciorusso Curves Reveals Damping Collapse",
                    needles=(
                        "It includes the results of three RC tests on fine-grained soil samples, extracted from the Italian Clay Archive provided by Facciorusso [68].",
                        "tend to underestimate damping at higher values when predicting D.",
                    ),
                    flaw_or_mechanism=(
                        "Fairness + OOD note: testing frozen models on 3 external Facciorusso curves is good "
                        "practice, and honestly exposes external degradation (G MSE 126-242; D MSE 3-12 "
                        "with systematic high-strain damping underestimation) without conformal uncertainty."
                    ),
                    correct_practice=(
                        "Evaluate frozen surrogates on full deduplicated external archives (PoliTO RC 104, "
                        "CDSDSS 127, Clean Gaudiosi 275), restrict G predictions to normalized G/Gmax + field G0, "
                        "and wrap outputs in conformal UQ."
                    ),
                    audit_evidence=(
                        "Exp G1/E confirms MLP-Deep degrades externally on PoliTO RC D (0.4692; 0.3225 PhysRes), "
                        "while Ensemble-PhysRes-TotalIso reaches 0.6690 (PoliTO RC) and 0.8238 (CDSDSS) with "
                        "calibrated Scaled CQR bounds; Exp G0 proves lab G0 underestimates field G0 (0.359x)."
                    ),
                ),
            ),
        ),
        # 6. Bayat et al. (2023)
        PaperSpec(
            paper_id="Bayat2023",
            citation="Bayat et al. (2023), Research Square Preprint (rs-3439807/v1)",
            stem_patterns=("prediction of normalized shear modulus and damping",),
            title_hints=("granular soils over a wide strain range using deep neural network",),
            annotations=(
                AnnotationSpec(
                    page=18,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Row-Level 70/10/20 Split Across 2,844 Points from 118 Curves",
                    needles=(
                        "Out of the 2844 samples that were generated, 1991 (70%) were used for training",
                        "used for validation, and 569 (20%) were used for testing.",
                    ),
                    flaw_or_mechanism=(
                        "Splitting 2,844 points randomly (70/10/20) across rows rather than grouping the 118 "
                        "reconstituted RC/CT curves leaks neighboring strain points of the same curve into "
                        "validation and test sets, inflating DFFNN test R2 to 0.9830 (G/Gmax) and 0.9396 (D)."
                    ),
                    correct_practice=(
                        "Group train/validation/test partitions by complete specimen/test curve (R1) and "
                        "soil mixture/campaign (R2)."
                    ),
                    audit_evidence=(
                        "Exp G1 confirms that moving from R0 row-random to site-disjoint R2 LOSO cuts "
                        "MLP-Deep (64,32) Damping R2 from 0.9359 to 0.7709 (and -5.554 under R3 Stress)."
                    ),
                ),
                AnnotationSpec(
                    page=18,
                    category="GOOD",
                    tag="GOOD",
                    short_title="Train-Only Z-Score Scaling Applied Frozen to Test Set",
                    needles=(
                        "The training dataset was normalized, and the same scale",
                        "was applied to normalize the testing dataset",
                    ),
                    flaw_or_mechanism=(
                        "Fairness note: Z-score mean and standard deviation were computed strictly from the "
                        "training partition and reused on the test set (compliant with Q5)."
                    ),
                    correct_practice=(
                        "Keep this train-only scaling discipline and extend it to EDA correlation checks "
                        "and categorical encoding design."
                    ),
                    audit_evidence=(
                        "Exp G3 validates that train-only scaling prevents the +3.43 / -3.53 R2 OOD shifts "
                        "observed under global scaling."
                    ),
                ),
                AnnotationSpec(
                    page=26,
                    category="L1_SEL_PREP",
                    tag="L1.2",
                    short_title="Full-Dataset Pearson Correlation Matrix & Post-Hoc S-P Encoding",
                    needles=(
                        "Figure 12 shows Pearson's correlation coefficient matrix and the importance of the input variables for the total dataset.",
                        "importance of the input variables for the total dataset",
                    ),
                    flaw_or_mechanism=(
                        "Computing Pearson correlations over the total dataset (including test rows) and "
                        "choosing numeric S-P preparation codes (1, 1.1, 1.2) from observed global trends "
                        "introduces minor [L1.2] EDA/encoding leakage."
                    ),
                    correct_practice=(
                        "Restrict correlation screening, feature engineering, and encoding calibration "
                        "strictly to training folds."
                    ),
                    audit_evidence=(
                        "In rc-ml-leakage-audit, TreeSHAP attributions (Exp H1) and preprocessing (Exp G3) "
                        "are computed strictly out-of-fold on site-disjoint splits."
                    ),
                ),
                AnnotationSpec(
                    page=29,
                    category="PHYS_OOD",
                    tag="PHYS/OOD",
                    short_title="Severe D50 Perturbation Fragility (R2 Collapses 0.982 -> 0.35 at -10%)",
                    needles=(
                        "changes in R2 and MAE for ±10% changes in parameter D50 are asymmetric and are 0.35 and 0.143 for -10% changes",
                        "0.35 and 0.143 for -10% changes",
                    ),
                    flaw_or_mechanism=(
                        "A -10% perturbation in D50 causes combined DFFNN R2 to collapse from 0.982 to 0.35, "
                        "exposing acute neural hyperplane brittleness on single-lab reconstituted mixtures, "
                        "compounded by lack of monotonicity constraints or uncertainty intervals."
                    ),
                    correct_practice=(
                        "Anchor ML predictors to physical constitutive backbones with monotonic projection "
                        "(PhysRes-TotalIso), verify continuous sweeps, and provide calibrated conformal UQ."
                    ),
                    audit_evidence=(
                        "Exp H2 & G1 show unconstrained MLPs exhibit >68% curve violations and OOD collapse, "
                        "whereas CatBoost-PhysRes-TotalIso enforces 0.00% strain violations and halves "
                        "confining-pressure inversions relative to GPR (44.3% -> 18.6%)."
                    ),
                ),
                AnnotationSpec(
                    page=32,
                    category="L1_DUP_UQ",
                    tag="L1.4",
                    short_title="Text vs. Table 4 MAE Discrepancy (0.0761 vs. 0.0181) & Unit Ambiguity",
                    needles=(
                        "the GBR can achieve 0.9746 and 0.0761",
                        "0.9746 and 0.0761",
                    ),
                    flaw_or_mechanism=(
                        "Text reports GBR G/Gmax MAE = 0.0761 while Table 4 immediately below prints 0.0181 "
                        "(a 4.2x discrepancy), and Damping MAE (0.0069) is reported as a dimensionless decimal "
                        "rather than percent without unit labels."
                    ),
                    correct_practice=(
                        "Auto-generate prose and tables from verified CSV logs with explicit units (D in %) "
                        "and prediction interval metrics (PICP, MPIW, Winkler)."
                    ),
                    audit_evidence=(
                        "All rc-ml-leakage-audit tables (Tables 1-4) are programmatically rendered from "
                        "immutable Phase 1-3 CSVs (seed=42) with explicit D (%) units."
                    ),
                ),
            ),
        ),
        # 7. Charles, Gourvenec & Vardy (2023)
        PaperSpec(
            paper_id="Charles2023",
            citation="Charles, Gourvenec & Vardy (2023), Acta Geotechnica 18:5619-5633",
            stem_patterns=("recovering shear stiffness degradation curves",),
            title_hints=("recovering shear stiffness degradation curves from classification data",),
            annotations=(
                AnnotationSpec(
                    page=2,
                    category="L3_2",
                    tag="L3.2",
                    short_title="2,861 Points from 240 Curves / 23 Publications Split Without Grouping",
                    needles=(
                        "total of 240 curves (out of 509 possibilities) were included from 23 original publications, with a total of 2861 data points on the curves.",
                        "240 curves (out of 509 possibilities) were included from 23 original publications",
                    ),
                    flaw_or_mechanism=(
                        "All 2,861 data points originate from 240 granular soil curves across 23 publications, "
                        "creating two clustering levels (intra-curve strain steps and shared publication/site "
                        "series) ignored by subsequent random point splitting."
                    ),
                    correct_practice=(
                        "Group splits by source publication/site (R2) or at minimum complete curve (R1), "
                        "and drop redundant perfectly collinear features (p' and p'/p_a)."
                    ),
                    audit_evidence=(
                        "Exp A & G1 prove row-random R0 splitting masks neural overfitting (MLP-Deep G/Gmax "
                        "0.9912 at R0 -> 0.8883 at R2 LOSO) and induces R0-vs-R2 rank reversal."
                    ),
                ),
                AnnotationSpec(
                    page=2,
                    category="GOOD",
                    tag="GOOD",
                    short_title="Open-Access Dataset & Software Release",
                    needles=(
                        "The filtered and reformulated data set utilised in this study has been made publicly available",
                        "data set utilised in this study has been made publicly available",
                    ),
                    flaw_or_mechanism=(
                        "Fairness note: releasing the curated 240-curve dataset and freeware MATLAB app "
                        "supports transparency and independent re-auditing (Q14 reproducibility)."
                    ),
                    correct_practice=(
                        "Pair open data/code releases with leakage-free grouped splits and nested model "
                        "selection protocols."
                    ),
                    audit_evidence=(
                        "rc-ml-leakage-audit provides deterministic SHA-256 verified data pipelines and "
                        "reproducible Phase 1-3 scripts (seed=42)."
                    ),
                ),
                AnnotationSpec(
                    page=5,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Random 70/15/15 Row-Level Split Across 2,861 Curve Points",
                    needles=(
                        "In this study, 70% of data was assigned to the training set with 15% assigned to each of the testing and validation sets.",
                        "70% of data was assigned to the training set with 15% assigned",
                    ),
                    flaw_or_mechanism=(
                        "Randomly assigning 70/15/15 across individual points distributes adjacent strain "
                        "points from the same degradation curve across training, validation, and test sets."
                    ),
                    correct_practice=(
                        "Enforce complete-curve (R1) and publication/site-disjoint (R2) holdouts."
                    ),
                    audit_evidence=(
                        "On Facciorusso, moving from R0 to R2 LOSO exposes steep accuracy drops and exposes "
                        "algorithm rank reversal (Spearman rho = -0.327 on G/Gmax, Exp F)."
                    ),
                ),
                AnnotationSpec(
                    page=5,
                    category="L1_SEL_PREP",
                    tag="L1.1",
                    short_title="Model Selection & Table 2 MSE Computed Over Both Train + Test Sets",
                    needles=(
                        "All ANNs were generated and trained 25 times, with the lowest mean square error (MSE) result taken. The MSE values are calculated using the both the training and testing subsets.",
                        "MSE values are calculated using the both the training and testing subsets",
                    ),
                    flaw_or_mechanism=(
                        "Selecting the best of 25 training restarts using MSE across BOTH training and testing "
                        "subsets directly leaks the test set into model selection ([L1.1]) and invalidates "
                        "Table 2 MSEs as pure out-of-sample generalization metrics ([L1.4])."
                    ),
                    correct_practice=(
                        "Select restarts/hyperparameters strictly on inner grouped CV validation folds and "
                        "report metrics solely on untouched outer test folds."
                    ),
                    audit_evidence=(
                        "Exp G2 quantifies test-assisted selection across 24 candidates, finding +0.0390 to "
                        "+0.0517 R2 optimism on MLP G/Gmax over clean 5x3 nested site-CV (0.9151)."
                    ),
                ),
                AnnotationSpec(
                    page=6,
                    category="PHYS_OOD",
                    tag="PHYS/OOD",
                    short_title="Non-Physical Undulations, G/G0 != 1 at Small Strain & Outlier Failure",
                    needles=(
                        "G/G0 at strain 0 is significantly different to 1, or the curve undulates, it will almost certainly be unrepresentative.",
                        "single wildly undulating line of best fit",
                    ),
                    flaw_or_mechanism=(
                        "Unconstrained 12-tanh MLPs exhibit wild undulations and violate small-strain "
                        "G/G0 -> 1 boundary conditions, especially on sparse high-strain and outlier gravels "
                        "(D50 = 70 mm, Fig. 4g); damping ratio D and UQ are omitted."
                    ),
                    correct_practice=(
                        "Use physics-residual anchoring (Darendeli/Oztoprak-Bolton) with specimen-wise PAVA "
                        "projection (PhysRes-TotalIso) to guarantee 0.00% strain-monotonicity violations."
                    ),
                    audit_evidence=(
                        "Exp A2 & G1 show unconstrained MLPs violate curve monotonicity on 70.1%-76.8% of "
                        "R2 LOSO G/Gmax curves, whereas PhysRes-TotalIso enforces 0.00% violations across "
                        "R1-R3 and external cohorts with zero MAE cost (p_Holm = 1.0000)."
                    ),
                ),
                AnnotationSpec(
                    page=3,
                    category="L2",
                    tag="L2",
                    short_title="Test-Derived Lab G0 Used as Input Predictor for G/G0",
                    needles=(
                        "G0 likewise has a very large range.",
                        "assess the eight input parameters considered in this study",
                    ),
                    flaw_or_mechanism=(
                        "Laboratory-measured small-strain stiffness G0 (alongside perfectly collinear p0 and "
                        "p0/pa) is fed as an input predictor to recover G/G0(gamma). Because lab G0 is "
                        "measured in the dynamic element/RC test itself and suffers severe sampling "
                        "disturbance attenuation relative to field G0, including it creates [L2] proxy leakage."
                    ),
                    correct_practice=(
                        "Restrict G/Gmax(gamma) predictors strictly to pre-test classification and stress "
                        "parameters (e, Id, D50, Uc, p', OCR, gamma) and couple normalized curves exclusively "
                        "with in-situ Vs-derived G0_field."
                    ),
                    audit_evidence=(
                        "Exps B1/B2 demonstrate post-test RC inputs inflate accuracy and distort TreeSHAP, "
                        "while Exp G0 (N = 55 paired Ciancimino tests) shows G0_lab / G0_field = 0.359 "
                        "(median 0.291, 96.4% lab < field, mean gap 198.6 MPa)."
                    ),
                ),
            ),
        ),
        # 8. Wu et al. (2023) — jmse-11-00249-v2-1.pdf
        PaperSpec(
            paper_id="Wu2023",
            citation="Wu, Wang, Qin & Yang (2023), J. Mar. Sci. Eng. 11(2):249",
            stem_patterns=("jmse-11-00249", "jmse 11 00249"),
            title_hints=("intelligent model for dynamic shear modulus and damping ratio of undisturbed marine clay",),
            annotations=(
                AnnotationSpec(
                    page=3,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Only 27 Specimens from 4 Boreholes (Omitted Soil Index Inputs)",
                    needles=(
                        "capture the clay samples from four boreholes at the locations indicated in Figure 1.",
                        "A total of 27 marine clay samples were used for this study",
                    ),
                    flaw_or_mechanism=(
                        "All RC curves come from just 27 specimens across 4 offshore boreholes (17 Bohai Bay, "
                        "10 Hangzhou Bay). Using only 2 inputs (H(sigma_m), gamma) while omitting PI, e0, OCR, "
                        "and w prevents cross-formation generalization and makes row splits pure borehole memorization."
                    ),
                    correct_practice=(
                        "Hold out complete boreholes/geological sites (R2 LOSO) and train on routine pre-test "
                        "index and consolidation covariates (PI, LL, e0, p', OCR, gamma)."
                    ),
                    audit_evidence=(
                        "On Facciorusso (164 specimens, 55 sites), moving from R0 row-random to 55-Site LOSO "
                        "(R2) drops GPR Damping R2 from 0.962 to 0.766 and MLP-Deep D from 0.936 to 0.771."
                    ),
                ),
                AnnotationSpec(
                    page=4,
                    category="L1_DUP_UQ",
                    tag="DATA",
                    short_title="Table 2 Duplicate w(%) and PI Columns Across All HZ1-HZ10 Specimens",
                    needles=(
                        "Table 2. Representative physical parameters of the marine clays.",
                        "Representative physical parameters of the marine clays",
                    ),
                    flaw_or_mechanism=(
                        "In Table 2, every Hangzhou Bay specimen (HZ1-HZ10) contains identical copied values "
                        "in both the Water Content (w/%) and Plasticity Index (PI) columns (15.52, 15.64, "
                        "14.37, ..., 14.08), indicating a data-entry reporting error; code and data are closed."
                    ),
                    correct_practice=(
                        "Validate tabular archives programmatically, hash raw inputs with SHA-256, and "
                        "release open data/code for independent verification."
                    ),
                    audit_evidence=(
                        "In rc-ml-leakage-audit, all raw archives are SHA-256 verified (Q1) and manuscript "
                        "tables are auto-generated directly from immutable Phase 1-3 CSVs (seed=42)."
                    ),
                ),
                AnnotationSpec(
                    page=6,
                    category="L1_SEL_PREP",
                    tag="L1.2",
                    short_title="Ambiguous Global Dataset Normalization Before Splitting",
                    needles=(
                        "(2) Initial process: normalize the data set, and initialize the connection weights and thresholds to 1.",
                        "normalize the data set, and initialize",
                    ),
                    flaw_or_mechanism=(
                        "Step (2) instructs 'normalize the data set' globally without specifying that scaling "
                        "statistics were fitted strictly on the training partition after splitting ([L1.2])."
                    ),
                    correct_practice=(
                        "Split strictly by borehole/site first, then fit normalization scalers exclusively "
                        "on training folds."
                    ),
                    audit_evidence=(
                        "Exp G3 demonstrates global StandardScaler/MinMaxScaler preprocessing causes extreme "
                        "R3 high-stress OOD swings in neural Damping models (+3.4316 / -3.5333 R2)."
                    ),
                ),
                AnnotationSpec(
                    page=7,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Intra-Curve & Intra-Borehole ~70/30 Split Across All 27 Specimens",
                    needles=(
                        "In this study, about 70.7% of the experimental measurements from Bohai Bay and 70.0% of the experimental measurements from Hangzhou Bay were used as training data;",
                        "70.7% of the experimental measurements from Bohai Bay",
                    ),
                    flaw_or_mechanism=(
                        "Partitioning ~70%/30% of individual measurement points within each bay places test "
                        "points from all 27 specimens (BH1-BH17 and HZ1-HZ10, confirmed in Figs. 8-9 and 12-13) "
                        "into the prediction set, leaking adjacent strain steps of every curve across splits."
                    ),
                    correct_practice=(
                        "Withhold entire boreholes/sites (R2 LOSO) or at minimum entire specimen curves (R1) "
                        "so no curve straddles training and prediction sets."
                    ),
                    audit_evidence=(
                        "Exps A & G1 show row-random R0 splitting masks severe neural OOD collapse (MLP-Deep "
                        "D drops from 0.9359 at R0 to 0.7709 at R2 LOSO and -5.554 at R3 Stress, 68.3% viol.)."
                    ),
                ),
                AnnotationSpec(
                    page=8,
                    category="L1_SEL_PREP",
                    tag="L1.1",
                    short_title="Hidden-Neuron Count n Selected Directly on Prediction (Test) Set",
                    needles=(
                        "The prediction performance of the trained, intelligent model with different n values is shown in Figure 7.",
                        "comparing the predicted and measured data in the prediction set",
                    ),
                    flaw_or_mechanism=(
                        "Sweeping hidden-layer neuron counts n in [3, 18] directly on the prediction (test) set "
                        "(Fig. 7) to pick n = 8 (Section 4.1) constitutes [L1.1] test-assisted model selection, "
                        "with zero monotonicity constraints or conformal UQ."
                    ),
                    correct_practice=(
                        "Tune architecture hyperparameters inside nested site-grouped inner CV (5x3), keep "
                        "outer test folds locked, and enforce PhysRes-TotalIso + conformal UQ."
                    ),
                    audit_evidence=(
                        "Exp G2 proves outer-test hyperparameter selection inflates MLP G/Gmax by +0.0390 to "
                        "+0.0517 R2 (+0.0082 on D Fold-Hacking) relative to clean 5x3 nested site-CV."
                    ),
                ),
            ),
        ),
        # 8. Borderon, Régnier & Dufour (2026b slides) — regnier.pdf
        PaperSpec(
            paper_id="Borderon2026_Slides",
            citation="Borderon, Régnier & Dufour (2026b), MLSIM 2026 Slides / SDEE Accepted",
            stem_patterns=("regnier", "borderon"),
            title_hints=("prediction of shear modulus for clayey soils using ensemble machine learning",),
            annotations=(
                AnnotationSpec(
                    page=12,
                    category="L1_SEL_PREP",
                    tag="L1.2",
                    short_title="Pre-Split Global z-Score > 3 & Non-Monotonic Curve Removal",
                    needles=(
                        "Remove test with z-score >3",
                        "Remove test with a rise greater than 0.075",
                    ),
                    flaw_or_mechanism=(
                        "Inherits pre-split global z-score > 3 pruning, <6 point removal, and >0.075 rise "
                        "filtering across Facciorusso + Ciancimino prior to train/test splitting ([L1.2] "
                        "preprocessing leakage & [L3.3] optimistic test filtering)."
                    ),
                    correct_practice=(
                        "Keep test curves unscreened by global dataset statistics and enforce monotonic "
                        "curves via PhysRes-TotalIso inference projection."
                    ),
                    audit_evidence=(
                        "Exp G3 shows global preprocessing causes severe OOD R2 instability, whereas "
                        "CatBoost-PhysRes-TotalIso achieves 0.00% violations on all unpruned test curves."
                    ),
                ),
                AnnotationSpec(
                    page=13,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Test-Level 80/20 Grouping Without Site/Borehole Disjointness",
                    needles=(
                        "80/20 split by laboratory test (no leakage between train and test)",
                        "80/20 split by laboratory test",
                    ),
                    flaw_or_mechanism=(
                        "Grouping by laboratory test (R1) prevents intra-curve point leakage (R0), but still "
                        "allows sequential stress stages or multiple specimens from the same geological site "
                        "(e.g., Ciancimino 126-131_UNIROMA1; Facciorusso 90 sites) across train and test."
                    ),
                    correct_practice=(
                        "Partition strictly by geological site/borehole (R2 LOSO) and include joint "
                        "prediction of damping ratio D (omitted in this presentation)."
                    ),
                    audit_evidence=(
                        "On Facciorusso (164 curves, 55 sites), R1 specimen-GKF still overestimates CatBoost "
                        "D (0.880 vs. 0.850 R2 LOSO) and GPR (0.799 vs. 0.766 LOSO)."
                    ),
                ),
                AnnotationSpec(
                    page=13,
                    category="GOOD",
                    tag="GOOD",
                    short_title="Pre-Test Feature Hygiene, SHAP Consistency & 3-Fold Inner Tuning",
                    needles=(
                        "3-fold CV for hyperparameter tuning (+0.3% only)",
                        "9 inputs: Z, σ, ρ, PI, LL, w, e₀, γ + USCS class → G/Gmax",
                    ),
                    flaw_or_mechanism=(
                        "Fairness note: cleanly avoids [L2] leakage by predicting G/Gmax from pre-test "
                        "features only, tunes inside 3-fold CV on training data (+0.3%), and checks physical "
                        "SHAP trends (Slide 16: sigma' and LL/PI ordering consistent with Vucetic & Dobry)."
                    ),
                    correct_practice=(
                        "Extend this discipline to site-disjoint outer CV, damping ratio D, and monotonic "
                        "curve guarantees (XGBoost still violates monotonicity on 70.7% of R2 curves)."
                    ),
                    audit_evidence=(
                        "Table 1 shows unconstrained XGBoost violates G/Gmax monotonicity on 70.7% of R2 "
                        "LOSO curves, eliminated (0.0%) by PhysRes-TotalIso."
                    ),
                ),
                AnnotationSpec(
                    page=18,
                    category="L1_DUP_UQ",
                    tag="L1.4",
                    short_title="Homoscedastic Constant 68% Laplacian Interval (-0.056 / +0.037)",
                    needles=(
                        "Residuals: Laplacian,",
                        "Constant 68% interval",
                    ),
                    flaw_or_mechanism=(
                        "A constant homoscedastic 68% interval (-0.056 / +0.037 across G/Gmax in [0, 0.963]) "
                        "grossly over-widens near-linear small strains (<1e-3%) while under-covering large "
                        "nonlinear strains (>=0.1%). (Slide 20 rightly notes strain-dependent UQ as future work.)"
                    ),
                    correct_practice=(
                        "Replace constant parametric bands with 3-way site-disjoint heteroscedastic "
                        "Conformalized Quantile Regression (Scaled CQR for G/Gmax; Additive CQR for internal D)."
                    ),
                    audit_evidence=(
                        "Exp D proves Site-Disjoint Laplacian Constant Band miscalibrates (95% G/Gmax PICP "
                        "0.900; 68% 0.723), whereas Site-Disjoint Scaled CQR sharpens 68% <1e-3% MPIW 5.7x "
                        "(0.0042 vs. 0.0239, Winkler 0.1029 vs. Fixed 0.1189, p_Holm = 0.0001)."
                    ),
                ),
                AnnotationSpec(
                    page=19,
                    category="L1_DUP_UQ",
                    tag="L1.4",
                    short_title="Claimed 'Fully Independent' Gaudiosi Test Set Contains 52 Duplicates",
                    needles=(
                        "Fully independent: not used for training",
                        "Gaudiosi database: 180 laboratory tests",
                    ),
                    flaw_or_mechanism=(
                        "While Gaudiosi was not placed in the training folder, no cross-archive deduplication "
                        "was executed against the Facciorusso + Ciancimino training pool, leaving overlapping "
                        "microzonation and university records in the external benchmark."
                    ),
                    correct_practice=(
                        "Run automated coordinate, depth, plasticity, and curve-similarity deduplication "
                        "across all archives and report external R2 strictly on the zero-overlap cohort."
                    ),
                    audit_evidence=(
                        "Exp E identifies 52 duplicate pairs entering Gaudiosi (11 Fac + 41 Cian; 42 FG "
                        "duplicates). Under pooled Fac+Cian FG (395) training, XGBoost scores R2 = 0.9871 "
                        "on duplicates vs. 0.9186 on 275 clean FG curves (delta R2 = +0.0685)."
                    ),
                ),
            ),
        ),
        # 9. Huang et al. (2023)
        PaperSpec(
            paper_id="Huang2023",
            citation="Huang, Wang, Xu & Wang (2023), Computers and Geotechnics 162:105688",
            stem_patterns=("yunhan-huang", "huang"),
            title_hints=("small-strain stiffness of soil based on ensemble learning with bayesian",),
            annotations=(
                AnnotationSpec(
                    page=4,
                    category="L3_2",
                    tag="L3.2",
                    short_title="4,314 G/Gmax Points from 211 Specimens & Disturbed Lab Gmax",
                    needles=(
                        "In terms of normalized shear modulus (G/Gmax), 211 soil specimens contributed 4314 data points",
                        "211 soil specimens contributed 4314 data points",
                    ),
                    flaw_or_mechanism=(
                        "211 specimens generate 4,314 G/Gmax rows (~20 strain steps per curve), and 220 "
                        "specimens generate 1,026 Gmax stress steps; also treats disturbed lab Gmax (MPa) "
                        "as directly deployable without auditing field Vs attenuation."
                    ),
                    correct_practice=(
                        "Group CV/test splits by specimen and site/campaign, and restrict ML surrogates to "
                        "normalized G/Gmax paired with in-situ Vs-derived G0_field."
                    ),
                    audit_evidence=(
                        "Exp G0 on paired Ciancimino tests (N = 55) shows G0_lab / G0_field = 0.359 "
                        "(median 0.291, 96.4% lab < field, mean gap 198.6 MPa), prohibiting direct "
                        "deployment of lab Gmax."
                    ),
                ),
                AnnotationSpec(
                    page=7,
                    category="L3_2",
                    tag="L3.2",
                    short_title="Random 70/30 Row-Level Split Across Clustered Curve Points",
                    needles=(
                        "database was randomly separated into the training set and test set, where the training set accounted for 70% of the total data",
                        "randomly separated into the training set and test set",
                    ),
                    flaw_or_mechanism=(
                        "Partitioning 4,314 G/Gmax points randomly at the row level distributes adjacent "
                        "strain steps from the exact same specimen curve across training and test sets, "
                        "inflating XGBoost G/Gmax R2 to 0.994."
                    ),
                    correct_practice=(
                        "Hold out entire geological sites/campaigns (R2 LOSO) or specimens (R1) so no "
                        "curve straddles train and test."
                    ),
                    audit_evidence=(
                        "On Facciorusso, XGBoost G/Gmax drops from 0.990 (R0) to 0.971 (R2 LOSO) and "
                        "0.9501 (external PoliTO RC), and 0.8894 (UniRoma1 CDSDSS)."
                    ),
                ),
                AnnotationSpec(
                    page=7,
                    category="L1_SEL_PREP",
                    tag="L1.1",
                    short_title="Test-Set Feedback Loop into Bayesian Optimization & Muddled CV",
                    needles=(
                        "In the training progress, the test set of data was randomly divided into four parts using a 4-fold cross-validation (CV) method.",
                        "otherwise, the progress would be returned to the phase of training.",
                    ),
                    flaw_or_mechanism=(
                        "Section 4.3 and Fig. 6 explicitly describe running 4-fold CV on 'the test set' and "
                        "returning to Bayesian Optimization whenever test performance fails a termination "
                        "criterion—textbook [L1.1] test-set hyperparameter leakage."
                    ),
                    correct_practice=(
                        "Keep the outer test set strictly locked until final frozen evaluation; perform all "
                        "Bayesian/grid tuning strictly inside inner site-grouped CV (5x3 nested CV)."
                    ),
                    audit_evidence=(
                        "Exp G2 confirms outer-test hyperparameter selection across 24 candidates inflates "
                        "XGBoost 5-fold Site-CV Damping R2 by +0.0115 (Global-Best) to +0.0154 (Fold-Hacking)."
                    ),
                ),
                AnnotationSpec(
                    page=8,
                    category="L1_DUP_UQ",
                    tag="L1.4",
                    short_title="RF and XGBoost Evaluated on Different Random Train/Test Splits",
                    needles=(
                        "attributed to the process of random selection used to generate training and test sets, which resulted in different sets being utilized in the results simulated by the Random Forest (RF) and XGBOOST models.",
                        "different sets being utilized in the results simulated by the Random Forest (RF) and XGBOOST",
                    ),
                    flaw_or_mechanism=(
                        "Evaluating Random Forest and XGBoost on DIFFERENT random train/test partitions "
                        "invalidates head-to-head algorithm comparisons (unmatched comparators), while "
                        "damping ratio D and conformal UQ are omitted."
                    ),
                    correct_practice=(
                        "Evaluate all models on identical frozen site-disjoint folds and apply paired "
                        "site-cluster Wilcoxon tests with Holm-Bonferroni correction."
                    ),
                    audit_evidence=(
                        "Under matched 55-Site LOSO (Exps A & F), ExtraTrees (0.975 G/Gmax, 0.858 D) and "
                        "CatBoost-PhysRes-TotalIso (0.973, 0.853) match or outperform XGBoost (0.971, 0.839)."
                    ),
                ),
                AnnotationSpec(
                    page=10,
                    category="PHYS_OOD",
                    tag="PHYS/OOD",
                    short_title="Unconstrained XGBoost Noise Overfitting & Sparse OCR (5% OCR > 1)",
                    needles=(
                        "only 5% of the data points being from overly consolidated soil with OCR > 1",
                        "tendency of the XGBOOST model to overfit and potentially learn to fit the data noise",
                    ),
                    flaw_or_mechanism=(
                        "Section 5.2 acknowledges XGBoost overfits noise (forcing post-hoc hyperbolic refits "
                        "in Section 5.3) and 95% NC dominance (OCR=1) zeroes out OCR importance; moreover, "
                        "unconstrained XGBoost provides no built-in monotonicity guarantee."
                    ),
                    correct_practice=(
                        "Embed the analytical backbone during training via unconstrained residual learning "
                        "+ total-curve isotonic projection (PhysRes-TotalIso) rather than post-hoc curve refits."
                    ),
                    audit_evidence=(
                        "Unconstrained XGBoost violates curve monotonicity on 70.7% (G/Gmax) and 80.5% (D) "
                        "of R2 LOSO curves (Table 1), whereas XGBoost-PhysRes-TotalIso guarantees 0.00% "
                        "violations and improves D over MonoResid (p_Holm = 0.0004)."
                    ),
                ),
            ),
        ),
    ]


def match_pdf_to_spec(pdf_path: Path, specs: Iterable[PaperSpec]) -> PaperSpec:
    """Match a PDF file robustly by normalized stem substring, with Page-1 title fallback."""
    norm_stem = normalize_text(pdf_path.stem)
    specs_list = list(specs)

    # First pass: exact/specific stem substring match (longest pattern first for precision)
    scored: list[tuple[int, PaperSpec]] = []
    for spec in specs_list:
        for pat in spec.stem_patterns:
            norm_pat = normalize_text(pat)
            if norm_pat and norm_pat in norm_stem:
                scored.append((len(norm_pat), spec))
    if scored:
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][1]

    # Second pass: inspect page 1 text
    with fitz.open(pdf_path) as doc:
        page1 = normalize_text(doc[0].get_text("text")) if len(doc) > 0 else ""
    for spec in specs_list:
        for hint in spec.title_hints:
            if normalize_text(hint) in page1:
                return spec

    raise ValueError(f"Could not match PDF file to any PaperSpec: {pdf_path.name}")


def find_quads_on_page(page: fitz.Page, needles: tuple[str, ...]) -> tuple[list[fitz.Quad], str] | None:
    """Search candidate verbatim snippets on a page and return highlight quads + matched needle."""
    flags = fitz.TEXT_DEHYPHENATE | fitz.TEXT_MEDIABOX_CLIP
    for needle in needles:
        quads = page.search_for(needle, quads=True, flags=flags)
        if quads:
            return quads, needle
        # Retry with normalized single spaces in case PDF text extraction has double spaces
        compact = re.sub(r"\s+", " ", needle).strip()
        if compact != needle:
            quads = page.search_for(compact, quads=True, flags=flags)
            if quads:
                return quads, compact
    return None


def annotate_pdf(
    pdf_path: Path,
    out_path: Path,
    spec: PaperSpec,
    strict: bool = True,
) -> dict[str, int]:
    """Apply Model A highlights + popup comments and write to ``out_path``."""
    if pdf_path.resolve() == out_path.resolve():
        raise RuntimeError(f"Refusing to overwrite source PDF: {pdf_path}")

    counts: dict[str, int] = {k: 0 for k in CATEGORIES}
    counts["total"] = 0
    counts["missed"] = 0

    doc = fitz.open(pdf_path)
    try:
        for ann in spec.annotations:
            page_idx = ann.page - 1
            if not (0 <= page_idx < len(doc)):
                msg = f"[{spec.paper_id}] Page {ann.page} out of range (1..{len(doc)}) in {pdf_path.name}"
                if strict:
                    raise IndexError(msg)
                print(f"WARNING: {msg}", file=sys.stderr)
                counts["missed"] += 1
                continue

            page = doc[page_idx]
            hit = find_quads_on_page(page, ann.needles)
            if hit is None:
                # Fallback search on adjacent pages (+/-1) in case of numbering offset
                for delta in (-1, 1):
                    alt_idx = page_idx + delta
                    if 0 <= alt_idx < len(doc):
                        hit = find_quads_on_page(doc[alt_idx], ann.needles)
                        if hit is not None:
                            page = doc[alt_idx]
                            break

            if hit is None:
                msg = (
                    f"[{spec.paper_id}] Could not find any needle on p.{ann.page} of "
                    f"{pdf_path.name}: {ann.needles[0]!r}"
                )
                if strict:
                    raise LookupError(msg)
                print(f"WARNING: {msg}", file=sys.stderr)
                counts["missed"] += 1
                continue

            quads, _matched = hit
            color, subject = CATEGORIES[ann.category]
            comment = format_popup_comment(ann)

            highlight = page.add_highlight_annot(quads)
            highlight.set_colors(stroke=color)
            highlight.set_info(
                title=AUTHOR_TITLE,
                subject=subject,
                content=comment,
            )
            highlight.set_flags(fitz.PDF_ANNOT_IS_PRINT)
            highlight.update(opacity=0.60, blend_mode="Multiply")

            counts[ann.category] += 1
            counts["total"] += 1

        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(out_path, garbage=4, deflate=True)
    finally:
        doc.close()

    return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Apply Model A forensic PDF highlights and popup comments to literature PDFs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("literature_pdfs"),
        help="Directory containing original literature PDFs (read-only).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("annotated_pdfs"),
        help="Directory where <stem>_AUDITED.pdf copies are written.",
    )
    parser.add_argument(
        "--non-strict",
        action="store_true",
        help="Warn instead of failing if any search snippet is not matched.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run automated PDF forensic annotation across all PDFs in input-dir."""
    args = parse_args(argv)
    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir
    strict: bool = not args.non_strict

    if not input_dir.is_dir():
        print(f"ERROR: Input directory does not exist: {input_dir}", file=sys.stderr)
        return 1

    if input_dir.resolve() == output_dir.resolve():
        print("ERROR: output-dir must differ from input-dir to protect originals.", file=sys.stderr)
        return 1

    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"ERROR: No PDF files found in {input_dir}", file=sys.stderr)
        return 1

    specs = build_paper_specs()
    matched_ids: list[str] = []
    grand_total = 0
    grand_missed = 0

    print(f"Annotating {len(pdf_files)} PDFs from '{input_dir}' -> '{output_dir}' (Model A)\n")

    for pdf_path in pdf_files:
        spec = match_pdf_to_spec(pdf_path, specs)
        matched_ids.append(spec.paper_id)
        out_path = output_dir / f"{pdf_path.stem}_AUDITED.pdf"
        counts = annotate_pdf(pdf_path, out_path, spec, strict=strict)
        grand_total += counts["total"]
        grand_missed += counts["missed"]
        print(
            f"[OK] {pdf_path.name}\n"
            f"     Paper   : {spec.citation}\n"
            f"     Output  : {out_path}\n"
            f"     Applied : {counts['total']} highlights "
            f"(L2={counts['L2']}, L3.2={counts['L3_2']}, L1.1/1.2={counts['L1_SEL_PREP']}, "
            f"L1.4/UQ={counts['L1_DUP_UQ']}, PHYS/OOD={counts['PHYS_OOD']}, GOOD={counts['GOOD']}, "
            f"missed={counts['missed']})\n"
        )

    if len(set(matched_ids)) != len(pdf_files):
        print("WARNING: Duplicate PaperSpec match detected across input PDFs.", file=sys.stderr)
        return 2

    print(
        f"Summary: {len(pdf_files)} PDFs annotated, {grand_total} total highlights applied, "
        f"{grand_missed} missed."
    )
    return 0 if grand_missed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
