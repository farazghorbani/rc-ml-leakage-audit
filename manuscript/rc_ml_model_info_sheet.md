# RC-ML Model Info Sheet & Minimum Reporting Checklist

## 1. Audited Reference Architecture Card (`PhysRes-TotalIso + Conformal UQ`, `random_seed = 42`)
| Field | Verified Specification |
| --- | --- |
| **Reference Pipeline** | `PhysRes-TotalIso` (`Darendeli 2001` analytical backbone + unconstrained `CatBoost` / 3-tree `Ensemble` residual + specimen-wise total-curve isotonic projection) paired with `Site-Disjoint Scaled / Additive CQR` |
| **Empirical Data Scope** | 100% laboratory data (`0%` synthetic SRA): `Facciorusso (2020/2021)` `164` specimens / `55` sites (`2,863` $G/G_{\max}$, `2,673` measured $D$), `Ciancimino (2023)` `252` specimens (`PoliTO RC 104`, `UniRoma1 CDSDSS 127`), `Gaudiosi (2023)` `485` curves (`275` deduplicated clean FG) |
| **Internal 55-Site LOSO (R2)** | `CatBoost-PhysRes-TotalIso`: $G/G_{\max}$ $R^2 = 0.9728$ (`95% BCa [0.964, 0.979]`), $D$ $R^2 = 0.8532$ (`[0.711, 0.888]`), `0.00%` curve violations |
| **External R3-LAB Generalization** | `PoliTO RC (104)`: $G/G_{\max}$ $R^2 = 0.9408$, $D = 0.6665$; `UniRoma1 CDSDSS (127)`: $G/G_{\max}$ $R^2 = 0.8939$, $D = 0.8238$; `Clean Gaudiosi (275)`: $G/G_{\max}$ $R^2 = 0.9255$, $D = 0.6951$ (`0.00%` violations) |
| **Conformal UQ Calibration** | `95%` $G/G_{\max}$ `Scaled CQR`: `PICP = 0.949`, sharpness ratio `0.111`; `95%` $D$ `Additive CQR`: `PICP = 0.943`, `MPIW = 6.108%`; external `PoliTO RC` `95%` $G/G_{\max}$ Winkler `0.3163` vs Fixed `0.3670` |
| **Deployment Boundary (`G0` Gap)** | Normalized $G/G_{\max}$ & $D$ ONLY — paired Ciancimino data ($N = 55$) show $G_{0,\mathrm{lab}}/G_{0,\mathrm{field}} = 0.359$ (`median = 0.291`, `96.4%` lab < field) |

## 2. Bhatti et al. (2026) Empirical Validation Readiness Mapping (`RL0–RL5`)
| Readiness Level | Geotechnical Evaluation Scope | Benchmark Metrics (`CatBoost-PhysRes-TotalIso` vs. Leaked / Black-Box Failure Mode) |
| --- | --- | --- |
| **RL0** (`Leaked`) | Row-random point split (curve leakage) | `GPR` $G/G_{\max}$ $R^2 = 0.998$ (#1) vs. R2 LOSO `0.945` (#11); `[L2]` thresholds inflate `GPR` $G$ to `0.9993` |
| **RL1** (`Specimen-GKF`) | Specimen-grouped 5-fold CV | `CatBoost-PhysRes-TotalIso`: $D$ $R^2 = 0.8846$ (`0.00%` viol.) vs. `CatBoost-PhysRes` `0.8281` |
| **RL2** (`55-Site LOSO`) | Site/borehole-disjoint internal CV | `CatBoost-PhysRes-TotalIso`: $G/G_{\max}$ $R^2 = 0.9728$, $D = 0.8532$ vs. `MLP-Deep` `0.7709` (`68.3%` viol.) |
| **RL3** (`OOD + Physics`) | High stress ($>250$ kPa) & PI ($>30\%$) + sweeps | Cuts $G/G_{\max}$ stress inversions from `44.3%` (`GPR`) to `18.6%` with `0.00%` strain violations |
| **RL4** (`External R3-LAB`) | Zero-duplicate multi-archive & apparatus transfer | `PoliTO RC` ($D = 0.6665$), `CDSDSS` ($D = 0.8238$), `Clean Gaudiosi` ($G/G_{\max} = 0.9255$ vs. dup `0.9871`) |
| **RL5** (`Operational Scope`) | Field-coupling $G_0$ & UQ boundary disclosure | Explicit $G_{0,\mathrm{lab}}/G_{0,\mathrm{field}} = 0.359$ attenuation disclosure + frozen conformal UQ bounds (`0.00%` monotone viol.) |

## 3. Bozorgzadeh & Feng (2024) Three-Phase Geotechnical Evaluation Structure
- **Phase I — Site-Grouped Data-Efficiency & Internal Validation:** `55-Site LOSO` (`R2`), `5x3` nested site-CV (`G2`), and `10`-seed site-count learning curves ($K = 5\text{–}45$ sites, `Exp I`: at $K=5$ external `PoliTO RC` $D$, `CatBoost-PhysRes-TotalIso` $R^2 = 0.637 \pm 0.059$ vs. `GPR` $0.533 \pm 0.081$).
- **Phase II — Physical Manifold, Attribution & Conformal UQ Audit:** Continuous stress/plasticity sweeps (`Exp H2`), out-of-fold TreeSHAP attribution (`Exp H1`), and site-disjoint heteroscedastic conformal intervals (`Exp D`, 95% & 68%).
- **Phase III — Deduplicated Cross-Archive Transfer & Apparatus Stratification:** Zero-overlap cross-database screening (`Exp E`: `52` duplicates isolated before Gaudiosi scoring), stratification across `RC` vs. `CDSDSS` and `FVD`/`HPB`/`RF`, and field-$G_0$ mismatch disclosure (`Exp G0`).

## 4. Kapoor & Narayanan (2023) 21-Question Leakage Audit Checklist (`Q1–Q21`)
| ID | Dimension | Audit Question | Verified Empirical Status (`rc-ml-leakage-audit`, seed=42) |
| --- | --- | --- | --- |
| **Q1** | Data Collection | Is the evaluation data strictly laboratory-measured without synthetic SDE/SRA augmentation? | PASS — 100% empirical (Facciorusso 164, Ciancimino 252, Gaudiosi 485 curves; SHA-256 hashed). |
| **Q2** | Data Collection | Are cross-database overlaps and reprocessed test curves screened before external evaluation? | PASS — 52 cross-archive duplicates detected (11 Fac + 41 Cian in Gaudiosi); deduplicated test cohort=275 FG curves. |
| **Q3** | Data Collection | Are in-situ geophysical properties separated from disturbed laboratory small-strain moduli? | PASS — N=55 paired Ciancimino tests show G0_lab/G0_field = 0.359x (96.4% lab < field); G/Gmax evaluated cleanly. |
| **Q4** | Data Cleaning | Are deterministic backfill / assumed values flagged and excluded from Damping model training? | PASS — 190 backfilled Facciorusso D points isolated (D_is_measured=False); trained on 2,673 measured rows (Exp C: backfilled R2=0.432). |
| **Q5** | Preprocessing | Are scalers fitted strictly within each training fold rather than across train+test? | PASS — Global MinMaxScaler shifts R3 OOD MLP-Deep Damping by +3.4316 R2 (Exp G3). |
| **Q6** | Preprocessing | Are missing values imputed strictly within each training fold (no global KNN/median imputation)? | PASS — 518 missing gamma_v_pct rows and external medians computed strictly from training folds (Exp G3 & E). |
| **Q7** | Train-Test Split | Are correlated strain points from the same RC/CTS specimen kept in the same fold? | PASS — Eliminating R0->R1 split removes GPR selection illusion (G/Gmax R2: 0.998 -> 0.952). |
| **Q8** | Train-Test Split | Are multiple specimens from the same geological site/borehole kept in the same fold (LOSO)? | PASS — 55-Site LOSO (R2): CatBoost-PhysRes-TotalIso R2 = 0.9728 (G/Gmax), 0.8532 (D) vs GPR 0.7657. |
| **Q9** | Train-Test Split | Do training and conformal calibration sets occupy disjoint geological sites? | PASS — 3-way site-disjoint 80/20 proper-train/cal split across 25 repeats x folds (Exp D). |
| **Q10** | Train-Test Split | Is out-of-distribution stress & plasticity generalization audited separately from interpolated CV? | PASS — R3 high stress (>250 kPa) & high PI (>30%): CatBoost-PhysRes-TotalIso R2=0.8532 LOSO, R3 Stress D=0.7991. |
| **Q11** | Feature Hygiene | Are post-test threshold strains (gamma_l, gamma_v) excluded from pre-test surrogates? | PASS — Excluded: adding (gl, gv) under R0 inflates GPR G R2 to 0.9993 vs clean LOSO 0.7243 (Exp B1). |
| **Q12** | Feature Hygiene | Is measured laboratory G/Gmax prohibited as an input when predicting Damping? | PASS — Excluded: lab G/Gmax hijacks 49.7% (#1) TreeSHAP and inflates R2 LOSO to 0.8811 (Exps B2 & H1). |
| **Q13** | Feature Hygiene | Are harmonised external features restricted to jointly measured pre-test index/stress fields? | PASS — External benchmarks use 6 jointly measured COMMON_FEATURES_NO_OCR with explicit OCR/freq prior auditing. |
| **Q14** | Model Selection | Is hyperparameter/topology tuning nested inside site-grouped inner CV (no test-set selection)? | PASS — 5x3 nested CV eliminates [L1.1] Fold-Hacking optimism (+0.0517 MLP G/Gmax, +0.0154 XGB D; Exp G2). |
| **Q15** | Model Selection | Are model comparisons tested against leakage-induced rank reversal? | PASS — R0 vs R2 Spearman rho=-0.327 (G/Gmax); Holm-Wilcoxon confirms reversal (p=3.80e-05; Exp F). |
| **Q16** | Physical Regularization | Are predicted G/Gmax and D curves guaranteed 0.00% strain-monotonic without residual sign traps? | PASS — PhysRes-TotalIso achieves 0.00% curve violations and beats MonoResid on D (p=2.57e-06; zero MAE loss vs Direct p=1.0000). |
| **Q17** | Physical Regularization | Are models audited on continuous confining-stress and plasticity diagnostic sweeps? | PASS — PhysRes-TotalIso cuts confining-stress inversions vs GPR (44.3% -> 18.6% on G/Gmax; Exp H2). |
| **Q18** | Uncertainty Quantification | Do conformal prediction intervals vary heteroscedastically with shear strain cleanly? | PASS — Scaled CQR sharpness ratio=0.111 (95% G/Gmax); beats Fixed externally on D Winkler (p=1.46e-07). |
| **Q19** | Statistical Inference | Are cluster-level confidence intervals & multiple-comparison p-values reported? | PASS — 2,000 site-cluster bootstrap BCa/pct 95% CIs + Holm-Bonferroni Wilcoxon across all families (Exp F). |
| **Q20** | Sample-Size Scaling | Is multi-seed performance evaluated as a function of independent site count K? | PASS — K=5..45 (10 seeds): at K=5 PoliTO D, CatBoost-PhysRes-TotalIso=0.637+/-0.059 vs GPR 0.533+/-0.081. |
| **Q21** | External Generalization | Are cross-apparatus (CDSDSS vs RC) and damping-reduction strata (FVD/HPB/RF) reported separately? | PASS — PoliTO RC G/Gmax=0.9408, CDSDSS G/Gmax=0.8939, Clean Gaudiosi G/Gmax=0.9255 (Exp E). |
