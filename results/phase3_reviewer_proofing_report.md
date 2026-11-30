# Phase 3 Audit Report: Inference, Neural Networks, `[L1.1]`/`[L1.2]`, SHAP, Physical Sweeps & Learning Curves

**Settings:** `random_seed = 42` | `100% empirical laboratory training/evaluation data` | `zero synthetic SRA` | **Phase 1 & 2 CSVs untouched** | **Elapsed:** `13.7 s`

## 0. Verified Raw Data Integrity (SHA-256)
| dataset_key | relative_path | size_bytes | sha256 |
| --- | --- | --- | --- |
| facciorusso_csv | data/facciorusso/italian_clays_cleaned.csv | 369423 | f717fef72b2c9b64472563627673449e3bc212634427ce56c81bcded2622f05c |
| facciorusso_xlsx | data/facciorusso/Italian_Clays_Archive.xlsx | 49985170 | df9402610d3fba7f03ec8f50b19e625e1df468076f76a90fc4755a4bf94024d4 |
| ciancimino_mat | data/ciancimino/Database_Cianciminoetal2022.mat | 141706 | a9a351dca206f778449aba134c1a15a906bd4a783648976794cb4819de08dd24 |
| gaudiosi_zip | data/gaudiosi/MS_STUDIES_G_G0_AND_D_CURVES_WITH_EG-UNIT_ver3.zip | 619490 | 2f6412963345ac7a59f13e60b65c83426e31190e173f766444992250e415a278 |

## 1. Experiment F: Site-Cluster Bootstrap (`2,000` Resamples) & Holm-Wilcoxon Significance
### 1.1 Spearman Rank Reversal Between Rung 0 and Rung 2 (`11` Learned ML Models)
| target | spearman_rho | ci_low_pct | ci_high_pct | p_value |
| --- | --- | --- | --- | --- |
| G_Gmax | -0.3273 | -0.5818 | -0.0270 | 0.3292 |
| Damping_Ratio_pct | 0.3091 | 0.0636 | 0.4545 | 0.3572 |

### 1.2 95% Site-Cluster Bootstrap CIs (`Rung 2 LOSO` & `External PoliTO RC`)
| benchmark | regime | target | model_or_protocol | metric | point_estimate | ci_low_bca | ci_high_bca |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | Exact Darendeli (2001) | r2 | 0.9364 | 0.9014 | 0.9488 |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | Exact Darendeli (2001) | mae | 0.0420 | 0.0389 | 0.0471 |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | GPR | r2 | 0.9455 | 0.9242 | 0.9596 |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | GPR | mae | 0.0359 | 0.0312 | 0.0421 |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | ExtraTrees | r2 | 0.9745 | 0.9676 | 0.9793 |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | ExtraTrees | mae | 0.0220 | 0.0197 | 0.0252 |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | CatBoost | r2 | 0.9734 | 0.9657 | 0.9793 |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | CatBoost | mae | 0.0225 | 0.0201 | 0.0262 |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | CatBoost-PhysRes-TotalIso | r2 | 0.9728 | 0.9636 | 0.9792 |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | CatBoost-PhysRes-TotalIso | mae | 0.0223 | 0.0198 | 0.0262 |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | Ensemble-PhysRes-TotalIso | r2 | 0.9711 | 0.9610 | 0.9782 |
| Facciorusso (55 Sites) | rung2_site_loso | G_Gmax | Ensemble-PhysRes-TotalIso | mae | 0.0229 | 0.0204 | 0.0270 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | Exact Darendeli (2001) | r2 | 0.7694 | 0.7159 | 0.8175 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | Exact Darendeli (2001) | mae | 1.3956 | 1.2500 | 1.5626 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | GPR | r2 | 0.7657 | 0.6176 | 0.8123 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | GPR | mae | 1.2610 | 1.1246 | 1.5046 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | ExtraTrees | r2 | 0.8576 | 0.7542 | 0.8889 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | ExtraTrees | mae | 0.9412 | 0.8385 | 1.1694 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | CatBoost | r2 | 0.8500 | 0.6991 | 0.8850 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | CatBoost | mae | 0.9677 | 0.8538 | 1.2323 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | CatBoost-PhysRes-TotalIso | r2 | 0.8532 | 0.7108 | 0.8884 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | CatBoost-PhysRes-TotalIso | mae | 0.9505 | 0.8437 | 1.2179 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | Ensemble-PhysRes-TotalIso | r2 | 0.8522 | 0.6942 | 0.8881 |
| Facciorusso (55 Sites) | rung2_site_loso | Damping_Ratio_pct | Ensemble-PhysRes-TotalIso | mae | 0.9438 | 0.8353 | 1.2263 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_95 | G_Gmax | Site-Disjoint Fixed / Homoscedastic Conformal | winkler_score | 0.2310 | 0.2039 | 0.3599 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_95 | G_Gmax | Site-Disjoint Additive CQR | winkler_score | 0.2269 | 0.1957 | 0.3462 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_95 | G_Gmax | Site-Disjoint Scaled CQR | winkler_score | 0.2704 | 0.2262 | 0.3829 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_68 | G_Gmax | Site-Disjoint Fixed / Homoscedastic Conformal | winkler_score | 0.1173 | 0.1029 | 0.1465 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_68 | G_Gmax | Site-Disjoint Additive CQR | winkler_score | 0.1021 | 0.0896 | 0.1285 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_68 | G_Gmax | Site-Disjoint Scaled CQR | winkler_score | 0.0985 | 0.0868 | 0.1226 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_95 | Damping_Ratio_pct | Site-Disjoint Fixed / Homoscedastic Conformal | winkler_score | 9.4861 | 8.4798 | 13.0563 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_95 | Damping_Ratio_pct | Site-Disjoint Additive CQR | winkler_score | 9.5469 | 8.4573 | 11.7174 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_95 | Damping_Ratio_pct | Site-Disjoint Scaled CQR | winkler_score | 10.1835 | 8.8701 | 12.1490 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_68 | Damping_Ratio_pct | Site-Disjoint Fixed / Homoscedastic Conformal | winkler_score | 4.2509 | 3.7865 | 5.5338 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_68 | Damping_Ratio_pct | Site-Disjoint Additive CQR | winkler_score | 3.8571 | 3.4781 | 4.9735 |
| Facciorusso UQ (55 Sites) | uq_site_disjoint_68 | Damping_Ratio_pct | Site-Disjoint Scaled CQR | winkler_score | 4.0692 | 3.7321 | 4.7470 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | Exact Darendeli (2001) | r2 | 0.9136 | 0.8886 | 0.9319 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | Exact Darendeli (2001) | mae | 0.0534 | 0.0487 | 0.0591 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | GPR | r2 | 0.9273 | 0.9037 | 0.9428 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | GPR | mae | 0.0483 | 0.0429 | 0.0551 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | ExtraTrees | r2 | 0.9542 | 0.9400 | 0.9643 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | ExtraTrees | mae | 0.0357 | 0.0316 | 0.0407 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | CatBoost | r2 | 0.9447 | 0.9256 | 0.9580 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | CatBoost | mae | 0.0392 | 0.0346 | 0.0453 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | CatBoost-PhysRes-TotalIso | r2 | 0.9408 | 0.9163 | 0.9575 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | CatBoost-PhysRes-TotalIso | mae | 0.0397 | 0.0345 | 0.0463 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | Ensemble-PhysRes-TotalIso | r2 | 0.9449 | 0.9225 | 0.9600 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | G_Gmax | Ensemble-PhysRes-TotalIso | mae | 0.0382 | 0.0333 | 0.0447 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | Exact Darendeli (2001) | r2 | 0.5817 | 0.5026 | 0.6455 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | Exact Darendeli (2001) | mae | 2.4936 | 2.2729 | 2.7401 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | GPR | r2 | 0.6016 | 0.5322 | 0.6596 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | GPR | mae | 2.1703 | 1.9418 | 2.4385 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | ExtraTrees | r2 | 0.6591 | 0.6060 | 0.7044 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | ExtraTrees | mae | 1.9100 | 1.7043 | 2.1335 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | CatBoost | r2 | 0.6582 | 0.6047 | 0.7042 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | CatBoost | mae | 1.9474 | 1.7399 | 2.1815 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | CatBoost-PhysRes-TotalIso | r2 | 0.6665 | 0.6147 | 0.7119 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | CatBoost-PhysRes-TotalIso | mae | 1.9184 | 1.7083 | 2.1475 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | Ensemble-PhysRes-TotalIso | r2 | 0.6690 | 0.6194 | 0.7145 |
| PoliTO RC External (104 Curves) | external_r3lab_polito | Damping_Ratio_pct | Ensemble-PhysRes-TotalIso | mae | 1.9041 | 1.6941 | 2.1342 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_95 | G_Gmax | Frozen Site-Disjoint Fixed Conformal | winkler_score | 0.3670 | 0.2735 | 0.5131 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_95 | G_Gmax | Frozen Site-Disjoint Additive CQR | winkler_score | 0.3259 | 0.2525 | 0.4533 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_95 | G_Gmax | Frozen Site-Disjoint Scaled CQR | winkler_score | 0.3163 | 0.2585 | 0.4502 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_68 | G_Gmax | Frozen Site-Disjoint Fixed Conformal | winkler_score | 0.1973 | 0.1662 | 0.2370 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_68 | G_Gmax | Frozen Site-Disjoint Additive CQR | winkler_score | 0.1586 | 0.1345 | 0.1911 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_68 | G_Gmax | Frozen Site-Disjoint Scaled CQR | winkler_score | 0.1504 | 0.1290 | 0.1798 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_95 | Damping_Ratio_pct | Frozen Site-Disjoint Fixed Conformal | winkler_score | 26.3567 | 22.1745 | 31.9966 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_95 | Damping_Ratio_pct | Frozen Site-Disjoint Additive CQR | winkler_score | 24.1996 | 20.2597 | 29.5112 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_95 | Damping_Ratio_pct | Frozen Site-Disjoint Scaled CQR | winkler_score | 20.2730 | 16.7820 | 25.0144 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_68 | Damping_Ratio_pct | Frozen Site-Disjoint Fixed Conformal | winkler_score | 9.3593 | 8.1871 | 10.5992 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_68 | Damping_Ratio_pct | Frozen Site-Disjoint Additive CQR | winkler_score | 8.9760 | 7.8128 | 10.1930 |
| PoliTO RC External UQ (104 Curves) | external_uq_polito_68 | Damping_Ratio_pct | Frozen Site-Disjoint Scaled CQR | winkler_score | 8.4977 | 7.4227 | 9.6300 |

### 1.3 Paired Two-Sided Wilcoxon Signed-Rank Tests (Holm-Bonferroni Adjusted)
| test_family | regime | target | unit | model_a | model_b | n_pairs | mean_diff_a_minus_b | p_value | p_holm_family | rank_biserial_r | sig_05_holm_family |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| selection_reversal_gpr_vs_peers | rung0_row_random | G_Gmax | site | GPR | ExtraTrees | 55 | -0.0148 | 0.0000 | 0.0000 | -0.9935 | True |
| selection_reversal_gpr_vs_peers | rung0_row_random | G_Gmax | site | GPR | CatBoost | 55 | -0.0059 | 0.0000 | 0.0000 | -0.9442 | True |
| selection_reversal_gpr_vs_peers | rung2_site_loso | G_Gmax | site | GPR | ExtraTrees | 55 | 0.0150 | 0.0000 | 0.0000 | 0.7429 | True |
| selection_reversal_gpr_vs_peers | rung2_site_loso | G_Gmax | site | GPR | CatBoost | 55 | 0.0142 | 0.0000 | 0.0000 | 0.7078 | True |
| selection_reversal_gpr_vs_peers | rung2_site_loso | G_Gmax | site | GPR | CatBoost-PhysRes-TotalIso | 55 | 0.0148 | 0.0000 | 0.0001 | 0.6987 | True |
| selection_reversal_gpr_vs_peers | rung2_site_loso | G_Gmax | site | GPR | Ensemble-PhysRes-TotalIso | 55 | 0.0143 | 0.0000 | 0.0000 | 0.7195 | True |
| selection_reversal_gpr_vs_peers | external_r3lab_polito | G_Gmax | curve | GPR | ExtraTrees | 104 | 0.0119 | 0.0021 | 0.0171 | 0.3469 | True |
| selection_reversal_gpr_vs_peers | external_r3lab_polito | G_Gmax | curve | GPR | CatBoost | 104 | 0.0084 | 0.0202 | 0.0810 | 0.2623 | False |
| selection_reversal_gpr_vs_peers | external_r3lab_polito | G_Gmax | curve | GPR | CatBoost-PhysRes-TotalIso | 104 | 0.0083 | 0.0202 | 0.0810 | 0.2623 | False |
| selection_reversal_gpr_vs_peers | external_r3lab_polito | G_Gmax | curve | GPR | Ensemble-PhysRes-TotalIso | 104 | 0.0097 | 0.0065 | 0.0387 | 0.3077 | True |
| physres_totaliso_vs_monoresid | rung2_site_loso | G_Gmax | site | CatBoost-PhysRes-TotalIso | CatBoost-PhysRes | 55 | -0.0014 | 0.0362 | 0.3258 | -0.3247 | False |
| physres_totaliso_vs_monoresid | rung2_site_loso | G_Gmax | curve | CatBoost-PhysRes-TotalIso | CatBoost-PhysRes | 164 | -0.0022 | 0.0001 | 0.0014 | -0.3506 | True |
| physres_totaliso_vs_monoresid | rung2_site_loso | G_Gmax | site | LightGBM-PhysRes-TotalIso | LightGBM-PhysRes | 55 | -0.0009 | 0.0771 | 0.5396 | -0.2740 | False |
| physres_totaliso_vs_monoresid | rung2_site_loso | G_Gmax | curve | LightGBM-PhysRes-TotalIso | LightGBM-PhysRes | 164 | -0.0021 | 0.0001 | 0.0014 | -0.3483 | True |
| physres_totaliso_vs_monoresid | rung2_site_loso | G_Gmax | site | XGBoost-PhysRes-TotalIso | XGBoost-PhysRes | 55 | -0.0002 | 0.6389 | 1.0000 | -0.0727 | False |
| physres_totaliso_vs_monoresid | rung2_site_loso | G_Gmax | curve | XGBoost-PhysRes-TotalIso | XGBoost-PhysRes | 164 | -0.0009 | 0.0531 | 0.4248 | -0.1741 | False |
| physres_totaliso_vs_monoresid | rung2_site_loso | G_Gmax | site | ExtraTrees-PhysRes-TotalIso | ExtraTrees-PhysRes | 55 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | False |
| physres_totaliso_vs_monoresid | rung2_site_loso | G_Gmax | curve | ExtraTrees-PhysRes-TotalIso | ExtraTrees-PhysRes | 164 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | False |
| physres_totaliso_vs_monoresid | rung2_site_loso | G_Gmax | site | Ensemble-PhysRes-TotalIso | Physics-Constrained Ensemble | 55 | -0.0002 | 0.3790 | 1.0000 | -0.1364 | False |
| physres_totaliso_vs_monoresid | rung2_site_loso | G_Gmax | curve | Ensemble-PhysRes-TotalIso | Physics-Constrained Ensemble | 164 | -0.0009 | 0.0033 | 0.0333 | -0.2643 | True |
| physres_totaliso_vs_direct | rung2_site_loso | G_Gmax | site | CatBoost-PhysRes-TotalIso | CatBoost | 55 | -0.0006 | 0.4660 | 1.0000 | -0.1130 | False |
| physres_totaliso_vs_direct | external_r3lab_polito | G_Gmax | curve | CatBoost-PhysRes-TotalIso | CatBoost | 104 | 0.0000 | 0.3588 | 1.0000 | -0.1037 | False |
| physres_totaliso_vs_direct | rung2_site_loso | G_Gmax | site | LightGBM-PhysRes-TotalIso | LightGBM | 55 | -0.0014 | 0.1023 | 1.0000 | -0.2532 | False |
| physres_totaliso_vs_direct | rung2_site_loso | G_Gmax | site | XGBoost-PhysRes-TotalIso | XGBoost | 55 | 0.0001 | 0.8145 | 1.0000 | -0.0364 | False |
| physres_totaliso_vs_direct | external_r3lab_polito | G_Gmax | curve | XGBoost-PhysRes-TotalIso | XGBoost | 104 | 0.0001 | 0.9638 | 1.0000 | 0.0051 | False |
| physres_totaliso_vs_direct | rung2_site_loso | G_Gmax | site | ExtraTrees-PhysRes-TotalIso | ExtraTrees | 55 | 0.0014 | 0.6510 | 1.0000 | 0.0701 | False |
| physres_totaliso_vs_direct | external_r3lab_polito | G_Gmax | curve | ExtraTrees-PhysRes-TotalIso | ExtraTrees | 104 | 0.0005 | 0.3420 | 1.0000 | -0.1073 | False |
| selection_reversal_gpr_vs_peers | rung0_row_random | Damping_Ratio_pct | site | GPR | ExtraTrees | 55 | -0.2367 | 0.0000 | 0.0000 | -0.8948 | True |
| selection_reversal_gpr_vs_peers | rung0_row_random | Damping_Ratio_pct | site | GPR | CatBoost | 55 | -0.0966 | 0.0000 | 0.0000 | -0.7792 | True |
| selection_reversal_gpr_vs_peers | rung2_site_loso | Damping_Ratio_pct | site | GPR | ExtraTrees | 55 | 0.3782 | 0.0000 | 0.0000 | 0.7558 | True |
| selection_reversal_gpr_vs_peers | rung2_site_loso | Damping_Ratio_pct | site | GPR | CatBoost | 55 | 0.3874 | 0.0000 | 0.0000 | 0.7390 | True |
| selection_reversal_gpr_vs_peers | rung2_site_loso | Damping_Ratio_pct | site | GPR | CatBoost-PhysRes-TotalIso | 55 | 0.3900 | 0.0000 | 0.0000 | 0.7519 | True |
| selection_reversal_gpr_vs_peers | rung2_site_loso | Damping_Ratio_pct | site | GPR | Ensemble-PhysRes-TotalIso | 55 | 0.3951 | 0.0000 | 0.0000 | 0.7494 | True |
| selection_reversal_gpr_vs_peers | external_r3lab_polito | Damping_Ratio_pct | curve | GPR | ExtraTrees | 104 | 0.2300 | 0.0130 | 0.0650 | 0.2806 | False |
| selection_reversal_gpr_vs_peers | external_r3lab_polito | Damping_Ratio_pct | curve | GPR | CatBoost | 104 | 0.1853 | 0.0805 | 0.0810 | 0.1974 | False |
| selection_reversal_gpr_vs_peers | external_r3lab_polito | Damping_Ratio_pct | curve | GPR | CatBoost-PhysRes-TotalIso | 104 | 0.2262 | 0.0222 | 0.0810 | 0.2582 | False |
| selection_reversal_gpr_vs_peers | external_r3lab_polito | Damping_Ratio_pct | curve | GPR | Ensemble-PhysRes-TotalIso | 104 | 0.2431 | 0.0025 | 0.0176 | 0.3414 | True |
| physres_totaliso_vs_monoresid | rung2_site_loso | Damping_Ratio_pct | site | CatBoost-PhysRes-TotalIso | CatBoost-PhysRes | 55 | -0.2118 | 0.0000 | 0.0000 | -0.8156 | True |
| physres_totaliso_vs_monoresid | rung2_site_loso | Damping_Ratio_pct | curve | CatBoost-PhysRes-TotalIso | CatBoost-PhysRes | 164 | -0.1781 | 0.0000 | 0.0000 | -0.5839 | True |
| physres_totaliso_vs_monoresid | rung2_site_loso | Damping_Ratio_pct | site | LightGBM-PhysRes-TotalIso | LightGBM-PhysRes | 55 | -0.1553 | 0.0002 | 0.0024 | -0.5766 | True |
| physres_totaliso_vs_monoresid | rung2_site_loso | Damping_Ratio_pct | curve | LightGBM-PhysRes-TotalIso | LightGBM-PhysRes | 164 | -0.1550 | 0.0000 | 0.0000 | -0.4238 | True |
| physres_totaliso_vs_monoresid | rung2_site_loso | Damping_Ratio_pct | site | XGBoost-PhysRes-TotalIso | XGBoost-PhysRes | 55 | -0.2004 | 0.0000 | 0.0004 | -0.6558 | True |
| physres_totaliso_vs_monoresid | rung2_site_loso | Damping_Ratio_pct | curve | XGBoost-PhysRes-TotalIso | XGBoost-PhysRes | 164 | -0.1840 | 0.0000 | 0.0000 | -0.5290 | True |
| physres_totaliso_vs_monoresid | rung2_site_loso | Damping_Ratio_pct | site | ExtraTrees-PhysRes-TotalIso | ExtraTrees-PhysRes | 55 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | False |
| physres_totaliso_vs_monoresid | rung2_site_loso | Damping_Ratio_pct | curve | ExtraTrees-PhysRes-TotalIso | ExtraTrees-PhysRes | 164 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | False |
| physres_totaliso_vs_monoresid | rung2_site_loso | Damping_Ratio_pct | site | Ensemble-PhysRes-TotalIso | Physics-Constrained Ensemble | 55 | -0.0769 | 0.0010 | 0.0112 | -0.5091 | True |
| physres_totaliso_vs_monoresid | rung2_site_loso | Damping_Ratio_pct | curve | Ensemble-PhysRes-TotalIso | Physics-Constrained Ensemble | 164 | -0.0738 | 0.0000 | 0.0005 | -0.3740 | True |
| physres_totaliso_vs_direct | rung2_site_loso | Damping_Ratio_pct | site | CatBoost-PhysRes-TotalIso | CatBoost | 55 | -0.0026 | 0.5243 | 1.0000 | -0.0987 | False |
| physres_totaliso_vs_direct | external_r3lab_polito | Damping_Ratio_pct | curve | CatBoost-PhysRes-TotalIso | CatBoost | 104 | -0.0409 | 0.0150 | 0.2102 | -0.2747 | False |
| physres_totaliso_vs_direct | rung2_site_loso | Damping_Ratio_pct | site | LightGBM-PhysRes-TotalIso | LightGBM | 55 | -0.0136 | 0.4068 | 1.0000 | -0.1286 | False |
| physres_totaliso_vs_direct | rung2_site_loso | Damping_Ratio_pct | site | XGBoost-PhysRes-TotalIso | XGBoost | 55 | 0.0054 | 0.8801 | 1.0000 | 0.0234 | False |
| physres_totaliso_vs_direct | external_r3lab_polito | Damping_Ratio_pct | curve | XGBoost-PhysRes-TotalIso | XGBoost | 104 | 0.0071 | 0.7506 | 1.0000 | 0.0359 | False |
| physres_totaliso_vs_direct | rung2_site_loso | Damping_Ratio_pct | site | ExtraTrees-PhysRes-TotalIso | ExtraTrees | 55 | -0.0124 | 0.5027 | 1.0000 | -0.1039 | False |
| physres_totaliso_vs_direct | external_r3lab_polito | Damping_Ratio_pct | curve | ExtraTrees-PhysRes-TotalIso | ExtraTrees | 104 | -0.0367 | 0.1671 | 1.0000 | -0.1560 | False |
| uq_winkler_cqr_vs_fixed | uq_site_disjoint_95 | G_Gmax | site | Site-Disjoint Scaled CQR | Site-Disjoint Fixed / Homoscedastic Conformal | 55 | 0.0700 | 0.0906 | 0.4971 | 0.2623 | False |
| uq_winkler_cqr_vs_fixed | uq_site_disjoint_95 | G_Gmax | site | Site-Disjoint Additive CQR | Site-Disjoint Fixed / Homoscedastic Conformal | 55 | 0.0181 | 0.0829 | 0.4971 | -0.2688 | False |
| uq_winkler_cqr_vs_fixed | external_uq_polito_95 | G_Gmax | curve | Frozen Site-Disjoint Scaled CQR | Frozen Site-Disjoint Fixed Conformal | 104 | -0.0354 | 0.0023 | 0.0182 | 0.3447 | True |
| uq_winkler_cqr_vs_fixed | external_uq_polito_95 | G_Gmax | curve | Frozen Site-Disjoint Additive CQR | Frozen Site-Disjoint Fixed Conformal | 104 | -0.0303 | 0.5464 | 1.0000 | -0.0681 | False |
| uq_winkler_cqr_vs_fixed | uq_site_disjoint_68 | G_Gmax | site | Site-Disjoint Scaled CQR | Site-Disjoint Fixed / Homoscedastic Conformal | 55 | -0.0204 | 0.0000 | 0.0001 | -0.6857 | True |
| uq_winkler_cqr_vs_fixed | uq_site_disjoint_68 | G_Gmax | site | Site-Disjoint Additive CQR | Site-Disjoint Fixed / Homoscedastic Conformal | 55 | -0.0171 | 0.0000 | 0.0000 | -0.7987 | True |
| uq_winkler_cqr_vs_fixed | external_uq_polito_68 | G_Gmax | curve | Frozen Site-Disjoint Scaled CQR | Frozen Site-Disjoint Fixed Conformal | 104 | -0.0468 | 0.0000 | 0.0000 | -0.6399 | True |
| uq_winkler_cqr_vs_fixed | external_uq_polito_68 | G_Gmax | curve | Frozen Site-Disjoint Additive CQR | Frozen Site-Disjoint Fixed Conformal | 104 | -0.0378 | 0.0000 | 0.0000 | -0.5960 | True |
| uq_winkler_cqr_vs_fixed | uq_site_disjoint_95 | Damping_Ratio_pct | site | Site-Disjoint Scaled CQR | Site-Disjoint Fixed / Homoscedastic Conformal | 55 | 0.6871 | 0.8276 | 1.0000 | 0.0338 | False |
| uq_winkler_cqr_vs_fixed | uq_site_disjoint_95 | Damping_Ratio_pct | site | Site-Disjoint Additive CQR | Site-Disjoint Fixed / Homoscedastic Conformal | 55 | 0.0055 | 0.3027 | 1.0000 | 0.1597 | False |
| uq_winkler_cqr_vs_fixed | external_uq_polito_95 | Damping_Ratio_pct | curve | Frozen Site-Disjoint Scaled CQR | Frozen Site-Disjoint Fixed Conformal | 104 | -5.9977 | 0.0000 | 0.0000 | -0.6491 | True |
| uq_winkler_cqr_vs_fixed | external_uq_polito_95 | Damping_Ratio_pct | curve | Frozen Site-Disjoint Additive CQR | Frozen Site-Disjoint Fixed Conformal | 104 | -2.2583 | 0.0005 | 0.0047 | -0.3919 | True |
| uq_winkler_cqr_vs_fixed | uq_site_disjoint_68 | Damping_Ratio_pct | site | Site-Disjoint Scaled CQR | Site-Disjoint Fixed / Homoscedastic Conformal | 55 | -0.3262 | 0.4974 | 1.0000 | -0.1052 | False |
| uq_winkler_cqr_vs_fixed | uq_site_disjoint_68 | Damping_Ratio_pct | site | Site-Disjoint Additive CQR | Site-Disjoint Fixed / Homoscedastic Conformal | 55 | -0.5195 | 0.0000 | 0.0000 | -0.7481 | True |
| uq_winkler_cqr_vs_fixed | external_uq_polito_68 | Damping_Ratio_pct | curve | Frozen Site-Disjoint Scaled CQR | Frozen Site-Disjoint Fixed Conformal | 104 | -0.7728 | 0.0002 | 0.0018 | -0.4231 | True |
| uq_winkler_cqr_vs_fixed | external_uq_polito_68 | Damping_Ratio_pct | curve | Frozen Site-Disjoint Additive CQR | Frozen Site-Disjoint Fixed Conformal | 104 | -0.3513 | 0.0404 | 0.2829 | -0.2315 | False |

## 2. Experiment G: Neural Network (`MLP/FFN`) Audit, `[L1.1]` Selection Bias & `[L1.2]` Preprocessing Leakage
### 2.1 MLP Across Leakage Ladder (`R0`–`R3`) & Frozen External `R3-LAB` (`G1`)
| scope | regime | target | model | n_curves | n_points | r2 | mae | mono_curve_violation_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Internal Facciorusso | rung0_row_random | G_Gmax | MLP-Shallow (32) | 164 | 2863 | 0.9814 | 0.0246 | 98.7805 |
| Internal Facciorusso | rung0_row_random | G_Gmax | MLP-Deep (64,32) | 164 | 2863 | 0.9912 | 0.0160 | 98.1707 |
| Internal Facciorusso | rung0_row_random | G_Gmax | MLP-Shallow-PhysRes-TotalIso | 164 | 2863 | 0.9839 | 0.0202 | 85.3659 |
| Internal Facciorusso | rung0_row_random | G_Gmax | MLP-Deep-PhysRes-TotalIso | 164 | 2863 | 0.9941 | 0.0123 | 89.6341 |
| Internal Facciorusso | rung1_specimen_gkf | G_Gmax | MLP-Shallow (32) | 164 | 2863 | 0.8944 | 0.0500 | 68.9024 |
| Internal Facciorusso | rung1_specimen_gkf | G_Gmax | MLP-Deep (64,32) | 164 | 2863 | 0.9542 | 0.0364 | 84.1463 |
| Internal Facciorusso | rung1_specimen_gkf | G_Gmax | MLP-Shallow-PhysRes-TotalIso | 164 | 2863 | 0.9526 | 0.0331 | 0.0000 |
| Internal Facciorusso | rung1_specimen_gkf | G_Gmax | MLP-Deep-PhysRes-TotalIso | 164 | 2863 | 0.9510 | 0.0318 | 0.0000 |
| Internal Facciorusso | rung2_site_loso | G_Gmax | MLP-Shallow (32) | 164 | 2863 | 0.9238 | 0.0432 | 70.1220 |
| Internal Facciorusso | rung2_site_loso | G_Gmax | MLP-Deep (64,32) | 164 | 2863 | 0.8883 | 0.0451 | 76.8293 |
| Internal Facciorusso | rung2_site_loso | G_Gmax | MLP-Shallow-PhysRes-TotalIso | 164 | 2863 | 0.9531 | 0.0324 | 0.0000 |
| Internal Facciorusso | rung2_site_loso | G_Gmax | MLP-Deep-PhysRes-TotalIso | 164 | 2863 | 0.9520 | 0.0343 | 0.0000 |
| Internal Facciorusso | rung3_ood_high_stress | G_Gmax | MLP-Shallow (32) | 53 | 930 | 0.4295 | 0.1445 | 88.6792 |
| Internal Facciorusso | rung3_ood_high_stress | G_Gmax | MLP-Deep (64,32) | 53 | 930 | 0.3243 | 0.1323 | 18.8679 |
| Internal Facciorusso | rung3_ood_high_stress | G_Gmax | MLP-Shallow-PhysRes-TotalIso | 53 | 930 | 0.7473 | 0.0800 | 0.0000 |
| Internal Facciorusso | rung3_ood_high_stress | G_Gmax | MLP-Deep-PhysRes-TotalIso | 53 | 930 | -0.1847 | 0.2060 | 0.0000 |
| Internal Facciorusso | rung3_ood_high_pi | G_Gmax | MLP-Shallow (32) | 43 | 725 | 0.5924 | 0.1039 | 67.4419 |
| Internal Facciorusso | rung3_ood_high_pi | G_Gmax | MLP-Deep (64,32) | 43 | 725 | 0.7133 | 0.0952 | 79.0698 |
| Internal Facciorusso | rung3_ood_high_pi | G_Gmax | MLP-Shallow-PhysRes-TotalIso | 43 | 725 | 0.7324 | 0.0923 | 0.0000 |
| Internal Facciorusso | rung3_ood_high_pi | G_Gmax | MLP-Deep-PhysRes-TotalIso | 43 | 725 | 0.3050 | 0.1144 | 0.0000 |
| Internal Facciorusso | rung0_row_random | Damping_Ratio_pct | MLP-Shallow (32) | 164 | 2673 | 0.8904 | 0.8323 | 96.3415 |
| Internal Facciorusso | rung0_row_random | Damping_Ratio_pct | MLP-Deep (64,32) | 164 | 2673 | 0.9359 | 0.6295 | 99.3902 |
| Internal Facciorusso | rung0_row_random | Damping_Ratio_pct | MLP-Shallow-PhysRes-TotalIso | 164 | 2673 | 0.8869 | 0.8598 | 93.9024 |
| Internal Facciorusso | rung0_row_random | Damping_Ratio_pct | MLP-Deep-PhysRes-TotalIso | 164 | 2673 | 0.9379 | 0.6049 | 99.3902 |
| Internal Facciorusso | rung1_specimen_gkf | Damping_Ratio_pct | MLP-Shallow (32) | 164 | 2673 | 0.8644 | 0.9483 | 67.6829 |
| Internal Facciorusso | rung1_specimen_gkf | Damping_Ratio_pct | MLP-Deep (64,32) | 164 | 2673 | 0.8491 | 1.0329 | 70.1220 |
| Internal Facciorusso | rung1_specimen_gkf | Damping_Ratio_pct | MLP-Shallow-PhysRes-TotalIso | 164 | 2673 | 0.8667 | 0.9560 | 0.0000 |
| Internal Facciorusso | rung1_specimen_gkf | Damping_Ratio_pct | MLP-Deep-PhysRes-TotalIso | 164 | 2673 | 0.8453 | 1.0290 | 0.0000 |
| Internal Facciorusso | rung2_site_loso | Damping_Ratio_pct | MLP-Shallow (32) | 164 | 2673 | 0.8470 | 0.9994 | 63.4146 |
| Internal Facciorusso | rung2_site_loso | Damping_Ratio_pct | MLP-Deep (64,32) | 164 | 2673 | 0.7709 | 1.2856 | 68.2927 |
| Internal Facciorusso | rung2_site_loso | Damping_Ratio_pct | MLP-Shallow-PhysRes-TotalIso | 164 | 2673 | 0.8322 | 1.0864 | 0.0000 |
| Internal Facciorusso | rung2_site_loso | Damping_Ratio_pct | MLP-Deep-PhysRes-TotalIso | 164 | 2673 | 0.7531 | 1.3004 | 0.0000 |
| Internal Facciorusso | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Shallow (32) | 53 | 881 | 0.3069 | 2.5765 | 7.5472 |
| Internal Facciorusso | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Deep (64,32) | 53 | 881 | -5.5536 | 8.0211 | 1.8868 |
| Internal Facciorusso | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Shallow-PhysRes-TotalIso | 53 | 881 | -1.2065 | 4.6471 | 0.0000 |
| Internal Facciorusso | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Deep-PhysRes-TotalIso | 53 | 881 | -1.6768 | 5.1735 | 0.0000 |
| Internal Facciorusso | rung3_ood_high_pi | Damping_Ratio_pct | MLP-Shallow (32) | 43 | 666 | 0.2800 | 2.2006 | 0.0000 |
| Internal Facciorusso | rung3_ood_high_pi | Damping_Ratio_pct | MLP-Deep (64,32) | 43 | 666 | -1.8673 | 3.7792 | 18.6047 |
| Internal Facciorusso | rung3_ood_high_pi | Damping_Ratio_pct | MLP-Shallow-PhysRes-TotalIso | 43 | 666 | 0.5689 | 1.8226 | 0.0000 |
| Internal Facciorusso | rung3_ood_high_pi | Damping_Ratio_pct | MLP-Deep-PhysRes-TotalIso | 43 | 666 | 0.4455 | 1.9086 | 0.0000 |
| External Ciancimino | PoliTO RC Fine-Grained (104) | G_Gmax | MLP-Shallow (32) | 104 | 1539 | 0.9127 | 0.0493 | 57.6923 |
| External Ciancimino | UniRoma1 CDSDSS Fine-Grained (127) | G_Gmax | MLP-Shallow (32) | 127 | 888 | 0.8358 | 0.0821 | 44.8819 |
| External Gaudiosi FG | Gaudiosi FG Clean Deduplicated (275) | G_Gmax | MLP-Shallow (32) | 275 | 4586 | 0.8975 | 0.0561 | 52.3636 |
| External Gaudiosi FG | Gaudiosi FG Contaminated Full (317) | G_Gmax | MLP-Shallow (32) | 317 | 5111 | 0.8997 | 0.0556 | 51.4196 |
| External Gaudiosi FG | Gaudiosi FG: 10 Facciorusso Duplicates | G_Gmax | MLP-Shallow (32) | 10 | 181 | 0.9870 | 0.0188 | 30.0000 |
| External Ciancimino | PoliTO RC Fine-Grained (104) | G_Gmax | MLP-Deep (64,32) | 104 | 1539 | 0.8762 | 0.0588 | 63.4615 |
| External Ciancimino | UniRoma1 CDSDSS Fine-Grained (127) | G_Gmax | MLP-Deep (64,32) | 127 | 888 | 0.8315 | 0.0849 | 44.0945 |
| External Gaudiosi FG | Gaudiosi FG Clean Deduplicated (275) | G_Gmax | MLP-Deep (64,32) | 275 | 4586 | 0.8430 | 0.0667 | 59.6364 |
| External Gaudiosi FG | Gaudiosi FG Contaminated Full (317) | G_Gmax | MLP-Deep (64,32) | 317 | 5111 | 0.8515 | 0.0658 | 60.2524 |
| External Gaudiosi FG | Gaudiosi FG: 10 Facciorusso Duplicates | G_Gmax | MLP-Deep (64,32) | 10 | 181 | 0.9908 | 0.0185 | 80.0000 |
| External Ciancimino | PoliTO RC Fine-Grained (104) | G_Gmax | MLP-Shallow-PhysRes-TotalIso | 104 | 1539 | 0.9266 | 0.0444 | 0.0000 |
| External Ciancimino | UniRoma1 CDSDSS Fine-Grained (127) | G_Gmax | MLP-Shallow-PhysRes-TotalIso | 127 | 888 | 0.8766 | 0.0675 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG Clean Deduplicated (275) | G_Gmax | MLP-Shallow-PhysRes-TotalIso | 275 | 4586 | 0.9123 | 0.0500 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG Contaminated Full (317) | G_Gmax | MLP-Shallow-PhysRes-TotalIso | 317 | 5111 | 0.9194 | 0.0492 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG: 10 Facciorusso Duplicates | G_Gmax | MLP-Shallow-PhysRes-TotalIso | 10 | 181 | 0.9891 | 0.0184 | 0.0000 |
| External Ciancimino | PoliTO RC Fine-Grained (104) | G_Gmax | MLP-Deep-PhysRes-TotalIso | 104 | 1539 | 0.8655 | 0.0569 | 0.0000 |
| External Ciancimino | UniRoma1 CDSDSS Fine-Grained (127) | G_Gmax | MLP-Deep-PhysRes-TotalIso | 127 | 888 | 0.8707 | 0.0661 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG Clean Deduplicated (275) | G_Gmax | MLP-Deep-PhysRes-TotalIso | 275 | 4586 | 0.8770 | 0.0576 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG Contaminated Full (317) | G_Gmax | MLP-Deep-PhysRes-TotalIso | 317 | 5111 | 0.8890 | 0.0558 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG: 10 Facciorusso Duplicates | G_Gmax | MLP-Deep-PhysRes-TotalIso | 10 | 181 | 0.9945 | 0.0125 | 0.0000 |
| External Ciancimino | PoliTO RC Fine-Grained (104) | Damping_Ratio_pct | MLP-Shallow (32) | 104 | 1539 | 0.6128 | 2.0744 | 79.8077 |
| External Ciancimino | UniRoma1 CDSDSS Fine-Grained (127) | Damping_Ratio_pct | MLP-Shallow (32) | 127 | 888 | 0.8128 | 1.6291 | 54.3307 |
| External Gaudiosi FG | Gaudiosi FG Clean Deduplicated (275) | Damping_Ratio_pct | MLP-Shallow (32) | 275 | 4252 | 0.6872 | 1.6340 | 66.5455 |
| External Gaudiosi FG | Gaudiosi FG Contaminated Full (317) | Damping_Ratio_pct | MLP-Shallow (32) | 317 | 4760 | 0.7000 | 1.6675 | 67.5079 |
| External Gaudiosi FG | Gaudiosi FG: 10 Facciorusso Duplicates | Damping_Ratio_pct | MLP-Shallow (32) | 10 | 168 | 0.7469 | 1.3184 | 100.0000 |
| External Ciancimino | PoliTO RC Fine-Grained (104) | Damping_Ratio_pct | MLP-Deep (64,32) | 104 | 1539 | 0.4692 | 2.4010 | 61.5385 |
| External Ciancimino | UniRoma1 CDSDSS Fine-Grained (127) | Damping_Ratio_pct | MLP-Deep (64,32) | 127 | 888 | 0.6817 | 2.0185 | 52.7559 |
| External Gaudiosi FG | Gaudiosi FG Clean Deduplicated (275) | Damping_Ratio_pct | MLP-Deep (64,32) | 275 | 4252 | 0.6488 | 1.8573 | 46.9091 |
| External Gaudiosi FG | Gaudiosi FG Contaminated Full (317) | Damping_Ratio_pct | MLP-Deep (64,32) | 317 | 4760 | 0.6705 | 1.8766 | 47.0032 |
| External Gaudiosi FG | Gaudiosi FG: 10 Facciorusso Duplicates | Damping_Ratio_pct | MLP-Deep (64,32) | 10 | 168 | 0.7674 | 1.1564 | 70.0000 |
| External Ciancimino | PoliTO RC Fine-Grained (104) | Damping_Ratio_pct | MLP-Shallow-PhysRes-TotalIso | 104 | 1539 | 0.6179 | 2.1118 | 0.0000 |
| External Ciancimino | UniRoma1 CDSDSS Fine-Grained (127) | Damping_Ratio_pct | MLP-Shallow-PhysRes-TotalIso | 127 | 888 | 0.8311 | 1.5316 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG Clean Deduplicated (275) | Damping_Ratio_pct | MLP-Shallow-PhysRes-TotalIso | 275 | 4252 | 0.6811 | 1.6688 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG Contaminated Full (317) | Damping_Ratio_pct | MLP-Shallow-PhysRes-TotalIso | 317 | 4760 | 0.6758 | 1.7118 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG: 10 Facciorusso Duplicates | Damping_Ratio_pct | MLP-Shallow-PhysRes-TotalIso | 10 | 168 | 0.7382 | 1.2988 | 0.0000 |
| External Ciancimino | PoliTO RC Fine-Grained (104) | Damping_Ratio_pct | MLP-Deep-PhysRes-TotalIso | 104 | 1539 | 0.3225 | 2.5617 | 0.0000 |
| External Ciancimino | UniRoma1 CDSDSS Fine-Grained (127) | Damping_Ratio_pct | MLP-Deep-PhysRes-TotalIso | 127 | 888 | 0.7294 | 1.8161 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG Clean Deduplicated (275) | Damping_Ratio_pct | MLP-Deep-PhysRes-TotalIso | 275 | 4252 | 0.6278 | 1.9580 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG Contaminated Full (317) | Damping_Ratio_pct | MLP-Deep-PhysRes-TotalIso | 317 | 4760 | 0.6310 | 1.9778 | 0.0000 |
| External Gaudiosi FG | Gaudiosi FG: 10 Facciorusso Duplicates | Damping_Ratio_pct | MLP-Deep-PhysRes-TotalIso | 10 | 168 | 0.7637 | 1.0610 | 0.0000 |

### 2.2 `[L1.1]` Test-Assisted Architecture/HP Selection vs. Strict `5x3` Nested Site-CV (`G2`, `24` Candidates)
| target | family | protocol | r2 | mae | delta_r2_vs_nested_outer | delta_mae_vs_nested_outer | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G_Gmax | MLP | Strict Nested Site-CV (5x3 Outer Test) | 0.9151 | 0.0434 | 0.0000 | 0.0000 | Selected strictly inside 3-fold site inner CV |
| G_Gmax | MLP | Strict Nested Site-CV (3-Fold Inner Val) | 0.9293 | 0.0417 | 0.0142 | -0.0017 | Pooled inner validation winners (optimistic if reported without outer fold) |
| G_Gmax | MLP | Leaked Global-Best on Test ([L1.1] Top-1/24) | 0.9541 | 0.0356 | 0.0390 | -0.0078 | hl=(128, 64),a=0.01,lr=0.001 |
| G_Gmax | MLP | Leaked Per-Fold Best on Test ([L1.1] Fold-Hacking) | 0.9668 | 0.0308 | 0.0517 | -0.0126 | Argmax candidate selected per outer test fold |
| G_Gmax | MLP | Median Candidate (Baseline across 24) | 0.9248 | 0.0451 | 0.0097 | 0.0017 | hl=(64,),a=0.01,lr=0.001 |
| G_Gmax | MLP | Worst Candidate (across 24) | 0.8430 | 0.0514 | -0.0721 | 0.0080 | hl=(32,),a=0.0001,lr=0.001 |
| G_Gmax | XGBoost | Strict Nested Site-CV (5x3 Outer Test) | 0.9700 | 0.0246 | 0.0000 | 0.0000 | Selected strictly inside 3-fold site inner CV |
| G_Gmax | XGBoost | Strict Nested Site-CV (3-Fold Inner Val) | 0.9666 | 0.0260 | -0.0034 | 0.0014 | Pooled inner validation winners (optimistic if reported without outer fold) |
| G_Gmax | XGBoost | Leaked Global-Best on Test ([L1.1] Top-1/24) | 0.9711 | 0.0243 | 0.0011 | -0.0003 | d=8,lr=0.02,l2=1.0 |
| G_Gmax | XGBoost | Leaked Per-Fold Best on Test ([L1.1] Fold-Hacking) | 0.9718 | 0.0245 | 0.0017 | -0.0001 | Argmax candidate selected per outer test fold |
| G_Gmax | XGBoost | Median Candidate (Baseline across 24) | 0.9696 | 0.0246 | -0.0004 | 0.0000 | d=4,lr=0.05,l2=10.0 |
| G_Gmax | XGBoost | Worst Candidate (across 24) | 0.9683 | 0.0259 | -0.0017 | 0.0014 | d=3,lr=0.1,l2=1.0 |
| Damping_Ratio_pct | MLP | Strict Nested Site-CV (5x3 Outer Test) | 0.8415 | 1.0227 | 0.0000 | 0.0000 | Selected strictly inside 3-fold site inner CV |
| Damping_Ratio_pct | MLP | Strict Nested Site-CV (3-Fold Inner Val) | 0.8340 | 1.0740 | -0.0075 | 0.0513 | Pooled inner validation winners (optimistic if reported without outer fold) |
| Damping_Ratio_pct | MLP | Leaked Global-Best on Test ([L1.1] Top-1/24) | 0.8396 | 1.0031 | -0.0019 | -0.0196 | hl=(16,),a=0.0001,lr=0.001 |
| Damping_Ratio_pct | MLP | Leaked Per-Fold Best on Test ([L1.1] Fold-Hacking) | 0.8497 | 1.0066 | 0.0082 | -0.0161 | Argmax candidate selected per outer test fold |
| Damping_Ratio_pct | MLP | Median Candidate (Baseline across 24) | 0.7912 | 1.2593 | -0.0503 | 0.2366 | hl=(32, 16),a=0.0001,lr=0.001 |
| Damping_Ratio_pct | MLP | Worst Candidate (across 24) | 0.7083 | 1.4057 | -0.1332 | 0.3830 | hl=(128, 64),a=0.0001,lr=0.005 |
| Damping_Ratio_pct | XGBoost | Strict Nested Site-CV (5x3 Outer Test) | 0.8445 | 0.9985 | 0.0000 | 0.0000 | Selected strictly inside 3-fold site inner CV |
| Damping_Ratio_pct | XGBoost | Strict Nested Site-CV (3-Fold Inner Val) | 0.8561 | 0.9782 | 0.0116 | -0.0203 | Pooled inner validation winners (optimistic if reported without outer fold) |
| Damping_Ratio_pct | XGBoost | Leaked Global-Best on Test ([L1.1] Top-1/24) | 0.8560 | 0.9618 | 0.0115 | -0.0367 | d=3,lr=0.02,l2=10.0 |
| Damping_Ratio_pct | XGBoost | Leaked Per-Fold Best on Test ([L1.1] Fold-Hacking) | 0.8599 | 0.9441 | 0.0154 | -0.0544 | Argmax candidate selected per outer test fold |
| Damping_Ratio_pct | XGBoost | Median Candidate (Baseline across 24) | 0.8413 | 0.9794 | -0.0032 | -0.0191 | d=4,lr=0.05,l2=1.0 |
| Damping_Ratio_pct | XGBoost | Worst Candidate (across 24) | 0.8274 | 1.0221 | -0.0171 | 0.0236 | d=4,lr=0.1,l2=1.0 |

### 2.3 `[L1.2]` Global Scaling & Global Imputation Leakage (`G3`)
| audit_type | preprocessor | regime | target | model | mode | r2 | mae | delta_r2_leaked_minus_clean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Global Scaling [L1.2a] | StandardScaler | rung2_site_loso | G_Gmax | GPR | clean_within_fold | 0.9455 | 0.0359 | 0.0000 |
| Global Scaling [L1.2a] | StandardScaler | rung2_site_loso | G_Gmax | GPR | leaked_global_all_data | 0.9457 | 0.0357 | 0.0002 |
| Global Scaling [L1.2a] | MinMaxScaler | rung2_site_loso | G_Gmax | GPR | clean_within_fold | 0.9538 | 0.0334 | 0.0000 |
| Global Scaling [L1.2a] | MinMaxScaler | rung2_site_loso | G_Gmax | GPR | leaked_global_all_data | 0.9545 | 0.0331 | 0.0007 |
| Global Scaling [L1.2a] | StandardScaler | rung2_site_loso | G_Gmax | MLP-Deep | clean_within_fold | 0.8883 | 0.0451 | 0.0000 |
| Global Scaling [L1.2a] | StandardScaler | rung2_site_loso | G_Gmax | MLP-Deep | leaked_global_all_data | 0.9169 | 0.0428 | 0.0286 |
| Global Scaling [L1.2a] | MinMaxScaler | rung2_site_loso | G_Gmax | MLP-Deep | clean_within_fold | 0.9748 | 0.0239 | 0.0000 |
| Global Scaling [L1.2a] | MinMaxScaler | rung2_site_loso | G_Gmax | MLP-Deep | leaked_global_all_data | 0.9754 | 0.0236 | 0.0006 |
| Global Scaling [L1.2a] | StandardScaler | rung3_ood_high_stress | G_Gmax | GPR | clean_within_fold | 0.5911 | 0.1284 | 0.0000 |
| Global Scaling [L1.2a] | StandardScaler | rung3_ood_high_stress | G_Gmax | GPR | leaked_global_all_data | 0.7818 | 0.0841 | 0.1907 |
| Global Scaling [L1.2a] | MinMaxScaler | rung3_ood_high_stress | G_Gmax | GPR | clean_within_fold | 0.4988 | 0.1454 | 0.0000 |
| Global Scaling [L1.2a] | MinMaxScaler | rung3_ood_high_stress | G_Gmax | GPR | leaked_global_all_data | 0.6579 | 0.1075 | 0.1591 |
| Global Scaling [L1.2a] | StandardScaler | rung3_ood_high_stress | G_Gmax | MLP-Deep | clean_within_fold | 0.3243 | 0.1323 | 0.0000 |
| Global Scaling [L1.2a] | StandardScaler | rung3_ood_high_stress | G_Gmax | MLP-Deep | leaked_global_all_data | 0.6236 | 0.1042 | 0.2993 |
| Global Scaling [L1.2a] | MinMaxScaler | rung3_ood_high_stress | G_Gmax | MLP-Deep | clean_within_fold | 0.9176 | 0.0480 | 0.0000 |
| Global Scaling [L1.2a] | MinMaxScaler | rung3_ood_high_stress | G_Gmax | MLP-Deep | leaked_global_all_data | 0.9634 | 0.0325 | 0.0458 |
| Global Scaling [L1.2a] | StandardScaler | rung2_site_loso | Damping_Ratio_pct | GPR | clean_within_fold | 0.7657 | 1.2610 | 0.0000 |
| Global Scaling [L1.2a] | StandardScaler | rung2_site_loso | Damping_Ratio_pct | GPR | leaked_global_all_data | 0.7648 | 1.2631 | -0.0009 |
| Global Scaling [L1.2a] | MinMaxScaler | rung2_site_loso | Damping_Ratio_pct | GPR | clean_within_fold | 0.7938 | 1.1819 | 0.0000 |
| Global Scaling [L1.2a] | MinMaxScaler | rung2_site_loso | Damping_Ratio_pct | GPR | leaked_global_all_data | 0.7933 | 1.1814 | -0.0005 |
| Global Scaling [L1.2a] | StandardScaler | rung2_site_loso | Damping_Ratio_pct | MLP-Deep | clean_within_fold | 0.7709 | 1.2856 | 0.0000 |
| Global Scaling [L1.2a] | StandardScaler | rung2_site_loso | Damping_Ratio_pct | MLP-Deep | leaked_global_all_data | 0.7768 | 1.2783 | 0.0058 |
| Global Scaling [L1.2a] | MinMaxScaler | rung2_site_loso | Damping_Ratio_pct | MLP-Deep | clean_within_fold | 0.8549 | 0.9710 | 0.0000 |
| Global Scaling [L1.2a] | MinMaxScaler | rung2_site_loso | Damping_Ratio_pct | MLP-Deep | leaked_global_all_data | 0.8538 | 0.9719 | -0.0011 |
| Global Scaling [L1.2a] | StandardScaler | rung3_ood_high_stress | Damping_Ratio_pct | GPR | clean_within_fold | -0.8278 | 4.4140 | 0.0000 |
| Global Scaling [L1.2a] | StandardScaler | rung3_ood_high_stress | Damping_Ratio_pct | GPR | leaked_global_all_data | -0.1798 | 3.0646 | 0.6480 |
| Global Scaling [L1.2a] | MinMaxScaler | rung3_ood_high_stress | Damping_Ratio_pct | GPR | clean_within_fold | -0.6845 | 4.1774 | 0.0000 |
| Global Scaling [L1.2a] | MinMaxScaler | rung3_ood_high_stress | Damping_Ratio_pct | GPR | leaked_global_all_data | -1.1555 | 4.6462 | -0.4710 |
| Global Scaling [L1.2a] | StandardScaler | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Deep | clean_within_fold | -5.5536 | 8.0211 | 0.0000 |
| Global Scaling [L1.2a] | StandardScaler | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Deep | leaked_global_all_data | -9.0869 | 9.7882 | -3.5333 |
| Global Scaling [L1.2a] | MinMaxScaler | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Deep | clean_within_fold | -2.5919 | 5.8092 | 0.0000 |
| Global Scaling [L1.2a] | MinMaxScaler | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Deep | leaked_global_all_data | 0.8397 | 1.1237 | 3.4316 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung2_site_loso | G_Gmax | GPR | clean_within_fold | 0.9668 | 0.0267 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung2_site_loso | G_Gmax | GPR | leaked_global_all_data | 0.9670 | 0.0266 | 0.0001 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung2_site_loso | G_Gmax | GPR | clean_within_fold | 0.9670 | 0.0268 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung2_site_loso | G_Gmax | GPR | leaked_global_all_data | 0.9671 | 0.0267 | 0.0001 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung2_site_loso | G_Gmax | MLP-Deep | clean_within_fold | 0.9349 | 0.0429 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung2_site_loso | G_Gmax | MLP-Deep | leaked_global_all_data | 0.9394 | 0.0427 | 0.0044 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung2_site_loso | G_Gmax | MLP-Deep | clean_within_fold | 0.9395 | 0.0418 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung2_site_loso | G_Gmax | MLP-Deep | leaked_global_all_data | 0.9367 | 0.0432 | -0.0028 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung3_ood_high_stress | G_Gmax | GPR | clean_within_fold | 0.6794 | 0.1116 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung3_ood_high_stress | G_Gmax | GPR | leaked_global_all_data | 0.8843 | 0.0614 | 0.2049 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung3_ood_high_stress | G_Gmax | GPR | clean_within_fold | 0.6804 | 0.1108 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung3_ood_high_stress | G_Gmax | GPR | leaked_global_all_data | 0.8762 | 0.0638 | 0.1958 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung3_ood_high_stress | G_Gmax | MLP-Deep | clean_within_fold | 0.2463 | 0.1585 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung3_ood_high_stress | G_Gmax | MLP-Deep | leaked_global_all_data | 0.5639 | 0.1151 | 0.3176 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung3_ood_high_stress | G_Gmax | MLP-Deep | clean_within_fold | -0.1750 | 0.1994 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung3_ood_high_stress | G_Gmax | MLP-Deep | leaked_global_all_data | 0.6101 | 0.1119 | 0.7851 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung2_site_loso | Damping_Ratio_pct | GPR | clean_within_fold | 0.7580 | 1.3260 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung2_site_loso | Damping_Ratio_pct | GPR | leaked_global_all_data | 0.7585 | 1.3243 | 0.0005 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung2_site_loso | Damping_Ratio_pct | GPR | clean_within_fold | 0.7568 | 1.3230 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung2_site_loso | Damping_Ratio_pct | GPR | leaked_global_all_data | 0.7593 | 1.3109 | 0.0024 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung2_site_loso | Damping_Ratio_pct | MLP-Deep | clean_within_fold | 0.7837 | 1.2499 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung2_site_loso | Damping_Ratio_pct | MLP-Deep | leaked_global_all_data | 0.7875 | 1.2407 | 0.0038 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung2_site_loso | Damping_Ratio_pct | MLP-Deep | clean_within_fold | 0.7805 | 1.2622 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung2_site_loso | Damping_Ratio_pct | MLP-Deep | leaked_global_all_data | 0.7654 | 1.2887 | -0.0151 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung3_ood_high_stress | Damping_Ratio_pct | GPR | clean_within_fold | -0.5865 | 4.0467 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung3_ood_high_stress | Damping_Ratio_pct | GPR | leaked_global_all_data | 0.5636 | 1.9168 | 1.1501 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung3_ood_high_stress | Damping_Ratio_pct | GPR | clean_within_fold | -0.5283 | 3.9667 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung3_ood_high_stress | Damping_Ratio_pct | GPR | leaked_global_all_data | 0.5432 | 1.9674 | 1.0715 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Deep | clean_within_fold | -0.5949 | 3.7268 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | MedianImputer | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Deep | leaked_global_all_data | -1.0043 | 3.8991 | -0.4094 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Deep | clean_within_fold | -0.8345 | 4.0269 | 0.0000 |
| Global Imputation+Scaling [L1.2b] | KNNImputer_k5 | rung3_ood_high_stress | Damping_Ratio_pct | MLP-Deep | leaked_global_all_data | -1.3631 | 4.3861 | -0.5286 |

## 3. Experiment H: TreeSHAP Attribution Distortion (`H1`) & Physical Stress/Plasticity Sweeps (`H2`)
### 3.1 Top SHAP Feature Ranks Across Clean Site-LOSO vs. Leaked `[L1]`/`[L2]` Regimes (`H1`)
| target | regime | model | oof_r2 | pretest_spearman_vs_clean | feature | shap_share_pct | shap_rank | rank_shift_vs_clean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Damping_Ratio_pct | Clean R2 LOSO (Pretest, 164) | CatBoost (Direct) | 0.8500 | 1.0000 | log10_gamma | 69.8811 | 1 | 0.0000 |
| Damping_Ratio_pct | Clean R2 LOSO (Pretest, 164) | CatBoost (Direct) | 0.8500 | 1.0000 | Confining_Pressure_kPa | 6.0327 | 2 | 0.0000 |
| Damping_Ratio_pct | Clean R2 LOSO (Pretest, 164) | CatBoost (Direct) | 0.8500 | 1.0000 | PI_pct | 5.7679 | 3 | 0.0000 |
| Damping_Ratio_pct | Clean R2 LOSO (Pretest, 164) | CatBoost (Direct) | 0.8500 | 1.0000 | Water_Content_pct | 5.4773 | 4 | 0.0000 |
| Damping_Ratio_pct | Clean R2 LOSO (Pretest, 164) | CatBoost (Direct) | 0.8500 | 1.0000 | LL_pct | 4.4316 | 5 | 0.0000 |
| Damping_Ratio_pct | Clean R2 LOSO + [L2] (+ lab G/Gmax) | CatBoost (Direct) | 0.8811 | 0.9762 | G_Gmax | 49.6573 | 1 | NaN |
| Damping_Ratio_pct | Clean R2 LOSO + [L2] (+ lab G/Gmax) | CatBoost (Direct) | 0.8811 | 0.9762 | log10_gamma | 23.5797 | 2 | -1.0000 |
| Damping_Ratio_pct | Clean R2 LOSO + [L2] (+ lab G/Gmax) | CatBoost (Direct) | 0.8811 | 0.9762 | PI_pct | 7.1537 | 3 | 0.0000 |
| Damping_Ratio_pct | Clean R2 LOSO + [L2] (+ lab G/Gmax) | CatBoost (Direct) | 0.8811 | 0.9762 | Confining_Pressure_kPa | 4.5237 | 4 | -2.0000 |
| Damping_Ratio_pct | Clean R2 LOSO + [L2] (+ lab G/Gmax) | CatBoost (Direct) | 0.8811 | 0.9762 | Water_Content_pct | 3.9498 | 5 | -1.0000 |
| Damping_Ratio_pct | Clean R2 LOSO PhysRes Residual (Pretest, 164) | CatBoost-PhysRes (Residual) | 0.8532 | 0.8810 | log10_gamma | 27.6179 | 1 | 0.0000 |
| Damping_Ratio_pct | Clean R2 LOSO PhysRes Residual (Pretest, 164) | CatBoost-PhysRes (Residual) | 0.8532 | 0.8810 | PI_pct | 16.3918 | 2 | 1.0000 |
| Damping_Ratio_pct | Clean R2 LOSO PhysRes Residual (Pretest, 164) | CatBoost-PhysRes (Residual) | 0.8532 | 0.8810 | Confining_Pressure_kPa | 14.4285 | 3 | -1.0000 |
| Damping_Ratio_pct | Clean R2 LOSO PhysRes Residual (Pretest, 164) | CatBoost-PhysRes (Residual) | 0.8532 | 0.8810 | Density_Mg_m3 | 11.7982 | 4 | 2.0000 |
| Damping_Ratio_pct | Clean R2 LOSO PhysRes Residual (Pretest, 164) | CatBoost-PhysRes (Residual) | 0.8532 | 0.8810 | Water_Content_pct | 11.7163 | 5 | -1.0000 |
| Damping_Ratio_pct | Leaked B2 [L2] (+ lab G/Gmax, R0) | CatBoost (Direct) | 0.9609 | 0.9524 | G_Gmax | 49.6910 | 1 | NaN |
| Damping_Ratio_pct | Leaked B2 [L2] (+ lab G/Gmax, R0) | CatBoost (Direct) | 0.9609 | 0.9524 | log10_gamma | 22.9013 | 2 | -1.0000 |
| Damping_Ratio_pct | Leaked B2 [L2] (+ lab G/Gmax, R0) | CatBoost (Direct) | 0.9609 | 0.9524 | PI_pct | 6.7389 | 3 | 0.0000 |
| Damping_Ratio_pct | Leaked B2 [L2] (+ lab G/Gmax, R0) | CatBoost (Direct) | 0.9609 | 0.9524 | Confining_Pressure_kPa | 4.9614 | 4 | -2.0000 |
| Damping_Ratio_pct | Leaked B2 [L2] (+ lab G/Gmax, R0) | CatBoost (Direct) | 0.9609 | 0.9524 | Water_Content_pct | 4.4288 | 5 | -1.0000 |
| Damping_Ratio_pct | Leaked R0 Row-Random (Pretest, 164) | CatBoost (Direct) | 0.9535 | 0.9762 | log10_gamma | 69.0676 | 1 | 0.0000 |
| Damping_Ratio_pct | Leaked R0 Row-Random (Pretest, 164) | CatBoost (Direct) | 0.9535 | 0.9762 | Confining_Pressure_kPa | 6.2135 | 2 | 0.0000 |
| Damping_Ratio_pct | Leaked R0 Row-Random (Pretest, 164) | CatBoost (Direct) | 0.9535 | 0.9762 | Water_Content_pct | 5.7727 | 3 | 1.0000 |
| Damping_Ratio_pct | Leaked R0 Row-Random (Pretest, 164) | CatBoost (Direct) | 0.9535 | 0.9762 | PI_pct | 5.4892 | 4 | -1.0000 |
| Damping_Ratio_pct | Leaked R0 Row-Random (Pretest, 164) | CatBoost (Direct) | 0.9535 | 0.9762 | LL_pct | 4.4570 | 5 | 0.0000 |
| G_Gmax | Clean R2 LOSO (Pretest, 164) | CatBoost (Direct) | 0.9734 | 1.0000 | log10_gamma | 81.7463 | 1 | 0.0000 |
| G_Gmax | Clean R2 LOSO (Pretest, 164) | CatBoost (Direct) | 0.9734 | 1.0000 | PI_pct | 4.9615 | 2 | 0.0000 |
| G_Gmax | Clean R2 LOSO (Pretest, 164) | CatBoost (Direct) | 0.9734 | 1.0000 | Density_Mg_m3 | 3.3083 | 3 | 0.0000 |
| G_Gmax | Clean R2 LOSO (Pretest, 164) | CatBoost (Direct) | 0.9734 | 1.0000 | LL_pct | 2.8730 | 4 | 0.0000 |
| G_Gmax | Clean R2 LOSO (Pretest, 164) | CatBoost (Direct) | 0.9734 | 1.0000 | Water_Content_pct | 2.4016 | 5 | 0.0000 |
| G_Gmax | Clean R2 LOSO B1-Subset (Pretest, 132) | CatBoost (Direct) | 0.9727 | 0.9286 | log10_gamma | 82.5640 | 1 | 0.0000 |
| G_Gmax | Clean R2 LOSO B1-Subset (Pretest, 132) | CatBoost (Direct) | 0.9727 | 0.9286 | PI_pct | 5.0907 | 2 | 0.0000 |
| G_Gmax | Clean R2 LOSO B1-Subset (Pretest, 132) | CatBoost (Direct) | 0.9727 | 0.9286 | LL_pct | 2.9099 | 3 | 1.0000 |
| G_Gmax | Clean R2 LOSO B1-Subset (Pretest, 132) | CatBoost (Direct) | 0.9727 | 0.9286 | Water_Content_pct | 2.5478 | 4 | 1.0000 |
| G_Gmax | Clean R2 LOSO B1-Subset (Pretest, 132) | CatBoost (Direct) | 0.9727 | 0.9286 | Density_Mg_m3 | 2.3182 | 5 | -2.0000 |
| G_Gmax | Clean R2 LOSO PhysRes Residual (Pretest, 164) | CatBoost-PhysRes (Residual) | 0.9727 | 0.3095 | log10_gamma | 31.9452 | 1 | 0.0000 |
| G_Gmax | Clean R2 LOSO PhysRes Residual (Pretest, 164) | CatBoost-PhysRes (Residual) | 0.9727 | 0.3095 | Confining_Pressure_kPa | 14.3251 | 2 | 4.0000 |
| G_Gmax | Clean R2 LOSO PhysRes Residual (Pretest, 164) | CatBoost-PhysRes (Residual) | 0.9727 | 0.3095 | Density_Mg_m3 | 13.6308 | 3 | 0.0000 |
| G_Gmax | Clean R2 LOSO PhysRes Residual (Pretest, 164) | CatBoost-PhysRes (Residual) | 0.9727 | 0.3095 | OCR | 12.9146 | 4 | 3.0000 |
| G_Gmax | Clean R2 LOSO PhysRes Residual (Pretest, 164) | CatBoost-PhysRes (Residual) | 0.9727 | 0.3095 | Water_Content_pct | 9.0078 | 5 | 0.0000 |
| G_Gmax | Leaked B1 [L2] (+ gl,gv, R0 10-fold, 132) | CatBoost (Direct) | 0.9963 | 0.5238 | log10_gamma | 82.6441 | 1 | 0.0000 |
| G_Gmax | Leaked B1 [L2] (+ gl,gv, R0 10-fold, 132) | CatBoost (Direct) | 0.9963 | 0.5238 | log10_gamma_l | 7.2785 | 2 | NaN |
| G_Gmax | Leaked B1 [L2] (+ gl,gv, R0 10-fold, 132) | CatBoost (Direct) | 0.9963 | 0.5238 | LL_pct | 1.8325 | 3 | 1.0000 |
| G_Gmax | Leaked B1 [L2] (+ gl,gv, R0 10-fold, 132) | CatBoost (Direct) | 0.9963 | 0.5238 | log10_gamma_v | 1.8069 | 4 | NaN |
| G_Gmax | Leaked B1 [L2] (+ gl,gv, R0 10-fold, 132) | CatBoost (Direct) | 0.9963 | 0.5238 | Void_Ratio | 1.7343 | 5 | 3.0000 |
| G_Gmax | Leaked R0 Row-Random (Pretest, 164) | CatBoost (Direct) | 0.9937 | 1.0000 | log10_gamma | 81.5529 | 1 | 0.0000 |
| G_Gmax | Leaked R0 Row-Random (Pretest, 164) | CatBoost (Direct) | 0.9937 | 1.0000 | PI_pct | 4.9570 | 2 | 0.0000 |
| G_Gmax | Leaked R0 Row-Random (Pretest, 164) | CatBoost (Direct) | 0.9937 | 1.0000 | Density_Mg_m3 | 3.2605 | 3 | 0.0000 |
| G_Gmax | Leaked R0 Row-Random (Pretest, 164) | CatBoost (Direct) | 0.9937 | 1.0000 | LL_pct | 3.0018 | 4 | 0.0000 |
| G_Gmax | Leaked R0 Row-Random (Pretest, 164) | CatBoost (Direct) | 0.9937 | 1.0000 | Water_Content_pct | 2.5638 | 5 | 0.0000 |

### 3.2 Physical Confining-Stress (`25–600 kPa`) & Plasticity (`PI 10–50%`) Sweep Violations (`H2`)
| target | model | stress_pair_violation_pct | low_stress_le100_violation_pct | high_stress_gt100_violation_pct | max_stress_inversion_magnitude | sweep_strain_pair_violation_pct | sweep_strain_curve_violation_pct | plasticity_ordering_violation_pct | n_stress_pairs | n_low_stress_pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G_Gmax | Exact Darendeli (2001) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 630 | 270 |
| G_Gmax | GPR | 44.2857 | 40.7407 | 46.9444 | 0.1353 | 9.4828 | 41.6667 | 45.8333 | 630 | 270 |
| G_Gmax | ExtraTrees | 28.2540 | 24.0741 | 31.3889 | 0.0051 | 13.5057 | 100.0000 | 23.3333 | 630 | 270 |
| G_Gmax | CatBoost | 41.2698 | 53.3333 | 32.2222 | 0.0246 | 6.0345 | 83.3333 | 27.5000 | 630 | 270 |
| G_Gmax | CatBoost-PhysRes-TotalIso | 18.5714 | 17.7778 | 19.1667 | 0.0259 | 0.0000 | 0.0000 | 13.3333 | 630 | 270 |
| G_Gmax | Ensemble-PhysRes-TotalIso | 13.1746 | 11.4815 | 14.4444 | 0.0173 | 0.0000 | 0.0000 | 13.3333 | 630 | 270 |
| Damping_Ratio_pct | Exact Darendeli (2001) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 630 | 270 |
| Damping_Ratio_pct | GPR | 27.9365 | 47.0370 | 13.6111 | 1.6117 | 12.9310 | 54.1667 | 10.0000 | 630 | 270 |
| Damping_Ratio_pct | ExtraTrees | 38.7302 | 45.1852 | 33.8889 | 0.8265 | 18.9655 | 100.0000 | 17.5000 | 630 | 270 |
| Damping_Ratio_pct | CatBoost | 25.7143 | 41.1111 | 14.1667 | 0.6470 | 6.6092 | 100.0000 | 5.0000 | 630 | 270 |
| Damping_Ratio_pct | CatBoost-PhysRes-TotalIso | 14.6032 | 20.3704 | 10.2778 | 1.5173 | 0.0000 | 0.0000 | 0.0000 | 630 | 270 |
| Damping_Ratio_pct | Ensemble-PhysRes-TotalIso | 17.9365 | 19.6296 | 16.6667 | 1.4575 | 0.0000 | 0.0000 | 0.0000 | 630 | 270 |

## 4. Experiment I: Site-Count Learning Curve (`K = 5..45` Sites, `10` Random Seeds)
| target | eval_domain | n_train_sites | model | r2_mean | r2_std | mae_mean | mono_curve_violation_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G_Gmax | Internal 10-Site Held-Out | 5 | GPR | 0.8221 | 0.0631 | 0.0732 | 48.5515 |
| G_Gmax | External PoliTO RC (104) | 5 | GPR | 0.7848 | 0.0553 | 0.0851 | 30.3846 |
| G_Gmax | Internal 10-Site Held-Out | 5 | ExtraTrees | 0.9522 | 0.0250 | 0.0291 | 80.7894 |
| G_Gmax | External PoliTO RC (104) | 5 | ExtraTrees | 0.9274 | 0.0204 | 0.0448 | 52.0192 |
| G_Gmax | Internal 10-Site Held-Out | 5 | CatBoost | 0.9222 | 0.0403 | 0.0432 | 89.8779 |
| G_Gmax | External PoliTO RC (104) | 5 | CatBoost | 0.8969 | 0.0176 | 0.0560 | 67.7885 |
| G_Gmax | Internal 10-Site Held-Out | 5 | CatBoost-PhysRes-TotalIso | 0.9497 | 0.0266 | 0.0286 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 5 | CatBoost-PhysRes-TotalIso | 0.9270 | 0.0126 | 0.0441 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 5 | Ensemble-PhysRes-TotalIso | 0.9496 | 0.0276 | 0.0287 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 5 | Ensemble-PhysRes-TotalIso | 0.9260 | 0.0165 | 0.0443 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 10 | GPR | 0.9040 | 0.0313 | 0.0501 | 59.5547 |
| G_Gmax | External PoliTO RC (104) | 10 | GPR | 0.8622 | 0.0186 | 0.0666 | 42.0192 |
| G_Gmax | Internal 10-Site Held-Out | 10 | ExtraTrees | 0.9587 | 0.0189 | 0.0267 | 83.1884 |
| G_Gmax | External PoliTO RC (104) | 10 | ExtraTrees | 0.9377 | 0.0105 | 0.0420 | 46.0577 |
| G_Gmax | Internal 10-Site Held-Out | 10 | CatBoost | 0.9488 | 0.0203 | 0.0332 | 86.8054 |
| G_Gmax | External PoliTO RC (104) | 10 | CatBoost | 0.9213 | 0.0156 | 0.0485 | 56.8269 |
| G_Gmax | Internal 10-Site Held-Out | 10 | CatBoost-PhysRes-TotalIso | 0.9564 | 0.0192 | 0.0269 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 10 | CatBoost-PhysRes-TotalIso | 0.9309 | 0.0135 | 0.0431 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 10 | Ensemble-PhysRes-TotalIso | 0.9570 | 0.0195 | 0.0268 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 10 | Ensemble-PhysRes-TotalIso | 0.9329 | 0.0139 | 0.0425 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 15 | GPR | 0.9202 | 0.0207 | 0.0446 | 65.8593 |
| G_Gmax | External PoliTO RC (104) | 15 | GPR | 0.8682 | 0.0183 | 0.0649 | 42.0192 |
| G_Gmax | Internal 10-Site Held-Out | 15 | ExtraTrees | 0.9607 | 0.0164 | 0.0265 | 85.0881 |
| G_Gmax | External PoliTO RC (104) | 15 | ExtraTrees | 0.9419 | 0.0078 | 0.0408 | 48.6538 |
| G_Gmax | Internal 10-Site Held-Out | 15 | CatBoost | 0.9580 | 0.0144 | 0.0293 | 82.8315 |
| G_Gmax | External PoliTO RC (104) | 15 | CatBoost | 0.9352 | 0.0083 | 0.0434 | 56.8269 |
| G_Gmax | Internal 10-Site Held-Out | 15 | CatBoost-PhysRes-TotalIso | 0.9594 | 0.0168 | 0.0260 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 15 | CatBoost-PhysRes-TotalIso | 0.9385 | 0.0089 | 0.0408 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 15 | Ensemble-PhysRes-TotalIso | 0.9598 | 0.0169 | 0.0260 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 15 | Ensemble-PhysRes-TotalIso | 0.9394 | 0.0101 | 0.0405 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 20 | GPR | 0.9195 | 0.0247 | 0.0446 | 63.8654 |
| G_Gmax | External PoliTO RC (104) | 20 | GPR | 0.8789 | 0.0192 | 0.0627 | 43.5577 |
| G_Gmax | Internal 10-Site Held-Out | 20 | ExtraTrees | 0.9635 | 0.0150 | 0.0252 | 83.4003 |
| G_Gmax | External PoliTO RC (104) | 20 | ExtraTrees | 0.9477 | 0.0059 | 0.0386 | 49.6154 |
| G_Gmax | Internal 10-Site Held-Out | 20 | CatBoost | 0.9617 | 0.0150 | 0.0272 | 84.2151 |
| G_Gmax | External PoliTO RC (104) | 20 | CatBoost | 0.9415 | 0.0049 | 0.0411 | 55.6731 |
| G_Gmax | Internal 10-Site Held-Out | 20 | CatBoost-PhysRes-TotalIso | 0.9610 | 0.0151 | 0.0259 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 20 | CatBoost-PhysRes-TotalIso | 0.9415 | 0.0054 | 0.0398 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 20 | Ensemble-PhysRes-TotalIso | 0.9625 | 0.0143 | 0.0253 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 20 | Ensemble-PhysRes-TotalIso | 0.9429 | 0.0060 | 0.0391 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 30 | GPR | 0.9363 | 0.0225 | 0.0382 | 71.7010 |
| G_Gmax | External PoliTO RC (104) | 30 | GPR | 0.8775 | 0.0162 | 0.0617 | 49.0385 |
| G_Gmax | Internal 10-Site Held-Out | 30 | ExtraTrees | 0.9668 | 0.0124 | 0.0241 | 89.1120 |
| G_Gmax | External PoliTO RC (104) | 30 | ExtraTrees | 0.9526 | 0.0033 | 0.0366 | 50.5769 |
| G_Gmax | Internal 10-Site Held-Out | 30 | CatBoost | 0.9659 | 0.0140 | 0.0247 | 68.5648 |
| G_Gmax | External PoliTO RC (104) | 30 | CatBoost | 0.9452 | 0.0035 | 0.0394 | 48.0769 |
| G_Gmax | Internal 10-Site Held-Out | 30 | CatBoost-PhysRes-TotalIso | 0.9650 | 0.0151 | 0.0242 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 30 | CatBoost-PhysRes-TotalIso | 0.9432 | 0.0050 | 0.0393 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 30 | Ensemble-PhysRes-TotalIso | 0.9665 | 0.0133 | 0.0238 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 30 | Ensemble-PhysRes-TotalIso | 0.9451 | 0.0042 | 0.0386 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 40 | GPR | 0.9290 | 0.0253 | 0.0396 | 74.1620 |
| G_Gmax | External PoliTO RC (104) | 40 | GPR | 0.8870 | 0.0143 | 0.0593 | 50.2885 |
| G_Gmax | Internal 10-Site Held-Out | 40 | ExtraTrees | 0.9685 | 0.0124 | 0.0233 | 86.7469 |
| G_Gmax | External PoliTO RC (104) | 40 | ExtraTrees | 0.9535 | 0.0021 | 0.0360 | 54.0385 |
| G_Gmax | Internal 10-Site Held-Out | 40 | CatBoost | 0.9686 | 0.0135 | 0.0234 | 63.7040 |
| G_Gmax | External PoliTO RC (104) | 40 | CatBoost | 0.9437 | 0.0042 | 0.0396 | 41.1538 |
| G_Gmax | Internal 10-Site Held-Out | 40 | CatBoost-PhysRes-TotalIso | 0.9681 | 0.0144 | 0.0227 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 40 | CatBoost-PhysRes-TotalIso | 0.9433 | 0.0032 | 0.0390 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 40 | Ensemble-PhysRes-TotalIso | 0.9687 | 0.0131 | 0.0226 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 40 | Ensemble-PhysRes-TotalIso | 0.9458 | 0.0027 | 0.0382 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 45 | GPR | 0.9282 | 0.0229 | 0.0393 | 74.8314 |
| G_Gmax | External PoliTO RC (104) | 45 | GPR | 0.9005 | 0.0092 | 0.0556 | 48.0769 |
| G_Gmax | Internal 10-Site Held-Out | 45 | ExtraTrees | 0.9692 | 0.0118 | 0.0233 | 89.1761 |
| G_Gmax | External PoliTO RC (104) | 45 | ExtraTrees | 0.9540 | 0.0008 | 0.0357 | 55.0000 |
| G_Gmax | Internal 10-Site Held-Out | 45 | CatBoost | 0.9705 | 0.0138 | 0.0228 | 70.6596 |
| G_Gmax | External PoliTO RC (104) | 45 | CatBoost | 0.9436 | 0.0033 | 0.0395 | 41.6346 |
| G_Gmax | Internal 10-Site Held-Out | 45 | CatBoost-PhysRes-TotalIso | 0.9691 | 0.0135 | 0.0227 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 45 | CatBoost-PhysRes-TotalIso | 0.9433 | 0.0028 | 0.0390 | 0.0000 |
| G_Gmax | Internal 10-Site Held-Out | 45 | Ensemble-PhysRes-TotalIso | 0.9696 | 0.0126 | 0.0225 | 0.0000 |
| G_Gmax | External PoliTO RC (104) | 45 | Ensemble-PhysRes-TotalIso | 0.9459 | 0.0025 | 0.0380 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 5 | GPR | 0.6480 | 0.1813 | 1.6064 | 40.2055 |
| Damping_Ratio_pct | External PoliTO RC (104) | 5 | GPR | 0.5327 | 0.0813 | 2.3914 | 31.6346 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 5 | ExtraTrees | 0.8026 | 0.0771 | 1.1635 | 85.8274 |
| Damping_Ratio_pct | External PoliTO RC (104) | 5 | ExtraTrees | 0.6306 | 0.0562 | 2.0380 | 65.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 5 | CatBoost | 0.7848 | 0.0794 | 1.2154 | 82.9934 |
| Damping_Ratio_pct | External PoliTO RC (104) | 5 | CatBoost | 0.5746 | 0.0671 | 2.1795 | 60.8654 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 5 | CatBoost-PhysRes-TotalIso | 0.7989 | 0.0869 | 1.1686 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 5 | CatBoost-PhysRes-TotalIso | 0.6369 | 0.0586 | 2.0630 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 5 | Ensemble-PhysRes-TotalIso | 0.7987 | 0.0925 | 1.1646 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 5 | Ensemble-PhysRes-TotalIso | 0.6295 | 0.0641 | 2.0721 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 10 | GPR | 0.6744 | 0.1150 | 1.5311 | 51.5524 |
| Damping_Ratio_pct | External PoliTO RC (104) | 10 | GPR | 0.5331 | 0.0954 | 2.4376 | 42.1154 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 10 | ExtraTrees | 0.8211 | 0.0472 | 1.1077 | 91.8014 |
| Damping_Ratio_pct | External PoliTO RC (104) | 10 | ExtraTrees | 0.6252 | 0.0542 | 2.0427 | 77.4038 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 10 | CatBoost | 0.8129 | 0.0578 | 1.1424 | 82.8494 |
| Damping_Ratio_pct | External PoliTO RC (104) | 10 | CatBoost | 0.6009 | 0.0546 | 2.1163 | 55.8654 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 10 | CatBoost-PhysRes-TotalIso | 0.8163 | 0.0598 | 1.1057 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 10 | CatBoost-PhysRes-TotalIso | 0.6371 | 0.0494 | 2.0400 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 10 | Ensemble-PhysRes-TotalIso | 0.8159 | 0.0668 | 1.1050 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 10 | Ensemble-PhysRes-TotalIso | 0.6338 | 0.0493 | 2.0455 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 15 | GPR | 0.6597 | 0.1122 | 1.5313 | 62.8915 |
| Damping_Ratio_pct | External PoliTO RC (104) | 15 | GPR | 0.4899 | 0.1265 | 2.5368 | 51.6346 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 15 | ExtraTrees | 0.8283 | 0.0323 | 1.0800 | 92.9062 |
| Damping_Ratio_pct | External PoliTO RC (104) | 15 | ExtraTrees | 0.6158 | 0.0464 | 2.0493 | 77.7885 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 15 | CatBoost | 0.8214 | 0.0437 | 1.0931 | 71.4241 |
| Damping_Ratio_pct | External PoliTO RC (104) | 15 | CatBoost | 0.6068 | 0.0543 | 2.0798 | 48.8462 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 15 | CatBoost-PhysRes-TotalIso | 0.8141 | 0.0407 | 1.1012 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 15 | CatBoost-PhysRes-TotalIso | 0.6277 | 0.0431 | 2.0445 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 15 | Ensemble-PhysRes-TotalIso | 0.8188 | 0.0444 | 1.0895 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 15 | Ensemble-PhysRes-TotalIso | 0.6293 | 0.0427 | 2.0303 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 20 | GPR | 0.6536 | 0.1619 | 1.5018 | 64.6062 |
| Damping_Ratio_pct | External PoliTO RC (104) | 20 | GPR | 0.5201 | 0.0852 | 2.4552 | 53.2692 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 20 | ExtraTrees | 0.8383 | 0.0386 | 1.0278 | 90.7207 |
| Damping_Ratio_pct | External PoliTO RC (104) | 20 | ExtraTrees | 0.6321 | 0.0301 | 1.9966 | 77.5962 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 20 | CatBoost | 0.8363 | 0.0592 | 1.0234 | 64.3929 |
| Damping_Ratio_pct | External PoliTO RC (104) | 20 | CatBoost | 0.6291 | 0.0281 | 2.0210 | 46.2500 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 20 | CatBoost-PhysRes-TotalIso | 0.8254 | 0.0681 | 1.0334 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 20 | CatBoost-PhysRes-TotalIso | 0.6445 | 0.0233 | 1.9819 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 20 | Ensemble-PhysRes-TotalIso | 0.8294 | 0.0632 | 1.0264 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 20 | Ensemble-PhysRes-TotalIso | 0.6416 | 0.0222 | 1.9850 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 30 | GPR | 0.6615 | 0.1492 | 1.4657 | 71.0596 |
| Damping_Ratio_pct | External PoliTO RC (104) | 30 | GPR | 0.5321 | 0.1103 | 2.3806 | 56.5385 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 30 | ExtraTrees | 0.8432 | 0.0573 | 1.0055 | 90.3044 |
| Damping_Ratio_pct | External PoliTO RC (104) | 30 | ExtraTrees | 0.6420 | 0.0284 | 1.9717 | 82.4038 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 30 | CatBoost | 0.8386 | 0.0712 | 1.0046 | 65.7065 |
| Damping_Ratio_pct | External PoliTO RC (104) | 30 | CatBoost | 0.6367 | 0.0358 | 2.0052 | 46.1538 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 30 | CatBoost-PhysRes-TotalIso | 0.8319 | 0.0798 | 1.0186 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 30 | CatBoost-PhysRes-TotalIso | 0.6486 | 0.0333 | 1.9684 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 30 | Ensemble-PhysRes-TotalIso | 0.8358 | 0.0788 | 1.0083 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 30 | Ensemble-PhysRes-TotalIso | 0.6504 | 0.0279 | 1.9570 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 40 | GPR | 0.6965 | 0.1107 | 1.4104 | 68.6299 |
| Damping_Ratio_pct | External PoliTO RC (104) | 40 | GPR | 0.5322 | 0.0666 | 2.3738 | 56.8269 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 40 | ExtraTrees | 0.8474 | 0.0603 | 0.9888 | 91.6094 |
| Damping_Ratio_pct | External PoliTO RC (104) | 40 | ExtraTrees | 0.6491 | 0.0190 | 1.9449 | 80.9615 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 40 | CatBoost | 0.8466 | 0.0820 | 0.9749 | 51.5514 |
| Damping_Ratio_pct | External PoliTO RC (104) | 40 | CatBoost | 0.6448 | 0.0229 | 1.9848 | 38.0769 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 40 | CatBoost-PhysRes-TotalIso | 0.8411 | 0.0906 | 0.9871 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 40 | CatBoost-PhysRes-TotalIso | 0.6571 | 0.0218 | 1.9402 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 40 | Ensemble-PhysRes-TotalIso | 0.8435 | 0.0862 | 0.9806 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 40 | Ensemble-PhysRes-TotalIso | 0.6576 | 0.0194 | 1.9320 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 45 | GPR | 0.7520 | 0.1374 | 1.2899 | 67.9157 |
| Damping_Ratio_pct | External PoliTO RC (104) | 45 | GPR | 0.5670 | 0.0526 | 2.2969 | 54.1346 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 45 | ExtraTrees | 0.8505 | 0.0608 | 0.9760 | 90.5009 |
| Damping_Ratio_pct | External PoliTO RC (104) | 45 | ExtraTrees | 0.6493 | 0.0151 | 1.9449 | 81.9231 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 45 | CatBoost | 0.8475 | 0.0790 | 0.9684 | 52.0822 |
| Damping_Ratio_pct | External PoliTO RC (104) | 45 | CatBoost | 0.6474 | 0.0198 | 1.9728 | 36.0577 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 45 | CatBoost-PhysRes-TotalIso | 0.8452 | 0.0807 | 0.9793 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 45 | CatBoost-PhysRes-TotalIso | 0.6604 | 0.0192 | 1.9294 | 0.0000 |
| Damping_Ratio_pct | Internal 10-Site Held-Out | 45 | Ensemble-PhysRes-TotalIso | 0.8448 | 0.0843 | 0.9760 | 0.0000 |
| Damping_Ratio_pct | External PoliTO RC (104) | 45 | Ensemble-PhysRes-TotalIso | 0.6621 | 0.0168 | 1.9198 | 0.0000 |

## 5. Publication Figures (`fig6`–`fig7`, 600 DPI PNG + Vector PDF)
- `results/figures/fig6_shap_and_stress_physics.png`
- `results/figures/fig6_shap_and_stress_physics.pdf`
- `results/figures/fig7_site_learning_curve_and_mlp_audit.png`
- `results/figures/fig7_site_learning_curve_and_mlp_audit.pdf`

## 6. Ready-to-Paste Manuscript Tables (`Table 1`–`Table 4`) & `RC-ML` Model Info Sheet
- `manuscript/tables/table1_leakage_ladder.tex` (Exp A + Exp A2 + MLP Ladder + Cluster 95% BCa CIs & Holm-Wilcoxon stars)
- `manuscript/tables/table2_l1_l2_feature_and_backfill_audit.tex` (Exps B1, B2, C, G2 `[L1.1]`, G3 `[L1.2]`)
- `manuscript/tables/table3_uq_calibration_and_external.tex` (Exp D + External `PoliTO RC` UQ + Holm-Wilcoxon stars)
- `manuscript/tables/table4_external_r3lab_and_genealogy.tex` (`Ciancimino` RC/CDSDSS/`D_method` + `Gaudiosi` 395-curve Genealogy + `G0` Domain Gap)
- `manuscript/rc_ml_model_info_sheet.md` & `manuscript/rc_ml_model_info_sheet.tex` (Kapoor & Narayanan 21-Question Checklist + Bhatti R0–R5 + Bozorgzadeh & Feng 3-Phase Protocol)
- `manuscript/figure_captions.md`, `manuscript/results_and_audit_protocol.md`, `manuscript/tables_latex.tex`
