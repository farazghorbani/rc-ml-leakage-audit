# Phase 2 Audit Report: Residual Monotonicity Fix, Layer 4 UQ Calibration & Layer 5 External Generalization

**Execution Settings:** `random_seed = 42` | `100% empirical laboratory data` | `zero synthetic SRA` | **UQ Backbone:** `CatBoost-PhysRes-TotalIso` | **Figure & Report Refresh:** `7.7 s`

## 0. Raw Data Integrity Hashes (SHA-256)
| dataset_key | relative_path | size_bytes | sha256 |
| --- | --- | --- | --- |
| facciorusso_csv | data/facciorusso/italian_clays_cleaned.csv | 369423 | f717fef72b2c9b64472563627673449e3bc212634427ce56c81bcded2622f05c |
| facciorusso_xlsx | data/facciorusso/Italian_Clays_Archive.xlsx | 49985170 | df9402610d3fba7f03ec8f50b19e625e1df468076f76a90fc4755a4bf94024d4 |
| ciancimino_mat | data/ciancimino/Database_Cianciminoetal2022.mat | 141706 | a9a351dca206f778449aba134c1a15a906bd4a783648976794cb4819de08dd24 |
| gaudiosi_zip | data/gaudiosi/MS_STUDIES_G_G0_AND_D_CURVES_WITH_EG-UNIT_ver3.zip | 619490 | 2f6412963345ac7a59f13e60b65c83426e31190e173f766444992250e415a278 |

## 1. Architectural Diagnostic Fix: Residual Monotonicity Trap (`Experiment A2`)
Comparing `Direct Black-Box` vs. `PhysRes-MonoResid` (monotone constraint on residual) vs. `PhysRes-TotalIso` (unconstrained residual learners + specimen-wise isotonic projection on total $y_{\mathrm{Darendeli}} + \hat{r}$, bounded to $[0, 1]$ for $G/G_{\max}$ and $\ge 0$ for $D$).

- **Strict TotalIso Monotonicity Check:** Max pair violation rate across all rungs/targets = `0.00%`.

### 1.1 Matched Comparison — Damping Ratio $D$ (%)
| family | variant | R1_SpecGKF_R2 | R2_SiteLOSO_R2 | R3_Stress_R2 | R3_PI_R2 | R2_CurveMonoViol% |
| --- | --- | --- | --- | --- | --- | --- |
| CatBoost | Direct Black-Box | 0.8800 | 0.8500 | 0.7536 | 0.8599 | 54.8780 |
| CatBoost | PhysRes-MonoResid | 0.8281 | 0.8117 | 0.7760 | 0.7849 | 0.0000 |
| CatBoost | PhysRes-TotalIso | 0.8846 | 0.8532 | 0.7991 | 0.8543 | 0.0000 |
| Ensemble | PhysRes-MonoResid | 0.8632 | 0.8356 | 0.7692 | 0.8288 | 0.0000 |
| Ensemble | PhysRes-TotalIso | 0.8843 | 0.8522 | 0.7869 | 0.8472 | 0.0000 |
| ExtraTrees | Direct Black-Box | 0.8843 | 0.8576 | 0.7686 | 0.8443 | 91.4634 |
| ExtraTrees | PhysRes-MonoResid | 0.8804 | 0.8496 | 0.7447 | 0.8396 | 0.0000 |
| ExtraTrees | PhysRes-TotalIso | 0.8804 | 0.8496 | 0.7447 | 0.8396 | 0.0000 |
| LightGBM | Direct Black-Box | 0.8640 | 0.8314 | 0.7223 | 0.7964 | 85.3659 |
| LightGBM | PhysRes-MonoResid | 0.8327 | 0.8030 | 0.6695 | 0.7330 | 0.0000 |
| LightGBM | PhysRes-TotalIso | 0.8671 | 0.8358 | 0.7715 | 0.8002 | 0.0000 |
| XGBoost | Direct Black-Box | 0.8731 | 0.8392 | 0.7640 | 0.8444 | 80.4878 |
| XGBoost | PhysRes-MonoResid | 0.8182 | 0.7864 | 0.7795 | 0.7656 | 0.0000 |
| XGBoost | PhysRes-TotalIso | 0.8660 | 0.8360 | 0.8111 | 0.8420 | 0.0000 |

### 1.2 Matched Comparison — $G/G_{\max}$
| family | variant | R1_SpecGKF_R2 | R2_SiteLOSO_R2 | R3_Stress_R2 | R3_PI_R2 | R2_CurveMonoViol% |
| --- | --- | --- | --- | --- | --- | --- |
| CatBoost | Direct Black-Box | 0.9761 | 0.9734 | 0.9745 | 0.9662 | 58.5366 |
| CatBoost | PhysRes-MonoResid | 0.9711 | 0.9685 | 0.9701 | 0.9593 | 0.0000 |
| CatBoost | PhysRes-TotalIso | 0.9758 | 0.9728 | 0.9700 | 0.9654 | 0.0000 |
| Ensemble | PhysRes-MonoResid | 0.9733 | 0.9696 | 0.9659 | 0.9585 | 0.0000 |
| Ensemble | PhysRes-TotalIso | 0.9742 | 0.9711 | 0.9678 | 0.9574 | 0.0000 |
| ExtraTrees | Direct Black-Box | 0.9771 | 0.9745 | 0.9766 | 0.9704 | 89.0244 |
| ExtraTrees | PhysRes-MonoResid | 0.9734 | 0.9688 | 0.9680 | 0.9609 | 0.0000 |
| ExtraTrees | PhysRes-TotalIso | 0.9734 | 0.9688 | 0.9680 | 0.9609 | 0.0000 |
| LightGBM | Direct Black-Box | 0.9730 | 0.9679 | 0.9685 | 0.9546 | 49.3902 |
| LightGBM | PhysRes-MonoResid | 0.9685 | 0.9653 | 0.9433 | 0.9253 | 0.0000 |
| LightGBM | PhysRes-TotalIso | 0.9667 | 0.9673 | 0.9569 | 0.9191 | 0.0000 |
| XGBoost | Direct Black-Box | 0.9751 | 0.9712 | 0.9707 | 0.9680 | 70.7317 |
| XGBoost | PhysRes-MonoResid | 0.9695 | 0.9648 | 0.9674 | 0.9548 | 0.0000 |
| XGBoost | PhysRes-TotalIso | 0.9705 | 0.9673 | 0.9657 | 0.9581 | 0.0000 |

**Key `PhysRes-TotalIso` Recovery Deltas (Damping `55-Site LOSO`, vs. `PhysRes-MonoResid`):**
- `CatBoost-PhysRes-TotalIso`: $R^2 = 0.8532$ (`+0.0416` vs MonoResid, `+0.0032` vs Direct), `MonoViol = 0.00%`.
- `Ensemble-PhysRes-TotalIso`: $R^2 = 0.8522$ (`+0.0166` vs MonoResid), `MonoViol = 0.00%`.
- `ExtraTrees-PhysRes-TotalIso`: $R^2 = 0.8496$ (`+0.0000` vs MonoResid, `-0.0080` vs Direct), `MonoViol = 0.00%`.
- `LightGBM-PhysRes-TotalIso`: $R^2 = 0.8358$ (`+0.0328` vs MonoResid, `+0.0043` vs Direct), `MonoViol = 0.00%`.
- `XGBoost-PhysRes-TotalIso`: $R^2 = 0.8360$ (`+0.0496` vs MonoResid, `-0.0032` vs Direct), `MonoViol = 0.00%`.

## 2. Layer 4: UQ Calibration Leakage & Strain-Heteroscedastic Conformal Prediction (`Experiment D`)
Evaluated on Facciorusso across 5 repeats × 5 outer site folds (25 strict 3-way site-disjoint folds; 80/20 site-disjoint proper-train vs calibration split) using `CatBoost-PhysRes-TotalIso` at 95% ($\alpha=0.05$) and 68% ($\alpha=0.32$).

### 2.1 Overall Summary Across Protocols & Nominal Coverage Levels
| target | nominal_level | protocol | picp | coverage_error | mpiw | winkler_score | sharpness_ratio_small_to_large | lower_mono_pair_violation_pct | upper_mono_pair_violation_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G_Gmax | 0.9500 | Leaked Pooled-OOF Fixed Conformal | 0.9508 | 0.0008 | 0.1485 | 0.2346 | 0.5072 | 0.0000 | 0.0000 |
| G_Gmax | 0.9500 | Site-Disjoint Fixed / Homoscedastic Conformal | 0.9517 | 0.0017 | 0.1534 | 0.2417 | 0.5051 | 0.0000 | 0.0000 |
| G_Gmax | 0.9500 | Site-Disjoint Laplacian Constant Band | 0.8995 | -0.0505 | 0.1068 | 0.2897 | 0.5069 | 0.0000 | 0.0000 |
| G_Gmax | 0.9500 | Site-Disjoint Asymmetric Signed Band | 0.9338 | -0.0162 | 0.1354 | 0.2514 | 0.4556 | 0.0000 | 0.0000 |
| G_Gmax | 0.9500 | Site-Disjoint Additive CQR | 0.9446 | -0.0054 | 0.1396 | 0.2423 | 0.3105 | 0.0000 | 0.0000 |
| G_Gmax | 0.9500 | Site-Disjoint Scaled CQR | 0.9486 | -0.0014 | 0.1596 | 0.2613 | 0.1113 | 0.0000 | 0.0000 |
| G_Gmax | 0.6800 | Leaked Pooled-OOF Fixed Conformal | 0.6808 | 0.0008 | 0.0337 | 0.1171 | 0.5315 | 0.0000 | 0.0000 |
| G_Gmax | 0.6800 | Site-Disjoint Fixed / Homoscedastic Conformal | 0.6886 | 0.0086 | 0.0363 | 0.1189 | 0.5255 | 0.0000 | 0.0000 |
| G_Gmax | 0.6800 | Site-Disjoint Laplacian Constant Band | 0.7232 | 0.0432 | 0.0428 | 0.1171 | 0.5210 | 0.0000 | 0.0000 |
| G_Gmax | 0.6800 | Site-Disjoint Asymmetric Signed Band | 0.6622 | -0.0178 | 0.0345 | 0.1191 | 0.4915 | 0.0000 | 0.0000 |
| G_Gmax | 0.6800 | Site-Disjoint Additive CQR | 0.6809 | 0.0009 | 0.0360 | 0.1067 | 0.1728 | 0.0000 | 0.0000 |
| G_Gmax | 0.6800 | Site-Disjoint Scaled CQR | 0.6753 | -0.0047 | 0.0434 | 0.1029 | 0.0533 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Leaked Pooled-OOF Fixed Conformal | 0.9510 | 0.0010 | 6.0858 | 9.1994 | 0.8616 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Fixed / Homoscedastic Conformal | 0.9514 | 0.0014 | 6.4332 | 9.4194 | 0.8336 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Laplacian Constant Band | 0.9360 | -0.0140 | 5.6746 | 9.5569 | 0.8843 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Asymmetric Signed Band | 0.9287 | -0.0213 | 5.5874 | 9.5393 | 0.8144 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Additive CQR | 0.9428 | -0.0072 | 6.1077 | 9.4941 | 0.6224 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Scaled CQR | 0.9385 | -0.0115 | 6.4453 | 9.8269 | 0.3753 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Leaked Pooled-OOF Fixed Conformal | 0.6809 | 0.0009 | 1.9079 | 4.3039 | 1.0000 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Fixed / Homoscedastic Conformal | 0.6881 | 0.0081 | 2.0414 | 4.3296 | 1.0079 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Laplacian Constant Band | 0.7257 | 0.0457 | 2.2895 | 4.3644 | 1.0041 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Asymmetric Signed Band | 0.6576 | -0.0224 | 2.0230 | 4.4090 | 1.0012 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Additive CQR | 0.6919 | 0.0119 | 2.0909 | 4.0846 | 0.6049 | 0.0000 | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Scaled CQR | 0.6929 | 0.0129 | 2.4997 | 4.2314 | 0.3454 | 0.0000 | 0.0000 |

### 2.2 Strain-Stratified Diagnostics (Small-Strain Sharpness vs. Large-Strain Coverage)
| target | nominal_level | protocol | strain_bin | n_eval_rows | picp | mpiw | winkler_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G_Gmax | 0.9500 | Leaked Pooled-OOF Fixed Conformal | <1e-3% | 3970 | 1.0000 | 0.1022 | 0.1022 |
| G_Gmax | 0.9500 | Leaked Pooled-OOF Fixed Conformal | 1e-3 to 1e-2% | 4745 | 0.9905 | 0.1284 | 0.1364 |
| G_Gmax | 0.9500 | Leaked Pooled-OOF Fixed Conformal | 1e-2 to 1e-1% | 4030 | 0.8826 | 0.1971 | 0.4082 |
| G_Gmax | 0.9500 | Leaked Pooled-OOF Fixed Conformal | >=1e-1% | 1570 | 0.8809 | 0.2015 | 0.4204 |
| G_Gmax | 0.9500 | Site-Disjoint Fixed / Homoscedastic Conformal | <1e-3% | 3970 | 1.0000 | 0.1054 | 0.1054 |
| G_Gmax | 0.9500 | Site-Disjoint Fixed / Homoscedastic Conformal | 1e-3 to 1e-2% | 4745 | 0.9918 | 0.1322 | 0.1392 |
| G_Gmax | 0.9500 | Site-Disjoint Fixed / Homoscedastic Conformal | 1e-2 to 1e-1% | 4030 | 0.8824 | 0.2039 | 0.4147 |
| G_Gmax | 0.9500 | Site-Disjoint Fixed / Homoscedastic Conformal | >=1e-1% | 1570 | 0.8860 | 0.2088 | 0.4517 |
| G_Gmax | 0.9500 | Site-Disjoint Laplacian Constant Band | <1e-3% | 3970 | 0.9987 | 0.0720 | 0.0724 |
| G_Gmax | 0.9500 | Site-Disjoint Laplacian Constant Band | 1e-3 to 1e-2% | 4745 | 0.9772 | 0.0958 | 0.1216 |
| G_Gmax | 0.9500 | Site-Disjoint Laplacian Constant Band | 1e-2 to 1e-1% | 4030 | 0.7658 | 0.1403 | 0.5765 |
| G_Gmax | 0.9500 | Site-Disjoint Laplacian Constant Band | >=1e-1% | 1570 | 0.7573 | 0.1421 | 0.6108 |
| G_Gmax | 0.9500 | Site-Disjoint Additive CQR | <1e-3% | 3970 | 0.9975 | 0.0644 | 0.0664 |
| G_Gmax | 0.9500 | Site-Disjoint Additive CQR | 1e-3 to 1e-2% | 4745 | 0.9781 | 0.1050 | 0.1281 |
| G_Gmax | 0.9500 | Site-Disjoint Additive CQR | 1e-2 to 1e-1% | 4030 | 0.8921 | 0.2280 | 0.4416 |
| G_Gmax | 0.9500 | Site-Disjoint Additive CQR | >=1e-1% | 1570 | 0.8446 | 0.2076 | 0.5207 |
| G_Gmax | 0.9500 | Site-Disjoint Scaled CQR | <1e-3% | 3970 | 0.9912 | 0.0301 | 0.0370 |
| G_Gmax | 0.9500 | Site-Disjoint Scaled CQR | 1e-3 to 1e-2% | 4745 | 0.9623 | 0.0852 | 0.1291 |
| G_Gmax | 0.9500 | Site-Disjoint Scaled CQR | 1e-2 to 1e-1% | 4030 | 0.9288 | 0.3318 | 0.4966 |
| G_Gmax | 0.9500 | Site-Disjoint Scaled CQR | >=1e-1% | 1570 | 0.8503 | 0.2702 | 0.6238 |
| G_Gmax | 0.6800 | Leaked Pooled-OOF Fixed Conformal | <1e-3% | 3970 | 0.9927 | 0.0223 | 0.0232 |
| G_Gmax | 0.6800 | Leaked Pooled-OOF Fixed Conformal | 1e-3 to 1e-2% | 4745 | 0.8059 | 0.0336 | 0.0590 |
| G_Gmax | 0.6800 | Leaked Pooled-OOF Fixed Conformal | 1e-2 to 1e-1% | 4030 | 0.3568 | 0.0418 | 0.2304 |
| G_Gmax | 0.6800 | Leaked Pooled-OOF Fixed Conformal | >=1e-1% | 1570 | 0.3452 | 0.0419 | 0.2397 |
| G_Gmax | 0.6800 | Site-Disjoint Fixed / Homoscedastic Conformal | <1e-3% | 3970 | 0.9950 | 0.0239 | 0.0247 |
| G_Gmax | 0.6800 | Site-Disjoint Fixed / Homoscedastic Conformal | 1e-3 to 1e-2% | 4745 | 0.8169 | 0.0360 | 0.0605 |
| G_Gmax | 0.6800 | Site-Disjoint Fixed / Homoscedastic Conformal | 1e-2 to 1e-1% | 4030 | 0.3720 | 0.0453 | 0.2317 |
| G_Gmax | 0.6800 | Site-Disjoint Fixed / Homoscedastic Conformal | >=1e-1% | 1570 | 0.3389 | 0.0455 | 0.2435 |
| G_Gmax | 0.6800 | Site-Disjoint Laplacian Constant Band | <1e-3% | 3970 | 0.9960 | 0.0282 | 0.0289 |
| G_Gmax | 0.6800 | Site-Disjoint Laplacian Constant Band | 1e-3 to 1e-2% | 4745 | 0.8556 | 0.0420 | 0.0618 |
| G_Gmax | 0.6800 | Site-Disjoint Laplacian Constant Band | 1e-2 to 1e-1% | 4030 | 0.4283 | 0.0539 | 0.2234 |
| G_Gmax | 0.6800 | Site-Disjoint Laplacian Constant Band | >=1e-1% | 1570 | 0.3898 | 0.0541 | 0.2346 |
| G_Gmax | 0.6800 | Site-Disjoint Additive CQR | <1e-3% | 3970 | 0.9662 | 0.0100 | 0.0118 |
| G_Gmax | 0.6800 | Site-Disjoint Additive CQR | 1e-3 to 1e-2% | 4745 | 0.7094 | 0.0264 | 0.0556 |
| G_Gmax | 0.6800 | Site-Disjoint Additive CQR | 1e-2 to 1e-1% | 4030 | 0.4757 | 0.0644 | 0.2110 |
| G_Gmax | 0.6800 | Site-Disjoint Additive CQR | >=1e-1% | 1570 | 0.4000 | 0.0578 | 0.2330 |
| G_Gmax | 0.6800 | Site-Disjoint Scaled CQR | <1e-3% | 3970 | 0.8743 | 0.0042 | 0.0073 |
| G_Gmax | 0.6800 | Site-Disjoint Scaled CQR | 1e-3 to 1e-2% | 4745 | 0.6333 | 0.0254 | 0.0553 |
| G_Gmax | 0.6800 | Site-Disjoint Scaled CQR | 1e-2 to 1e-1% | 4030 | 0.5963 | 0.0899 | 0.2047 |
| G_Gmax | 0.6800 | Site-Disjoint Scaled CQR | >=1e-1% | 1570 | 0.5019 | 0.0780 | 0.2271 |
| Damping_Ratio_pct | 0.9500 | Leaked Pooled-OOF Fixed Conformal | <1e-3% | 3040 | 0.9941 | 5.6088 | 5.6595 |
| Damping_Ratio_pct | 0.9500 | Leaked Pooled-OOF Fixed Conformal | 1e-3 to 1e-2% | 4740 | 0.9937 | 5.9209 | 5.9646 |
| Damping_Ratio_pct | 0.9500 | Leaked Pooled-OOF Fixed Conformal | 1e-2 to 1e-1% | 4020 | 0.9321 | 6.4762 | 10.0426 |
| Damping_Ratio_pct | 0.9500 | Leaked Pooled-OOF Fixed Conformal | >=1e-1% | 1565 | 0.7866 | 6.5095 | 23.7070 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Fixed / Homoscedastic Conformal | <1e-3% | 3040 | 0.9908 | 5.8554 | 6.0579 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Fixed / Homoscedastic Conformal | 1e-3 to 1e-2% | 4740 | 0.9897 | 6.1930 | 6.4230 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Fixed / Homoscedastic Conformal | 1e-2 to 1e-1% | 4020 | 0.9398 | 6.9236 | 10.1296 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Fixed / Homoscedastic Conformal | >=1e-1% | 1565 | 0.7891 | 7.0239 | 23.1997 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Laplacian Constant Band | <1e-3% | 3040 | 0.9865 | 5.2912 | 5.6766 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Laplacian Constant Band | 1e-3 to 1e-2% | 4740 | 0.9821 | 5.5594 | 5.9977 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Laplacian Constant Band | 1e-2 to 1e-1% | 4020 | 0.9189 | 5.9801 | 10.2689 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Laplacian Constant Band | >=1e-1% | 1565 | 0.7425 | 5.9836 | 26.0457 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Additive CQR | <1e-3% | 3040 | 0.9816 | 5.1735 | 5.9096 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Additive CQR | 1e-3 to 1e-2% | 4740 | 0.9741 | 5.4475 | 6.2639 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Additive CQR | 1e-2 to 1e-1% | 4020 | 0.9279 | 6.7343 | 10.0962 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Additive CQR | >=1e-1% | 1565 | 0.8115 | 8.3123 | 24.6935 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Scaled CQR | <1e-3% | 3040 | 0.9674 | 4.5635 | 5.7936 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Scaled CQR | 1e-3 to 1e-2% | 4740 | 0.9589 | 4.8074 | 6.1011 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Scaled CQR | 1e-2 to 1e-1% | 4020 | 0.9254 | 7.5745 | 10.8130 |
| Damping_Ratio_pct | 0.9500 | Site-Disjoint Scaled CQR | >=1e-1% | 1565 | 0.8543 | 12.1606 | 26.4134 |
| Damping_Ratio_pct | 0.6800 | Leaked Pooled-OOF Fixed Conformal | <1e-3% | 3040 | 0.7855 | 1.9079 | 2.6550 |
| Damping_Ratio_pct | 0.6800 | Leaked Pooled-OOF Fixed Conformal | 1e-3 to 1e-2% | 4740 | 0.7882 | 1.9079 | 2.7757 |
| Damping_Ratio_pct | 0.6800 | Leaked Pooled-OOF Fixed Conformal | 1e-2 to 1e-1% | 4020 | 0.6174 | 1.9079 | 4.9575 |
| Damping_Ratio_pct | 0.6800 | Leaked Pooled-OOF Fixed Conformal | >=1e-1% | 1565 | 0.3157 | 1.9079 | 10.4565 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Fixed / Homoscedastic Conformal | <1e-3% | 3040 | 0.7967 | 2.0411 | 2.7342 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Fixed / Homoscedastic Conformal | 1e-3 to 1e-2% | 4740 | 0.7962 | 2.0488 | 2.8742 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Fixed / Homoscedastic Conformal | 1e-2 to 1e-1% | 4020 | 0.6249 | 2.0392 | 4.9129 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Fixed / Homoscedastic Conformal | >=1e-1% | 1565 | 0.3118 | 2.0251 | 10.3383 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Laplacian Constant Band | <1e-3% | 3040 | 0.8342 | 2.2854 | 2.8502 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Laplacian Constant Band | 1e-3 to 1e-2% | 4740 | 0.8306 | 2.2976 | 2.9893 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Laplacian Constant Band | 1e-2 to 1e-1% | 4020 | 0.6679 | 2.2883 | 4.9062 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Laplacian Constant Band | >=1e-1% | 1565 | 0.3457 | 2.2760 | 10.0791 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Additive CQR | <1e-3% | 3040 | 0.7671 | 1.8826 | 2.6802 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Additive CQR | 1e-3 to 1e-2% | 4740 | 0.7388 | 1.7747 | 2.7646 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Additive CQR | 1e-2 to 1e-1% | 4020 | 0.6557 | 2.2237 | 4.7010 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Additive CQR | >=1e-1% | 1565 | 0.4965 | 3.1120 | 9.2273 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Scaled CQR | <1e-3% | 3040 | 0.7303 | 1.8723 | 2.8118 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Scaled CQR | 1e-3 to 1e-2% | 4740 | 0.6783 | 1.6310 | 2.8222 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Scaled CQR | 1e-2 to 1e-1% | 4020 | 0.6908 | 2.8614 | 4.8628 |
| Damping_Ratio_pct | 0.6800 | Site-Disjoint Scaled CQR | >=1e-1% | 1565 | 0.6703 | 5.4206 | 9.6352 |

## 3. Layer 5: Frozen External `R3-LAB` Generalization & Genealogy Audit (`Experiment E`)
All Facciorusso models (`164` curves) are frozen with zero fine-tuning and tested strictly out-of-sample using harmonized pre-test features (`log10_gamma`, `PI_pct`, `LL_pct`, `log10_p_eff`, `UnitWeight_kN_m3`, `depth_m`; plus `OCR` in the Exact-OCR subset and `OCR=1.0` in the Common-Feature regime).

### 3.1 Clean `R3-LAB` Generalization — Ciancimino et al. (2023) (`0` Duplicates with Facciorusso)
#### Main Apparatus Benchmarks (`Common-Feature / OCR=1.0` & `UniRoma1 f=0.25 Hz`)
| target | subgroup | darendeli_freq | model | n_curves | n_points | r2 | mae | rmse | a20_pct | curve_mean_r2 | mono_curve_violation_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G_Gmax | PoliTO RC Fine-Grained (All 104) | 1.0 Hz | Exact Darendeli (2001) | 104 | 1539 | 0.9136 | 0.0534 | 0.0731 | 87.6543 | 0.6555 | 0.0000 |
| G_Gmax | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | GPR | 104 | 1539 | 0.9273 | 0.0483 | 0.0670 | 88.8889 | 0.7332 | 42.3077 |
| G_Gmax | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | ExtraTrees | 104 | 1539 | 0.9542 | 0.0357 | 0.0532 | 90.3834 | 0.9235 | 54.8077 |
| G_Gmax | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | CatBoost | 104 | 1539 | 0.9447 | 0.0392 | 0.0585 | 89.9935 | 0.8908 | 34.6154 |
| G_Gmax | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | XGBoost | 104 | 1539 | 0.9501 | 0.0378 | 0.0556 | 90.7083 | 0.9180 | 42.3077 |
| G_Gmax | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | CatBoost-PhysRes-TotalIso | 104 | 1539 | 0.9408 | 0.0397 | 0.0605 | 89.4087 | 0.9168 | 0.0000 |
| G_Gmax | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | ExtraTrees-PhysRes-TotalIso | 104 | 1539 | 0.9499 | 0.0367 | 0.0557 | 91.2930 | 0.9256 | 0.0000 |
| G_Gmax | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | XGBoost-PhysRes-TotalIso | 104 | 1539 | 0.9443 | 0.0384 | 0.0587 | 90.1884 | 0.9175 | 0.0000 |
| G_Gmax | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | Ensemble-PhysRes-TotalIso | 104 | 1539 | 0.9449 | 0.0382 | 0.0584 | 90.2534 | 0.9232 | 0.0000 |
| G_Gmax | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz | Exact Darendeli (2001) | 103 | 1532 | 0.9153 | 0.0530 | 0.0724 | 87.7285 | 0.8336 | 0.0000 |
| G_Gmax | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | GPR | 103 | 1532 | 0.9289 | 0.0478 | 0.0663 | 88.8381 | 0.8946 | 42.7184 |
| G_Gmax | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | ExtraTrees | 103 | 1532 | 0.9541 | 0.0357 | 0.0533 | 90.3394 | 0.9344 | 54.3689 |
| G_Gmax | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | CatBoost | 103 | 1532 | 0.9449 | 0.0392 | 0.0584 | 89.9478 | 0.9257 | 33.9806 |
| G_Gmax | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | XGBoost | 103 | 1532 | 0.9500 | 0.0378 | 0.0556 | 90.6658 | 0.9283 | 41.7476 |
| G_Gmax | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | CatBoost-PhysRes-TotalIso | 103 | 1532 | 0.9405 | 0.0398 | 0.0607 | 89.3603 | 0.9167 | 0.0000 |
| G_Gmax | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | ExtraTrees-PhysRes-TotalIso | 103 | 1532 | 0.9497 | 0.0368 | 0.0558 | 91.2533 | 0.9279 | 0.0000 |
| G_Gmax | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | XGBoost-PhysRes-TotalIso | 103 | 1532 | 0.9442 | 0.0385 | 0.0588 | 90.1436 | 0.9236 | 0.0000 |
| G_Gmax | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | Ensemble-PhysRes-TotalIso | 103 | 1532 | 0.9447 | 0.0384 | 0.0585 | 90.2089 | 0.9226 | 0.0000 |
| G_Gmax | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz | Exact Darendeli (2001) | 12 | 213 | 0.8515 | 0.0527 | 0.0740 | 87.7934 | 0.8408 | 0.0000 |
| G_Gmax | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | GPR | 12 | 213 | 0.8004 | 0.0599 | 0.0858 | 88.7324 | 0.6893 | 41.6667 |
| G_Gmax | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | ExtraTrees | 12 | 213 | 0.9393 | 0.0305 | 0.0473 | 94.3662 | 0.9381 | 58.3333 |
| G_Gmax | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | CatBoost | 12 | 213 | 0.9274 | 0.0325 | 0.0518 | 94.8357 | 0.9438 | 66.6667 |
| G_Gmax | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | XGBoost | 12 | 213 | 0.9259 | 0.0335 | 0.0523 | 94.3662 | 0.9332 | 75.0000 |
| G_Gmax | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | CatBoost-PhysRes-TotalIso | 12 | 213 | 0.8750 | 0.0412 | 0.0679 | 91.0798 | 0.9021 | 0.0000 |
| G_Gmax | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | ExtraTrees-PhysRes-TotalIso | 12 | 213 | 0.8829 | 0.0419 | 0.0657 | 92.4883 | 0.9050 | 0.0000 |
| G_Gmax | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | XGBoost-PhysRes-TotalIso | 12 | 213 | 0.8922 | 0.0400 | 0.0631 | 93.8967 | 0.9118 | 0.0000 |
| G_Gmax | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | Ensemble-PhysRes-TotalIso | 12 | 213 | 0.8824 | 0.0408 | 0.0659 | 91.5493 | 0.9054 | 0.0000 |
| G_Gmax | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz | Exact Darendeli (2001) | 127 | 888 | 0.8539 | 0.0766 | 0.1045 | 72.5225 | 0.4737 | 0.0000 |
| G_Gmax | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | GPR | 127 | 888 | 0.8579 | 0.0758 | 0.1031 | 73.4234 | 0.5494 | 40.1575 |
| G_Gmax | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | ExtraTrees | 127 | 888 | 0.8808 | 0.0621 | 0.0944 | 72.4099 | 0.4433 | 3.1496 |
| G_Gmax | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | CatBoost | 127 | 888 | 0.8976 | 0.0584 | 0.0875 | 75.5631 | 0.5632 | 28.3465 |
| G_Gmax | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | XGBoost | 127 | 888 | 0.8894 | 0.0614 | 0.0909 | 72.8604 | 0.4785 | 25.1969 |
| G_Gmax | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | CatBoost-PhysRes-TotalIso | 127 | 888 | 0.8939 | 0.0601 | 0.0891 | 71.8468 | 0.6022 | 0.0000 |
| G_Gmax | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | ExtraTrees-PhysRes-TotalIso | 127 | 888 | 0.8928 | 0.0594 | 0.0895 | 73.5360 | 0.6154 | 0.0000 |
| G_Gmax | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | XGBoost-PhysRes-TotalIso | 127 | 888 | 0.9015 | 0.0577 | 0.0858 | 73.5360 | 0.6343 | 0.0000 |
| G_Gmax | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | Ensemble-PhysRes-TotalIso | 127 | 888 | 0.8940 | 0.0596 | 0.0890 | 73.6486 | 0.6091 | 0.0000 |
| G_Gmax | UniRoma1 CDSDSS Fine-Grained (All 127, f=0.25 Hz) | 0.25 Hz (CDSDSS) | Exact Darendeli (2001) | 127 | 888 | 0.8539 | 0.0766 | 0.1045 | 72.5225 | 0.4737 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC Fine-Grained (All 104) | 1.0 Hz | Exact Darendeli (2001) | 104 | 1539 | 0.5817 | 2.4936 | 3.4517 | 22.2222 | 0.4807 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | GPR | 104 | 1539 | 0.6016 | 2.1703 | 3.3684 | 42.0403 | 0.4789 | 60.5769 |
| Damping_Ratio_pct | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | ExtraTrees | 104 | 1539 | 0.6591 | 1.9100 | 3.1159 | 45.1592 | 0.6487 | 74.0385 |
| Damping_Ratio_pct | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | CatBoost | 104 | 1539 | 0.6582 | 1.9474 | 3.1201 | 43.5348 | 0.6269 | 33.6538 |
| Damping_Ratio_pct | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | XGBoost | 104 | 1539 | 0.6571 | 1.9560 | 3.1250 | 41.9753 | 0.6399 | 48.0769 |
| Damping_Ratio_pct | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | CatBoost-PhysRes-TotalIso | 104 | 1539 | 0.6665 | 1.9184 | 3.0819 | 43.2749 | 0.6536 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | ExtraTrees-PhysRes-TotalIso | 104 | 1539 | 0.6766 | 1.8723 | 3.0351 | 46.0689 | 0.6725 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | XGBoost-PhysRes-TotalIso | 104 | 1539 | 0.6531 | 1.9643 | 3.1433 | 42.2352 | 0.6441 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC Fine-Grained (All 104) | 1.0 Hz (train prior) | Ensemble-PhysRes-TotalIso | 104 | 1539 | 0.6690 | 1.9041 | 3.0702 | 44.0546 | 0.6649 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz | Exact Darendeli (2001) | 103 | 1532 | 0.5815 | 2.4997 | 3.4584 | 22.1932 | 0.4940 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | GPR | 103 | 1532 | 0.6018 | 2.1722 | 3.3737 | 42.1671 | 0.5095 | 61.1650 |
| Damping_Ratio_pct | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | ExtraTrees | 103 | 1532 | 0.6591 | 1.9129 | 3.1215 | 45.1697 | 0.6651 | 73.7864 |
| Damping_Ratio_pct | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | CatBoost | 103 | 1532 | 0.6583 | 1.9488 | 3.1250 | 43.6684 | 0.6533 | 33.0097 |
| Damping_Ratio_pct | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | XGBoost | 103 | 1532 | 0.6570 | 1.9597 | 3.1309 | 41.9060 | 0.6531 | 47.5728 |
| Damping_Ratio_pct | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | CatBoost-PhysRes-TotalIso | 103 | 1532 | 0.6664 | 1.9222 | 3.0879 | 43.3420 | 0.6632 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | ExtraTrees-PhysRes-TotalIso | 103 | 1532 | 0.6765 | 1.8756 | 3.0408 | 46.2141 | 0.6847 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | XGBoost-PhysRes-TotalIso | 103 | 1532 | 0.6529 | 1.9687 | 3.1496 | 42.2977 | 0.6522 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC excl. 252_POLITO (103) | 1.0 Hz (train prior) | Ensemble-PhysRes-TotalIso | 103 | 1532 | 0.6689 | 1.9078 | 3.0762 | 44.1906 | 0.6748 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz | Exact Darendeli (2001) | 12 | 213 | 0.1741 | 2.9771 | 4.0905 | 6.1033 | 0.1422 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | GPR | 12 | 213 | 0.1980 | 2.8942 | 4.0310 | 30.0469 | -0.1538 | 66.6667 |
| Damping_Ratio_pct | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | ExtraTrees | 12 | 213 | 0.5905 | 1.7463 | 2.8804 | 44.1315 | 0.6471 | 91.6667 |
| Damping_Ratio_pct | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | CatBoost | 12 | 213 | 0.6239 | 1.7379 | 2.7603 | 36.6197 | 0.6800 | 25.0000 |
| Damping_Ratio_pct | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | XGBoost | 12 | 213 | 0.5988 | 1.7972 | 2.8512 | 36.1502 | 0.6534 | 83.3333 |
| Damping_Ratio_pct | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | CatBoost-PhysRes-TotalIso | 12 | 213 | 0.5707 | 1.8540 | 2.9492 | 38.4977 | 0.6232 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | ExtraTrees-PhysRes-TotalIso | 12 | 213 | 0.5453 | 1.8439 | 3.0352 | 43.1925 | 0.5975 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | XGBoost-PhysRes-TotalIso | 12 | 213 | 0.5383 | 1.9312 | 3.0585 | 37.5587 | 0.5897 | 0.0000 |
| Damping_Ratio_pct | PoliTO RC High-Stress OOD (p'>450 kPa) | 1.0 Hz (train prior) | Ensemble-PhysRes-TotalIso | 12 | 213 | 0.5597 | 1.8661 | 2.9867 | 36.1502 | 0.6137 | 0.0000 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz | Exact Darendeli (2001) | 127 | 888 | 0.7882 | 1.5926 | 2.3440 | 36.7117 | 0.0320 | 0.7874 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | GPR | 127 | 888 | 0.7181 | 1.8864 | 2.7041 | 31.1937 | 0.0296 | 66.1417 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | ExtraTrees | 127 | 888 | 0.8045 | 1.6890 | 2.2520 | 33.3333 | -0.4915 | 48.8189 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | CatBoost | 127 | 888 | 0.8152 | 1.6317 | 2.1896 | 34.9099 | -0.4311 | 29.1339 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | XGBoost | 127 | 888 | 0.8044 | 1.6937 | 2.2529 | 33.7838 | -0.6254 | 33.8583 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | CatBoost-PhysRes-TotalIso | 127 | 888 | 0.8238 | 1.5805 | 2.1378 | 35.3604 | -0.2598 | 0.0000 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | ExtraTrees-PhysRes-TotalIso | 127 | 888 | 0.8094 | 1.6852 | 2.2234 | 32.9955 | -0.2126 | 0.0000 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | XGBoost-PhysRes-TotalIso | 127 | 888 | 0.8055 | 1.6927 | 2.2463 | 33.5586 | -0.4035 | 0.0000 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Fine-Grained (All 127) | 1.0 Hz (train prior) | Ensemble-PhysRes-TotalIso | 127 | 888 | 0.8191 | 1.6246 | 2.1666 | 33.8964 | -0.3065 | 0.0000 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Fine-Grained (All 127, f=0.25 Hz) | 0.25 Hz (CDSDSS) | Exact Darendeli (2001) | 127 | 888 | 0.8081 | 1.5903 | 2.2313 | 30.6306 | 0.1582 | 0.7874 |

- **Verification Note on CDSDSS `Exact Darendeli (2001)` Damping Violation (`0.7874%` = `1 / 127` curves):** The sole violating curve is UniRoma1 specimen `045_UNIROMA1` (`PI = 12.9%`, `p' = 174.7 kPa`, `max gamma = 6.6416%`), where Darendeli's $(G/G_{\max})^{0.1}\,D_{\mathrm{Masing}}(\gamma)$ term exhibits its known large-strain modulus-decay rollover above $\gamma \approx 3\%$ (`20.7062%` at `3.1511%` dropping to `20.4305%` at `6.6416%`), rather than a sorting bug.

#### OCR Sensitivity (`Exact-OCR` vs. `OCR=1.0` on Identical Measured-OCR Curves)
| target | subgroup | ocr_regime | model | n_train_curves | n_train_points | n_curves | n_points | r2 | mae | a20_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G_Gmax | PoliTO RC Measured-OCR Curves (OCR=1.0 baseline) | Common-Feature (OCR=1.0) | Exact Darendeli (2001) | 0 | 0 | 47 | 640 | 0.9048 | 0.0581 | 88.4375 |
| G_Gmax | PoliTO RC Measured-OCR Curves (OCR=1.0 baseline) | Common-Feature (OCR=1.0) | CatBoost | 164 | 2863 | 47 | 640 | 0.9358 | 0.0447 | 86.2500 |
| G_Gmax | PoliTO RC Measured-OCR Curves (OCR=1.0 baseline) | Common-Feature (OCR=1.0) | CatBoost-PhysRes-TotalIso | 164 | 2863 | 47 | 640 | 0.9419 | 0.0418 | 87.3438 |
| G_Gmax | PoliTO RC Measured-OCR Curves (OCR=1.0 baseline) | Common-Feature (OCR=1.0) | Ensemble-PhysRes-TotalIso | 164 | 2863 | 47 | 640 | 0.9457 | 0.0404 | 88.1250 |
| G_Gmax | PoliTO RC Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | Exact Darendeli (2001) | 0 | 0 | 47 | 640 | 0.9176 | 0.0542 | 88.1250 |
| G_Gmax | PoliTO RC Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | CatBoost | 164 | 2863 | 47 | 640 | 0.9383 | 0.0429 | 87.0312 |
| G_Gmax | PoliTO RC Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | CatBoost-PhysRes-TotalIso | 164 | 2863 | 47 | 640 | 0.9395 | 0.0412 | 87.8125 |
| G_Gmax | PoliTO RC Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | Ensemble-PhysRes-TotalIso | 164 | 2863 | 47 | 640 | 0.9434 | 0.0402 | 88.2812 |
| G_Gmax | UniRoma1 CDSDSS Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | Exact Darendeli (2001) | 0 | 0 | 74 | 492 | 0.8466 | 0.0702 | 78.6585 |
| G_Gmax | UniRoma1 CDSDSS Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | CatBoost | 164 | 2863 | 74 | 492 | 0.8358 | 0.0672 | 75.4065 |
| G_Gmax | UniRoma1 CDSDSS Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | CatBoost-PhysRes-TotalIso | 164 | 2863 | 74 | 492 | 0.8444 | 0.0654 | 74.1870 |
| G_Gmax | UniRoma1 CDSDSS Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | Ensemble-PhysRes-TotalIso | 164 | 2863 | 74 | 492 | 0.8457 | 0.0647 | 74.5935 |
| Damping_Ratio_pct | PoliTO RC Measured-OCR Curves (OCR=1.0 baseline) | Common-Feature (OCR=1.0) | Exact Darendeli (2001) | 0 | 0 | 47 | 640 | 0.6904 | 2.0339 | 33.2812 |
| Damping_Ratio_pct | PoliTO RC Measured-OCR Curves (OCR=1.0 baseline) | Common-Feature (OCR=1.0) | CatBoost | 164 | 2673 | 47 | 640 | 0.6958 | 1.7642 | 44.6875 |
| Damping_Ratio_pct | PoliTO RC Measured-OCR Curves (OCR=1.0 baseline) | Common-Feature (OCR=1.0) | CatBoost-PhysRes-TotalIso | 164 | 2673 | 47 | 640 | 0.7256 | 1.6664 | 45.7812 |
| Damping_Ratio_pct | PoliTO RC Measured-OCR Curves (OCR=1.0 baseline) | Common-Feature (OCR=1.0) | Ensemble-PhysRes-TotalIso | 164 | 2673 | 47 | 640 | 0.7297 | 1.6389 | 47.1875 |
| Damping_Ratio_pct | PoliTO RC Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | Exact Darendeli (2001) | 0 | 0 | 47 | 640 | 0.6606 | 2.1031 | 31.4063 |
| Damping_Ratio_pct | PoliTO RC Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | CatBoost | 164 | 2673 | 47 | 640 | 0.6699 | 1.8531 | 40.6250 |
| Damping_Ratio_pct | PoliTO RC Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | CatBoost-PhysRes-TotalIso | 164 | 2673 | 47 | 640 | 0.6970 | 1.7793 | 40.7812 |
| Damping_Ratio_pct | PoliTO RC Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | Ensemble-PhysRes-TotalIso | 164 | 2673 | 47 | 640 | 0.7059 | 1.7377 | 43.1250 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | Exact Darendeli (2001) | 0 | 0 | 74 | 492 | 0.7891 | 1.4463 | 33.3333 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | CatBoost | 164 | 2673 | 74 | 492 | 0.7576 | 1.7990 | 22.9675 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | CatBoost-PhysRes-TotalIso | 164 | 2673 | 74 | 492 | 0.7576 | 1.7087 | 28.4553 |
| Damping_Ratio_pct | UniRoma1 CDSDSS Measured-OCR Curves (Exact OCR) | Exact-OCR Subset | Ensemble-PhysRes-TotalIso | 164 | 2673 | 74 | 492 | 0.7499 | 1.7318 | 28.4553 |

#### Apparatus Damping Sensitivity (`PoliTO RC` by `D_method`: `FVD` vs. `HPB` vs. `RF`)
| subgroup | model | n_curves | n_points | r2 | mae | rmse | a20_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PoliTO RC D_method: FVD | Exact Darendeli (2001) | 22 | 358 | 0.7239 | 2.7519 | 3.3415 | 17.5978 |
| PoliTO RC D_method: FVD | GPR | 22 | 358 | 0.6616 | 2.4860 | 3.6988 | 43.5754 |
| PoliTO RC D_method: FVD | ExtraTrees | 22 | 358 | 0.6403 | 2.6952 | 3.8138 | 31.8436 |
| PoliTO RC D_method: FVD | CatBoost | 22 | 358 | 0.6232 | 2.7587 | 3.9033 | 31.2849 |
| PoliTO RC D_method: FVD | XGBoost | 22 | 358 | 0.6318 | 2.7344 | 3.8582 | 25.6983 |
| PoliTO RC D_method: FVD | CatBoost-PhysRes-TotalIso | 22 | 358 | 0.6488 | 2.6401 | 3.7681 | 30.4469 |
| PoliTO RC D_method: FVD | ExtraTrees-PhysRes-TotalIso | 22 | 358 | 0.6833 | 2.5400 | 3.5784 | 29.0503 |
| PoliTO RC D_method: FVD | XGBoost-PhysRes-TotalIso | 22 | 358 | 0.6363 | 2.7300 | 3.8349 | 27.0950 |
| PoliTO RC D_method: FVD | Ensemble-PhysRes-TotalIso | 22 | 358 | 0.6612 | 2.6261 | 3.7013 | 28.4916 |
| PoliTO RC D_method: HPB | Exact Darendeli (2001) | 58 | 847 | 0.3101 | 2.5558 | 3.7873 | 18.4179 |
| PoliTO RC D_method: HPB | GPR | 58 | 847 | 0.4368 | 2.1005 | 3.4218 | 40.1417 |
| PoliTO RC D_method: HPB | ExtraTrees | 58 | 847 | 0.5283 | 1.7658 | 3.1315 | 48.6423 |
| PoliTO RC D_method: HPB | CatBoost | 58 | 847 | 0.5396 | 1.7864 | 3.0941 | 45.9268 |
| PoliTO RC D_method: HPB | XGBoost | 58 | 847 | 0.5268 | 1.8351 | 3.1366 | 42.9752 |
| PoliTO RC D_method: HPB | CatBoost-PhysRes-TotalIso | 58 | 847 | 0.5468 | 1.7707 | 3.0696 | 46.2810 |
| PoliTO RC D_method: HPB | ExtraTrees-PhysRes-TotalIso | 58 | 847 | 0.5383 | 1.7433 | 3.0984 | 50.6494 |
| PoliTO RC D_method: HPB | XGBoost-PhysRes-TotalIso | 58 | 847 | 0.5168 | 1.8386 | 3.1696 | 43.6836 |
| PoliTO RC D_method: HPB | Ensemble-PhysRes-TotalIso | 58 | 847 | 0.5451 | 1.7507 | 3.0752 | 47.9339 |
| PoliTO RC D_method: RF | Exact Darendeli (2001) | 24 | 334 | 0.7682 | 2.0589 | 2.5610 | 36.8263 |
| PoliTO RC D_method: RF | GPR | 24 | 334 | 0.7200 | 2.0091 | 2.8150 | 45.2096 |
| PoliTO RC D_method: RF | ExtraTrees | 24 | 334 | 0.8489 | 1.4343 | 2.0680 | 50.5988 |
| PoliTO RC D_method: RF | CatBoost | 24 | 334 | 0.8499 | 1.4857 | 2.0610 | 50.5988 |
| PoliTO RC D_method: RF | XGBoost | 24 | 334 | 0.8554 | 1.4283 | 2.0227 | 56.8862 |
| PoliTO RC D_method: RF | CatBoost-PhysRes-TotalIso | 24 | 334 | 0.8356 | 1.5195 | 2.1566 | 49.4012 |
| PoliTO RC D_method: RF | ExtraTrees-PhysRes-TotalIso | 24 | 334 | 0.8454 | 1.4836 | 2.0917 | 52.6946 |
| PoliTO RC D_method: RF | XGBoost-PhysRes-TotalIso | 24 | 334 | 0.8485 | 1.4622 | 2.0705 | 54.7904 |
| PoliTO RC D_method: RF | Ensemble-PhysRes-TotalIso | 24 | 334 | 0.8316 | 1.5193 | 2.1832 | 50.8982 |

#### Frozen External UQ Transfer on `PoliTO RC Fine-Grained` (`104` Curves, `1,539` Points)
| target | nominal_level | protocol | strain_bin | n_eval_rows | picp | mpiw | winkler_score | sharpness_ratio_small_to_large | lower_mono_pair_violation_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Fixed Conformal | overall | 1539 | 0.8954 | 0.1642 | 0.3670 | 0.5105 | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Fixed Conformal | <1e-3% | 220 | 1.0000 | 0.0996 | 0.0996 | NaN | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Fixed Conformal | 1e-3 to 1e-2% | 354 | 0.9915 | 0.1244 | 0.1319 | NaN | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Fixed Conformal | 1e-2 to 1e-1% | 801 | 0.8365 | 0.1932 | 0.5153 | NaN | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Fixed Conformal | >=1e-1% | 164 | 0.8354 | 0.1951 | 0.5094 | NaN | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Additive CQR | overall | 1539 | 0.9058 | 0.1642 | 0.3259 | 0.2585 | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Additive CQR | <1e-3% | 220 | 0.9909 | 0.0505 | 0.0509 | NaN | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Additive CQR | 1e-3 to 1e-2% | 354 | 0.9718 | 0.0893 | 0.1153 | NaN | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Additive CQR | 1e-2 to 1e-1% | 801 | 0.8801 | 0.2221 | 0.4590 | NaN | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Additive CQR | >=1e-1% | 164 | 0.7744 | 0.1952 | 0.4986 | NaN | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Scaled CQR | overall | 1539 | 0.9227 | 0.1965 | 0.3163 | 0.0793 | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Scaled CQR | <1e-3% | 220 | 0.9455 | 0.0187 | 0.0454 | NaN | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Scaled CQR | 1e-3 to 1e-2% | 354 | 0.9237 | 0.0684 | 0.1295 | NaN | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Scaled CQR | 1e-2 to 1e-1% | 801 | 0.9313 | 0.2939 | 0.4432 | NaN | 0.0000 |
| G_Gmax | 0.9500 | Frozen Site-Disjoint Scaled CQR | >=1e-1% | 164 | 0.8476 | 0.2360 | 0.4632 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Fixed Conformal | overall | 1539 | 0.4353 | 0.0339 | 0.1973 | 0.5478 | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Fixed Conformal | <1e-3% | 220 | 0.9591 | 0.0209 | 0.0243 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Fixed Conformal | 1e-3 to 1e-2% | 354 | 0.6977 | 0.0307 | 0.0723 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Fixed Conformal | 1e-2 to 1e-1% | 801 | 0.2247 | 0.0380 | 0.2803 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Fixed Conformal | >=1e-1% | 164 | 0.1951 | 0.0381 | 0.2941 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Additive CQR | overall | 1539 | 0.5211 | 0.0498 | 0.1586 | 0.0905 | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Additive CQR | <1e-3% | 220 | 0.7545 | 0.0060 | 0.0192 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Additive CQR | 1e-3 to 1e-2% | 354 | 0.6243 | 0.0238 | 0.0648 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Additive CQR | 1e-2 to 1e-1% | 801 | 0.4469 | 0.0701 | 0.2250 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Additive CQR | >=1e-1% | 164 | 0.3476 | 0.0660 | 0.2243 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Scaled CQR | overall | 1539 | 0.5861 | 0.0682 | 0.1504 | 0.0396 | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Scaled CQR | <1e-3% | 220 | 0.5909 | 0.0037 | 0.0219 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Scaled CQR | 1e-3 to 1e-2% | 354 | 0.6412 | 0.0279 | 0.0654 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Scaled CQR | 1e-2 to 1e-1% | 801 | 0.5818 | 0.0988 | 0.2134 | NaN | 0.0000 |
| G_Gmax | 0.6800 | Frozen Site-Disjoint Scaled CQR | >=1e-1% | 164 | 0.4817 | 0.0925 | 0.1987 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Fixed Conformal | overall | 1539 | 0.8324 | 6.3419 | 26.3567 | 0.8999 | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Fixed Conformal | <1e-3% | 220 | 1.0000 | 5.9050 | 5.9050 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Fixed Conformal | 1e-3 to 1e-2% | 354 | 0.9915 | 6.0552 | 6.2050 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Fixed Conformal | 1e-2 to 1e-1% | 801 | 0.7978 | 6.5436 | 29.5688 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Fixed Conformal | >=1e-1% | 164 | 0.4329 | 6.5616 | 81.6011 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Additive CQR | overall | 1539 | 0.8356 | 5.6924 | 24.1996 | 0.5815 | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Additive CQR | <1e-3% | 220 | 1.0000 | 4.6058 | 4.6058 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Additive CQR | 1e-3 to 1e-2% | 354 | 0.9605 | 4.6800 | 5.2579 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Additive CQR | 1e-2 to 1e-1% | 801 | 0.7965 | 5.9819 | 29.7491 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Additive CQR | >=1e-1% | 164 | 0.5366 | 7.9211 | 64.2653 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Scaled CQR | overall | 1539 | 0.8525 | 6.0001 | 20.2730 | 0.3646 | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Scaled CQR | <1e-3% | 220 | 0.9500 | 3.8868 | 4.4353 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Scaled CQR | 1e-3 to 1e-2% | 354 | 0.9435 | 3.9306 | 5.3226 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Scaled CQR | 1e-2 to 1e-1% | 801 | 0.8277 | 6.5412 | 26.1107 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.9500 | Frozen Site-Disjoint Scaled CQR | >=1e-1% | 164 | 0.6463 | 10.6594 | 45.2777 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Fixed Conformal | overall | 1539 | 0.4769 | 1.9820 | 9.3593 | 1.0000 | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Fixed Conformal | <1e-3% | 220 | 0.6045 | 1.9820 | 3.3236 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Fixed Conformal | 1e-3 to 1e-2% | 354 | 0.6780 | 1.9820 | 3.3527 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Fixed Conformal | 1e-2 to 1e-1% | 801 | 0.4132 | 1.9820 | 10.8141 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Fixed Conformal | >=1e-1% | 164 | 0.1829 | 1.9820 | 23.3159 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Additive CQR | overall | 1539 | 0.4769 | 2.1579 | 8.9760 | 0.4858 | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Additive CQR | <1e-3% | 220 | 0.5591 | 1.7093 | 3.1239 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Additive CQR | 1e-3 to 1e-2% | 354 | 0.6215 | 1.6114 | 3.2873 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Additive CQR | 1e-2 to 1e-1% | 801 | 0.4282 | 2.2442 | 10.7985 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Additive CQR | >=1e-1% | 164 | 0.2927 | 3.5182 | 20.2045 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Scaled CQR | overall | 1539 | 0.5036 | 2.6719 | 8.4977 | 0.2862 | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Scaled CQR | <1e-3% | 220 | 0.5591 | 1.6476 | 3.1700 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Scaled CQR | 1e-3 to 1e-2% | 354 | 0.5706 | 1.4643 | 3.3547 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Scaled CQR | 1e-2 to 1e-1% | 801 | 0.4707 | 2.8554 | 10.2991 | NaN | 0.0000 |
| Damping_Ratio_pct | 0.6800 | Frozen Site-Disjoint Scaled CQR | >=1e-1% | 164 | 0.4451 | 5.7562 | 17.9483 | NaN | 0.0000 |

### 3.2 Gaudiosi et al. (2023) Fine-Grained Audit & Cross-Database Genealogy Inflation
Evaluates frozen Facciorusso (`164`) models AND Borderon-replication (`Facciorusso 164 + Ciancimino 231 FG = 395`) models separately on **duplicate overlap curves** vs. **contaminated full Gaudiosi FG** vs. **clean deduplicated Gaudiosi FG**. Sample-count reconciliation: (i) out of `52` total duplicate curves (`11` Facciorusso + `41` Ciancimino), `7` Ciancimino duplicates (`GAU_000`, `GAU_010`, `GAU_026`, `GAU_029`, `GAU_163`, `GAU_170`, `GAU_479`) lack `PI_pct` (leaving `45` feature-complete duplicates), and `3` (`GAU_089`, `GAU_197`, `GAU_198`) carry `USCS = OH` (leaving exact `42` fine-grained USCS duplicates: `10` Fac + `32` Cian); (ii) out of `325` fine-grained USCS curves (`283` clean + `42` dup), `8` non-duplicate FG curves (`GAU_069`, `GAU_205`, `GAU_207`, `GAU_292`, `GAU_333`, `GAU_334`, `GAU_343`, `GAU_397`) lack confining stress `p_eff_kpa`, yielding `317` Full FG and `275` Clean Deduplicated FG curves.

| train_archive | target | subgroup | model | n_train_curves | n_train_points | n_train_fac_curves | n_train_cian_curves | n_curves | n_points | r2 | mae | clean_fg_r2 | genealogy_inflation_delta_r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Facciorusso (164) | G_Gmax | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 11 | 198 | 0.8649 | 0.0547 | 0.9134 | -0.0485 |
| Facciorusso (164) | G_Gmax | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | GPR | 164 | 2863 | 164 | 0 | 11 | 198 | 0.9951 | 0.0111 | 0.8953 | 0.0998 |
| Facciorusso (164) | G_Gmax | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | ExtraTrees | 164 | 2863 | 164 | 0 | 11 | 198 | 0.9960 | 0.0073 | 0.9198 | 0.0763 |
| Facciorusso (164) | G_Gmax | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | CatBoost | 164 | 2863 | 164 | 0 | 11 | 198 | 0.9953 | 0.0120 | 0.9208 | 0.0745 |
| Facciorusso (164) | G_Gmax | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | XGBoost | 164 | 2863 | 164 | 0 | 11 | 198 | 0.9959 | 0.0108 | 0.9212 | 0.0747 |
| Facciorusso (164) | G_Gmax | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | CatBoost-PhysRes-TotalIso | 164 | 2863 | 164 | 0 | 11 | 198 | 0.9959 | 0.0106 | 0.9255 | 0.0704 |
| Facciorusso (164) | G_Gmax | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | Ensemble-PhysRes-TotalIso | 164 | 2863 | 164 | 0 | 11 | 198 | 0.9962 | 0.0094 | 0.9261 | 0.0702 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: 10 Facciorusso Duplicates | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 10 | 181 | 0.9650 | 0.0375 | 0.9134 | 0.0515 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: 10 Facciorusso Duplicates | GPR | 164 | 2863 | 164 | 0 | 10 | 181 | 0.9952 | 0.0109 | 0.8953 | 0.0999 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: 10 Facciorusso Duplicates | ExtraTrees | 164 | 2863 | 164 | 0 | 10 | 181 | 0.9962 | 0.0072 | 0.9198 | 0.0764 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: 10 Facciorusso Duplicates | CatBoost | 164 | 2863 | 164 | 0 | 10 | 181 | 0.9956 | 0.0119 | 0.9208 | 0.0748 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: 10 Facciorusso Duplicates | XGBoost | 164 | 2863 | 164 | 0 | 10 | 181 | 0.9958 | 0.0112 | 0.9212 | 0.0746 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: 10 Facciorusso Duplicates | CatBoost-PhysRes-TotalIso | 164 | 2863 | 164 | 0 | 10 | 181 | 0.9960 | 0.0110 | 0.9255 | 0.0704 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: 10 Facciorusso Duplicates | Ensemble-PhysRes-TotalIso | 164 | 2863 | 164 | 0 | 10 | 181 | 0.9966 | 0.0091 | 0.9261 | 0.0706 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 317 | 5111 | 0.9176 | 0.0518 | 0.9134 | 0.0042 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | GPR | 164 | 2863 | 164 | 0 | 317 | 5111 | 0.9035 | 0.0541 | 0.8953 | 0.0082 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | ExtraTrees | 164 | 2863 | 164 | 0 | 317 | 5111 | 0.9259 | 0.0447 | 0.9198 | 0.0062 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | CatBoost | 164 | 2863 | 164 | 0 | 317 | 5111 | 0.9275 | 0.0451 | 0.9208 | 0.0066 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | XGBoost | 164 | 2863 | 164 | 0 | 317 | 5111 | 0.9278 | 0.0448 | 0.9212 | 0.0066 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | CatBoost-PhysRes-TotalIso | 164 | 2863 | 164 | 0 | 317 | 5111 | 0.9315 | 0.0425 | 0.9255 | 0.0060 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | Ensemble-PhysRes-TotalIso | 164 | 2863 | 164 | 0 | 317 | 5111 | 0.9322 | 0.0418 | 0.9261 | 0.0061 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Minus Facciorusso Duplicates | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 307 | 4930 | 0.9157 | 0.0524 | 0.9134 | 0.0023 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Minus Facciorusso Duplicates | GPR | 164 | 2863 | 164 | 0 | 307 | 4930 | 0.8998 | 0.0557 | 0.8953 | 0.0045 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Minus Facciorusso Duplicates | ExtraTrees | 164 | 2863 | 164 | 0 | 307 | 4930 | 0.9231 | 0.0461 | 0.9198 | 0.0033 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Minus Facciorusso Duplicates | CatBoost | 164 | 2863 | 164 | 0 | 307 | 4930 | 0.9247 | 0.0463 | 0.9208 | 0.0039 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Minus Facciorusso Duplicates | XGBoost | 164 | 2863 | 164 | 0 | 307 | 4930 | 0.9250 | 0.0460 | 0.9212 | 0.0038 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Minus Facciorusso Duplicates | CatBoost-PhysRes-TotalIso | 164 | 2863 | 164 | 0 | 307 | 4930 | 0.9289 | 0.0436 | 0.9255 | 0.0033 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Minus Facciorusso Duplicates | Ensemble-PhysRes-TotalIso | 164 | 2863 | 164 | 0 | 307 | 4930 | 0.9296 | 0.0430 | 0.9261 | 0.0035 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 275 | 4586 | 0.9134 | 0.0516 | 0.9134 | 0.0000 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | GPR | 164 | 2863 | 164 | 0 | 275 | 4586 | 0.8953 | 0.0554 | 0.8953 | 0.0000 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | ExtraTrees | 164 | 2863 | 164 | 0 | 275 | 4586 | 0.9198 | 0.0455 | 0.9198 | 0.0000 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | CatBoost | 164 | 2863 | 164 | 0 | 275 | 4586 | 0.9208 | 0.0461 | 0.9208 | 0.0000 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | XGBoost | 164 | 2863 | 164 | 0 | 275 | 4586 | 0.9212 | 0.0458 | 0.9212 | 0.0000 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | CatBoost-PhysRes-TotalIso | 164 | 2863 | 164 | 0 | 275 | 4586 | 0.9255 | 0.0433 | 0.9255 | 0.0000 |
| Facciorusso (164) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | Ensemble-PhysRes-TotalIso | 164 | 2863 | 164 | 0 | 275 | 4586 | 0.9261 | 0.0426 | 0.9261 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi: All Fac+Cian Duplicates (All USCS) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 45 | 556 | 0.9091 | 0.0608 | 0.9134 | -0.0043 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi: All Fac+Cian Duplicates (All USCS) | XGBoost | 395 | 5290 | 164 | 231 | 45 | 556 | 0.9869 | 0.0234 | 0.9186 | 0.0683 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi: All Fac+Cian Duplicates (All USCS) | CatBoost | 395 | 5290 | 164 | 231 | 45 | 556 | 0.9844 | 0.0263 | 0.9154 | 0.0691 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi: All Fac+Cian Duplicates (All USCS) | ExtraTrees | 395 | 5290 | 164 | 231 | 45 | 556 | 0.9889 | 0.0177 | 0.9193 | 0.0696 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi: All Fac+Cian Duplicates (All USCS) | CatBoost-PhysRes-TotalIso | 395 | 5290 | 164 | 231 | 45 | 556 | 0.9868 | 0.0237 | 0.9176 | 0.0692 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi: All Fac+Cian Duplicates (All USCS) | Ensemble-PhysRes-TotalIso | 395 | 5290 | 164 | 231 | 45 | 556 | 0.9905 | 0.0196 | 0.9177 | 0.0728 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 42 | 525 | 0.9405 | 0.0539 | 0.9134 | 0.0271 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | XGBoost | 395 | 5290 | 164 | 231 | 42 | 525 | 0.9871 | 0.0240 | 0.9186 | 0.0685 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | CatBoost | 395 | 5290 | 164 | 231 | 42 | 525 | 0.9844 | 0.0268 | 0.9154 | 0.0691 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | ExtraTrees | 395 | 5290 | 164 | 231 | 42 | 525 | 0.9890 | 0.0182 | 0.9193 | 0.0696 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | CatBoost-PhysRes-TotalIso | 395 | 5290 | 164 | 231 | 42 | 525 | 0.9869 | 0.0241 | 0.9176 | 0.0693 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | Ensemble-PhysRes-TotalIso | 395 | 5290 | 164 | 231 | 42 | 525 | 0.9905 | 0.0200 | 0.9177 | 0.0728 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 317 | 5111 | 0.9176 | 0.0518 | 0.9134 | 0.0042 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | XGBoost | 395 | 5290 | 164 | 231 | 317 | 5111 | 0.9286 | 0.0447 | 0.9186 | 0.0100 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | CatBoost | 395 | 5290 | 164 | 231 | 317 | 5111 | 0.9254 | 0.0457 | 0.9154 | 0.0101 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | ExtraTrees | 395 | 5290 | 164 | 231 | 317 | 5111 | 0.9294 | 0.0434 | 0.9193 | 0.0101 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | CatBoost-PhysRes-TotalIso | 395 | 5290 | 164 | 231 | 317 | 5111 | 0.9277 | 0.0445 | 0.9176 | 0.0101 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Full Archive (Contaminated) | Ensemble-PhysRes-TotalIso | 395 | 5290 | 164 | 231 | 317 | 5111 | 0.9282 | 0.0435 | 0.9177 | 0.0106 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 275 | 4586 | 0.9134 | 0.0516 | 0.9134 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | XGBoost | 395 | 5290 | 164 | 231 | 275 | 4586 | 0.9186 | 0.0471 | 0.9186 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | CatBoost | 395 | 5290 | 164 | 231 | 275 | 4586 | 0.9154 | 0.0479 | 0.9154 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | ExtraTrees | 395 | 5290 | 164 | 231 | 275 | 4586 | 0.9193 | 0.0462 | 0.9193 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | CatBoost-PhysRes-TotalIso | 395 | 5290 | 164 | 231 | 275 | 4586 | 0.9176 | 0.0468 | 0.9176 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | G_Gmax | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | Ensemble-PhysRes-TotalIso | 395 | 5290 | 164 | 231 | 275 | 4586 | 0.9177 | 0.0462 | 0.9177 | 0.0000 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 11 | 183 | 0.6421 | 2.0675 | 0.6594 | -0.0173 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | GPR | 164 | 2673 | 164 | 0 | 11 | 183 | 0.7522 | 1.0812 | 0.6631 | 0.0890 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | ExtraTrees | 164 | 2673 | 164 | 0 | 11 | 183 | 0.7910 | 0.6544 | 0.6754 | 0.1156 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | CatBoost | 164 | 2673 | 164 | 0 | 11 | 183 | 0.7943 | 0.8563 | 0.6839 | 0.1104 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | XGBoost | 164 | 2673 | 164 | 0 | 11 | 183 | 0.8061 | 0.7639 | 0.6741 | 0.1320 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | CatBoost-PhysRes-TotalIso | 164 | 2673 | 164 | 0 | 11 | 183 | 0.8017 | 0.8718 | 0.6951 | 0.1066 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi: 11 Facciorusso Duplicates (All USCS) | Ensemble-PhysRes-TotalIso | 164 | 2673 | 164 | 0 | 11 | 183 | 0.8047 | 0.7584 | 0.6983 | 0.1063 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: 10 Facciorusso Duplicates | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 10 | 168 | 0.6789 | 1.9901 | 0.6594 | 0.0195 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: 10 Facciorusso Duplicates | GPR | 164 | 2673 | 164 | 0 | 10 | 168 | 0.7481 | 1.1625 | 0.6631 | 0.0850 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: 10 Facciorusso Duplicates | ExtraTrees | 164 | 2673 | 164 | 0 | 10 | 168 | 0.7875 | 0.7069 | 0.6754 | 0.1122 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: 10 Facciorusso Duplicates | CatBoost | 164 | 2673 | 164 | 0 | 10 | 168 | 0.7913 | 0.9129 | 0.6839 | 0.1074 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: 10 Facciorusso Duplicates | XGBoost | 164 | 2673 | 164 | 0 | 10 | 168 | 0.8030 | 0.8202 | 0.6741 | 0.1288 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: 10 Facciorusso Duplicates | CatBoost-PhysRes-TotalIso | 164 | 2673 | 164 | 0 | 10 | 168 | 0.7990 | 0.9210 | 0.6951 | 0.1039 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: 10 Facciorusso Duplicates | Ensemble-PhysRes-TotalIso | 164 | 2673 | 164 | 0 | 10 | 168 | 0.8018 | 0.8063 | 0.6983 | 0.1035 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 317 | 4760 | 0.6656 | 1.9654 | 0.6594 | 0.0062 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | GPR | 164 | 2673 | 164 | 0 | 317 | 4760 | 0.6820 | 1.7990 | 0.6631 | 0.0188 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | ExtraTrees | 164 | 2673 | 164 | 0 | 317 | 4760 | 0.6707 | 1.7125 | 0.6754 | -0.0047 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | CatBoost | 164 | 2673 | 164 | 0 | 317 | 4760 | 0.6797 | 1.6992 | 0.6839 | -0.0042 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | XGBoost | 164 | 2673 | 164 | 0 | 317 | 4760 | 0.6770 | 1.7282 | 0.6741 | 0.0029 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | CatBoost-PhysRes-TotalIso | 164 | 2673 | 164 | 0 | 317 | 4760 | 0.7008 | 1.6527 | 0.6951 | 0.0057 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | Ensemble-PhysRes-TotalIso | 164 | 2673 | 164 | 0 | 317 | 4760 | 0.7027 | 1.6459 | 0.6983 | 0.0044 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Minus Facciorusso Duplicates | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 307 | 4592 | 0.6650 | 1.9645 | 0.6594 | 0.0056 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Minus Facciorusso Duplicates | GPR | 164 | 2673 | 164 | 0 | 307 | 4592 | 0.6791 | 1.8223 | 0.6631 | 0.0160 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Minus Facciorusso Duplicates | ExtraTrees | 164 | 2673 | 164 | 0 | 307 | 4592 | 0.6657 | 1.7493 | 0.6754 | -0.0097 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Minus Facciorusso Duplicates | CatBoost | 164 | 2673 | 164 | 0 | 307 | 4592 | 0.6749 | 1.7279 | 0.6839 | -0.0090 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Minus Facciorusso Duplicates | XGBoost | 164 | 2673 | 164 | 0 | 307 | 4592 | 0.6716 | 1.7615 | 0.6741 | -0.0025 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Minus Facciorusso Duplicates | CatBoost-PhysRes-TotalIso | 164 | 2673 | 164 | 0 | 307 | 4592 | 0.6965 | 1.6795 | 0.6951 | 0.0014 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Minus Facciorusso Duplicates | Ensemble-PhysRes-TotalIso | 164 | 2673 | 164 | 0 | 307 | 4592 | 0.6984 | 1.6767 | 0.6983 | 0.0001 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 275 | 4252 | 0.6594 | 1.9005 | 0.6594 | 0.0000 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | GPR | 164 | 2673 | 164 | 0 | 275 | 4252 | 0.6631 | 1.7845 | 0.6631 | 0.0000 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | ExtraTrees | 164 | 2673 | 164 | 0 | 275 | 4252 | 0.6754 | 1.6860 | 0.6754 | 0.0000 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | CatBoost | 164 | 2673 | 164 | 0 | 275 | 4252 | 0.6839 | 1.6729 | 0.6839 | 0.0000 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | XGBoost | 164 | 2673 | 164 | 0 | 275 | 4252 | 0.6741 | 1.7127 | 0.6741 | 0.0000 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | CatBoost-PhysRes-TotalIso | 164 | 2673 | 164 | 0 | 275 | 4252 | 0.6951 | 1.6310 | 0.6951 | 0.0000 |
| Facciorusso (164) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | Ensemble-PhysRes-TotalIso | 164 | 2673 | 164 | 0 | 275 | 4252 | 0.6983 | 1.6248 | 0.6983 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi: All Fac+Cian Duplicates (All USCS) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 45 | 536 | 0.6684 | 2.5110 | 0.6594 | 0.0090 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi: All Fac+Cian Duplicates (All USCS) | XGBoost | 395 | 5100 | 164 | 231 | 45 | 536 | 0.7609 | 1.0215 | 0.6788 | 0.0821 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi: All Fac+Cian Duplicates (All USCS) | CatBoost | 395 | 5100 | 164 | 231 | 45 | 536 | 0.7288 | 1.2603 | 0.6896 | 0.0391 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi: All Fac+Cian Duplicates (All USCS) | ExtraTrees | 395 | 5100 | 164 | 231 | 45 | 536 | 0.7519 | 0.9644 | 0.6879 | 0.0639 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi: All Fac+Cian Duplicates (All USCS) | CatBoost-PhysRes-TotalIso | 395 | 5100 | 164 | 231 | 45 | 536 | 0.7491 | 1.2259 | 0.6933 | 0.0558 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi: All Fac+Cian Duplicates (All USCS) | Ensemble-PhysRes-TotalIso | 395 | 5100 | 164 | 231 | 45 | 536 | 0.7569 | 1.0201 | 0.6968 | 0.0601 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 42 | 508 | 0.6747 | 2.5087 | 0.6594 | 0.0153 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | XGBoost | 395 | 5100 | 164 | 231 | 42 | 508 | 0.7562 | 1.0615 | 0.6788 | 0.0775 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | CatBoost | 395 | 5100 | 164 | 231 | 42 | 508 | 0.7239 | 1.3005 | 0.6896 | 0.0343 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | ExtraTrees | 395 | 5100 | 164 | 231 | 42 | 508 | 0.7469 | 1.0146 | 0.6879 | 0.0590 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | CatBoost-PhysRes-TotalIso | 395 | 5100 | 164 | 231 | 42 | 508 | 0.7446 | 1.2669 | 0.6933 | 0.0513 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Fac+Cian Duplicates (42 FG curves) | Ensemble-PhysRes-TotalIso | 395 | 5100 | 164 | 231 | 42 | 508 | 0.7522 | 1.0580 | 0.6968 | 0.0555 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 317 | 4760 | 0.6656 | 1.9654 | 0.6594 | 0.0062 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | XGBoost | 395 | 5100 | 164 | 231 | 317 | 4760 | 0.6974 | 1.6430 | 0.6788 | 0.0187 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | CatBoost | 395 | 5100 | 164 | 231 | 317 | 4760 | 0.6994 | 1.6294 | 0.6896 | 0.0098 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | ExtraTrees | 395 | 5100 | 164 | 231 | 317 | 4760 | 0.7027 | 1.6032 | 0.6879 | 0.0148 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | CatBoost-PhysRes-TotalIso | 395 | 5100 | 164 | 231 | 317 | 4760 | 0.7065 | 1.6151 | 0.6933 | 0.0132 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Full Archive (Contaminated) | Ensemble-PhysRes-TotalIso | 395 | 5100 | 164 | 231 | 317 | 4760 | 0.7108 | 1.5862 | 0.6968 | 0.0140 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | Exact Darendeli (2001) | 0 | 0 | 0 | 0 | 275 | 4252 | 0.6594 | 1.9005 | 0.6594 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | XGBoost | 395 | 5100 | 164 | 231 | 275 | 4252 | 0.6788 | 1.7125 | 0.6788 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | CatBoost | 395 | 5100 | 164 | 231 | 275 | 4252 | 0.6896 | 1.6687 | 0.6896 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | ExtraTrees | 395 | 5100 | 164 | 231 | 275 | 4252 | 0.6879 | 1.6735 | 0.6879 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | CatBoost-PhysRes-TotalIso | 395 | 5100 | 164 | 231 | 275 | 4252 | 0.6933 | 1.6567 | 0.6933 | 0.0000 |
| Facciorusso + Ciancimino FG (395) | Damping_Ratio_pct | Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups) | Ensemble-PhysRes-TotalIso | 395 | 5100 | 164 | 231 | 275 | 4252 | 0.6968 | 1.6493 | 0.6968 | 0.0000 |

## 4. Publication Figures (`results/figures/`)
- `results/figures/fig1_leakage_ladder_reversal.png`
- `results/figures/fig1_leakage_ladder_reversal.pdf`
- `results/figures/fig2_monotonicity_and_physres_ablation.png`
- `results/figures/fig2_monotonicity_and_physres_ablation.pdf`
- `results/figures/fig3_uq_heteroscedastic_cqr.png`
- `results/figures/fig3_uq_heteroscedastic_cqr.pdf`
- `results/figures/fig4_genealogy_and_g0_mirage.png`
- `results/figures/fig4_genealogy_and_g0_mirage.pdf`
- `results/figures/fig5_external_r3lab_ciancimino.png`
- `results/figures/fig5_external_r3lab_ciancimino.pdf`

## 5. Key Empirical Takeaways (Q1 Paper Core Claims)
1. **Residual Monotonicity Trap Fixed (`Experiment A2`):** Lifting tree-level `monotone_constraints` from the residual while preserving specimen-wise total-curve isotonic projection (`PhysRes-TotalIso`) guarantees `0.00%` curve/pair violations everywhere and eliminates the `MonoResid` Damping LOSO penalty.
2. **Strain-Heteroscedastic Conformal (`Experiment D`):** On $G/G_{\max}$ at 95% nominal coverage, stabilized `Site-Disjoint Scaled CQR` achieves `PICP = 0.949`, tightening small-strain (`<1e-3%`) width **3.5x** (`0.0301` vs. Homoscedastic Fixed `0.1054`; small-to-large sharpness ratio `0.111`), lowering 68% Winkler Score (`0.1029` vs. `0.1189`), and dominating external PoliTO RC UQ transfer. On heavy-tailed 95% Damping, standard `Site-Disjoint Additive CQR` avoids large-strain multiplicative spread inflation (`PICP = 0.943`, `MPIW = 6.108%` vs. Fixed `6.433%` and Scaled `6.445%`; 68% Winkler `4.085` vs. Fixed `4.330`), with `0.00%` monotonic bound violations throughout.
3. **External `R3-LAB` Generalization (`Ciancimino 2023`):** The Rung-0 leaked champion `GPR` degrades externally on clean PoliTO RC ($R^2 = 0.9273$ vs. `Ensemble-PhysRes-TotalIso` $R^2 = 0.9449$), while damping errors track test apparatus methodology (`FVD` vs. `HPB` vs. `RF`).
4. **Quantified Cross-Database Genealogy Inflation (`Gaudiosi 2023`):** Evaluating Borderon-style pooled `XGBoost` (`Fac 164 + Cian 231 = 395` curves) yields $R^2 = 0.9871$ ($G/G_{\max}$) / `0.7562` ($D$) on the `42` duplicate fine-grained Gaudiosi curves vs. $R^2 = 0.9186$ / `0.6788` on clean deduplicated curves (`Delta R2 = +0.0685` and `+0.0775` inflation).
