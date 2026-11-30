# Phase 1 Empirical Audit Report (`rc-ml-leakage-audit`)

**Random Seed:** `42` | **Scope:** 100% Empirical RC/CTS Laboratory Archives (No Synthetic SRA)

## 1. Raw Data Provenance (SHA-256)

| dataset_key | filename | relative_path | size_bytes | sha256 |
| --- | --- | --- | --- | --- |
| facciorusso_csv | italian_clays_cleaned.csv | data/facciorusso/italian_clays_cleaned.csv | 369423 | f717fef72b2c9b64472563627673449e3bc212634427ce56c81bcded2622f05c |
| facciorusso_xlsx | Italian_Clays_Archive.xlsx | data/facciorusso/Italian_Clays_Archive.xlsx | 49985170 | df9402610d3fba7f03ec8f50b19e625e1df468076f76a90fc4755a4bf94024d4 |
| ciancimino_mat | Database_Cianciminoetal2022.mat | data/ciancimino/Database_Cianciminoetal2022.mat | 141706 | a9a351dca206f778449aba134c1a15a906bd4a783648976794cb4819de08dd24 |
| gaudiosi_zip | MS_STUDIES_G_G0_AND_D_CURVES_WITH_EG-UNIT_ver3.zip | data/gaudiosi/MS_STUDIES_G_G0_AND_D_CURVES_WITH_EG-UNIT_ver3.zip | 619490 | 2f6412963345ac7a59f13e60b65c83426e31190e173f766444992250e415a278 |

## 2. Archive Harmonization Inventory

- **Facciorusso (2020/2021):** `2,863` rows across `164` specimens and `55` geological sites (`2,673` measured $D$ points vs. `190` backfilled small-strain points).
- **Ciancimino et al. (2023):** `2,642` points across `252` specimens (`110` PoliTO RC + `142` UniRoma1 CDSDSS); `231` fine-grained (`PI > 0`, excluding SM/SC sands).
- **Gaudiosi et al. (2023):** `7,658` raw points across `485` curves (`485/485` matched: `460` exact stem + `25` normalized/disambiguated); `325` fine-grained USCS (`CL, CH, ML, MH, CL-ML`).

## 3. Pairwise Duplicate & Overlap Counts

- **Facciorusso × Ciancimino:** `0` duplicate pairs
- **Facciorusso × Gaudiosi:** `11` duplicate pairs (`10` exact curve duplicates + `1` re-processed specimen duplicates)
- **Ciancimino × Gaudiosi:** `41` duplicate pairs (`30` exact curve duplicates + `11` re-processed specimen duplicates)

### Facciorusso × Gaudiosi Breakdown by Macroarea

| macroarea_b | match_tier | n_pairs |
| --- | --- | --- |
| GNDT - Terremoto dell'Umbria-Marche | reprocessed_specimen_duplicate | 1 |
| Macroarea 8 Poggio Roio, Colle Roio, Roio Piano, Santa Rufina, Contrada Cavalli | exact_curve_duplicate | 1 |
| Marche1 | exact_curve_duplicate | 9 |

### Ciancimino × Gaudiosi Breakdown by Macroarea

| macroarea_b | match_tier | n_pairs |
| --- | --- | --- |
| Abruzzo | exact_curve_duplicate | 3 |
| Abruzzo | reprocessed_specimen_duplicate | 1 |
| Lazio | exact_curve_duplicate | 6 |
| Macroarea 8 Poggio Roio, Colle Roio, Roio Piano, Santa Rufina, Contrada Cavalli | exact_curve_duplicate | 2 |
| Marche3 | exact_curve_duplicate | 2 |
| Marche3 | reprocessed_specimen_duplicate | 9 |
| Palatino | exact_curve_duplicate | 13 |
| Umbria | exact_curve_duplicate | 4 |
| Umbria | reprocessed_specimen_duplicate | 1 |

## 4. Deduplicated External Evaluation Counts

- **Ciancimino deduplicated vs. Facciorusso:** `252/252` curves (`231` fine-grained).
- **Gaudiosi deduplicated vs. Facciorusso only:** `474/485` curves.
- **Gaudiosi deduplicated vs. both Facciorusso & Ciancimino:** `433/485` curves (`283/325` fine-grained USCS curves).

## 5. Empirical Field vs. Lab $G_0$ Audit (Ciancimino, $N=55$)

| stratum | n_specimens | metric | mean | std | median | q25 | q75 | iqr | min | max | pct_lab_below_field |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALL | 55 | G0_lab_over_G0_field | 0.3594 | 0.2388 | 0.2912 | 0.1917 | 0.4776 | 0.2858 | 0.0452 | 1.1178 | 96.3636 |
| ALL | 55 | rel_underestimation_pct | 64.0619 | 23.8830 | 70.8785 | 52.2437 | 80.8260 | 28.5823 | -11.7802 | 95.4764 | 96.3636 |
| ALL | 55 | abs_gap_MPa | 198.6362 | 217.8389 | 116.3400 | 48.7500 | 251.9700 | 203.2200 | -15.2200 | 911.4100 | 96.3636 |
| ALL | 55 | G0_field_MPa | 265.5291 | 243.0523 | 159.5000 | 96.9000 | 309.6000 | 212.7000 | 29.4000 | 1066.9000 | 96.3636 |
| ALL | 55 | G0_lab_MPa | 66.8929 | 46.4555 | 50.6600 | 30.7000 | 92.2150 | 61.5150 | 7.3100 | 197.0700 | 96.3636 |
| CDSDSS | 34 | G0_lab_over_G0_field | 0.2850 | 0.1688 | 0.2636 | 0.1642 | 0.3496 | 0.1854 | 0.0452 | 0.7726 | 100.0000 |
| CDSDSS | 34 | rel_underestimation_pct | 71.4999 | 16.8775 | 73.6376 | 65.0398 | 83.5777 | 18.5378 | 22.7429 | 95.4764 | 100.0000 |
| CDSDSS | 34 | abs_gap_MPa | 194.8956 | 218.2116 | 123.6550 | 57.6575 | 222.3300 | 164.6725 | 7.9600 | 911.4100 | 100.0000 |
| CDSDSS | 34 | G0_field_MPa | 244.6029 | 241.0181 | 154.1000 | 95.5500 | 287.3500 | 191.8000 | 29.4000 | 1066.9000 | 100.0000 |
| CDSDSS | 34 | G0_lab_MPa | 49.7074 | 38.0192 | 34.8050 | 24.8425 | 60.0550 | 35.2125 | 7.3100 | 155.4900 | 100.0000 |
| RC | 21 | G0_lab_over_G0_field | 0.4798 | 0.2870 | 0.4045 | 0.2370 | 0.6170 | 0.3800 | 0.1282 | 1.1178 | 90.4762 |
| RC | 21 | rel_underestimation_pct | 52.0195 | 28.7010 | 59.5488 | 38.2973 | 76.2974 | 38.0001 | -11.7802 | 87.1811 | 90.4762 |
| RC | 21 | abs_gap_MPa | 204.6924 | 222.4771 | 93.4400 | 41.0700 | 421.6800 | 380.6100 | -15.2200 | 591.9600 | 90.4762 |
| RC | 21 | G0_field_MPa | 299.4095 | 248.4013 | 182.0000 | 129.2000 | 547.4000 | 418.2000 | 50.1000 | 738.4000 | 90.4762 |
| RC | 21 | G0_lab_MPa | 94.7171 | 46.1185 | 87.0400 | 62.1600 | 124.0500 | 61.8900 | 43.0400 | 197.0700 | 90.4762 |

## 6. Experiment A: Core Leakage Ladder & Model-Selection Reversal (Facciorusso)

### 6.1 Model-Selection Reversal Summary (Rung 0 vs. Rung 2 Site-Disjoint LOSO & Rung 3 OOD)

| target | model | paradigm | r2_rung0 | r2_rung1 | r2_rung2 | r2_rung3_stress | r2_rung3_pi | r2_drop_r0_to_r2 | rank_rung0 | rank_rung1 | rank_rung2 | rank_shift_r0_to_r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Damping_Ratio_pct | ExtraTrees | Direct Black-Box | 0.9176 | 0.8843 | 0.8576 | 0.7686 | 0.8443 | 0.0600 | 7 | 1 | 1 | 6 |
| Damping_Ratio_pct | CatBoost | Direct Black-Box | 0.9535 | 0.8800 | 0.8500 | 0.7536 | 0.8599 | 0.1035 | 3 | 3 | 2 | 1 |
| Damping_Ratio_pct | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.9695 | 0.8804 | 0.8496 | 0.7447 | 0.8396 | 0.1199 | 1 | 2 | 3 | -2 |
| Damping_Ratio_pct | BaggedTrees | Direct Black-Box | 0.9128 | 0.8736 | 0.8468 | 0.7777 | 0.8117 | 0.0660 | 8 | 4 | 4 | 4 |
| Damping_Ratio_pct | XGBoost | Direct Black-Box | 0.9420 | 0.8731 | 0.8392 | 0.7640 | 0.8444 | 0.1029 | 5 | 5 | 5 | 0 |
| Damping_Ratio_pct | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.9406 | 0.8632 | 0.8356 | 0.7692 | 0.8288 | 0.1050 | 6 | 7 | 6 | 0 |
| Damping_Ratio_pct | LightGBM | Direct Black-Box | 0.9509 | 0.8640 | 0.8314 | 0.7223 | 0.7964 | 0.1195 | 4 | 6 | 7 | -3 |
| Damping_Ratio_pct | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.8993 | 0.8281 | 0.8117 | 0.7760 | 0.7849 | 0.0876 | 9 | 9 | 8 | 1 |
| Damping_Ratio_pct | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.8937 | 0.8327 | 0.8030 | 0.6695 | 0.7330 | 0.0908 | 11 | 8 | 9 | 2 |
| Damping_Ratio_pct | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.8968 | 0.8182 | 0.7864 | 0.7795 | 0.7656 | 0.1104 | 10 | 10 | 10 | 0 |
| Damping_Ratio_pct | GPR | Direct Black-Box | 0.9624 | 0.7992 | 0.7657 | -0.8278 | 0.6325 | 0.1967 | 2 | 11 | 11 | -9 |
| G_Gmax | ExtraTrees | Direct Black-Box | 0.9808 | 0.9771 | 0.9745 | 0.9766 | 0.9704 | 0.0063 | 10 | 1 | 1 | 9 |
| G_Gmax | CatBoost | Direct Black-Box | 0.9937 | 0.9761 | 0.9734 | 0.9745 | 0.9662 | 0.0203 | 3 | 2 | 2 | 1 |
| G_Gmax | BaggedTrees | Direct Black-Box | 0.9780 | 0.9753 | 0.9721 | 0.9764 | 0.9680 | 0.0060 | 11 | 3 | 3 | 8 |
| G_Gmax | XGBoost | Direct Black-Box | 0.9904 | 0.9751 | 0.9712 | 0.9707 | 0.9680 | 0.0193 | 6 | 4 | 4 | 2 |
| G_Gmax | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.9914 | 0.9733 | 0.9696 | 0.9659 | 0.9585 | 0.0218 | 5 | 6 | 5 | 0 |
| G_Gmax | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.9967 | 0.9734 | 0.9688 | 0.9680 | 0.9609 | 0.0279 | 2 | 5 | 6 | -4 |
| G_Gmax | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.9860 | 0.9711 | 0.9685 | 0.9701 | 0.9593 | 0.0175 | 8 | 8 | 7 | 1 |
| G_Gmax | LightGBM | Direct Black-Box | 0.9914 | 0.9730 | 0.9679 | 0.9685 | 0.9546 | 0.0235 | 4 | 7 | 8 | -4 |
| G_Gmax | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.9842 | 0.9685 | 0.9653 | 0.9433 | 0.9253 | 0.0189 | 9 | 10 | 9 | 0 |
| G_Gmax | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.9865 | 0.9695 | 0.9648 | 0.9674 | 0.9548 | 0.0217 | 7 | 9 | 10 | -3 |
| G_Gmax | GPR | Direct Black-Box | 0.9980 | 0.9518 | 0.9455 | 0.5911 | 0.8078 | 0.0525 | 1 | 11 | 11 | -10 |

### 6.2 Full Leakage Ladder Metrics Across Rungs 0–3

| target | rung | model | paradigm | r2 | mae | rmse | a20_pct | curve_mean_r2 | mono_pair_violation_pct | mono_curve_violation_pct | rank_all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G_Gmax | rung0_row_random | Exact Darendeli (2001) | Analytical Baseline | 0.9364 | 0.0420 | 0.0630 | 90.8488 | 0.8353 | 0.0000 | 0.0000 | 12 |
| G_Gmax | rung0_row_random | Zhang et al. (2005) — Quaternary | Analytical Baseline | 0.9095 | 0.0471 | 0.0751 | 83.8980 | 0.8603 | 0.0000 | 0.0000 | 13 |
| G_Gmax | rung0_row_random | Ishibashi & Zhang (1993) | Analytical Baseline | 0.7116 | 0.0820 | 0.1341 | 72.8956 | 0.6510 | 0.0000 | 0.0000 | 14 |
| G_Gmax | rung0_row_random | GPR | Direct Black-Box | 0.9980 | 0.0064 | 0.0111 | 99.4062 | 0.9943 | 16.3023 | 93.9024 | 1 |
| G_Gmax | rung0_row_random | ExtraTrees | Direct Black-Box | 0.9808 | 0.0188 | 0.0346 | 96.0531 | 0.9634 | 12.1526 | 90.8537 | 10 |
| G_Gmax | rung0_row_random | BaggedTrees | Direct Black-Box | 0.9780 | 0.0201 | 0.0370 | 95.3545 | 0.9518 | 13.8199 | 95.1220 | 11 |
| G_Gmax | rung0_row_random | LightGBM | Direct Black-Box | 0.9914 | 0.0127 | 0.0231 | 98.1488 | 0.9718 | 13.1530 | 95.1220 | 4 |
| G_Gmax | rung0_row_random | XGBoost | Direct Black-Box | 0.9904 | 0.0139 | 0.0244 | 97.8344 | 0.9701 | 14.5239 | 94.5122 | 6 |
| G_Gmax | rung0_row_random | CatBoost | Direct Black-Box | 0.9937 | 0.0116 | 0.0198 | 98.5679 | 0.9764 | 14.3386 | 96.3415 | 3 |
| G_Gmax | rung0_row_random | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.9842 | 0.0191 | 0.0314 | 97.4502 | 0.9520 | 1.6302 | 18.9024 | 9 |
| G_Gmax | rung0_row_random | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.9865 | 0.0165 | 0.0290 | 97.9742 | 0.9533 | 0.5187 | 6.7073 | 7 |
| G_Gmax | rung0_row_random | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.9967 | 0.0073 | 0.0144 | 99.0569 | 0.9855 | 8.9663 | 79.8780 | 2 |
| G_Gmax | rung0_row_random | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.9860 | 0.0169 | 0.0295 | 98.1139 | 0.9503 | 0.3705 | 4.2683 | 8 |
| G_Gmax | rung0_row_random | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.9914 | 0.0133 | 0.0231 | 98.4981 | 0.9701 | 0.0000 | 0.0000 | 5 |
| G_Gmax | rung1_specimen_gkf | Exact Darendeli (2001) | Analytical Baseline | 0.9364 | 0.0420 | 0.0630 | 90.8488 | 0.8353 | 0.0000 | 0.0000 | 12 |
| G_Gmax | rung1_specimen_gkf | Zhang et al. (2005) — Quaternary | Analytical Baseline | 0.9095 | 0.0471 | 0.0751 | 83.8980 | 0.8603 | 0.0000 | 0.0000 | 13 |
| G_Gmax | rung1_specimen_gkf | Ishibashi & Zhang (1993) | Analytical Baseline | 0.7116 | 0.0820 | 0.1341 | 72.8956 | 0.6510 | 0.0000 | 0.0000 | 14 |
| G_Gmax | rung1_specimen_gkf | GPR | Direct Black-Box | 0.9518 | 0.0341 | 0.0548 | 93.1890 | 0.8898 | 16.7099 | 68.2927 | 11 |
| G_Gmax | rung1_specimen_gkf | ExtraTrees | Direct Black-Box | 0.9771 | 0.0208 | 0.0378 | 94.9005 | 0.9537 | 10.6336 | 90.2439 | 1 |
| G_Gmax | rung1_specimen_gkf | BaggedTrees | Direct Black-Box | 0.9753 | 0.0217 | 0.0393 | 94.4115 | 0.9485 | 12.1897 | 95.7317 | 3 |
| G_Gmax | rung1_specimen_gkf | LightGBM | Direct Black-Box | 0.9730 | 0.0230 | 0.0411 | 94.9005 | 0.9449 | 5.8911 | 61.5854 | 7 |
| G_Gmax | rung1_specimen_gkf | XGBoost | Direct Black-Box | 0.9751 | 0.0225 | 0.0394 | 95.1799 | 0.9456 | 8.9292 | 75.6098 | 4 |
| G_Gmax | rung1_specimen_gkf | CatBoost | Direct Black-Box | 0.9761 | 0.0211 | 0.0386 | 95.0052 | 0.9514 | 6.5580 | 57.9268 | 2 |
| G_Gmax | rung1_specimen_gkf | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.9685 | 0.0254 | 0.0443 | 94.7258 | 0.9081 | 0.0000 | 0.0000 | 10 |
| G_Gmax | rung1_specimen_gkf | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.9695 | 0.0238 | 0.0436 | 94.9703 | 0.9113 | 0.0000 | 0.0000 | 9 |
| G_Gmax | rung1_specimen_gkf | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.9734 | 0.0213 | 0.0407 | 95.3895 | 0.9357 | 0.0000 | 0.0000 | 5 |
| G_Gmax | rung1_specimen_gkf | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.9711 | 0.0234 | 0.0425 | 95.0751 | 0.9227 | 0.0000 | 0.0000 | 8 |
| G_Gmax | rung1_specimen_gkf | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.9733 | 0.0222 | 0.0408 | 95.2847 | 0.9294 | 0.0000 | 0.0000 | 6 |
| G_Gmax | rung2_site_loso | Exact Darendeli (2001) | Analytical Baseline | 0.9364 | 0.0420 | 0.0630 | 90.8488 | 0.8353 | 0.0000 | 0.0000 | 12 |
| G_Gmax | rung2_site_loso | Zhang et al. (2005) — Quaternary | Analytical Baseline | 0.9095 | 0.0471 | 0.0751 | 83.8980 | 0.8603 | 0.0000 | 0.0000 | 13 |
| G_Gmax | rung2_site_loso | Ishibashi & Zhang (1993) | Analytical Baseline | 0.7116 | 0.0820 | 0.1341 | 72.8956 | 0.6510 | 0.0000 | 0.0000 | 14 |
| G_Gmax | rung2_site_loso | GPR | Direct Black-Box | 0.9455 | 0.0359 | 0.0583 | 92.3856 | 0.8883 | 16.8210 | 68.9024 | 11 |
| G_Gmax | rung2_site_loso | ExtraTrees | Direct Black-Box | 0.9745 | 0.0220 | 0.0399 | 94.1320 | 0.9511 | 10.2631 | 89.0244 | 1 |
| G_Gmax | rung2_site_loso | BaggedTrees | Direct Black-Box | 0.9721 | 0.0229 | 0.0417 | 93.5732 | 0.9426 | 12.0415 | 89.6341 | 3 |
| G_Gmax | rung2_site_loso | LightGBM | Direct Black-Box | 0.9679 | 0.0251 | 0.0447 | 93.5382 | 0.9380 | 4.4090 | 49.3902 | 8 |
| G_Gmax | rung2_site_loso | XGBoost | Direct Black-Box | 0.9712 | 0.0239 | 0.0424 | 93.8177 | 0.9361 | 8.4846 | 70.7317 | 4 |
| G_Gmax | rung2_site_loso | CatBoost | Direct Black-Box | 0.9734 | 0.0225 | 0.0407 | 94.2717 | 0.9479 | 7.4843 | 58.5366 | 2 |
| G_Gmax | rung2_site_loso | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.9653 | 0.0270 | 0.0465 | 93.7827 | 0.9056 | 0.0000 | 0.0000 | 9 |
| G_Gmax | rung2_site_loso | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.9648 | 0.0256 | 0.0468 | 94.0971 | 0.9066 | 0.0000 | 0.0000 | 10 |
| G_Gmax | rung2_site_loso | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.9688 | 0.0237 | 0.0441 | 93.6430 | 0.9312 | 0.0000 | 0.0000 | 6 |
| G_Gmax | rung2_site_loso | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.9685 | 0.0247 | 0.0443 | 94.5162 | 0.9221 | 0.0000 | 0.0000 | 7 |
| G_Gmax | rung2_site_loso | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.9696 | 0.0240 | 0.0435 | 94.3416 | 0.9260 | 0.0000 | 0.0000 | 5 |
| G_Gmax | rung3_ood_high_stress | Exact Darendeli (2001) | Analytical Baseline | 0.9376 | 0.0389 | 0.0592 | 88.9247 | 0.8423 | 0.0000 | 0.0000 | 11 |
| G_Gmax | rung3_ood_high_stress | Zhang et al. (2005) — Quaternary | Analytical Baseline | 0.8843 | 0.0475 | 0.0806 | 83.6559 | 0.8527 | 0.0000 | 0.0000 | 12 |
| G_Gmax | rung3_ood_high_stress | Ishibashi & Zhang (1993) | Analytical Baseline | 0.5665 | 0.0919 | 0.1560 | 72.9032 | 0.4776 | 0.0000 | 0.0000 | 14 |
| G_Gmax | rung3_ood_high_stress | GPR | Direct Black-Box | 0.5911 | 0.1284 | 0.1515 | 73.6559 | 0.3357 | 0.5701 | 3.7736 | 13 |
| G_Gmax | rung3_ood_high_stress | ExtraTrees | Direct Black-Box | 0.9766 | 0.0211 | 0.0362 | 95.2688 | 0.9422 | 10.3763 | 88.6792 | 1 |
| G_Gmax | rung3_ood_high_stress | BaggedTrees | Direct Black-Box | 0.9764 | 0.0216 | 0.0364 | 95.5914 | 0.9407 | 11.2885 | 90.5660 | 2 |
| G_Gmax | rung3_ood_high_stress | LightGBM | Direct Black-Box | 0.9685 | 0.0269 | 0.0420 | 94.7312 | 0.9236 | 12.4287 | 92.4528 | 6 |
| G_Gmax | rung3_ood_high_stress | XGBoost | Direct Black-Box | 0.9707 | 0.0230 | 0.0406 | 94.6237 | 0.9277 | 18.1300 | 100.0000 | 4 |
| G_Gmax | rung3_ood_high_stress | CatBoost | Direct Black-Box | 0.9745 | 0.0212 | 0.0378 | 95.1613 | 0.9313 | 13.4550 | 77.3585 | 3 |
| G_Gmax | rung3_ood_high_stress | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.9433 | 0.0329 | 0.0564 | 89.2473 | 0.8918 | 0.0000 | 0.0000 | 10 |
| G_Gmax | rung3_ood_high_stress | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.9674 | 0.0239 | 0.0428 | 92.0430 | 0.9195 | 0.0000 | 0.0000 | 8 |
| G_Gmax | rung3_ood_high_stress | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.9680 | 0.0231 | 0.0424 | 92.3656 | 0.9321 | 0.0000 | 0.0000 | 7 |
| G_Gmax | rung3_ood_high_stress | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.9701 | 0.0232 | 0.0409 | 92.5806 | 0.9231 | 0.0000 | 0.0000 | 5 |
| G_Gmax | rung3_ood_high_stress | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.9659 | 0.0244 | 0.0437 | 91.5054 | 0.9246 | 0.0000 | 0.0000 | 9 |
| G_Gmax | rung3_ood_high_pi | Exact Darendeli (2001) | Analytical Baseline | 0.9222 | 0.0468 | 0.0652 | 92.1379 | 0.8569 | 0.0000 | 0.0000 | 12 |
| G_Gmax | rung3_ood_high_pi | Zhang et al. (2005) — Quaternary | Analytical Baseline | 0.9510 | 0.0373 | 0.0518 | 91.4483 | 0.9146 | 0.0000 | 0.0000 | 10 |
| G_Gmax | rung3_ood_high_pi | Ishibashi & Zhang (1993) | Analytical Baseline | 0.8159 | 0.0594 | 0.1004 | 79.4483 | 0.7235 | 0.0000 | 0.0000 | 13 |
| G_Gmax | rung3_ood_high_pi | GPR | Direct Black-Box | 0.8078 | 0.0742 | 0.1026 | 86.2069 | 0.6479 | 12.0235 | 65.1163 | 14 |
| G_Gmax | rung3_ood_high_pi | ExtraTrees | Direct Black-Box | 0.9704 | 0.0260 | 0.0402 | 95.8621 | 0.9465 | 6.3050 | 69.7674 | 1 |
| G_Gmax | rung3_ood_high_pi | BaggedTrees | Direct Black-Box | 0.9680 | 0.0267 | 0.0419 | 94.8966 | 0.9407 | 8.2111 | 69.7674 | 3 |
| G_Gmax | rung3_ood_high_pi | LightGBM | Direct Black-Box | 0.9546 | 0.0317 | 0.0499 | 93.1034 | 0.9389 | 9.0909 | 79.0698 | 9 |
| G_Gmax | rung3_ood_high_pi | XGBoost | Direct Black-Box | 0.9680 | 0.0276 | 0.0419 | 95.4483 | 0.9209 | 8.7977 | 69.7674 | 2 |
| G_Gmax | rung3_ood_high_pi | CatBoost | Direct Black-Box | 0.9662 | 0.0292 | 0.0430 | 95.1724 | 0.9397 | 8.5044 | 67.4419 | 4 |
| G_Gmax | rung3_ood_high_pi | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.9253 | 0.0360 | 0.0639 | 89.3793 | 0.8777 | 0.0000 | 0.0000 | 11 |
| G_Gmax | rung3_ood_high_pi | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.9548 | 0.0285 | 0.0498 | 94.0690 | 0.8945 | 0.0000 | 0.0000 | 8 |
| G_Gmax | rung3_ood_high_pi | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.9609 | 0.0260 | 0.0463 | 92.4138 | 0.9212 | 0.0000 | 0.0000 | 5 |
| G_Gmax | rung3_ood_high_pi | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.9593 | 0.0273 | 0.0472 | 93.5172 | 0.9051 | 0.0000 | 0.0000 | 6 |
| G_Gmax | rung3_ood_high_pi | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.9585 | 0.0263 | 0.0476 | 92.4138 | 0.9198 | 0.0000 | 0.0000 | 7 |
| Damping_Ratio_pct | rung0_row_random | Exact Darendeli (2001) | Analytical Baseline | 0.7694 | 1.3956 | 1.8508 | 33.3333 | 0.2869 | 0.0000 | 0.0000 | 12 |
| Damping_Ratio_pct | rung0_row_random | Zhang et al. (2005) — Quaternary | Analytical Baseline | 0.7017 | 1.6329 | 2.1052 | 21.7359 | 0.3054 | 0.0000 | 0.0000 | 13 |
| Damping_Ratio_pct | rung0_row_random | Ishibashi & Zhang (1993) | Analytical Baseline | 0.3642 | 2.5089 | 3.0733 | 7.2952 | -0.3186 | 0.0000 | 0.0000 | 14 |
| Damping_Ratio_pct | rung0_row_random | GPR | Direct Black-Box | 0.9624 | 0.4098 | 0.7472 | 88.2529 | 0.9160 | 20.4464 | 98.1707 | 2 |
| Damping_Ratio_pct | rung0_row_random | ExtraTrees | Direct Black-Box | 0.9176 | 0.6215 | 1.1063 | 79.7606 | 0.8607 | 20.8848 | 98.1707 | 7 |
| Damping_Ratio_pct | rung0_row_random | BaggedTrees | Direct Black-Box | 0.9128 | 0.6195 | 1.1382 | 80.3591 | 0.8517 | 20.0478 | 98.1707 | 8 |
| Damping_Ratio_pct | rung0_row_random | LightGBM | Direct Black-Box | 0.9509 | 0.4761 | 0.8542 | 86.6442 | 0.9106 | 18.7724 | 95.1220 | 4 |
| Damping_Ratio_pct | rung0_row_random | XGBoost | Direct Black-Box | 0.9420 | 0.5068 | 0.9278 | 85.6341 | 0.8958 | 17.4572 | 96.9512 | 5 |
| Damping_Ratio_pct | rung0_row_random | CatBoost | Direct Black-Box | 0.9535 | 0.5027 | 0.8308 | 82.9405 | 0.9017 | 14.9063 | 92.0732 | 3 |
| Damping_Ratio_pct | rung0_row_random | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.8937 | 0.8720 | 1.2564 | 57.7628 | 0.6761 | 10.7214 | 82.9268 | 11 |
| Damping_Ratio_pct | rung0_row_random | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.8968 | 0.8459 | 1.2383 | 59.8578 | 0.6738 | 10.0040 | 84.1463 | 10 |
| Damping_Ratio_pct | rung0_row_random | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.9695 | 0.3702 | 0.6732 | 90.0486 | 0.9468 | 15.5839 | 92.0732 | 1 |
| Damping_Ratio_pct | rung0_row_random | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.8993 | 0.8282 | 1.2233 | 61.7658 | 0.6827 | 9.8844 | 83.5366 | 9 |
| Damping_Ratio_pct | rung0_row_random | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.9406 | 0.6199 | 0.9394 | 72.2783 | 0.8307 | 0.0000 | 0.0000 | 6 |
| Damping_Ratio_pct | rung1_specimen_gkf | Exact Darendeli (2001) | Analytical Baseline | 0.7694 | 1.3956 | 1.8508 | 33.3333 | 0.2869 | 0.0000 | 0.0000 | 12 |
| Damping_Ratio_pct | rung1_specimen_gkf | Zhang et al. (2005) — Quaternary | Analytical Baseline | 0.7017 | 1.6329 | 2.1052 | 21.7359 | 0.3054 | 0.0000 | 0.0000 | 13 |
| Damping_Ratio_pct | rung1_specimen_gkf | Ishibashi & Zhang (1993) | Analytical Baseline | 0.3642 | 2.5089 | 3.0733 | 7.2952 | -0.3186 | 0.0000 | 0.0000 | 14 |
| Damping_Ratio_pct | rung1_specimen_gkf | GPR | Direct Black-Box | 0.7992 | 1.2060 | 1.7270 | 45.0056 | 0.3277 | 14.7469 | 66.4634 | 11 |
| Damping_Ratio_pct | rung1_specimen_gkf | ExtraTrees | Direct Black-Box | 0.8843 | 0.8775 | 1.3111 | 56.1541 | 0.7974 | 16.0622 | 92.6829 | 1 |
| Damping_Ratio_pct | rung1_specimen_gkf | BaggedTrees | Direct Black-Box | 0.8736 | 0.9101 | 1.3700 | 56.9398 | 0.7617 | 15.2650 | 92.0732 | 4 |
| Damping_Ratio_pct | rung1_specimen_gkf | LightGBM | Direct Black-Box | 0.8640 | 0.9582 | 1.4216 | 54.2088 | 0.7486 | 14.4281 | 91.4634 | 6 |
| Damping_Ratio_pct | rung1_specimen_gkf | XGBoost | Direct Black-Box | 0.8731 | 0.9090 | 1.3729 | 56.9024 | 0.7492 | 12.4751 | 89.6341 | 5 |
| Damping_Ratio_pct | rung1_specimen_gkf | CatBoost | Direct Black-Box | 0.8800 | 0.8747 | 1.3353 | 57.9499 | 0.7679 | 7.9314 | 61.5854 | 3 |
| Damping_Ratio_pct | rung1_specimen_gkf | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.8327 | 1.1253 | 1.5767 | 44.2200 | 0.5684 | 0.0000 | 0.0000 | 8 |
| Damping_Ratio_pct | rung1_specimen_gkf | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.8182 | 1.1404 | 1.6433 | 45.0056 | 0.5293 | 0.0000 | 0.0000 | 10 |
| Damping_Ratio_pct | rung1_specimen_gkf | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.8804 | 0.8588 | 1.3330 | 59.3341 | 0.7542 | 0.0000 | 0.0000 | 2 |
| Damping_Ratio_pct | rung1_specimen_gkf | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.8281 | 1.0906 | 1.5978 | 46.6143 | 0.5623 | 0.0000 | 0.0000 | 9 |
| Damping_Ratio_pct | rung1_specimen_gkf | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.8632 | 0.9600 | 1.4255 | 52.7497 | 0.6733 | 0.0000 | 0.0000 | 7 |
| Damping_Ratio_pct | rung2_site_loso | Exact Darendeli (2001) | Analytical Baseline | 0.7694 | 1.3956 | 1.8508 | 33.3333 | 0.2869 | 0.0000 | 0.0000 | 11 |
| Damping_Ratio_pct | rung2_site_loso | Zhang et al. (2005) — Quaternary | Analytical Baseline | 0.7017 | 1.6329 | 2.1052 | 21.7359 | 0.3054 | 0.0000 | 0.0000 | 13 |
| Damping_Ratio_pct | rung2_site_loso | Ishibashi & Zhang (1993) | Analytical Baseline | 0.3642 | 2.5089 | 3.0733 | 7.2952 | -0.3186 | 0.0000 | 0.0000 | 14 |
| Damping_Ratio_pct | rung2_site_loso | GPR | Direct Black-Box | 0.7657 | 1.2610 | 1.8657 | 44.1077 | 0.4449 | 13.6309 | 62.1951 | 12 |
| Damping_Ratio_pct | rung2_site_loso | ExtraTrees | Direct Black-Box | 0.8576 | 0.9412 | 1.4546 | 54.8822 | 0.7592 | 14.8665 | 91.4634 | 1 |
| Damping_Ratio_pct | rung2_site_loso | BaggedTrees | Direct Black-Box | 0.8468 | 0.9760 | 1.5085 | 56.8649 | 0.7346 | 15.3448 | 92.6829 | 4 |
| Damping_Ratio_pct | rung2_site_loso | LightGBM | Direct Black-Box | 0.8314 | 1.0223 | 1.5825 | 54.1713 | 0.7083 | 13.4316 | 85.3659 | 7 |
| Damping_Ratio_pct | rung2_site_loso | XGBoost | Direct Black-Box | 0.8392 | 0.9920 | 1.5457 | 55.6678 | 0.7132 | 11.0004 | 80.4878 | 5 |
| Damping_Ratio_pct | rung2_site_loso | CatBoost | Direct Black-Box | 0.8500 | 0.9677 | 1.4927 | 56.0793 | 0.7221 | 6.2575 | 54.8780 | 2 |
| Damping_Ratio_pct | rung2_site_loso | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.8030 | 1.1616 | 1.7108 | 46.2028 | 0.5152 | 0.0000 | 0.0000 | 9 |
| Damping_Ratio_pct | rung2_site_loso | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.7864 | 1.1861 | 1.7813 | 45.4920 | 0.4930 | 0.0000 | 0.0000 | 10 |
| Damping_Ratio_pct | rung2_site_loso | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.8496 | 0.9470 | 1.4946 | 57.0146 | 0.7122 | 0.0000 | 0.0000 | 3 |
| Damping_Ratio_pct | rung2_site_loso | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.8117 | 1.1264 | 1.6726 | 45.5294 | 0.5499 | 0.0000 | 0.0000 | 8 |
| Damping_Ratio_pct | rung2_site_loso | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.8356 | 1.0199 | 1.5628 | 52.4130 | 0.6355 | 0.0000 | 0.0000 | 6 |
| Damping_Ratio_pct | rung3_ood_high_stress | Exact Darendeli (2001) | Analytical Baseline | 0.7473 | 1.4522 | 1.8280 | 24.1771 | -0.1416 | 0.0000 | 0.0000 | 8 |
| Damping_Ratio_pct | rung3_ood_high_stress | Zhang et al. (2005) — Quaternary | Analytical Baseline | 0.6474 | 1.6601 | 2.1591 | 15.7775 | -0.1472 | 0.0000 | 0.0000 | 12 |
| Damping_Ratio_pct | rung3_ood_high_stress | Ishibashi & Zhang (1993) | Analytical Baseline | 0.2216 | 2.5402 | 3.2082 | 4.3133 | -1.0153 | 0.0000 | 0.0000 | 13 |
| Damping_Ratio_pct | rung3_ood_high_stress | GPR | Direct Black-Box | -0.8278 | 4.4140 | 4.9159 | 6.2429 | -6.9453 | 0.0000 | 0.0000 | 14 |
| Damping_Ratio_pct | rung3_ood_high_stress | ExtraTrees | Direct Black-Box | 0.7686 | 1.3433 | 1.7490 | 34.6198 | 0.0661 | 9.7826 | 77.3585 | 5 |
| Damping_Ratio_pct | rung3_ood_high_stress | BaggedTrees | Direct Black-Box | 0.7777 | 1.3228 | 1.7143 | 35.6413 | 0.2162 | 12.8019 | 79.2453 | 2 |
| Damping_Ratio_pct | rung3_ood_high_stress | LightGBM | Direct Black-Box | 0.7223 | 1.4442 | 1.9162 | 34.1657 | -0.1147 | 11.4734 | 92.4528 | 10 |
| Damping_Ratio_pct | rung3_ood_high_stress | XGBoost | Direct Black-Box | 0.7640 | 1.3691 | 1.7664 | 35.9818 | -0.0908 | 13.7681 | 92.4528 | 6 |
| Damping_Ratio_pct | rung3_ood_high_stress | CatBoost | Direct Black-Box | 0.7536 | 1.3956 | 1.8051 | 32.5766 | -0.0964 | 5.6763 | 64.1509 | 7 |
| Damping_Ratio_pct | rung3_ood_high_stress | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.6695 | 1.7321 | 2.0903 | 27.5823 | -0.3095 | 0.0000 | 0.0000 | 11 |
| Damping_Ratio_pct | rung3_ood_high_stress | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.7795 | 1.2927 | 1.7073 | 34.1657 | -0.0462 | 0.0000 | 0.0000 | 1 |
| Damping_Ratio_pct | rung3_ood_high_stress | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.7447 | 1.3768 | 1.8374 | 34.6198 | -0.3242 | 0.0000 | 0.0000 | 9 |
| Damping_Ratio_pct | rung3_ood_high_stress | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.7760 | 1.2373 | 1.7210 | 36.3224 | -0.3930 | 0.0000 | 0.0000 | 3 |
| Damping_Ratio_pct | rung3_ood_high_stress | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.7692 | 1.3284 | 1.7469 | 33.8252 | -0.2675 | 0.0000 | 0.0000 | 4 |
| Damping_Ratio_pct | rung3_ood_high_pi | Exact Darendeli (2001) | Analytical Baseline | 0.7480 | 1.3568 | 1.6829 | 32.7327 | 0.2604 | 0.0000 | 0.0000 | 11 |
| Damping_Ratio_pct | rung3_ood_high_pi | Zhang et al. (2005) — Quaternary | Analytical Baseline | 0.7515 | 1.3873 | 1.6715 | 29.2793 | 0.2663 | 0.0000 | 0.0000 | 10 |
| Damping_Ratio_pct | rung3_ood_high_pi | Ishibashi & Zhang (1993) | Analytical Baseline | 0.1793 | 2.7088 | 3.0372 | 2.4024 | -0.9488 | 0.0000 | 0.0000 | 14 |
| Damping_Ratio_pct | rung3_ood_high_pi | GPR | Direct Black-Box | 0.6325 | 1.4432 | 2.0326 | 37.3874 | 0.4849 | 18.2986 | 62.7907 | 13 |
| Damping_Ratio_pct | rung3_ood_high_pi | ExtraTrees | Direct Black-Box | 0.8443 | 0.9005 | 1.3231 | 57.2072 | 0.7064 | 17.0144 | 95.3488 | 3 |
| Damping_Ratio_pct | rung3_ood_high_pi | BaggedTrees | Direct Black-Box | 0.8117 | 1.0404 | 1.4548 | 50.7508 | 0.6370 | 14.7673 | 93.0233 | 6 |
| Damping_Ratio_pct | rung3_ood_high_pi | LightGBM | Direct Black-Box | 0.7964 | 0.9777 | 1.5130 | 56.9069 | 0.6377 | 15.4093 | 93.0233 | 7 |
| Damping_Ratio_pct | rung3_ood_high_pi | XGBoost | Direct Black-Box | 0.8444 | 0.9214 | 1.3227 | 56.7568 | 0.7155 | 17.4960 | 97.6744 | 2 |
| Damping_Ratio_pct | rung3_ood_high_pi | CatBoost | Direct Black-Box | 0.8599 | 0.8727 | 1.2548 | 57.9580 | 0.7343 | 9.9518 | 83.7209 | 1 |
| Damping_Ratio_pct | rung3_ood_high_pi | LightGBM-PhysRes | Physics-Residual + Monotonic | 0.7330 | 1.3012 | 1.7325 | 38.5886 | 0.3277 | 0.0000 | 0.0000 | 12 |
| Damping_Ratio_pct | rung3_ood_high_pi | XGBoost-PhysRes | Physics-Residual + Monotonic | 0.7656 | 1.1492 | 1.6231 | 46.0961 | 0.4747 | 0.0000 | 0.0000 | 9 |
| Damping_Ratio_pct | rung3_ood_high_pi | ExtraTrees-PhysRes | Physics-Residual + Monotonic | 0.8396 | 0.9075 | 1.3429 | 56.6066 | 0.6839 | 0.0000 | 0.0000 | 4 |
| Damping_Ratio_pct | rung3_ood_high_pi | CatBoost-PhysRes | Physics-Residual + Monotonic | 0.7849 | 1.1300 | 1.5550 | 42.9429 | 0.5635 | 0.0000 | 0.0000 | 8 |
| Damping_Ratio_pct | rung3_ood_high_pi | Physics-Constrained Ensemble | Physics-Residual + Monotonic | 0.8288 | 0.9565 | 1.3870 | 55.2553 | 0.6318 | 0.0000 | 0.0000 | 5 |

## 7. Experiment B1: Post-Test Threshold Feature Leakage (`[L2]`, Almarzooqi et al. 2025 Audit, $N=132$ Complete `gl+gv` Specimens)

| target | regime | feature_set | model | r2 | mae | rmse | a20_pct | curve_mean_r2 | n_points | n_specimens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Shear_Modulus_MPa | row_random_10fold | pretest_only | GPR | 0.9943 | 1.8302 | 3.7041 | 99.1045 | 0.9740 | 2345 | 132 |
| Shear_Modulus_MPa | row_random_10fold | pretest_only | BaggedTrees | 0.9928 | 2.0953 | 4.1597 | 92.9638 | 0.9398 | 2345 | 132 |
| Shear_Modulus_MPa | row_random_10fold | pretest_only | CatBoost | 0.9962 | 2.2036 | 3.0266 | 97.2708 | 0.9587 | 2345 | 132 |
| Shear_Modulus_MPa | row_random_10fold | with_posttest_thresholds_L2 | GPR | 0.9993 | 0.6287 | 1.3415 | 99.0618 | 0.9963 | 2345 | 132 |
| Shear_Modulus_MPa | row_random_10fold | with_posttest_thresholds_L2 | BaggedTrees | 0.9932 | 2.0449 | 4.0646 | 93.4328 | 0.9426 | 2345 | 132 |
| Shear_Modulus_MPa | row_random_10fold | with_posttest_thresholds_L2 | CatBoost | 0.9973 | 1.8818 | 2.5531 | 97.5693 | 0.9692 | 2345 | 132 |
| Shear_Modulus_MPa | site_loso | pretest_only | GPR | 0.7243 | 17.7606 | 25.8151 | 53.2196 | -10.6837 | 2345 | 132 |
| Shear_Modulus_MPa | site_loso | pretest_only | BaggedTrees | 0.7342 | 16.5382 | 25.3467 | 56.4606 | -0.5490 | 2345 | 132 |
| Shear_Modulus_MPa | site_loso | pretest_only | CatBoost | 0.8263 | 13.6297 | 20.4918 | 61.7484 | -0.5746 | 2345 | 132 |
| Shear_Modulus_MPa | site_loso | with_posttest_thresholds_L2 | GPR | 0.8100 | 15.5237 | 21.4290 | 52.3667 | -10.9919 | 2345 | 132 |
| Shear_Modulus_MPa | site_loso | with_posttest_thresholds_L2 | BaggedTrees | 0.7358 | 16.2107 | 25.2718 | 57.1429 | -0.4256 | 2345 | 132 |
| Shear_Modulus_MPa | site_loso | with_posttest_thresholds_L2 | CatBoost | 0.8340 | 13.7618 | 20.0296 | 58.5928 | -0.6065 | 2345 | 132 |
| G_Gmax | row_random_10fold | pretest_only | GPR | 0.9985 | 0.0058 | 0.0099 | 99.4456 | 0.9981 | 2345 | 132 |
| G_Gmax | row_random_10fold | pretest_only | BaggedTrees | 0.9803 | 0.0200 | 0.0357 | 95.4797 | 0.9658 | 2345 | 132 |
| G_Gmax | row_random_10fold | pretest_only | CatBoost | 0.9952 | 0.0108 | 0.0177 | 98.5501 | 0.9933 | 2345 | 132 |
| G_Gmax | row_random_10fold | with_posttest_thresholds_L2 | GPR | 0.9982 | 0.0066 | 0.0109 | 99.4456 | 0.9976 | 2345 | 132 |
| G_Gmax | row_random_10fold | with_posttest_thresholds_L2 | BaggedTrees | 0.9886 | 0.0145 | 0.0272 | 96.9296 | 0.9804 | 2345 | 132 |
| G_Gmax | row_random_10fold | with_posttest_thresholds_L2 | CatBoost | 0.9963 | 0.0093 | 0.0154 | 98.7207 | 0.9947 | 2345 | 132 |
| G_Gmax | site_loso | pretest_only | GPR | 0.9392 | 0.0397 | 0.0626 | 90.8316 | 0.8921 | 2345 | 132 |
| G_Gmax | site_loso | pretest_only | BaggedTrees | 0.9718 | 0.0238 | 0.0426 | 93.3902 | 0.9480 | 2345 | 132 |
| G_Gmax | site_loso | pretest_only | CatBoost | 0.9727 | 0.0233 | 0.0419 | 93.8593 | 0.9535 | 2345 | 132 |
| G_Gmax | site_loso | with_posttest_thresholds_L2 | GPR | 0.9628 | 0.0302 | 0.0490 | 94.0725 | 0.9209 | 2345 | 132 |
| G_Gmax | site_loso | with_posttest_thresholds_L2 | BaggedTrees | 0.9842 | 0.0168 | 0.0319 | 95.4797 | 0.9710 | 2345 | 132 |
| G_Gmax | site_loso | with_posttest_thresholds_L2 | CatBoost | 0.9875 | 0.0163 | 0.0284 | 96.7591 | 0.9750 | 2345 | 132 |
| Damping_Ratio_pct | row_random_10fold | pretest_only | GPR | 0.9664 | 0.3986 | 0.7284 | 89.1384 | 0.9528 | 2182 | 132 |
| Damping_Ratio_pct | row_random_10fold | pretest_only | BaggedTrees | 0.9216 | 0.6129 | 1.1121 | 81.0724 | 0.8698 | 2182 | 132 |
| Damping_Ratio_pct | row_random_10fold | pretest_only | CatBoost | 0.9592 | 0.4835 | 0.8022 | 84.5555 | 0.9368 | 2182 | 132 |
| Damping_Ratio_pct | row_random_10fold | with_posttest_thresholds_L2 | GPR | 0.9752 | 0.3469 | 0.6260 | 90.8799 | 0.9666 | 2182 | 132 |
| Damping_Ratio_pct | row_random_10fold | with_posttest_thresholds_L2 | BaggedTrees | 0.9301 | 0.5874 | 1.0500 | 82.2640 | 0.8892 | 2182 | 132 |
| Damping_Ratio_pct | row_random_10fold | with_posttest_thresholds_L2 | CatBoost | 0.9616 | 0.4671 | 0.7788 | 86.4803 | 0.9429 | 2182 | 132 |
| Damping_Ratio_pct | site_loso | pretest_only | GPR | 0.7382 | 1.4330 | 2.0320 | 38.0385 | 0.5670 | 2182 | 132 |
| Damping_Ratio_pct | site_loso | pretest_only | BaggedTrees | 0.8433 | 1.0246 | 1.5720 | 54.8579 | 0.7561 | 2182 | 132 |
| Damping_Ratio_pct | site_loso | pretest_only | CatBoost | 0.8436 | 1.0223 | 1.5708 | 53.6664 | 0.7493 | 2182 | 132 |
| Damping_Ratio_pct | site_loso | with_posttest_thresholds_L2 | GPR | 0.7556 | 1.4049 | 1.9634 | 39.4592 | 0.5552 | 2182 | 132 |
| Damping_Ratio_pct | site_loso | with_posttest_thresholds_L2 | BaggedTrees | 0.8544 | 1.0088 | 1.5154 | 54.5371 | 0.7768 | 2182 | 132 |
| Damping_Ratio_pct | site_loso | with_posttest_thresholds_L2 | CatBoost | 0.8556 | 1.0090 | 1.5090 | 54.7663 | 0.7764 | 2182 | 132 |

## 8. Experiment B2: Lab $G/G_{\max}$ Feature Leakage for Damping $D$ (Lendo-Siwicka 2023 / Borderon 2025b Audit, $N=2,673$ Measured Points)

| regime | feature_set | model | r2 | mae | rmse | a20_pct | curve_mean_r2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rung0_row_random | pretest_only | GPR | 0.9624 | 0.4098 | 0.7472 | 88.2529 | 0.9160 |
| rung0_row_random | pretest_only | BaggedTrees | 0.9128 | 0.6195 | 1.1382 | 80.3591 | 0.8517 |
| rung0_row_random | pretest_only | ExtraTrees | 0.9176 | 0.6215 | 1.1063 | 79.7606 | 0.8607 |
| rung0_row_random | pretest_only | LightGBM | 0.9509 | 0.4761 | 0.8542 | 86.6442 | 0.9106 |
| rung0_row_random | pretest_only | XGBoost | 0.9420 | 0.5068 | 0.9278 | 85.6341 | 0.8958 |
| rung0_row_random | pretest_only | CatBoost | 0.9535 | 0.5027 | 0.8308 | 82.9405 | 0.9017 |
| rung0_row_random | with_lab_GGmax_L2 | GPR | 0.9595 | 0.4572 | 0.7760 | 85.0355 | 0.9246 |
| rung0_row_random | with_lab_GGmax_L2 | BaggedTrees | 0.9290 | 0.5852 | 1.0273 | 81.8930 | 0.8844 |
| rung0_row_random | with_lab_GGmax_L2 | ExtraTrees | 0.9262 | 0.6057 | 1.0471 | 80.0599 | 0.8800 |
| rung0_row_random | with_lab_GGmax_L2 | LightGBM | 0.9577 | 0.4401 | 0.7927 | 87.9910 | 0.9253 |
| rung0_row_random | with_lab_GGmax_L2 | XGBoost | 0.9560 | 0.4456 | 0.8089 | 87.2428 | 0.9246 |
| rung0_row_random | with_lab_GGmax_L2 | CatBoost | 0.9609 | 0.4582 | 0.7621 | 85.4471 | 0.9255 |
| rung2_site_loso | pretest_only | GPR | 0.7657 | 1.2610 | 1.8657 | 44.1077 | 0.4449 |
| rung2_site_loso | pretest_only | BaggedTrees | 0.8468 | 0.9760 | 1.5085 | 56.8649 | 0.7346 |
| rung2_site_loso | pretest_only | ExtraTrees | 0.8576 | 0.9412 | 1.4546 | 54.8822 | 0.7592 |
| rung2_site_loso | pretest_only | LightGBM | 0.8314 | 1.0223 | 1.5825 | 54.1713 | 0.7083 |
| rung2_site_loso | pretest_only | XGBoost | 0.8392 | 0.9920 | 1.5457 | 55.6678 | 0.7132 |
| rung2_site_loso | pretest_only | CatBoost | 0.8500 | 0.9677 | 1.4927 | 56.0793 | 0.7221 |
| rung2_site_loso | with_lab_GGmax_L2 | GPR | 0.8320 | 1.0735 | 1.5796 | 50.0187 | 0.5154 |
| rung2_site_loso | with_lab_GGmax_L2 | BaggedTrees | 0.8838 | 0.8874 | 1.3139 | 58.7729 | 0.8070 |
| rung2_site_loso | with_lab_GGmax_L2 | ExtraTrees | 0.8860 | 0.8768 | 1.3015 | 56.6031 | 0.8138 |
| rung2_site_loso | with_lab_GGmax_L2 | LightGBM | 0.8673 | 0.9415 | 1.4040 | 56.4534 | 0.7875 |
| rung2_site_loso | with_lab_GGmax_L2 | XGBoost | 0.8723 | 0.9178 | 1.3772 | 57.0520 | 0.7890 |
| rung2_site_loso | with_lab_GGmax_L2 | CatBoost | 0.8811 | 0.8882 | 1.3291 | 57.9873 | 0.7946 |

## 9. Experiment C: Backfilled Small-Strain Damping Target-Artifact Audit (`190` Backfilled vs. `2,673` Measured Points)

| regime | train_set | eval_slice | model | r2 | mae | rmse | a20_pct | n_points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rung1_specimen_gkf | all_2863 | all_points_incl_backfill | Exact Darendeli (2001) | 0.7615 | 1.4046 | 1.8441 | 31.5054 | 2863 |
| rung1_specimen_gkf | all_2863 | measured_only | Exact Darendeli (2001) | 0.7694 | 1.3956 | 1.8508 | 33.3333 | 2673 |
| rung1_specimen_gkf | all_2863 | small_strain_all_lt_1e-3 | Exact Darendeli (2001) | -2.3748 | 1.4506 | 1.7013 | 5.5416 | 794 |
| rung1_specimen_gkf | all_2863 | small_strain_measured_lt_1e-3 | Exact Darendeli (2001) | -2.2367 | 1.4256 | 1.6876 | 5.5921 | 608 |
| rung1_specimen_gkf | all_2863 | backfilled_190_only | Exact Darendeli (2001) | -1.1131 | 1.5318 | 1.7475 | 5.7895 | 190 |
| rung1_specimen_gkf | all_2863 | all_points_incl_backfill | CatBoost | 0.8800 | 0.8719 | 1.3082 | 55.8854 | 2863 |
| rung1_specimen_gkf | all_2863 | measured_only | CatBoost | 0.8803 | 0.8838 | 1.3337 | 56.8649 | 2673 |
| rung1_specimen_gkf | all_2863 | small_strain_all_lt_1e-3 | CatBoost | 0.2029 | 0.6298 | 0.8268 | 44.9622 | 794 |
| rung1_specimen_gkf | all_2863 | small_strain_measured_lt_1e-3 | CatBoost | 0.2376 | 0.6114 | 0.8191 | 45.8882 | 608 |
| rung1_specimen_gkf | all_2863 | backfilled_190_only | CatBoost | 0.4714 | 0.7051 | 0.8740 | 42.1053 | 190 |
| rung1_specimen_gkf | all_2863 | all_points_incl_backfill | LightGBM | 0.8648 | 0.9374 | 1.3885 | 53.7199 | 2863 |
| rung1_specimen_gkf | all_2863 | measured_only | LightGBM | 0.8653 | 0.9503 | 1.4148 | 54.6951 | 2673 |
| rung1_specimen_gkf | all_2863 | small_strain_all_lt_1e-3 | LightGBM | 0.1082 | 0.6780 | 0.8746 | 41.9395 | 794 |
| rung1_specimen_gkf | all_2863 | small_strain_measured_lt_1e-3 | LightGBM | 0.1487 | 0.6610 | 0.8655 | 42.4342 | 608 |
| rung1_specimen_gkf | all_2863 | backfilled_190_only | LightGBM | 0.3832 | 0.7572 | 0.9441 | 40.0000 | 190 |
| rung1_specimen_gkf | all_2863 | all_points_incl_backfill | CatBoost-PhysRes | 0.8279 | 1.0702 | 1.5665 | 45.5466 | 2863 |
| rung1_specimen_gkf | all_2863 | measured_only | CatBoost-PhysRes | 0.8311 | 1.0730 | 1.5841 | 47.1380 | 2673 |
| rung1_specimen_gkf | all_2863 | small_strain_all_lt_1e-3 | CatBoost-PhysRes | -0.6733 | 0.9066 | 1.1980 | 28.5894 | 794 |
| rung1_specimen_gkf | all_2863 | small_strain_measured_lt_1e-3 | CatBoost-PhysRes | -0.5489 | 0.8695 | 1.1675 | 30.5921 | 608 |
| rung1_specimen_gkf | all_2863 | backfilled_190_only | CatBoost-PhysRes | -0.1589 | 1.0312 | 1.2941 | 23.1579 | 190 |
| rung1_specimen_gkf | all_2863 | all_points_incl_backfill | ExtraTrees-PhysRes | 0.8813 | 0.8419 | 1.3011 | 58.9591 | 2863 |
| rung1_specimen_gkf | all_2863 | measured_only | ExtraTrees-PhysRes | 0.8815 | 0.8536 | 1.3265 | 60.1571 | 2673 |
| rung1_specimen_gkf | all_2863 | small_strain_all_lt_1e-3 | ExtraTrees-PhysRes | 0.2280 | 0.6170 | 0.8137 | 46.2217 | 794 |
| rung1_specimen_gkf | all_2863 | small_strain_measured_lt_1e-3 | ExtraTrees-PhysRes | 0.2640 | 0.6020 | 0.8047 | 47.5329 | 608 |
| rung1_specimen_gkf | all_2863 | backfilled_190_only | ExtraTrees-PhysRes | 0.4796 | 0.6781 | 0.8672 | 42.1053 | 190 |
| rung1_specimen_gkf | all_2863 | all_points_incl_backfill | LightGBM-PhysRes | 0.8306 | 1.1020 | 1.5544 | 44.1146 | 2863 |
| rung1_specimen_gkf | all_2863 | measured_only | LightGBM-PhysRes | 0.8335 | 1.1070 | 1.5728 | 45.6790 | 2673 |
| rung1_specimen_gkf | all_2863 | small_strain_all_lt_1e-3 | LightGBM-PhysRes | -0.6892 | 0.9438 | 1.2037 | 28.8413 | 794 |
| rung1_specimen_gkf | all_2863 | small_strain_measured_lt_1e-3 | LightGBM-PhysRes | -0.5976 | 0.9180 | 1.1856 | 31.0855 | 608 |
| rung1_specimen_gkf | all_2863 | backfilled_190_only | LightGBM-PhysRes | -0.1104 | 1.0323 | 1.2668 | 22.1053 | 190 |
| rung1_specimen_gkf | all_2863 | all_points_incl_backfill | Physics-Constrained Ensemble | 0.8630 | 0.9412 | 1.3979 | 52.3227 | 2863 |
| rung1_specimen_gkf | all_2863 | measured_only | Physics-Constrained Ensemble | 0.8645 | 0.9487 | 1.4190 | 53.6850 | 2673 |
| rung1_specimen_gkf | all_2863 | small_strain_all_lt_1e-3 | Physics-Constrained Ensemble | -0.1435 | 0.7473 | 0.9903 | 38.0353 | 794 |
| rung1_specimen_gkf | all_2863 | small_strain_measured_lt_1e-3 | Physics-Constrained Ensemble | -0.0744 | 0.7224 | 0.9723 | 39.6382 | 608 |
| rung1_specimen_gkf | all_2863 | backfilled_190_only | Physics-Constrained Ensemble | 0.2263 | 0.8371 | 1.0574 | 33.1579 | 190 |
| rung1_specimen_gkf | measured_only_2673 | all_points_incl_backfill | Exact Darendeli (2001) | 0.7615 | 1.4046 | 1.8441 | 31.5054 | 2863 |
| rung1_specimen_gkf | measured_only_2673 | measured_only | Exact Darendeli (2001) | 0.7694 | 1.3956 | 1.8508 | 33.3333 | 2673 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_all_lt_1e-3 | Exact Darendeli (2001) | -2.3748 | 1.4506 | 1.7013 | 5.5416 | 794 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_measured_lt_1e-3 | Exact Darendeli (2001) | -2.2367 | 1.4256 | 1.6876 | 5.5921 | 608 |
| rung1_specimen_gkf | measured_only_2673 | backfilled_190_only | Exact Darendeli (2001) | -1.1131 | 1.5318 | 1.7475 | 5.7895 | 190 |
| rung1_specimen_gkf | measured_only_2673 | all_points_incl_backfill | CatBoost | 0.8799 | 0.8619 | 1.3087 | 56.8984 | 2863 |
| rung1_specimen_gkf | measured_only_2673 | measured_only | CatBoost | 0.8800 | 0.8747 | 1.3353 | 57.9499 | 2673 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_all_lt_1e-3 | CatBoost | 0.2236 | 0.6212 | 0.8160 | 45.3401 | 794 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_measured_lt_1e-3 | CatBoost | 0.2479 | 0.6076 | 0.8135 | 46.2171 | 608 |
| rung1_specimen_gkf | measured_only_2673 | backfilled_190_only | CatBoost | 0.5003 | 0.6824 | 0.8498 | 42.1053 | 190 |
| rung1_specimen_gkf | measured_only_2673 | all_points_incl_backfill | LightGBM | 0.8638 | 0.9439 | 1.3938 | 53.0562 | 2863 |
| rung1_specimen_gkf | measured_only_2673 | measured_only | LightGBM | 0.8640 | 0.9582 | 1.4216 | 54.2088 | 2673 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_all_lt_1e-3 | LightGBM | 0.0762 | 0.6915 | 0.8901 | 40.5542 | 794 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_measured_lt_1e-3 | LightGBM | 0.0949 | 0.6823 | 0.8924 | 41.7763 | 608 |
| rung1_specimen_gkf | measured_only_2673 | backfilled_190_only | LightGBM | 0.4169 | 0.7430 | 0.9179 | 36.8421 | 190 |
| rung1_specimen_gkf | measured_only_2673 | all_points_incl_backfill | CatBoost-PhysRes | 0.8243 | 1.0902 | 1.5828 | 45.0227 | 2863 |
| rung1_specimen_gkf | measured_only_2673 | measured_only | CatBoost-PhysRes | 0.8281 | 1.0906 | 1.5978 | 46.6143 | 2673 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_all_lt_1e-3 | CatBoost-PhysRes | -0.8239 | 0.9494 | 1.2507 | 27.8338 | 794 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_measured_lt_1e-3 | CatBoost-PhysRes | -0.6869 | 0.9097 | 1.2183 | 29.4408 | 608 |
| rung1_specimen_gkf | measured_only_2673 | backfilled_190_only | CatBoost-PhysRes | -0.2698 | 1.0849 | 1.3546 | 22.6316 | 190 |
| rung1_specimen_gkf | measured_only_2673 | all_points_incl_backfill | ExtraTrees-PhysRes | 0.8801 | 0.8478 | 1.3075 | 58.0859 | 2863 |
| rung1_specimen_gkf | measured_only_2673 | measured_only | ExtraTrees-PhysRes | 0.8803 | 0.8596 | 1.3332 | 59.2967 | 2673 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_all_lt_1e-3 | ExtraTrees-PhysRes | 0.2151 | 0.6235 | 0.8205 | 45.2141 | 794 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_measured_lt_1e-3 | ExtraTrees-PhysRes | 0.2475 | 0.6097 | 0.8137 | 46.5461 | 608 |
| rung1_specimen_gkf | measured_only_2673 | backfilled_190_only | ExtraTrees-PhysRes | 0.4775 | 0.6814 | 0.8689 | 41.0526 | 190 |
| rung1_specimen_gkf | measured_only_2673 | all_points_incl_backfill | LightGBM-PhysRes | 0.8289 | 1.1227 | 1.5620 | 42.7174 | 2863 |
| rung1_specimen_gkf | measured_only_2673 | measured_only | LightGBM-PhysRes | 0.8327 | 1.1253 | 1.5767 | 44.2200 | 2673 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_all_lt_1e-3 | LightGBM-PhysRes | -0.8123 | 0.9807 | 1.2467 | 26.7003 | 794 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_measured_lt_1e-3 | LightGBM-PhysRes | -0.6909 | 0.9503 | 1.2198 | 28.4539 | 608 |
| rung1_specimen_gkf | measured_only_2673 | backfilled_190_only | LightGBM-PhysRes | -0.2407 | 1.0862 | 1.3390 | 21.5789 | 190 |
| rung1_specimen_gkf | measured_only_2673 | all_points_incl_backfill | Physics-Constrained Ensemble | 0.8615 | 0.9530 | 1.4052 | 51.3797 | 2863 |
| rung1_specimen_gkf | measured_only_2673 | measured_only | Physics-Constrained Ensemble | 0.8633 | 0.9590 | 1.4248 | 52.7497 | 2673 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_all_lt_1e-3 | Physics-Constrained Ensemble | -0.2024 | 0.7699 | 1.0155 | 36.3980 | 794 |
| rung1_specimen_gkf | measured_only_2673 | small_strain_measured_lt_1e-3 | Physics-Constrained Ensemble | -0.1257 | 0.7427 | 0.9953 | 37.8289 | 608 |
| rung1_specimen_gkf | measured_only_2673 | backfilled_190_only | Physics-Constrained Ensemble | 0.1754 | 0.8687 | 1.0917 | 32.1053 | 190 |
| rung2_site_loso | all_2863 | all_points_incl_backfill | Exact Darendeli (2001) | 0.7615 | 1.4046 | 1.8441 | 31.5054 | 2863 |
| rung2_site_loso | all_2863 | measured_only | Exact Darendeli (2001) | 0.7694 | 1.3956 | 1.8508 | 33.3333 | 2673 |
| rung2_site_loso | all_2863 | small_strain_all_lt_1e-3 | Exact Darendeli (2001) | -2.3748 | 1.4506 | 1.7013 | 5.5416 | 794 |
| rung2_site_loso | all_2863 | small_strain_measured_lt_1e-3 | Exact Darendeli (2001) | -2.2367 | 1.4256 | 1.6876 | 5.5921 | 608 |
| rung2_site_loso | all_2863 | backfilled_190_only | Exact Darendeli (2001) | -1.1131 | 1.5318 | 1.7475 | 5.7895 | 190 |
| rung2_site_loso | all_2863 | all_points_incl_backfill | CatBoost | 0.8530 | 0.9487 | 1.4477 | 55.0821 | 2863 |
| rung2_site_loso | all_2863 | measured_only | CatBoost | 0.8530 | 0.9639 | 1.4779 | 56.0793 | 2673 |
| rung2_site_loso | all_2863 | small_strain_all_lt_1e-3 | CatBoost | 0.0965 | 0.6719 | 0.8803 | 44.9622 | 794 |
| rung2_site_loso | all_2863 | small_strain_measured_lt_1e-3 | CatBoost | 0.1363 | 0.6552 | 0.8718 | 46.2171 | 608 |
| rung2_site_loso | all_2863 | backfilled_190_only | CatBoost | 0.4086 | 0.7359 | 0.9244 | 41.0526 | 190 |
| rung2_site_loso | all_2863 | all_points_incl_backfill | LightGBM | 0.8327 | 1.0044 | 1.5443 | 53.8596 | 2863 |
| rung2_site_loso | all_2863 | measured_only | LightGBM | 0.8325 | 1.0215 | 1.5775 | 54.7699 | 2673 |
| rung2_site_loso | all_2863 | small_strain_all_lt_1e-3 | LightGBM | 0.0348 | 0.7046 | 0.9098 | 43.9547 | 794 |
| rung2_site_loso | all_2863 | small_strain_measured_lt_1e-3 | LightGBM | 0.0793 | 0.6906 | 0.9001 | 44.9013 | 608 |
| rung2_site_loso | all_2863 | backfilled_190_only | LightGBM | 0.3586 | 0.7628 | 0.9627 | 41.0526 | 190 |
| rung2_site_loso | all_2863 | all_points_incl_backfill | CatBoost-PhysRes | 0.8093 | 1.1119 | 1.6491 | 45.7911 | 2863 |
| rung2_site_loso | all_2863 | measured_only | CatBoost-PhysRes | 0.8113 | 1.1212 | 1.6740 | 46.9136 | 2673 |
| rung2_site_loso | all_2863 | small_strain_all_lt_1e-3 | CatBoost-PhysRes | -0.5935 | 0.8942 | 1.1691 | 31.3602 | 794 |
| rung2_site_loso | all_2863 | small_strain_measured_lt_1e-3 | CatBoost-PhysRes | -0.4896 | 0.8691 | 1.1449 | 32.0724 | 608 |
| rung2_site_loso | all_2863 | backfilled_190_only | CatBoost-PhysRes | -0.0739 | 0.9807 | 1.2458 | 30.0000 | 190 |
| rung2_site_loso | all_2863 | all_points_incl_backfill | ExtraTrees-PhysRes | 0.8530 | 0.9251 | 1.4479 | 56.4094 | 2863 |
| rung2_site_loso | all_2863 | measured_only | ExtraTrees-PhysRes | 0.8526 | 0.9416 | 1.4797 | 57.5009 | 2673 |
| rung2_site_loso | all_2863 | small_strain_all_lt_1e-3 | ExtraTrees-PhysRes | 0.1763 | 0.6377 | 0.8405 | 45.5919 | 794 |
| rung2_site_loso | all_2863 | small_strain_measured_lt_1e-3 | ExtraTrees-PhysRes | 0.2092 | 0.6252 | 0.8342 | 47.0395 | 608 |
| rung2_site_loso | all_2863 | backfilled_190_only | ExtraTrees-PhysRes | 0.4580 | 0.6928 | 0.8850 | 41.0526 | 190 |
| rung2_site_loso | all_2863 | all_points_incl_backfill | LightGBM-PhysRes | 0.7991 | 1.1522 | 1.6924 | 44.0098 | 2863 |
| rung2_site_loso | all_2863 | measured_only | LightGBM-PhysRes | 0.8019 | 1.1600 | 1.7153 | 45.3049 | 2673 |
| rung2_site_loso | all_2863 | small_strain_all_lt_1e-3 | LightGBM-PhysRes | -0.7217 | 0.9483 | 1.2152 | 27.5819 | 794 |
| rung2_site_loso | all_2863 | small_strain_measured_lt_1e-3 | LightGBM-PhysRes | -0.5744 | 0.9193 | 1.1770 | 28.2895 | 608 |
| rung2_site_loso | all_2863 | backfilled_190_only | LightGBM-PhysRes | -0.2232 | 1.0431 | 1.3295 | 25.7895 | 190 |
| rung2_site_loso | all_2863 | all_points_incl_backfill | Physics-Constrained Ensemble | 0.8352 | 1.0044 | 1.5330 | 51.3447 | 2863 |
| rung2_site_loso | all_2863 | measured_only | Physics-Constrained Ensemble | 0.8361 | 1.0168 | 1.5604 | 52.4878 | 2673 |
| rung2_site_loso | all_2863 | small_strain_all_lt_1e-3 | Physics-Constrained Ensemble | -0.1742 | 0.7576 | 1.0036 | 38.1612 | 794 |
| rung2_site_loso | all_2863 | small_strain_measured_lt_1e-3 | Physics-Constrained Ensemble | -0.0987 | 0.7380 | 0.9832 | 39.1447 | 608 |
| rung2_site_loso | all_2863 | backfilled_190_only | Physics-Constrained Ensemble | 0.2014 | 0.8296 | 1.0743 | 35.2632 | 190 |
| rung2_site_loso | measured_only_2673 | all_points_incl_backfill | Exact Darendeli (2001) | 0.7615 | 1.4046 | 1.8441 | 31.5054 | 2863 |
| rung2_site_loso | measured_only_2673 | measured_only | Exact Darendeli (2001) | 0.7694 | 1.3956 | 1.8508 | 33.3333 | 2673 |
| rung2_site_loso | measured_only_2673 | small_strain_all_lt_1e-3 | Exact Darendeli (2001) | -2.3748 | 1.4506 | 1.7013 | 5.5416 | 794 |
| rung2_site_loso | measured_only_2673 | small_strain_measured_lt_1e-3 | Exact Darendeli (2001) | -2.2367 | 1.4256 | 1.6876 | 5.5921 | 608 |
| rung2_site_loso | measured_only_2673 | backfilled_190_only | Exact Darendeli (2001) | -1.1131 | 1.5318 | 1.7475 | 5.7895 | 190 |
| rung2_site_loso | measured_only_2673 | all_points_incl_backfill | CatBoost | 0.8503 | 0.9517 | 1.4611 | 55.1519 | 2863 |
| rung2_site_loso | measured_only_2673 | measured_only | CatBoost | 0.8500 | 0.9677 | 1.4927 | 56.0793 | 2673 |
| rung2_site_loso | measured_only_2673 | small_strain_all_lt_1e-3 | CatBoost | 0.1146 | 0.6686 | 0.8714 | 45.3401 | 794 |
| rung2_site_loso | measured_only_2673 | small_strain_measured_lt_1e-3 | CatBoost | 0.1484 | 0.6537 | 0.8657 | 46.5461 | 608 |
| rung2_site_loso | measured_only_2673 | backfilled_190_only | CatBoost | 0.4320 | 0.7272 | 0.9060 | 42.1053 | 190 |
| rung2_site_loso | measured_only_2673 | all_points_incl_backfill | LightGBM | 0.8317 | 1.0053 | 1.5491 | 53.1610 | 2863 |
| rung2_site_loso | measured_only_2673 | measured_only | LightGBM | 0.8314 | 1.0223 | 1.5825 | 54.1713 | 2673 |
| rung2_site_loso | measured_only_2673 | small_strain_all_lt_1e-3 | LightGBM | 0.0606 | 0.6973 | 0.8976 | 42.9471 | 794 |
| rung2_site_loso | measured_only_2673 | small_strain_measured_lt_1e-3 | LightGBM | 0.1071 | 0.6815 | 0.8864 | 44.2434 | 608 |
| rung2_site_loso | measured_only_2673 | backfilled_190_only | LightGBM | 0.3564 | 0.7666 | 0.9644 | 38.9474 | 190 |
| rung2_site_loso | measured_only_2673 | all_points_incl_backfill | CatBoost-PhysRes | 0.8088 | 1.1207 | 1.6513 | 43.9399 | 2863 |
| rung2_site_loso | measured_only_2673 | measured_only | CatBoost-PhysRes | 0.8117 | 1.1264 | 1.6726 | 45.5294 | 2673 |
| rung2_site_loso | measured_only_2673 | small_strain_all_lt_1e-3 | CatBoost-PhysRes | -0.6923 | 0.9281 | 1.2048 | 26.7003 | 794 |
| rung2_site_loso | measured_only_2673 | small_strain_measured_lt_1e-3 | CatBoost-PhysRes | -0.5541 | 0.8947 | 1.1694 | 28.4539 | 608 |
| rung2_site_loso | measured_only_2673 | backfilled_190_only | CatBoost-PhysRes | -0.1960 | 1.0405 | 1.3147 | 21.5789 | 190 |
| rung2_site_loso | measured_only_2673 | all_points_incl_backfill | ExtraTrees-PhysRes | 0.8500 | 0.9310 | 1.4625 | 55.5362 | 2863 |
| rung2_site_loso | measured_only_2673 | measured_only | ExtraTrees-PhysRes | 0.8496 | 0.9480 | 1.4949 | 56.6031 | 2673 |
| rung2_site_loso | measured_only_2673 | small_strain_all_lt_1e-3 | ExtraTrees-PhysRes | 0.1576 | 0.6455 | 0.8500 | 44.2065 | 794 |
| rung2_site_loso | measured_only_2673 | small_strain_measured_lt_1e-3 | ExtraTrees-PhysRes | 0.1861 | 0.6361 | 0.8462 | 45.3947 | 608 |
| rung2_site_loso | measured_only_2673 | backfilled_190_only | ExtraTrees-PhysRes | 0.4515 | 0.6916 | 0.8903 | 40.5263 | 190 |
| rung2_site_loso | measured_only_2673 | all_points_incl_backfill | LightGBM-PhysRes | 0.7995 | 1.1545 | 1.6908 | 44.9528 | 2863 |
| rung2_site_loso | measured_only_2673 | measured_only | LightGBM-PhysRes | 0.8030 | 1.1616 | 1.7108 | 46.2028 | 2673 |
| rung2_site_loso | measured_only_2673 | small_strain_all_lt_1e-3 | LightGBM-PhysRes | -0.8283 | 0.9706 | 1.2522 | 27.4559 | 794 |
| rung2_site_loso | measured_only_2673 | small_strain_measured_lt_1e-3 | LightGBM-PhysRes | -0.6683 | 0.9459 | 1.2116 | 27.6316 | 608 |
| rung2_site_loso | measured_only_2673 | backfilled_190_only | LightGBM-PhysRes | -0.3127 | 1.0557 | 1.3773 | 27.3684 | 190 |
| rung2_site_loso | measured_only_2673 | all_points_incl_backfill | Physics-Constrained Ensemble | 0.8345 | 1.0076 | 1.5361 | 51.4146 | 2863 |
| rung2_site_loso | measured_only_2673 | measured_only | Physics-Constrained Ensemble | 0.8357 | 1.0188 | 1.5622 | 52.5627 | 2673 |
| rung2_site_loso | measured_only_2673 | small_strain_all_lt_1e-3 | Physics-Constrained Ensemble | -0.2128 | 0.7701 | 1.0199 | 38.5390 | 794 |
| rung2_site_loso | measured_only_2673 | small_strain_measured_lt_1e-3 | Physics-Constrained Ensemble | -0.1256 | 0.7483 | 0.9952 | 39.6382 | 608 |
| rung2_site_loso | measured_only_2673 | backfilled_190_only | Physics-Constrained Ensemble | 0.1532 | 0.8507 | 1.1062 | 35.2632 | 190 |

## 10. Key Empirical Takeaways

- **G_Gmax Reversal:** Rung 0 winner is `GPR` ($R^2=0.9980$), whereas Rung 2 (55-site LOSO) winner is `ExtraTrees` ($R^2=0.9745$). Rung 3 OOD winners: high-stress `ExtraTrees` ($R^2=0.9766$), high-PI `ExtraTrees` ($R^2=0.9704$). Max LOSO monotonicity violation rate: `16.82%` (Black-Box) vs. `0.00%` (Physics-Residual).
- **Damping_Ratio_pct Reversal:** Rung 0 winner is `ExtraTrees-PhysRes` ($R^2=0.9695$), whereas Rung 2 (55-site LOSO) winner is `ExtraTrees` ($R^2=0.8576$). Rung 3 OOD winners: high-stress `XGBoost-PhysRes` ($R^2=0.7795$), high-PI `CatBoost` ($R^2=0.8599$). Max LOSO monotonicity violation rate: `15.34%` (Black-Box) vs. `0.00%` (Physics-Residual).
- **Cross-Database Genealogy:** Detected `0` Facciorusso×Ciancimino, `11` Facciorusso×Gaudiosi, and `41` Ciancimino×Gaudiosi curve duplicates.
- **Empirical Field vs. Lab $G_0$ ($N=55$):** Mean $G_{0,\mathrm{lab}}/G_{0,\mathrm{field}}=0.359$ (median `0.291`, IQR `0.286`); lab underestimates field $G_0$ in `96.4%` of paired tests (mean underestimation `64.1%`).
- **Experiment B1 (Almarzooqi Audit on $G$):** GPR achieves $R^2=0.9993$ (MAE `0.63` MPa) under 10-fold random CV with `[L2]` post-test thresholds, collapsing to $R^2=0.7243$ (MAE `17.76` MPa) under site-disjoint LOSO with pre-test inputs only.
- **Experiment B2 (Lab $G/G_{\max} \to D$ Leakage):** CatBoost $R^2$ drops from `0.9609` (MAE `0.458%`) under leaked Rung 0 + lab $G/G_{\max}$ to `0.8500` (MAE `0.968%`) under clean Rung 2 LOSO.
- **Experiment C (Backfilled Damping Artifact):** In the small-strain regime ($\gamma < 10^{-3}\%$) under 55-site LOSO, CatBoost evaluated with the `190` plateau-backfilled points reports $R^2=0.0965$ (MAE `0.672%`) vs. $R^2=0.1484$ (MAE `0.654%`) on strictly measured small-strain points.
