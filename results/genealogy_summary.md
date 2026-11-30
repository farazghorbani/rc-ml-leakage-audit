# Cross-Database Genealogy & Empirical $G_0$ Audit Summary

## 1. Archive Harmonization Inventory

- **Facciorusso (2020/2021):** `2,863` rows across `164` specimens and `55` geological sites (`2,673` measured $D$ points vs. `190` backfilled small-strain points).
- **Ciancimino et al. (2023):** `2,642` points across `252` specimens (`110` PoliTO RC + `142` UniRoma1 CDSDSS); `231` fine-grained (`PI > 0`, excluding SM/SC sands).
- **Gaudiosi et al. (2023):** `7,658` raw points across `485` curves (`485/485` matched: `460` exact stem + `25` normalized/disambiguated); `325` fine-grained USCS (`CL, CH, ML, MH, CL-ML`).

## 2. Pairwise Duplicate & Overlap Counts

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

## 3. Deduplicated External Evaluation Counts

- **Ciancimino deduplicated vs. Facciorusso:** `252/252` curves (`231` fine-grained).
- **Gaudiosi deduplicated vs. Facciorusso only:** `474/485` curves.
- **Gaudiosi deduplicated vs. both Facciorusso & Ciancimino:** `433/485` curves (`283/325` fine-grained USCS curves).

## 4. Empirical Field vs. Lab $G_0$ Audit (Ciancimino, $N=55$)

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
