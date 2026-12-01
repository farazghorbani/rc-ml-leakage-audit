[Out of the 20 uploaded PDF files, **18 are standalone papers/preprints** and **2 are internal summary/matrix documents** (`geotechnics_shapley_summary.pdf` is a Persian analytical summary of Borderon et al., 2025 in *Geotechnics*, and `Structured_Literature_Synthesis_Report__19_Papers_.pdf` is a 19-paper review matrix that also covers two studies whose full-text PDFs were not attached: Gatto et al., 2024 and Borderon et al., 2026b). Below is the exact extraction and critique of all 18 standalone documents strictly based on their source files (without guessing missing metadata).

---

## Group I: Machine Learning Models for Predicting Dynamic Soil Properties (G, G/G_max, and D)

### 1. Lendo-Siwicka et al. (2023) — `applsci-13-06224.pdf`
* **Authors & Year:** Marzena Lendo-Siwicka, Karina Zabłocka, Emil Soból, Anna Markiewicz, Grzegorz Wrzesiński (2023)
  ```bibtex
  @article{LendoSiwicka2023,
    author  = {Lendo-Siwicka, Marzena and Zab{\l}ocka, Karina and Sob{\'o}l, Emil and Markiewicz, Anna and Wrzesi{\'n}ski, Grzegorz},
    title   = {Application of an Artificial Neural Network (ANN) Model to Determine the Value of the Damping Ratio (D) of Clay Soils},
    journal = {Applied Sciences},
    year    = {2023},
    volume  = {13},
    number  = {10},
    pages   = {6224},
    doi     = {10.3390/app13106224}
  }
  ```
* **Method & Model:** Deep feed-forward artificial neural network (DFF ANN) with architecture `7-95-80-1`, `ReLU` activation, `Adam` optimizer (`lr = 0.0001`, `batch_size = 10`, `epochs = 1000`, `dropout = 0`), tuned via `GridSearchCV` in Python/Keras/TensorFlow to predict the damping ratio `D` of Warsaw clay soils. Inputs: 7 features (`γ`, `G/G_max`, `LL`, `p'`, `Si`, `PL`, `Cl`) from 1,227 rows derived from 15 undisturbed specimens (3 sites) tested in a GDS Resonant Column (free-vibration decay, average of 10 repetitions). Z-score standardization was fitted on the training set; reported test performance: `R² = 0.976`, `MAE = 0.1854%`, `MSE = 0.1704`.
* **Weaknesses (Especially Data Splitting & Data Leakage):**
  * **Non-independence leakage & row-level random splitting (`[L3.2]` / Pseudoreplication):** All 1,227 rows originate from only 15 specimens across 3 sites, yet the 80/20 split (plus 20% of training for validation) was performed pseudorandomly at the row level. Strain points from the exact same specimen/curve appear in both training and test sets, meaning the model performs intra-curve interpolation rather than generalizing to unseen specimens or sites.
  * **Illegitimate target-proximal input feature (`[L2]`):** `G/G_max`—itself a direct output of the Resonant Column test with a Pearson correlation of `-0.88` with `D`—is used as an input predictor, directly contradicting the stated goal of eliminating costly RC testing.
  * **Other limitations:** Very small number of independent specimens (15 samples from one city), ambiguity over whether boxplot outlier removal occurred before or after splitting, no physical monotonicity constraints, and no uncertainty quantification (UQ).

### 2. Borderon, Régnier & Dufour (Extended Abstract, No Printed Year) — `borderon.pdf`
* **Authors & Year:** Julien Borderon, Julie Régnier, Nathalie Dufour (year, venue, and DOI are not printed in the PDF itself; cataloged as MLSIM 2026 in the synthesis matrix).
  ```bibtex
  @misc{Borderon_MLSIM_Abstract,
    author = {Borderon, Julien and R{\'e}gnier, Julie and Dufour, Nathalie},
    title  = {Prediction of Shear Modulus for Clayey Soils Using Ensemble Machine Learning Method},
    note   = {1-page extended abstract; publication year, venue, and DOI are not printed in the source PDF (cataloged as MLSIM 2026 in the synthesis matrix)}
  }
  ```
* **Method & Model:** `XGBoostRegressor` combined with Shapley values to assess the contribution of three Italian databases (Ciancimino, Facciorusso, and Gaudiosi) for predicting full shear modulus reduction curves (`G/G_max`) of clayey soils. Using only Ciancimino and Facciorusso (Shapley value `0.32` each vs. `0.30` for Gaudiosi) achieved `R² = 0.96`, identifying liquid limit (`LL`) and confining pressure (`σ'`) as more critical than plasticity index (`PI`).
* **Weaknesses (Especially Data Splitting & Data Leakage):**
  * **Incomplete methodological reporting:** As a 1-page extended abstract, it provides no details on train/test splitting, test-level or site-level grouping, preprocessing chronology, hyperparameter tuning, or overlap checking across the three Italian databases.
  * **Limited scope:** Damping ratio (`D`) and uncertainty quantification are not addressed.

### 3. Borderon, Dufour & Régnier (2025 — ISGSR Conference Paper) — `P100.pdf`
* **Authors & Year:** Julien Borderon, Nathalie Dufour, Julie Régnier (2025)
  ```bibtex
  @inproceedings{Borderon2025_P100,
    author    = {Borderon, Julien and Dufour, Nathalie and R{\'e}gnier, Julie},
    title     = {Exploring Database Quality Through Shapley Values},
    booktitle = {Proceedings of the 9th International Symposium on Geotechnical Safety and Risk (ISGSR)},
    editor    = {Liu, Zhongqiang and Dai, Jian and Robinson, Kate},
    publisher = {Research Publishing},
    address   = {Singapore},
    year      = {2025},
    pages     = {396--400},
    doi       = {10.3850/GRF-25280825_isgsr-085-P100-cd}
  }
  ```
* **Method & Model:** Cooperative game-theoretic Shapley values (payoff = test `R²`) applied to `XGBoostRegressor` to valuate three Italian fine-grained soil databases (Ciancimino: 187 tests, Facciorusso: 170 tests, Gaudiosi: 180 tests; 6,635 cleaned rows total) using 8 input features (`w` and `e_0` missing in Gaudiosi) to predict `G/G_max` and `D`. Cleaning included USCS filtering, deduplication, missing-value removal, `z-score > 3` outlier removal, dropping tests with `< 6` points, and removing tests with consecutive `G/G_max` rises `> 0.075`.
* **Weaknesses (Especially Data Splitting & Data Leakage):**
  * **Preprocessing leakage (`[L1.2]`) & selection bias (`[L3.3]`):** `z-score > 3` outlier removal and dropping noisy/short curves were executed on the entire databases *prior* to holding out the 20% test split.
  * **Unspecified splitting unit (`[L3.2]`):** States that 20% of each database formed a constant test set, but does not specify whether splitting occurred at the row, test/specimen, or site level.
  * **Unaudited cross-database overlap (`[L1.4]` / `[L3.2]`):** The text explicitly notes that Ciancimino includes UNIFI laboratory data (the same laboratory as Facciorusso) and Gaudiosi compiles Italian microzonation studies (which overlap with Ciancimino's sources), yet no deduplication of shared specimens or sites across databases is reported.
  * **Numerical inconsistency & metric limitations:** The row breakdown on page 398 (`2886 + 2321 + 1628 = 6835`) does not match the stated total of `6,635` (the journal version lists `2,686` for Facciorusso). Only `R²` is reported, with no absolute error metrics or UQ.

### 4. Borderon, Dufour & Régnier (2025 — *Geotechnics* Journal Paper) — `Exploring Database Quality...pdf` (and Persian summary `geotechnics_shapley_summary.pdf`)
* **Authors & Year:** Julien Borderon, Nathalie Dufour, Julie Régnier (2025)
  ```bibtex
  @article{Borderon2025_Geotechnics,
    author  = {Borderon, Julien and Dufour, Nathalie and R{\'e}gnier, Julie},
    title   = {Exploring Database Quality Through Shapley Values: Application to Dynamic Soil Parameters Databases},
    journal = {Geotechnics},
    year    = {2025},
    volume  = {5},
    number  = {3},
    pages   = {61},
    doi     = {10.3390/geotechnics5030061}
  }
  ```
* **Method & Model:** Full journal expansion of P100. `GridSearchCV`-tuned `XGBoostRegressor` trained across all 7 database coalitions (Facciorusso: 2,686 rows; Ciancimino: 1,628 rows; Gaudiosi: 2,321 rows after cleaning) across 4 scenarios (with/without `e_0, w` and before/after extensive cleaning), plus a Gaussian target noise test (`σ_noise = 0.1` on `G/G_max`). Best test `R²` in Table A1: `0.958` for `G/G_max` (Ciancimino + Facciorusso) and `0.779` for `D` (all three databases).
* **Weaknesses (Especially Data Splitting & Data Leakage):**
  * **Illegitimate input feature for damping (`[L2]`):** Section 5 explicitly includes laboratory-measured `G/G_max` as an input predictor when predicting `D`.
  * **Preprocessing leakage (`[L1.2]`) & pre-split filtering (`[L3.3]`):** Same as P100—`z-score > 3` filtering, `< 6` point removal, and `> 0.075` non-monotonic jump removal are applied globally before creating the 20% test split.
  * **Ambiguous test-split granularity & cross-database overlap (`[L3.2]` / `[L1.4]`):** Does not specify whether the 20% holdout is row-, test-, or site-grouped, and does not audit potential UNIFI or Central Italy campaign overlap across the three databases.
  * **Reporting discrepancy & missing UQ:** Section 5.2 claims a best `R²` of `0.97` for `G/G_max`, whereas Appendix Table A1 reports `0.958`. No MAE/RMSE or prediction intervals are provided, and code is only available "upon request."

### 5. Borderon, Régnier & Dufour (2025 — ISGSR Conference Paper) — `P099.pdf`
* **Authors & Year:** Julien Borderon, Julie Régnier, Nathalie Dufour (2025)
  ```bibtex
  @inproceedings{Borderon2025_P099,
    author    = {Borderon, Julien and R{\'e}gnier, Julie and Dufour, Nathalie},
    title     = {Prediction of Shear Modulus Reduction and Damping Curves for Clayey Soils Using Machine Learning},
    booktitle = {Proceedings of the 9th International Symposium on Geotechnical Safety and Risk (ISGSR)},
    editor    = {Liu, Zhongqiang and Dai, Jian and Robinson, Kate},
    publisher = {Research Publishing},
    address   = {Singapore},
    year      = {2025},
    pages     = {392--395},
    doi       = {10.3850/GRF-25280825_isgsr-084-P099-cd}
  }
  ```
* **Method & Model:** `XGBRegressor` (tuned via 3-fold CV) trained on cleaned Facciorusso (`2,886` rows) + Ciancimino (`1,628` rows) totaling `4,514` rows with 9 inputs (`Z`, `σ'`, `ρ`, `PI`, `LL`, `w`, `e_0`, `γ`, and USCS class) to predict complete `G/G_max` curves (`R² = 0.97` both row-by-row and test-averaged), paired with SHAP attribution.
* **Weaknesses (Especially Data Splitting & Data Leakage):**
  * **Omission of damping despite the title:** Although "Damping Curves" appears in the title, damping curves are completely excluded from the modeling.
  * **Insufficient split documentation & lack of site-level separation (`[L3.2]`):** While correctly criticizing row-level splitting in prior studies (Wu and Huang), the methodology omits the exact train/test split ratio and does not verify site-level separation (important given multi-specimen sites and shared UNIFI provenance between Facciorusso and Ciancimino).
  * **Inherited preprocessing leakage (`[L1.2]`):** Data cleaning (`z-score > 3`, curve filtering) is inherited directly from the companion paper (P100) prior to splitting.
  * **Other limitations:** Restricted to Italian clays (no external validation), low curve resolution (some retained tests have only 6–7 points), no monotonicity constraints, no UQ, and swapped captions/references between Figures 2 and 3.

### 6. Charles, Gourvenec & Vardy (2023) — `Recovering_shear_stiffness_degradation_curves_from.pdf`
* **Authors & Year:** Jared A. Charles, Susan Gourvenec, Mark E. Vardy (2023)
  ```bibtex
  @article{Charles2023,
    author  = {Charles, Jared A. and Gourvenec, Susan and Vardy, Mark E.},
    title   = {Recovering shear stiffness degradation curves from classification data with a neural network approach},
    journal = {Acta Geotechnica},
    year    = {2023},
    volume  = {18},
    pages   = {5619--5633},
    doi     = {10.1007/s11440-023-01879-4}
  }
  ```
* **Method & Model:** Single-hidden-layer MLP (`12` `tanh` neurons, linear output, Bayesian regularization backpropagation in MATLAB) trained on 240 granular soil curves (2,861 points from 23 publications in Oztoprak & Bolton, 2013) to recover `G/G_0` from any subset of 8 inputs (`D_50`, `e`, `G_0`, `I_d`, `OCR`, `p'`, `p'/p_a`, `U_c`) plus `γ`. Each configuration was trained 25 times, selecting the lowest-MSE run; accompanied by 1,000-run heatmaps and a free MATLAB GUI app.
* **Weaknesses (Especially Data Splitting & Data Leakage):**
  * **Severe curve-level splitting leakage (`[L3.2]`):** The 70/15/15 split was applied randomly across the 2,861 individual data points without grouping by curve or source publication, leaking adjacent points from the same curve across training, validation, and test sets.
  * **Test-set contamination in model selection and metric reporting (`[L1.1]`):** Page 5623 explicitly states that out of 25 training runs, the lowest-MSE model was selected and *"the MSE values are calculated using both the training and testing subsets."* Thus, the test set directly influenced model selection, and Table 2 metrics are not pure out-of-sample errors.
  * **Physical artifacts & narrow scope:** Unconstrained ANNs produce non-physical undulations and `G/G_0 ≠ 1` at small strains on outlier gravels (`D_50 = 70 mm`, Fig. 4g). Redundant perfectly collinear inputs (`p'` and `p'/p_a`) are both included, damping ratio `D` is omitted, and the dataset covers only granular soils.

### 7. Wu, Wang, Qin & Yang (2023) — `jmse-11-00249-v2.pdf`
* **Authors & Year:** Qi Wu, Zifan Wang, You Qin, Wenbao Yang (2023)
  ```bibtex
  @article{Wu2023,
    author  = {Wu, Qi and Wang, Zifan and Qin, You and Yang, Wenbao},
    title   = {Intelligent Model for Dynamic Shear Modulus and Damping Ratio of Undisturbed Marine Clay Based on Back-Propagation Neural Network},
    journal = {Journal of Marine Science and Engineering},
    year    = {2023},
    volume  = {11},
    number  = {2},
    pages   = {249},
    doi     = {10.3390/jmse11020249}
  }
  ```
* **Method & Model:** Multi-output Back-Propagation Neural Network (`2-n-3` with `n = 3–18`, `tansig` hidden activation, linear output, Bayesian regularization with momentum) trained on GCTS TSH-100 RC tests of 27 undisturbed lean marine clay (CL) specimens from 4 offshore boreholes (17 Bohai Bay, 10 Hangzhou Bay). Uses 2 inputs (`H(σ_m)` and `γ`) to jointly predict `G`, `G/G_max`, and `D` within reported `±8%` relative error.
* **Weaknesses (Especially Data Splitting & Data Leakage):**
  * **Definitive curve- and borehole-level leakage (`[L3.2]`):** Figures 8, 9, 12, and 13 confirm that the ~30% "prediction/test" set contains data points from **all 27 specimens** (`BH1–BH17` and `HZ1–HZ10`). Splitting was performed randomly within curves rather than holding out whole specimens or boreholes.
  * **Probable preprocessing leakage (`[L1.2]`):** Step 2 states *"normalize the data set"* without specifying that scaling parameters were fitted exclusively on the training partition.
  * **Data entry error & zero transferability (`[L3.3]`):** Only 27 specimens from 2 bays are used, and because the model takes only 2 inputs (`H(σ_m)` and `γ`)—omitting `PI`, `e_0`, `OCR`, and `w`—it cannot generalize beyond those two local formations. Furthermore, in Table 2, the water content (`w%`) and plasticity index (`PI`) columns for all 10 Hangzhou Bay specimens (`HZ1–HZ10`) contain identical copied numbers, indicating a clear reporting error. Neither code nor data is publicly shared, and no UQ is provided.

### 8. Bayat, Mousavi, Li, Yin & Feng (2023 — Preprint) — `Prediction_of_Normalized_Shear_Modulus_and_Damping.pdf`
* **Authors & Year:** Meysam Bayat, Zohreh Mousavi, Ai-Guo Li, Zhen-Yu Yin, Wei-Qiang Feng (2023)
  ```bibtex
  @misc{Bayat2023,
    author       = {Bayat, Meysam and Mousavi, Zohreh and Li, Ai-Guo and Yin, Zhen-Yu and Feng, Wei-Qiang},
    title        = {Prediction of Normalized Shear Modulus and Damping Ratio for Granular Soils Over a Wide Strain Range Using Deep Neural Network Modelling},
    year         = {2023},
    howpublished = {Research Square Preprint},
    doi          = {10.21203/rs.3.rs-3439807/v1},
    note         = {Posted October 19, 2023; manuscript submitted to Acta Geotechnica}
  }
  ```
* **Method & Model:** Multi-output 6-layer Deep Feed-Forward Neural Network (`30-20-15-10-5-2`, `ReLU`, `BatchNorm`, `Dropout = 0.2`, `L1/L2 = 0.01`, `Nadam`) in Keras predicting `G/G_max` and `D` simultaneously from 9 inputs (`GC`, `D_50`, `C_u`, `C_c`, `e`, `σ'_m`, `K_c`, `S-P`, `γ`) on 2,844 points from 118 RC/CT curves of reconstituted sand–gravel mixtures. Benchmarked against GP-derived empirical equations, SNN, SVR, and GBR (DFFNN test `R² = 0.9830` for `G/G_max`, `0.9396` for `D`). Z-score normalization was properly fitted on the training set only.
* **Weaknesses (Especially Data Splitting & Data Leakage):**
  * **Row-level splitting without curve grouping (`[L3.2]`):** The 70/10/20 split (1,991 train / 284 val / 569 test) partitioned the 2,844 individual rows rather than the 118 intact curves, leaking neighboring strain points from the same test across splits.
  * **Minor leakage in feature analysis & categorical encoding (`[L1.2]`):** The Pearson correlation matrix (Fig. 12) was computed over the full dataset, and arbitrary numeric codes (`1, 1.1, 1.2`) for specimen preparation (`S-P`) were chosen based on trends observed across the entire test dataset.
  * **Severe input fragility & reporting inconsistency:** Data are strictly reconstituted granular mixtures from a single laboratory (not natural clays). Sensitivity analysis (Fig. 14) shows a `-10%` perturbation in `D_50` collapses combined `R²` from `0.982` to `0.35`. Additionally, page 30 text reports GBR `MAE = 0.0761` for `G/G_max`, contradicting Table 4 (`0.0181`). No UQ or monotonicity enforcement is included.

### 9. Almarzooqi, Arab, Omar & Alotaibi (2025) — `buildings-15-04188-v2 2.pdf`
* **Authors & Year:** Abdalla Almarzooqi, Mohamed G. Arab, Maher Omar, Emran Alotaibi (2025)
  ```bibtex
  @article{Almarzooqi2025,
    author  = {Almarzooqi, Abdalla and Arab, Mohamed G. and Omar, Maher and Alotaibi, Emran},
    title   = {Benchmarking Conventional Machine Learning Models for Dynamic Soil Property Prediction},
    journal = {Buildings},
    year    = {2025},
    volume  = {15},
    number  = {22},
    pages   = {4188},
    doi     = {10.3390/buildings15224188}
  }
  ```
* **Method & Model:** Uniform 10-fold CV benchmark of 6 ML families (linear, single trees, bagged/boosted trees, SVMs, 4 GPR kernels, 5 ANN presets, and kernel regressors) in MATLAB 2024a on 2,738 RC/CTS records from Facciorusso's archive (170 specimens, ~90 Italian sites) using 13 numerical inputs + one-hot USCS classes to predict `G` and `D`. Top performers: Exponential GPR (`R² = 0.9983`) and Bagged Trees (`R² = 0.9827`) for `G`; Bagged Trees (`R² = 0.8565`) and Rational Quadratic GPR (`R² ≈ 0.81`) for `D`.
* **Weaknesses (Especially Data Splitting & Data Leakage):**
  * **Severe leakage from ordinary row-level k-fold CV (`[L3.2]`):** Ordinary 10-fold CV was applied across 2,738 rows belonging to only 170 specimens (~90 sites), placing points from the same curve and specimens from the same site in both training and validation folds (a limitation the authors acknowledge in Section 5.5).
  * **Illegitimate laboratory-derived input features (`[L2]`):** Elastic threshold strain (`γ_l`, defined at `G/G_0 = 0.98`) and volumetric threshold strain (`γ_v`, defined at `Δu/σ'_0 = 1%`) are included as predictors for `G` and `D`, even though both are *measured outputs of the RC/CTS test itself* and unavailable prior to dynamic testing.
  * **Preprocessing & feature-selection leakage (`[L1.2]` / `[L1.3]`):** Missing-value handling, outlier removal, and F-test screening were executed outside the CV loop; despite Section 3 mentioning verification on an "independent dataset," all metrics in Tables 3 and 4 come strictly from internal 10-fold CV without nested CV or external testing.
  * **Internal contradictions & omissions:** The Abstract and Table 4 identify Bagged Trees (`R² = 0.8565`) as best for `D`, yet Section 6 (Conclusions) erroneously states Rational Quadratic GPR (`R² ≈ 0.81`) achieved the highest accuracy for `D`. Figure 2 mislabels `G` as `[GPa]` instead of `MPa`, GPR interval calibration/coverage is never evaluated, and modern GBDTs (XGBoost/LightGBM/CatBoost) and monotonicity constraints are omitted.

### 10. Huang, Wang, Xu & Wang (2023) — `yunhan-huang-prediction-and-variable-importance.pdf`
* **Authors & Year:** Yunhan Huang, Yaning Wang, Zhongze Xu, Peipei Wang (2023)
  ```bibtex
  @article{Huang2023,
    author  = {Huang, Yunhan and Wang, Yaning and Xu, Zhongze and Wang, Peipei},
    title   = {Prediction and variable importance analysis for small-strain stiffness of soil based on ensemble learning with Bayesian optimization},
    journal = {Computers and Geotechnics},
    year    = {2023},
    volume  = {162},
    pages   = {105688},
    doi     = {10.1016/j.compgeo.2023.105688}
  }
  ```
* **Method & Model:** Bayesian-optimized `XGBoost` and `Random Forest` trained on 40 years of UT Austin Stokoe-type RCTS tests (253 uncemented specimens: 1,026 rows from 220 specimens for `G_max`; 4,314 rows from 211 specimens for `G/G_max`; inputs: `σ_0`, `γ`, `e`, `FC`, `w_c`, `C_u`, `D_50`, `PI`, `OCR`). Uses a 70/30 random split + 4-fold CV, followed by post-hoc `R²` regression fitting of XGBoost predictions to power-law/hyperbolic formulas verified on 8 external literature cases (test `R² = 0.980` for `G_max`, `0.994` for `G/G_max`).
* **Weaknesses (Especially Data Splitting & Data Leakage):**
  * **Severe row-level splitting leakage (`[L3.2]`):** The 70/30 random split was applied to 4,314 `G/G_max` points (from 211 specimens) and 1,026 `G_max` points (from 220 specimens), distributing strain/stress steps from the same specimen across training and test sets—inflating `G/G_max` test `R²` to `0.994`.
  * **Direct test-set leakage into hyperparameter tuning (`[L1.1]`):** Figure 6 and Section 4.3 explicitly show a feedback loop from the **Test Set** back to Bayesian Optimization if the test termination criterion is not satisfied. Furthermore, page 7 contains a muddled procedure stating *"in the training progress, the test set of data was randomly divided into four parts using a 4-fold CV method."*
  * **Unmatched model comparison:** Page 8 notes that RF and XGBoost were evaluated on *different* random train/test splits, invalidating direct head-to-head comparison.
  * **Other limitations:** Damping ratio `D` is completely omitted, raw XGBoost outputs show non-physical scatter requiring post-hoc curve fitting, only 5% of data have `OCR > 1`, and neither the database nor code is open-access.

---

## Group II: Dynamic Soil Databases & Experimental Reference Studies

### 11. Facciorusso (2020/2021) — `johann-facciorusso-an-archive-of-data-from-resonant.pdf`
* **Author & Year:** Johann Facciorusso (attached PDF is the 2020 OnlineFirst version; finalized in Volume 37, Issue 1, 2021 as verified by citations in the other uploaded PDFs).
  ```bibtex
  @article{Facciorusso2021,
    author  = {Facciorusso, Johann},
    title   = {An archive of data from resonant column and cyclic torsional shear tests performed on Italian clays},
    journal = {Earthquake Spectra},
    year    = {2021},
    volume  = {37},
    number  = {1},
    pages   = {545--562},
    doi     = {10.1177/8755293020936692}
  }
  ```
* **Method & Model:** Pure open-access laboratory data paper (Zenodo `3600964`, no ML). Compiles 170 undisturbed, saturated (`B > 0.95`), isotropically consolidated fine-grained clay specimens from 90 sites in Central and Northern Italy tested over 20 years on a single Stokoe fixed-free RC/CTS apparatus at the University of Florence (FVD for RC damping; cycles 1, 5, 15, 20, and 25 averaged for CTS).
* **Weaknesses (Data & Leakage Risks for Downstream ML):**
  * **Hierarchical clustering trap (`[L3.2]` risk):** The 170 specimens cluster into 90 sites, with dozens of strain points and often paired RC + CTS curves per specimen; any ML model trained without site- or specimen-level grouping will suffer severe leakage.
  * **Missing features & protocol effects:** `OCR` is missing for 76 of 170 specimens (only 94 records). Systematic frequency differences exist between RC (`10–100 Hz`) and CTS (`~0.1–5 Hz`), and in sequential CTSRC tests, reconsolidation after high-strain CTS can stiffen specimens before RC. Geographically limited to Italy.

### 12. Ciancimino et al. (2023) — `Ciancimino_Database_2023.pdf`
* **Authors & Year:** Andrea Ciancimino, Renato Maria Cosentini, Sebastiano Foti, Giuseppe Lanzo, Alessandro Pagliaroli, Oronzo Pallara (2023) (volume and pages verified from citations in the other uploaded PDFs).
  ```bibtex
  @article{Ciancimino2023,
    author  = {Ciancimino, Andrea and Cosentini, Renato Maria and Foti, Sebastiano and Lanzo, Giuseppe and Pagliaroli, Alessandro and Pallara, Oronzo},
    title   = {The PoliTO--UniRoma1 database of cyclic and dynamic laboratory tests: assessment of empirical predictive models},
    journal = {Bulletin of Earthquake Engineering},
    year    = {2023},
    volume  = {21},
    pages   = {2569--2601},
    doi     = {10.1007/s10518-022-01573-y}
  }
  ```
* **Method & Model:** Open-access database of 252 natural Italian soil tests (110 RC tests at PoliTO; 142 CDSDSS tests at UniRoma1; no ML), paired with a field-vs-lab `G_0` disturbance audit (55 matched samples) and an independent benchmark of 4 empirical MRD models (Vucetic & Dobry 1991, Darendeli 2001, Ciancimino et al. 2020, Wang & Stokoe 2022) on a strictly independent 99-test subset (excluding Ciancimino 2020 calibration tests).
* **Weaknesses (Data & Leakage Risks for Downstream ML):**
  * **Repeated specimens/sites across stress stages (`[L3.2]` risk):** Appendix 1 reveals numerous entries sharing identical coordinates and depths tested under sequential confining pressures (e.g., `126–131_UNIROMA1`, `219–230_UNIROMA1`). Even test-ID-level ML splits will leak site/specimen identity unless grouped by coordinates/site.
  * **Apparatus heterogeneity & disturbance:** Merges isotropic high-frequency RC tests (mixing FVD, HPB capped at `0.1%`, and older resonance-factor damping) with pseudo-oedometric `0.25 Hz` CDSDSS tests (estimating `p'` from `σ'_v` using a fixed `K = 0.5`). Several records lack USCS, depth, or `OCR`, and sampling disturbance causes severe underestimation of `G_0,lab` relative to `G_0,field` in stiffer soils.

### 13. Gaudiosi et al. (2023) — `s41597-023-02412-8.pdf`
* **Authors & Year:** Iolanda Gaudiosi, Gino Romagnoli, Dario Albarello, Carolina Fortunato, Paola Imprescia, Francesco Stigliano, Massimiliano Moscatelli (2023)
  ```bibtex
  @article{Gaudiosi2023,
    author  = {Gaudiosi, Iolanda and Romagnoli, Gino and Albarello, Dario and Fortunato, Carolina and Imprescia, Paola and Stigliano, Francesco and Moscatelli, Massimiliano},
    title   = {Shear modulus reduction and damping ratios curves joined with engineering geological units in Italy},
    journal = {Scientific Data},
    year    = {2023},
    volume  = {10},
    pages   = {625},
    doi     = {10.1038/s41597-023-02412-8}
  }
  ```
* **Method & Model:** FAIR open-access dataset (Zenodo `8134979`, no ML) compiling 485 MRD curves from Italian seismic microzonation (SM) campaigns (6 test types) linked to macroscopic engineering-geological units (`eg-units`). Curves were individually regularized down to `γ = 0.0001%` via Yokota et al. (1981), with Darendeli-form `±σ` bands and double-exponential macro-group laws for depths `≤ 15 m`.
* **Weaknesses (Data & Leakage Risks for Downstream ML):**
  * **Cross-database provenance overlap (`[L1.4]` risk):** Incorporates Central Italy 2016–2017 SM campaigns (previously studied in Ciancimino et al., 2020) and Tuscany VEL records; merging it blindly with Facciorusso or Ciancimino risks duplicate records crossing train/test splits.
  * **Manual outlier deletion & missing core inputs:** Outliers were deleted *manually* before Yokota regularization. Crucial state variables (`e_0`, `w`, `OCR`) are missing from metadata. Laboratory USCS matched map-scale `eg-units` in `< 50%` of cases (`46%` for CL, `12%` for ML), and macro-group equations apply strictly to the top `15 m` while ignoring `G/G_0–D` cross-correlation.

### 14. Banzibaganye & Vrettos (2022) — `s10706-022-02244-0.pdf`
* **Authors & Year:** Gerard Banzibaganye, Christos Vrettos (2022)
  ```bibtex
  @article{Banzibaganye2022,
    author  = {Banzibaganye, Gerard and Vrettos, Christos},
    title   = {Resonant Column Tests on Mixtures of Different Sands with Coarse Tyre Rubber Chips},
    journal = {Geotechnical and Geological Engineering},
    year    = {2022},
    volume  = {40},
    pages   = {5725--5738},
    doi     = {10.1007/s10706-022-02244-0}
  }
  ```
* **Method & Model:** Purely experimental/empirical study (no ML). Large-scale (`100 × 200 mm`) GDS Resonant Column tests (FVD damping) on 3 clean sands mixed with `0–30%` coarse tyre rubber chips (`5–14 mm`) at fixed `I_D = 0.5` and `σ'_0 = 50–400 kPa`, deriving exponential/power-law (`G_max`, `D_min`) and hyperbolic (`G/G_max`) design equations.
* **Weaknesses (Data Splitting & Evaluation):**
  * **In-sample calibration only:** Empirical equations were fitted exclusively to the study's own data with zero train/test splitting or external validation beyond the 3 specific sands and one rubber chip type.
  * **Experimental & data constraints:** All specimens were reconstituted and unsaturated at a single relative density (`I_D = 0.5`), high-stress `S3RM` tests (`20–30%` rubber at `300 kPa`) were cancelled due to magnet-coil contact, and raw data are not publicly archived.

---

## Group III: Systematic Reviews, Data Leakage & Evaluation Frameworks

### 15. Kapoor & Narayanan (2023) — `main.pdf`
* **Authors & Year:** Sayash Kapoor, Arvind Narayanan (2023)
  ```bibtex
  @article{Kapoor2023,
    author  = {Kapoor, Sayash and Narayanan, Arvind},
    title   = {Leakage and the reproducibility crisis in machine-learning-based science},
    journal = {Patterns},
    year    = {2023},
    volume  = {4},
    number  = {9},
    pages   = {100804},
    doi     = {10.1016/j.patter.2023.100804}
  }
  ```
* **Method & Model:** Cross-disciplinary survey of 22 review papers across 17 fields (identifying 294 leakage-affected papers), establishing an 8-type data leakage taxonomy (`[L1.1]`–`[L3.3]`), 21-question Model Info Sheets, and a full code/data reproducibility audit of 12 civil-war prediction papers (showing complex ML loses its claimed edge over classical logistic regression once leakage is fixed).
* **Weaknesses:**
  * **Non-geotechnical case study:** Empirical re-analysis focuses on binary classification in political science rather than continuous nonlinear constitutive curves in soil mechanics.
  * **Survey & checklist limits (self-acknowledged):** The 22-paper survey is a lower bound rather than an exhaustive meta-review (most prior reviews inspected text rather than code), and Model Info Sheets cannot be verified without open code/data or ML-literate reviewers—false claims in info sheets can create misplaced confidence.

### 16. Bozorgzadeh & Feng (2024) — `Evaluation structures for machine learning models in geotechnical engineering.pdf`
* **Authors & Year:** Nezam Bozorgzadeh, Yu Feng (2024)
  ```bibtex
  @article{Bozorgzadeh2024,
    author  = {Bozorgzadeh, Nezam and Feng, Yu},
    title   = {Evaluation structures for machine learning models in geotechnical engineering},
    journal = {Georisk: Assessment and Management of Risk for Engineered Systems and Geohazards},
    year    = {2024},
    volume  = {18},
    number  = {1},
    pages   = {52--59},
    doi     = {10.1080/17499518.2024.2313485}
  }
  ```
* **Method & Model:** Methodological critique advocating a `Problem → Data → Algorithm` hierarchy, FAIR data governance, a 4-phase clinical-trial-inspired evaluation structure (Phase 1: digital benchmarks; Phase 2: expert comparison & shadow projects; Phase 3: randomized field trials; Phase 4: observational monitoring), and mandatory uncertainty communication (e.g., traffic-light confidence flags).
* **Weaknesses:**
  * **Purely conceptual:** Performs no quantitative audit of published geotechnical ML papers (deliberately avoiding citing specific flawed works) and supplies no code, benchmark dataset, or executable scoring protocol.
  * **Impracticality of Phase 3:** The authors acknowledge that randomized field trials (Phase 3) are virtually impossible in geotechnical practice, and leave quality-weighted ML training as an unresolved future topic.

### 17. Ghorbanzadeh, Jahed Armaghani, Salimi & Payan (2026) — `Predictive models for dynamic properties...pdf`
* **Authors & Year:** Samira Ghorbanzadeh, Danial Jahed Armaghani, Mahdi Salimi, Meghdad Payan (2026)
  ```bibtex
  @article{Ghorbanzadeh2026,
    author  = {Ghorbanzadeh, Samira and Jahed Armaghani, Danial and Salimi, Mahdi and Payan, Meghdad},
    title   = {Predictive models for dynamic properties of soils using machine learning approaches: A comprehensive review},
    journal = {Engineering Applications of Artificial Intelligence},
    year    = {2026},
    volume  = {163},
    pages   = {113014},
    doi     = {10.1016/j.engappai.2025.113014}
  }
  ```
* **Method & Model:** Comprehensive review of >50 ISI-indexed ML studies predicting soil `G` and `D` up to 2025 across 6 algorithm families, comparing ML against empirical formulas (`R²`, `MAE`, `RMSE`, indicative `NRMSE = sqrt(1 - R²)`), tallying predictor frequencies, and offering dataset-aware workflows and hyperparameter ranges.
* **Weaknesses (Especially Regarding Data Leakage & Evaluation):**
  * **Uncritical acceptance of leaked metrics:** Headline `R²` values (`0.994–0.999`, even `1.00` in Akbulut 2004 on 21 samples; `0.98` in Lendo-Siwicka; `0.994` in Huang) are pooled as evidence of ML superiority without auditing row-level intra-curve splitting (`[L3.2]`), target-proximal inputs (`[L2]`), or test-set tuning leakage (`[L1.1]`).
  * **Conflating nominal rows with independent units:** Tables 1–6 mix row counts (e.g., `1,227` for Lendo-Siwicka, `2,844` for Bayat) alongside specimen counts (e.g., `27` for Wu, `25` for Gatto) under the same `"No. of datasets"` column.
  * **Extraction & typographical errors:** Eq. (1) omits the exponent `²` on `(Q_i - P_i)` in the RMSE formula; Table 1 misattributes inputs `G_s, w, D_r, PI` to Wu et al. (2023) (which only used `H(σ_m)` and `γ`); Charles et al. (2023) is mislabeled as "All types of soil" (it is granular soils only); and Table 7 prints the unit of `C_u` as `[kPa]`.

### 18. Bhatti, Alotaibi, Mukhtiar & Jobli (2026) — `buildings-16-04488-v2.pdf`
* **Authors & Year:** Abdul Qadir Bhatti, Abdulaziz Alotaibi, Umair Mukhtiar, Ahmad Fadzil Jobli (2026)
  ```bibtex
  @article{Bhatti2026,
    author  = {Bhatti, Abdul Qadir and Alotaibi, Abdulaziz and Mukhtiar, Umair and Jobli, Ahmad Fadzil},
    title   = {Machine Learning for Shallow-Foundation Settlement Prediction: A Critical Systematic Review of Evidence, Validation and Engineering Readiness},
    journal = {Buildings},
    year    = {2026},
    volume  = {16},
    number  = {22},
    pages   = {4488},
    doi     = {10.3390/buildings16224488}
  }
  ```
* **Method & Model:** PRISMA-2020/PRISMA-S critical systematic review of 96 primary reports (+ 8 boundary papers) on ML for shallow-foundation settlement (Scopus and WoS through 20 August 2026). Reconstructs dataset genealogy (96 reports occupy only 64 provenance codes; 44 cluster in 12 recurrent families), separates nominal rows from effective independent engineering units, restricts algorithm rankings to 53 matched settings, and introduces the R0–R5 readiness framework and 15-item minimum reporting standard.
* **Weaknesses:**
  * **Domain difference:** Focuses on shallow-foundation settlement rather than directly mapping onto RC/CTS dynamic `G/G_max` and `D` curves.
  * **Protocol constraints (stated in Section 2.6):** Restricted to English records in Scopus and WoS (omitting Compendex and GeoRef); 8 of 108 sought reports (`7.4%`, mostly early/conference papers) were not retrieved; initial screening and extraction were performed by a single reviewer (`U.M.`) and checked during revision by a second (`A.Q.B.`) without blinded dual extraction or inter-rater agreement statistics; and R0–R5 is an author-derived qualitative framework rather than a validated scoring tool.

*(Note on the 2 papers without attached full-text PDFs: `Structured_Literature_Synthesis_Report__19_Papers_.pdf` also summarizes **Gatto et al., 2024** [Soil Dyn. Earthq. Eng. 187, 109009; 70/30 row-level split on 461/381 points from 25 Sicilian specimens, showing sharp error degradation on 3 external Facciorusso curves] and **Borderon et al., 2026b** [MLSIM 2026 slides / accepted in SDEE; XGBoost for `G/G_max` with constant homoscedastic 68% Laplacian residual bounds and external testing on Gaudiosi, excluding `D`]. Because their full PDFs were not attached, exact BibTeX entries were not fabricated.)*

---

## Core Research Gap Across These Papers

Synthesizing all three groups exposes a **fundamental structural disconnect** in the literature:

1. **Stark Contradiction Between Methodological Audit Literature and Applied Soil-Dynamics ML (Data Leakage Epidemic):**
   The methodological papers establish that row-level random splitting on curve-based/clustered data (pseudoreplication / `[L3.2]`), global pre-split preprocessing (`[L1.2]`), target-proximal predictors (`[L2]`), and test-assisted tuning (`[L1.1]`) artificially inflate accuracy toward unity. Yet virtually every applied soil-dynamics ML paper in Group I falls directly into these traps: splitting points from the same laboratory curve across train and test sets (Lendo-Siwicka, Charles, Wu, Bayat, Almarzooqi, Huang), feeding RC test outputs as inputs (`G/G_max` to predict `D` in Lendo-Siwicka and Borderon 2025; `γ_l` and `γ_v` in Almarzooqi 2025), and leaking test-set metrics back into model selection or tuning (Charles 2023; Huang 2023). Even the newest comprehensive review in soil dynamics (Ghorbanzadeh et al., 2026) overlooks these leakage pathways and compares leaked `R²` numbers at face value.

2. **Absence of an Independent-Engineering-Unit Validation Protocol (Site-Disjoint / LOSO) with Cross-Database Overlap Auditing:**
   Real fine-grained dynamic soil archives (Facciorusso, Ciancimino, Gaudiosi) exhibit three-level correlation: strain points along one curve, multiple tests/specimens per site, and shared laboratories/campaigns across Italian archives. None of the reviewed ML studies executes a strictly leakage-free, site-disjoint evaluation (Leave-One-Site-Out or Site-Grouped CV) with strictly in-fold preprocessing to jointly predict full `G/G_max(γ)` and `D(γ)` curves solely from routine index and stress parameters (free of illegitimate RC-derived inputs).

3. **Simultaneous Lack of Physics-Guided Monotonicity and Calibrated, Strain-Dependent Uncertainty Quantification (Especially for Damping Ratio D):**
   Pure black-box models produce non-physical undulations and boundary violations at high strains or outlier soils (Charles 2023; Huang 2023, which had to resort to post-hoc hyperbolic refitting). Simultaneously, despite strong mandates from Bozorgzadeh & Feng (2024) and Bhatti et al. (2026), almost no dynamic soil ML model provides heteroscedastic (strain-dependent), empirically calibrated prediction intervals (reporting PICP and MPIW on unseen sites). This gap is most severe for damping ratio `D`: under clean independent testing, empirical models reach `R² ≈ 0.74–0.76` (Ciancimino 2023), and Borderon (2025) achieves at most `0.779` even while using `G/G_max` as an input—whereas every reported `R² > 0.93` for `D` stems from row-level leakage or illegitimate features.

4. **Geographic/Geological Transferability Gap and Lack of Engineering-Level Validation (R3+):**
   Fine-grained archives are heavily concentrated in Italy (plus small localized datasets in Warsaw and two Chinese bays). As explicitly highlighted by Ghorbanzadeh et al. (2026), no study to date has propagated ML-predicted `G/G_max` and `D` curves into nonlinear 1D or 3D seismic site-response analyses and validated the resulting surface ground motions against recorded earthquakes (Phases 2–3 of Bozorgzadeh & Feng 2024; Levels R3–R4 of Bhatti et al. 2026).]
