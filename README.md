# `rc-ml-leakage-audit`

Standalone, empirical research repository auditing **five-layer data leakage, model-selection reversal, physical consistency, conformal uncertainty calibration, and cross-database genealogy** in machine learning for Resonant Column / Cyclic Torsional Shear (RC/CTS) dynamic soil properties ($G/G_{\max}$ and $D$).

- **100% Empirical Laboratory Data:** Evaluated exclusively on three harmonized Italian RC/CTS databases (`901` raw curves total), with zero synthetic 1D site response data and zero external repository dependencies.
- **Deterministic Reproducibility:** `RANDOM_SEED = 42` across all splits, models, bootstraps, and baselines; SHA-256 checksums recorded in [`results/raw_data_hashes.csv`](results/raw_data_hashes.csv) (raw archives live locally under `data/` and are documented in [`data/README.md`](data/README.md)).

---

## Five-Layer Empirical Audit Pipeline

| Layer | Phenomenon Audited | Key Experiments & Verified Findings |
| --- | --- | --- |
| **L1 — Split, Selection & Preprocessing** | Curve-point splitting (`R0 -> R1 -> R2 -> R3`), `24`-candidate `[L1.1]` selection hacking, `[L1.2]` global scaling/imputation | **Model-Selection Reversal (`Exp A`, `Exp F`, `Exp G1`):** Across `11` ML models on Facciorusso (`164` curves, `55` sites), `GPR` ranks #1 at leaked `R0` ($G/G_{\max}$ $R^2=0.998$) yet drops to #11 at `55-Site LOSO` (`R2`: $0.945$ $G/G_{\max}$, $0.766$ $D$, $p_{\mathrm{Holm}} \le 5.9\times 10^{-5}$ vs. tree peers; Spearman R0–R2 $\rho=-0.327$). Deep `MLP` mirrors this collapse (`R0` $D=0.936 \rightarrow$ `R2` $0.771$). `[L1.1]` `Fold-Hacking` inflates `MLP` $G/G_{\max}$ by $+0.0517$ vs. `5x3` nested site-CV (`Exp G2`), while `[L1.2]` global `MinMaxScaler`/`StandardScaler`/imputation distorts OOD `R3` $D$ by up to $\pm 3.5$ $R^2$ (`Exp G3`). Multi-seed learning curves (`Exp I`, `K=5..45`) confirm `PhysRes-TotalIso` advantage in low-site regimes. |
| **L2 — Feature Proxy & Target Artifacts** | Post-test thresholds (`gl, gv`), lab $G/G_{\max} \to D$, & plateau backfill | **Proxy Hijacking (`Exps B1, B2, C, H1`):** Adding $(\gamma_l, \gamma_v)$ masks `GPR` collapse on $G$ ($R^2=0.9993$ under combined `[L1+L2]` vs. $0.7243$ clean LOSO). Supplying lab $G/G_{\max}$ to predict $D$ hijacks **49.7%** (`#1` rank) of `CatBoost` TreeSHAP (`Exp H1`). Isolating `190` backfilled small-strain $D$ points leaves `2,673` measured $D$ targets (`Exp C`). |
| **L3 — Physics Regularization & Sweeps** | Monotonicity sign trap & confining-stress inversions | **`PhysRes-TotalIso` (`Exps A2, H2`):** Constraining tree residuals monotonically (`PhysRes-MonoResid`) hurts Damping LOSO because Darendeli residuals change sign across strain. Unconstrained residual learning + specimen-wise total-curve isotonic projection (`PhysRes-TotalIso`) achieves `0.00%` curve violations, recovers Damping (`CatBoost` $0.8117 \to 0.8532$, $p_{\mathrm{Holm}}=2.57\times 10^{-6}$) with zero MAE cost vs. Direct Black-Box ($p_{\mathrm{Holm}}=1.0$), and cuts $25\text{–}600\text{ kPa}$ stress inversions relative to `GPR` (`44.3% -> 18.6%`). |
| **L4 — Uncertainty Calibration** | Pooled-OOF optimism & heteroscedastic conformal transfer | **Site-Disjoint CQR (`Exp D`, `25` folds + Frozen `PoliTO RC`):** `Site-Disjoint Scaled CQR` sharpens `<1e-3%` $G/G_{\max}$ bands **3.5x** (`0.0301` vs. Fixed `0.1054`) and dominates frozen `PoliTO RC` UQ transfer (`95%` $D$ Winkler $p_{\mathrm{Holm}}=1.46\times 10^{-7}$), while `Additive CQR` stabilizes heavy-tailed internal 95% Damping (`PICP=0.943`, `MPIW=6.108%`). |
| **L5 — Cross-DB Genealogy & $G_0$ Gap** | Overlapping archives, apparatus shift & disturbance | **Zero-Overlap Validation (`Exps E, G0`):** Exact/near-exact curve matching finds `52` duplicates shared with `Gaudiosi (2023)` (`11 Fac + 41 Cian`, `0 Fac x Cian`). Under 395-curve pooled training, `XGBoost` inflates on `42` FG duplicates ($G/G_{\max}$ $R^2=0.9871$, $\Delta=+0.0685$) vs. `275` deduplicated clean FG curves (`0.9186`). Clean `Ciancimino` generalizes cleanly (`PoliTO RC`, `CDSDSS`, `FVD/HPB/RF`), while `55` paired $G_0$ specimens expose $G_{0,\mathrm{lab}}/G_{0,\mathrm{field}} = 0.359$ (`96.4%` lab < field). |

---

## Repository Structure

```text
rc-ml-leakage-audit/
├── pyproject.toml                       # Package dependencies and pytest config
├── data/
│   └── README.md                        # Raw archive sources, placement paths, & SHA-256 checksums
├── src/rc_audit/
│   ├── config.py                        # RANDOM_SEED=42, raw paths, SHA-256 helpers
│   ├── data_loaders.py                  # Facciorusso, Ciancimino, & Gaudiosi parsers
│   ├── physics.py                       # Darendeli (2001), Zhang (2005), Ishibashi-Zhang (1993), isotonic projection
│   ├── genealogy.py                     # 3-database duplicate detection & paired G0 field-vs-lab audit
│   ├── metrics.py                       # R2, MAE, RMSE, a20, curve R2, monotonicity violation metrics
│   ├── models.py                        # Direct Black-Box, PhysRes-MonoResid, & PhysRes-TotalIso wrappers
│   ├── leakage_ladder.py                # Experiments A, A2, B1, B2, C (with OOF export)
│   ├── uq.py                            # Experiment D (3-way site-disjoint conformal, Additive & Scaled CQR)
│   ├── external_eval.py                 # Experiment E (Ciancimino R3-LAB, PoliTO UQ, Gaudiosi 395-curve genealogy)
│   ├── stats_audit.py                   # Experiment F (2,000 site/specimen cluster bootstrap & Holm-Wilcoxon)
│   ├── ann_and_l1_audit.py              # Experiments G1–G3 (MLP ladder, 24-cand [L1.1] vs 5x3 nested CV, [L1.2])
│   ├── interpretability_and_physics_audit.py  # Experiments H1–H2 (TreeSHAP hijacking & stress/PI sweeps)
│   ├── learning_curve_audit.py          # Experiment I (10-seed site-count learning curves, K=5..45)
│   ├── plotting.py & phase3_plotting.py # 600 DPI PNG + vector PDF figures (fig1–fig7)
│   └── manuscript_builder.py & report_sheets.py  # Auto-generated LaTeX tables & RC-ML Model Info Sheet
├── scripts/
│   ├── run_phase1_audit.py              # Runs Phases 1 data checks, genealogy, G0, & Exps A/B1/B2/C
│   ├── run_phase2_audit.py              # Runs Exps A2, D, E & renders fig1–fig5
│   └── run_phase3_audit.py              # Runs Exps F–I, renders fig6–fig7, tables, & Model Info Sheet
├── tests/                               # 26 deterministic unit & invariant tests (all 7 modules)
├── results/
│   ├── phase1_audit_report.md, phase2_audit_report.md, phase3_reviewer_proofing_report.md
│   ├── *.csv, oof_predictions/*.csv     # Verified Phase 1–2 CSV tables & OOF arrays
│   ├── phase3/*.csv                     # Phase 3 CSV tables (Exps F–I)
│   └── figures/fig1..fig7.{png,pdf}     # Publication figures (up to 600 DPI PNG + PDF)
└── manuscript/
    ├── tables/table1..table4.tex        # Elsevier booktabs LaTeX tables (plus tables_latex.tex)
    ├── rc_ml_model_info_sheet.{md,tex}  # 21-question Kapoor, Bhatti R0–R5 & Bozorgzadeh 3-phase checklists
    ├── figure_captions.md               # Verified captions (fig1–fig7)
    └── results_and_audit_protocol.md    # Ready-to-adapt Results & 5-layer audit checklist
```

---

## Reproducing Phases 1–3 (`random_seed = 42`)

1. **Install dependencies (editable install with dev/test tools):**
   ```bash
   pip install -e .[dev]
   ```
2. **Stage raw archives & verify SHA-256 digests:** Follow [`data/README.md`](data/README.md).
3. **Run the unit & invariant test suite (`26` tests across all Phase 1–3 modules):**
   ```bash
   pytest -v
   ```
   *(All `26` tests passed in the verified release suite.)*
4. **Reproduce all empirical audits end-to-end (`random_seed = 42`):**
   ```bash
   # Phase 1: Raw SHA-256 hashes, 3-database genealogy, G0 gap, & Experiments A/B1/B2/C
   python scripts/run_phase1_audit.py

   # Phase 2: Experiment A2 (PhysRes-TotalIso), Exp D (CQR UQ), Exp E (External/Genealogy), & fig1–fig5
   python scripts/run_phase2_audit.py

   # Phase 3: Experiments F–I (Bootstrap/Wilcoxon, MLP/[L1.1]/[L1.2], SHAP/Sweeps, Learning Curves), fig6–fig7, & manuscript/
   python scripts/run_phase3_audit.py
   ```
   *(Use `python scripts/run_phase3_audit.py --skip-existing --steps figs,manuscript,report` to regenerate figures, LaTeX tables, Model Info Sheet, and proofing reports directly from cached CSVs.)*
