"""Experiment H: Exact TreeSHAP leakage distortion (H1) and physical stress/plasticity sweeps (H2)."""

from __future__ import annotations

import pathlib
from typing import Any, Literal

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from scipy.stats import spearmanr

from rc_audit.config import RANDOM_SEED, RESULTS_DIR
from rc_audit.data_loaders import load_facciorusso
from rc_audit.leakage_ladder import generate_rung_splits
from rc_audit.metrics import evaluate_predictions, monotonicity_violation_rate
from rc_audit.models import DEFAULT_PRETEST_FEATURES, build_model, prepare_feature_frame
from rc_audit.physics import darendeli_2001

PHASE3_DIR: pathlib.Path = RESULTS_DIR / "phase3"
TargetType = Literal["g_gmax", "damping"]


def _oof_catboost_shap(
    df: pd.DataFrame,
    target_col: str,
    target_type: TargetType,
    feature_cols: list[str],
    rung: str,
    seed: int,
    residual_mode: bool = False,
) -> tuple[pd.DataFrame, float]:
    """Compute exact out-of-fold CatBoost TreeSHAP contributions across all splits."""
    splits = generate_rung_splits(df, rung=rung, seed=seed)
    X_all = prepare_feature_frame(df, feature_cols)
    y_all = df[target_col].to_numpy(dtype=float)
    sids = df["Specimen_ID"].to_numpy()
    gammas = df["Shear_Strain_pct"].to_numpy(dtype=float)

    if residual_mode:
        g_prior, d_prior = darendeli_2001(
            gamma_pct=df["Shear_Strain_pct"].to_numpy(dtype=float),
            pi_pct=df["PI_pct"].to_numpy(dtype=float),
            sigma0_kpa=df["Confining_Pressure_kPa"].to_numpy(dtype=float),
            ocr=df["OCR"].to_numpy(dtype=float),
        )
        prior_all = g_prior if target_type == "g_gmax" else d_prior
    else:
        prior_all = np.zeros_like(y_all)

    shap_chunks: list[np.ndarray] = []
    X_eval_chunks: list[pd.DataFrame] = []
    pred_chunks: list[np.ndarray] = []
    eval_idx = np.concatenate([te for _, te in splits])

    for f_i, (tr_idx, te_idx) in enumerate(splits):
        cb = CatBoostRegressor(
            iterations=400,
            learning_rate=0.05,
            depth=6,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        )
        y_fit = y_all[tr_idx] - prior_all[tr_idx]
        cb.fit(X_all.iloc[tr_idx], y_fit)
        te_pool = Pool(X_all.iloc[te_idx], feature_names=list(feature_cols))
        sv = np.asarray(cb.get_feature_importance(data=te_pool, type="ShapValues"), dtype=float)
        # Last column is expected value; verify additivity
        raw_hat = np.asarray(cb.predict(X_all.iloc[te_idx]), dtype=float)
        assert np.allclose(sv.sum(axis=1), raw_hat, atol=1e-5)
        shap_chunks.append(sv[:, :-1])
        X_eval_chunks.append(X_all.iloc[te_idx])
        pred_chunks.append(raw_hat + prior_all[te_idx])

    shap_mat = np.vstack(shap_chunks)
    X_eval = pd.concat(X_eval_chunks, axis=0)
    y_pred = np.concatenate(pred_chunks)
    oof_r2 = evaluate_predictions(sids[eval_idx], gammas[eval_idx], y_all[eval_idx], y_pred, target_type)["r2"]

    mean_abs = np.mean(np.abs(shap_mat), axis=0)
    total_abs = float(np.sum(mean_abs))
    rows = []
    for j, feat in enumerate(feature_cols):
        vals = X_eval[feat].to_numpy(dtype=float)
        s_col = shap_mat[:, j]
        corr = float(spearmanr(vals, s_col).statistic) if np.std(vals) > 1e-12 and np.std(s_col) > 1e-12 else 0.0
        rows.append(
            {
                "feature": feat,
                "mean_abs_shap": float(mean_abs[j]),
                "shap_share_pct": float(100.0 * mean_abs[j] / max(total_abs, 1e-12)),
                "signed_spearman_with_feature": corr,
            }
        )
    out = pd.DataFrame(rows)
    out["shap_rank"] = out["mean_abs_shap"].rank(ascending=False, method="min").astype(int)
    return out, float(oof_r2)


def run_experiment_h1_shap_leakage_distortion(
    fac_df: pd.DataFrame | None = None,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> pd.DataFrame:
    """Experiment H1: Audit CatBoost TreeSHAP feature attribution shifts under [L1] and [L2] leakage."""
    fac = fac_df if fac_df is not None else load_facciorusso(include_xlsx_metadata=True)
    sub_b1 = fac[fac["gamma_l_pct"].notna() & fac["gamma_v_pct"].notna()].reset_index(drop=True).copy()
    sub_b1["log10_gamma_l"] = np.log10(np.maximum(sub_b1["gamma_l_pct"].to_numpy(dtype=float), 1e-12))
    sub_b1["log10_gamma_v"] = np.log10(np.maximum(sub_b1["gamma_v_pct"].to_numpy(dtype=float), 1e-12))

    d_meas = fac[fac["D_is_measured"]].reset_index(drop=True)
    b1_feats = list(DEFAULT_PRETEST_FEATURES) + ["log10_gamma_l", "log10_gamma_v"]
    b2_feats = list(DEFAULT_PRETEST_FEATURES) + ["G_Gmax"]

    configs = [
        # G/Gmax regimes
        ("G_Gmax", "g_gmax", "Clean R2 LOSO (Pretest, 164)", fac.reset_index(drop=True), list(DEFAULT_PRETEST_FEATURES), "rung2_site_loso", False),
        ("G_Gmax", "g_gmax", "Leaked R0 Row-Random (Pretest, 164)", fac.reset_index(drop=True), list(DEFAULT_PRETEST_FEATURES), "rung0_row_random", False),
        ("G_Gmax", "g_gmax", "Clean R2 LOSO B1-Subset (Pretest, 132)", sub_b1, list(DEFAULT_PRETEST_FEATURES), "site_loso", False),
        ("G_Gmax", "g_gmax", "Leaked B1 [L2] (+ gl,gv, R0 10-fold, 132)", sub_b1, b1_feats, "row_random_10fold", False),
        ("G_Gmax", "g_gmax", "Clean R2 LOSO PhysRes Residual (Pretest, 164)", fac.reset_index(drop=True), list(DEFAULT_PRETEST_FEATURES), "rung2_site_loso", True),
        # Damping regimes
        ("Damping_Ratio_pct", "damping", "Clean R2 LOSO (Pretest, 164)", d_meas, list(DEFAULT_PRETEST_FEATURES), "rung2_site_loso", False),
        ("Damping_Ratio_pct", "damping", "Leaked R0 Row-Random (Pretest, 164)", d_meas, list(DEFAULT_PRETEST_FEATURES), "rung0_row_random", False),
        ("Damping_Ratio_pct", "damping", "Clean R2 LOSO + [L2] (+ lab G/Gmax)", d_meas, b2_feats, "rung2_site_loso", False),
        ("Damping_Ratio_pct", "damping", "Leaked B2 [L2] (+ lab G/Gmax, R0)", d_meas, b2_feats, "rung0_row_random", False),
        ("Damping_Ratio_pct", "damping", "Clean R2 LOSO PhysRes Residual (Pretest, 164)", d_meas, list(DEFAULT_PRETEST_FEATURES), "rung2_site_loso", True),
    ]

    all_frames: list[pd.DataFrame] = []
    clean_refs: dict[str, pd.DataFrame] = {}

    for target_col, target_type, reg_label, df_sub, fcols, rung, res_mode in configs:
        sh_df, r2_val = _oof_catboost_shap(
            df_sub, target_col, target_type, fcols, rung, seed=seed, residual_mode=res_mode
        )
        sh_df["target"] = target_col
        sh_df["regime"] = reg_label
        sh_df["oof_r2"] = r2_val
        sh_df["n_points"] = len(df_sub)
        sh_df["n_curves"] = int(df_sub["Specimen_ID"].nunique())
        sh_df["model"] = "CatBoost-PhysRes (Residual)" if res_mode else "CatBoost (Direct)"
        if reg_label == "Clean R2 LOSO (Pretest, 164)":
            clean_refs[target_col] = sh_df.set_index("feature")
        all_frames.append(sh_df)

    out_df = pd.concat(all_frames, ignore_index=True)

    # Annotate rank shift vs Clean R2 LOSO (Pretest, 164) across shared 8 pretest features
    out_df["clean_loso_rank"] = np.nan
    out_df["clean_loso_share_pct"] = np.nan
    out_df["rank_shift_vs_clean"] = np.nan
    out_df["pretest_spearman_vs_clean"] = np.nan
    for (t_col, reg), grp in out_df.groupby(["target", "regime"], sort=False):
        ref = clean_refs[t_col]
        shared_f = [f for f in grp["feature"] if f in ref.index]
        for idx, r in grp.iterrows():
            f = r["feature"]
            if f in ref.index:
                c_rk = int(ref.loc[f, "shap_rank"])
                out_df.loc[idx, "clean_loso_rank"] = c_rk
                out_df.loc[idx, "clean_loso_share_pct"] = float(ref.loc[f, "shap_share_pct"])
                out_df.loc[idx, "rank_shift_vs_clean"] = c_rk - int(r["shap_rank"])
        if len(shared_f) >= 3:
            sub_g = grp.set_index("feature").loc[shared_f, "mean_abs_shap"].to_numpy(dtype=float)
            ref_g = ref.loc[shared_f, "mean_abs_shap"].to_numpy(dtype=float)
            rho = float(spearmanr(ref_g, sub_g).statistic)
            out_df.loc[grp.index, "pretest_spearman_vs_clean"] = rho

    if verbose:
        for (t_col, reg), grp in out_df.groupby(["target", "regime"], sort=False):
            top3 = ", ".join(
                f"{r['feature']}({r['shap_share_pct']:.1f}%)"
                for _, r in grp.sort_values("shap_rank").head(3).iterrows()
            )
            rho_v = grp["pretest_spearman_vs_clean"].iloc[0]
            print(f"  [ExpH1:{t_col}] {reg:42s} | rho={rho_v:.3f} | Top3: {top3}", flush=True)
    return out_df


def run_experiment_h2_physical_sweeps(
    fac_df: pd.DataFrame | None = None,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment H2: Interrogate frozen models on synthetic confining-stress & plasticity sweep grids."""
    fac = fac_df if fac_df is not None else load_facciorusso(include_xlsx_metadata=True)
    spec_med = fac.groupby("Specimen_ID").first()
    med_e = float(np.nanmedian(spec_med["Void_Ratio"]))
    med_dens = float(np.nanmedian(spec_med["Density_Mg_m3"]))
    med_wc = float(np.nanmedian(spec_med["Water_Content_pct"]))
    med_ll_offset = float(np.nanmedian(spec_med["LL_pct"] - spec_med["PI_pct"]))

    gammas = np.geomspace(1e-4, 0.5, 30)
    grid_rows: list[dict[str, Any]] = []

    # 1. Confining Stress Sweep: sigma0 in [25..600] kPa at PI in [15, 25, 40]%
    stresses = [25.0, 50.0, 75.0, 100.0, 150.0, 250.0, 400.0, 600.0]
    for pi_val in [15.0, 25.0, 40.0]:
        ll_val = pi_val + med_ll_offset
        for s_val in stresses:
            sid = f"SWEEP_STRESS_PI{int(pi_val)}_S{int(s_val)}"
            for g_val in gammas:
                grid_rows.append(
                    {
                        "sweep_type": "stress_sweep",
                        "Specimen_ID": sid,
                        "Shear_Strain_pct": float(g_val),
                        "PI_pct": pi_val,
                        "LL_pct": ll_val,
                        "Void_Ratio": med_e,
                        "Density_Mg_m3": med_dens,
                        "Water_Content_pct": med_wc,
                        "OCR": 1.0,
                        "Confining_Pressure_kPa": s_val,
                    }
                )

    # 2. Plasticity Sweep: PI in [10..50]% at fixed sigma0 = 150 kPa
    pis = [10.0, 20.0, 30.0, 40.0, 50.0]
    for pi_val in pis:
        ll_val = pi_val + med_ll_offset
        sid = f"SWEEP_PI{int(pi_val)}_S150"
        for g_val in gammas:
            grid_rows.append(
                {
                    "sweep_type": "plasticity_sweep",
                    "Specimen_ID": sid,
                    "Shear_Strain_pct": float(g_val),
                    "PI_pct": pi_val,
                    "LL_pct": ll_val,
                    "Void_Ratio": med_e,
                    "Density_Mg_m3": med_dens,
                    "Water_Content_pct": med_wc,
                    "OCR": 1.0,
                    "Confining_Pressure_kPa": 150.0,
                }
            )

    grid_df = pd.DataFrame(grid_rows)
    models = [
        "Exact Darendeli (2001)",
        "GPR",
        "ExtraTrees",
        "CatBoost",
        "CatBoost-PhysRes-TotalIso",
        "Ensemble-PhysRes-TotalIso",
    ]

    curve_frames: list[pd.DataFrame] = []
    viol_rows: list[dict[str, Any]] = []

    for target_col, target_type, tr_sub in [
        ("G_Gmax", "g_gmax", fac.reset_index(drop=True)),
        ("Damping_Ratio_pct", "damping", fac[fac["D_is_measured"]].reset_index(drop=True)),
    ]:
        y_tr = tr_sub[target_col].to_numpy(dtype=float)
        sids_grid = grid_df["Specimen_ID"].to_numpy()
        gammas_grid = grid_df["Shear_Strain_pct"].to_numpy(dtype=float)

        for m_name in models:
            mod = build_model(m_name, target_type=target_type, feature_cols=DEFAULT_PRETEST_FEATURES, seed=seed)
            mod.fit(tr_sub, y_tr)
            preds = mod.predict(grid_df, specimen_ids=sids_grid, gamma_pct=gammas_grid)

            c_df = grid_df[["sweep_type", "Specimen_ID", "Shear_Strain_pct", "PI_pct", "Confining_Pressure_kPa"]].copy()
            c_df["target"] = target_col
            c_df["model"] = m_name
            c_df["y_pred"] = preds
            curve_frames.append(c_df)

            # Evaluate strain-monotonicity on stress sweep curves
            sw = c_df[c_df["sweep_type"] == "stress_sweep"]
            st_mono = monotonicity_violation_rate(
                sw["Specimen_ID"].to_numpy(),
                sw["Shear_Strain_pct"].to_numpy(dtype=float),
                sw["y_pred"].to_numpy(dtype=float),
                target_type=target_type,
            )

            # Evaluate confining-stress monotonicity at fixed (PI, gamma):
            # Physical law: d(G/Gmax)/d(sigma0) >= 0; d(D)/d(sigma0) <= 0
            tol = 1e-6
            total_s_pairs = 0
            bad_s_pairs = 0
            low_s_pairs = 0
            bad_low_s_pairs = 0
            high_s_pairs = 0
            bad_high_s_pairs = 0
            max_mag_inv = 0.0

            for (pi_v, g_v), grp in sw.groupby(["PI_pct", "Shear_Strain_pct"]):
                gs = grp.sort_values("Confining_Pressure_kPa")
                s_vals = gs["Confining_Pressure_kPa"].to_numpy(dtype=float)
                p_vals = gs["y_pred"].to_numpy(dtype=float)
                diffs = np.diff(p_vals)
                viol = (diffs < -tol) if target_type == "g_gmax" else (diffs > tol)
                inv_mags = np.maximum(-diffs, 0.0) if target_type == "g_gmax" else np.maximum(diffs, 0.0)
                if len(inv_mags):
                    max_mag_inv = max(max_mag_inv, float(np.max(inv_mags)))
                total_s_pairs += len(diffs)
                bad_s_pairs += int(np.sum(viol))
                low_mask = s_vals[1:] <= 100.0
                high_mask = ~low_mask
                low_s_pairs += int(np.sum(low_mask))
                bad_low_s_pairs += int(np.sum(viol & low_mask))
                high_s_pairs += int(np.sum(high_mask))
                bad_high_s_pairs += int(np.sum(viol & high_mask))

            # Plasticity sweep Vucetic-Dobry check: d(G/Gmax)/d(PI) >= 0
            ps = c_df[c_df["sweep_type"] == "plasticity_sweep"]
            pi_pairs = 0
            bad_pi_pairs = 0
            for _, grp in ps.groupby("Shear_Strain_pct"):
                gp = grp.sort_values("PI_pct")
                diffs = np.diff(gp["y_pred"].to_numpy(dtype=float))
                if target_type == "g_gmax":
                    bad_pi_pairs += int(np.sum(diffs < -tol))
                else:
                    # Above gamma >= 0.03%, higher PI physically lowers cyclic damping
                    if float(grp["Shear_Strain_pct"].iloc[0]) >= 0.03:
                        bad_pi_pairs += int(np.sum(diffs > tol))
                if target_type == "g_gmax" or float(grp["Shear_Strain_pct"].iloc[0]) >= 0.03:
                    pi_pairs += len(diffs)

            viol_rows.append(
                {
                    "target": target_col,
                    "model": m_name,
                    "stress_pair_violation_pct": 100.0 * bad_s_pairs / max(total_s_pairs, 1),
                    "low_stress_le100_violation_pct": 100.0 * bad_low_s_pairs / max(low_s_pairs, 1),
                    "high_stress_gt100_violation_pct": 100.0 * bad_high_s_pairs / max(high_s_pairs, 1),
                    "max_stress_inversion_magnitude": max_mag_inv,
                    "sweep_strain_pair_violation_pct": st_mono["pair_violation_pct"],
                    "sweep_strain_curve_violation_pct": st_mono["curve_violation_pct"],
                    "plasticity_ordering_violation_pct": 100.0 * bad_pi_pairs / max(pi_pairs, 1),
                    "n_stress_pairs": total_s_pairs,
                    "n_low_stress_pairs": low_s_pairs,
                }
            )

    viol_df = pd.DataFrame(viol_rows)
    curves_df = pd.concat(curve_frames, ignore_index=True)
    if verbose:
        for _, r in viol_df.iterrows():
            print(
                f"  [ExpH2:{r['target']}] {r['model']:28s} | StressViol={r['stress_pair_violation_pct']:5.1f}% "
                f"(<=100kPa: {r['low_stress_le100_violation_pct']:5.1f}%) | StrainViol={r['sweep_strain_curve_violation_pct']:5.1f}%",
                flush=True,
            )
    return viol_df, curves_df
