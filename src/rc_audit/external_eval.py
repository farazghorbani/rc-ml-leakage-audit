"""Layer 5 frozen external R3-LAB generalization benchmark and Gaudiosi genealogy audit."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from rc_audit.config import CDSDSS_K0, DARENDELI_DEFAULT_FREQ_HZ, RANDOM_SEED
from rc_audit.data_loaders import load_ciancimino, load_facciorusso, load_gaudiosi
from rc_audit.leakage_ladder import generate_rung_splits
from rc_audit.metrics import evaluate_predictions
from rc_audit.models import build_model
from rc_audit.uq import (
    ResidualMultiQuantileCQRModel,
    _finite_sample_conformal_quantile,
    _summarize_interval_predictions,
    clip_interval_bounds,
)

TargetType = Literal["g_gmax", "damping"]

COMMON_FEATURES_EXACT_OCR: list[str] = [
    "log10_gamma",
    "PI_pct",
    "LL_pct",
    "log10_p_eff",
    "UnitWeight_kN_m3",
    "depth_m",
    "OCR",
]

COMMON_FEATURES_NO_OCR: list[str] = [
    "log10_gamma",
    "PI_pct",
    "LL_pct",
    "log10_p_eff",
    "UnitWeight_kN_m3",
    "depth_m",
]

EXTERNAL_BENCHMARK_MODELS: list[str] = [
    "Exact Darendeli (2001)",
    "GPR",
    "ExtraTrees",
    "CatBoost",
    "XGBoost",
    "CatBoost-PhysRes-TotalIso",
    "ExtraTrees-PhysRes-TotalIso",
    "XGBoost-PhysRes-TotalIso",
    "Ensemble-PhysRes-TotalIso",
]


def harmonize_external_dataframe(
    df: pd.DataFrame,
    dataset_name: str,
    ocr_mode: Literal["default_1", "exact"] = "default_1",
    freq_mode: Literal["default_1hz", "test_metadata"] = "default_1hz",
    fit_medians: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Harmonize any archive (or pooled archives) to shared pre-test features without test leakage."""
    out = df.copy()
    if "Specimen_ID" in out.columns and "curve_id" in out.columns:
        out["Specimen_ID"] = out["Specimen_ID"].where(out["Specimen_ID"].notna(), out["curve_id"]).astype(str)
    elif "Specimen_ID" not in out.columns:
        out["Specimen_ID"] = out["curve_id"].astype(str)

    if "Shear_Strain_pct" in out.columns and "gamma_pct" in out.columns:
        s_main = pd.to_numeric(out["Shear_Strain_pct"], errors="coerce")
        s_alt = pd.to_numeric(out["gamma_pct"], errors="coerce")
        out["Shear_Strain_pct"] = s_main.fillna(s_alt)
    elif "Shear_Strain_pct" not in out.columns:
        out["Shear_Strain_pct"] = pd.to_numeric(out["gamma_pct"], errors="coerce")

    if "p_eff_kpa" in out.columns and "Confining_Pressure_kPa" in out.columns:
        p_raw = pd.to_numeric(out["p_eff_kpa"], errors="coerce").fillna(
            pd.to_numeric(out["Confining_Pressure_kPa"], errors="coerce")
        )
    elif "p_eff_kpa" in out.columns:
        p_raw = pd.to_numeric(out["p_eff_kpa"], errors="coerce")
    elif "Confining_Pressure_kPa" in out.columns:
        p_raw = pd.to_numeric(out["Confining_Pressure_kPa"], errors="coerce")
    else:
        raise ValueError("Missing confining pressure column.")

    out["p_raw_kpa"] = p_raw
    if dataset_name == "gaudiosi" and "test_type" in out.columns:
        # Gaudiosi metadata stores sigma'_v directly for DSDSS; convert to mean p' using K0=0.5.
        is_dsdss = out["test_type"].astype(str).str.strip().str.upper() == "DSDSS"
        k_factor = (1.0 + 2.0 * CDSDSS_K0) / 3.0
        p_harm = np.where(is_dsdss, p_raw * k_factor, p_raw)
    else:
        p_harm = p_raw.to_numpy(dtype=float)

    out["p_eff_kpa"] = p_harm
    out["Confining_Pressure_kPa"] = p_harm
    out["log10_gamma"] = np.log10(np.maximum(pd.to_numeric(out["Shear_Strain_pct"], errors="coerce"), 1e-12))
    with np.errstate(divide="ignore", invalid="ignore"):
        p_pos = np.where(p_harm > 0.0, p_harm, np.nan)
        out["log10_p_eff"] = np.log10(p_pos)

    if "UnitWeight_kN_m3" not in out.columns or out["UnitWeight_kN_m3"].isna().all():
        if "Density_Mg_m3" in out.columns:
            out["UnitWeight_kN_m3"] = pd.to_numeric(out["Density_Mg_m3"], errors="coerce") * 9.80665
        else:
            out["UnitWeight_kN_m3"] = np.nan

    impute_cols = ["LL_pct", "UnitWeight_kN_m3", "depth_m"]
    if fit_medians is None:
        computed_medians: dict[str, float] = {}
        for col in impute_cols:
            vals = pd.to_numeric(out[col], errors="coerce")
            computed_medians[col] = float(np.nanmedian(vals))
    else:
        computed_medians = dict(fit_medians)

    for col in impute_cols:
        vals = pd.to_numeric(out[col], errors="coerce")
        out[col] = vals.fillna(computed_medians[col])

    out["PI_pct"] = pd.to_numeric(out["PI_pct"], errors="coerce")
    out["OCR"] = pd.to_numeric(out["OCR"], errors="coerce") if "OCR" in out.columns else np.nan
    if ocr_mode == "default_1":
        out["OCR_darendeli"] = 1.0
    elif ocr_mode == "exact":
        out["OCR_darendeli"] = out["OCR"]
    else:
        raise ValueError(f"Unknown ocr_mode={ocr_mode!r}")

    if freq_mode == "default_1hz":
        out["darendeli_freq_hz"] = DARENDELI_DEFAULT_FREQ_HZ
    elif freq_mode == "test_metadata":
        if "f_Hz" in out.columns:
            fvals = pd.to_numeric(out["f_Hz"], errors="coerce")
            out["darendeli_freq_hz"] = np.where(
                fvals.notna() & (fvals > 0), fvals, DARENDELI_DEFAULT_FREQ_HZ
            )
        else:
            out["darendeli_freq_hz"] = DARENDELI_DEFAULT_FREQ_HZ
    else:
        raise ValueError(f"Unknown freq_mode={freq_mode!r}")

    return out, computed_medians


def build_clean_gaudiosi_masks(
    gaudiosi_curves_df: pd.DataFrame,
    dedup_df: pd.DataFrame,
) -> dict[str, set[str]]:
    """Build mutually disjoint Gaudiosi duplicate vs strictly clean deduplicated curve-ID masks."""
    merged = gaudiosi_curves_df[["curve_id", "is_fine_grained"]].merge(
        dedup_df[["curve_id", "is_duplicate_of_facciorusso", "is_duplicate_of_ciancimino"]],
        on="curve_id",
        how="left",
        validate="one_to_one",
    )
    merged["is_duplicate_of_facciorusso"] = merged["is_duplicate_of_facciorusso"].fillna(False).astype(bool)
    merged["is_duplicate_of_ciancimino"] = merged["is_duplicate_of_ciancimino"].fillna(False).astype(bool)

    fg = merged[merged["is_fine_grained"]]
    dups_fac_all = set(merged.loc[merged["is_duplicate_of_facciorusso"], "curve_id"])
    dups_cian_all = set(merged.loc[merged["is_duplicate_of_ciancimino"], "curve_id"])
    dups_any_all = dups_fac_all | dups_cian_all

    fg_all = set(fg["curve_id"])
    dups_fac_fg = set(fg.loc[fg["is_duplicate_of_facciorusso"], "curve_id"])
    dups_cian_fg = set(fg.loc[fg["is_duplicate_of_ciancimino"], "curve_id"])
    dups_any_fg = dups_fac_fg | dups_cian_fg
    fg_minus_fac = fg_all - dups_fac_fg
    fg_clean_dedup = fg_all - dups_any_fg

    assert dups_any_fg.isdisjoint(fg_clean_dedup)
    assert dups_fac_fg.isdisjoint(fg_minus_fac)

    return {
        "dups_fac_all": dups_fac_all,
        "dups_cian_all": dups_cian_all,
        "dups_any_all": dups_any_all,
        "fg_all": fg_all,
        "dups_fac_fg": dups_fac_fg,
        "dups_cian_fg": dups_cian_fg,
        "dups_any_fg": dups_any_fg,
        "fg_minus_fac": fg_minus_fac,
        "fg_clean_dedup": fg_clean_dedup,
    }


def _filter_valid_target_rows(
    df: pd.DataFrame,
    target_col: str,
    require_measured_flag: bool = False,
    require_exact_ocr: bool = False,
) -> pd.DataFrame:
    """Filter rows with valid target, shear strain, PI, confining stress, and optional OCR."""
    mask = (
        df[target_col].notna()
        & df["PI_pct"].notna()
        & df["p_eff_kpa"].notna()
        & (df["p_eff_kpa"] > 0.0)
        & df["Shear_Strain_pct"].notna()
        & (df["Shear_Strain_pct"] > 0.0)
    )
    if require_measured_flag and "D_is_measured" in df.columns:
        d_meas_flag = df["D_is_measured"].where(df["D_is_measured"].notna(), True).astype(bool)
        mask &= d_meas_flag
    if require_exact_ocr:
        mask &= df["OCR"].notna()
    return df.loc[mask].reset_index(drop=True)


def _fit_frozen_suite(
    train_df: pd.DataFrame,
    target_col: str,
    target_type: TargetType,
    feature_cols: list[str],
    model_names: list[str],
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Fit frozen models strictly on source training archive."""
    y_tr = train_df[target_col].to_numpy(dtype=float)
    fitted: dict[str, Any] = {}
    for name in model_names:
        m = build_model(name, target_type=target_type, feature_cols=feature_cols, seed=seed)
        m.fit(train_df, y_tr)
        fitted[name] = m
    return fitted


def _evaluate_frozen_suite(
    fitted_models: dict[str, Any],
    eval_df: pd.DataFrame,
    target_col: str,
    target_type: TargetType,
    train_archive_label: str,
    eval_archive: str,
    subgroup: str,
    ocr_regime: str,
    darendeli_freq_label: str = "1.0 Hz",
    n_train_curves: int = 0,
    n_train_points: int = 0,
    n_train_fac_curves: int = 0,
    n_train_cian_curves: int = 0,
) -> list[dict[str, Any]]:
    """Evaluate all frozen models on an external subset cleanly."""
    y_true = eval_df[target_col].to_numpy(dtype=float)
    sids = eval_df["Specimen_ID"].to_numpy()
    gammas = eval_df["Shear_Strain_pct"].to_numpy(dtype=float)

    rows: list[dict[str, Any]] = []
    for name, model in fitted_models.items():
        y_pred = model.predict(eval_df, specimen_ids=sids, gamma_pct=gammas)
        metrics = evaluate_predictions(
            specimen_ids=sids,
            gamma_pct=gammas,
            y_true=y_true,
            y_pred=y_pred,
            target_type=target_type,
        )
        is_ana = model.paradigm == "Analytical Baseline"
        rows.append(
            {
                "train_archive": train_archive_label,
                "eval_archive": eval_archive,
                "subgroup": subgroup,
                "ocr_regime": ocr_regime,
                "darendeli_freq": darendeli_freq_label if "Darendeli" in name else "1.0 Hz (train prior)",
                "target": target_col,
                "target_type": target_type,
                "model": name,
                "paradigm": model.paradigm,
                "n_train_curves": 0 if is_ana else int(n_train_curves),
                "n_train_points": 0 if is_ana else int(n_train_points),
                "n_train_fac_curves": 0 if is_ana else int(n_train_fac_curves),
                "n_train_cian_curves": 0 if is_ana else int(n_train_cian_curves),
                **metrics,
            }
        )
    return rows


def _evaluate_frozen_uq_on_polito(
    fac_harm: pd.DataFrame,
    rc_harm: pd.DataFrame,
    feature_cols: list[str],
    alphas: tuple[float, ...] = (0.05, 0.32),
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> pd.DataFrame:
    """Calibrate UQ strictly via 5-fold site-CV on Facciorusso and evaluate frozen on PoliTO RC."""
    summary_rows: list[dict[str, Any]] = []
    for target_col, target_type in [("G_Gmax", "g_gmax"), ("Damping_Ratio_pct", "damping")]:
        src_df = _filter_valid_target_rows(
            fac_harm, target_col, require_measured_flag=(target_type == "damping")
        )
        ext_df = _filter_valid_target_rows(rc_harm, target_col)
        y_src = src_df[target_col].to_numpy(dtype=float)
        y_ext = ext_df[target_col].to_numpy(dtype=float)
        sids_ext = ext_df["Specimen_ID"].to_numpy()
        gammas_ext = ext_df["Shear_Strain_pct"].to_numpy(dtype=float)

        # Build 5 balanced site-grouped folds strictly on Facciorusso (zero Ciancimino visibility)
        sites_arr = src_df["Site"].to_numpy()
        unique_sites = np.array(sorted(set(sites_arr)))
        rng = np.random.default_rng(seed)
        site_folds = [set(chunk) for chunk in np.array_split(rng.permutation(unique_sites), 5)]
        splits = [
            (
                np.flatnonzero(~np.isin(sites_arr, list(sf))),
                np.flatnonzero(np.isin(sites_arr, list(sf))),
            )
            for sf in site_folds
        ]

        # 1. Fixed / Homoscedastic Conformal: OOF site residuals on Facciorusso -> q_{1-alpha}
        oof_abs_res_list: list[np.ndarray] = []
        for f_i, (tr_idx, val_idx) in enumerate(splits):
            m = build_model(
                "CatBoost-PhysRes-TotalIso",
                target_type=target_type,
                feature_cols=feature_cols,
                seed=seed + f_i,
            )
            m.fit(src_df.iloc[tr_idx], y_src[tr_idx])
            val_pred = m.predict(src_df.iloc[val_idx])
            oof_abs_res_list.append(np.abs(y_src[val_idx] - val_pred))
        oof_abs_res = np.concatenate(oof_abs_res_list)

        full_pt_model = build_model(
            "CatBoost-PhysRes-TotalIso",
            target_type=target_type,
            feature_cols=feature_cols,
            seed=seed,
        )
        full_pt_model.fit(src_df, y_src)
        yhat_ext_pt = full_pt_model.predict(ext_df, specimen_ids=sids_ext, gamma_pct=gammas_ext)

        for alpha in alphas:
            nominal_level = 1.0 - alpha
            q_fixed = _finite_sample_conformal_quantile(oof_abs_res, alpha)
            lo_f, hi_f = clip_interval_bounds(yhat_ext_pt - q_fixed, yhat_ext_pt + q_fixed, target_type)
            fix_df = ext_df[["Specimen_ID", "Shear_Strain_pct"]].copy()
            fix_df["y_true"] = y_ext
            fix_df["y_pred"] = yhat_ext_pt
            fix_df["lower"] = lo_f
            fix_df["upper"] = hi_f
            summary_rows.extend(
                _summarize_interval_predictions(
                    fix_df,
                    target_col=target_col,
                    target_type=target_type,
                    nominal_level=nominal_level,
                    alpha=alpha,
                    protocol="Frozen Site-Disjoint Fixed Conformal",
                )
            )

            # 2. Frozen Site-Disjoint Additive CQR & Scaled CQR (5-fold site-CV OOF + quantile ensemble)
            fold_cqr_models: list[ResidualMultiQuantileCQRModel] = []
            oof_scaled_scores: list[np.ndarray] = []
            oof_add_scores: list[np.ndarray] = []
            for f_i, (tr_idx, val_idx) in enumerate(splits):
                cqr_m = ResidualMultiQuantileCQRModel(
                    target_type=target_type,
                    alpha=alpha,
                    feature_cols=feature_cols,
                    seed=seed + f_i,
                    stabilize_floor=True,
                )
                cqr_m.fit_quantiles(src_df.iloc[tr_idx], y_src[tr_idx])
                oof_scaled_scores.append(cqr_m.calibrate_scores(src_df.iloc[val_idx], y_src[val_idx]))
                oof_add_scores.append(cqr_m.calibrate_additive_scores(src_df.iloc[val_idx], y_src[val_idx]))
                fold_cqr_models.append(cqr_m)

            s_cal = max(_finite_sample_conformal_quantile(np.concatenate(oof_scaled_scores), alpha), -0.45)
            q_add = _finite_sample_conformal_quantile(np.concatenate(oof_add_scores), alpha)

            lo_sc_sum = np.zeros(len(ext_df), dtype=float)
            hi_sc_sum = np.zeros(len(ext_df), dtype=float)
            lo_ad_sum = np.zeros(len(ext_df), dtype=float)
            hi_ad_sum = np.zeros(len(ext_df), dtype=float)
            for cqr_m in fold_cqr_models:
                lo_r, hi_r, sc_r = cqr_m.predict_raw_quantiles(ext_df)
                mid_r = 0.5 * (lo_r + hi_r)
                lo_sc_sum += lo_r - s_cal * sc_r
                hi_sc_sum += hi_r + s_cal * sc_r
                lo_ad_sum += np.minimum(lo_r - q_add, mid_r)
                hi_ad_sum += np.maximum(hi_r + q_add, mid_r)

            from rc_audit.physics import project_specimen_monotonicity

            for proto_name, lo_avg, hi_avg in [
                ("Frozen Site-Disjoint Additive CQR", lo_ad_sum / len(fold_cqr_models), hi_ad_sum / len(fold_cqr_models)),
                ("Frozen Site-Disjoint Scaled CQR", lo_sc_sum / len(fold_cqr_models), hi_sc_sum / len(fold_cqr_models)),
            ]:
                lo_iso = project_specimen_monotonicity(sids_ext, gammas_ext, lo_avg, target_type)
                hi_iso = project_specimen_monotonicity(sids_ext, gammas_ext, hi_avg, target_type)
                lo_c, hi_c = clip_interval_bounds(lo_iso, hi_iso, target_type)

                cqr_df = ext_df[["Specimen_ID", "Shear_Strain_pct"]].copy()
                cqr_df["y_true"] = y_ext
                cqr_df["y_pred"] = yhat_ext_pt
                cqr_df["lower"] = lo_c
                cqr_df["upper"] = hi_c
                cqr_rows = _summarize_interval_predictions(
                    cqr_df,
                    target_col=target_col,
                    target_type=target_type,
                    nominal_level=nominal_level,
                    alpha=alpha,
                    protocol=proto_name,
                )
                assert cqr_rows[0]["lower_mono_pair_violation_pct"] == 0.0
                assert cqr_rows[0]["upper_mono_pair_violation_pct"] == 0.0
                summary_rows.extend(cqr_rows)

            if verbose:
                f_ov = [r for r in summary_rows if r["target"] == target_col and r["alpha"] == alpha and r["strain_bin"] == "overall"]
                print(
                    f"  [ExpE:PoliTO_UQ:{target_col}@{round(nominal_level*100)}%] "
                    + " | ".join(
                        f"{r['protocol']}: PICP={r['picp']:.3f} MPIW={r['mpiw']:.4f} Win={r['winkler_score']:.4f}"
                        for r in f_ov
                    ),
                    flush=True,
                )
    return pd.DataFrame(summary_rows)


def run_experiment_e_external_r3lab(
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Layer 5 frozen R3-LAB generalization audit across Ciancimino (2023) and Gaudiosi (2023)."""
    fac_raw = load_facciorusso(include_xlsx_metadata=True)
    cian_pts, _ = load_ciancimino()
    gau_pts, gau_cur, _ = load_gaudiosi()
    gau_dedup = pd.read_csv("results/gaudiosi_curves_dedup.csv")

    # ------------------------------------------------------------------
    # PART 1: Harmonize in Common-Feature / Missing-OCR (OCR=1.0) & Exact-OCR regimes
    # ------------------------------------------------------------------
    fac_no_ocr, fac_medians = harmonize_external_dataframe(
        fac_raw, "facciorusso", ocr_mode="default_1", freq_mode="default_1hz"
    )
    fac_exact_ocr, fac_medians_ex = harmonize_external_dataframe(
        fac_raw, "facciorusso", ocr_mode="exact", freq_mode="default_1hz"
    )

    cian_fg_raw = cian_pts[cian_pts["is_fine_grained"]].copy()
    cian_no_ocr, _ = harmonize_external_dataframe(
        cian_fg_raw, "ciancimino", ocr_mode="default_1", freq_mode="default_1hz", fit_medians=fac_medians
    )
    cian_exact_ocr, _ = harmonize_external_dataframe(
        cian_fg_raw, "ciancimino", ocr_mode="exact", freq_mode="default_1hz", fit_medians=fac_medians_ex
    )
    # Also prepare apparatus-frequency test copy (for Exact Darendeli f = 0.25 Hz on CDSDSS / test f_Hz)
    cian_freq_df, _ = harmonize_external_dataframe(
        cian_fg_raw, "ciancimino", ocr_mode="default_1", freq_mode="test_metadata", fit_medians=fac_medians
    )

    ciancimino_rows: list[dict[str, Any]] = []
    for target_col, target_type in [("G_Gmax", "g_gmax"), ("Damping_Ratio_pct", "damping")]:
        fac_tr_no = _filter_valid_target_rows(
            fac_no_ocr, target_col, require_measured_flag=(target_type == "damping")
        )
        fac_tr_ex = _filter_valid_target_rows(
            fac_exact_ocr, target_col, require_measured_flag=(target_type == "damping")
        )
        frozen_no = _fit_frozen_suite(
            fac_tr_no, target_col, target_type, COMMON_FEATURES_NO_OCR, EXTERNAL_BENCHMARK_MODELS, seed=seed
        )
        frozen_ex = _fit_frozen_suite(
            fac_tr_ex, target_col, target_type, COMMON_FEATURES_EXACT_OCR, EXTERNAL_BENCHMARK_MODELS, seed=seed
        )

        # Common-Feature / Missing-OCR subgroups on PoliTO RC & UniRoma1 CDSDSS
        c_sub_no = _filter_valid_target_rows(cian_no_ocr, target_col)
        c_sub_freq = _filter_valid_target_rows(cian_freq_df, target_col)
        rc_all = c_sub_no[c_sub_no["test_type"] == "RC"].reset_index(drop=True)
        cdsdss_all = c_sub_no[c_sub_no["test_type"] == "CDSDSS"].reset_index(drop=True)
        # Ciancimino MAT struct leaves CDSDSS.f_Hz as NaN; protocol loading frequency is 0.25 Hz
        cdsdss_freq = c_sub_freq[c_sub_freq["test_type"] == "CDSDSS"].reset_index(drop=True).copy()
        cdsdss_freq["darendeli_freq_hz"] = np.where(
            cdsdss_freq["f_Hz"].notna() & (cdsdss_freq["f_Hz"] > 0),
            cdsdss_freq["f_Hz"].to_numpy(dtype=float),
            0.25,
        )

        no_ocr_subgroups: list[tuple[str, pd.DataFrame]] = [
            ("PoliTO RC Fine-Grained (All 104)", rc_all),
            (
                "PoliTO RC excl. 252_POLITO (103)",
                rc_all[rc_all["Specimen_ID"] != "252_POLITO"].reset_index(drop=True),
            ),
            (
                "PoliTO RC High-Stress OOD (p'>450 kPa)",
                rc_all[rc_all["p_eff_kpa"] > 450.0].reset_index(drop=True),
            ),
            (
                "PoliTO RC D_method: FVD",
                rc_all[rc_all["D_method_code"] == "FVD"].reset_index(drop=True),
            ),
            (
                "PoliTO RC D_method: HPB",
                rc_all[rc_all["D_method_code"] == "HPB"].reset_index(drop=True),
            ),
            (
                "PoliTO RC D_method: RF",
                rc_all[rc_all["D_method_code"] == "RF"].reset_index(drop=True),
            ),
            (
                "PoliTO RC Measured-OCR Curves (OCR=1.0 baseline)",
                rc_all[rc_all["OCR"].notna()].reset_index(drop=True),
            ),
            ("UniRoma1 CDSDSS Fine-Grained (All 127)", cdsdss_all),
        ]
        for sg_name, sg_df in no_ocr_subgroups:
            ciancimino_rows.extend(
                _evaluate_frozen_suite(
                    frozen_no,
                    sg_df,
                    target_col=target_col,
                    target_type=target_type,
                    train_archive_label="Facciorusso (164)",
                    eval_archive="Ciancimino (2023)",
                    subgroup=sg_name,
                    ocr_regime="Common-Feature (OCR=1.0)",
                    darendeli_freq_label="1.0 Hz",
                    n_train_curves=int(fac_tr_no["Specimen_ID"].nunique()),
                    n_train_points=int(len(fac_tr_no)),
                    n_train_fac_curves=int(fac_tr_no["Specimen_ID"].nunique()),
                    n_train_cian_curves=0,
                )
            )

        # Explicit Exact Darendeli (2001) evaluation at f = 0.25 Hz on UniRoma1 CDSDSS
        dar_only = {"Exact Darendeli (2001)": frozen_no["Exact Darendeli (2001)"]}
        ciancimino_rows.extend(
            _evaluate_frozen_suite(
                dar_only,
                cdsdss_freq,
                target_col=target_col,
                target_type=target_type,
                train_archive_label="Analytical Baseline",
                eval_archive="Ciancimino (2023)",
                subgroup="UniRoma1 CDSDSS Fine-Grained (All 127, f=0.25 Hz)",
                ocr_regime="Common-Feature (OCR=1.0)",
                darendeli_freq_label="0.25 Hz (CDSDSS)",
            )
        )

        # Exact-OCR subgroups on PoliTO RC (47 curves) & UniRoma1 CDSDSS (74 curves)
        c_sub_ex = _filter_valid_target_rows(cian_exact_ocr, target_col, require_exact_ocr=True)
        for sg_name, sg_df in [
            ("PoliTO RC Measured-OCR Curves (Exact OCR)", c_sub_ex[c_sub_ex["test_type"] == "RC"].reset_index(drop=True)),
            ("UniRoma1 CDSDSS Measured-OCR Curves (Exact OCR)", c_sub_ex[c_sub_ex["test_type"] == "CDSDSS"].reset_index(drop=True)),
        ]:
            ciancimino_rows.extend(
                _evaluate_frozen_suite(
                    frozen_ex,
                    sg_df,
                    target_col=target_col,
                    target_type=target_type,
                    train_archive_label="Facciorusso (164)",
                    eval_archive="Ciancimino (2023)",
                    subgroup=sg_name,
                    ocr_regime="Exact-OCR Subset",
                    darendeli_freq_label="1.0 Hz",
                    n_train_curves=int(fac_tr_ex["Specimen_ID"].nunique()),
                    n_train_points=int(len(fac_tr_ex)),
                    n_train_fac_curves=int(fac_tr_ex["Specimen_ID"].nunique()),
                    n_train_cian_curves=0,
                )
            )
        if verbose:
            rc_best = max(
                (r for r in ciancimino_rows if r["target"] == target_col and r["subgroup"] == "PoliTO RC Fine-Grained (All 104)"),
                key=lambda x: x["r2"],
            )
            print(
                f"  [ExpE:Ciancimino:{target_col}] Top on PoliTO RC = {rc_best['model']} (R2={rc_best['r2']:.4f}, MAE={rc_best['mae']:.4f})",
                flush=True,
            )

    ciancimino_df = pd.DataFrame(ciancimino_rows)

    # ------------------------------------------------------------------
    # PART 2: Frozen UQ Evaluation on PoliTO RC Fine-Grained
    # ------------------------------------------------------------------
    rc_fg_no_ocr = cian_no_ocr[cian_no_ocr["test_type"] == "RC"].reset_index(drop=True)
    polito_uq_df = _evaluate_frozen_uq_on_polito(
        fac_harm=fac_no_ocr,
        rc_harm=rc_fg_no_ocr,
        feature_cols=COMMON_FEATURES_NO_OCR,
        alphas=(0.05, 0.32),
        seed=seed,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # PART 3: Gaudiosi (2023) Genealogy Impact & Borderon-Replication Audit
    # ------------------------------------------------------------------
    masks = build_clean_gaudiosi_masks(gau_cur, gau_dedup)
    gau_no_ocr, _ = harmonize_external_dataframe(
        gau_pts, "gaudiosi", ocr_mode="default_1", freq_mode="default_1hz", fit_medians=fac_medians
    )

    # Pooled Facciorusso (164) + Ciancimino Fine-Grained (231) harmonized cleanly for Borderon-replication
    comb_raw = pd.concat([fac_raw, cian_fg_raw], ignore_index=True)
    _, comb_medians = harmonize_external_dataframe(
        comb_raw,
        "combined",
        ocr_mode="default_1",
        freq_mode="default_1hz",
    )
    fac_plus_cian_no, _ = harmonize_external_dataframe(
        comb_raw,
        "combined",
        ocr_mode="default_1",
        freq_mode="default_1hz",
        fit_medians=comb_medians,
    )
    gau_for_comb, _ = harmonize_external_dataframe(
        gau_pts, "gaudiosi", ocr_mode="default_1", freq_mode="default_1hz", fit_medians=comb_medians
    )

    gaudiosi_rows: list[dict[str, Any]] = []
    borderon_models = [
        "Exact Darendeli (2001)",
        "XGBoost",
        "CatBoost",
        "ExtraTrees",
        "CatBoost-PhysRes-TotalIso",
        "Ensemble-PhysRes-TotalIso",
    ]
    fac_eval_models = [
        "Exact Darendeli (2001)",
        "GPR",
        "ExtraTrees",
        "CatBoost",
        "XGBoost",
        "CatBoost-PhysRes-TotalIso",
        "Ensemble-PhysRes-TotalIso",
    ]

    for target_col, target_type in [("G_Gmax", "g_gmax"), ("Damping_Ratio_pct", "damping")]:
        fac_tr = _filter_valid_target_rows(
            fac_no_ocr, target_col, require_measured_flag=(target_type == "damping")
        )
        n_fac_tr_c = int(fac_tr["Specimen_ID"].nunique())
        n_fac_tr_p = int(len(fac_tr))
        frozen_fac = _fit_frozen_suite(
            fac_tr, target_col, target_type, COMMON_FEATURES_NO_OCR, fac_eval_models, seed=seed
        )
        g_valid_fac = _filter_valid_target_rows(gau_no_ocr, target_col)

        for slice_name, cid_set in [
            ("Gaudiosi: 11 Facciorusso Duplicates (All USCS)", masks["dups_fac_all"]),
            ("Gaudiosi FG: 10 Facciorusso Duplicates", masks["dups_fac_fg"]),
            ("Gaudiosi FG: Full Archive (Contaminated)", masks["fg_all"]),
            ("Gaudiosi FG: Minus Facciorusso Duplicates", masks["fg_minus_fac"]),
            ("Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups)", masks["fg_clean_dedup"]),
        ]:
            sub_g = g_valid_fac[g_valid_fac["curve_id"].isin(cid_set)].reset_index(drop=True)
            gaudiosi_rows.extend(
                _evaluate_frozen_suite(
                    frozen_fac,
                    sub_g,
                    target_col=target_col,
                    target_type=target_type,
                    train_archive_label="Facciorusso (164)",
                    eval_archive="Gaudiosi (2023)",
                    subgroup=slice_name,
                    ocr_regime="Common-Feature (OCR=1.0)",
                    n_train_curves=n_fac_tr_c,
                    n_train_points=n_fac_tr_p,
                    n_train_fac_curves=n_fac_tr_c,
                    n_train_cian_curves=0,
                )
            )

        # Borderon-Replication Genealogy Audit: Facciorusso + Ciancimino FG -> Gaudiosi dups vs clean
        comb_tr = _filter_valid_target_rows(
            fac_plus_cian_no, target_col, require_measured_flag=(target_type == "damping")
        )
        n_comb_c = int(comb_tr["Specimen_ID"].nunique())
        n_comb_p = int(len(comb_tr))
        n_comb_fac_c = int(comb_tr.loc[comb_tr["dataset"] == "facciorusso", "Specimen_ID"].nunique())
        n_comb_cian_c = int(comb_tr.loc[comb_tr["dataset"] == "ciancimino", "Specimen_ID"].nunique())
        assert n_comb_c >= 350 and n_comb_p >= 4500, (
            f"Pooled Borderon-replication training frame truncated: curves={n_comb_c}, pts={n_comb_p}"
        )
        if verbose:
            print(
                f"  [ExpE:Genealogy:{target_col}] Pooled train: {n_comb_c} curves "
                f"({n_comb_fac_c} Fac + {n_comb_cian_c} Cian), {n_comb_p} pts",
                flush=True,
            )

        frozen_comb = _fit_frozen_suite(
            comb_tr, target_col, target_type, COMMON_FEATURES_NO_OCR, borderon_models, seed=seed
        )
        g_valid_comb = _filter_valid_target_rows(gau_for_comb, target_col)
        for slice_name, cid_set in [
            ("Gaudiosi: All Fac+Cian Duplicates (All USCS)", masks["dups_any_all"]),
            ("Gaudiosi FG: Fac+Cian Duplicates (42 FG curves)", masks["dups_any_fg"]),
            ("Gaudiosi FG: Full Archive (Contaminated)", masks["fg_all"]),
            ("Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups)", masks["fg_clean_dedup"]),
        ]:
            sub_g = g_valid_comb[g_valid_comb["curve_id"].isin(cid_set)].reset_index(drop=True)
            gaudiosi_rows.extend(
                _evaluate_frozen_suite(
                    frozen_comb,
                    sub_g,
                    target_col=target_col,
                    target_type=target_type,
                    train_archive_label="Facciorusso + Ciancimino FG (395)",
                    eval_archive="Gaudiosi (2023)",
                    subgroup=slice_name,
                    ocr_regime="Common-Feature (OCR=1.0)",
                    n_train_curves=n_comb_c,
                    n_train_points=n_comb_p,
                    n_train_fac_curves=n_comb_fac_c,
                    n_train_cian_curves=n_comb_cian_c,
                )
            )

    gaudiosi_df = pd.DataFrame(gaudiosi_rows)
    # Attach paired Genealogy Inflation Delta R^2 vs Clean Deduplicated FG within each (train_archive, target, model)
    clean_mask = gaudiosi_df["subgroup"] == "Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups)"
    clean_map = (
        gaudiosi_df[clean_mask]
        .set_index(["train_archive", "target", "model"])["r2"]
        .to_dict()
    )
    gaudiosi_df["clean_fg_r2"] = [
        clean_map.get((tr, tg, md), float("nan"))
        for tr, tg, md in zip(
            gaudiosi_df["train_archive"], gaudiosi_df["target"], gaudiosi_df["model"]
        )
    ]
    gaudiosi_df["genealogy_inflation_delta_r2"] = gaudiosi_df["r2"] - gaudiosi_df["clean_fg_r2"]

    if verbose:
        b_xgb = gaudiosi_df[
            (gaudiosi_df["train_archive"] == "Facciorusso + Ciancimino FG (395)")
            & (gaudiosi_df["model"] == "XGBoost")
        ]
        for _, r in b_xgb.iterrows():
            print(
                f"  [ExpE:Genealogy:{r['target']}] XGBoost on {r['subgroup']}: R2={r['r2']:.4f} (inflation vs clean={r['genealogy_inflation_delta_r2']:+.4f})",
                flush=True,
            )

    return ciancimino_df, polito_uq_df, gaudiosi_df
