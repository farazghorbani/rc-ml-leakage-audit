"""Model wrappers for Direct Black-Box, Physics-Residual + Monotonic, and Analytical baselines."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from rc_audit.config import (
    DARENDELI_DEFAULT_FREQ_HZ,
    DARENDELI_DEFAULT_N_CYCLES,
    RANDOM_SEED,
)
from rc_audit.physics import (
    darendeli_2001,
    ishibashi_zhang_1993,
    project_specimen_monotonicity,
    zhang_2005_quaternary,
)

TargetType = Literal["g_gmax", "damping", "g_mpa"]

DEFAULT_PRETEST_FEATURES: list[str] = [
    "log10_gamma",
    "PI_pct",
    "LL_pct",
    "Void_Ratio",
    "Density_Mg_m3",
    "Water_Content_pct",
    "OCR",
    "Confining_Pressure_kPa",
]

PHYS_TOTAL_ISO_MODELS: list[str] = [
    "LightGBM-PhysRes-TotalIso",
    "XGBoost-PhysRes-TotalIso",
    "ExtraTrees-PhysRes-TotalIso",
    "CatBoost-PhysRes-TotalIso",
    "Ensemble-PhysRes-TotalIso",
]


def _get_strain_array(df: pd.DataFrame) -> np.ndarray:
    col = "Shear_Strain_pct" if "Shear_Strain_pct" in df.columns else "gamma_pct"
    return df[col].to_numpy(dtype=float)


def _get_pressure_array(df: pd.DataFrame) -> np.ndarray:
    col = "Confining_Pressure_kPa" if "Confining_Pressure_kPa" in df.columns else "p_eff_kpa"
    return df[col].to_numpy(dtype=float)


def prepare_feature_frame(
    df: pd.DataFrame, feature_cols: list[str] | None = None
) -> pd.DataFrame:
    """Build clean numeric feature matrix with derived log10_gamma / log10_p_eff when requested."""
    cols = feature_cols or DEFAULT_PRETEST_FEATURES
    out = pd.DataFrame(index=df.index)
    for col in cols:
        if col == "log10_gamma":
            gamma = np.maximum(_get_strain_array(df), 1e-12)
            out[col] = np.log10(gamma)
        elif col == "log10_p_eff":
            p_eff = np.maximum(_get_pressure_array(df), 1e-6)
            out[col] = np.log10(p_eff)
        else:
            out[col] = df[col].to_numpy(dtype=float)
    return out


def _darendeli_prior_from_df(df: pd.DataFrame, target_type: TargetType) -> np.ndarray:
    """Compute exact Darendeli (2001) baseline prediction for DataFrame rows."""
    gamma = _get_strain_array(df)
    pi = df["PI_pct"].to_numpy(dtype=float)
    sigma0 = _get_pressure_array(df)
    if "OCR_darendeli" in df.columns:
        ocr = df["OCR_darendeli"].to_numpy(dtype=float)
    elif "OCR" in df.columns:
        ocr = np.where(np.isnan(df["OCR"].to_numpy(dtype=float)), 1.0, df["OCR"].to_numpy(dtype=float))
    else:
        ocr = np.ones_like(gamma)
    if "darendeli_freq_hz" in df.columns:
        freq_raw = df["darendeli_freq_hz"].to_numpy(dtype=float)
        freq = np.where(np.isnan(freq_raw), DARENDELI_DEFAULT_FREQ_HZ, freq_raw)
    else:
        freq = DARENDELI_DEFAULT_FREQ_HZ
    g_d, d_d = darendeli_2001(
        gamma_pct=gamma,
        pi_pct=pi,
        sigma0_kpa=sigma0,
        ocr=ocr,
        freq_hz=freq,
        n_cycles=DARENDELI_DEFAULT_N_CYCLES,
    )
    if target_type == "g_gmax":
        return g_d
    if target_type == "damping":
        return d_d
    raise ValueError(f"Darendeli prior not defined for target_type={target_type!r}")


class AnalyticalBaselineModel:
    """Zero-shot analytical geotechnical baseline model."""

    def __init__(self, name: str, target_type: TargetType) -> None:
        self.name = name
        self.target_type = target_type
        self.paradigm = "Analytical Baseline"

    def fit(self, X_df: pd.DataFrame, y: np.ndarray, **kwargs: Any) -> "AnalyticalBaselineModel":
        return self

    def predict(self, X_df: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        gamma = _get_strain_array(X_df)
        pi = X_df["PI_pct"].to_numpy(dtype=float)
        sigma0 = _get_pressure_array(X_df)
        if "OCR_darendeli" in X_df.columns:
            ocr = X_df["OCR_darendeli"].to_numpy(dtype=float)
        elif "OCR" in X_df.columns:
            ocr = np.where(
                np.isnan(X_df["OCR"].to_numpy(dtype=float)),
                1.0,
                X_df["OCR"].to_numpy(dtype=float),
            )
        else:
            ocr = np.ones_like(gamma)
        if "darendeli_freq_hz" in X_df.columns:
            freq_raw = X_df["darendeli_freq_hz"].to_numpy(dtype=float)
            freq: np.ndarray | float = np.where(
                np.isnan(freq_raw), DARENDELI_DEFAULT_FREQ_HZ, freq_raw
            )
        else:
            freq = DARENDELI_DEFAULT_FREQ_HZ
        if self.name == "Exact Darendeli (2001)":
            g_pred, d_pred = darendeli_2001(
                gamma, pi, sigma0, ocr=ocr,
                freq_hz=freq,
                n_cycles=DARENDELI_DEFAULT_N_CYCLES,
            )
        elif self.name == "Zhang et al. (2005) — Quaternary":
            g_pred, d_pred = zhang_2005_quaternary(gamma, pi, sigma0)
        elif self.name == "Ishibashi & Zhang (1993)":
            g_pred, d_pred = ishibashi_zhang_1993(gamma, pi, sigma0)
        else:
            raise ValueError(f"Unknown analytical baseline: {self.name}")
        return g_pred if self.target_type == "g_gmax" else d_pred


class _FastExactGPR:
    """Exact GPR with deterministic training-fold subset kernel MLE + full-N exact posterior fit."""

    def __init__(self, seed: int = RANDOM_SEED, mle_max_samples: int = 400) -> None:
        self.seed = seed
        self.mle_max_samples = mle_max_samples
        self.scaler = StandardScaler()
        self.gpr: GaussianProcessRegressor | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_FastExactGPR":
        X_scaled = self.scaler.fit_transform(X)
        n = len(X_scaled)
        base_kernel = ConstantKernel(1.0) * Matern(1.0, nu=2.5) + WhiteKernel(noise_level=0.05)
        if n > self.mle_max_samples:
            rng = np.random.default_rng(self.seed)
            sub_idx = rng.choice(n, size=self.mle_max_samples, replace=False)
            hp_gpr = GaussianProcessRegressor(
                kernel=base_kernel,
                normalize_y=True,
                n_restarts_optimizer=0,
                random_state=self.seed,
            )
            hp_gpr.fit(X_scaled[sub_idx], y[sub_idx])
            fitted_kernel = hp_gpr.kernel_
            opt = None
        else:
            fitted_kernel = base_kernel
            opt = "fmin_l_bfgs_b"

        self.gpr = GaussianProcessRegressor(
            kernel=fitted_kernel,
            optimizer=opt,
            normalize_y=True,
            copy_X_train=False,
            random_state=self.seed,
        )
        self.gpr.fit(X_scaled, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.gpr is not None
        X_scaled = self.scaler.transform(X)
        return np.asarray(self.gpr.predict(X_scaled), dtype=float)


def _make_base_regressor(
    family: str,
    seed: int,
    monotone_constraints: list[int] | None = None,
) -> Any:
    """Instantiate underlying regressor with deterministic seed and optional monotonic constraints."""
    if family == "GPR":
        return _FastExactGPR(seed=seed, mle_max_samples=400)
    if family == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=200,
            random_state=seed,
            n_jobs=-1,
        )
    if family == "BaggedTrees":
        # RandomForest with max_features=1.0 is mathematically identical to Bagging of CART trees
        return RandomForestRegressor(
            n_estimators=200,
            max_features=1.0,
            random_state=seed,
            n_jobs=-1,
        )
    if family == "LightGBM":
        kwargs: dict[str, Any] = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample_for_bin": 50000,
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
            "force_col_wise": True,
        }
        if monotone_constraints is not None:
            kwargs["monotone_constraints"] = monotone_constraints
        return LGBMRegressor(**kwargs)
    if family == "XGBoost":
        kwargs = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": -1,
            "verbosity": 0,
        }
        if monotone_constraints is not None:
            kwargs["monotone_constraints"] = tuple(monotone_constraints)
        return XGBRegressor(**kwargs)
    if family == "CatBoost":
        kwargs = {
            "iterations": 400,
            "learning_rate": 0.05,
            "depth": 6,
            "random_seed": seed,
            "verbose": 0,
            "allow_writing_files": False,
            "thread_count": -1,
        }
        if monotone_constraints is not None:
            kwargs["monotone_constraints"] = monotone_constraints
        return CatBoostRegressor(**kwargs)
    raise ValueError(f"Unknown model family: {family}")


class DirectBlackBoxModel:
    """Unconstrained direct black-box ML wrapper (no physics prior, no monotonicity)."""

    def __init__(
        self,
        family: str,
        target_type: TargetType,
        feature_cols: list[str] | None = None,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.name = family
        self.family = family
        self.target_type = target_type
        self.feature_cols = feature_cols or list(DEFAULT_PRETEST_FEATURES)
        self.seed = seed
        self.paradigm = "Direct Black-Box"
        self.estimator = _make_base_regressor(family, seed=seed, monotone_constraints=None)

    def fit(self, X_df: pd.DataFrame, y: np.ndarray, **kwargs: Any) -> "DirectBlackBoxModel":
        X_num = prepare_feature_frame(X_df, self.feature_cols)
        self.estimator.fit(X_num.to_numpy(dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, X_df: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        X_num = prepare_feature_frame(X_df, self.feature_cols)
        return np.asarray(self.estimator.predict(X_num.to_numpy(dtype=float)), dtype=float)


class PhysicsResidualModel:
    """Darendeli (2001) residual learner with optional residual monotonicity + total isotonic projection."""

    def __init__(
        self,
        family: str,
        target_type: Literal["g_gmax", "damping"],
        feature_cols: list[str] | None = None,
        strain_col: str = "log10_gamma",
        seed: int = RANDOM_SEED,
        monotone_on_residual: bool = True,
    ) -> None:
        self.family = family
        self.target_type = target_type
        self.feature_cols = feature_cols or list(DEFAULT_PRETEST_FEATURES)
        self.strain_col = strain_col
        self.seed = seed
        self.monotone_on_residual = monotone_on_residual
        if monotone_on_residual:
            self.name = f"{family}-PhysRes"
            self.paradigm = "Physics-Residual + Monotonic"
            mono_sign = -1 if target_type == "g_gmax" else 1
            if family in ("LightGBM", "XGBoost", "CatBoost"):
                constraints = [
                    mono_sign if c in (strain_col, "Shear_Strain_pct", "log10_gamma") else 0
                    for c in self.feature_cols
                ]
            else:
                constraints = None
        else:
            self.name = f"{family}-PhysRes-TotalIso"
            self.paradigm = "Physics-Residual + Total Isotonic"
            constraints = None
        self.estimator = _make_base_regressor(family, seed=seed, monotone_constraints=constraints)

    def fit(self, X_df: pd.DataFrame, y: np.ndarray, **kwargs: Any) -> "PhysicsResidualModel":
        X_num = prepare_feature_frame(X_df, self.feature_cols)
        y_prior = _darendeli_prior_from_df(X_df, self.target_type)
        residuals = np.asarray(y, dtype=float) - y_prior
        self.estimator.fit(X_num.to_numpy(dtype=float), residuals)
        return self

    def predict_raw(self, X_df: pd.DataFrame) -> np.ndarray:
        """Predict Darendeli prior + learned residual prior to specimen isotonic projection."""
        X_num = prepare_feature_frame(X_df, self.feature_cols)
        y_prior = _darendeli_prior_from_df(X_df, self.target_type)
        res_hat = np.asarray(self.estimator.predict(X_num.to_numpy(dtype=float)), dtype=float)
        return y_prior + res_hat

    def predict(
        self,
        X_df: pd.DataFrame,
        specimen_ids: np.ndarray | None = None,
        gamma_pct: np.ndarray | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        raw_pred = self.predict_raw(X_df)
        if specimen_ids is not None:
            sids = specimen_ids
        elif "Specimen_ID" in X_df.columns:
            sids = X_df["Specimen_ID"].to_numpy()
        else:
            sids = X_df["curve_id"].to_numpy()
        gammas = gamma_pct if gamma_pct is not None else _get_strain_array(X_df)
        return project_specimen_monotonicity(sids, gammas, raw_pred, self.target_type)


class PhysicsConstrainedEnsemble:
    """Weighted blend (0.40 CB + 0.35 ET + 0.25 LGBM) of Physics-Residual models + isotonic projection."""

    def __init__(
        self,
        target_type: Literal["g_gmax", "damping"],
        feature_cols: list[str] | None = None,
        seed: int = RANDOM_SEED,
        monotone_on_residual: bool = True,
    ) -> None:
        self.target_type = target_type
        self.feature_cols = feature_cols or list(DEFAULT_PRETEST_FEATURES)
        self.seed = seed
        self.monotone_on_residual = monotone_on_residual
        if monotone_on_residual:
            self.name = "Physics-Constrained Ensemble"
            self.paradigm = "Physics-Residual + Monotonic"
        else:
            self.name = "Ensemble-PhysRes-TotalIso"
            self.paradigm = "Physics-Residual + Total Isotonic"
        self.weights = {"CatBoost": 0.40, "ExtraTrees": 0.35, "LightGBM": 0.25}
        self.members = {
            fam: PhysicsResidualModel(
                family=fam,
                target_type=target_type,
                feature_cols=self.feature_cols,
                seed=seed,
                monotone_on_residual=monotone_on_residual,
            )
            for fam in self.weights
        }

    def fit(self, X_df: pd.DataFrame, y: np.ndarray, **kwargs: Any) -> "PhysicsConstrainedEnsemble":
        for model in self.members.values():
            model.fit(X_df, y)
        return self

    def predict(
        self,
        X_df: pd.DataFrame,
        specimen_ids: np.ndarray | None = None,
        gamma_pct: np.ndarray | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        if specimen_ids is not None:
            sids = specimen_ids
        elif "Specimen_ID" in X_df.columns:
            sids = X_df["Specimen_ID"].to_numpy()
        else:
            sids = X_df["curve_id"].to_numpy()
        gammas = gamma_pct if gamma_pct is not None else _get_strain_array(X_df)
        blend = np.zeros(len(X_df), dtype=float)
        for fam, w in self.weights.items():
            blend += w * self.members[fam].predict(X_df, specimen_ids=sids, gamma_pct=gammas)
        return project_specimen_monotonicity(sids, gammas, blend, self.target_type)


def build_model(
    name: str,
    target_type: TargetType,
    feature_cols: list[str] | None = None,
    seed: int = RANDOM_SEED,
) -> Any:
    """Factory returning any analytical, direct black-box, or physics-residual model."""
    analytical_names = {
        "Exact Darendeli (2001)",
        "Zhang et al. (2005) — Quaternary",
        "Ishibashi & Zhang (1993)",
    }
    if name in analytical_names:
        return AnalyticalBaselineModel(name=name, target_type=target_type)
    if name == "Physics-Constrained Ensemble":
        return PhysicsConstrainedEnsemble(
            target_type=target_type, feature_cols=feature_cols, seed=seed, monotone_on_residual=True
        )
    if name == "Ensemble-PhysRes-TotalIso":
        return PhysicsConstrainedEnsemble(
            target_type=target_type, feature_cols=feature_cols, seed=seed, monotone_on_residual=False
        )
    if name.endswith("-PhysRes-TotalIso"):
        family = name.replace("-PhysRes-TotalIso", "")
        return PhysicsResidualModel(
            family=family,
            target_type=target_type,
            feature_cols=feature_cols,
            seed=seed,
            monotone_on_residual=False,
        )
    if name.endswith("-PhysRes"):
        family = name.replace("-PhysRes", "")
        return PhysicsResidualModel(
            family=family,
            target_type=target_type,
            feature_cols=feature_cols,
            seed=seed,
            monotone_on_residual=True,
        )
    return DirectBlackBoxModel(
        family=name, target_type=target_type, feature_cols=feature_cols, seed=seed
    )
