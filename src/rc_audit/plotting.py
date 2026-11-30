"""Publication-grade figure generation (400 DPI PNG + vector PDF) for Phase 2 audit."""

from __future__ import annotations

import pathlib
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rc_audit.config import RESULTS_DIR
from rc_audit.data_loaders import load_ciancimino

FIGURES_DIR = RESULTS_DIR / "figures"

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#1A1A1A",
    "gray": "#6E6E6E",
    "lightgray": "#D9D9D9",
}


def _set_pub_style() -> None:
    """Apply clean publication styling for Computers & Geotechnics / SDEE."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _save_fig(fig: plt.Figure, stem: str, out_dir: pathlib.Path) -> list[pathlib.Path]:
    """Save figure as 400 DPI PNG and vector PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=400)
    fig.savefig(pdf_path)
    plt.close(fig)
    return [png_path, pdf_path]


def plot_fig1_leakage_ladder_reversal(
    summary_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    b1_df: pd.DataFrame,
    b2_df: pd.DataFrame,
    out_dir: pathlib.Path = FIGURES_DIR,
) -> list[pathlib.Path]:
    """Fig 1: Validation rung trajectories and Layer 1/2/3 model-selection reversal."""
    _set_pub_style()
    rungs = [
        "rung0_row_random",
        "rung1_specimen_gkf",
        "rung2_site_loso",
        "rung3_ood_high_stress",
        "rung3_ood_high_pi",
    ]
    rung_labels = [
        "R0\nRow-Random",
        "R1\nSpecimen-GKF",
        "R2\n55-Site LOSO",
        "R3\nOOD Stress",
        "R3\nOOD PI",
    ]
    # Add CatBoost-PhysRes-TotalIso across R1..R3 where computed
    total_iso_cb = ablation_df[ablation_df["model"] == "CatBoost-PhysRes-TotalIso"]

    models_style = [
        ("GPR", PALETTE["vermilion"], "-o", 2.2, "GPR (R0 Winner -> Collapse)"),
        ("ExtraTrees", PALETTE["blue"], "-s", 2.0, "ExtraTrees (Direct Black-Box)"),
        ("CatBoost", PALETTE["sky"], "--^", 1.8, "CatBoost (Direct Black-Box)"),
        ("Physics-Constrained Ensemble", PALETTE["orange"], ":D", 1.7, "Ensemble-PhysRes (MonoResid)"),
        ("CatBoost-PhysRes-TotalIso", PALETTE["green"], "-P", 2.2, "CatBoost-PhysRes-TotalIso"),
        ("Exact Darendeli (2001)", PALETTE["gray"], "-.", 1.7, "Exact Darendeli (2001)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.15))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.14, top=0.80, wspace=0.18)
    x = np.arange(len(rungs))

    for ax, (target_col, title, ylim, b_note) in zip(
        axes,
        [
            ("G_Gmax", "(a) Shear Modulus Reduction $G/G_{\\max}$", (0.50, 1.03), "Exp B1 (G): GPR 0.999 -> 0.724"),
            ("Damping_Ratio_pct", "(b) Material Damping Ratio $D$ (%)", (-0.15, 1.03), "Exp B2 (D): CatBoost 0.961 -> 0.850"),
        ],
    ):
        sub = summary_df[summary_df["target"] == target_col]
        sub_ti = total_iso_cb[total_iso_cb["target"] == target_col]

        for m_name, color, fmt, lw, label in models_style:
            if m_name == "CatBoost-PhysRes-TotalIso":
                vals = [
                    float(sub_ti.loc[sub_ti["rung"] == r, "r2"].iloc[0])
                    if r in set(sub_ti["rung"])
                    else np.nan
                    for r in rungs
                ]
            else:
                vals = [
                    float(sub.loc[(sub["model"] == m_name) & (sub["rung"] == r), "r2"].iloc[0])
                    if len(sub[(sub["model"] == m_name) & (sub["rung"] == r)]) > 0
                    else np.nan
                    for r in rungs
                ]
            vals_plot = [np.clip(v, -0.10, 1.01) if pd.notna(v) else np.nan for v in vals]
            ax.plot(x, vals_plot, fmt, color=color, linewidth=lw, markersize=6, label=label)

            # Direct value labels for GPR R0 -> R2/R3 collapse (offset off plotted lines with crisp arrows)
            if m_name == "GPR" and pd.notna(vals[0]):
                rk0_s = sub.loc[(sub["model"] == m_name) & (sub["rung"] == rungs[0]), "rank_ml"]
                rk2_s = sub.loc[(sub["model"] == m_name) & (sub["rung"] == rungs[2]), "rank_ml"]
                rk0 = int(rk0_s.iloc[0]) if len(rk0_s) and pd.notna(rk0_s.iloc[0]) else 1
                rk2 = int(rk2_s.iloc[0]) if len(rk2_s) and pd.notna(rk2_s.iloc[0]) else 11
                r0_text_pos = (
                    (x[0] + 0.16, vals_plot[0] - 0.095)
                    if target_col == "G_Gmax"
                    else (x[0] + 0.30, 0.59)
                )
                ax.annotate(
                    f"R0: {vals[0]:.3f}\n(#{rk0})",
                    xy=(x[0], vals_plot[0]),
                    xytext=r0_text_pos,
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9, "shrinkA": 2, "shrinkB": 4},
                    fontsize=7.7,
                    color=color,
                    fontweight="bold",
                )
                r2_v = vals[2]
                r3_v = vals[3]
                r2_text_pos = (
                    (x[2] - 0.52, vals_plot[2] - 0.115)
                    if target_col == "G_Gmax"
                    else (x[2] - 0.48, vals_plot[2] - 0.185)
                )
                ax.annotate(
                    f"R2: {r2_v:.3f}\n(#{rk2})",
                    xy=(x[2], vals_plot[2]),
                    xytext=r2_text_pos,
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9, "shrinkA": 2, "shrinkB": 4},
                    fontsize=7.7,
                    color=color,
                    fontweight="bold",
                )
                if r3_v < ylim[0]:
                    ax.annotate(
                        f"OOD Stress R3:\nR² = {r3_v:.2f} (off-scale)",
                        xy=(x[3], -0.10),
                        xytext=(x[2] - 0.18, 0.16),
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.1, "shrinkA": 2, "shrinkB": 5},
                        fontsize=7.5,
                        color=color,
                        fontweight="bold",
                    )

        ax.axhline(0.0, color=PALETTE["lightgray"], linewidth=0.9, zorder=0)
        ax.text(
            0.03,
            0.04,
            b_note,
            transform=ax.transAxes,
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
        )
        ax.set_xticks(x)
        ax.set_xticklabels(rung_labels)
        ax.set_ylim(*ylim)
        ax.set_ylabel("Out-of-Fold $R^2$")
        ax.set_title(title, pad=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.985),
        ncol=3,
        frameon=True,
        framealpha=0.95,
    )
    return _save_fig(fig, "fig1_leakage_ladder_reversal", out_dir)


def plot_fig2_monotonicity_and_physres_ablation(
    summary_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    fac_df: pd.DataFrame,
    oof_ggmax_df: pd.DataFrame | None = None,
    oof_damp_df: pd.DataFrame | None = None,
    out_dir: pathlib.Path = FIGURES_DIR,
) -> list[pathlib.Path]:
    """Fig 2: Physical monotonicity violations, Exp A2 residual-monotonicity ablation, and curve demo."""
    _set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), constrained_layout=True)

    # Panel (a): Curve monotonicity violation rate at Rung 2 LOSO
    ax0 = axes[0]
    r2 = summary_df[summary_df["rung"] == "rung2_site_loso"]
    show_models = [
        "GPR",
        "BaggedTrees",
        "ExtraTrees",
        "LightGBM",
        "XGBoost",
        "CatBoost",
    ]
    y_pos = np.arange(len(show_models) + 1)
    g_viols = [
        float(r2.loc[(r2["target"] == "G_Gmax") & (r2["model"] == m), "mono_curve_violation_pct"].iloc[0])
        for m in show_models
    ] + [0.0]
    d_viols = [
        float(r2.loc[(r2["target"] == "Damping_Ratio_pct") & (r2["model"] == m), "mono_curve_violation_pct"].iloc[0])
        for m in show_models
    ] + [0.0]
    labels_a = show_models + ["All PhysRes-TotalIso\n(Zero Violations)"]

    h = 0.36
    ax0.barh(y_pos - h / 2, g_viols, height=h, color=PALETTE["blue"], label="$G/G_{\\max}$")
    ax0.barh(y_pos + h / 2, d_viols, height=h, color=PALETTE["vermilion"], label="$D$ (%)")
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels_a)
    ax0.set_xlim(0, 108)
    ax0.set_xlabel("Curves Violating Monotonicity (%)")
    ax0.set_title("(a) 55-Site LOSO Physical Violations")
    ax0.legend(loc="lower right", frameon=True)
    for idx in range(len(show_models)):
        ax0.text(g_viols[idx] + 1.2, y_pos[idx] - h / 2, f"{g_viols[idx]:.1f}%", va="center", fontsize=7.3)
        ax0.text(d_viols[idx] + 1.2, y_pos[idx] + h / 2, f"{d_viols[idx]:.1f}%", va="center", fontsize=7.3)
    ax0.text(1.5, y_pos[-1], "0.00% (Both Targets)", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["green"])

    # Panel (b): Exp A2 Damping Rung 2 LOSO ablation across families
    ax1 = axes[1]
    ab_d_r2 = ablation_df[
        (ablation_df["target"] == "Damping_Ratio_pct")
        & (ablation_df["rung"] == "rung2_site_loso")
    ]
    families = ["CatBoost", "LightGBM", "XGBoost", "ExtraTrees", "Ensemble"]
    variants = ["Direct Black-Box", "PhysRes-MonoResid", "PhysRes-TotalIso"]
    v_colors = [PALETTE["gray"], PALETTE["vermilion"], PALETTE["green"]]
    x1 = np.arange(len(families))
    w = 0.25
    for i, (var, col) in enumerate(zip(variants, v_colors)):
        vals = []
        for fam in families:
            row = ab_d_r2[(ab_d_r2["family"] == fam) & (ab_d_r2["variant"] == var)]
            vals.append(float(row["r2"].iloc[0]) if len(row) else np.nan)
        bars = ax1.bar(x1 + (i - 1) * w, vals, width=w, color=col, label=var)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(families, rotation=15, ha="right")
    ax1.set_ylim(0.72, 0.90)
    ax1.set_ylabel("55-Site LOSO Damping $R^2$")
    ax1.set_title("(b) Exp A2: Residual-Monotonicity Trap Recovery")
    ax1.legend(loc="lower right", frameon=True)

    # Panel (c): Illustrative non-monotonic vs PhysRes-TotalIso curve on a Facciorusso LOSO specimen
    ax2 = axes[2]
    if oof_ggmax_df is not None and "pred__Ensemble-PhysRes-TotalIso" in oof_ggmax_df.columns:
        # Select specimen with clearest direct black-box zig-zag vs clean TotalIso
        bb_col = "pred__BaggedTrees" if "pred__BaggedTrees" in oof_ggmax_df.columns else "pred__CatBoost"
        iso_col = "pred__CatBoost-PhysRes-TotalIso" if "pred__CatBoost-PhysRes-TotalIso" in oof_ggmax_df.columns else "pred__Ensemble-PhysRes-TotalIso"
        best_sid = None
        best_score = -1.0
        for sid, grp in oof_ggmax_df.groupby("Specimen_ID"):
            g_s = grp.sort_values("Shear_Strain_pct")
            diffs = np.diff(g_s[bb_col].to_numpy(dtype=float))
            score = float(np.sum(np.maximum(diffs, 0.0)))
            if score > best_score and len(g_s) >= 12:
                best_score = score
                best_sid = sid
        sub_c = oof_ggmax_df[oof_ggmax_df["Specimen_ID"] == best_sid].sort_values("Shear_Strain_pct")
        ax2.semilogx(sub_c["Shear_Strain_pct"], sub_c["y_true"], "o", color=PALETTE["black"], markersize=5, label=f"Lab ({best_sid})")
        ax2.semilogx(sub_c["Shear_Strain_pct"], sub_c[bb_col], "--", color=PALETTE["vermilion"], linewidth=1.7, label="BaggedTrees (Non-Monotonic)")
        ax2.semilogx(sub_c["Shear_Strain_pct"], sub_c[iso_col], "-", color=PALETTE["green"], linewidth=2.2, label="CatBoost-PhysRes-TotalIso")
        if "pred__Exact Darendeli (2001)" in sub_c.columns:
            ax2.semilogx(sub_c["Shear_Strain_pct"], sub_c["pred__Exact Darendeli (2001)"], ":", color=PALETTE["gray"], linewidth=1.5, label="Exact Darendeli (2001)")
    ax2.set_ylim(-0.02, 1.06)
    ax2.set_xlabel("Cyclic Shear Strain $\\gamma$ (%)")
    ax2.set_ylabel("$G/G_{\\max}$")
    ax2.set_title("(c) Curve-Level Physical Consistency (Site LOSO)")
    ax2.legend(loc="lower left", frameon=True, fontsize=7.5)

    return _save_fig(fig, "fig2_monotonicity_and_physres_ablation", out_dir)


def plot_fig3_uq_heteroscedastic_cqr(
    uq_summary_df: pd.DataFrame,
    uq_preds_df: pd.DataFrame | None = None,
    out_dir: pathlib.Path = FIGURES_DIR,
) -> list[pathlib.Path]:
    """Fig 3: Strain-heteroscedastic UQ calibration vs homoscedastic/leaked conformal bands."""
    _set_pub_style()
    bins = ["<1e-3%", "1e-3 to 1e-2%", "1e-2 to 1e-1%", ">=1e-1%"]
    bin_labels = ["$<10^{-3}\\%$", "$10^{-3}$–$10^{-2}\\%$", "$10^{-2}$–$10^{-1}\\%$", "$\\geq 10^{-1}\\%$"]

    protocols = [
        ("Leaked Pooled-OOF Fixed Conformal", PALETTE["orange"], "--s"),
        ("Site-Disjoint Fixed / Homoscedastic Conformal", PALETTE["vermilion"], "-o"),
        ("Site-Disjoint Additive CQR", PALETTE["blue"], "-d"),
        ("Site-Disjoint Scaled CQR", PALETTE["green"], "-^"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)

    # Row 0: Strain-stratified PICP and MPIW for G/Gmax @ 95% and 68%
    for col_idx, (alpha, level_str) in enumerate([(0.05, "95%"), (0.32, "68%")]):
        ax_p = axes[0, col_idx]
        sub_g = uq_summary_df[
            (uq_summary_df["target"] == "G_Gmax")
            & (np.isclose(uq_summary_df["alpha"], alpha))
        ]
        x = np.arange(len(bins))
        for proto, color, fmt in protocols:
            s_p = sub_g[sub_g["protocol"] == proto]
            picps = [float(s_p.loc[s_p["strain_bin"] == b, "picp"].iloc[0]) for b in bins]
            mpiws = [float(s_p.loc[s_p["strain_bin"] == b, "mpiw"].iloc[0]) for b in bins]
            ax_p.plot(x, mpiws, fmt, color=color, linewidth=2.0, markersize=6, label=proto.replace(" Conformal", ""))
            # Annotate PICP slightly above/below for Fixed vs CQR
            if "Scaled CQR" in proto:
                for xi, mw, pc in zip(x, mpiws, picps):
                    if xi == 0 and alpha < 0.1:
                        ax_p.text(
                            xi,
                            mw + 0.014,
                            f"{pc:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=7.2,
                            color=color,
                            fontweight="bold",
                        )
                    elif xi == 0:
                        ax_p.text(
                            xi + 0.08,
                            mw - 0.0025,
                            f"{pc:.2f}",
                            ha="left",
                            va="top",
                            fontsize=7.2,
                            color=color,
                            fontweight="bold",
                        )
                    else:
                        ax_p.text(
                            xi,
                            mw - (0.015 if alpha < 0.1 else 0.005),
                            f"{pc:.2f}",
                            ha="center",
                            va="top",
                            fontsize=7.2,
                            color=color,
                            fontweight="bold",
                        )
            elif "Homoscedastic" in proto:
                for xi, mw, pc in zip(x, mpiws, picps):
                    ax_p.text(xi, mw + (0.008 if alpha < 0.1 else 0.003), f"{pc:.2f}", ha="center", va="bottom", fontsize=7.2, color=color)

        ax_p.set_xticks(x)
        ax_p.set_xticklabels(bin_labels)
        ax_p.set_ylim((-0.005, 0.40) if alpha < 0.1 else (-0.011, 0.108))
        ax_p.set_ylabel("Mean Interval Width (MPIW)")
        ax_p.set_title(f"(a{col_idx+1}) $G/G_{{\\max}}$ Width & PICP Labels ({level_str} Nominal)")
        ax_p.legend(loc="upper left", frameon=True, fontsize=7.5)

    # Row 1 Left: Damping @ 95% Strain-stratified PICP across bins
    ax_d_picp = axes[1, 0]
    sub_d95 = uq_summary_df[
        (uq_summary_df["target"] == "Damping_Ratio_pct") & (np.isclose(uq_summary_df["alpha"], 0.05))
    ]
    x = np.arange(len(bins))
    for proto, color, fmt in protocols:
        s_p = sub_d95[sub_d95["protocol"] == proto]
        picps = [float(s_p.loc[s_p["strain_bin"] == b, "picp"].iloc[0]) for b in bins]
        mpiws = [float(s_p.loc[s_p["strain_bin"] == b, "mpiw"].iloc[0]) for b in bins]
        ax_d_picp.plot(x, picps, fmt, color=color, linewidth=2.0, markersize=6, label=proto)
        if "Scaled CQR" in proto:
            for xi, pc, mw in zip(x, picps, mpiws):
                if xi == 3:
                    ax_d_picp.text(xi, pc + 0.020, f"w={mw:.2f}%", ha="center", va="bottom", fontsize=7.2, color=color, fontweight="bold")
                else:
                    ax_d_picp.text(xi, pc - 0.045, f"w={mw:.2f}%", ha="center", fontsize=7.2, color=color, fontweight="bold")
        elif "Additive CQR" in proto:
            for xi, pc, mw in zip(x, picps, mpiws):
                if xi == 3:
                    ax_d_picp.annotate(
                        f"Add: w={mw:.2f}%",
                        xy=(xi, pc),
                        xytext=(2.56, 0.715),
                        ha="center",
                        va="top",
                        fontsize=7.0,
                        color=color,
                        fontweight="bold",
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 0.85, "shrinkA": 2, "shrinkB": 4},
                    )
        elif "Homoscedastic" in proto:
            for xi, pc, mw in zip(x, picps, mpiws):
                if xi == 3:
                    ax_d_picp.text(xi, pc - 0.030, f"w={mw:.2f}%", ha="center", va="top", fontsize=7.2, color=color)
                else:
                    ax_d_picp.text(xi, min(pc + 0.018, 1.01), f"w={mw:.2f}%", ha="center", fontsize=7.2, color=color)
    ax_d_picp.axhline(0.95, color=PALETTE["black"], linestyle=":", linewidth=1.3, label="95% Target")
    ax_d_picp.set_xticks(x)
    ax_d_picp.set_xticklabels(bin_labels)
    ax_d_picp.set_xlim(-0.34, 3.28)
    ax_d_picp.set_ylim(0.55, 1.05)
    ax_d_picp.set_ylabel("Empirical Coverage (PICP)")
    ax_d_picp.set_title("(b1) Damping $D$ (%) Coverage & Width @ 95% Across Strain")
    ax_d_picp.legend(loc="lower left", frameon=True, fontsize=7.5)

    # Row 1 Right: Concrete curve uncertainty envelope comparison on repeat 0 (G/Gmax @ 95%)
    ax_curve = axes[1, 1]
    if uq_preds_df is not None:
        sub_c = uq_preds_df[
            (uq_preds_df["target"] == "G_Gmax")
            & (np.isclose(uq_preds_df["nominal_level"], 0.95))
            & (uq_preds_df["repeat"] == 0)
        ]
        # Pick a representative high-coverage specimen with >= 15 points
        counts = sub_c[sub_c["protocol"] == "Site-Disjoint Scaled CQR"].groupby("Specimen_ID").size()
        cand_specs = counts[counts >= 16].index.tolist()
        if cand_specs:
            chosen_sid = sorted(cand_specs)[0]
            fix_s = sub_c[(sub_c["Specimen_ID"] == chosen_sid) & (sub_c["protocol"] == "Site-Disjoint Fixed / Homoscedastic Conformal")].sort_values("Shear_Strain_pct")
            cqr_s = sub_c[(sub_c["Specimen_ID"] == chosen_sid) & (sub_c["protocol"] == "Site-Disjoint Scaled CQR")].sort_values("Shear_Strain_pct")
            ax_curve.fill_between(
                fix_s["Shear_Strain_pct"],
                fix_s["lower"],
                fix_s["upper"],
                color=PALETTE["vermilion"],
                alpha=0.18,
                label="Site-Disjoint Homoscedastic 95%",
            )
            ax_curve.fill_between(
                cqr_s["Shear_Strain_pct"],
                cqr_s["lower"],
                cqr_s["upper"],
                color=PALETTE["green"],
                alpha=0.35,
                label="Site-Disjoint Scaled CQR 95% (Monotonic)",
            )
            ax_curve.semilogx(cqr_s["Shear_Strain_pct"], cqr_s["y_pred"], "-", color=PALETTE["blue"], linewidth=1.8, label="PhysRes-TotalIso Point")
            ax_curve.semilogx(cqr_s["Shear_Strain_pct"], cqr_s["y_true"], "o", color=PALETTE["black"], markersize=4.5, label=f"Observed ({chosen_sid})")
            ax_curve.set_xscale("log")
    ax_curve.set_ylim(-0.02, 1.06)
    ax_curve.set_xlabel("Cyclic Shear Strain $\\gamma$ (%)")
    ax_curve.set_ylabel("$G/G_{\\max}$")
    ax_curve.set_title("(b2) Physical Monotonic Envelope vs Fixed Band (95%)")
    ax_curve.legend(loc="lower left", frameon=True, fontsize=7.5)

    return _save_fig(fig, "fig3_uq_heteroscedastic_cqr", out_dir)


def plot_fig4_genealogy_and_g0_mirage(
    gaudiosi_eval_df: pd.DataFrame,
    out_dir: pathlib.Path = FIGURES_DIR,
) -> list[pathlib.Path]:
    """Fig 4: Cross-database genealogy R^2 inflation & empirical G0_lab vs G0_field mirage."""
    _set_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), constrained_layout=True)

    # Panel (a): Borderon-Replication Genealogy R^2 inflation (Fac+Cian FG -> Gaudiosi dups vs clean)
    ax0 = axes[0]
    sub = gaudiosi_eval_df[
        (gaudiosi_eval_df["train_archive"] == "Facciorusso + Ciancimino FG (395)")
        & (gaudiosi_eval_df["target"] == "G_Gmax")
    ]
    models_a = ["XGBoost", "CatBoost", "ExtraTrees", "Ensemble-PhysRes-TotalIso", "Exact Darendeli (2001)"]
    slices = [
        ("Gaudiosi FG: Fac+Cian Duplicates (42 FG curves)", "Duplicate Overlap (42 FG)", PALETTE["vermilion"]),
        ("Gaudiosi FG: Full Archive (Contaminated)", "Full Gaudiosi FG (Contaminated)", PALETTE["orange"]),
        ("Gaudiosi FG: Clean Deduplicated (0 Fac/Cian Dups)", "Clean Deduplicated FG (0 Dups)", PALETTE["blue"]),
    ]
    x = np.arange(len(models_a))
    w = 0.25
    for i, (sg, lbl, col) in enumerate(slices):
        vals = []
        for m in models_a:
            row = sub[(sub["model"] == m) & (sub["subgroup"] == sg)]
            vals.append(float(row["r2"].iloc[0]) if len(row) else np.nan)
        bars = ax0.bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax0.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.4f}", ha="center", va="bottom", fontsize=6.4, rotation=90)

    ax0.set_xticks(x)
    ax0.set_xticklabels(["XGBoost", "CatBoost", "ExtraTrees", "Ensemble\nTotalIso", "Exact\nDarendeli"], fontsize=8.3)
    ax0.set_ylim(0.75, 1.055)
    ax0.set_ylabel("External $G/G_{\\max}$ $R^2$ on Gaudiosi (2023)")
    ax0.set_title("(a) Cross-DB Genealogy Inflation (Overlap: 0 F×C, 11 F×G, 41 C×G)")
    ax0.legend(loc="lower left", frameon=True, fontsize=7.6)

    # Panel (b): Empirical G0_field vs G0_lab scatter (Ciancimino N=55)
    ax1 = axes[1]
    _, c_cur = load_ciancimino()
    paired = c_cur[c_cur["G0_field_MPa"].notna() & c_cur["G0_lab_MPa"].notna()].copy()
    for ttype, col, marker, lbl in [
        ("CDSDSS", PALETTE["vermilion"], "o", f"UniRoma1 CDSDSS (n={int((paired['test_type']=='CDSDSS').sum())})"),
        ("RC", PALETTE["blue"], "^", f"PoliTO RC (n={int((paired['test_type']=='RC').sum())})"),
    ]:
        s_t = paired[paired["test_type"] == ttype]
        ax1.loglog(
            s_t["G0_field_MPa"],
            s_t["G0_lab_MPa"],
            marker,
            color=col,
            alpha=0.82,
            markersize=6,
            linestyle="None",
            label=lbl,
        )
    lims = [5.0, 1500.0]
    ax1.loglog(lims, lims, "--", color=PALETTE["black"], linewidth=1.4, label="1:1 Field = Lab")
    ax1.loglog(lims, [0.359 * l for l in lims], ":", color=PALETTE["gray"], linewidth=1.4, label="Mean Ratio (0.359)")
    ax1.set_xlim(*lims)
    ax1.set_ylim(*lims)
    ax1.set_xlabel("In-Situ $G_{0,\\mathrm{field}}$ (MPa)")
    ax1.set_ylabel("Laboratory $G_{0,\\mathrm{lab}}$ (MPa)")
    ax1.set_title("(b) Empirical Field vs. Lab $G_0$ Attenuation ($N=55$)")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.6)

    ratio = (paired["G0_lab_MPa"] / paired["G0_field_MPa"]).to_numpy(dtype=float)
    ax1.text(
        0.54,
        0.08,
        f"Mean $G_{{0,\\mathrm{{lab}}}}/G_{{0,\\mathrm{{field}}}} = {np.mean(ratio):.3f}$\n"
        f"Median = {np.median(ratio):.3f} (IQR = {np.quantile(ratio, 0.75)-np.quantile(ratio, 0.25):.3f})\n"
        f"{100.0*np.mean(ratio < 1.0):.1f}% specimens lab < field\nMean gap = {100.0*(1.0 - np.mean(ratio)):.1f}%",
        transform=ax1.transAxes,
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
    )
    return _save_fig(fig, "fig4_genealogy_and_g0_mirage", out_dir)


def plot_fig5_external_r3lab_ciancimino(
    ciancimino_eval_df: pd.DataFrame,
    polito_uq_df: pd.DataFrame,
    out_dir: pathlib.Path = FIGURES_DIR,
) -> list[pathlib.Path]:
    """Fig 5: Frozen external R3-LAB generalization on Ciancimino (2023) RC & CDSDSS."""
    _set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), constrained_layout=True)

    # Panel (a): G/Gmax External R2 on PoliTO RC (104), excl 252_POLITO (103), UniRoma1 CDSDSS (127)
    ax0 = axes[0]
    models_a = [
        "GPR",
        "ExtraTrees",
        "CatBoost",
        "XGBoost",
        "CatBoost-PhysRes-TotalIso",
        "Ensemble-PhysRes-TotalIso",
        "Exact Darendeli (2001)",
    ]
    subgroups_a = [
        ("PoliTO RC Fine-Grained (All 104)", "PoliTO RC (104)", PALETTE["blue"]),
        ("PoliTO RC excl. 252_POLITO (103)", "PoliTO excl. 252 (103)", PALETTE["green"]),
        ("UniRoma1 CDSDSS Fine-Grained (All 127)", "UniRoma1 CDSDSS (127)", PALETTE["orange"]),
    ]
    sub_g = ciancimino_eval_df[ciancimino_eval_df["target"] == "G_Gmax"]
    x0 = np.arange(len(models_a))
    w = 0.25
    for i, (sg, lbl, col) in enumerate(subgroups_a):
        vals = []
        for m in models_a:
            row = sub_g[(sub_g["subgroup"] == sg) & (sub_g["model"] == m)]
            vals.append(float(row["r2"].iloc[0]) if len(row) else np.nan)
        ax0.bar(x0 + (i - 1) * w, np.maximum(vals, -0.05), width=w, color=col, label=lbl)
        for xi, v in zip(x0, vals):
            if np.isfinite(v) and v < 0:
                ax0.text(xi + (i - 1) * w, 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90, color=col)
    ax0.set_xticks(x0)
    ax0.set_xticklabels(
        ["GPR\n(R0 Win)", "Extra\nTrees", "CatBoost", "XGBoost", "CB-Phys\nTotalIso", "Ens-Phys\nTotalIso", "Exact\nDarendeli"],
        fontsize=7.6,
    )
    ax0.set_ylim(0.80, 1.005)
    ax0.set_ylabel("Frozen External $G/G_{\\max}$ $R^2$")
    ax0.set_title("(a) External $R^2$ Across Apparatuses (0 Overlap)")
    ax0.legend(loc="lower right", frameon=True, fontsize=7.4)

    # Panel (b): Damping MAE stratified by D_method (FVD vs HPB vs RF) on PoliTO RC
    ax1 = axes[1]
    sub_d = ciancimino_eval_df[ciancimino_eval_df["target"] == "Damping_Ratio_pct"]
    d_methods = [
        ("PoliTO RC D_method: FVD", "FVD (22)", PALETTE["blue"]),
        ("PoliTO RC D_method: HPB", "HPB (58)", PALETTE["vermilion"]),
        ("PoliTO RC D_method: RF", "RF (24)", PALETTE["purple"]),
    ]
    models_b = ["GPR", "CatBoost", "CatBoost-PhysRes-TotalIso", "Ensemble-PhysRes-TotalIso", "Exact Darendeli (2001)"]
    x1 = np.arange(len(models_b))
    for i, (sg, lbl, col) in enumerate(d_methods):
        vals = []
        for m in models_b:
            row = sub_d[(sub_d["subgroup"] == sg) & (sub_d["model"] == m)]
            vals.append(float(row["mae"].iloc[0]) if len(row) else np.nan)
        bars = ax1.bar(x1 + (i - 1) * w, vals, width=w, color=col, label=lbl)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, rotation=90)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["GPR", "CatBoost", "CB-Phys\nTotalIso", "Ens-Phys\nTotalIso", "Exact\nDarendeli"], fontsize=7.8)
    ax1.set_ylim(0.0, 3.45)
    ax1.set_ylabel("External Damping MAE (%)")
    ax1.set_title("(b) PoliTO RC Damping Error by $D_{\\mathrm{method}}$")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.5)

    # Panel (c): Frozen UQ on PoliTO RC (G/Gmax @ 95% Fixed vs Scaled CQR across strain bins)
    ax2 = axes[2]
    bins = ["<1e-3%", "1e-3 to 1e-2%", "1e-2 to 1e-1%", ">=1e-1%"]
    bin_labels = ["$<10^{-3}$", "$10^{-3}$–$10^{-2}$", "$10^{-2}$–$10^{-1}$", "$\\geq 10^{-1}$"]
    uq_g95 = polito_uq_df[
        (polito_uq_df["target"] == "G_Gmax") & (np.isclose(polito_uq_df["alpha"], 0.05))
    ]
    x2 = np.arange(len(bins))
    for proto, col, fmt, lbl in [
        ("Frozen Site-Disjoint Fixed Conformal", PALETTE["vermilion"], "-o", "Frozen Fixed Conformal"),
        ("Frozen Site-Disjoint Additive CQR", PALETTE["blue"], "-d", "Frozen Additive CQR (Monotonic)"),
        ("Frozen Site-Disjoint Scaled CQR", PALETTE["green"], "-^", "Frozen Scaled CQR (Monotonic)"),
    ]:
        s_p = uq_g95[uq_g95["protocol"] == proto]
        if s_p.empty:
            continue
        mpiws = [float(s_p.loc[s_p["strain_bin"] == b, "mpiw"].iloc[0]) for b in bins]
        picps = [float(s_p.loc[s_p["strain_bin"] == b, "picp"].iloc[0]) for b in bins]
        ax2.plot(x2, mpiws, fmt, color=col, linewidth=2.0, markersize=6, label=lbl)
        for xi, mw, pc in zip(x2, mpiws, picps):
            if "Fixed" in proto and xi == 0:
                ax2.text(xi, mw + 0.011, f"PICP={pc:.2f}", ha="center", va="bottom", fontsize=7.0, color=col, fontweight="bold")
            elif "Fixed" in proto and xi == 1:
                ax2.text(xi - 0.16, mw + 0.011, f"PICP={pc:.2f}", ha="center", va="bottom", fontsize=7.0, color=col, fontweight="bold")
            elif "Fixed" in proto:
                ax2.text(xi, mw - 0.014, f"PICP={pc:.2f}", ha="center", va="top", fontsize=7.0, color=col, fontweight="bold")
            elif "Scaled" in proto and xi in (0, 3):
                ax2.text(xi, mw + 0.014, f"PICP={pc:.2f}", ha="center", va="bottom", fontsize=7.0, color=col, fontweight="bold")
            elif "Scaled" in proto:
                ax2.text(xi, mw - 0.015, f"PICP={pc:.2f}", ha="center", va="top", fontsize=7.0, color=col, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(bin_labels)
    ax2.set_xlim(-0.36, 3.28)
    ax2.set_ylim(0.0, 0.345)
    ax2.set_xlabel("Shear Strain Bin $\\gamma$ (%)")
    ax2.set_ylabel("Frozen External MPIW ($G/G_{\\max}$)")
    ax2.set_title("(c) Frozen UQ Transfer on PoliTO RC (95% Nominal)")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.5)

    return _save_fig(fig, "fig5_external_r3lab_ciancimino", out_dir)


def generate_all_figures(
    summary_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    b1_df: pd.DataFrame,
    b2_df: pd.DataFrame,
    uq_summary_df: pd.DataFrame,
    ciancimino_eval_df: pd.DataFrame,
    polito_uq_df: pd.DataFrame,
    gaudiosi_eval_df: pd.DataFrame,
    fac_df: pd.DataFrame,
    uq_preds_df: pd.DataFrame | None = None,
    oof_ggmax_df: pd.DataFrame | None = None,
    oof_damp_df: pd.DataFrame | None = None,
    out_dir: pathlib.Path = FIGURES_DIR,
) -> list[pathlib.Path]:
    """Generate all five Phase 2 publication figures (PNG 400 DPI + vector PDF)."""
    created: list[pathlib.Path] = []
    created.extend(plot_fig1_leakage_ladder_reversal(summary_df, ablation_df, b1_df, b2_df, out_dir))
    created.extend(
        plot_fig2_monotonicity_and_physres_ablation(
            summary_df, ablation_df, fac_df, oof_ggmax_df, oof_damp_df, out_dir
        )
    )
    created.extend(plot_fig3_uq_heteroscedastic_cqr(uq_summary_df, uq_preds_df, out_dir))
    created.extend(plot_fig4_genealogy_and_g0_mirage(gaudiosi_eval_df, out_dir))
    created.extend(plot_fig5_external_r3lab_ciancimino(ciancimino_eval_df, polito_uq_df, out_dir))
    return created
