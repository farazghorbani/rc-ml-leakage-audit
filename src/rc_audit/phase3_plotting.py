"""Publication-grade 600 DPI figures (fig6 and fig7) for Phase 3 statistical, SHAP, stress-physics, and MLP/site audits."""

from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rc_audit.config import RESULTS_DIR
from rc_audit.plotting import FIGURES_DIR, PALETTE, _set_pub_style

PHASE3_DIR: pathlib.Path = RESULTS_DIR / "phase3"


def _save_fig600(fig: plt.Figure, stem: str, out_dir: pathlib.Path) -> list[pathlib.Path]:
    """Save figure at 600 DPI PNG and vector PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)
    return [png_path, pdf_path]


def plot_fig6_shap_and_stress_physics(
    h1_df: pd.DataFrame,
    h2_viol_df: pd.DataFrame,
    h2_curves_df: pd.DataFrame,
    out_dir: pathlib.Path = FIGURES_DIR,
) -> list[pathlib.Path]:
    """Fig 6: (a) TreeSHAP proxy hijacking under [L1]/[L2] leakage; (b) Stress-sweep physical consistency."""
    _set_pub_style()
    fig = plt.figure(figsize=(13.6, 7.2))
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.18], wspace=0.24)
    gs_left = gs_outer[0, 0].subgridspec(2, 1, hspace=0.34)
    gs_right = gs_outer[0, 1].subgridspec(2, 1, hspace=0.30)

    feat_pretty = {
        "log10_gamma": "$\\log_{10}\\gamma$",
        "Confining_Pressure_kPa": "$\\sigma'_0$ (kPa)",
        "PI_pct": "$PI$ (%)",
        "LL_pct": "$LL$ (%)",
        "Void_Ratio": "Void Ratio $e_0$",
        "Density_Mg_m3": "Density $\\rho$",
        "Water_Content_pct": "$w_n$ (%)",
        "OCR": "$OCR$",
        "log10_gamma_l": "$\\log_{10}\\gamma_l$ [L2 Proxy]",
        "log10_gamma_v": "$\\log_{10}\\gamma_v$ [L2 Proxy]",
        "G_Gmax": "Lab $G/G_{\\max}$ [L2 Proxy]",
    }

    # Panel (a1): G/Gmax SHAP Hijacking (Clean LOSO Pretest vs Leaked B1 + gl,gv)
    ax_a1 = fig.add_subplot(gs_left[0, 0])
    sub_clean_g = h1_df[(h1_df["target"] == "G_Gmax") & (h1_df["regime"] == "Clean R2 LOSO B1-Subset (Pretest, 132)")].set_index("feature")
    sub_leak_g = h1_df[(h1_df["target"] == "G_Gmax") & (h1_df["regime"] == "Leaked B1 [L2] (+ gl,gv, R0 10-fold, 132)")].set_index("feature")
    feats_g = [
        "log10_gamma",
        "log10_gamma_v",
        "log10_gamma_l",
        "PI_pct",
        "Confining_Pressure_kPa",
        "LL_pct",
        "Void_Ratio",
    ]
    y_g = np.arange(len(feats_g))
    h = 0.36
    c_vals_g = [float(sub_clean_g.loc[f, "shap_share_pct"]) if f in sub_clean_g.index else 0.0 for f in feats_g]
    l_vals_g = [float(sub_leak_g.loc[f, "shap_share_pct"]) if f in sub_leak_g.index else 0.0 for f in feats_g]
    ax_a1.barh(y_g - h / 2, c_vals_g, height=h, color=PALETTE["blue"], label="Clean R2 Site-LOSO (Pretest)")
    ax_a1.barh(y_g + h / 2, l_vals_g, height=h, color=PALETTE["vermilion"], label="Leaked B1 [L2] (+ $\\gamma_l, \\gamma_v$, R0)")
    ax_a1.set_yticks(y_g)
    ax_a1.set_yticklabels([feat_pretty.get(f, f) for f in feats_g], fontsize=8.0)
    ax_a1.invert_yaxis()
    ax_a1.set_xlim(0, max(max(c_vals_g), max(l_vals_g)) * 1.18)
    ax_a1.set_xlabel("Mean $|\\mathrm{SHAP}|$ Share (%)")
    ax_a1.set_title("(a1) $G/G_{\\max}$ SHAP Attribution Hijacking (Exp B1)")
    ax_a1.legend(loc="lower right", frameon=True, fontsize=7.5)
    for yi, cv, lv in zip(y_g, c_vals_g, l_vals_g):
        if cv > 0.4:
            ax_a1.text(cv + 0.8, yi - h / 2, f"{cv:.1f}%", va="center", fontsize=7.0, color=PALETTE["blue"])
        ax_a1.text(lv + 0.8, yi + h / 2, f"{lv:.1f}%", va="center", fontsize=7.0, color=PALETTE["vermilion"])

    # Panel (a2): Damping SHAP Hijacking (Clean LOSO Pretest vs Leaked B2 + lab G/Gmax)
    ax_a2 = fig.add_subplot(gs_left[1, 0])
    sub_clean_d = h1_df[(h1_df["target"] == "Damping_Ratio_pct") & (h1_df["regime"] == "Clean R2 LOSO (Pretest, 164)")].set_index("feature")
    sub_leak_d = h1_df[(h1_df["target"] == "Damping_Ratio_pct") & (h1_df["regime"] == "Leaked B2 [L2] (+ lab G/Gmax, R0)")].set_index("feature")
    feats_d = [
        "log10_gamma",
        "G_Gmax",
        "PI_pct",
        "Confining_Pressure_kPa",
        "LL_pct",
        "Water_Content_pct",
        "Void_Ratio",
    ]
    y_d = np.arange(len(feats_d))
    c_vals_d = [float(sub_clean_d.loc[f, "shap_share_pct"]) if f in sub_clean_d.index else 0.0 for f in feats_d]
    l_vals_d = [float(sub_leak_d.loc[f, "shap_share_pct"]) if f in sub_leak_d.index else 0.0 for f in feats_d]
    ax_a2.barh(y_d - h / 2, c_vals_d, height=h, color=PALETTE["blue"], label="Clean R2 Site-LOSO (Pretest)")
    ax_a2.barh(y_d + h / 2, l_vals_d, height=h, color=PALETTE["orange"], label="Leaked B2 [L2] (+ Lab $G/G_{\\max}$, R0)")
    ax_a2.set_yticks(y_d)
    ax_a2.set_yticklabels([feat_pretty.get(f, f) for f in feats_d], fontsize=8.0)
    ax_a2.invert_yaxis()
    ax_a2.set_xlim(0, max(max(c_vals_d), max(l_vals_d)) * 1.18)
    ax_a2.set_xlabel("Mean $|\\mathrm{SHAP}|$ Share (%)")
    ax_a2.set_title("(a2) Damping $D$ (%) SHAP Attribution Hijacking (Exp B2)")
    ax_a2.legend(loc="lower right", frameon=True, fontsize=7.5)
    for yi, cv, lv in zip(y_d, c_vals_d, l_vals_d):
        if cv > 0.4:
            ax_a2.text(cv + 0.8, yi - h / 2, f"{cv:.1f}%", va="center", fontsize=7.0, color=PALETTE["blue"])
        ax_a2.text(lv + 0.8, yi + h / 2, f"{lv:.1f}%", va="center", fontsize=7.0, color="#A86500")

    # Right Panels (b1 & b2): Physical Confining-Stress Sweep at PI=25%, sigma0 = 25, 100, 400 kPa
    sw_models = [
        ("Exact Darendeli (2001)", PALETTE["gray"], ":"),
        ("GPR", PALETTE["vermilion"], "--"),
        ("CatBoost", PALETTE["orange"], "-."),
        ("CatBoost-PhysRes-TotalIso", PALETTE["green"], "-"),
    ]
    stress_styles = [
        (25.0, "25 kPa", 1.3, 0.55),
        (100.0, "100 kPa", 1.8, 0.80),
        (400.0, "400 kPa", 2.3, 1.00),
    ]

    for row_idx, (t_col, ylabel, title_b) in enumerate([
        ("G_Gmax", "$G/G_{\\max}$", "(b1) $G/G_{\\max}$ Confining-Stress Sweep ($PI=25\\%$, 25 / 100 / 400 kPa)"),
        ("Damping_Ratio_pct", "Damping $D$ (%)", "(b2) Damping $D$ Confining-Stress Sweep ($PI=25\\%$, 25 / 100 / 400 kPa)"),
    ]):
        ax_b = fig.add_subplot(gs_right[row_idx, 0])
        sub_c = h2_curves_df[
            (h2_curves_df["sweep_type"] == "stress_sweep")
            & (h2_curves_df["target"] == t_col)
            & (np.isclose(h2_curves_df["PI_pct"], 25.0))
        ]
        # Plot low stress (25 kPa, thin) vs high stress (400 kPa, thick) cleanly per model
        for m_name, col, ls in sw_models:
            for s_val, s_lbl, lw, alpha_v in [(25.0, "25", 1.4, 0.55), (400.0, "400", 2.2, 0.98)]:
                c_s = sub_c[(sub_c["model"] == m_name) & (np.isclose(sub_c["Confining_Pressure_kPa"], s_val))].sort_values("Shear_Strain_pct")
                lbl = f"{m_name.replace('-PhysRes-TotalIso', '-TotalIso')} ({s_lbl} kPa)" if s_val in (25.0, 400.0) else None
                use_ls = ":" if s_val == 25.0 else "-"
                if m_name == "Exact Darendeli (2001)":
                    use_ls = "--" if s_val == 25.0 else "-."
                ax_b.semilogx(
                    c_s["Shear_Strain_pct"],
                    c_s["y_pred"],
                    linestyle=use_ls,
                    color=col,
                    linewidth=lw,
                    alpha=alpha_v,
                    label=lbl,
                )
        ax_b.set_xlabel("Cyclic Shear Strain $\\gamma$ (%)")
        ax_b.set_ylabel(ylabel)
        ax_b.set_title(title_b)
        if t_col == "G_Gmax":
            ax_b.set_ylim(0.0, 1.08)
            loc_leg = "lower left"
            note_xy = (0.02, 0.52)
        else:
            ax_b.set_ylim(-0.5, 21.0)
            loc_leg = "upper left"
            note_xy = (0.02, 0.42)

        # Callout box with exact stress-inversion rates (all stresses & low stress <= 100 kPa)
        v_sub = h2_viol_df[h2_viol_df["target"] == t_col].set_index("model")
        note_lines = ["Stress-Inversion Rate (Low $\\sigma'_0\\leq 100$):"]
        for m_short, m_key in [
            ("Darendeli", "Exact Darendeli (2001)"),
            ("GPR", "GPR"),
            ("CatBoost", "CatBoost"),
            ("CB-TotalIso", "CatBoost-PhysRes-TotalIso"),
        ]:
            if m_key in v_sub.index:
                r = v_sub.loc[m_key]
                note_lines.append(f"  {m_short}: {r['stress_pair_violation_pct']:.1f}% ({r['low_stress_le100_violation_pct']:.1f}%)")
        ax_b.text(
            note_xy[0],
            note_xy[1],
            "\n".join(note_lines),
            transform=ax_b.transAxes,
            fontsize=7.1,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC", "alpha": 0.94},
        )
        ax_b.legend(loc=loc_leg, frameon=True, fontsize=6.7, ncol=2)

    fig.subplots_adjust(left=0.11, right=0.985, top=0.94, bottom=0.08)
    return _save_fig600(fig, "fig6_shap_and_stress_physics", out_dir)


def plot_fig7_site_learning_curve_and_mlp_audit(
    i_agg_df: pd.DataFrame,
    g1_df: pd.DataFrame,
    g2_df: pd.DataFrame,
    g3_df: pd.DataFrame,
    out_dir: pathlib.Path = FIGURES_DIR,
) -> list[pathlib.Path]:
    """Fig 7: (a) Site-count learning curve across 10 seeds; (b) MLP leakage & [L1.1]/[L1.2] bias audit."""
    _set_pub_style()
    fig = plt.figure(figsize=(13.8, 6.8))
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.22)
    gs_left = gs_outer[0, 0].subgridspec(2, 1, hspace=0.30)
    gs_right = gs_outer[0, 1].subgridspec(2, 1, hspace=0.34)

    lc_models = [
        ("GPR", PALETTE["vermilion"], "--o", "GPR"),
        ("CatBoost", PALETTE["sky"], "-.^", "CatBoost Direct"),
        ("ExtraTrees", PALETTE["orange"], ":s", "ExtraTrees Direct"),
        ("CatBoost-PhysRes-TotalIso", PALETTE["blue"], "-d", "CatBoost-TotalIso"),
        ("Ensemble-PhysRes-TotalIso", PALETTE["green"], "-P", "Ensemble-TotalIso"),
    ]

    # Left column: Damping learning curves (a1 Internal 10-Site Held-Out, a2 External PoliTO RC)
    for row_idx, (dom, title_a, ylim) in enumerate([
        ("Internal 10-Site Held-Out", "(a1) Site Learning Curve: Held-Out 10 Sites (Damping $D$, 10 Seeds)", (0.48, 0.90)),
        ("External PoliTO RC (104)", "(a2) Site Learning Curve: Frozen External PoliTO RC (Damping $D$)", (-0.05, 0.76)),
    ]):
        ax_l = fig.add_subplot(gs_left[row_idx, 0])
        sub = i_agg_df[(i_agg_df["target"] == "Damping_Ratio_pct") & (i_agg_df["eval_domain"] == dom)]
        for m_name, col, fmt, lbl in lc_models:
            sm = sub[sub["model"] == m_name].sort_values("n_train_sites")
            ks = sm["n_train_sites"].to_numpy(dtype=float)
            mu = sm["r2_mean"].to_numpy(dtype=float)
            sd = sm["r2_std"].to_numpy(dtype=float)
            ax_l.plot(ks, mu, fmt, color=col, linewidth=1.9, markersize=5, label=lbl)
            if m_name in ("GPR", "Ensemble-PhysRes-TotalIso"):
                ax_l.fill_between(ks, mu - sd, mu + sd, color=col, alpha=0.14)
        ax_l.axvspan(4.5, 15.5, color=PALETTE["lightgray"], alpha=0.22, zorder=0)
        ax_l.set_xticks([5, 10, 15, 20, 30, 40, 45])
        ax_l.set_ylim(*ylim)
        ax_l.set_xlabel("Independent Training Sites $K$ (Facciorusso)")
        ax_l.set_ylabel("Damping $R^2$ (Mean $\\pm$ SD)")
        ax_l.set_title(title_a)
        ax_l.legend(loc="lower right", frameon=True, fontsize=7.0, ncol=2)

    # Top Right (b1): MLP Capacity Reversal & Leakage Collapse (R0 -> R2 -> External)
    ax_b1 = fig.add_subplot(gs_right[0, 0])
    regimes_mlp = [
        ("rung0_row_random", "R0\nRandom"),
        ("rung2_site_loso", "R2\nSite LOSO"),
        ("PoliTO RC Fine-Grained (104)", "PoliTO RC\n(External)"),
        ("Gaudiosi FG Clean Deduplicated (275)", "Gaudiosi FG\n(Clean 275)"),
    ]
    x_m = np.arange(len(regimes_mlp))
    w = 0.26
    for i, (m_name, col, lbl) in enumerate([
        ("MLP-Deep (64,32)", PALETTE["vermilion"], "MLP-Deep (64,32) Direct"),
        ("MLP-Shallow (32)", PALETTE["orange"], "MLP-Shallow (32) Direct"),
        ("MLP-Shallow-PhysRes-TotalIso", PALETTE["green"], "MLP-Shallow-PhysRes-TotalIso (0%V: R1–Ext)"),
    ]):
        sub = g1_df[(g1_df["target"] == "Damping_Ratio_pct") & (g1_df["model"] == m_name)]
        vals = [float(sub.loc[sub["regime"] == rk, "r2"].iloc[0]) for rk, _ in regimes_mlp]
        viols = [float(sub.loc[sub["regime"] == rk, "mono_curve_violation_pct"].iloc[0]) for rk, _ in regimes_mlp]
        bars = ax_b1.bar(x_m + (i - 1) * w, np.maximum(vals, 0.0), width=w, color=col, label=lbl)
        for idx_b, (b, v, mv) in enumerate(zip(bars, vals, viols)):
            lbl_txt = f"{v:.3f}" if mv < 0.05 else f"{v:.3f}\n({mv:.0f}%V)"
            ax_b1.text(
                b.get_x() + b.get_width() / 2,
                max(v, 0.0) + 0.015,
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=6.0,
            )
    ax_b1.set_xticks(x_m)
    ax_b1.set_xticklabels([rl for _, rl in regimes_mlp], fontsize=8.0)
    ax_b1.set_ylim(0.0, 1.12)
    ax_b1.set_ylabel("Damping $R^2$ (% Curve Viol.)")
    ax_b1.set_title("(b1) Neural Network (MLP) Capacity Reversal & Leakage Collapse")
    ax_b1.legend(loc="upper right", frameon=True, fontsize=6.8)

    # Bottom Right (b2): Two clean independent-scale subpanels for [L1.1] Selection Bias vs [L1.2] Preprocessing
    gs_b2 = gs_right[1, 0].subgridspec(1, 2, wspace=0.36)
    ax_b2_l = fig.add_subplot(gs_b2[0, 0])
    items_l11 = []
    for t_col, short_t in [("G_Gmax", "G"), ("Damping_Ratio_pct", "D")]:
        for fam in ("MLP", "XGBoost"):
            sub_g2 = g2_df[(g2_df["target"] == t_col) & (g2_df["family"] == fam)]
            gb = sub_g2[sub_g2["protocol"].str.contains("Global-Best")]
            pf = sub_g2[sub_g2["protocol"].str.contains("Per-Fold Best")]
            items_l11.append((f"{fam} ({short_t})\nGlob-Best", float(gb["delta_r2_vs_nested_outer"].iloc[0]), PALETTE["orange"]))
            items_l11.append((f"{fam} ({short_t})\nFold-Hack", float(pf["delta_r2_vs_nested_outer"].iloc[0]), PALETTE["vermilion"]))
    xi1 = np.arange(len(items_l11))
    v1 = [it[1] for it in items_l11]
    b1 = ax_b2_l.bar(xi1, v1, color=[it[2] for it in items_l11], width=0.64)
    ax_b2_l.axhline(0.0, color=PALETTE["black"], linewidth=0.9)
    for b, v in zip(b1, v1):
        ax_b2_l.text(
            b.get_x() + b.get_width() / 2,
            v + (0.0018 if v >= 0 else -0.0018),
            f"{v:+.3f}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=6.2,
            rotation=90,
        )
    ax_b2_l.set_xticks(xi1)
    ax_b2_l.set_xticklabels([it[0] for it in items_l11], fontsize=6.1, rotation=38, ha="right")
    ax_b2_l.set_ylim(-0.012, 0.068)
    ax_b2_l.set_ylabel("$\\Delta R^2$ vs. 5x3 Nested CV")
    ax_b2_l.set_title("(b2) [L1.1] Test-Selection Optimism")

    ax_b2_r = fig.add_subplot(gs_b2[0, 1])
    g3_leak = g3_df[(g3_df["mode"] == "leaked_global_all_data") & (g3_df["regime"] == "rung3_ood_high_stress")].copy()
    g3_leak["abs_d"] = g3_leak["delta_r2_leaked_minus_clean"].abs()
    g3_show = g3_leak[
        (g3_leak["delta_r2_leaked_minus_clean"] > 0.1)
    ].sort_values("delta_r2_leaked_minus_clean", ascending=False).head(6)
    items_l12 = []
    for _, r in g3_show.iterrows():
        short_t = "D" if r["target"] == "Damping_Ratio_pct" else "G"
        short_p = r["preprocessor"].replace("Scaler", "").replace("Imputer", "").replace("_k5", "")
        col_r = PALETTE["blue"] if r["model"] == "GPR" else PALETTE["purple"]
        items_l12.append((f"{r['model']} ({short_t})\n{short_p}", float(r["delta_r2_leaked_minus_clean"]), col_r))
    xi2 = np.arange(len(items_l12))
    v2 = [it[1] for it in items_l12]
    b2 = ax_b2_r.bar(xi2, v2, color=[it[2] for it in items_l12], width=0.60)
    ax_b2_r.axhline(0.0, color=PALETTE["black"], linewidth=0.9)
    for b, v in zip(b2, v2):
        ax_b2_r.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:+.2f}", ha="center", va="bottom", fontsize=6.4)
    ax_b2_r.set_xticks(xi2)
    ax_b2_r.set_xticklabels([it[0] for it in items_l12], fontsize=6.2, rotation=32, ha="right")
    ax_b2_r.set_ylim(0.0, max(v2) * 1.18)
    ax_b2_r.set_ylabel("Inflation $\\Delta R^2$ (R3 Stress)")
    ax_b2_r.set_title("(b3) [L1.2] Global Preprocessing Bias")

    fig.subplots_adjust(left=0.065, right=0.985, top=0.94, bottom=0.14)
    return _save_fig600(fig, "fig7_site_learning_curve_and_mlp_audit", out_dir)
