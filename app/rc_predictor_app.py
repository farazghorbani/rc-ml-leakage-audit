"""Presentation-ready interactive Streamlit app for RC/CTS G/Gmax and D curve prediction."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rc_audit.demo_predictor import (
    DEFAULT_BUNDLE_PATH,
    OPERATIONAL_BOUNDARY_NOTE,
    PRIMARY_BACKBONES,
    UQ_METHODS,
    evaluate_on_polito_specimen,
    load_demo_bundle,
    predict_soil_curves,
)

EXPORT_BASE_COLUMNS: list[str] = [
    "gamma_pct",
    "G_Gmax_pred",
    "G_Gmax_lo",
    "G_Gmax_hi",
    "D_pct_pred",
    "D_pct_lo",
    "D_pct_hi",
    "Darendeli_G_Gmax",
    "Darendeli_D",
]


@st.cache_resource(show_spinner="Loading frozen Facciorusso-164 model & UQ bundle...")
def get_bundle() -> dict[str, Any]:
    """Load pre-trained bundle once per Streamlit server process (< 2s)."""
    return load_demo_bundle(DEFAULT_BUNDLE_PATH)


def _inject_academic_styles() -> None:
    """Apply clean light academic styling for executive presentations."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 2.8rem;
                padding-bottom: 1.5rem;
                max-width: 1440px;
            }
            .rc-header {
                border-bottom: 2px solid #E2E8F0;
                padding-bottom: 0.65rem;
                margin-bottom: 0.9rem;
            }
            .rc-title {
                font-size: 1.65rem;
                font-weight: 700;
                color: #0F172A;
                margin: 0;
                letter-spacing: -0.015em;
            }
            .rc-subtitle {
                font-size: 0.92rem;
                color: #475569;
                margin-top: 0.2rem;
            }
            .rc-card {
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 0.75rem 0.9rem;
                min-height: 102px;
            }
            .rc-card-label {
                font-size: 0.74rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #64748B;
                margin-bottom: 0.28rem;
            }
            .rc-card-value {
                font-size: 1.15rem;
                font-weight: 700;
                color: #0F172A;
                line-height: 1.25;
            }
            .rc-card-sub {
                font-size: 0.78rem;
                color: #475569;
                margin-top: 0.25rem;
                line-height: 1.3;
            }
            .badge-in {
                display: inline-block;
                background: #DCFCE7;
                color: #166534;
                border: 1px solid #86EFAC;
                padding: 0.14rem 0.52rem;
                border-radius: 999px;
                font-size: 0.85rem;
                font-weight: 700;
            }
            .badge-tail {
                display: inline-block;
                background: #FEF3C7;
                color: #92400E;
                border: 1px solid #FCD34D;
                padding: 0.14rem 0.52rem;
                border-radius: 999px;
                font-size: 0.85rem;
                font-weight: 700;
            }
            .badge-ood {
                display: inline-block;
                background: #FEE2E2;
                color: #991B1B;
                border: 1px solid #FCA5A5;
                padding: 0.14rem 0.52rem;
                border-radius: 999px;
                font-size: 0.85rem;
                font-weight: 700;
            }
            .rc-callout {
                background: #FFFBEB;
                border: 1px solid #FCD34D;
                border-left: 5px solid #D97706;
                border-radius: 6px;
                padding: 0.8rem 1rem;
                margin-top: 0.5rem;
                margin-bottom: 0.8rem;
                color: #451A03;
                font-size: 0.9rem;
                line-height: 1.45;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _build_curve_figure(
    curve_df: pd.DataFrame,
    target_key: str,
    y_title: str,
    chart_title: str,
    backbone: str,
    uq_method: str,
    coverage_pct: int,
    show_darendeli: bool,
    show_gpr: bool,
    show_extratrees: bool,
    lab_points: pd.DataFrame | None = None,
    y_range: tuple[float, float] | None = None,
) -> go.Figure:
    """Build a crisp, publication-grade Plotly chart for G/Gmax or Damping Ratio."""
    is_g = target_key == "g_gmax"
    pred_col = "G_Gmax_pred" if is_g else "D_pct_pred"
    lo_col = "G_Gmax_lo" if is_g else "D_pct_lo"
    hi_col = "G_Gmax_hi" if is_g else "D_pct_hi"
    fix_lo_col = "G_Gmax_fixed_lo" if is_g else "D_pct_fixed_lo"
    fix_hi_col = "G_Gmax_fixed_hi" if is_g else "D_pct_fixed_hi"
    dar_col = "Darendeli_G_Gmax" if is_g else "Darendeli_D"
    gpr_col = "GPR_G_Gmax" if is_g else "GPR_D_pct"
    et_col = "ExtraTrees_G_Gmax" if is_g else "ExtraTrees_D_pct"
    lab_col = "G_Gmax" if is_g else "Damping_Ratio_pct"

    gamma = curve_df["gamma_pct"].to_numpy()
    fig = go.Figure()
    val_fmt = ".3f" if is_g else ".2f"
    val_unit = "" if is_g else "%"

    band_label = (
        f"{coverage_pct}% Additive CQR"
        if "Additive" in uq_method
        else f"{coverage_pct}% Scaled CQR"
    )

    # Shaded conformal uncertainty band
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([gamma, gamma[::-1]]),
            y=np.concatenate([curve_df[hi_col].to_numpy(), curve_df[lo_col].to_numpy()[::-1]]),
            fill="toself",
            fillcolor="rgba(27, 79, 114, 0.16)",
            line={"color": "rgba(27, 79, 114, 0.0)"},
            hoverinfo="skip",
            name=band_label,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=gamma,
            y=curve_df[hi_col],
            mode="lines",
            line={"color": "rgba(27, 79, 114, 0.35)", "width": 1},
            name=f"{coverage_pct}% CQR Upper",
            hovertemplate=f"{coverage_pct}% CQR Upper: %{{y:{val_fmt}}}{val_unit}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=gamma,
            y=curve_df[lo_col],
            mode="lines",
            line={"color": "rgba(27, 79, 114, 0.35)", "width": 1},
            name=f"{coverage_pct}% CQR Lower",
            hovertemplate=f"{coverage_pct}% CQR Lower: %{{y:{val_fmt}}}{val_unit}<extra></extra>",
            showlegend=False,
        )
    )

    # Optional constant homoscedastic band overlay for visual contrast
    if fix_lo_col in curve_df.columns and fix_hi_col in curve_df.columns:
        fig.add_trace(
            go.Scatter(
                x=gamma,
                y=curve_df[fix_hi_col],
                mode="lines",
                line={"color": "#B45309", "width": 1.6, "dash": "dot"},
                name=f"{coverage_pct}% Fixed Homoscedastic Band",
                hovertemplate=f"{coverage_pct}% Fixed Upper: %{{y:{val_fmt}}}{val_unit}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=gamma,
                y=curve_df[fix_lo_col],
                mode="lines",
                line={"color": "#B45309", "width": 1.6, "dash": "dot"},
                name=f"{coverage_pct}% Fixed Band Lower",
                hovertemplate=f"{coverage_pct}% Fixed Lower: %{{y:{val_fmt}}}{val_unit}<extra></extra>",
                showlegend=False,
            )
        )

    # Analytical Darendeli (2001) baseline
    if show_darendeli and dar_col in curve_df.columns:
        fig.add_trace(
            go.Scatter(
                x=gamma,
                y=curve_df[dar_col],
                mode="lines",
                line={"color": "#475569", "width": 2.1, "dash": "dash"},
                name="Exact Darendeli (2001)",
                hovertemplate=f"Darendeli (2001): %{{y:{val_fmt}}}{val_unit}<extra></extra>",
            )
        )

    # Unconstrained Black-Box overlays
    if show_gpr and gpr_col in curve_df.columns:
        fig.add_trace(
            go.Scatter(
                x=gamma,
                y=curve_df[gpr_col],
                mode="lines",
                line={"color": "#DC2626", "width": 2.0, "dash": "dashdot"},
                name="GPR (Direct Black-Box)",
                hovertemplate=f"GPR: %{{y:{val_fmt}}}{val_unit}<extra></extra>",
            )
        )

    if show_extratrees and et_col in curve_df.columns:
        fig.add_trace(
            go.Scatter(
                x=gamma,
                y=curve_df[et_col],
                mode="lines",
                line={"color": "#D97706", "width": 1.9, "dash": "longdash"},
                name="ExtraTrees (Direct Black-Box)",
                hovertemplate=f"ExtraTrees: %{{y:{val_fmt}}}{val_unit}<extra></extra>",
            )
        )

    # Primary Physics-Residual + Total Isotonic prediction
    fig.add_trace(
        go.Scatter(
            x=gamma,
            y=curve_df[pred_col],
            mode="lines",
            line={"color": "#1B4F72", "width": 3.0},
            name=backbone,
            hovertemplate=f"PhysRes-TotalIso: %{{y:{val_fmt}}}{val_unit}<extra></extra>",
        )
    )

    # Unseen PoliTO RC real laboratory observations
    if lab_points is not None and not lab_points.empty:
        fig.add_trace(
            go.Scatter(
                x=lab_points["gamma_pct"],
                y=lab_points[lab_col],
                mode="markers",
                marker={
                    "color": "#0F172A",
                    "size": 8,
                    "symbol": "circle",
                    "line": {"color": "#FFFFFF", "width": 1.2},
                },
                name="Unseen PoliTO RC Lab Data",
                hovertemplate=f"PoliTO RC Lab: %{{y:{val_fmt}}}{val_unit}<extra></extra>",
            )
        )

    fig.update_layout(
        title={"text": chart_title, "font": {"size": 15, "color": "#0F172A"}, "y": 0.96},
        template="plotly_white",
        hovermode="x unified",
        height=465,
        margin={"l": 55, "r": 20, "t": 55, "b": 55},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.18,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
        xaxis={
            "title": "Cyclic Shear Strain γ (%)",
            "type": "log",
            "exponentformat": "power",
            "showgrid": True,
            "gridcolor": "#E2E8F0",
            "minor": {"showgrid": True, "gridcolor": "#F1F5F9"},
        },
        yaxis={
            "title": y_title,
            "range": list(y_range) if y_range is not None else None,
            "rangemode": "tozero" if y_range is None else None,
            "showgrid": True,
            "gridcolor": "#E2E8F0",
        },
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="RC/CTS Physics-Constrained Predictor",
        page_icon="📉",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_academic_styles()

    bundle = get_bundle()
    meta_info = bundle["metadata"]
    polito_map = bundle["polito_specimens"]

    st.markdown(
        f"""
        <div class="rc-header">
            <div class="rc-title">Physics-Constrained Dynamic Soil Curve Predictor (RC / CTS)</div>
            <div class="rc-subtitle">
                Trained strictly on empirical <b>Facciorusso ({meta_info['n_specimens']} specimens; {meta_info['n_g_gmax_points']:,} G/G<sub>max</sub>, {meta_info['n_damping_measured_points']:,} measured D pts)</b>
                &nbsp;|&nbsp; Site-disjoint Conformal UQ &nbsp;|&nbsp; Zero-retraining PoliTO RC validation
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # Left Sidebar Controls
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Soil & Specimen Inputs")
        input_mode = st.radio(
            "Input Mode",
            options=("Custom Soil Parameters", "Live Unseen Lab Specimen (PoliTO RC)"),
            index=0,
        )

        selected_sid: str | None = None
        if input_mode == "Live Unseen Lab Specimen (PoliTO RC)":
            sid_options = list(polito_map.keys())
            selected_sid = st.selectbox(
                "Select Unseen PoliTO RC Specimen",
                options=sid_options,
                format_func=lambda k: polito_map[k]["label"],
            )
            s_meta = polito_map[selected_sid]["metadata"]
            pi_pct = float(s_meta["PI_pct"])
            ll_pct = float(s_meta["LL_pct"])
            p_eff_kpa = float(s_meta["p_eff_kpa"])
            density_mg_m3 = float(s_meta["Density_Mg_m3"])
            depth_m = float(s_meta["depth_m"])

            st.info(
                f"**{s_meta['Soil_material']}** ({s_meta['Municipality']})\n\n"
                f"- `PI`: **{pi_pct:.1f}%** | `LL`: **{ll_pct:.1f}%**\n"
                f"- `p'`: **{p_eff_kpa:.1f} kPa** | `ρ`: **{density_mg_m3:.2f} Mg/m³**\n"
                f"- `Depth z`: **{depth_m:.1f} m** | `D_method`: **{s_meta['D_method_code']}** ({s_meta['n_points']} pts)"
            )
        else:
            pi_pct = st.slider("Plasticity Index PI (%)", min_value=0.0, max_value=120.0, value=24.0, step=0.5)
            ll_pct = st.slider("Liquid Limit LL (%)", min_value=15.0, max_value=200.0, value=45.0, step=0.5)
            p_eff_kpa = st.slider(
                "Mean Effective Confining Stress p' (kPa)",
                min_value=10.0,
                max_value=1000.0,
                value=200.0,
                step=5.0,
            )
            density_mg_m3 = st.slider(
                "Bulk Density ρ (Mg/m³)",
                min_value=1.10,
                max_value=2.40,
                value=2.00,
                step=0.01,
            )
            depth_m = st.slider("Sample Depth z (m)", min_value=0.5, max_value=100.0, value=11.3, step=0.5)

        with st.expander("Strain Grid Settings", expanded=False):
            gamma_min_pct = st.select_slider(
                "Min Strain γ_min (%)",
                options=[1e-4, 2e-4, 5e-4, 1e-3],
                value=1e-4,
                format_func=lambda v: f"{v:.0e}%",
            )
            gamma_max_pct = st.select_slider(
                "Max Strain γ_max (%)",
                options=[0.1, 0.25, 0.5, 1.0],
                value=1.0,
                format_func=lambda v: f"{v:.2g}%",
            )
            n_points = st.number_input("Log-spaced Grid Points", min_value=20, max_value=80, value=40, step=5)

        st.divider()
        st.header("Model & Conformal UQ")
        backbone = st.selectbox(
            "Backbone Predictor",
            options=list(PRIMARY_BACKBONES),
            index=0,
        )
        uq_method = st.selectbox(
            "Conformal UQ Method",
            options=list(UQ_METHODS),
            index=0,
            help="Scaled CQR adapts interval width to strain heteroscedasticity; Additive CQR is robust for heavy-tailed 95% Damping.",
        )
        coverage_label = st.radio(
            "Nominal Coverage Level",
            options=("95%", "68%"),
            index=0,
            horizontal=True,
        )
        coverage_pct = int(coverage_label.rstrip("%"))

        st.markdown("**Live Comparison Baselines**")
        show_darendeli = st.checkbox("Exact Darendeli (2001)", value=True)
        show_gpr = st.checkbox("Show Unconstrained Black-Box (GPR — R0 Mirage)", value=False)
        show_extratrees = st.checkbox("Show Unconstrained Tree (ExtraTrees)", value=False)

    # ------------------------------------------------------------------
    # Run Inference
    # ------------------------------------------------------------------
    if selected_sid is not None:
        res = evaluate_on_polito_specimen(
            bundle=bundle,
            specimen_id=selected_sid,
            backbone=backbone,
            uq_method=uq_method,
            coverage_pct=coverage_pct,
            gamma_min_pct=float(gamma_min_pct),
            gamma_max_pct=float(gamma_max_pct),
            n_points=int(n_points),
            include_gpr=show_gpr,
            include_extratrees=show_extratrees,
        )
        lab_points: pd.DataFrame | None = res["lab_points"]
    else:
        res = predict_soil_curves(
            bundle=bundle,
            pi_pct=pi_pct,
            ll_pct=ll_pct,
            p_eff_kpa=p_eff_kpa,
            density_mg_m3=density_mg_m3,
            depth_m=depth_m,
            backbone=backbone,
            uq_method=uq_method,
            coverage_pct=coverage_pct,
            gamma_min_pct=float(gamma_min_pct),
            gamma_max_pct=float(gamma_max_pct),
            n_points=int(n_points),
            include_gpr=show_gpr,
            include_extratrees=show_extratrees,
        )
        lab_points = None

    curve_df: pd.DataFrame = res["curve_df"]
    guardrail = res["guardrail"]
    mono = res["monotonicity"]

    # ------------------------------------------------------------------
    # Top Status Strip (4 Metric Cards)
    # ------------------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        if guardrail["is_ood"]:
            badge_html = '<span class="badge-ood">OOD Extrapolation Warning</span>'
            detail = "; ".join(guardrail["ood_messages"])
        elif guardrail["is_tail_warning"]:
            badge_html = '<span class="badge-tail">Near-Boundary (P05–P95 Tail)</span>'
            detail = "; ".join(guardrail["tail_messages"])
        else:
            badge_html = '<span class="badge-in">In-Domain</span>'
            detail = "All inputs inside Facciorusso P05–P95 core."
        st.markdown(
            f"""
            <div class="rc-card">
                <div class="rc-card-label">Domain Status</div>
                <div>{badge_html}</div>
                <div class="rc-card-sub">{detail}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        bb_g = mono["backbone"]["g_gmax"]["pred_violated_pairs"]
        bb_d = mono["backbone"]["damping"]["pred_violated_pairs"]
        bb_lo_g = mono["backbone"]["g_gmax"]["lo_violated_pairs"]
        bb_hi_d = mono["backbone"]["damping"]["hi_violated_pairs"]
        bb_tot = bb_g + bb_d + bb_lo_g + bb_hi_d
        ov_parts: list[str] = []
        for ov in ("GPR", "ExtraTrees"):
            if ov in mono:
                v_g = mono[ov]["g_gmax"]["violated_pairs"]
                v_d = mono[ov]["damping"]["violated_pairs"]
                ov_parts.append(f"{ov}: {v_g + v_d} pair violations (G:{v_g}, D:{v_d})")
        ov_text = " | ".join(ov_parts) if ov_parts else "Enable GPR/ExtraTrees to inspect zig-zags."
        st.markdown(
            f"""
            <div class="rc-card">
                <div class="rc-card-label">Strain Monotonicity</div>
                <div class="rc-card-value">{'0.00%' if bb_tot == 0 else 'Check'} Violations (PhysRes-TotalIso)</div>
                <div class="rc-card-sub">{ov_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        gamma_r = res["gamma_r_pct"]
        gamma_r_str = f"{gamma_r:.4f}%" if np.isfinite(gamma_r) else "N/A"
        d_min_str = f"{res['d_min_pct']:.2f}%"
        st.markdown(
            f"""
            <div class="rc-card">
                <div class="rc-card-label">Key Curve Parameters</div>
                <div class="rc-card-value">&gamma;<sub>r</sub> = {gamma_r_str} &nbsp;|&nbsp; D<sub>min</sub> = {d_min_str}</div>
                <div class="rc-card-sub">Reference strain at G/G<sub>max</sub> = 0.5 &amp; D at &gamma;<sub>min</sub></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        if "lab_metrics" in res:
            lm = res["lab_metrics"]
            st.markdown(
                f"""
                <div class="rc-card">
                    <div class="rc-card-label">Live PoliTO RC Validation ({lm['n_points']} pts)</div>
                    <div class="rc-card-value">MAE: {lm['g_mae']:.3f} (G) | {lm['d_mae']:.2f}% (D)</div>
                    <div class="rc-card-sub">Empirical PICP: <b>{lm['g_picp_pct']:.0f}%</b> (G/G<sub>max</sub>), <b>{lm['d_picp_pct']:.0f}%</b> (D)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            cal_g = bundle["uq_calibrators"]["g_gmax"][str(coverage_pct)]
            st.markdown(
                f"""
                <div class="rc-card">
                    <div class="rc-card-label">Conformal UQ Regime</div>
                    <div class="rc-card-value">{coverage_pct}% {uq_method.split(' ')[0]}</div>
                    <div class="rc-card-sub">80/20 Site-Disjoint Cal ({cal_g['n_cal_sites']} cal sites, {cal_g['n_cal_specimens']} curves)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Side-by-Side Interactive Plotly Charts
    # ------------------------------------------------------------------
    left_col, right_col = st.columns(2)
    with left_col:
        fig_g = _build_curve_figure(
            curve_df=curve_df,
            target_key="g_gmax",
            y_title="Normalized Shear Modulus G / Gmax",
            chart_title="Modulus Reduction: G/Gmax vs. γ",
            backbone=backbone,
            uq_method=uq_method,
            coverage_pct=coverage_pct,
            show_darendeli=show_darendeli,
            show_gpr=show_gpr,
            show_extratrees=show_extratrees,
            lab_points=lab_points,
            y_range=(0.0, 1.05),
        )
        st.plotly_chart(fig_g, width="stretch")

    with right_col:
        fig_d = _build_curve_figure(
            curve_df=curve_df,
            target_key="damping",
            y_title="Damping Ratio D (%)",
            chart_title="Damping Ratio: D (%) vs. γ",
            backbone=backbone,
            uq_method=uq_method,
            coverage_pct=coverage_pct,
            show_darendeli=show_darendeli,
            show_gpr=show_gpr,
            show_extratrees=show_extratrees,
            lab_points=lab_points,
            y_range=None,
        )
        st.plotly_chart(fig_d, width="stretch")

    # ------------------------------------------------------------------
    # Operational Engineering Boundary Callout Box
    # ------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="rc-callout">
            <b>Operational Engineering Boundary:</b> {OPERATIONAL_BOUNDARY_NOTE}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # Export Section
    # ------------------------------------------------------------------
    export_cols = [c for c in EXPORT_BASE_COLUMNS if c in curve_df.columns]
    export_df = curve_df[export_cols].copy()

    exp_col, btn_col = st.columns([2.8, 1.2])
    with exp_col:
        with st.expander("Preview Generated Curve Table (DEEPSOIL / Site-Response Ready)", expanded=False):
            st.dataframe(export_df, width="stretch", hide_index=True)

    with btn_col:
        file_tag = selected_sid.lower() if selected_sid else f"pi{pi_pct:.0f}_p{p_eff_kpa:.0f}"
        st.download_button(
            label="Download CSV (DEEPSOIL)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"rc_curves_{file_tag}.csv",
            mime="text/csv",
            width="stretch",
        )


if __name__ == "__main__":
    main()
