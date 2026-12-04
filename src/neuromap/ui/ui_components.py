"""Reusable editorial UI components for NeuroMap AI."""

from __future__ import annotations

import html
from typing import Sequence

import numpy as np
import plotly.graph_objects as go
import streamlit as st

_WAVE_ICON_SVG = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
     stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M2 12h3l2.5-6 4 12 3-8 2.5 2H22"/>
</svg>
""".strip()

_SLIDERS_ICON_SVG = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <line x1="4" y1="21" x2="4" y2="14"/>
  <line x1="4" y1="10" x2="4" y2="3"/>
  <line x1="12" y1="21" x2="12" y2="12"/>
  <line x1="12" y1="8" x2="12" y2="3"/>
  <line x1="20" y1="21" x2="20" y2="16"/>
  <line x1="20" y1="12" x2="20" y2="3"/>
  <line x1="1" y1="14" x2="7" y2="14"/>
  <line x1="9" y1="8" x2="15" y2="8"/>
  <line x1="17" y1="16" x2="23" y2="16"/>
</svg>
""".strip()

_CHECK_BOLT_SVG = """
<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor"
     stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <polyline points="20 6 9 17 4 12"/>
</svg>
""".strip()

_BOLT_SVG = """
<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
  <path d="M13 2L4 14h7l-1 8 9-12h-7l1-8z"/>
</svg>
""".strip()


def render_top_navbar(
    brand_title: str = "NeuroMap",
    brand_accent: str = "AI",
    status_text: str = "4-Channel MRI · Local",
) -> None:
    """Render the custom flex top bar replacing the default Streamlit header."""
    safe_title = html.escape(brand_title)
    safe_accent = html.escape(brand_accent)
    safe_status = html.escape(status_text)
    st.markdown(
        f"""
        <nav class="nm-topbar" aria-label="Primary navigation">
          <div class="nm-topbar-brand">
            <span class="nm-brand-badge">{_WAVE_ICON_SVG}</span>
            <span class="nm-brand-wordmark">{safe_title} <span>{safe_accent}</span></span>
          </div>
          <div class="nm-topbar-right">
            <span class="nm-status-pill">
              <span class="nm-status-dot"></span>
              {safe_status}
            </span>
            <span class="nm-icon-circle-btn" title="Workspace controls in sidebar" aria-label="Workspace settings">
              {_SLIDERS_ICON_SVG}
            </span>
          </div>
        </nav>
        """,
        unsafe_allow_html=True,
    )


def build_3d_brain_figure(
    scan: dict | None = None,
    ai_mask: np.ndarray | None = None,
) -> go.Figure:
    """Build a transparent-background Plotly 3D brain visualization for the hero stage."""
    traces: list[go.BaseTraceType] = []

    if scan is not None and "volume" in scan:
        volume = scan["volume"]
        flair = np.asarray(volume[..., 3], dtype=np.float32)
        step = max(1, int(max(flair.shape) // 34))
        sub = flair[::step, ::step, ::step]
        finite = sub[np.isfinite(sub) & (sub > 0)]
        if finite.size:
            threshold = float(np.percentile(finite, 28))
            coords = np.argwhere(sub > threshold)
            if coords.shape[0] > 4200:
                stride = max(1, coords.shape[0] // 4200)
                coords = coords[::stride]
            intensities = sub[coords[:, 0], coords[:, 1], coords[:, 2]]
            traces.append(
                go.Scatter3d(
                    x=coords[:, 0],
                    y=coords[:, 1],
                    z=coords[:, 2],
                    mode="markers",
                    marker={
                        "size": 3.1,
                        "color": intensities,
                        "colorscale": [
                            [0.0, "rgba(148, 163, 184, 0.38)"],
                            [0.5, "rgba(51, 65, 85, 0.58)"],
                            [1.0, "rgba(15, 23, 42, 0.85)"],
                        ],
                        "opacity": 0.62,
                    },
                    hoverinfo="skip",
                    name="Brain Volume",
                )
            )
        if ai_mask is not None:
            mask_sub = np.asarray(ai_mask[::step, ::step, ::step], dtype=bool)
            mask_coords = np.argwhere(mask_sub)
            if mask_coords.shape[0] > 2200:
                stride = max(1, mask_coords.shape[0] // 2200)
                mask_coords = mask_coords[::stride]
            if mask_coords.size:
                traces.append(
                    go.Scatter3d(
                        x=mask_coords[:, 0],
                        y=mask_coords[:, 1],
                        z=mask_coords[:, 2],
                        mode="markers",
                        marker={
                            "size": 4.2,
                            "color": "#0D9488",
                            "opacity": 0.94,
                        },
                        hoverinfo="skip",
                        name="AI Estimate",
                    )
                )

    if not traces:
        # Smooth anatomical dual-hemisphere cortical surface with topographic contours.
        u = np.linspace(0, np.pi, 48)
        v = np.linspace(0, 2 * np.pi, 64)
        uu, vv = np.meshgrid(u, v)
        for sign in (-1.0, 1.0):
            # Subtle organic cortical undulation + frontal/occipital tapering
            taper = 1.0 - 0.14 * np.sin(vv)
            gyri = 1.0 + 0.025 * np.sin(5 * uu + 2 * vv) * np.cos(4 * vv - uu)
            x = sign * (0.56 + 0.48 * np.sin(uu) * np.cos(vv) * gyri)
            if sign < 0:
                x = np.minimum(x, -0.04)
            else:
                x = np.maximum(x, 0.04)
            y = 1.32 * np.sin(uu) * np.sin(vv) * taper * gyri
            z = 0.90 * np.cos(uu) * gyri
            # Smooth height-based shading instead of noisy checkerboard
            shading = 0.5 * (z + 1.0)
            traces.append(
                go.Surface(
                    x=x,
                    y=y,
                    z=z,
                    surfacecolor=shading,
                    colorscale=[
                        [0.0, "#64748B"],
                        [0.5, "#CBD5E1"],
                        [1.0, "#F8FAFC"],
                    ],
                    showscale=False,
                    opacity=0.96,
                    hoverinfo="skip",
                    contours={
                        "z": {
                            "show": True,
                            "usecolormap": False,
                            "color": "rgba(13, 148, 136, 0.26)",
                            "width": 1,
                        }
                    },
                    lighting={"ambient": 0.65, "diffuse": 0.85, "specular": 0.35, "roughness": 0.45},
                )
            )

    fig = go.Figure(data=traces)
    no_axis = {
        "visible": False,
        "showgrid": False,
        "zeroline": False,
        "showbackground": False,
    }
    fig.update_layout(
        height=315,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        scene={
            "xaxis": no_axis,
            "yaxis": no_axis,
            "zaxis": no_axis,
            "bgcolor": "rgba(0,0,0,0)",
            "aspectmode": "data",
            "camera": {"eye": {"x": 1.45, "y": -1.45, "z": 0.85}},
        },
    )
    return fig


def build_statistics_spline_figure(
    labels: Sequence[str],
    values: Sequence[float],
    active_index: int = -1,
) -> go.Figure:
    """Build the smooth coral-red spline area chart for the floating stats card."""
    x_list = list(labels)
    y_list = [float(v) for v in values]
    if not x_list:
        x_list = ["T1", "T1ce", "T2", "FLAIR"]
        y_list = [0.68, 0.79, 0.74, 0.88]

    idx = active_index if -len(x_list) <= active_index < len(x_list) else len(x_list) - 1

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_list,
            y=y_list,
            mode="lines",
            line={"color": "#0D9488", "width": 3, "shape": "spline", "smoothing": 1.15},
            fill="tozeroy",
            fillcolor="rgba(13, 148, 136, 0.16)",
            hovertemplate="%{x}: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[x_list[idx]],
            y=[y_list[idx]],
            mode="markers",
            marker={
                "size": 11,
                "color": "#FFFFFF",
                "line": {"color": "#0F172A", "width": 3.5},
            },
            hoverinfo="skip",
        )
    )

    y_min = min(y_list)
    y_max = max(y_list)
    pad = max((y_max - y_min) * 0.25, 0.08)

    fig.update_layout(
        height=155,
        margin={"l": 6, "r": 6, "t": 8, "b": 22},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        xaxis={
            "showgrid": False,
            "zeroline": False,
            "showline": False,
            "tickfont": {"color": "#334155", "size": 11, "family": "Inter"},
            "fixedrange": True,
        },
        yaxis={
            "visible": False,
            "showgrid": False,
            "zeroline": False,
            "range": [max(0.0, y_min - pad), y_max + pad * 0.6],
            "fixedrange": True,
        },
    )
    return fig


def render_hero_section(
    watermark_text: str = "MAP YOUR BRAIN",
    subtitle_text: str = (
        "Multiplanar T1, T1ce, T2, and FLAIR MRI workspace with real-time "
        "3D cortical exploration and volumetric segmentation."
    ),
    kicker_text: str = "NEUROMAP AI · CORTICAL WORKSPACE",
    scan: dict | None = None,
    ai_mask: np.ndarray | None = None,
    stats_title: str = "Your Statistics",
    stats_subtitle: str = "Validation Dice progression",
    stats_kpi: str = "0.86",
    stats_delta: str = "3D U-Net",
    stats_labels: Sequence[str] = ("Ep 10", "Ep 20", "Ep 30", "Ep 40", "Ep 50"),
    stats_values: Sequence[float] = (0.64, 0.73, 0.79, 0.83, 0.86),
) -> None:
    """Render the full-width watermark header, centered 3D brain, and floating stats card."""
    safe_watermark = html.escape(watermark_text)
    safe_subtitle = html.escape(subtitle_text)
    safe_kicker = html.escape(kicker_text)

    st.markdown(
        f'<div class="nm-hero-watermark" aria-hidden="true">{safe_watermark}</div>',
        unsafe_allow_html=True,
    )

    left_col, center_col, right_col = st.columns(
        (0.95, 1.45, 1.15),
        gap="medium",
        vertical_alignment="center",
    )

    with left_col:
        st.markdown(
            f"""
            <div class="nm-hero-subtitle-block">
              <div class="nm-hero-kicker">
                <span class="nm-status-dot"></span>
                {safe_kicker}
              </div>
              <p class="nm-hero-subtitle">{safe_subtitle}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with center_col:
        st.plotly_chart(
            build_3d_brain_figure(scan, ai_mask),
            key="nm_hero_brain_3d",
            config={"displayModeBar": False, "scrollZoom": False},
            width="stretch",
        )
        st.markdown('<div class="nm-brain-shadow" aria-hidden="true"></div>', unsafe_allow_html=True)

    with right_col:
        with st.container(key="nm_stats_card"):
            st.markdown(
                f"""
                <div class="nm-stats-header">
                  <div>
                    <div class="nm-stats-title">{html.escape(stats_title)}</div>
                    <div class="nm-stats-sub">{html.escape(stats_subtitle)}</div>
                  </div>
                  <span class="nm-stats-arrow" aria-hidden="true">&rarr;</span>
                </div>
                <div class="nm-stats-kpi-row">
                  <span class="nm-stats-kpi">{html.escape(stats_kpi)}</span>
                  <span class="nm-stats-delta">{html.escape(stats_delta)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_statistics_spline_figure(stats_labels, stats_values),
                key="nm_hero_stats_spline",
                config={"displayModeBar": False, "staticPlot": False},
                width="stretch",
            )


def render_pipeline_stepper(
    steps: Sequence[tuple[str, str]],
    title: str = "Your Progress Today",
    right_label: str = "",
) -> None:
    """Render a horizontal milestone stepper bar with coral-red completed track."""
    nodes_html: list[str] = []
    for index, (label, state) in enumerate(steps, start=1):
        safe_label = html.escape(label)
        if state == "done":
            icon = _CHECK_BOLT_SVG
        elif state == "active":
            icon = _BOLT_SVG
        else:
            icon = str(index)
        aria = ' aria-current="step"' if state == "active" else ""
        nodes_html.append(
            f'<div class="nm-step-item nm-step-item--{state}"{aria}>'
            f'  <span class="nm-step-node">{icon}</span>'
            f'  <span class="nm-step-label">{safe_label}</span>'
            f'</div>'
        )

    right_html = (
        f'<span class="nm-stepper-meta">{html.escape(right_label)}</span>'
        if right_label
        else ""
    )
    st.markdown(
        f"""
        <div class="nm-stepper-wrap" aria-label="{html.escape(title)}">
          <div class="nm-stepper-title">
            <span>{html.escape(title)}</span>
            {right_html}
          </div>
          <div class="nm-stepper-track" role="list">
            {''.join(nodes_html)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
