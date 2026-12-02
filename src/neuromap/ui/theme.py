"""Shared Streamlit theme and stable workspace state."""

from __future__ import annotations

import streamlit as st


def apply_theme(light_mode: bool = False) -> None:
    if light_mode:
        background = "#F3F7FA"
        panel = "#FFFFFF"
        text = "#0F172A"
        muted = "#334155"
        border = "#C4D0DC"
        accent = "#0E7490"
        accent_foreground = "#FFFFFF"
    else:
        background = "#090D14"
        panel = "#141F30"
        text = "#F8FAFC"
        muted = "#CBD5E1"
        border = "#3B4B62"
        accent = "#67E8F9"
        accent_foreground = "#090D14"

    st.markdown(
        f"""
        <style>
        :root {{
          --nm-bg: {background};
          --nm-panel: {panel};
          --nm-text: {text};
          --nm-muted: {muted};
          --nm-border: {border};
          --nm-accent: {accent};
          --nm-accent-foreground: {accent_foreground};
        }}
        .stApp, [data-testid="stAppViewContainer"] {{
          background: var(--nm-bg);
          color: var(--nm-text);
        }}
        [data-testid="stHeader"] {{ background: var(--nm-bg); }}
        [data-testid="stSidebar"] {{
          background: var(--nm-panel);
          color: var(--nm-text);
          border-right: 1px solid var(--nm-border);
        }}
        [data-testid="stSidebar"] *,
        [data-testid="stSidebarNavLink"],
        [data-testid="stSidebarNavLink"] * {{
          color: var(--nm-text) !important;
        }}
        [data-testid="stAppViewContainer"] .main .block-container {{
          max-width: 1680px;
          padding: 1.1rem 1.35rem 2rem;
        }}
        h1, h2, h3, h4, p, label {{ color: var(--nm-text); }}
        .stApp [data-testid="stMarkdownContainer"] p {{
          font-size: 0.96rem;
          line-height: 1.55;
        }}
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] *,
        [data-baseweb="select"] [role="combobox"],
        [data-baseweb="select"] [role="option"],
        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea {{
          color: var(--nm-text) !important;
        }}
        [data-testid="stSelectbox"] [role="group"],
        [data-testid="stTextInput"] [role="group"],
        [data-testid="stNumberInput"] [role="group"],
        [data-testid="stTextArea"] [role="group"],
        [data-testid="stFileUploaderDropzone"] {{
          background: var(--nm-panel) !important;
          border-color: var(--nm-border) !important;
          color: var(--nm-text) !important;
        }}
        [data-testid="stSelectbox"] [role="combobox"],
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextArea"] textarea,
        [role="option"],
        [role="listbox"] {{
          color: var(--nm-text) !important;
        }}
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-tertiary"],
        [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"],
        [data-testid="stDownloadButton"] > button {{
          background: var(--nm-panel) !important;
          border-color: var(--nm-border) !important;
          color: var(--nm-text) !important;
        }}
        [data-testid="stButtonGroup"] button {{
          background: var(--nm-panel);
          border-color: var(--nm-border);
          color: var(--nm-text) !important;
        }}
        [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stButtonGroup"] button[aria-checked="true"] {{
          background: var(--nm-accent) !important;
          color: var(--nm-accent-foreground) !important;
        }}
        [data-testid="stMarkdownContainer"] a {{
          color: var(--nm-accent);
        }}
        [data-testid="stCaptionContainer"], .nm-muted {{
          color: var(--nm-muted);
          font-weight: 500;
        }}
        [data-testid="stCaptionContainer"] p {{
          color: var(--nm-muted);
        }}
        [data-testid="stMetric"], [data-testid="stExpander"],
        [data-testid="stVerticalBlockBorderWrapper"] {{
          border-color: var(--nm-border);
          border-radius: 10px;
        }}
        [data-testid="stMetric"] {{
          background: var(--nm-panel);
          padding: 0.65rem 0.8rem;
        }}
        [data-testid="stMetricValue"] {{ color: var(--nm-text); }}
        [data-testid="stMetricLabel"] {{ color: var(--nm-muted); }}
        [data-testid="stAlert"] {{ border-radius: 8px; }}
        .nm-banner {{
          border: 1px solid var(--nm-border);
          border-left: 3px solid var(--nm-accent);
          background: var(--nm-panel);
          color: var(--nm-muted);
          border-radius: 8px;
          padding: 0.65rem 0.85rem;
          margin: 0.25rem 0 0.9rem;
          font-size: 0.88rem;
        }}
        .nm-kicker {{
          color: var(--nm-accent);
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.12em;
          text-transform: uppercase;
          margin-bottom: 0.25rem;
        }}
        .nm-panel-title {{
          color: var(--nm-text);
          font-size: 0.92rem;
          font-weight: 650;
          padding: 0 0 0.35rem;
          border-bottom: 1px solid var(--nm-border);
          margin-bottom: 0.45rem;
        }}
        .nm-view-label {{
          color: var(--nm-muted);
          font-size: 0.72rem;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          margin: 0.15rem 0 0.35rem;
        }}
        .stButton > button, [data-testid="stDownloadButton"] > button {{
          border-color: var(--nm-border);
          border-radius: 7px;
          font-weight: 600;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_workspace_state() -> None:
    defaults = {
        "nm_light_mode": False,
        "nm_label_mode": "Full Labels",
        "nm_selected_structure": "frontal_lobe",
        "nm_revealed_structure": False,
        "nm_show_reference": True,
        "nm_show_ai_mask": False,
        "nm_isolate_mask": False,
        "nm_mask_layer": "Off",
        "nm_overlay_opacity": 0.65,
        "nm_3d_camera_reset": 0,
        "nm_window_percent": 100,
        "nm_level_offset": 0,
        "nm_zoom": 1.0,
        "nm_modality": "FLAIR",
        "nm_study_source": "Validation demo",
        "nm_compare_fraction": 0.5,
        "nm_compare_modality": "FLAIR",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
