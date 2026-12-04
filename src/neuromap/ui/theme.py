"""Shared Streamlit theme and stable workspace state."""

from __future__ import annotations

import streamlit as st


def apply_theme(light_mode: bool = True) -> None:
    if light_mode:
        background = "#F2F8F7"
        panel = "#FFFFFF"
        text = "#14323A"
        muted = "#527078"
        border = "#D5E4E2"
        accent = "#087F75"
        accent_foreground = "#FFFFFF"
        accent_soft = "#E5F4F1"
        shadow = "0 8px 24px rgba(20, 50, 58, 0.045)"
    else:
        background = "#0B1C20"
        panel = "#112A30"
        text = "#EDF7F5"
        muted = "#A9C3C6"
        border = "#2D4A50"
        accent = "#52D0B7"
        accent_foreground = "#08241F"
        accent_soft = "#193D3D"
        shadow = "0 8px 24px rgba(0, 0, 0, 0.16)"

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
          --nm-accent-soft: {accent_soft};
          --nm-shadow: {shadow};
        }}
        .stApp, [data-testid="stAppViewContainer"] {{
          background: var(--nm-bg);
          color: var(--nm-text);
          font-family: "Segoe UI", "Aptos", system-ui, sans-serif;
          font-size: 15px;
          letter-spacing: 0.005em;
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
        [data-testid="stSidebarNavLink"][aria-current="page"] {{
          background: var(--nm-accent-soft);
          border-radius: 0.65rem;
          font-weight: 700;
        }}
        [data-testid="stSidebarNavLink"][aria-current="page"] * {{
          color: var(--nm-accent) !important;
        }}
        [data-testid="stAppViewContainer"] .main .block-container {{
          max-width: 1680px;
          padding: 1.5rem 1.6rem 2.5rem;
        }}
        h1, h2, h3, h4, label {{ color: var(--nm-text); }}
        .stApp h1 {{
          font-size: clamp(1.8rem, 3vw, 2.35rem);
          font-weight: 740;
          letter-spacing: -0.035em;
          line-height: 1.15;
          margin: 0.15rem 0 0.65rem;
        }}
        .stApp h2 {{
          font-size: 1.5rem;
          font-weight: 700;
          letter-spacing: -0.02em;
          line-height: 1.25;
          margin: 1.4rem 0 0.55rem;
        }}
        .stApp h3, .stApp h4 {{
          font-weight: 680;
          letter-spacing: -0.01em;
          line-height: 1.35;
        }}
        .stApp p, .stApp li {{
          color: var(--nm-text);
          line-height: 1.65;
        }}
        .stApp [data-testid="stMarkdownContainer"] p {{
          font-size: 0.98rem;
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
        [data-testid="stBaseButton-primary"] {{
          background: var(--nm-accent) !important;
          border-color: var(--nm-accent) !important;
          color: var(--nm-accent-foreground) !important;
          font-weight: 700;
        }}
        [data-testid="stButtonGroup"] button {{
          background: var(--nm-panel);
          border-color: var(--nm-border);
          color: var(--nm-text) !important;
        }}
        [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stButtonGroup"] button[aria-checked="true"] {{
          background: var(--nm-accent) !important;
          border-color: var(--nm-accent) !important;
          color: var(--nm-accent-foreground) !important;
        }}
        [data-testid="stCheckbox"] label:has(input[role="switch"]:checked) > div:first-of-type {{
          background: var(--nm-accent) !important;
        }}
        [data-testid="stCheckbox"] label:has(input[role="switch"]:not(:checked)) > div:first-of-type {{
          background: var(--nm-border) !important;
        }}
        [data-testid="stCheckbox"] label:has(input[role="switch"]) > div:first-of-type > div {{
          background: #FFFFFF !important;
        }}
        [data-testid="stMultiSelectTagsContainer"] [data-tag] {{
          background: var(--nm-accent-soft) !important;
          border: 1px solid var(--nm-border) !important;
          border-radius: 0.45rem;
          color: var(--nm-text) !important;
        }}
        [data-testid="stMultiSelectTagsContainer"] [data-tag] button {{
          color: var(--nm-accent) !important;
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
          border-radius: 12px;
        }}
        [data-testid="stMetric"] {{
          background: var(--nm-panel);
          padding: 0.8rem 0.95rem;
          box-shadow: var(--nm-shadow);
        }}
        [data-testid="stMetricValue"] {{ color: var(--nm-text); }}
        [data-testid="stMetricLabel"] {{ color: var(--nm-muted); }}
        [data-testid="stAlert"] {{
          border-radius: 10px;
          line-height: 1.55;
        }}
        .nm-banner {{
          border: 1px solid var(--nm-border);
          border-left: 4px solid var(--nm-accent);
          background: var(--nm-accent-soft);
          color: var(--nm-muted);
          border-radius: 10px;
          padding: 0.8rem 1rem;
          margin: 0.35rem 0 1.1rem;
          font-size: 0.92rem;
          line-height: 1.6;
        }}
        .nm-kicker {{
          color: var(--nm-accent);
          font-size: 0.74rem;
          font-weight: 700;
          letter-spacing: 0.14em;
          text-transform: uppercase;
          margin-bottom: 0.35rem;
        }}
        .nm-kicker--workspace {{
          font-size: 0.82rem;
        }}
        .nm-panel-title {{
          color: var(--nm-text);
          font-size: 0.96rem;
          font-weight: 700;
          padding: 0 0 0.45rem;
          border-bottom: 1px solid var(--nm-border);
          margin-bottom: 0.55rem;
        }}
        .nm-view-label {{
          color: var(--nm-muted);
          font-size: 0.74rem;
          font-weight: 650;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          margin: 0.15rem 0 0.35rem;
        }}
        .stButton > button, [data-testid="stDownloadButton"] > button {{
          border-color: var(--nm-border);
          border-radius: 9px;
          font-weight: 600;
          transition: border-color 120ms ease, box-shadow 120ms ease;
        }}
        .stButton > button:focus-visible,
        [data-testid="stDownloadButton"] > button:focus-visible {{
          outline: 3px solid var(--nm-accent);
          outline-offset: 2px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_workspace_state() -> None:
    defaults = {
        "nm_light_mode": True,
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
