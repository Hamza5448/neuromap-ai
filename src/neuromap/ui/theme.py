"""Shared Streamlit theme and workspace state for NeuroMap AI."""

from __future__ import annotations

import streamlit as st


def apply_theme(light_mode: bool = True) -> None:
    """Inject the high-contrast clinical-AI theme into the Streamlit app."""
    del light_mode
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

        :root {
          --nm-bg: #F1F5F9;
          --nm-surface: #FFFFFF;
          --nm-surface-soft: #F8FAFC;
          --nm-border: #CBD5E1;
          --nm-border-light: #E2E8F0;
          --nm-ink: #0F172A;
          --nm-ink-secondary: #334155;
          --nm-muted: #475569;
          --nm-track: #CBD5E1;
          --nm-accent: #0D9488;
          --nm-accent-hover: #0F766E;
          --nm-accent-soft: rgba(13, 148, 136, 0.12);
          --nm-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
          --nm-shadow-hover: 0 12px 28px rgba(15, 23, 42, 0.10);
          --nm-font-sans: "Inter", system-ui, -apple-system, sans-serif;
          --nm-font-display: "Space Grotesk", "Inter", system-ui, sans-serif;
        }

        /* Hide default Streamlit chrome */
        #MainMenu,
        header[data-testid="stHeader"],
        footer,
        [data-testid="stToolbar"],
        [data-testid="stDecoration"] {
          display: none !important;
          visibility: hidden !important;
          height: 0 !important;
        }

        /* Clean Slate Canvas with Subtle Ambient Gradients */
        .stApp,
        [data-testid="stAppViewContainer"] {
          background-color: var(--nm-bg) !important;
          background-image:
            radial-gradient(circle at 8% 8%, rgba(14, 165, 233, 0.08) 0%, transparent 40%),
            radial-gradient(circle at 92% 90%, rgba(13, 148, 136, 0.09) 0%, transparent 42%) !important;
          background-attachment: fixed !important;
          color: var(--nm-ink) !important;
          font-family: var(--nm-font-sans) !important;
          font-size: 15px;
        }

        [data-testid="stAppViewContainer"] .main .block-container {
          max-width: 1440px;
          padding: 1.1rem 2rem 3rem;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
          background: #FFFFFF !important;
          border-right: 1px solid var(--nm-border) !important;
          color: var(--nm-ink) !important;
        }

        [data-testid="stSidebar"] *,
        [data-testid="stSidebarNavLink"],
        [data-testid="stSidebarNavLink"] * {
          color: var(--nm-ink) !important;
          font-family: var(--nm-font-sans) !important;
        }

        [data-testid="stSidebarNavLink"][aria-current="page"] {
          background: var(--nm-ink) !important;
          border-radius: 10px !important;
          font-weight: 700 !important;
        }

        [data-testid="stSidebarNavLink"][aria-current="page"] * {
          color: #FFFFFF !important;
        }

        /* High-Contrast Typography (preserve Material Symbols icon font) */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
          font-family: var(--nm-font-display) !important;
          color: var(--nm-ink) !important;
        }

        .stApp p, .stApp li, .stApp label,
        [data-testid="stMarkdownContainer"] {
          font-family: var(--nm-font-sans);
        }

        [data-testid="stIconMaterial"],
        .material-symbols-rounded {
          font-family: "Material Symbols Rounded" !important;
        }

        .stApp h1 {
          font-size: clamp(1.75rem, 2.8vw, 2.25rem);
          font-weight: 700;
          letter-spacing: -0.025em;
          line-height: 1.15;
          margin: 0.15rem 0 0.55rem;
        }

        .stApp h2 {
          font-size: 1.35rem;
          font-weight: 700;
          letter-spacing: -0.015em;
          margin: 1.1rem 0 0.5rem;
        }

        .stApp p,
        .stApp li {
          color: var(--nm-ink-secondary) !important;
          line-height: 1.6;
        }

        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] * {
          color: var(--nm-ink) !important;
          font-weight: 600 !important;
        }

        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        .nm-muted {
          color: var(--nm-muted) !important;
          font-size: 0.84rem !important;
          font-weight: 500 !important;
        }

        /* Custom Top Navigation Bar */
        .nm-topbar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 1rem;
          padding: 0.35rem 0 1.2rem;
          width: 100%;
          border-bottom: 1px solid var(--nm-border-light);
          margin-bottom: 1rem;
        }

        .nm-topbar-brand {
          display: inline-flex;
          align-items: center;
          gap: 0.75rem;
        }

        .nm-brand-badge {
          width: 40px;
          height: 40px;
          border-radius: 12px;
          background: var(--nm-ink);
          color: #FFFFFF;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18);
          flex-shrink: 0;
        }

        .nm-brand-wordmark {
          font-family: var(--nm-font-display);
          font-size: 1.25rem;
          font-weight: 700;
          letter-spacing: -0.02em;
          color: var(--nm-ink);
        }

        .nm-brand-wordmark span {
          color: var(--nm-accent);
        }

        .nm-topbar-right {
          display: inline-flex;
          align-items: center;
          gap: 0.65rem;
        }

        .nm-status-pill {
          display: inline-flex;
          align-items: center;
          gap: 0.5rem;
          background: var(--nm-surface);
          border: 1px solid var(--nm-border);
          border-radius: 999px;
          padding: 0.45rem 1rem;
          font-size: 0.82rem;
          font-weight: 600;
          color: var(--nm-ink);
          box-shadow: var(--nm-shadow);
        }

        .nm-status-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          background: var(--nm-accent);
          box-shadow: 0 0 0 4px var(--nm-accent-soft);
          display: inline-block;
        }

        .nm-icon-circle-btn {
          width: 40px;
          height: 40px;
          border-radius: 50%;
          background: var(--nm-surface);
          border: 1px solid var(--nm-border);
          color: var(--nm-ink);
          display: inline-flex;
          align-items: center;
          justify-content: center;
          box-shadow: var(--nm-shadow);
        }

        /* Hero Watermark & Layout */
        .nm-hero-watermark {
          position: relative;
          z-index: 0;
          pointer-events: none;
          user-select: none;
          text-align: center;
          font-family: var(--nm-font-display);
          font-size: clamp(2.8rem, 8.2vw, 6.2rem);
          font-weight: 700;
          line-height: 0.95;
          letter-spacing: -0.03em;
          text-transform: uppercase;
          color: #DCE4EE;
          margin: 0 auto 0.25rem;
        }

        .nm-hero-subtitle-block {
          position: relative;
          z-index: 2;
          background: var(--nm-surface);
          border: 1px solid var(--nm-border-light);
          border-radius: 18px;
          padding: 1.15rem 1.25rem;
          box-shadow: var(--nm-shadow);
        }

        .nm-hero-subtitle {
          font-size: 14.5px;
          font-weight: 500;
          line-height: 1.6;
          color: var(--nm-ink-secondary);
          margin: 0;
        }

        .nm-hero-kicker {
          display: inline-flex;
          align-items: center;
          gap: 0.45rem;
          font-size: 0.74rem;
          font-weight: 700;
          letter-spacing: 0.1em;
          text-transform: uppercase;
          color: var(--nm-accent);
          margin-bottom: 0.5rem;
        }

        .nm-brain-shadow {
          width: 56%;
          max-width: 300px;
          height: 20px;
          margin: -10px auto 0;
          border-radius: 50%;
          background: radial-gradient(
            ellipse at center,
            rgba(15, 23, 42, 0.18) 0%,
            rgba(15, 23, 42, 0.05) 50%,
            transparent 75%
          );
          pointer-events: none;
        }

        /* Floating Right Statistics Card */
        .st-key-nm_stats_card {
          background: var(--nm-surface) !important;
          border: 1px solid var(--nm-border) !important;
          border-radius: 20px !important;
          padding: 18px !important;
          box-shadow: var(--nm-shadow) !important;
        }

        .nm-stats-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          margin-bottom: 0.35rem;
        }

        .nm-stats-title {
          font-family: var(--nm-font-display);
          font-size: 1.02rem;
          font-weight: 700;
          color: var(--nm-ink);
        }

        .nm-stats-sub {
          font-size: 0.78rem;
          font-weight: 500;
          color: var(--nm-muted);
          margin-top: 0.1rem;
        }

        .nm-stats-arrow {
          width: 32px;
          height: 32px;
          border-radius: 50%;
          background: var(--nm-surface-soft);
          border: 1px solid var(--nm-border);
          color: var(--nm-ink);
          display: inline-flex;
          align-items: center;
          justify-content: center;
          font-size: 0.9rem;
          font-weight: 700;
        }

        .nm-stats-kpi-row {
          display: flex;
          align-items: baseline;
          gap: 0.6rem;
          margin: 0.25rem 0 0.1rem;
        }

        .nm-stats-kpi {
          font-family: var(--nm-font-display);
          font-size: 1.65rem;
          font-weight: 700;
          color: var(--nm-ink);
        }

        .nm-stats-delta {
          font-size: 0.76rem;
          font-weight: 700;
          color: var(--nm-accent-hover);
          background: var(--nm-accent-soft);
          padding: 0.2rem 0.6rem;
          border-radius: 999px;
        }

        /* Bottom Control & Progress Dock */
        .st-key-nm_control_dock {
          background: var(--nm-surface) !important;
          border: 1px solid var(--nm-border) !important;
          border-radius: 22px !important;
          padding: 20px 24px !important;
          box-shadow: var(--nm-shadow) !important;
          margin: 0.75rem 0 1.35rem;
        }

        /* High-Contrast Pills */
        [data-testid="stButtonGroup"] {
          gap: 0.45rem !important;
          flex-wrap: wrap;
        }

        [data-testid="stButtonGroup"] button {
          background: var(--nm-surface-soft) !important;
          border: 1px solid var(--nm-border) !important;
          border-radius: 999px !important;
          color: var(--nm-ink) !important;
          font-family: var(--nm-font-sans) !important;
          font-size: 0.85rem !important;
          font-weight: 600 !important;
          padding: 0.45rem 1.05rem !important;
          transition: all 140ms ease !important;
        }

        [data-testid="stButtonGroup"] button * {
          color: var(--nm-ink) !important;
        }

        [data-testid="stButtonGroup"] button:hover {
          background: #E2E8F0 !important;
          border-color: #94A3B8 !important;
        }

        [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stButtonGroup"] button[aria-checked="true"] {
          background: var(--nm-ink) !important;
          border-color: var(--nm-ink) !important;
          color: #FFFFFF !important;
          box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18) !important;
        }

        [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
        [data-testid="stButtonGroup"] button[aria-checked="true"] * {
          color: #FFFFFF !important;
        }

        /* Primary CTA Buttons */
        [data-testid="stBaseButton-primary"],
        .stButton > button[kind="primary"] {
          background: var(--nm-accent) !important;
          border: 1px solid var(--nm-accent) !important;
          border-radius: 999px !important;
          color: #FFFFFF !important;
          font-family: var(--nm-font-sans) !important;
          font-size: 0.92rem !important;
          font-weight: 700 !important;
          padding: 10px 24px !important;
          box-shadow: 0 6px 16px rgba(13, 148, 136, 0.28) !important;
          transition: background 140ms ease, transform 140ms ease !important;
        }

        [data-testid="stBaseButton-primary"] *,
        .stButton > button[kind="primary"] * {
          color: #FFFFFF !important;
        }

        [data-testid="stBaseButton-primary"]:hover:not(:disabled),
        .stButton > button[kind="primary"]:hover:not(:disabled) {
          background: var(--nm-accent-hover) !important;
          border-color: var(--nm-accent-hover) !important;
          transform: translateY(-1px);
        }

        [data-testid="stBaseButton-primary"]:disabled,
        .stButton > button[kind="primary"]:disabled {
          background: #E2E8F0 !important;
          border-color: #CBD5E1 !important;
          color: #64748B !important;
          box-shadow: none !important;
        }

        [data-testid="stBaseButton-primary"]:disabled *,
        .stButton > button[kind="primary"]:disabled * {
          color: #64748B !important;
        }

        /* Secondary & Download Buttons */
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-tertiary"],
        [data-testid="stDownloadButton"] > button {
          background: #FFFFFF !important;
          border: 1.5px solid #94A3B8 !important;
          border-radius: 999px !important;
          color: var(--nm-ink) !important;
          font-weight: 600 !important;
          padding: 0.45rem 1.1rem !important;
          transition: all 140ms ease !important;
        }

        [data-testid="stBaseButton-secondary"] *,
        [data-testid="stBaseButton-tertiary"] *,
        [data-testid="stDownloadButton"] > button * {
          color: var(--nm-ink) !important;
        }

        [data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stDownloadButton"] > button:hover {
          background: var(--nm-surface-soft) !important;
          border-color: var(--nm-accent) !important;
          color: var(--nm-accent-hover) !important;
        }

        /* Horizontal Milestone Stepper */
        .nm-stepper-wrap {
          margin-top: 1.1rem;
          padding-top: 1rem;
          border-top: 1px solid var(--nm-border-light);
        }

        .nm-stepper-title {
          font-family: var(--nm-font-display);
          font-size: 16px;
          font-weight: 700;
          color: var(--nm-ink);
          margin-bottom: 0.9rem;
          display: flex;
          align-items: center;
          justify-content: space-between;
        }

        .nm-stepper-meta {
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--nm-muted);
        }

        .nm-stepper-track {
          display: flex;
          align-items: flex-start;
          justify-content: space-between;
          width: 100%;
        }

        .nm-step-item {
          flex: 1;
          display: flex;
          flex-direction: column;
          align-items: center;
          position: relative;
          text-align: center;
        }

        .nm-step-item:not(:last-child)::after {
          content: "";
          position: absolute;
          top: 15px;
          left: 50%;
          width: 100%;
          height: 3px;
          background: var(--nm-track);
          z-index: 0;
        }

        .nm-step-item--done:not(:last-child)::after {
          background: var(--nm-accent);
        }

        .nm-step-node {
          position: relative;
          z-index: 1;
          width: 32px;
          height: 32px;
          border-radius: 50%;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          background: #FFFFFF;
          border: 2px solid var(--nm-track);
          color: var(--nm-muted);
          font-size: 0.8rem;
          font-weight: 700;
        }

        .nm-step-item--done .nm-step-node {
          background: var(--nm-accent);
          border-color: var(--nm-accent);
          color: #FFFFFF;
          box-shadow: 0 4px 10px rgba(13, 148, 136, 0.25);
        }

        .nm-step-item--active .nm-step-node {
          background: #FFFFFF;
          border: 3px solid var(--nm-accent);
          color: var(--nm-accent-hover);
          box-shadow: 0 0 0 4px var(--nm-accent-soft);
        }

        .nm-step-label {
          margin-top: 0.48rem;
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--nm-muted);
        }

        .nm-step-item--done .nm-step-label,
        .nm-step-item--active .nm-step-label {
          color: var(--nm-ink);
          font-weight: 700;
        }

        /* Component Overrides */
        [data-testid="stMetric"] {
          background: var(--nm-surface) !important;
          border: 1px solid var(--nm-border) !important;
          border-radius: 16px !important;
          padding: 1rem 1.15rem !important;
          box-shadow: var(--nm-shadow) !important;
        }

        [data-testid="stMetricValue"] {
          color: var(--nm-ink) !important;
          font-family: var(--nm-font-display) !important;
          font-weight: 700 !important;
        }

        [data-testid="stMetricLabel"] {
          color: var(--nm-muted) !important;
          font-weight: 600 !important;
        }

        [data-testid="stExpander"] {
          background: var(--nm-surface) !important;
          border: 1px solid var(--nm-border) !important;
          border-radius: 16px !important;
          box-shadow: var(--nm-shadow) !important;
        }

        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary * {
          font-weight: 700 !important;
          color: var(--nm-ink) !important;
        }

        [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
        [data-testid="stTextInput"] [data-baseweb="input"] > div,
        [data-testid="stNumberInput"] [data-baseweb="input"] > div,
        [data-testid="stTextArea"] [data-baseweb="textarea"] > div {
          background: #FFFFFF !important;
          border: 1px solid var(--nm-border) !important;
          border-radius: 12px !important;
          color: var(--nm-ink) !important;
        }

        [data-testid="stSelectbox"] [role="combobox"],
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextArea"] textarea,
        [role="option"],
        [role="listbox"] {
          color: var(--nm-ink) !important;
        }

        [data-testid="stFileUploaderDropzone"] {
          background: var(--nm-surface) !important;
          border: 1.5px dashed #94A3B8 !important;
          border-radius: 16px !important;
          color: var(--nm-ink) !important;
        }

        [data-testid="stAlert"] {
          border-radius: 14px !important;
          border: 1px solid var(--nm-border) !important;
          background: var(--nm-surface) !important;
          color: var(--nm-ink) !important;
        }

        .nm-banner {
          background: var(--nm-surface);
          border: 1px solid var(--nm-border);
          border-left: 4px solid var(--nm-accent);
          border-radius: 14px;
          color: var(--nm-ink-secondary);
          padding: 0.8rem 1.05rem;
          margin: 0.35rem 0 1.1rem;
          font-size: 0.9rem;
          line-height: 1.55;
          box-shadow: var(--nm-shadow);
        }

        .nm-kicker {
          color: var(--nm-accent-hover);
          font-size: 0.76rem;
          font-weight: 800;
          letter-spacing: 0.12em;
          text-transform: uppercase;
          margin-bottom: 0.3rem;
        }

        .nm-panel-title {
          color: var(--nm-ink);
          font-family: var(--nm-font-display);
          font-size: 1rem;
          font-weight: 700;
          padding: 0 0 0.5rem;
          border-bottom: 1px solid var(--nm-border-light);
          margin-bottom: 0.65rem;
        }

        .nm-view-label {
          color: var(--nm-ink-secondary);
          font-size: 0.76rem;
          font-weight: 700;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          margin: 0.15rem 0 0.35rem;
        }

        @media (max-width: 960px) {
          [data-testid="stAppViewContainer"] .main .block-container {
            padding: 0.85rem 1rem 2rem;
          }
          .nm-hero-watermark {
            font-size: clamp(2.1rem, 10vw, 3.6rem);
          }
          .st-key-nm_stats_card {
            margin-top: 1rem;
          }
          .st-key-nm_control_dock {
            border-radius: 18px !important;
            padding: 16px 18px !important;
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_workspace_state() -> None:
    """Initialize stable Streamlit session_state defaults for NeuroMap AI."""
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
        "nm_compare_window": 100,
        "nm_compare_level": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
