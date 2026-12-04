"""NeuroMap multipage Streamlit entry point."""

from __future__ import annotations

import numpy as np
import streamlit as st

from src.neuromap.ui.atlas_page import main as brain_atlas_page
from src.neuromap.ui.comparison_page import main as comparison_page
from src.neuromap.ui.models import (
    MODEL_LABELS,
    completed_epochs as _completed_epochs,
    model_choice_from_comparison,
    read_validation_threshold as _read_validation_threshold,
    validation_comparison_rows as _validation_comparison_rows,
)
from src.neuromap.ui.study_page import main as study_page
from src.neuromap.ui.theme import apply_theme, initialize_workspace_state
from src.neuromap.ui.ui_components import render_top_navbar


def _default_model_choice(comparison_path):
    import json
    from pathlib import Path

    path = Path(comparison_path)
    if not path.is_file():
        return MODEL_LABELS["baseline"]
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read validation model comparison: {path}") from error
    if not isinstance(report, dict):
        raise ValueError("The validation model comparison must be a JSON object.")
    if report.get("selection_split") != "validation":
        raise ValueError("The app model default must come from validation results.")
    return model_choice_from_comparison(report)


def _marked_voxel_percentage(prediction: np.ndarray) -> float:
    if prediction.size == 0:
        raise ValueError("The prediction mask must contain at least one voxel.")
    return float(np.count_nonzero(prediction) / prediction.size * 100)


def main() -> None:
    st.set_page_config(
        page_title="NeuroMap AI · Cortical Workspace",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    initialize_workspace_state()
    pages = (
        st.Page(
            brain_atlas_page,
            title="Brain Atlas & 3D Scan",
            url_path="brain-atlas",
            icon=":material/neurology:",
            default=True,
        ),
        st.Page(
            comparison_page,
            title="Case / Scan Comparison",
            url_path="case-comparison",
            icon=":material/compare:",
        ),
        st.Page(
            study_page,
            title="Study & Recall Mode",
            url_path="study-recall",
            icon=":material/school:",
        ),
    )
    navigation = st.navigation(pages, position="sidebar")
    with st.sidebar:
        st.caption("Local research workspace · NIfTI data stays on this machine.")
        st.markdown(
            "**AI2002 · Group 8**  \n"
            "Fizza Fatima (24i-3077) · Irtaza Abid (24i-3085) · "
            "Hamza Ahmad (24i-3104)"
        )
    apply_theme(True)
    current_scan = st.session_state.get("nm_current_scan")
    status_label = (
        f"Active · {current_scan['patient_id']}"
        if isinstance(current_scan, dict) and "patient_id" in current_scan
        else "4-Channel MRI · Local"
    )
    render_top_navbar(
        brand_title="NeuroMap",
        brand_accent="AI",
        status_text=status_label,
    )
    navigation.run()


if __name__ == "__main__":
    main()
