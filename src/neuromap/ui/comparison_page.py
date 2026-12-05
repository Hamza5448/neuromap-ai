"""Side-by-side scan comparison using validation-only demo cases."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from .scan import available_demo_cases, load_demo_scan, load_uploaded_scan

_SERIES = ("T1", "T1ce", "T2", "FLAIR")


def _axial_figure(
    scan: dict,
    fraction: float,
    modality_index: int,
    window_percent: int,
    level_offset: int,
    show_reference: bool,
) -> tuple[go.Figure, int]:
    volume = scan["volume"]
    index = min(int(fraction * (volume.shape[2] - 1)), volume.shape[2] - 1)
    slice_image = volume[:, :, index, modality_index].T
    sample = volume[::4, ::4, ::4, modality_index]
    positive = sample[np.isfinite(sample) & (sample != 0)]
    if positive.size:
        low, high = (float(value) for value in np.percentile(positive, (1, 99)))
        span = max(high - low, 1e-6)
        width = max(span * window_percent / 100, span * 0.01)
        center = (low + high) / 2 + span * level_offset / 100
        display = np.clip(
            (slice_image - (center - width / 2)) / width,
            0,
            1,
        )
    else:
        display = np.zeros_like(slice_image, dtype=np.float32)
    figure = go.Figure(
        go.Heatmap(
            z=display,
            colorscale="Gray",
            zmin=0,
            zmax=1,
            showscale=False,
            hoverinfo="skip",
        )
    )
    reference = scan["reference_mask"]
    if show_reference and reference is not None:
        overlay = reference[:, :, index].T
        if np.any(overlay):
            figure.add_trace(
                go.Heatmap(
                    z=np.where(overlay, 1.0, np.nan),
                    colorscale=[[0, "rgba(245,158,11,0)"], [1, "rgba(245,158,11,0.65)"]],
                    zmin=0,
                    zmax=1,
                    showscale=False,
                    hoverinfo="skip",
                )
            )
    figure.update_layout(
        height=420,
        margin={"l": 4, "r": 4, "t": 4, "b": 4},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#1E1E22",
        font={"color": "#6E6D72", "size": 11},
        xaxis={"visible": False, "constrain": "domain"},
        yaxis={"visible": False, "scaleanchor": "x", "scaleratio": 1},
        showlegend=False,
    )
    return figure, index


@st.fragment
def _comparison_view(scan_a: dict, scan_b: dict) -> None:
    series = st.segmented_control(
        "Series",
        _SERIES,
        key="nm_compare_modality",
    ) or "FLAIR"
    modality_index = _SERIES.index(series)
    fraction = st.slider(
        "Matched relative axial position",
        min_value=0.0,
        max_value=1.0,
        step=0.005,
        key="nm_compare_fraction",
        help="A shared fraction maps to each study's own axial slice count.",
    )
    controls = st.columns(3)
    with controls[0]:
        window = st.slider(
            "Window",
            min_value=5,
            max_value=100,
            key="nm_compare_window",
        )
    with controls[1]:
        level = st.slider(
            "Level",
            min_value=-50,
            max_value=50,
            key="nm_compare_level",
        )
    with controls[2]:
        show_reference = st.toggle(
            "Reference labels",
            value=True,
            key="nm_compare_reference",
        )
    columns = st.columns(2, gap="small")
    for column, scan in zip(columns, (scan_a, scan_b)):
        figure, index = _axial_figure(
            scan,
            fraction,
            modality_index,
            window,
            level,
            show_reference,
        )
        with column:
            st.markdown(
                f'<div class="nm-panel-title">{scan["patient_id"]} · '
                f'{series} · axial {index + 1}/{scan["volume"].shape[2]}</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                figure,
                key=f"nm_compare_plot_{scan['patient_id']}",
                config={"displayModeBar": False, "scrollZoom": True},
                width="stretch",
            )
    st.caption(
        "Only validation examples are preloaded. A matched relative slice is for "
        "visual comparison, not anatomical registration. Amber is the supplied "
        "reference mask; no AI mask is generated on this page."
    )


def main() -> None:
    st.markdown('<div class="nm-kicker">NeuroMap · Study review</div>', unsafe_allow_html=True)
    st.title("Case / scan comparison")
    st.markdown(
        '<div class="nm-banner"><strong>Research visualization.</strong> '
        'Side-by-side display does not register anatomy between studies or '
        'support clinical conclusions.</div>',
        unsafe_allow_html=True,
    )
    cases = available_demo_cases()
    default_source = "Validation demo" if len(cases) >= 2 else "Upload NIfTI"
    if st.session_state.get("nm_compare_source") not in ("Validation demo", "Upload NIfTI"):
        st.session_state["nm_compare_source"] = default_source

    source = st.segmented_control(
        "Comparison source",
        ("Validation demo", "Upload NIfTI"),
        key="nm_compare_source",
    ) or default_source

    if source == "Upload NIfTI":
        left, right = st.columns(2, gap="medium")
        with left:
            file_a = st.file_uploader(
                "Study A · 4D MRI NIfTI (.nii or .nii.gz)",
                type=("nii", "gz"),
                key="nm_compare_upload_a",
            )
            ref_a = st.file_uploader(
                "Study A · Optional reference mask",
                type=("nii", "gz"),
                key="nm_compare_ref_a",
            )
        with right:
            file_b = st.file_uploader(
                "Study B · 4D MRI NIfTI (.nii or .nii.gz)",
                type=("nii", "gz"),
                key="nm_compare_upload_b",
            )
            ref_b = st.file_uploader(
                "Study B · Optional reference mask",
                type=("nii", "gz"),
                key="nm_compare_ref_b",
            )
        if file_a is None or file_b is None:
            st.info("Upload two four-sequence NIfTI scans (Study A and Study B) to compare them side by side.")
            return
        try:
            with st.spinner("Reading and validating uploaded NIfTI studies..."):
                scan_a = load_uploaded_scan(
                    file_a.getvalue(),
                    ref_a.getvalue() if ref_a else None,
                    Path(file_a.name).name,
                )
                scan_b = load_uploaded_scan(
                    file_b.getvalue(),
                    ref_b.getvalue() if ref_b else None,
                    Path(file_b.name).name,
                )
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
            st.error(f"Could not load uploaded comparison studies: {error}")
            return
        _comparison_view(scan_a, scan_b)
        return

    if len(cases) < 2:
        st.error(
            "At least two local validation demo scans are needed for Validation demo mode. "
            "Switch to 'Upload NIfTI' above to compare two uploaded scans."
        )
        return
    ids = tuple(case[0] for case in cases)
    left, right = st.columns(2)
    with left:
        id_a = st.selectbox(
            "Study A · validation",
            ids,
            index=ids.index("BRATS_029") if "BRATS_029" in ids else 0,
            key="nm_compare_patient_a",
        )
    options_b = tuple(patient_id for patient_id in ids if patient_id != id_a)
    if st.session_state.get("nm_compare_patient_b") not in options_b:
        st.session_state["nm_compare_patient_b"] = options_b[0]
    with right:
        id_b = st.selectbox(
            "Study B · validation",
            options_b,
            key="nm_compare_patient_b",
        )
    case_map = {case[0]: case for case in cases}
    try:
        case_a = case_map[id_a]
        case_b = case_map[id_b]
        scan_a = load_demo_scan(case_a[1], case_a[2], case_a[0])
        scan_b = load_demo_scan(case_b[1], case_b[2], case_b[0])
    except (OSError, ValueError) as error:
        st.error(f"Could not load comparison studies: {error}")
        return
    _comparison_view(scan_a, scan_b)
