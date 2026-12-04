"""Synchronized multiplanar MRI and Plotly volumetric viewers."""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

_SLICE_KEYS = {
    "axial": "nm_axial_index",
    "sagittal": "nm_sagittal_index",
    "coronal": "nm_coronal_index",
}


def _world_coords(scan: dict, axis: int, length: int) -> np.ndarray:
    affine = scan["affine"]
    indices = np.arange(length, dtype=np.float32)
    return affine[axis, 3] + indices * affine[axis, axis]


def ensure_slice_state(scan: dict, fingerprint: str) -> None:
    if st.session_state.get("nm_scan_fingerprint") != fingerprint:
        shape = scan["volume"].shape[:3]
        st.session_state["nm_scan_fingerprint"] = fingerprint
        st.session_state["nm_axial_index"] = shape[2] // 2
        st.session_state["nm_sagittal_index"] = shape[0] // 2
        st.session_state["nm_coronal_index"] = shape[1] // 2
        st.session_state["nm_ai_mask"] = None
    for axis, key in _SLICE_KEYS.items():
        dimension = {"axial": 2, "sagittal": 0, "coronal": 1}[axis]
        maximum = scan["volume"].shape[dimension] - 1
        st.session_state[key] = int(
            np.clip(st.session_state.get(key, maximum // 2), 0, maximum)
        )


def _step_slice(key: str, delta: int, maximum: int) -> None:
    st.session_state[key] = int(
        np.clip(st.session_state[key] + delta, 0, maximum)
    )


def _reset_zoom() -> None:
    st.session_state["nm_zoom"] = 1.0


def _windowed_slice(
    scan: dict,
    image: np.ndarray,
    modality_index: int,
    window_percent: int,
    level_offset: int,
) -> tuple[np.ndarray, float, float]:
    channel = scan["volume"][..., modality_index]
    sample = channel[::4, ::4, ::4]
    finite_nonzero = sample[np.isfinite(sample) & (sample != 0)]
    reference = finite_nonzero if finite_nonzero.size else sample[np.isfinite(sample)]
    if reference.size == 0:
        return np.zeros(image.shape, dtype=np.float32), 0.0, 1.0
    low, high = (float(value) for value in np.percentile(reference, (1, 99)))
    span = max(high - low, 1e-6)
    width = max(span * window_percent / 100, span * 0.01)
    center = (low + high) / 2 + span * level_offset / 100
    minimum = center - width / 2
    maximum = center + width / 2
    display = np.clip((image.astype(np.float32) - minimum) / max(width, 1e-6), 0, 1)
    return display, minimum, maximum


def _plane_data(
    scan: dict,
    plane: str,
    index: int,
    modality_index: int,
    mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, int, int]:
    volume = scan["volume"]
    shape = volume.shape[:3]
    if plane == "axial":
        image = volume[:, :, index, modality_index].T
        overlay = mask[:, :, index].T if mask is not None else None
        x_axis, y_axis = 0, 1
        x_cross, y_cross = st.session_state["nm_sagittal_index"], st.session_state["nm_coronal_index"]
    elif plane == "sagittal":
        image = volume[index, :, :, modality_index].T
        overlay = mask[index, :, :].T if mask is not None else None
        x_axis, y_axis = 1, 2
        x_cross, y_cross = st.session_state["nm_coronal_index"], st.session_state["nm_axial_index"]
    else:
        image = volume[:, index, :, modality_index].T
        overlay = mask[:, index, :].T if mask is not None else None
        x_axis, y_axis = 0, 2
        x_cross, y_cross = st.session_state["nm_sagittal_index"], st.session_state["nm_axial_index"]

    coordinates = [
        _world_coords(scan, axis, shape[axis])
        for axis in (x_axis, y_axis)
    ]
    return image, overlay, coordinates[0], coordinates[1], x_cross, y_cross


def _plane_figure(
    scan: dict,
    plane: str,
    index: int,
    modality_index: int,
    mask: np.ndarray | None,
    overlay_opacity: float,
    window_percent: int,
    level_offset: int,
    zoom: float,
) -> go.Figure:
    image, overlay, x_coords, y_coords, x_cross, y_cross = _plane_data(
        scan,
        plane,
        index,
        modality_index,
        mask,
    )
    display, _, _ = _windowed_slice(
        scan,
        image,
        modality_index,
        window_percent,
        level_offset,
    )
    figure = go.Figure()
    figure.add_trace(
        go.Heatmap(
            z=display,
            x=x_coords,
            y=y_coords,
            colorscale="Gray",
            zmin=0,
            zmax=1,
            showscale=False,
            hovertemplate="x=%{x:.1f} mm<br>y=%{y:.1f} mm<extra></extra>",
        )
    )
    if overlay is not None and np.any(overlay):
        overlay_values = np.where(overlay, 1.0, np.nan)
        figure.add_trace(
            go.Heatmap(
                z=overlay_values,
                x=x_coords,
                y=y_coords,
                colorscale=[
                    [0, "rgba(103,232,249,0)"],
                    [1, f"rgba(103,232,249,{overlay_opacity:.3f})"],
                ],
                zmin=0,
                zmax=1,
                showscale=False,
                hoverinfo="skip",
            )
        )
    x_cross = int(np.clip(x_cross, 0, len(x_coords) - 1))
    y_cross = int(np.clip(y_cross, 0, len(y_coords) - 1))
    for is_vertical, coordinate in (
        (True, x_coords[x_cross]),
        (False, y_coords[y_cross]),
    ):
        figure.add_shape(
            type="line",
            x0=coordinate if is_vertical else float(x_coords[0]),
            x1=coordinate if is_vertical else float(x_coords[-1]),
            y0=float(y_coords[0]) if is_vertical else coordinate,
            y1=float(y_coords[-1]) if is_vertical else coordinate,
            line={"color": "#67E8F9", "width": 1, "dash": "dot"},
        )
    axis_names = {
        "axial": ("Right ↔ Left", "Anterior ↔ Posterior"),
        "sagittal": ("Anterior ↔ Posterior", "Inferior ↔ Superior"),
        "coronal": ("Right ↔ Left", "Inferior ↔ Superior"),
    }
    x_title, y_title = axis_names[plane]
    center_x = (float(x_coords[0]) + float(x_coords[-1])) / 2
    center_y = (float(y_coords[0]) + float(y_coords[-1])) / 2
    x_half = max((float(x_coords[-1]) - float(x_coords[0])) / (2 * zoom), 1)
    y_half = max((float(y_coords[-1]) - float(y_coords[0])) / (2 * zoom), 1)
    figure.update_layout(
        height=330,
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        paper_bgcolor="#141F30",
        plot_bgcolor="#090D14",
        font={"color": "#E2E8F0", "size": 11},
        showlegend=False,
        xaxis={
            "title": x_title,
            "range": [center_x - x_half, center_x + x_half],
            "showgrid": False,
            "zeroline": False,
            "color": "#CBD5E1",
        },
        yaxis={
            "title": y_title,
            "range": [center_y - y_half, center_y + y_half],
            "showgrid": False,
            "zeroline": False,
            "color": "#CBD5E1",
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        uirevision=f"{plane}-{scan['patient_id']}-{zoom}",
    )
    return figure


def _volume_figure(
    scan: dict,
    modality_index: int,
    ai_mask: np.ndarray | None,
    reference_mask: np.ndarray | None,
    show_ai_mask: bool,
    show_reference: bool,
    isolate_mask: bool,
    overlay_opacity: float,
    indices: tuple[int, int, int],
    camera_reset: int,
) -> go.Figure:
    volume = scan["volume"][..., modality_index]
    steps = tuple(max(1, math.ceil(size / 44)) for size in volume.shape)
    sampled = volume[:: steps[0], :: steps[1], :: steps[2]]
    finite_nonzero = sampled[np.isfinite(sampled) & (sampled != 0)]
    normalized = np.zeros(sampled.shape, dtype=np.float32)
    if finite_nonzero.size:
        low, high = np.percentile(finite_nonzero, (1, 99))
        normalized = np.clip(
            (sampled.astype(np.float32) - float(low))
            / max(float(high - low), 1e-6),
            0,
            1,
        )

    coordinates = [
        _world_coords(scan, axis, volume.shape[axis])[:: steps[axis]]
        for axis in range(3)
    ]
    xx, yy, zz = np.meshgrid(*coordinates, indexing="ij")
    flat_x, flat_y, flat_z = xx.ravel(), yy.ravel(), zz.ravel()
    figure = go.Figure()
    if not isolate_mask:
        figure.add_trace(
            go.Volume(
                x=flat_x,
                y=flat_y,
                z=flat_z,
                value=normalized.ravel(),
                isomin=0.15,
                isomax=0.95,
                opacity=0.11,
                surface_count=10,
                colorscale="Gray",
                showscale=False,
                caps={"x": {"show": False}, "y": {"show": False}, "z": {"show": False}},
                name="MRI intensity",
                hoverinfo="skip",
            )
        )
    masks = []
    if show_ai_mask and ai_mask is not None:
        masks.append(("AI estimate", ai_mask, "#67E8F9"))
    if show_reference and reference_mask is not None:
        masks.append(("Reference label", reference_mask, "#F59E0B"))
    for name, mask, color in masks:
        sampled_mask = mask[:: steps[0], :: steps[1], :: steps[2]]
        figure.add_trace(
            go.Isosurface(
                x=flat_x,
                y=flat_y,
                z=flat_z,
                value=sampled_mask.ravel().astype(np.float32),
                isomin=0.5,
                isomax=1.0,
                surface_count=1,
                opacity=overlay_opacity,
                colorscale=[[0, color], [1, color]],
                showscale=False,
                caps={"x": {"show": False}, "y": {"show": False}, "z": {"show": False}},
                name=name,
                hoverinfo="skip",
            )
        )
    x_index, y_index, z_index = indices
    x_pos = _world_coords(scan, 0, volume.shape[0])[x_index]
    y_pos = _world_coords(scan, 1, volume.shape[1])[y_index]
    z_pos = _world_coords(scan, 2, volume.shape[2])[z_index]
    ranges = [(float(axis[0]), float(axis[-1])) for axis in coordinates]
    line_style = {"color": "#67E8F9", "width": 3}
    figure.add_trace(
        go.Scatter3d(
            x=ranges[0], y=[y_pos, y_pos], z=[z_pos, z_pos],
            mode="lines", line=line_style, name="Cross-reference",
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=[x_pos, x_pos], y=ranges[1], z=[z_pos, z_pos],
            mode="lines", line=line_style, showlegend=False, hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=[x_pos, x_pos], y=[y_pos, y_pos], z=ranges[2],
            mode="lines", line=line_style, showlegend=False, hoverinfo="skip",
        )
    )
    figure.update_layout(
        height=430,
        margin={"l": 0, "r": 0, "t": 2, "b": 0},
        paper_bgcolor="#141F30",
        font={"color": "#E2E8F0", "size": 11},
        scene={
            "bgcolor": "#090D14",
            "aspectmode": "data",
            "xaxis": {"title": "Right ↔ Left", "color": "#CBD5E1", "gridcolor": "#3B4B62"},
            "yaxis": {"title": "Anterior ↔ Posterior", "color": "#CBD5E1", "gridcolor": "#3B4B62"},
            "zaxis": {"title": "Inferior ↔ Superior", "color": "#CBD5E1", "gridcolor": "#3B4B62"},
            "camera": {"projection": {"type": "orthographic"}},
        },
        uirevision=f"3d-{scan['patient_id']}-{camera_reset}",
        showlegend=True,
        legend={"bgcolor": "rgba(20,31,48,0.85)", "font": {"color": "#F8FAFC"}},
    )
    return figure


@st.fragment
def render_multiplanar_viewport(
    scan: dict,
    fingerprint: str,
    ai_mask: np.ndarray | None,
) -> None:
    shape = scan["volume"].shape[:3]
    modality_names = ("T1", "T1ce", "T2", "FLAIR")
    if st.session_state.get("nm_modality") not in modality_names:
        st.session_state["nm_modality"] = "FLAIR"
    selected_modality = st.segmented_control(
        "Series",
        modality_names,
        key="nm_modality",
        label_visibility="collapsed",
    )
    if selected_modality not in modality_names:
        selected_modality = "FLAIR"
    modality_index = modality_names.index(selected_modality)
    st.caption(
        f"Series: {modality_names[modality_index]} · "
        f"Canonical RAS grid: {shape[0]} × {shape[1]} × {shape[2]} voxels"
    )
    axes = (
        ("axial", "Axial · Z", 2),
        ("sagittal", "Sagittal · X", 0),
        ("coronal", "Coronal · Y", 1),
    )
    index_columns = st.columns(3)
    for column, (plane, title, dimension) in zip(index_columns, axes):
        key = _SLICE_KEYS[plane]
        maximum = shape[dimension] - 1
        with column:
            st.markdown(f'<div class="nm-view-label">{title}</div>', unsafe_allow_html=True)
            back, slider, forward = st.columns([0.55, 3.4, 0.55])
            back.button(
                "−",
                key=f"nm_{plane}_previous",
                on_click=_step_slice,
                args=(key, -1, maximum),
                help="Previous slice",
            )
            slider.slider(
                title,
                min_value=0,
                max_value=maximum,
                key=key,
                label_visibility="collapsed",
            )
            forward.button(
                "+",
                key=f"nm_{plane}_next",
                on_click=_step_slice,
                args=(key, 1, maximum),
                help="Next slice",
            )

    window_column, level_column, zoom_column, overlay_column = st.columns(
        [1.05, 1.05, 0.9, 1.35]
    )
    with window_column:
        window = st.slider(
            "Window",
            5,
            100,
            key="nm_window_percent",
            help="Percent of the scan's robust intensity range displayed.",
        )
    with level_column:
        level = st.slider(
            "Level",
            -50,
            50,
            key="nm_level_offset",
            help="Shift display brightness around the scan intensity midpoint.",
        )
    with zoom_column:
        st.button(
            "Reset zoom",
            key="nm_reset_zoom",
            on_click=_reset_zoom,
        )
        zoom = st.select_slider(
            "Zoom",
            options=(1.0, 1.25, 1.5, 2.0, 3.0),
            key="nm_zoom",
        )
    overlay_options = ["Off"]
    if ai_mask is not None:
        overlay_options.append("AI estimate")
    if scan["reference_mask"] is not None:
        overlay_options.append("Reference label")
    if st.session_state.get("nm_mask_layer") not in overlay_options:
        st.session_state["nm_mask_layer"] = "Off"
    with overlay_column:
        mask_layer = st.selectbox(
            "2D overlay",
            overlay_options,
            key="nm_mask_layer",
        )
    show_ai = mask_layer == "AI estimate"
    show_reference = mask_layer == "Reference label"
    overlay_opacity = st.slider(
        "Overlay opacity",
        min_value=0.1,
        max_value=1.0,
        step=0.05,
        key="nm_overlay_opacity",
    )
    selected_mask = None
    if show_ai and ai_mask is not None:
        selected_mask = ai_mask
    elif show_reference and scan["reference_mask"] is not None:
        selected_mask = scan["reference_mask"]
    st.caption(
        "Cyan crosshairs link the three 2D planes to the current coordinates in 3D. "
        "Drag slices or use − / + to step."
    )

    figures = [
        _plane_figure(
            scan,
            plane,
            st.session_state[_SLICE_KEYS[plane]],
            modality_index,
            selected_mask,
            overlay_opacity,
            window,
            level,
            zoom,
        )
        for plane, _, _ in axes
    ]
    first_row = st.columns(2, gap="small")
    for column, (plane, title, _), figure in zip(
        first_row,
        axes[:2],
        figures[:2],
    ):
        with column:
            st.markdown(f'<div class="nm-view-label">{title}</div>', unsafe_allow_html=True)
            st.plotly_chart(
                figure,
                key=f"nm_view_{plane}",
                config={"displayModeBar": False, "scrollZoom": True, "responsive": True},
                width="stretch",
            )
    second_row = st.columns(2, gap="small")
    with second_row[0]:
        plane, title, _ = axes[2]
        st.markdown(f'<div class="nm-view-label">{title}</div>', unsafe_allow_html=True)
        st.plotly_chart(
            figures[2],
            key=f"nm_view_{plane}",
            config={"displayModeBar": False, "scrollZoom": True, "responsive": True},
            width="stretch",
        )
    with second_row[1]:
        st.markdown(
            '<div class="nm-view-label">3D VOLUME · ORBIT / PAN / ZOOM</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Volume rendering shows measured MRI intensity; cyan and amber surfaces "
            "are model/reference masks, not an anatomical atlas."
        )
        isolate_column, reset_column = st.columns([1.3, 1])
        with isolate_column:
            isolate = st.toggle(
                "Isolate mask surface",
                key="nm_isolate_mask",
                disabled=mask_layer == "Off",
            )
        with reset_column:
            if st.button("Reset 3D view", key="nm_reset_3d_camera"):
                st.session_state["nm_3d_camera_reset"] += 1
                st.rerun(scope="fragment")
        volume_figure = _volume_figure(
            scan,
            modality_index,
            ai_mask,
            scan["reference_mask"],
            show_ai,
            show_reference,
            isolate,
            overlay_opacity,
            (
                st.session_state["nm_sagittal_index"],
                st.session_state["nm_coronal_index"],
                st.session_state["nm_axial_index"],
            ),
            st.session_state["nm_3d_camera_reset"],
        )
        st.plotly_chart(
            volume_figure,
            key="nm_view_3d",
            config={"displayModeBar": True, "scrollZoom": True, "responsive": True},
            width="stretch",
        )
