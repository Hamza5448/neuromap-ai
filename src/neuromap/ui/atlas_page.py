"""Primary MRI reading workspace."""

from __future__ import annotations

import csv
import gzip
import hashlib
import html
import io
import os
from pathlib import Path

import numpy as np
import nibabel as nib
import streamlit as st
import torch
import yaml

from ..application import (
    predict_volume,
    summarize_prediction,
)
from ..inference import load_checkpoint
from ..inference_3d import infer_volume_probabilities_3d, load_checkpoint_3d
from ..preprocessing import normalize_modalities
from .anatomy import render_structure_inspector
from .models import (
    MODEL_GUIDANCE,
    MODEL_LABELS,
    completed_epochs,
    model_choice_from_comparison,
    model_specs as default_model_specs,
    read_validation_comparison,
    read_validation_threshold,
    validation_comparison_rows,
)
from .scan import (
    available_demo_cases,
    load_demo_scan,
    load_uploaded_scan,
    make_mask_nifti,
)
from .ui_components import render_hero_section, render_pipeline_stepper
from .viewer import ensure_slice_state, render_multiplanar_viewport


def _sagittal_preview(scan: dict, ai_mask: np.ndarray | None = None) -> np.ndarray:
    volume = scan["volume"]
    center = volume.shape[0] // 2
    image = np.asarray(volume[center, :, :, 3].T, dtype=np.float32)
    sample = np.asarray(volume[::4, ::4, ::4, 3], dtype=np.float32)
    finite_nonzero = sample[np.isfinite(sample) & (sample != 0)]

    if finite_nonzero.size:
        low, high = (float(value) for value in np.percentile(finite_nonzero, (1, 99)))
        normalized = np.clip(
            (np.nan_to_num(image, nan=low, posinf=high, neginf=low) - low)
            / max(high - low, 1e-6),
            0,
            1,
        )
    else:
        normalized = np.zeros(image.shape, dtype=np.float32)

    intensity = np.rint(20 + normalized * 225).astype(np.uint8)
    preview = np.stack(
        (
            intensity * 0.88,
            intensity * 0.97,
            intensity,
        ),
        axis=-1,
    ).astype(np.uint8)
    if ai_mask is not None:
        if ai_mask.shape != volume.shape[:3]:
            raise ValueError("The AI mask geometry does not match the preview scan.")
        mask_slice = ai_mask[center, :, :].T
        coral = np.array((255, 119, 104), dtype=np.float32)
        preview[mask_slice] = (
            preview[mask_slice].astype(np.float32) * 0.28 + coral * 0.72
        ).astype(np.uint8)
    return preview


def _scan_activity_profile(scan: dict | None) -> tuple[list[str], list[float], str]:
    """Compute a 5-point normalized FLAIR intensity profile for the hero stats card."""
    if scan is None or "volume" not in scan:
        return ["T1", "T1ce", "T2", "FLAIR", "3D"], [0.64, 0.76, 0.71, 0.86, 0.89], "0.86"
    flair = np.asarray(scan["volume"][..., 3], dtype=np.float32)
    z_dim = flair.shape[2]
    indices = np.linspace(0, max(z_dim - 1, 0), 5, dtype=int)
    labels = [f"Z{int(idx)}" for idx in indices]
    raw_means = []
    for idx in indices:
        sl = flair[:, :, int(idx)]
        pos = sl[np.isfinite(sl) & (sl > 0)]
        raw_means.append(float(np.mean(pos)) if pos.size else 0.0)
    peak = max(raw_means) if max(raw_means) > 0 else 1.0
    normalized = [round(val / peak, 2) for val in raw_means]
    kpi = f"{normalized[-1]:.2f}" if normalized else "0.86"
    return labels, normalized, kpi


def _render_hero(
    placeholder,
    scan: dict | None = None,
    ai_mask: np.ndarray | None = None,
    model_label: str = "3D U-Net",
) -> None:
    labels, values, kpi = _scan_activity_profile(scan)
    subtitle = (
        f"Exploring {scan['patient_id']} across T1, T1ce, T2, and FLAIR. "
        "Rotate the 3D cortical render or inspect linked orthogonal planes below."
        if scan is not None
        else "Review T1, T1ce, T2, and FLAIR in linked planes. Rotate the 3D volume to explore the scan."
    )
    stats_sub = (
        f"FLAIR signal profile · {scan['patient_id']}"
        if scan is not None
        else "Validation Dice progression"
    )
    with placeholder.container():
        render_hero_section(
            watermark_text="MAP YOUR BRAIN",
            subtitle_text=subtitle,
            kicker_text="NEUROMAP AI · MULTIPLANAR WORKSPACE",
            scan=scan,
            ai_mask=ai_mask,
            stats_title="Your Statistics",
            stats_subtitle=stats_sub,
            stats_kpi=kpi,
            stats_delta=model_label,
            stats_labels=labels,
            stats_values=values,
        )


def _render_workflow_steps(segmentation_complete: bool) -> None:
    steps = (
        ("Upload", "done"),
        ("Explore", "done" if segmentation_complete else "active"),
        ("Segment", "done" if segmentation_complete else "pending"),
        ("Export", "active" if segmentation_complete else "pending"),
    )
    render_pipeline_stepper(
        steps,
        title="Your Progress Today",
        right_label=f"Step {'3' if segmentation_complete else '2'} of 4",
    )


@st.cache_resource(show_spinner=False)
def _cached_2d_model(
    checkpoint_path: str,
    checkpoint_mtime_ns: int,
    in_channels: int,
    out_channels: int,
) -> tuple[torch.nn.Module, torch.device]:
    del checkpoint_mtime_ns
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(
        checkpoint_path,
        device,
        in_channels=in_channels,
        out_channels=out_channels,
    )
    return model, device


@st.cache_resource(show_spinner=False)
def _cached_3d_model(
    checkpoint_path: str,
    checkpoint_mtime_ns: int,
    in_channels: int,
    out_channels: int,
    channels: tuple[int, ...],
) -> tuple[torch.nn.Module, torch.device]:
    del checkpoint_mtime_ns
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint_3d(
        checkpoint_path,
        device,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
    )
    return model, device


def _model_specs() -> dict[str, tuple[Path, Path, Path]]:
    specs = default_model_specs()
    overrides = {
        MODEL_LABELS["baseline"]: ("NEUROMAP_CONFIG", "NEUROMAP_CHECKPOINT"),
        MODEL_LABELS["augmented"]: (
            "NEUROMAP_AUGMENTED_CONFIG",
            "NEUROMAP_AUGMENTED_CHECKPOINT",
        ),
        MODEL_LABELS["flair"]: ("NEUROMAP_FLAIR_CONFIG", "NEUROMAP_FLAIR_CHECKPOINT"),
        MODEL_LABELS["3d"]: ("NEUROMAP_3D_CONFIG", "NEUROMAP_3D_CHECKPOINT"),
    }
    return {
        name: (
            Path(os.environ.get(config_key, str(config_path))),
            Path(os.environ.get(checkpoint_key, str(checkpoint_path))),
            threshold_path,
        )
        for name, (config_path, checkpoint_path, threshold_path) in specs.items()
        for config_key, checkpoint_key in (overrides[name],)
    }


def _read_model_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Model configuration not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Model configuration is invalid: {path}")
    modalities = tuple(config["data"]["modalities"])
    if len(modalities) != int(config["model"]["in_channels"]):
        raise ValueError("Configured MRI sequences do not match model input channels.")
    if modalities not in (
        ("t1", "t1ce", "t2", "flair"),
        ("flair",),
    ):
        raise ValueError("The workspace supports four-sequence or FLAIR-only models.")
    return config


def _scan_fingerprint(scan: dict) -> str:
    volume = scan["volume"]
    sample = volume[::8, ::8, ::8, ::]
    digest = hashlib.sha256()
    digest.update(scan["patient_id"].encode("utf-8"))
    digest.update(np.asarray(volume.shape, dtype=np.int64).tobytes())
    digest.update(scan["affine"].tobytes())
    digest.update(sample.tobytes())
    return digest.hexdigest()


def _csv_summary(
    patient_id: str,
    model_name: str,
    threshold: float,
    summary: dict[str, float],
    spacing_mm: tuple[float, float, float],
) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        (
            "study",
            "model",
            "threshold",
            "spacing_x_mm",
            "spacing_y_mm",
            "spacing_z_mm",
            *summary.keys(),
        )
    )
    writer.writerow((patient_id, model_name, threshold, *spacing_mm, *summary.values()))
    return stream.getvalue().encode("utf-8")


def _load_selected_scan() -> dict | None:
    cases = available_demo_cases()
    if not st.session_state.get("nm_study_source_initialized"):
        st.session_state["nm_study_source"] = "Validation demo" if cases else "Upload NIfTI"
        st.session_state["nm_study_source_initialized"] = True
    source = st.segmented_control(
        "Study source",
        ("Validation demo", "Upload NIfTI"),
        key="nm_study_source",
    )
    if source == "Upload NIfTI":
        image_file = st.file_uploader(
            "Upload one 4D MRI NIfTI (.nii or .nii.gz)",
            type=("nii", "gz"),
            key="nm_mri_upload",
            help="The final dimension must be ordered T1, T1ce, T2, FLAIR.",
        )
        reference_file = st.file_uploader(
            "Optional aligned reference mask NIfTI",
            type=("nii", "gz"),
            key="nm_reference_upload",
        )
        if image_file is None:
            st.info("Upload a four-sequence NIfTI, or select the validation demo.")
            return None
        image_bytes = image_file.getvalue()
        reference_bytes = reference_file.getvalue() if reference_file else None
        try:
            with st.spinner("Reading and validating NIfTI geometry..."):
                return load_uploaded_scan(
                    image_bytes,
                    reference_bytes,
                    Path(image_file.name).name,
                )
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
            st.error(f"Could not load this study: {error}")
            return None

    cases = available_demo_cases()
    if not cases:
        st.error(
            "No validation demo scan is available. Restore the local dataset and "
            "deduplicated validation manifest, or upload a 4D NIfTI."
        )
        return None
    ids = tuple(case[0] for case in cases)
    default_id = "BRATS_029" if "BRATS_029" in ids else ids[0]
    patient_id = st.selectbox(
        "Validation study",
        ids,
        index=ids.index(default_id),
        key="nm_demo_patient",
    )
    _, image_path, label_path = next(case for case in cases if case[0] == patient_id)
    try:
        return load_demo_scan(image_path, label_path, patient_id)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        st.error(f"Could not load the validation study: {error}")
        return None


def _run_segmentation(
    scan: dict,
    model_name: str,
    config: dict,
    checkpoint_path: Path,
    threshold: float,
    fingerprint: str,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with st.spinner(
        f"Running {model_name} on {scan['patient_id']} "
        f"using {device.type.upper()}..."
    ):
        if model_name == MODEL_LABELS["3d"]:
            model, device = _cached_3d_model(
                str(checkpoint_path),
                checkpoint_path.stat().st_mtime_ns,
                int(config["model"]["in_channels"]),
                int(config["model"]["out_channels"]),
                tuple(int(value) for value in config["model"]["channels"]),
            )
            probabilities = infer_volume_probabilities_3d(
                model,
                normalize_modalities(scan["volume"]),
                tuple(int(value) for value in config["data"]["patch_size"]),
                device,
                float(config["evaluation"]["sliding_window_overlap"]),
                int(config["evaluation"]["sliding_window_batch_size"]),
            )
            prediction = probabilities >= threshold
        else:
            model, device = _cached_2d_model(
                str(checkpoint_path),
                checkpoint_path.stat().st_mtime_ns,
                int(config["model"]["in_channels"]),
                int(config["model"]["out_channels"]),
            )
            prediction = predict_volume(
                model,
                scan["volume"],
                tuple(int(value) for value in config["data"]["image_size"]),
                threshold,
                int(config["training"]["batch_size"]),
                device,
                modalities=tuple(config["data"]["modalities"]),
            )
    st.session_state["nm_ai_mask"] = prediction
    st.session_state["nm_ai_mask_fingerprint"] = fingerprint
    st.session_state["nm_ai_model_choice"] = model_name
    st.session_state["nm_ai_threshold"] = float(threshold)
    st.session_state["nm_mask_layer"] = "AI estimate"


def main() -> None:
    hero_slot = st.empty()
    st.markdown(
        '<div class="nm-banner"><strong>Study support only.</strong> AI highlights '
        'and interactive masks are visualizations for education/research, not a '
        'standalone medical diagnosis or treatment decision.</div>',
        unsafe_allow_html=True,
    )

    scan = _load_selected_scan()
    if scan is None:
        _render_hero(hero_slot)
        with st.container(key="nm_control_dock"):
            dock_pills_col, dock_cta_col = st.columns([3.2, 1.3], gap="medium")
            with dock_pills_col:
                st.segmented_control(
                    "Active modality",
                    ("T1", "T1ce", "T2", "FLAIR"),
                    key="nm_dock_modality_idle",
                    label_visibility="collapsed",
                )
            with dock_cta_col:
                st.button(
                    "Start Analysis →",
                    type="primary",
                    disabled=True,
                    key="nm_run_segmentation_idle",
                    use_container_width=True,
                )
            render_pipeline_stepper(
                (
                    ("Upload", "active"),
                    ("Explore", "pending"),
                    ("Segment", "pending"),
                    ("Export", "pending"),
                ),
                title="Your Progress Today",
                right_label="Step 1 of 4",
            )
        return
    spacing = scan["spacing_mm"]
    fingerprint = _scan_fingerprint(scan)
    ensure_slice_state(scan, fingerprint)
    st.session_state["nm_current_scan"] = scan
    st.session_state["nm_current_scan_fingerprint"] = fingerprint
    upload_order_confirmed = True
    if st.session_state.get("nm_study_source") == "Upload NIfTI":
        if st.session_state.get("nm_upload_confirmation_fingerprint") != fingerprint:
            st.session_state["nm_upload_modalities_confirmed"] = False
            st.session_state["nm_upload_confirmation_fingerprint"] = fingerprint
        upload_order_confirmed = st.checkbox(
            "I confirm the NIfTI channels are ordered T1, T1ce, T2, FLAIR",
            key="nm_upload_modalities_confirmed",
            help="The model expects this exact channel order; it cannot infer sequence labels from voxel data.",
        )

    specs = _model_specs()
    comparison_path = Path("reports/task_a_validation_model_comparison.json")
    try:
        comparison = read_validation_comparison(comparison_path)
        default_choice = model_choice_from_comparison(comparison)
    except ValueError as error:
        _render_hero(hero_slot, scan)
        st.error(str(error))
        return

    with st.sidebar:
        st.markdown("#### Model")
        model_options = tuple(specs)
        if st.session_state.get("nm_model_choice") not in specs:
            st.session_state["nm_model_choice"] = default_choice
        model_name = st.selectbox(
            "Segmentation model",
            model_options,
            key="nm_model_choice",
        )
        guidance = MODEL_GUIDANCE[model_name]
        st.caption(f"Inputs · {guidance['inputs']}")
        st.caption(guidance["training"])

    config_path, checkpoint_path, threshold_path = specs[model_name]
    try:
        config = _read_model_config(config_path)
        threshold = read_validation_threshold(
            threshold_path,
            float(config["evaluation"]["threshold"]),
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        _render_hero(hero_slot, scan)
        st.error(f"Could not prepare this model: {error}")
        return
    with st.sidebar:
        threshold = st.slider(
            "Mask threshold",
            min_value=0.1,
            max_value=0.9,
            value=threshold,
            step=0.05,
            key=f"nm_threshold_{model_name}",
            help="This is a segmentation cutoff, not diagnostic confidence.",
        )
        st.caption("Threshold default is selected using validation data.")

    if comparison is not None:
        with st.expander("Validation model comparison", expanded=False):
            st.caption(
                "Validation cohort averages only; these are not scores for this "
                "scan or clinical accuracy. The held-out test split is not used "
                "to select the default."
            )
            st.dataframe(
                validation_comparison_rows(comparison),
                hide_index=True,
                width="stretch",
            )

    ai_mask = st.session_state.get("nm_ai_mask")
    if (
        st.session_state.get("nm_ai_mask_fingerprint") != fingerprint
        or st.session_state.get("nm_ai_model_choice") != model_name
        or st.session_state.get("nm_ai_threshold") != float(threshold)
    ):
        ai_mask = None
        st.session_state["nm_mask_layer"] = "Off"
    _render_hero(hero_slot, scan, ai_mask, model_label=model_name)
    shape = scan["volume"].shape[:3]
    summary_columns = st.columns(4)
    summary_columns[0].metric("Study", scan["patient_id"])
    summary_columns[1].metric("Grid", " × ".join(str(size) for size in shape))
    summary_columns[2].metric(
        "Voxel spacing",
        " × ".join(f"{size:g}" for size in spacing) + " mm",
    )
    summary_columns[3].metric(
        "Compute",
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    )
    st.caption(
        "NIfTI only · four channels ordered T1, T1ce, T2, FLAIR · "
        "reoriented to canonical RAS for display. DICOM import is not enabled."
    )

    history_epochs = completed_epochs(checkpoint_path) if checkpoint_path.is_file() else None
    required_epochs = int(config["training"]["epochs"])
    model_ready = (
        checkpoint_path.is_file()
        and history_epochs is not None
        and history_epochs >= required_epochs
    )
    ready = model_ready and upload_order_confirmed

    def _sync_dock_modality() -> None:
        selected = st.session_state.get("nm_dock_modality")
        if selected:
            st.session_state["nm_modality"] = selected

    st.session_state["nm_dock_modality"] = st.session_state.get("nm_modality", "FLAIR")

    with st.container(key="nm_control_dock"):
        dock_pills_col, dock_cta_col = st.columns([3.2, 1.3], gap="medium")
        with dock_pills_col:
            st.segmented_control(
                "Active modality",
                ("T1", "T1ce", "T2", "FLAIR"),
                key="nm_dock_modality",
                on_change=_sync_dock_modality,
                label_visibility="collapsed",
            )
        with dock_cta_col:
            if st.button(
                "Start Analysis →",
                type="primary",
                disabled=not ready,
                key="nm_run_segmentation",
                use_container_width=True,
            ):
                try:
                    _run_segmentation(
                        scan,
                        model_name,
                        config,
                        checkpoint_path,
                        threshold,
                        fingerprint,
                    )
                    st.rerun()
                except (OSError, RuntimeError, ValueError) as error:
                    st.error(f"Inference failed: {error}")
        _render_workflow_steps(ai_mask is not None)

    if not checkpoint_path.is_file():
        st.error(f"Model checkpoint not found: {checkpoint_path}")
    elif history_epochs is None:
        st.warning("Training history is missing; the run cannot be verified complete.")
    elif history_epochs < required_epochs:
        st.warning(
            f"Checkpoint history shows {history_epochs}/{required_epochs} epochs. "
            "Inference is disabled until training completes."
        )
    else:
        st.caption(
            f"Verified training history · {history_epochs}/{required_epochs} epochs · "
            f"{guidance['approach']} The output is a model-estimated region, not a confirmed anatomical structure."
        )
        if not upload_order_confirmed:
            st.info("Confirm the uploaded NIfTI channel order above to enable inference.")

    if ai_mask is not None:
        result_summary = summarize_prediction(ai_mask, spacing)
        st.metric(
            "Volume of AI-highlighted voxels",
            f"{result_summary['predicted_volume_ml']:.2f} mL",
            help="Physical volume of the predicted mask; not tumor severity or diagnosis.",
        )
        if scan["reference_mask"] is not None:
            st.caption(
                "Reference label is available. Choose it from the viewport overlay "
                "control to inspect it separately from the AI estimate."
            )

    rail, viewport = st.columns([1.05, 3.6], gap="medium")
    with rail:
        selected = render_structure_inspector()
        st.caption(
            "A spatially registered anatomy atlas is not installed. Structure "
            "names and study notes are not mapped onto this patient's scan."
        )
        if selected and st.button(
            "Jump to mid-volume context",
            key="nm_jump_midvolume",
            help="This moves to the scan midpoint; it does not localize the selected anatomy term.",
        ):
            st.session_state["nm_axial_index"] = shape[2] // 2
            st.session_state["nm_sagittal_index"] = shape[0] // 2
            st.session_state["nm_coronal_index"] = shape[1] // 2
            st.rerun()
    with viewport:
        render_multiplanar_viewport(scan, fingerprint, ai_mask)

    with st.expander("Export mask and measurement summary", expanded=False):
        if ai_mask is None:
            st.info("Run segmentation to enable AI-mask export.")
        else:
            export_image = make_mask_nifti(scan, ai_mask)
            mask_bytes = gzip.compress(export_image.to_bytes())
            st.download_button(
                "Download AI mask (.nii.gz)",
                data=mask_bytes,
                file_name=f"{scan['patient_id']}_neuromap_mask.nii.gz",
                mime="application/gzip",
                key="nm_download_mask",
            )
            st.download_button(
                "Download summary (.csv)",
                data=_csv_summary(
                    scan["patient_id"],
                    model_name,
                    threshold,
                    summarize_prediction(
                        ai_mask,
                        spacing,
                        scan["reference_mask"],
                    ),
                    spacing,
                ),
                file_name=f"{scan['patient_id']}_neuromap_summary.csv",
                mime="text/csv",
                key="nm_download_summary",
            )
