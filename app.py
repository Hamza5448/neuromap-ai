"""Streamlit workflow for multimodal MRI segmentation and volume export."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import streamlit as st
import torch
import yaml

from src.neuromap.application import (
    grayscale_rgb,
    load_mri_array,
    load_nifti_bytes,
    load_reference_mask,
    mask_nifti_bytes,
    predict_volume,
    segmentation_overlay,
    summarize_prediction,
    validate_multimodal_image,
)
from src.neuromap.data_loader import load_split_manifest
from src.neuromap.inference import load_checkpoint


@st.cache_resource(show_spinner=False)
def _cached_model(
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


def _read_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Model configuration not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if len(config["data"]["modalities"]) != config["model"]["in_channels"]:
        raise ValueError("Configured modalities must match the model input channels.")
    if tuple(config["data"]["modalities"]) != ("t1", "t1ce", "t2", "flair"):
        raise ValueError("The Stage A app requires the four-modality model.")
    return config


def _load_uploaded_nifti(uploaded_file) -> nib.Nifti1Image:
    try:
        return load_nifti_bytes(uploaded_file.getvalue())
    except (
        EOFError,
        OSError,
        ValueError,
        gzip.BadGzipFile,
        nib.filebasedimages.ImageFileError,
    ) as error:
        raise ValueError(f"Could not read the uploaded NIfTI file: {error}") from error


def _load_preloaded_case():
    manifest_path = Path("artifacts/splits/task01_brain_tumour_deduplicated.json")
    if not manifest_path.is_file():
        st.error(f"Preloaded sample manifest not found: {manifest_path}")
        return None
    cases = [
        case
        for case in load_split_manifest(manifest_path)["validation"]
        if case.image_path.is_file() and case.label_path is not None
    ]
    if not cases:
        st.error("No preloaded validation samples are available at the manifest paths.")
        return None
    st.caption("Preloaded samples are drawn from validation; the held-out test split is reserved.")
    selected_id = st.selectbox(
        "Preloaded validation patient",
        [case.patient_id for case in cases],
    )
    return next(case for case in cases if case.patient_id == selected_id)


def _summary_csv(
    patient_id: str,
    threshold: float,
    summary: dict[str, float],
    spacing_mm: tuple[float, float, float],
) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("patient_id", "threshold", "spacing_x_mm", "spacing_y_mm", "spacing_z_mm", *summary))
    writer.writerow(
        (
            patient_id,
            threshold,
            *spacing_mm,
            *summary.values(),
        )
    )
    return output.getvalue().encode("utf-8")


def main() -> None:
    st.set_page_config(page_title="NeuroMap AI", layout="wide")
    st.title("NeuroMap AI")
    st.caption("Research prototype for multimodal brain MRI segmentation and volume analysis.")
    st.warning(
        "Not a medical device. Segmentation and measurements are research outputs, "
        "not diagnoses or treatment advice."
    )

    config_path = Path(os.environ.get("NEUROMAP_CONFIG", "configs/task_a_multimodal.yaml"))
    checkpoint_path = Path(
        os.environ.get(
            "NEUROMAP_CHECKPOINT",
            "artifacts/checkpoints/task_a_multimodal_augmented_deduplicated.pt",
        )
    )
    try:
        config = _read_config(config_path)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        st.error(str(error))
        return

    with st.sidebar:
        st.header("Inference settings")
        threshold = st.slider(
            "Probability threshold",
            min_value=0.1,
            max_value=0.9,
            value=float(config["evaluation"]["threshold"]),
            step=0.05,
        )
        st.caption(f"Checkpoint: {checkpoint_path}")

    source = st.radio("Study source", ("Upload a 4D NIfTI", "Preloaded sample"))
    image: nib.Nifti1Image | None = None
    reference_image: nib.Nifti1Image | None = None
    patient_id = "uploaded-study"
    uploaded_reference = None
    upload_fingerprint: str | None = None

    if source == "Upload a 4D NIfTI":
        uploaded_image = st.file_uploader(
            "MRI volume (.nii or .nii.gz)",
            type=("nii", "gz"),
            help="One 4D NIfTI with the last axis ordered T1, T1ce, T2, FLAIR.",
        )
        uploaded_reference = st.file_uploader(
            "Optional reference mask (.nii or .nii.gz)",
            type=("nii", "gz"),
        )
        confirmed_order = st.checkbox(
            "I confirm the input channel order is T1, T1ce, T2, FLAIR."
        )
        if uploaded_image is None:
            st.info("Upload a compatible 4D NIfTI volume to begin.")
            return
        patient_id = Path(uploaded_image.name).name
        upload_fingerprint = hashlib.sha256(uploaded_image.getvalue()).hexdigest()
        try:
            image = _load_uploaded_nifti(uploaded_image)
            if uploaded_reference is not None:
                reference_image = _load_uploaded_nifti(uploaded_reference)
        except ValueError as error:
            st.error(str(error))
            return
        if not confirmed_order:
            st.info("Confirm the modality order before running inference.")
            return
    else:
        selected_case = _load_preloaded_case()
        if selected_case is None:
            return
        patient_id = selected_case.patient_id
        image = nib.load(str(selected_case.image_path))
        reference_image = nib.load(str(selected_case.label_path))

    if image is None:
        st.error("No MRI volume is selected.")
        return
    try:
        spacing_mm = validate_multimodal_image(image)
        image_array = load_mri_array(image)
        reference_mask = (
            load_reference_mask(reference_image, image)
            if reference_image is not None
            else None
        )
    except ValueError as error:
        st.error(str(error))
        return

    st.write(
        f"Volume shape: {image_array.shape[:3]} | "
        f"Voxel spacing: {spacing_mm} mm | "
        f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}"
    )
    checkpoint_exists = checkpoint_path.is_file()
    if not checkpoint_exists:
        st.error(
            f"Trained checkpoint not found: {checkpoint_path}. "
            "Complete the fresh baseline training run before inference."
        )

    if upload_fingerprint is not None:
        source_key = upload_fingerprint
    else:
        source_key = hashlib.sha256(
            (
                patient_id
                + str(image.shape)
                + str(tuple(np.round(image.affine.ravel(), 6)))
            ).encode("utf-8")
        ).hexdigest()
    result_key = f"result_{source_key}_{threshold:.2f}"
    if st.button("Run segmentation", disabled=not checkpoint_exists):
        try:
            model, device = _cached_model(
                str(checkpoint_path),
                checkpoint_path.stat().st_mtime_ns,
                config["model"]["in_channels"],
                config["model"]["out_channels"],
            )
            with st.spinner("Running 3D volume inference..."):
                prediction = predict_volume(
                    model,
                    image_array,
                    tuple(config["data"]["image_size"]),
                    threshold,
                    config["training"]["batch_size"],
                    device,
                )
            st.session_state[result_key] = prediction
        except (RuntimeError, ValueError) as error:
            st.error(f"Inference failed: {error}")
            return

    prediction = st.session_state.get(result_key)
    if prediction is None:
        return

    summary = summarize_prediction(prediction, spacing_mm, reference_mask)
    st.subheader("Measurement")
    st.metric("Predicted whole-tumor volume", f"{summary['predicted_volume_ml']:.2f} mL")
    if reference_mask is not None:
        columns = st.columns(4)
        for column, metric in zip(
            columns,
            ("dice", "iou", "sensitivity", "volumetric_error_ml"),
        ):
            suffix = " mL" if metric == "volumetric_error_ml" else ""
            column.metric(metric.replace("_", " ").title(), f"{summary[metric]:.4f}{suffix}")

    modality_names = ("T1", "T1ce", "T2", "FLAIR")
    modality_index = modality_names.index(
        st.selectbox("Display modality", modality_names, index=3)
    )
    slice_index = st.slider(
        "Axial slice",
        min_value=0,
        max_value=image_array.shape[2] - 1,
        value=image_array.shape[2] // 2,
    )
    base = grayscale_rgb(image_array[:, :, slice_index, modality_index])
    overlay = segmentation_overlay(
        base,
        prediction[:, :, slice_index],
        reference_mask[:, :, slice_index] if reference_mask is not None else None,
    )
    left, right = st.columns(2)
    left.image(base, caption=f"{modality_names[modality_index]} MRI", use_container_width=True)
    right.image(
        overlay,
        caption=(
            "Reference overlap: yellow=match, red=false positive, cyan=false negative"
            if reference_mask is not None
            else "Prediction overlay: red=predicted tumor"
        ),
        use_container_width=True,
    )

    st.download_button(
        "Download segmentation mask (.nii)",
        data=mask_nifti_bytes(prediction, image),
        file_name=f"{Path(patient_id).stem}_neuromap_mask.nii",
        mime="application/octet-stream",
    )
    st.download_button(
        "Download measurement summary (.csv)",
        data=_summary_csv(patient_id, threshold, summary, spacing_mm),
        file_name=f"{Path(patient_id).stem}_neuromap_summary.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
