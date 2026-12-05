"""Cached loading and validation of demo or uploaded NIfTI scans."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import streamlit as st

from ..application import load_nifti_bytes, validate_multimodal_image
from ..data_loader import PatientCase, load_split_manifest
from ..preprocessing import prepare_mask


@st.cache_data(show_spinner=False, max_entries=3)
def load_demo_cases(manifest_path: str) -> tuple[tuple[str, str, str], ...]:
    splits = load_split_manifest(manifest_path)
    return tuple(
        (case.patient_id, str(case.image_path), str(case.label_path))
        for case in splits["validation"]
        if case.label_path is not None
        and case.image_path.is_file()
        and case.label_path.is_file()
    )


def available_demo_cases() -> tuple[tuple[str, str, str], ...]:
    manifest_path = Path("artifacts/splits/task01_brain_tumour_deduplicated.json")
    if manifest_path.is_file():
        cases = load_demo_cases(str(manifest_path.resolve()))
        if cases:
            return cases
    bundled_dir = Path("assets/demo_scans")
    bundled = (
        (
            "BRATS_029",
            bundled_dir / "BRATS_029.nii.gz",
            bundled_dir / "BRATS_029_mask.nii.gz",
        ),
        (
            "BRATS_HEALTHY",
            bundled_dir / "BRATS_HEALTHY.nii.gz",
            bundled_dir / "BRATS_HEALTHY_mask.nii.gz",
        ),
    )
    return tuple(
        (patient_id, str(img_path), str(lbl_path))
        for patient_id, img_path, lbl_path in bundled
        if img_path.is_file() and lbl_path.is_file()
    )


def _validated_scan(
    image: nib.Nifti1Image,
    reference: nib.Nifti1Image | None,
    patient_id: str,
) -> dict:
    canonical_image = nib.as_closest_canonical(image)
    spacing = validate_multimodal_image(canonical_image)
    volume = np.asarray(canonical_image.dataobj, dtype=np.float32)
    if not np.isfinite(volume).all():
        raise ValueError("The scan contains non-finite voxel values.")
    reference_mask = None
    if reference is not None:
        canonical_reference = nib.as_closest_canonical(reference)
        if canonical_reference.shape != canonical_image.shape[:3]:
            raise ValueError("Reference mask dimensions must match the scan.")
        if not np.allclose(
            canonical_reference.affine,
            canonical_image.affine,
            rtol=0,
            atol=1e-4,
        ):
            raise ValueError("Reference mask geometry must match the scan.")
        reference_mask = prepare_mask(
            np.asarray(canonical_reference.dataobj)
        ).astype(bool)
    return {
        "patient_id": patient_id,
        "volume": volume,
        "reference_mask": reference_mask,
        "affine": np.asarray(canonical_image.affine, dtype=np.float64),
        "spacing_mm": tuple(float(value) for value in spacing),
    }


@st.cache_data(show_spinner="Loading validation scan...", max_entries=2)
def load_demo_scan(image_path: str, label_path: str, patient_id: str) -> dict:
    image = nib.load(image_path)
    reference = nib.load(label_path)
    return _validated_scan(image, reference, patient_id)


@st.cache_data(show_spinner=False, max_entries=2)
def load_uploaded_scan(image_bytes: bytes, reference_bytes: bytes | None, name: str) -> dict:
    image = load_nifti_bytes(image_bytes)
    reference = load_nifti_bytes(reference_bytes) if reference_bytes else None
    return _validated_scan(image, reference, name)


def scan_fingerprint(scan: dict) -> str:
    volume = scan["volume"]
    return (
        f"{scan['patient_id']}:{volume.shape}:"
        f"{hash(scan['affine'].tobytes())}:{hash(volume.data.tobytes())}"
    )


def make_scan_nifti(scan: dict) -> nib.Nifti1Image:
    header = nib.Nifti1Header()
    header.set_data_dtype(np.float32)
    return nib.Nifti1Image(scan["volume"], scan["affine"], header)


def make_mask_nifti(scan: dict, mask: np.ndarray) -> nib.Nifti1Image:
    header = nib.Nifti1Header()
    header.set_data_dtype(np.uint8)
    return nib.Nifti1Image(
        np.asarray(mask, dtype=np.uint8),
        scan["affine"],
        header,
    )
