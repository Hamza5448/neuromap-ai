"""Validated model, threshold, and comparison-report metadata for the app."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

MODEL_LABELS = {
    "baseline": "Unaugmented multimodal 2D U-Net",
    "augmented": "Augmented multimodal 2D U-Net",
    "flair": "FLAIR-only 2D U-Net",
    "3d": "3D U-Net",
}

MODEL_GUIDANCE = {
    MODEL_LABELS["baseline"]: {
        "inputs": "T1, T1ce, T2, and FLAIR",
        "approach": "Processes one axial slice at a time.",
        "training": "Unaugmented multimodal 2D comparison model.",
    },
    MODEL_LABELS["augmented"]: {
        "inputs": "T1, T1ce, T2, and FLAIR",
        "approach": "Processes one axial slice at a time.",
        "training": "Paired in-plane augmentation was used during training.",
    },
    MODEL_LABELS["flair"]: {
        "inputs": "FLAIR only",
        "approach": "Processes one axial FLAIR slice at a time.",
        "training": "Single-sequence comparison model.",
    },
    MODEL_LABELS["3d"]: {
        "inputs": "T1, T1ce, T2, and FLAIR",
        "approach": "Processes overlapping 3D image patches.",
        "training": "3D context; memory use and inference time can be higher.",
    },
}


def completed_epochs(checkpoint_path: Path) -> int | None:
    history_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_history.csv")
    if not history_path.is_file():
        return None
    last_epoch = 0
    with history_path.open(encoding="utf-8", newline="") as history_file:
        for row in csv.reader(history_file):
            if not row or row[0] == "epoch":
                continue
            try:
                last_epoch = int(row[0])
            except ValueError as error:
                raise ValueError(
                    f"Invalid epoch in training history: {history_path}"
                ) from error
    return last_epoch


def read_validation_comparison(comparison_path: Path) -> dict | None:
    if not comparison_path.is_file():
        return None
    try:
        report = json.loads(comparison_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not read validation model comparison: {comparison_path}"
        ) from error
    if not isinstance(report, dict):
        raise ValueError("The validation model comparison must be a JSON object.")
    if report.get("selection_split") != "validation":
        raise ValueError("The app model default must come from validation results.")
    return report


def model_choice_from_comparison(report: dict | None) -> str:
    if report is None:
        return MODEL_LABELS["baseline"]
    try:
        return MODEL_LABELS[report["selected_model"]]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"Unknown selected model in comparison report: {error.args[0]}"
        ) from error


def validation_comparison_rows(report: dict) -> list[dict[str, str]]:
    models = report.get("models")
    if not isinstance(models, list):
        raise ValueError("The validation comparison does not contain model results.")
    rows = []
    for candidate in models:
        metrics = candidate.get("mean_metrics") if isinstance(candidate, dict) else None
        if not isinstance(metrics, dict):
            raise ValueError("A validation model result is missing mean metrics.")
        try:
            model_name = MODEL_LABELS[candidate["name"]]
            dice = float(metrics["dice"])
            sensitivity = float(metrics["sensitivity"])
            volume_error = float(metrics["volumetric_error_ml"])
            threshold = float(candidate["threshold"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "A validation model result is missing a required metric."
            ) from error
        if not all(
            np.isfinite(value)
            for value in (dice, sensitivity, volume_error, threshold)
        ):
            raise ValueError("A validation model result contains non-finite metrics.")
        rows.append(
            {
                "Model": model_name,
                "Mean Dice": f"{dice:.3f}",
                "Mean sensitivity": f"{sensitivity:.3f}",
                "Mean absolute volume error": f"{volume_error:.1f} mL",
                "Validation threshold": f"{threshold:.2f}",
            }
        )
    return rows


def read_validation_threshold(
    report_path: Path,
    configured_threshold: float,
) -> float:
    if not report_path.is_file():
        return configured_threshold
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not read validation threshold report: {report_path}"
        ) from error
    if not isinstance(report, dict):
        raise ValueError("The validation threshold report must be a JSON object.")
    if report.get("split") != "validation":
        raise ValueError("The app threshold must come from validation results.")
    try:
        threshold = float(report["selected_threshold"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Could not read validation threshold report: {report_path}"
        ) from error
    if not 0 < threshold < 1:
        raise ValueError(f"Invalid selected threshold in {report_path}.")
    return threshold


def model_specs() -> dict[str, tuple[Path, Path, Path]]:
    base = Path.cwd()
    return {
        MODEL_LABELS["baseline"]: (
            base / "configs/task_a_multimodal.yaml",
            base / "artifacts/checkpoints/baseline_deduplicated.pt",
            base / "reports/task_a_multimodal_unaugmented_thresholds.json",
        ),
        MODEL_LABELS["augmented"]: (
            base / "configs/task_a_multimodal.yaml",
            base / "artifacts/checkpoints/baseline_augmented.pt",
            base / "reports/task_a_multimodal_augmented_thresholds.json",
        ),
        MODEL_LABELS["flair"]: (
            base / "configs/task_a_flair.yaml",
            base / "artifacts/checkpoints/flair_deduplicated.pt",
            base / "reports/task_a_flair_thresholds.json",
        ),
        MODEL_LABELS["3d"]: (
            base / "configs/task_a_3d.yaml",
            base / "artifacts/checkpoints/unet_3d_deduplicated.pt",
            base / "reports/task_a_3d_thresholds.json",
        ),
    }
