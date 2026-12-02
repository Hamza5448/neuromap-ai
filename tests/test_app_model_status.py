import json

import numpy as np
import pytest

from app import (
    _completed_epochs,
    _default_model_choice,
    _marked_voxel_percentage,
    _read_validation_threshold,
    _validation_comparison_rows,
)


def test_completed_epochs_reads_latest_training_history(tmp_path):
    checkpoint = tmp_path / "model.pt"
    history = tmp_path / "model_history.csv"
    history.write_text("epoch,train_loss,validation_loss\n49,0.2,0.3\n", encoding="utf-8")

    assert _completed_epochs(checkpoint) == 49


def test_completed_epochs_reports_missing_history(tmp_path):
    checkpoint = tmp_path / "model.pt"

    assert _completed_epochs(checkpoint) is None


def test_default_model_choice_uses_validation_comparison(tmp_path):
    comparison = tmp_path / "comparison.json"
    comparison.write_text(
        json.dumps({"selection_split": "validation", "selected_model": "3d"}),
        encoding="utf-8",
    )

    assert _default_model_choice(comparison) == "3D U-Net"


def test_default_model_choice_rejects_test_split(tmp_path):
    comparison = tmp_path / "comparison.json"
    comparison.write_text(
        json.dumps({"selection_split": "test", "selected_model": "3d"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="validation"):
        _default_model_choice(comparison)


def test_validation_comparison_rows_explain_validation_metrics():
    report = {
        "models": [
            {
                "name": "augmented",
                "threshold": 0.75,
                "mean_metrics": {
                    "dice": 0.8861,
                    "sensitivity": 0.8912,
                    "volumetric_error_ml": 9.7987,
                },
            }
        ]
    }

    rows = _validation_comparison_rows(report)

    assert rows[0]["Model"] == "Augmented multimodal 2D U-Net"
    assert rows[0]["Mean Dice"] == "0.886"
    assert rows[0]["Mean sensitivity"] == "0.891"
    assert rows[0]["Mean absolute volume error"] == "9.8 mL"
    assert rows[0]["Validation threshold"] == "0.75"


def test_marked_voxel_percentage_is_scan_fraction_not_severity():
    prediction = np.array([True, False, True, False])

    assert _marked_voxel_percentage(prediction) == 50.0


def test_marked_voxel_percentage_rejects_empty_mask():
    with pytest.raises(ValueError, match="at least one voxel"):
        _marked_voxel_percentage(np.array([], dtype=bool))


def test_threshold_default_uses_validation_report_only(tmp_path):
    report = tmp_path / "thresholds.json"
    report.write_text(
        json.dumps({"split": "validation", "selected_threshold": 0.65}),
        encoding="utf-8",
    )

    assert _read_validation_threshold(report, 0.5) == 0.65


def test_threshold_default_rejects_test_split(tmp_path):
    report = tmp_path / "thresholds.json"
    report.write_text(
        json.dumps({"split": "test", "selected_threshold": 0.65}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="validation"):
        _read_validation_threshold(report, 0.5)
