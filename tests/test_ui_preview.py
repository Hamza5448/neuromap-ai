import numpy as np
import pytest

from src.neuromap.ui.atlas_page import _sagittal_preview


def test_sagittal_preview_is_rgb_and_preserves_center_slice_geometry():
    volume = np.zeros((8, 10, 12, 4), dtype=np.float32)
    volume[..., 3] = np.arange(12, dtype=np.float32)[None, None, :]
    scan = {"volume": volume}

    preview = _sagittal_preview(scan)

    assert preview.shape == (12, 10, 3)
    assert preview.dtype == np.uint8
    assert np.isfinite(preview).all()


def test_sagittal_preview_marks_ai_mask_without_mutating_scan():
    volume = np.ones((8, 10, 12, 4), dtype=np.float32)
    scan = {"volume": volume}
    mask = np.zeros(volume.shape[:3], dtype=bool)
    mask[4, 3, 5] = True

    plain_preview = _sagittal_preview(scan)
    marked_preview = _sagittal_preview(scan, mask)

    assert marked_preview[5, 3, 0] > plain_preview[5, 3, 0]
    assert np.array_equal(volume, np.ones_like(volume))


def test_sagittal_preview_rejects_mismatched_mask_geometry():
    scan = {"volume": np.ones((8, 10, 12, 4), dtype=np.float32)}
    mask = np.zeros((8, 10, 11), dtype=bool)

    with pytest.raises(ValueError, match="geometry"):
        _sagittal_preview(scan, mask)
