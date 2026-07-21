from __future__ import annotations

import numpy as np
import pytest

from tf3_demo.io import LoadedVolume, VolumeMetadata, image_array_zyx, reorient_to_ras
from tf3_demo.pipeline import label_legend_csv, segment_loaded_volume


class FakePredictor:
    def predict_array(self, input_image, properties):
        prediction = np.zeros(input_image.shape[1:], dtype=np.uint8)
        prediction[2:-2, 2:-2, 2:-2] = 1
        return prediction


def test_mocked_pipeline_preserves_geometry_and_exports_nifti() -> None:
    sitk = pytest.importorskip("SimpleITK")
    pytest.importorskip("nnunetv2")
    image = sitk.GetImageFromArray(np.zeros((12, 13, 14), dtype=np.int16))
    image.SetSpacing((0.3, 0.4, 0.5))
    image.SetOrigin((3.0, 4.0, 5.0))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0))
    metadata = VolumeMetadata("NIfTI", image.GetSize(), image.GetSpacing(), "LPI", 0, 0, 0, 0, 12 * 13 * 14)
    loaded = LoadedVolume("case", image, reorient_to_ras(image), metadata, [])

    result = segment_loaded_volume(
        loaded,
        predictor=FakePredictor(),
        checkpoint_sha256="test",
        render_video=False,
    )
    assert result.mask_image.GetSize() == image.GetSize()
    assert result.mask_image.GetSpacing() == image.GetSpacing()
    assert result.mask_image.GetOrigin() == image.GetOrigin()
    assert result.mask_image.GetDirection() == image.GetDirection()
    assert np.count_nonzero(image_array_zyx(result.mask_image)) > 0
    assert result.mask_nifti_bytes[:2] == b"\x1f\x8b"
    assert b"Lower jawbone" in label_legend_csv(result.labels)
    assert result.peak_vram_mib >= 0
    assert result.patch_batch_size == 1
    assert result.logit_resample_device == "cpu"
    assert result.logit_chunk_size == 0
