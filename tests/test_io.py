from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tf3_demo.config import DemoConfig
from tf3_demo.io import (
    VolumeInputError,
    _find_single_dicom_series,
    image_array_zyx,
    load_nifti_volume,
    load_uploaded_volume,
    output_filenames,
    reorient_to_ras,
    restore_mask_to_original,
    safe_extract_dicom_zip,
    sanitized_case_id,
)


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_safe_zip_rejects_path_traversal(tmp_path: Path) -> None:
    archive = _zip_bytes({"../outside.dcm": b"not dicom"})
    with pytest.raises(VolumeInputError, match="unsafe path"):
        safe_extract_dicom_zip(archive, tmp_path / "extract", DemoConfig())
    assert not (tmp_path / "outside.dcm").exists()


def test_safe_zip_rejects_extreme_compression_ratio(tmp_path: Path) -> None:
    archive = _zip_bytes({"slice.dcm": b"0" * 50_000})
    config = DemoConfig(max_zip_compression_ratio=2)
    with pytest.raises(VolumeInputError, match="compression ratio"):
        safe_extract_dicom_zip(archive, tmp_path / "extract", config)


def test_case_and_output_names_are_sanitized() -> None:
    assert sanitized_case_id("../../Patient Name.nii.gz") == "Patient_Name"
    assert output_filenames("Patient Name") == {
        "mask": "Patient_Name_seg.nii.gz",
        "video": "Patient_Name_turntable.mp4",
        "legend": "Patient_Name_labels.csv",
    }


def test_unsupported_upload_is_rejected() -> None:
    with pytest.raises(VolumeInputError, match="Supported uploads"):
        load_uploaded_volume("volume.mha", b"not an image")


def test_nifti_load_ras_and_inverse_geometry() -> None:
    sitk = pytest.importorskip("SimpleITK")
    nib = pytest.importorskip("nibabel")
    array = np.arange(8 * 9 * 10, dtype=np.int16).reshape(8, 9, 10)
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((0.31, 0.42, 0.53))
    image.SetOrigin((11.0, -7.0, 4.0))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0))

    with __import__("tempfile").TemporaryDirectory() as directory:
        path = Path(directory) / "case.nii.gz"
        sitk.WriteImage(image, str(path))
        canonical = nib.as_closest_canonical(nib.load(path)).get_fdata().transpose(2, 1, 0)
        loaded = load_uploaded_volume(path.name, path.read_bytes())

    assert loaded.metadata.size_xyz == image.GetSize()
    assert loaded.model_image.GetDimension() == 3
    assert sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(
        loaded.model_image.GetDirection()
    ) == "RAS"
    np.testing.assert_array_equal(image_array_zyx(loaded.model_image), canonical)

    original_mask = sitk.GetImageFromArray((array % 7 == 0).astype(np.uint8))
    original_mask.CopyInformation(image)
    mask_ras = reorient_to_ras(original_mask)
    restored = restore_mask_to_original(mask_ras, original_mask)
    assert restored.GetSize() == original_mask.GetSize()
    assert restored.GetSpacing() == original_mask.GetSpacing()
    assert restored.GetOrigin() == original_mask.GetOrigin()
    assert restored.GetDirection() == original_mask.GetDirection()
    np.testing.assert_array_equal(image_array_zyx(restored), image_array_zyx(original_mask))


def test_server_side_nifti_sample_loads_without_byte_copy(tmp_path: Path) -> None:
    sitk = pytest.importorskip("SimpleITK")
    image = sitk.GetImageFromArray(np.zeros((8, 9, 10), dtype=np.int16))
    path = tmp_path / "ToothFairy3F_009_0000.nii.gz"
    sitk.WriteImage(image, str(path))

    loaded = load_nifti_volume(path)

    assert loaded.case_id == "ToothFairy3F_009_0000"
    assert loaded.metadata.source_format == "Built-in NIfTI"
    assert loaded.metadata.size_xyz == (10, 9, 8)


def test_multiple_dicom_series_are_rejected(tmp_path: Path) -> None:
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    paths: list[Path] = []
    for series_number in range(2):
        series_uid = generate_uid()
        for instance in range(2):
            path = tmp_path / f"series{series_number}_{instance}.dcm"
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID = CTImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            dataset = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
            dataset.SeriesInstanceUID = series_uid
            dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            dataset.SOPClassUID = CTImageStorage
            dataset.ImagePositionPatient = [0, 0, instance]
            dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            dataset.InstanceNumber = instance + 1
            dataset.save_as(path)
            paths.append(path)

    with pytest.raises(VolumeInputError, match="2 DICOM image series"):
        _find_single_dicom_series(paths)
