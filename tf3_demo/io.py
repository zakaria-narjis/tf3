from __future__ import annotations

import io
import re
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

import numpy as np

from .config import DemoConfig


class VolumeInputError(ValueError):
    """Raised when an uploaded object is not a safe, supported CBCT volume."""


@dataclass(frozen=True)
class VolumeMetadata:
    source_format: str
    size_xyz: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    orientation: str
    intensity_min: float
    intensity_max: float
    intensity_p01: float
    intensity_p99: float
    voxel_count: int


@dataclass
class LoadedVolume:
    case_id: str
    original_image: "object"
    model_image: "object"
    metadata: VolumeMetadata
    warnings: list[str]


def _sitk():
    try:
        import SimpleITK as sitk
    except ImportError as exc:  # pragma: no cover - dependency diagnostic
        raise RuntimeError("SimpleITK is required to read CBCT volumes") from exc
    return sitk


def sanitized_case_id(filename: str) -> str:
    name = Path(filename).name
    lowered = name.lower()
    for suffix in (".nii.gz", ".nii", ".zip"):
        if lowered.endswith(suffix):
            name = name[: -len(suffix)]
            break
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_-")
    return clean[:80] or "cbct_case"


def output_filenames(case_id: str) -> dict[str, str]:
    safe_case_id = sanitized_case_id(case_id)
    return {
        "mask": f"{safe_case_id}_seg.nii.gz",
        "video": f"{safe_case_id}_turntable.mp4",
        "legend": f"{safe_case_id}_labels.csv",
    }


def _validate_zip_member(info: zipfile.ZipInfo) -> None:
    path = PurePosixPath(info.filename.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise VolumeInputError("The DICOM ZIP contains an unsafe path")
    mode = (info.external_attr >> 16) & 0xFFFF
    if mode and stat.S_ISLNK(mode):
        raise VolumeInputError("Symbolic links are not allowed in a DICOM ZIP")
    if info.flag_bits & 0x1:
        raise VolumeInputError("Encrypted ZIP members are not supported")


def safe_extract_dicom_zip(
    archive_bytes: bytes,
    destination: Path,
    config: DemoConfig,
) -> list[Path]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(archive_bytes))
    except (zipfile.BadZipFile, OSError) as exc:
        raise VolumeInputError("The uploaded file is not a valid ZIP archive") from exc

    with archive:
        members = archive.infolist()
        if len(members) > config.max_archive_members:
            raise VolumeInputError(
                f"The archive has {len(members)} entries; the limit is {config.max_archive_members}"
            )
        total_size = sum(member.file_size for member in members)
        if total_size > config.max_uncompressed_bytes:
            raise VolumeInputError("The uncompressed DICOM archive exceeds the 4 GiB safety limit")
        compressed_size = sum(member.compress_size for member in members if not member.is_dir())
        if total_size and compressed_size == 0:
            raise VolumeInputError("The DICOM ZIP has an invalid compressed size")
        if compressed_size and total_size / compressed_size > config.max_zip_compression_ratio:
            raise VolumeInputError("The DICOM ZIP exceeds the allowed compression ratio")

        extracted: list[Path] = []
        destination_resolved = destination.resolve()
        for member in members:
            _validate_zip_member(member)
            if member.is_dir():
                continue
            relative = PurePosixPath(member.filename.replace("\\", "/"))
            target = destination.joinpath(*relative.parts)
            resolved = target.resolve()
            if destination_resolved not in resolved.parents:
                raise VolumeInputError("The DICOM ZIP contains an unsafe extraction path")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            extracted.append(target)
        if not extracted:
            raise VolumeInputError("The DICOM ZIP is empty")
        return extracted


def _dicom_sort_key(dataset: object, path: Path) -> tuple[float, int, str]:
    position = getattr(dataset, "ImagePositionPatient", None)
    orientation = getattr(dataset, "ImageOrientationPatient", None)
    projected_position = 0.0
    if position is not None and orientation is not None and len(position) == 3 and len(orientation) == 6:
        row = np.asarray(orientation[:3], dtype=float)
        column = np.asarray(orientation[3:], dtype=float)
        normal = np.cross(row, column)
        projected_position = float(np.dot(np.asarray(position, dtype=float), normal))
    instance = int(getattr(dataset, "InstanceNumber", 0) or 0)
    return projected_position, instance, path.name


def _find_single_dicom_series(files: Iterable[Path]) -> list[str]:
    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover - dependency diagnostic
        raise RuntimeError("pydicom is required to inspect DICOM ZIP uploads") from exc

    groups: dict[str, list[tuple[Path, object]]] = {}
    tags = [
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "ImagePositionPatient",
        "ImageOrientationPatient",
        "InstanceNumber",
    ]
    for path in files:
        try:
            dataset = pydicom.dcmread(
                path,
                stop_before_pixels=True,
                force=False,
                specific_tags=tags,
            )
        except Exception:
            continue
        series_uid = str(getattr(dataset, "SeriesInstanceUID", "") or "")
        if series_uid:
            groups.setdefault(series_uid, []).append((path, dataset))

    usable = {uid: items for uid, items in groups.items() if len(items) >= 2}
    if not usable:
        raise VolumeInputError("No reconstructable DICOM image series was found in the ZIP")
    if len(usable) != 1:
        raise VolumeInputError(
            f"The ZIP contains {len(usable)} DICOM image series; upload exactly one series"
        )

    items = next(iter(usable.values()))
    items.sort(key=lambda item: _dicom_sort_key(item[1], item[0]))
    return [str(path) for path, _ in items]


def _read_dicom_zip(archive_bytes: bytes, config: DemoConfig) -> object:
    sitk = _sitk()
    with tempfile.TemporaryDirectory(prefix="tf3_dicom_") as directory:
        paths = safe_extract_dicom_zip(archive_bytes, Path(directory), config)
        series_files = _find_single_dicom_series(paths)
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(series_files)
        try:
            return reader.Execute()
        except RuntimeError as exc:
            raise VolumeInputError("The DICOM slices could not be reconstructed as one 3D volume") from exc


def _read_nifti(filename: str, data: bytes) -> object:
    sitk = _sitk()
    suffix = ".nii.gz" if filename.lower().endswith(".nii.gz") else ".nii"
    with tempfile.TemporaryDirectory(prefix="tf3_nifti_") as directory:
        path = Path(directory) / f"input{suffix}"
        path.write_bytes(data)
        try:
            return sitk.ReadImage(str(path))
        except RuntimeError as exc:
            raise VolumeInputError("The uploaded NIfTI file could not be read") from exc


def _read_nifti_path(path: Path) -> object:
    sitk = _sitk()
    try:
        return sitk.ReadImage(str(path))
    except (OSError, RuntimeError) as exc:
        raise VolumeInputError("The built-in NIfTI sample could not be read") from exc


def _direction_orientation(image: object) -> str:
    sitk = _sitk()
    try:
        return str(sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(image.GetDirection()))
    except RuntimeError:
        return "Unknown"


def _validate_and_describe(
    image: object,
    source_format: str,
    config: DemoConfig,
) -> tuple[VolumeMetadata, list[str]]:
    sitk = _sitk()
    if image.GetDimension() != 3:
        raise VolumeInputError(f"Expected a 3D CBCT volume, got {image.GetDimension()} dimensions")
    if image.GetNumberOfComponentsPerPixel() != 1:
        raise VolumeInputError("Expected one scalar CT channel per voxel")

    size = tuple(int(value) for value in image.GetSize())
    spacing = tuple(float(value) for value in image.GetSpacing())
    origin = np.asarray(image.GetOrigin(), dtype=float)
    direction = np.asarray(image.GetDirection(), dtype=float)
    voxel_count = int(np.prod(size, dtype=np.int64))
    if any(value < 2 for value in size):
        raise VolumeInputError(f"Invalid volume size {size}")
    if any(not np.isfinite(value) or value <= 0 for value in spacing):
        raise VolumeInputError(f"Invalid voxel spacing {spacing}")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise VolumeInputError("The volume has an invalid physical origin")
    if direction.shape != (9,) or not np.isfinite(direction).all():
        raise VolumeInputError("The volume has an invalid direction matrix")
    direction_matrix = direction.reshape(3, 3)
    determinant = float(np.linalg.det(direction_matrix))
    if not np.allclose(direction_matrix @ direction_matrix.T, np.eye(3), atol=1e-4) or not np.isclose(
        abs(determinant), 1.0, atol=1e-4
    ):
        raise VolumeInputError("The volume direction matrix is not orthonormal")
    if voxel_count > config.max_volume_voxels:
        raise VolumeInputError(
            f"Volume has {voxel_count:,} voxels; safety limit is {config.max_volume_voxels:,}"
        )

    array = sitk.GetArrayViewFromImage(image)
    if not np.issubdtype(array.dtype, np.number):
        raise VolumeInputError("The volume does not contain numeric CT intensities")
    # Validate a plane at a time so a large upload does not allocate a second
    # volume-sized boolean array. Percentiles use a deterministic bounded sample.
    minimum = float("inf")
    maximum = float("-inf")
    for plane in array:
        if not np.isfinite(plane).all():
            raise VolumeInputError("The volume contains NaN or infinite intensity values")
        minimum = min(minimum, float(plane.min()))
        maximum = max(maximum, float(plane.max()))
    flat = array.reshape(-1)
    sample_step = max(1, flat.size // 2_000_000)
    percentile_sample = np.asarray(flat[::sample_step])
    p01, p99 = (float(value) for value in np.percentile(percentile_sample, (1, 99)))

    warnings: list[str] = []
    if p01 < -5000 or p99 > 15000:
        warnings.append("The intensity range is unusual for a CBCT volume in Hounsfield-like units.")
    if max(size) > 512 or min(size) < 128:
        warnings.append("The volume dimensions are outside the typical ToothFairy3 training range.")
    if max(spacing) / min(spacing) > 4:
        warnings.append("The scan has strongly anisotropic voxel spacing and may be outside the training domain.")
    orientation = _direction_orientation(image)
    if orientation == "Unknown":
        warnings.append("The anatomical orientation could not be inferred reliably from image geometry.")

    metadata = VolumeMetadata(
        source_format=source_format,
        size_xyz=size,
        spacing_xyz=spacing,
        orientation=orientation,
        intensity_min=minimum,
        intensity_max=maximum,
        intensity_p01=p01,
        intensity_p99=p99,
        voxel_count=voxel_count,
    )
    return metadata, warnings


def reorient_to_ras(image: object) -> object:
    """Match nnU-Net's NibabelIOWithReorient RAS model-input convention.

    This is an axis permutation/flip for supported orthogonal image geometry;
    it does not overwrite the uploaded image. The prediction is transformed
    back to the original grid before export.
    """

    sitk = _sitk()
    try:
        return sitk.DICOMOrient(image, "RAS")
    except RuntimeError as exc:
        raise VolumeInputError("The volume could not be normalized to RAS orientation") from exc


def restore_mask_to_original(mask_ras: object, original_image: object) -> object:
    sitk = _sitk()
    return sitk.Resample(
        mask_ras,
        original_image,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )


def load_uploaded_volume(
    filename: str,
    data: bytes,
    config: DemoConfig | None = None,
) -> LoadedVolume:
    config = DemoConfig() if config is None else config
    lowered = filename.lower()
    if lowered.endswith((".nii", ".nii.gz")):
        image = _read_nifti(filename, data)
        source_format = "NIfTI"
    elif lowered.endswith(".zip"):
        image = _read_dicom_zip(data, config)
        source_format = "DICOM ZIP"
    else:
        raise VolumeInputError("Supported uploads are .nii, .nii.gz, and a ZIP containing one DICOM series")

    return _loaded_volume(filename, image, source_format, config)


def _loaded_volume(
    filename: str,
    image: object,
    source_format: str,
    config: DemoConfig,
) -> LoadedVolume:
    metadata, warnings = _validate_and_describe(image, source_format, config)
    model_image = reorient_to_ras(image)
    return LoadedVolume(
        case_id=sanitized_case_id(filename),
        original_image=image,
        model_image=model_image,
        metadata=metadata,
        warnings=warnings,
    )


def load_nifti_volume(
    path: Path,
    config: DemoConfig | None = None,
) -> LoadedVolume:
    """Load a trusted, server-side NIfTI volume without copying it into memory first."""

    config = DemoConfig() if config is None else config
    path = Path(path)
    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise VolumeInputError("Built-in samples must be .nii or .nii.gz files")
    if not path.is_file():
        raise VolumeInputError("The selected built-in sample is unavailable")
    image = _read_nifti_path(path)
    return _loaded_volume(path.name, image, "Built-in NIfTI", config)


def image_to_nifti_bytes(image: object) -> bytes:
    sitk = _sitk()
    with tempfile.TemporaryDirectory(prefix="tf3_output_") as directory:
        path = Path(directory) / "segmentation.nii.gz"
        sitk.WriteImage(image, str(path), True)
        return path.read_bytes()


def image_array_zyx(image: object, *, copy: bool = False) -> np.ndarray:
    sitk = _sitk()
    array = sitk.GetArrayFromImage(image) if copy else sitk.GetArrayViewFromImage(image)
    return np.asarray(array)


def segmentation_image_from_array(array_zyx: np.ndarray, reference: object) -> object:
    sitk = _sitk()
    image = sitk.GetImageFromArray(np.asarray(array_zyx, dtype=np.uint8))
    image.CopyInformation(reference)
    return image
