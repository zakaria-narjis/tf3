from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional
from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
from nnunetv2.preprocessing.resampling.default_resampling import determine_do_sep_z_and_axis


class GPUResamplingUnavailable(RuntimeError):
    """Raised when nnU-Net's CPU conversion must be used for this case."""


@dataclass(frozen=True)
class GPUConversionResult:
    segmentation: np.ndarray
    chunk_size: int


def _fallback_chunk_sizes(requested: int) -> tuple[int, ...]:
    sizes: list[int] = []
    current = requested
    while current > 1:
        sizes.append(current)
        current = max(1, current // 2)
    sizes.append(1)
    return tuple(dict.fromkeys(sizes))


@torch.inference_mode()
def chunked_trilinear_argmax(
    logits: torch.Tensor,
    target_shape: tuple[int, int, int],
    chunk_size: int,
) -> torch.Tensor:
    """Resample logits in channel chunks and retain their global argmax.

    Chunks affect memory only. Strict-greater updates preserve PyTorch/NumPy's
    first-channel tie behavior across chunk boundaries.
    """

    if logits.ndim != 4:
        raise ValueError(f"Expected c-z-y-x logits, got shape {tuple(logits.shape)}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    target_shape = tuple(int(value) for value in target_shape)
    if len(target_shape) != 3 or any(value < 1 for value in target_shape):
        raise ValueError(f"Invalid target shape {target_shape}")

    best_values: torch.Tensor | None = None
    best_labels: torch.Tensor | None = None
    output_dtype = torch.uint8 if logits.shape[0] <= 255 else torch.int16
    for start in range(0, int(logits.shape[0]), chunk_size):
        stop = min(start + chunk_size, int(logits.shape[0]))
        # nnU-Net's CPU path performs order-1 interpolation and writes back to
        # the original fp16 logit dtype. Float interpolation followed by this
        # cast mirrors that behavior more closely than native fp16 arithmetic.
        resized = functional.interpolate(
            logits[start:stop][None].float(),
            size=target_shape,
            mode="trilinear",
            align_corners=False,
        )[0].to(logits.dtype)
        chunk_values, chunk_labels = resized.max(dim=0)
        chunk_labels = (chunk_labels + start).to(output_dtype)
        if best_values is None:
            best_values = chunk_values
            best_labels = chunk_labels
        else:
            better = chunk_values > best_values
            best_values = torch.where(better, chunk_values, best_values)
            best_labels = torch.where(better, chunk_labels, best_labels)
        del resized, chunk_values, chunk_labels

    if best_labels is None:
        raise ValueError("Logits contain no output channels")
    return best_labels


def _validate_supported_resampling(configuration_manager, label_manager) -> tuple[dict, str]:
    configuration = configuration_manager.configuration
    function_name = configuration.get("resampling_fn_probabilities")
    kwargs = configuration.get("resampling_fn_probabilities_kwargs", {})
    if function_name != "resample_data_or_seg_to_shape":
        raise GPUResamplingUnavailable(f"Unsupported probability resampler: {function_name}")
    if kwargs.get("is_seg") is not False or kwargs.get("order") != 1:
        raise GPUResamplingUnavailable("GPU conversion currently supports linear class-logit resampling")
    if label_manager.has_regions:
        raise GPUResamplingUnavailable("Region-based nnU-Net outputs require the reference converter")
    expected_labels = list(range(label_manager.num_segmentation_heads))
    if list(label_manager.all_labels) != expected_labels:
        raise GPUResamplingUnavailable("Non-contiguous model labels require the reference converter")
    return kwargs, function_name


def _restore_geometry(segmentation: torch.Tensor, properties: dict, plans_manager, label_manager) -> np.ndarray:
    output_dtype = np.uint8 if len(label_manager.foreground_labels) < 255 else np.uint16
    cropped = segmentation.cpu().numpy().astype(output_dtype, copy=False)
    restored = np.zeros(properties["shape_before_cropping"], dtype=output_dtype)
    restored = insert_crop_into_image(restored, cropped, properties["bbox_used_for_cropping"])
    return restored.transpose(plans_manager.transpose_backward)


@torch.inference_mode()
def convert_logits_on_gpu(
    logits: torch.Tensor,
    plans_manager,
    configuration_manager,
    label_manager,
    properties: dict,
    requested_chunk_size: int,
) -> GPUConversionResult:
    """GPU equivalent of nnU-Net's resample-before-argmax export path."""

    if logits.device.type != "cuda":
        raise GPUResamplingUnavailable("Sliding-window logits are not on CUDA")
    kwargs, _ = _validate_supported_resampling(configuration_manager, label_manager)
    spacing_transposed = [properties["spacing"][i] for i in plans_manager.transpose_forward]
    target_shape = tuple(int(value) for value in properties["shape_after_cropping_and_before_resampling"])
    current_spacing = (
        configuration_manager.spacing
        if len(configuration_manager.spacing) == len(target_shape)
        else [spacing_transposed[0], *configuration_manager.spacing]
    )
    target_spacing = [properties["spacing"][i] for i in plans_manager.transpose_forward]
    do_separate_z, _ = determine_do_sep_z_and_axis(
        kwargs.get("force_separate_z"),
        current_spacing,
        target_spacing,
    )
    if do_separate_z:
        raise GPUResamplingUnavailable(
            "Anisotropic separate-axis interpolation uses the reference CPU converter"
        )

    requested = min(max(1, int(requested_chunk_size)), int(logits.shape[0]))
    for chunk_size in _fallback_chunk_sizes(requested):
        try:
            segmentation = chunked_trilinear_argmax(logits, target_shape, chunk_size)
            torch.cuda.synchronize(logits.device)
            restored = _restore_geometry(segmentation, properties, plans_manager, label_manager)
            return GPUConversionResult(restored, chunk_size)
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            torch.cuda.empty_cache()
            if chunk_size == 1:
                raise GPUResamplingUnavailable("GPU logit resampling ran out of memory") from error
            print(
                f"CUDA out of memory with logit chunk {chunk_size}; "
                f"retrying with a smaller chunk."
            )
    raise GPUResamplingUnavailable("No GPU logit-resampling chunk size succeeded")
