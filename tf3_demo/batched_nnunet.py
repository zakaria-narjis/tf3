from __future__ import annotations

from collections.abc import Sequence
import time

import torch
from torch._dynamo import OptimizedModule
from nnunetv2.configuration import default_num_processes
from nnunetv2.inference.data_iterators import PreprocessAdapterFromNpy
from nnunetv2.inference.export_prediction import (
    convert_predicted_logits_to_segmentation_with_correct_shape,
    export_prediction_from_logits,
)
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.utilities.helpers import empty_cache
from tqdm import tqdm


class BatchedNNUNetPredictor(nnUNetPredictor):
    """nnU-Net predictor that batches independent sliding-window forwards.

    The spatial accumulation is intentionally identical to nnU-Net's reference
    implementation: every prediction is multiplied by the same Gaussian and
    added to the same output/count slices in the original slicer order.
    """

    def __init__(
        self,
        *args,
        patch_batch_size: int = 1,
        logit_resample_chunk_size: int = 8,
        **kwargs,
    ) -> None:
        if isinstance(patch_batch_size, bool) or not isinstance(patch_batch_size, int):
            raise ValueError("patch_batch_size must be a positive integer")
        if patch_batch_size < 1:
            raise ValueError("patch_batch_size must be a positive integer")
        if (
            isinstance(logit_resample_chunk_size, bool)
            or not isinstance(logit_resample_chunk_size, int)
            or logit_resample_chunk_size < 1
        ):
            raise ValueError("logit_resample_chunk_size must be a positive integer")
        super().__init__(*args, **kwargs)
        self.patch_batch_size = patch_batch_size
        self.logit_resample_chunk_size = logit_resample_chunk_size
        self.last_patch_batch_size = 1
        self.last_logit_chunk_size = 0
        self.last_logit_resample_device = "not-run"
        self.last_stage_timings: dict[str, float] = {}

    @staticmethod
    def _is_out_of_memory(error: RuntimeError) -> bool:
        return "out of memory" in str(error).lower()

    @staticmethod
    def _fallback_batch_sizes(requested: int) -> tuple[int, ...]:
        sizes: list[int] = []
        current = requested
        while current > 1:
            sizes.append(current)
            current = max(1, current // 2)
        sizes.append(1)
        return tuple(dict.fromkeys(sizes))

    def _predict_sliding_window_batched(
        self,
        data: torch.Tensor,
        slicers: Sequence[tuple[slice, ...]],
        do_on_device: bool,
        batch_size: int,
    ) -> torch.Tensor:
        predicted_logits = n_predictions = prediction_batch = gaussian = None
        results_device = self.device if do_on_device else torch.device("cpu")
        try:
            empty_cache(self.device)
            data = data.to(results_device)
            predicted_logits = torch.zeros(
                (self.label_manager.num_segmentation_heads, *data.shape[1:]),
                dtype=torch.half,
                device=results_device,
            )
            n_predictions = torch.zeros(
                data.shape[1:],
                dtype=torch.half,
                device=results_device,
            )
            if self.use_gaussian:
                gaussian = compute_gaussian(
                    tuple(self.configuration_manager.patch_size),
                    sigma_scale=1.0 / 8,
                    value_scaling_factor=10,
                    device=results_device,
                )
            else:
                gaussian = 1

            with tqdm(total=len(slicers), disable=not self.allow_tqdm) as progress:
                for start in range(0, len(slicers), batch_size):
                    batch_slicers = slicers[start : start + batch_size]
                    patches = torch.stack([data[slicer] for slicer in batch_slicers], dim=0)
                    patches = patches.to(
                        self.device,
                        non_blocking=self.device.type == "cuda",
                    ).contiguous()
                    prediction_batch = self._internal_maybe_mirror_and_predict(patches).to(
                        results_device
                    )
                    if self.use_gaussian:
                        prediction_batch *= gaussian

                    # Preserve reference nnU-Net accumulation order. Overlapping
                    # writes cannot be combined as one advanced-index operation.
                    for prediction, slicer in zip(prediction_batch, batch_slicers):
                        predicted_logits[slicer] += prediction
                        n_predictions[slicer[1:]] += gaussian
                    progress.update(len(batch_slicers))

            torch.div(predicted_logits, n_predictions, out=predicted_logits)
            if torch.any(torch.isinf(predicted_logits)):
                raise RuntimeError(
                    "Encountered inf in predicted array. Reduce Gaussian scaling or use fp32 accumulation."
                )
            return predicted_logits
        except Exception:
            del predicted_logits, n_predictions, prediction_batch, gaussian
            empty_cache(self.device)
            empty_cache(results_device)
            raise

    @torch.inference_mode()
    def _internal_predict_sliding_window_return_logits(
        self,
        data: torch.Tensor,
        slicers: Sequence[tuple[slice, ...]],
        do_on_device: bool = True,
    ) -> torch.Tensor:
        requested = min(self.patch_batch_size, max(1, len(slicers)))
        for batch_size in self._fallback_batch_sizes(requested):
            try:
                result = self._predict_sliding_window_batched(
                    data,
                    slicers,
                    do_on_device,
                    batch_size,
                )
                self.last_patch_batch_size = batch_size
                return result
            except RuntimeError as error:
                if batch_size == 1 or not self._is_out_of_memory(error):
                    raise
                print(
                    f"CUDA out of memory with patch batch {batch_size}; "
                    f"retrying with a smaller batch."
                )
        raise RuntimeError("No patch batch size could complete sliding-window inference")

    @torch.inference_mode()
    def _predict_logits_preserve_device(self, data: torch.Tensor) -> torch.Tensor:
        """Run the reference fold loop without nnU-Net's unconditional CPU copy."""

        original_threads = torch.get_num_threads()
        torch.set_num_threads(min(default_num_processes, original_threads))
        prediction: torch.Tensor | None = None
        try:
            for parameters in self.list_of_parameters:
                if not isinstance(self.network, OptimizedModule):
                    self.network.load_state_dict(parameters)
                else:
                    self.network._orig_mod.load_state_dict(parameters)
                current = self.predict_sliding_window_return_logits(data)
                if prediction is None:
                    prediction = current
                else:
                    if prediction.device != current.device:
                        prediction = prediction.cpu()
                        current = current.cpu()
                    prediction += current
            if prediction is None:
                raise RuntimeError("The predictor contains no model parameters")
            if len(self.list_of_parameters) > 1:
                prediction /= len(self.list_of_parameters)
            return prediction
        finally:
            torch.set_num_threads(original_threads)

    def predict_single_npy_array(
        self,
        input_image,
        image_properties: dict,
        segmentation_previous_stage=None,
        output_file_truncated: str | None = None,
        save_or_return_probabilities: bool = False,
    ):
        """Predict one array and use GPU resample-before-argmax when compatible."""

        started = time.perf_counter()
        adapter = PreprocessAdapterFromNpy(
            [input_image],
            [segmentation_previous_stage],
            [image_properties],
            [output_file_truncated],
            self.plans_manager,
            self.dataset_json,
            self.configuration_manager,
            num_threads_in_multithreaded=1,
            verbose=self.verbose,
        )
        preprocessed = next(adapter)
        preprocessing_seconds = time.perf_counter() - started

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        predicted_logits = self._predict_logits_preserve_device(preprocessed["data"])
        if predicted_logits.device.type == "cuda":
            torch.cuda.synchronize(predicted_logits.device)
        prediction_seconds = time.perf_counter() - started

        started = time.perf_counter()
        self.last_logit_chunk_size = 0
        self.last_logit_resample_device = "cpu"
        if output_file_truncated is not None or save_or_return_probabilities:
            cpu_logits = predicted_logits.cpu()
            if output_file_truncated is not None:
                export_prediction_from_logits(
                    cpu_logits,
                    preprocessed["data_properties"],
                    self.configuration_manager,
                    self.plans_manager,
                    self.dataset_json,
                    output_file_truncated,
                    save_or_return_probabilities,
                )
                result = None
            else:
                result = convert_predicted_logits_to_segmentation_with_correct_shape(
                    cpu_logits,
                    self.plans_manager,
                    self.configuration_manager,
                    self.label_manager,
                    preprocessed["data_properties"],
                    return_probabilities=True,
                )
        else:
            from .gpu_resample import GPUResamplingUnavailable, convert_logits_on_gpu

            try:
                converted = convert_logits_on_gpu(
                    predicted_logits,
                    self.plans_manager,
                    self.configuration_manager,
                    self.label_manager,
                    preprocessed["data_properties"],
                    self.logit_resample_chunk_size,
                )
                result = converted.segmentation
                self.last_logit_chunk_size = converted.chunk_size
                self.last_logit_resample_device = "cuda"
            except GPUResamplingUnavailable as error:
                print(f"GPU logit resampling unavailable ({error}); using nnU-Net CPU conversion.")
                result = convert_predicted_logits_to_segmentation_with_correct_shape(
                    predicted_logits.cpu(),
                    self.plans_manager,
                    self.configuration_manager,
                    self.label_manager,
                    preprocessed["data_properties"],
                    return_probabilities=False,
                )
        conversion_seconds = time.perf_counter() - started
        self.last_stage_timings = {
            "preprocessing": preprocessing_seconds,
            "sliding_window": prediction_seconds,
            "logit_resampling_and_argmax": conversion_seconds,
        }
        del predicted_logits
        empty_cache(self.device)
        return result
