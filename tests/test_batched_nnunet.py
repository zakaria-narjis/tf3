from __future__ import annotations

from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("nnunetv2")

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

from tf3_demo.batched_nnunet import BatchedNNUNetPredictor


class DeterministicNetwork(torch.nn.Module):
    def __init__(self, fail_above: int | None = None) -> None:
        super().__init__()
        self.fail_above = fail_above
        self.batch_sizes: list[int] = []

    def forward(self, value):
        batch_size = int(value.shape[0])
        self.batch_sizes.append(batch_size)
        if self.fail_above is not None and batch_size > self.fail_above:
            raise RuntimeError("CUDA out of memory (simulated)")
        # Pointwise, deterministic heads make any difference attributable to
        # batching/aggregation rather than convolution algorithm selection.
        return torch.cat((value * 0.5, value + 1.0, -value), dim=1)


def _configure(predictor, network: DeterministicNetwork) -> None:
    predictor.network = network
    predictor.configuration_manager = SimpleNamespace(patch_size=(4, 4, 4))
    predictor.label_manager = SimpleNamespace(num_segmentation_heads=3)
    predictor.allowed_mirroring_axes = None


def _reference_and_slicers(data):
    network = DeterministicNetwork()
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=False,
        device=torch.device("cpu"),
        allow_tqdm=False,
    )
    _configure(predictor, network)
    slicers = predictor._internal_get_sliding_window_slicers(data.shape[1:])
    logits = predictor._internal_predict_sliding_window_return_logits(data, slicers, False)
    return logits, slicers


def test_patch_batching_matches_reference_gaussian_aggregation_exactly() -> None:
    generator = torch.Generator().manual_seed(20260716)
    data = torch.randn((1, 7, 7, 7), generator=generator)
    reference, slicers = _reference_and_slicers(data)
    assert len(slicers) == 27  # exercises an incomplete final batch of three

    network = DeterministicNetwork()
    predictor = BatchedNNUNetPredictor(
        patch_batch_size=4,
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=False,
        device=torch.device("cpu"),
        allow_tqdm=False,
    )
    _configure(predictor, network)
    batched = predictor._internal_predict_sliding_window_return_logits(data, slicers, False)

    assert network.batch_sizes == [4, 4, 4, 4, 4, 4, 3]
    assert predictor.last_patch_batch_size == 4
    assert torch.equal(batched, reference)
    assert torch.equal(batched.argmax(0), reference.argmax(0))


def test_patch_batching_restarts_and_falls_back_after_oom() -> None:
    data = torch.linspace(-1, 1, 7**3).reshape(1, 7, 7, 7)
    reference, slicers = _reference_and_slicers(data)
    network = DeterministicNetwork(fail_above=2)
    predictor = BatchedNNUNetPredictor(
        patch_batch_size=4,
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=False,
        device=torch.device("cpu"),
        allow_tqdm=False,
    )
    _configure(predictor, network)

    recovered = predictor._internal_predict_sliding_window_return_logits(data, slicers, False)

    assert network.batch_sizes[0] == 4
    assert max(network.batch_sizes[1:]) == 2
    assert predictor.last_patch_batch_size == 2
    assert torch.equal(recovered, reference)


@pytest.mark.parametrize("value", (0, -1, 1.5, True, "4"))
def test_invalid_patch_batch_size_is_rejected(value) -> None:
    with pytest.raises(ValueError, match="patch_batch_size"):
        BatchedNNUNetPredictor(
            patch_batch_size=value,
            device=torch.device("cpu"),
        )


def test_patch_batch_size_has_no_arbitrary_upper_limit() -> None:
    predictor = BatchedNNUNetPredictor(
        patch_batch_size=10_000,
        device=torch.device("cpu"),
    )
    assert predictor.patch_batch_size == 10_000


@pytest.mark.parametrize("value", (0, -1, 1.5, True, "8"))
def test_invalid_logit_chunk_size_is_rejected(value) -> None:
    with pytest.raises(ValueError, match="logit_resample_chunk_size"):
        BatchedNNUNetPredictor(
            patch_batch_size=1,
            logit_resample_chunk_size=value,
            device=torch.device("cpu"),
        )
