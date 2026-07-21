from __future__ import annotations

import pytest


torch = pytest.importorskip("torch")

from tf3_demo.gpu_resample import chunked_trilinear_argmax


def test_chunked_resample_matches_full_resample_argmax_exactly() -> None:
    generator = torch.Generator().manual_seed(17072026)
    logits = torch.randn((11, 3, 4, 5), generator=generator).half()
    target_shape = (7, 8, 9)
    expected_logits = torch.nn.functional.interpolate(
        logits[None].float(),
        size=target_shape,
        mode="trilinear",
        align_corners=False,
    )[0].to(logits.dtype)
    expected = expected_logits.argmax(0).to(torch.uint8)

    for chunk_size in (1, 2, 4, 11, 100):
        actual = chunked_trilinear_argmax(logits, target_shape, chunk_size)
        assert torch.equal(actual, expected)


def test_chunk_boundaries_preserve_first_channel_tie_breaking() -> None:
    logits = torch.zeros((9, 2, 2, 2), dtype=torch.float16)
    result = chunked_trilinear_argmax(logits, (4, 4, 4), chunk_size=3)
    assert result.dtype == torch.uint8
    assert torch.count_nonzero(result) == 0
