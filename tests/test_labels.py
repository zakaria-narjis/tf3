from __future__ import annotations

import numpy as np
import pytest

from tf3_demo.labels import (
    CHALLENGE_LABEL_COLORS,
    TOTALSEG_TO_CHALLENGE,
    VALID_CHALLENGE_LABELS,
    remap_totalseg_to_challenge,
)


def test_totalsegmentator_mapping_restores_fdi_and_pulp_ids() -> None:
    mapped = remap_totalseg_to_challenge(np.arange(78, dtype=np.uint8))
    assert mapped.tolist() == TOTALSEG_TO_CHALLENGE.tolist()
    assert mapped[11:19].tolist() == list(range(11, 19))
    assert mapped[19:27].tolist() == list(range(21, 29))
    assert mapped[43:46].tolist() == [103, 104, 105]
    assert mapped[46:54].tolist() == list(range(111, 119))
    assert mapped[70:78].tolist() == list(range(141, 149))
    assert len(set(mapped.tolist())) == 78
    assert set(mapped.tolist()).issubset(VALID_CHALLENGE_LABELS)


def test_totalsegmentator_mapping_rejects_invalid_labels() -> None:
    with pytest.raises(ValueError, match=r"\[0, 77\]"):
        remap_totalseg_to_challenge(np.array([78], dtype=np.uint8))


def test_colors_are_deterministic_and_unique_for_teeth() -> None:
    tooth_colors = [CHALLENGE_LABEL_COLORS[value] for quadrant in range(1, 5) for value in range(quadrant * 10 + 1, quadrant * 10 + 9)]
    assert len(set(tooth_colors)) == 32
    assert all(len(color) == 3 and all(0 <= channel <= 255 for channel in color) for color in tooth_colors)
    pulp_colors = [CHALLENGE_LABEL_COLORS[100 + value] for quadrant in range(1, 5) for value in range(quadrant * 10 + 1, quadrant * 10 + 9)]
    assert len(set(pulp_colors)) == 32
