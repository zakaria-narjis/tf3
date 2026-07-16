from __future__ import annotations

import colorsys
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LabelInfo:
    value: int
    name: str
    color: tuple[int, int, int]

    @property
    def hex_color(self) -> str:
        return "#%02x%02x%02x" % self.color


# TotalSegmentator's released Dataset113 model returns contiguous labels
# 0..77. Convert them back to the original ToothFairy3 challenge IDs so that
# each tooth and its pulp retain the familiar FDI numbering.
TOTALSEG_TO_CHALLENGE = np.arange(78, dtype=np.uint8)
for _source in range(19, 27):
    TOTALSEG_TO_CHALLENGE[_source] = _source + 2
for _source in range(27, 35):
    TOTALSEG_TO_CHALLENGE[_source] = _source + 4
for _source in range(35, 43):
    TOTALSEG_TO_CHALLENGE[_source] = _source + 6
for _source, _target in {43: 103, 44: 104, 45: 105}.items():
    TOTALSEG_TO_CHALLENGE[_source] = _target
for _source in range(46, 54):
    TOTALSEG_TO_CHALLENGE[_source] = _source + 65
for _source in range(54, 62):
    TOTALSEG_TO_CHALLENGE[_source] = _source + 67
for _source in range(62, 70):
    TOTALSEG_TO_CHALLENGE[_source] = _source + 69
for _source in range(70, 78):
    TOTALSEG_TO_CHALLENGE[_source] = _source + 71


CHALLENGE_LABEL_NAMES: dict[int, str] = {
    0: "Background",
    1: "Lower jawbone",
    2: "Upper jawbone",
    3: "Left inferior alveolar canal",
    4: "Right inferior alveolar canal",
    5: "Left maxillary sinus",
    6: "Right maxillary sinus",
    7: "Pharynx",
    8: "Bridge",
    9: "Crown",
    10: "Implant",
    50: "Combined tooth pulp",
    51: "Left incisive canal",
    52: "Right incisive canal",
    53: "Lingual canal",
    103: "Left incisive canal",
    104: "Right incisive canal",
    105: "Lingual canal",
}
for _quadrant in (1, 2, 3, 4):
    for _tooth in range(1, 9):
        _fdi = _quadrant * 10 + _tooth
        CHALLENGE_LABEL_NAMES[_fdi] = f"Tooth FDI {_fdi}"
        CHALLENGE_LABEL_NAMES[100 + _fdi] = f"Pulp FDI {_fdi}"


def _hsv_color(hue: float, saturation: float = 0.68, value: float = 0.95) -> tuple[int, int, int]:
    rgb = colorsys.hsv_to_rgb(hue % 1.0, saturation, value)
    return tuple(int(round(channel * 255)) for channel in rgb)


CHALLENGE_LABEL_COLORS: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (220, 192, 154),
    2: (241, 216, 178),
    3: (238, 72, 82),
    4: (255, 128, 70),
    5: (75, 152, 230),
    6: (79, 205, 216),
    7: (164, 108, 213),
    8: (171, 181, 194),
    9: (252, 206, 75),
    10: (130, 146, 162),
    50: (234, 62, 145),
    51: (244, 91, 105),
    52: (255, 151, 70),
    53: (192, 86, 222),
    103: (244, 91, 105),
    104: (255, 151, 70),
    105: (192, 86, 222),
}

# Quadrants get distinct hue families; small tooth-to-tooth hue changes keep
# adjacent surfaces distinguishable without creating a random palette.
_quadrant_hues = {1: 0.02, 2: 0.13, 3: 0.49, 4: 0.61}
for _quadrant, _base_hue in _quadrant_hues.items():
    for _tooth in range(1, 9):
        _fdi = _quadrant * 10 + _tooth
        _hue = _base_hue + (_tooth - 4.5) * 0.012
        CHALLENGE_LABEL_COLORS[_fdi] = _hsv_color(_hue)
        CHALLENGE_LABEL_COLORS[100 + _fdi] = _hsv_color(_hue + 0.88, saturation=0.88, value=1.0)


VALID_CHALLENGE_LABELS = frozenset(CHALLENGE_LABEL_NAMES)


def label_info(value: int) -> LabelInfo:
    value = int(value)
    return LabelInfo(
        value=value,
        name=CHALLENGE_LABEL_NAMES.get(value, f"Unknown label {value}"),
        color=CHALLENGE_LABEL_COLORS.get(value, (255, 255, 255)),
    )


def detected_label_info(segmentation: np.ndarray) -> list[LabelInfo]:
    return [label_info(value) for value in np.unique(segmentation) if int(value) != 0]


def remap_totalseg_to_challenge(segmentation: np.ndarray) -> np.ndarray:
    segmentation = np.asarray(segmentation)
    if segmentation.size == 0:
        raise ValueError("Segmentation is empty")
    minimum = int(segmentation.min())
    maximum = int(segmentation.max())
    if minimum < 0 or maximum >= len(TOTALSEG_TO_CHALLENGE):
        raise ValueError(f"TotalSegmentator labels must be in [0, 77], got [{minimum}, {maximum}]")
    return TOTALSEG_TO_CHALLENGE[segmentation].astype(np.uint8, copy=False)


def legend_rows(values: list[int] | np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for value in sorted({int(item) for item in values if int(item) != 0}):
        info = label_info(value)
        rows.append({"Label": info.value, "Structure": info.name, "Color": info.hex_color})
    return rows
