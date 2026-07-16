"""Standalone ToothFairy3 inference demo using the released TotalSegmentator model."""

from .config import DemoConfig
from .pipeline import SegmentationResult, segment_volume

__all__ = ["DemoConfig", "SegmentationResult", "segment_volume"]
