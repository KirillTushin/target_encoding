"""Compatibility imports for the statistics and partition helpers."""

from ._splits import cv_splitter
from ._statistics import TargetStatistic

__all__ = ["TargetStatistic", "cv_splitter"]
