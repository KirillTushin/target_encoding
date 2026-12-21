"""Compatibility imports for existing code and previously fitted models."""

from ._version import __version__
from .encoding import BaseTargetEncoder, TargetEncoder
from .estimators import TargetEncoderClassifier, TargetEncoderRegressor, _TargetPredictor
from .utils import TargetStatistic, cv_splitter

__all__ = [
    "BaseTargetEncoder",
    "TargetEncoder",
    "TargetEncoderClassifier",
    "TargetEncoderRegressor",
    "_TargetPredictor",
    "TargetStatistic",
    "cv_splitter",
    "__version__",
]
