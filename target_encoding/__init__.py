"""Cross-fitted target encoding for tabular data."""

from . import utils
from ._version import __version__
from .encoding import TargetEncoder
from .estimators import (
    TargetEncoderClassifier,
    TargetEncoderRegressor,
    TargetEncodingClassifier,
    TargetEncodingRegressor,
)
from .plugins import make_target_pipeline

__all__ = [
    "TargetEncoder",
    "TargetEncodingClassifier",
    "TargetEncodingRegressor",
    "TargetEncoderClassifier",
    "TargetEncoderRegressor",
    "make_target_pipeline",
    "utils",
    "__version__",
]
