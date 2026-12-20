"""CPU-friendly uncertainty-aware test-time normalization research package."""

from .model import SmallCifarCNN
from .normalization import convert_batchnorm, set_adaptation

__all__ = ["SmallCifarCNN", "convert_batchnorm", "set_adaptation"]

