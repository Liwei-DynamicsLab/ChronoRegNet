"""Customizable, result-blind candidate skeleton construction for CircaGRN."""

from .builder import build_skeleton
from .config import SkeletonConfig, load_config

__all__ = ["SkeletonConfig", "build_skeleton", "load_config"]
__version__ = "0.1.2"
