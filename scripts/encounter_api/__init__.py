"""Typed, high-level interfaces for individual cloud encounters.

The package delegates numerical work to :mod:`cloud_capture.core` while
keeping configuration, mode settings, and focused bound-state facades in one
place.
"""

from .config import EncounterConfig, Mode, State
from .api import run_b2b_capture, run_b2f_capture
from . import settings

__all__ = [
    "State",
    "EncounterConfig",
    "Mode",
    "run_b2b_capture",
    "run_b2f_capture",
    "settings",
]
