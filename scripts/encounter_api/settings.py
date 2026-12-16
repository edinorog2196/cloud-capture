"""Central numerical settings and mode-dependent overrides.

This file centralizes the knobs that trade accuracy for performance and
provides helpers to translate a :class:`Mode` into concrete parameters
for the underlying capture routines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .config import Mode


@dataclass
class NumericalSettings:
    """Concrete numerical settings used for a capture run."""

    b2b_n_initial: int
    b2b_rel_threshold: float
    b2b_max_n_limit: int

    b2f_rel_threshold: float
    b2f_max_rho_pts: Optional[int]
    b2f_rho_max_cap: Optional[float]


DEFAULT_ACCURATE = NumericalSettings(
    b2b_n_initial=10,
    b2b_rel_threshold=1e-3,
    b2b_max_n_limit=35,
    b2f_rel_threshold=1e-4,
    b2f_max_rho_pts=500,
    b2f_rho_max_cap=None,
)

DEFAULT_FAST = NumericalSettings(
    b2b_n_initial=6,
    b2b_rel_threshold=5e-3,
    b2b_max_n_limit=25,
    b2f_rel_threshold=5e-4,
    b2f_max_rho_pts=300,
    b2f_rho_max_cap=50.0,
)


def get_settings(mode: Mode) -> NumericalSettings:
    """Return numerical settings appropriate for the given mode."""

    if mode is Mode.FAST:
        return DEFAULT_FAST
    return DEFAULT_ACCURATE
