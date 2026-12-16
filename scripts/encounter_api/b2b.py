"""Bound-bound interface backed by :mod:`cloud_capture.core`."""

from __future__ import annotations

from .physics import PI  # re-export for convenience
from . import angular
if __package__ and "." in __package__:
    from .. import core as _core
else:
    import core as _core

# Numerical / integration settings (b2b-specific)
B2B_XMAX = _core.B2B_XMAX
B2B_N_INITIAL = _core.B2B_N_INITIAL
B2B_REL_THRESHOLD = _core.B2B_REL_THRESHOLD
B2B_MAX_N_LIMIT = _core.B2B_MAX_N_LIMIT
B2B_LOMAX_DEFAULT = _core.B2B_LOMAX_DEFAULT

# Gauss-Laguerre nodes used throughout
x_q = _core.x_q
w_q = _core.w_q

# Radial kernels and Filon integrator
Ir = _core.Ir
Irr = _core.Irr
radial_L_old = _core.radial_L_old
radial_LUT_b2b = _core.radial_LUT_b2b
FF = _core.FF

# High-level b2b energy transfer
DeltaE_times_tau = _core.DeltaE_times_tau
dE_b2b = _core.dE_b2b
compute_dE_b2b_batch = _core.compute_dE_b2b_batch
compute_total_dE_b2b = _core.compute_total_dE_b2b

__all__ = [
    "PI",
    "B2B_XMAX",
    "B2B_N_INITIAL",
    "B2B_REL_THRESHOLD",
    "B2B_MAX_N_LIMIT",
    "B2B_LOMAX_DEFAULT",
    "x_q",
    "w_q",
    "Ir",
    "Irr",
    "radial_L_old",
    "radial_LUT_b2b",
    "FF",
    "DeltaE_times_tau",
    "dE_b2b",
    "compute_dE_b2b_batch",
    "compute_total_dE_b2b",
]
