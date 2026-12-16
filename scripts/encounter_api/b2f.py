"""Bound-free ionization interface backed by :mod:`cloud_capture.core`."""

from __future__ import annotations

from .physics import PI
from . import angular
if __package__ and "." in __package__:
    from .. import core as _core
else:
    import core as _core

# Numerical settings
B2F_LOMAX_DEFAULT = _core.B2F_LOMAX_DEFAULT
B2F_REL_THRESHOLD = _core.B2F_REL_THRESHOLD
B2F_MAX_RHO_PTS = _core.B2F_MAX_RHO_PTS
B2F_CONSECUTIVE_SMALL_L2 = _core.B2F_CONSECUTIVE_SMALL_L2

RHO_MIN_PTS = _core.RHO_MIN_PTS
RHO_MAX_PTS = _core.RHO_MAX_PTS
RHO_MIN_DEFAULT = _core.RHO_MIN_DEFAULT
RHO_PTS_BASE = _core.RHO_PTS_BASE
RHO_PTS_SLOPE = _core.RHO_PTS_SLOPE

# Core special functions and kernels (optimized path only)
cgamma = _core.cgamma
coulomb_f_grid = _core.coulomb_f_grid
Rkl = _core.Rkl

radial_LUT_b2f = _core.radial_LUT_b2f
rho_orbit_squared = _core.rho_orbit_squared
get_rho_grid = _core.get_rho_grid
get_rho_grid_saddle = _core.get_rho_grid_saddle
rho_saddle_estimate = _core.rho_saddle_estimate
SaddleGridConfig = _core.SaddleGridConfig

# Optimized b2f entry points
dE_b2f_m2shell = _core.dE_b2f_m2shell
compute_dE_b2f_m2shell = _core.compute_dE_b2f_m2shell
compute_total_dE_b2f = _core.compute_total_dE_b2f
compute_total_dE_b2f_saddle = _core.compute_total_dE_b2f_saddle


__all__ = [
    "PI",
    "B2F_LOMAX_DEFAULT",
    "B2F_REL_THRESHOLD",
    "B2F_MAX_RHO_PTS",
    "B2F_CONSECUTIVE_SMALL_L2",
    "RHO_MIN_PTS",
    "RHO_MAX_PTS",
    "RHO_MIN_DEFAULT",
    "RHO_PTS_BASE",
    "RHO_PTS_SLOPE",
    "cgamma",
    "coulomb_f_grid",
    "Rkl",
    "radial_LUT_b2f",
    "rho_orbit_squared",
    "get_rho_grid",
    "get_rho_grid_saddle",
    "rho_saddle_estimate",
    "SaddleGridConfig",
    "dE_b2f_m2shell",
    "compute_dE_b2f_m2shell",
    "compute_total_dE_b2f",
    "compute_total_dE_b2f_saddle",
]
