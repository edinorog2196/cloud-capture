"""Physical constants and basic hydrogenic helpers.

This module exposes the physics layer from :mod:`cloud_capture.core`.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

if __package__ and "." in __package__:
    from .. import core as _core
else:
    import core as _core

# Re-export physical constants
GN_km_Msun = _core.GN_km_Msun
c_km_sec = _core.c_km_sec
eV_to_Hz = _core.eV_to_Hz
Hz_to_yr = _core.Hz_to_yr
yr_to_sec = _core.yr_to_sec
Msun_to_eV = _core.Msun_to_eV
Mpc_to_km = _core.Mpc_to_km
PI = _core.PI

# Low-level numerical helpers
factorial = _core.factorial
genlaguerre = _core.genlaguerre

# Energy levels and BH / scalar conversions
Enlm_over_mu = _core.Enlm_over_mu
rg_f = _core.rg_f
alpha_f = _core.alpha_f
Mbh_f = _core.Mbh_f
mu_f = _core.mu_f
chi_saturated = _core.chi_saturated

# Wavefunctions and rates
Rnl = _core.Rnl
Enlm = _core.Enlm
Cnlm = _core.Cnlm
Gnlm = _core.Gnlm
G_annihil_211 = _core.G_annihil_211
G_annihil_322 = _core.G_annihil_322

dE_GW = _core.dE_GW


__all__ = [
    "np",
    "GN_km_Msun",
    "c_km_sec",
    "eV_to_Hz",
    "Hz_to_yr",
    "yr_to_sec",
    "Msun_to_eV",
    "Mpc_to_km",
    "PI",
    "factorial",
    "genlaguerre",
    "Enlm_over_mu",
    "rg_f",
    "alpha_f",
    "Mbh_f",
    "mu_f",
    "chi_saturated",
    "Rnl",
    "Enlm",
    "Cnlm",
    "Gnlm",
    "G_annihil_211",
    "G_annihil_322",
    "dE_GW",
]
