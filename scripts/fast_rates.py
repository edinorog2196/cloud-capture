r"""Numerical BH capture rates, detector reach, and standardized run catalogs.

Use detection_rate_tot for detector-weighted rates and merger_rate_tot for
intrinsic rates. Both stratify the initial masses and use four Gauss-Legendre
nodes per relative-speed subinterval, split at wbar=1, by default.
The _legacy APIs retain random-speed
sampling for comparisons; detection_rate_Mtot_q keeps its fixed-mass estimator.
This module also reads cloud/detector tables and saves estimates with provenance.

Conventions and integration measure
-----------------------------------
Masses are in Msun; Gc = GN_PC_MSUN = G/c^2 in pc/Msun. Velocities w and vmax
are fractions of c. Write rg = Gc*(M1+M2), rgH = Gc*MSMBH, u = r/rgH,
rho = rp/rg, eta = M1*M2/(M1+M2)^2, and wbar = w/vmax in [0,2].
PCINV_TO_INVYR supplies the numerical conversion c/pc to yr^-1.

The abundance PDF F(m0) is a unit-normalized truncated power law in INITIAL
BH mass, not the mass after cloud evolution. Integrate once over
MBH_MIN <= m20 <= m10 <= MBH_MAX. There is no extra factor two or one-half on
this ordered triangle. If using q0=m20/m10, dm10 dm20=m10 dm10 dq0 with
q0 >= MBH_MIN/m10. Evolution changes encounter masses M1,M2, but introduces
no mass-loss Jacobian into an integral still performed over m10,m20.
Reported primary/secondary masses and q are reordered after evolution.

For the implemented population models, the number per initial mass is
    B_i = dN/dm_i0 = N_BH F(m_i0)                         [Msun^-1],
    N_BH = 2e4 * MSMBH/4.3e6                              (fixed),
    B_i = 2 k MSMBH F(m_i0) zeta(m_i0,MSMBH,rmax,T)       (rasskazov).
Here k has units Msun^-1 and T is the migration age in Gyr, distinct from the
sampled cloud age. F*zeta is not renormalized. rate_population implements the
Rasskazov abundance as a pair-weight ratio to the fixed N_BH baseline.

Spatial and velocity normalization
----------------------------------
The encounter masses set p_i = p0*M_i/MBH_MAX and alpha_i = 3/2+p_i.
Each species has its OWN inner cutoff, even though encounters use their
overlapping shell, max(rmin1,rmin2) <= r <= rmax. In physical pc coordinates,
    Cr_i = (3-alpha_i)/(4*pi*(rmax**(3-alpha_i)-rmin_i**(3-alpha_i))),
    Cr_i(alpha_i=3) = 1/(4*pi*log(rmax/rmin_i)),
    n_i(r) = B_i Cr_i r**(-alpha_i)                       [pc^-3 Msun^-1].
The code evaluates Cr on u=r/rgH and divides the density by rgH**3.
For the isotropic vector velocity distribution,
    f_i(vbar) = Cv_i*(1-vbar**2)**p_i,  |vbar|<=1,
    Cv_i = Gamma(alpha_i+1)/(pi**(3/2)*Gamma(alpha_i-1/2)),
    integral d^3vbar f_i = 1.
The unnormalized relative-speed kernel is
    F12(wbar) = 4*pi**2*wbar/(p2+1)
        * integral_{wbar-1}^{1} dx x*(1-x*x)**p1
                                  * (1-(x-wbar)**2)**(p2+1).
Thus P12 = Cv1*Cv2*F12 integrates to one on [0,2]. In the implementation,
Cv is included in C_i = B_i*Cr_i*Cv_i, and F12 is left unnormalized; do not
multiply by Cv again. rate_numerics evaluates an equivalent stable convolution.

The radius prescriptions, with masses in Msun and radii in pc, are
    rmax = 10**B * (MSMBH/1e8)**A                         (power_law),
    rmax = rgH * (c_km_s/sigma_km_s)**2                   (m_sigma),
    sigma_km_s = 200*(MSMBH/3.097e8)**(1/4.384),
    rmin_i = 6.9e-5*(MSMBH/4e6)**0.69*(rmax/3)**0.31*(M_i/20)**0.28.
Use R_INFL_PRESCRIPTIONS for named A,B choices rather than copying constants.

Intrinsic and detected rates
----------------------------
In the gravitational-focusing approximation, the rate per nucleus is
    d^3Gamma/(drho dm10 dm20) = 8*pi**2*rg**2*c
        * integral dr r**2*n1(r)*n2(r)/vmax(r)
        * integral_0^min(2,wmax/vmax) dwbar P12(wbar)/wbar,
where vmax=sqrt(2*rgH/r) and c is expressed in pc/yr. The dimensional product
pc^2 * pc^3 * (pc^-3 Msun^-1)^2 * pc/yr is yr^-1 Msun^-2.
For clouds this expression is averaged over the sampled spins, ages and angles;
their energy transfer changes wmax at fixed rho. No additional cross-section
enhancement multiplies this already modified velocity boundary.

The cosmological population rate density is
    d^3R/(drho dm10 dm20)
        = integral dMSMBH (dn_gal/dMSMBH) * xi * d^3Gamma/(drho dm10 dm20)
                                                        [Mpc^-3 yr^-1 Msun^-2].
The implemented host mass function is
    dn_gal/dMSMBH = 3.2e-11*(MSMBH/1.3e8)**(-1.25)*exp(-MSMBH/1.3e8)
                                                        [Mpc^-3 Msun^-1].
xi multiplies BOTH intrinsic and detection rates. The total intrinsic output
is Mpc^-3 yr^-1; multiply by 1e9 to report Gpc^-3 yr^-1. Detector outputs are
yr^-1 in observer time. With no intrinsic redshift evolution assumed,
    Rdet = integral dm10 dm20 drho [d^3R/(drho dm10 dm20)] * Veff,
    Veff = integral_0^zmax dz (dVc/dz)/(1+z)              [Mpc^3],
where dVc/dz is the all-sky comoving volume element. Only the explicitly
Euclidean option replaces Veff with (4*pi/3)*dLmax(z=0)**3.

The total-rate sampler uses rho in [8,1e4], a numerical wbar floor 1e-7,
the configured host/mass bounds, and any requested cloud probability cut.
Its inverse proposal measures include (MBH_MAX-MBH_MIN)*(m10-MBH_MIN),
MSMBH*log(MSMBH_MAX/MSMBH_MIN), and rho*dlog(rho). Log radius contributes
u*dlog(u), with r**2 dr=rgH**3*u**3*dlog(u). Velocity quadrature supplies its
own interval weights. Batch standard errors do not include quadrature bias.

Detector reach and Peters evolution
-----------------------------------
For Tobs=0, the angle-averaged quadrupole inspiral reach is
    dLmax**2 = 1e-12*(48/95)*eta*rg_z**3*rho0**2/(SNRLIM**2*c_pc_s)
        * integral_{eLSO}^{e0} (de/e)
          sum_{n=1}^{nmax(e)} g(n,e)*s(e,e0)/(n**2*Sh(f_n(e)))   [Mpc^2],
where rg_z=Gc*(1+z)*(M1+M2), c_pc_s=CLIGHT/PC_TO_KM, and Sh is the one-sided
PSD in Hz^-1. Noise files and Sh_interp contain ASD=sqrt(Sh), which is squared
once inside the integral. g is the Peters--Mathews harmonic power factor;
the implemented cutoff is nmax(e)=floor(5*sqrt(1+e)/(1-e)**1.5).

Writing K=121/304, the correct pericenter and evolution factors are
    rho_p(e) = rho0*(e/e0)**(12/19)*(1+e0)/(1+e)
                   * ((1+K*e**2)/(1+K*e0**2))**(870/2299),
    f_n(e) = n*c_pc_s*(1-e)**1.5/(2*pi*rg_z*rho_p(e)**1.5)      [Hz],
    s(e,e0) = (e/e0)**(24/19)*((1+K*e**2)/(1+K*e0**2))**(1740/2299)
              * (1+e0)**2*(1-e**2)**1.5/(1-183*e**2/304-121*e**4/304).
The (1+e0)**2 factor follows from the Peters invariant; it replaces the
printed (1+e0**2) in O'Leary Eq.56. The de/e integral uses a logit-e grid.
For Tobs>0 its upper limit is the eccentricity at the start of the requested
pre-merger time window. Defaults are e0=0.99 and SNRLIM=8.

Use dLmax_squared at z=0 for supplied-frame masses. For physical source masses
at nonzero z, use detector_dL2_redshifted: it redshifts both masses and calls
the z=0 calculation/table, rather than shifting only harmonic frequencies.
zmax solves dLmax(z)=dL_LCDM(z). This is an angle-averaged SNR-threshold model,
not a search-pipeline injection-efficiency calculation.

References and independent checks
---------------------------------
Khalaf et al. (2026), Eqs. S38--S67: https://arxiv.org/html/2609.12052v1
O'Leary et al. (2009), Eqs.48--58: https://arxiv.org/html/0807.2638v2
Gondan et al. (2018), Apps.B--C: https://arxiv.org/html/1711.09989v2
Rasskazov & Kocsis (2019), population: https://arxiv.org/html/1902.03242v2
tests/test_oleary_identity.py checks harmonic power times residence time and
the circular waveform limit; tests/test_corrected_normalization.py checks
mass, spatial and velocity measures and unordered-pair counting independently.
"""

import numpy as np
import json
import inspect
import hashlib
import os
import warnings
from numba import get_num_threads, njit, prange, set_num_threads
import math
from datetime import datetime, timezone
from scipy.optimize import brentq
from pathlib import Path
from typing import Any

if __package__:
    from .core import (
        GN_km_Msun,
        Gnlm,
        Hz_to_yr,
        Mbh_f,
        alpha_f,
        c_km_sec,
        chi_saturated,
        eV_to_Hz,
    )
    from .data_io import (
        CLOUD_INPUT_DIR, DETECTOR_INPUT_DIR, FIGURES_DIR, INPUT_DIR,
        CONTINUUM_VERSION, RESPONSE_LIBRARY,
        OBSERVATION_DIR, OUTPUT_DIR, PROJECT_ROOT,
        RESPONSE_COORDINATE_FORMULA,
        RESPONSE_COORDINATE_NAME,
        discover_enhancement_tables,
        discover_s_tables,
        load_enhancement_table,
        load_s_table,
    )
    from .cloud_qc import (cloud_qc_from_table, cloud_state_from_table, load_cloud_qc_numba_table,
        load_physical_cloud_qc_table, cloud_qc_physical_from_table, cloud_state_physical_from_table)
    from .rate_inputs import load_detector_asd, load_gwtc5_spin_distribution
    from .rate_results import (
        DETECTION_RUN_SCHEMA_VERSION, LEGACY_DETECTION_RATE_FIELDS,
        PRE_JOINT_DETECTION_RATE_FIELDS, PRE_Q_LT05_DETECTION_RATE_FIELDS,
        DetectionRateEstimate, DetectionRateResult, DetectionRun, SavedRateRuns,
        _atomic_save_npz, _format_run_parameter, _serialize_run_parameter,
        _upgrade_detection_rate_values, detection_run_id, load_detection_run,
    )
    from .rate_numerics import (bh_mass_pdf, radial_normalization, seed_monte_carlo,
                                velocity_normalization, relative_speed_kernel)
    from .rate_population import migration_zeta, population_pair_weight, prepare_population, POPULATION_MODEL_VERSION
else:
    from core import (
        GN_km_Msun,
        Gnlm,
        Hz_to_yr,
        Mbh_f,
        alpha_f,
        c_km_sec,
        chi_saturated,
        eV_to_Hz,
    )
    from data_io import (
        CLOUD_INPUT_DIR, DETECTOR_INPUT_DIR, FIGURES_DIR, INPUT_DIR,
        CONTINUUM_VERSION, RESPONSE_LIBRARY,
        OBSERVATION_DIR, OUTPUT_DIR, PROJECT_ROOT,
        RESPONSE_COORDINATE_FORMULA,
        RESPONSE_COORDINATE_NAME,
        discover_enhancement_tables,
        discover_s_tables,
        load_enhancement_table,
        load_s_table,
    )
    from cloud_qc import (cloud_qc_from_table, cloud_state_from_table, load_cloud_qc_numba_table,
        load_physical_cloud_qc_table, cloud_qc_physical_from_table, cloud_state_physical_from_table)
    from rate_inputs import load_detector_asd, load_gwtc5_spin_distribution
    from rate_results import (
        DETECTION_RUN_SCHEMA_VERSION, LEGACY_DETECTION_RATE_FIELDS,
        PRE_JOINT_DETECTION_RATE_FIELDS, PRE_Q_LT05_DETECTION_RATE_FIELDS,
        DetectionRateEstimate, DetectionRateResult, DetectionRun, SavedRateRuns,
        _atomic_save_npz, _format_run_parameter, _serialize_run_parameter,
        _upgrade_detection_rate_values, detection_run_id, load_detection_run,
    )
    from rate_numerics import (bh_mass_pdf, radial_normalization, seed_monte_carlo,
                              velocity_normalization, relative_speed_kernel)
    from rate_population import migration_zeta, population_pair_weight, prepare_population, POPULATION_MODEL_VERSION

CLIGHT = c_km_sec
CLOUD_QC_READER_VERSION = 5  # Resolve mixed superradiance boundaries and seed-dependent onset.
MBH_MAX_DEFAULT = 30 # Msun # can be even 50-100 Msun, but we want to be conservative
MBH_MIN_DEFAULT = 5 # Msun
MASS_SEGREGATION_P0_DEFAULT = 0.5
# Multiplicative variance correction; unrelated to spin Xi or capture-response xi.
RATE_XI_DEFAULT = 3.0
MSMBH_MIN = 1e5 # Msun
MSMBH_MAX = 1e7 # Msun
XI_MIN_DEFAULT = 0.0
XI_MAX_DEFAULT = 0.998
SPIN_DISTRIBUTION_UNIFORM = 0
SPIN_DISTRIBUTION_GWTC5 = 1
SPIN_DISTRIBUTION_GAUSSIAN = 2
SPIN_DISTRIBUTION_DEFAULT = "uniform"
GAUSSIAN_SPIN_MEAN_DEFAULT = 0.7
GAUSSIAN_SPIN_SIGMA_DEFAULT = 0.5
BH_AGE_YR_DEFAULT = 1e9
BH_AGE_MIN_YR_DEFAULT = 1e8
BH_AGE_MAX_YR_DEFAULT = 1e10
BH_AGE_FIXED = 0
BH_AGE_UNIFORM = 1
BH_AGE_LOG_UNIFORM = 2
BH_AGE_DISTRIBUTION_DEFAULT = BH_AGE_LOG_UNIFORM
R_MAX_MODEL_M_SIGMA = 0
R_MAX_MODEL_POWER_LAW = 1
R_MAX_MODEL_DEFAULT = "power_law"
# Shared model assumption for converting observed M_star=M_SMBH radii to
# M_star=2*M_SMBH: rho_star ~ r^-gamma, so delta B=log10(2)/(3-gamma).
R_INFL_STELLAR_GAMMA = 1.5
R_INFL_MASS_CONVERSION_DEX = np.log10(2) / (3 - R_INFL_STELLAR_GAMMA)
# Hannah+24 Eq.16 dynamical sample: A=.75, B=1.40 in the published fit.
# B=1.601 includes the rounded +log10(2)/(3-1.5) mass-convention shift.
R_INFL_A_DEFAULT = 0.75
R_INFL_B_DEFAULT = round(1.40 + R_INFL_MASS_CONVERSION_DEX, 3)

# Named prescriptions for the notebook radius comparisons. xi is the associated
# rate multiplier, not a change to the production XI default.
# log10(r_infl/pc) = A log10(M_SMBH / 1e8 Msun) + B.
# Thomas+16 Figs. 3-4: https://arxiv.org/pdf/1604.01400
# log10(r_SOI/kpc)=-0.01+0.95 log10(r_b/kpc);
# log10(M_BH/Msun)=10.27+1.17 log10(r_b/kpc).
# Their r_SOI encloses M_BH in stars. Convert to M_star(<r_infl)=2 M_BH
# assuming rho_star ~ r^-3/2: multiply radius by 2^(2/3), i.e. add
# (2/3)*log10(2) to B. This is a model conversion, not a Thomas fit parameter.
R_INFL_A_THOMAS = 0.95 / 1.17
R_INFL_B_THOMAS = 3 - 0.01 + (8 - 10.27) * R_INFL_A_THOMAS + R_INFL_MASS_CONVERSION_DEX
R_INFL_PRESCRIPTIONS = {
    "hannah_default": dict(r_max_model=R_MAX_MODEL_DEFAULT,
                          r_infl_A=R_INFL_A_DEFAULT, r_infl_B=R_INFL_B_DEFAULT, xi=7.5),
    # Hannah full-sample fit, converted and rounded like the default above.
    "hannah_alternative": dict(r_max_model="power_law",
                              r_infl_A=0.62,
                              r_infl_B=round(1.51 + R_INFL_MASS_CONVERSION_DEX, 3), xi=7.5),
    # Rasskazov Eq.33: 3.14 pc*(M/4e6)^.543 -> B=1.256011, rounded below.
    # Its stellar normalization already encloses 2*M_SMBH (Eq.11).
    "rasskazov": dict(r_max_model="power_law", r_infl_A=0.543, r_infl_B=1.256, xi=3.0),
    "thomas": dict(r_max_model="power_law",
                   r_infl_A=R_INFL_A_THOMAS, r_infl_B=R_INFL_B_THOMAS, xi=3.0),
    "m_sigma": dict(r_max_model="m_sigma", xi=3.0),
}
R_INFL_LABELS = {
    "hannah_default": r"{\rm Hannah\mathrm{+}24,\ default}",
    "hannah_alternative": r"{\rm Hannah\mathrm{+}24,\ alternative}",
    "rasskazov": r"{\rm Rasskazov\mathrm{+}19}",
    "thomas": r"{\rm Thomas\mathrm{+}16}",
    "m_sigma": r"M\mathrm{-}\sigma",
}
GN_KM_MSUN = GN_km_Msun         # km/Msun [-2]
YR_TO_SEC = 365.25*24*3600 # s/year
PC_TO_KM = 3.0856e13
PC_TO_YR = PC_TO_KM/CLIGHT/YR_TO_SEC
PCINV_TO_INVYR = 1/PC_TO_YR
PCINV_TO_HZ = 1/(PC_TO_YR*YR_TO_SEC)

GN_PC_MSUN = GN_KM_MSUN/PC_TO_KM
COSMOLOGY_H0_KM_S_MPC = 67.5
COSMOLOGY_OMEGA_M = 0.315
COSMOLOGY_OMEGA_LAMBDA = 1.0 - COSMOLOGY_OMEGA_M
COSMOLOGY_ZMAX_CAP = 20.0
COSMOLOGY_INTEGRATION_STEPS = 96
DL2_TABLE_VERSION = 4
VDET_COSMO_TABLE_VERSION = 3
DETECTOR_MODEL_VERSION = "peters-power-time-2026-11"
DETECTOR_TABLE_E0 = 0.99
DETECTOR_ECCENTRICITY_NODES = 4097
DL2_MTOT_MIN_DEFAULT = 8.0
DL2_MTOT_MAX_DEFAULT = 200.0
VDET_COSMO_MTOT_SOURCE_MAX_DEFAULT = 250.0
VDET_COSMO_DL2_MTOT_Z_MAX_DEFAULT = 400.0
ET_D_DL2_MTOT_Z_MAX_DEFAULT = (
    VDET_COSMO_MTOT_SOURCE_MAX_DEFAULT * (1.0 + COSMOLOGY_ZMAX_CAP)
)
CLOUD_INCLINATIONS_DEFAULT = np.array([0, np.pi/3, np.pi/2, 2*np.pi/3, np.pi])
CLOUD_EXISTENCE_QC_THRESHOLD = 1e-6
N_GW = 85.0 * np.pi / (12.0 * np.sqrt(2.0))


_GWTC5_SPIN_PATH = OBSERVATION_DIR / "GWTC-5_spin_BBH_distribution_z=0.2.csv"
_GWTC5_SPIN_MISSING = f"GWTC-5 spin table is missing: {_GWTC5_SPIN_PATH}. Install the scientific inputs."

# Contiguous arrays keep the Numba signatures identical with and without the
# optional input. A zero length marks an unavailable table and is checked
# before empirical sampling, including before launching parallel workers.
try:
    (GWTC5_SPIN_GRID, GWTC5_SPIN_PDF, GWTC5_SPIN_CDF,
     _GWTC5_SPIN_SHA256) = load_gwtc5_spin_distribution(_GWTC5_SPIN_PATH)
except FileNotFoundError:
    GWTC5_SPIN_GRID, GWTC5_SPIN_PDF, GWTC5_SPIN_CDF = (np.empty(0) for _ in range(3))
    _GWTC5_SPIN_SHA256 = None


def _prepare_spin_distribution(spin_distribution: str | int) -> tuple[str, int]:
    """Normalize the initial-spin prescription used by the Monte Carlo.

    Args:
        spin_distribution (str | int): Public name or internal selector.

    Returns:
        tuple[str, int]: Canonical name and Numba-compatible selector.
    """
    selector_names = {
        SPIN_DISTRIBUTION_UNIFORM: SPIN_DISTRIBUTION_DEFAULT,
        SPIN_DISTRIBUTION_GWTC5: "gwtc_5",
        SPIN_DISTRIBUTION_GAUSSIAN: "gaussian",
    }
    if isinstance(spin_distribution, (int, np.integer)):
        selector = int(spin_distribution)
        if selector in selector_names:
            return selector_names[selector], selector
        raise ValueError(f"unknown spin_distribution selector {spin_distribution}")
    normalized = str(spin_distribution).strip().lower().replace("-", "_")
    aliases = {
        "uniform": SPIN_DISTRIBUTION_UNIFORM,
        "gwtc5": SPIN_DISTRIBUTION_GWTC5,
        "gwtc_5": SPIN_DISTRIBUTION_GWTC5,
        "gaussian": SPIN_DISTRIBUTION_GAUSSIAN,
        "normal": SPIN_DISTRIBUTION_GAUSSIAN,
    }
    if normalized not in aliases:
        raise ValueError(
            "spin_distribution must be 'uniform', 'GWTC-5', or 'gaussian'"
        )
    selector = aliases[normalized]
    return selector_names[selector], selector


def _validate_gaussian_spin_parameters(mean: float, sigma: float) -> None:
    """Validate the tunable Gaussian spin parameters at the Python API edge."""
    if not np.isfinite(mean):
        raise ValueError("gaussian_spin_mean must be finite")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("gaussian_spin_sigma must be finite and positive")


@njit(fastmath=True)
def _normalized_bh_mass_pdf(mass, beta, mass_min, mass_max):
    """Normalized PDF of the initial component mass, in inverse solar masses.

    ``F(m) = m^{-beta} / integral_{m_min}^{m_max} x^{-beta} dx`` within the
    mass bounds, and zero elsewhere. At ``beta=1``,
    ``F(m) = 1/[m log(m_max/m_min)]``.

    Khalaf et al. (arXiv:2609.12052v1), Eq. (S44), with the beta=1 branch
    defined by the normalized limit. See also Rasskazov & Kocsis
    (arXiv:1902.03242v2), Eq. (7).
    """
    return bh_mass_pdf(mass, beta, mass_min, mass_max)

RATE_MODEL_VERSION = "normalized_initial_population_v2"
POPULATION_MASS_CONVENTION = "initial"
DETECTION_SAMPLE_FIELDS = (
    "M1",
    "M1_initial",
    "M2",
    "Mtot",
    "q",
    "MSMBH",
    "rho_p0",
    "r_over_rG",
    "r_pc",
    "wbar",
    "vmax",
    "wbar_max",
    "Xi_1",
    "BH_age_1_yr",
    "cloud_alpha1",
    "cloud_alpha1_current",
    "cloud_chi1_current",
    "qc1",
    "qc211_1",
    "qc322_1",
    "cloud_mode_1",
    "inclination_index",
    "inclination",
    "dL_max_Mpc",
    "detection_volume_Mpc3",
    "merger_weight",
    "detection_weight",
    "dL_max_ET_D_Mpc",
    "detection_volume_ET_D_Mpc3",
    "detection_weight_ET_D",
    "f_peak_at_e_goal_Hz",
    "eccentric_flag",
    "near_smbh",
    "m1_gt20",
    "m1_gt50",
    "q_lt05",
    "q_lt03",
    "q_lt01",
    "valid",
    "rejection_code",
    "integrand",
    "mc_volume_weight",
    "wmax_GW",
    "wbar_max_phys",
    "alpha_bh_density_1",
    "alpha_bh_density_2",
    "rmin_over_rG",
    "rmax_over_rG",
    "M2_initial",
    "cloud_host_mass",
    "cloud_host_q",
    "eccentric_detection_weight",
    "eccentric_detection_weight_ET_D",
    "f_peak_eccentric_cut_Hz",
    "cloud_state_fallback",
    "cloud_response_q_extrapolated",
)
(
    SAMPLE_M1,
    SAMPLE_M1_initial,
    SAMPLE_M2,
    SAMPLE_MTOT,
    SAMPLE_Q,
    SAMPLE_MSMBH,
    SAMPLE_RHO_P0,
    SAMPLE_R_OVER_RG,
    SAMPLE_R_PC,
    SAMPLE_WBAR,
    SAMPLE_VMAX,
    SAMPLE_WBAR_MAX,
    SAMPLE_XI1,
    SAMPLE_BH_AGE1,
    SAMPLE_CLOUD_ALPHA1,
    SAMPLE_CLOUD_ALPHA1_CURRENT,
    SAMPLE_CLOUD_CHI1_CURRENT,
    SAMPLE_QC1,
    SAMPLE_QC211_1,
    SAMPLE_QC322_1,
    SAMPLE_CLOUD_MODE_1,
    SAMPLE_INCLINATION_INDEX,
    SAMPLE_INCLINATION,
    SAMPLE_DL_MAX,
    SAMPLE_DETECTION_VOLUME,
    SAMPLE_MERGER_WEIGHT,
    SAMPLE_DETECTION_WEIGHT,
    SAMPLE_DL_MAX_ET,
    SAMPLE_DETECTION_VOLUME_ET,
    SAMPLE_DETECTION_WEIGHT_ET,
    SAMPLE_F_PEAK_E_GOAL,
    SAMPLE_ECCENTRIC_FLAG,
    SAMPLE_NEAR_SMBH,
    SAMPLE_M1_GT20,
    SAMPLE_M1_GT50,
    SAMPLE_Q_LT05,
    SAMPLE_Q_LT03,
    SAMPLE_Q_LT01,
    SAMPLE_VALID,
    SAMPLE_REJECTION_CODE,
    SAMPLE_INTEGRAND,
    SAMPLE_MC_VOLUME_WEIGHT,
    SAMPLE_WMAX_GW,
    SAMPLE_WBAR_MAX_PHYS,
    SAMPLE_ALPHA_BH_DENSITY_1,
    SAMPLE_ALPHA_BH_DENSITY_2,
    SAMPLE_RMIN_OVER_RG,
    SAMPLE_RMAX_OVER_RG,
    SAMPLE_M2_INITIAL,
    SAMPLE_CLOUD_HOST_MASS,
    SAMPLE_CLOUD_HOST_Q,
    SAMPLE_ECCENTRIC_DETECTION_WEIGHT,
    SAMPLE_ECCENTRIC_DETECTION_WEIGHT_ET,
    SAMPLE_F_PEAK_ECCENTRIC_CUT,
    SAMPLE_CLOUD_STATE_FALLBACK,
    SAMPLE_CLOUD_RESPONSE_Q_EXTRAPOLATED,
) = range(len(DETECTION_SAMPLE_FIELDS))

REJECTION_NONE = 0
REJECTION_RADIAL_BOUNDS = 1
REJECTION_VELOCITY_BOUNDS = 2
REJECTION_DENSITY_NORMALIZATION = 3
REJECTION_NONFINITE_WEIGHT = 4
DETECTION_REJECTION_CODES = {
    REJECTION_NONE: "accepted",
    REJECTION_RADIAL_BOUNDS: "invalid_radial_bounds",
    REJECTION_VELOCITY_BOUNDS: "empty_velocity_interval",
    REJECTION_DENSITY_NORMALIZATION: "invalid_density_normalization",
    REJECTION_NONFINITE_WEIGHT: "nonfinite_monte_carlo_weight",
}

SAMPLE_BOOLEAN_FIELDS = {
    "cloud_state_fallback",
    "cloud_response_q_extrapolated",
    "eccentric_flag",
    "near_smbh",
    "m1_gt20",
    "m1_gt50",
    "q_lt05",
    "q_lt03",
    "q_lt01",
    "valid",
}


def BH_age_distribution_tag(
    distribution: int = BH_AGE_DISTRIBUTION_DEFAULT,
    fixed_age_yr: float = BH_AGE_YR_DEFAULT,
    min_age_yr: float = BH_AGE_MIN_YR_DEFAULT,
    max_age_yr: float = BH_AGE_MAX_YR_DEFAULT,
) -> str:
    """Return a stable filename tag for the selected BH-age model.

    Args:
        distribution (int): Integer selector for the BH-age probability distribution.
        fixed_age_yr (float): Fixed primary-BH age in years.
        min_age_yr (float): Minimum sampled primary-BH age in years.
        max_age_yr (float): Maximum sampled primary-BH age in years.

    Returns:
        str: Stable filename tag describing the selected BH-age model.
    """
    if distribution == BH_AGE_FIXED:
        tag = f"fixed_{fixed_age_yr:.0e}yr"
    elif distribution == BH_AGE_LOG_UNIFORM:
        tag = f"loguniform_{min_age_yr:.0e}_{max_age_yr:.0e}yr"
    else:
        tag = f"uniform_{min_age_yr:.0e}_{max_age_yr:.0e}yr"
    return tag.replace("+", "")


@njit(fastmath=True)
def gamma_numba(x):
    """Evaluate the gamma function through a Numba-compatible wrapper.

    Mathematical definition (DLMF Eq. 5.2.1):
    ``Gamma(x) = integral_0^infty t^{x-1} exp(-t) dt`` for ``x>0``.
    This wrapper also supports real arguments where ``math.gamma`` is defined.

    Args:
        x (float): Real gamma-function argument.

    Returns:
        float: ``Gamma(x)``.
    """
    return math.gamma(x)
@njit(fastmath=True)
def bessel_j(n, x):
    """Numba-compatible Bessel function of the first kind J_n(x).

    For integer ``n``, use
    ``J_n(x) = (1/pi) integral_0^pi cos(n t - x sin(t)) dt`` and
    ``J_{-n}(x)=(-1)^n J_n(x)`` (DLMF Eqs. 10.9.2 and 10.4.1).
    This supplies the harmonics of O'Leary et al. (arXiv:0807.2638v2),
    Eq. (52). For |x| <= 1/2 and n >= 0 use the series (DLMF Eq. 10.2.2)
    ``J_n(x) = (x/2)^n sum_{k>=0} (-x^2/4)^k / [k! (n+k)!]``.
    Larger arguments use midpoint quadrature with a count set by n.

    Args:
        n (int): Integer Bessel order.
        x (float): Real Bessel argument.

    Returns:
        float: Bessel function ``J_n(x)``.
    """
    n_abs = abs(n)
    if abs(x) <= 0.5:
        # Quadrature loses the small residual J_n ~ x^n after cancellation.
        # The harmonic recurrence then amplifies its absolute error by 1/x.
        term = 1.0
        for j in range(1, int(n_abs) + 1):
            term *= (0.5 * x) / j
        value = term
        # At |x| <= 1/2 the first omitted term is at most
        # (1/16)^9 / (9!)^2 < 1.2e-22 times the leading term.
        for k in range(1, 9):
            term *= (-0.25 * x * x) / (k * (n_abs + k))
            value += term
        return -value if n < 0 and int(n_abs) % 2 else value
    # To resolve cos(n*t) we need steps > n. 
    # For x ~ n, we need even more to be accurate.
    steps = max(128, int(n_abs * 4))
    dt = np.pi / steps
    res = 0.0
    for i in range(steps):
        t = (i + 0.5) * dt
        # For large t, the integral oscillates and cancels out.
        # We could technically truncate, but for safety we integrate to pi.
        res += np.cos(n_abs * t - x * np.sin(t))
    
    out = res * dt / np.pi
    if n < 0 and int(n_abs) % 2 != 0:
        return -out
    return out

@njit(fastmath=True)
def g_OLeary_2009(n, e):
    """Relative quadrupole GW power in orbital harmonic ``n >= 1``.

    ``g(n,e) = (n^4/32)[A^2+(1-e^2)B^2+4 J_n^2/(3 n^2)]``,
    ``A = J_{n-2}-2e J_{n-1}+2 J_n/n+2e J_{n+1}-J_{n+2}``,
    ``B = J_{n-2}-2J_n+J_{n+2}``, where every ``J_k = J_k(n e)``.
    At ``e=0``, ``g(n,0)=1`` at ``n=2`` and zero elsewhere.

    Peters & Mathews (1963), Eq. (20), and O'Leary et al.
    (arXiv:0807.2638v2), Eq. (52). Khalaf et al. (arXiv:2609.12052v1),
    Eq. (S62), uses this harmonic factor in the reach.
    """
    # The recurrence below divides by n*e. Its exact circular limit is a
    # quadrupole at n=2, not zero (J_0(0)=1).
    if e == 0.0:
        return 1.0 if n == 2 else 0.0
    # Pre-calculating x = n*e
    xe = n * e
    # Using recurrence relations for efficiency:
    # J_{n-2}(x) = (2(n-1)/x) J_{n-1}(x) - J_n(x)
    # J_{n+2}(x) = (2(n+1)/x) J_{n+1}(x) - J_n(x)
    
    jn = bessel_h(n, xe)
    jnm1 = bessel_h(n-1, xe)
    jnp1 = bessel_h(n+1, xe)
    
    jnm2 = (2*(n-1)/xe) * jnm1 - jn if xe != 0 else 0.0
    jnp2 = (2*(n+1)/xe) * jnp1 - jn if xe != 0 else 0.0

    # Integer n**4 wraps in compiled high-harmonic sums (e.g. n=65536).
    # e0=.999 reaches n~223550, so promote before taking powers.
    n_float = float(n)
    return n_float**4 / 32 *(
                (jnm2 - 2*e*jnm1 + 2/n*jn + 2*e*jnp1 - jnp2)**2
                + (1-e**2) * (jnm2 - 2*jn + jnp2)**2
                + 4/3/n_float**2 * jn**2
            )

@njit(fastmath=True)
def bessel_h(n, x):
    """Evaluate integer-order Bessel J while supporting negative orders.

    Implement ``J_{-n}(x)=(-1)^n J_n(x)`` through
    ``bessel_j`` (DLMF Eq. 10.4.1). This supplies the harmonics of
    O'Leary et al. (arXiv:0807.2638v2), Eq. (52).

    Args:
        n (int): Integer Bessel order.
        x (float): Real function argument.

    Returns:
        float: Approximation to ``J_n(x)``.
    """
    # Helper to avoid negative n issues in recursion
    return bessel_j(n, x)
@njit(fastmath=True)
def s_OLeary_2009(e, e0):
    """Peters power/time eccentricity factor in the O'Leary convention.

    With ``K=121/304``, the implemented factor is
    ``s(e,e0) = (e/e0)^{24/19} [(1+Ke^2)/(1+Ke0^2)]^{1740/2299}
    (1+e0)^2 (1-e^2)^{3/2}/(1-183e^2/304-121e^4/304)``.
    O'Leary et al. (arXiv:0807.2638v2), Eqs. (48), (49), (55) and (56);
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S62) and (S63).

    The initial-pericenter conversion contributes (1+e0)^2. The printed
    (1+e0^2) in O'Leary Eq. 56 is inconsistent with Peters a(e) and Eqs. 48-49.

    Args:
        e (float): Orbital eccentricity.
        e0 (float): Initial orbital eccentricity.

    Returns:
        float: O'Leary eccentric-inspiral evolution factor.
    """
    return (e/e0)**(24/19) \
        * (1+121/304*e**2)**(1740/2299)\
        / (1+121/304*e0**2)**(1740/2299) \
        * (1 + e0)**2 * (1 - e**2)**(3/2)\
        / (1 -183/304 * e**2 - 121/304 * e**4)

@njit(fastmath=True)
def f_n(n, e, Mtot, rho_p, z = 0):
    """Observed orbital harmonic for source-frame Mtot at redshift z, in Hz

    ``f_n = n c^3 (1-e)^{3/2}/[2 pi G Mtot (1+z) rho_p^{3/2}]``.
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S64), and O'Leary et al.
    (arXiv:0807.2638v2), Eq. (51).

    Args:
        n (int): Integer order, index, or principal quantum number used by the calculation.
        e (float): Orbital eccentricity.
        Mtot (float): Binary total mass in solar masses.
        rho_p (float | np.ndarray): Dimensionless pericenter in total-mass units.
        z (float): Cosmological redshift; see the function's mass-frame convention.

    Returns:
        float: Observed frequency of orbital harmonic ``n`` in hertz.
    """
    return n * (1-e)**(3/2) \
        / (2*np.pi * GN_PC_MSUN * (1+z)* Mtot * rho_p**(3/2)) * PCINV_TO_HZ
@njit(fastmath=True)
def n_max(e0):
    """Harmonic truncation estimate evaluated at the instantaneous eccentricity.

    ``n_max(e)=floor[5 sqrt(1+e)/(1-e)^{3/2}]``.
    Implemented with instantaneous e as in O'Leary et al.
    (arXiv:0807.2638v2), Eq. (53). Khalaf et al.
    (arXiv:2609.12052v1), Sec. III.3 after Eq. (S64), describes
    the fixed-initial-eccentricity version of this cutoff.

    Args:
        e0 (float): Eccentricity at the current inspiral integration point.

    Returns:
        float: Integer-valued cutoff for the harmonic sum, not its power peak.
    """
    return np.floor(5 * (1+e0)**(0.5) / (1-e0)**(1.5))
@njit(fastmath=True)
def rhop_eLSO(e):
    """Pericenter at the Schwarzschild test-particle last stable orbit.

    ``rho_{p,LSO}(e) = (6+2e)/(1+e)`` in units of ``G Mtot/c^2``.
    O'Leary et al. (arXiv:0807.2638v2), Eq. (23), and Khalaf et al.
    (arXiv:2609.12052v1), Sec. III.3 after Eq. (S63).

    Args:
        e (float): Orbital eccentricity.

    Returns:
        float: Dimensionless pericenter at the last stable orbit.
    """
    return 2 * (3 + e) / (1 + e)

@njit(fastmath=True)
def rhop_evol(e, rhop0, e0):
    """Evolve the initial pericenter along the Peters inspiral trajectory.

    ``rho_p(e) = rho_p0 (e/e0)^{12/19} (1+e0)/(1+e)
    [(304+121e^2)/(304+121e0^2)]^{870/2299}``.
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S63), with the constant
    fixed by ``rho_p(e0)=rho_p0``. O'Leary et al.
    (arXiv:0807.2638v2), Eqs. (21) and (22), give the ``e0=1`` limit.

    Args:
        e (float): Orbital eccentricity.
        rhop0 (Any): Initial dimensionless pericenter.
        e0 (float): Initial orbital eccentricity.

    Returns:
        float: Dimensionless pericenter evolved to eccentricity ``e``.
    """
    ff =  (e/e0)**(12./19) * (1 + e0)/ (1 + e)\
            * ((304 + 121 * e**2) / (304 + 121 * e0**2))**(870./2299)
    return rhop0 * ff

@njit(fastmath=True)
def dt_de_Peters(e, rho_p0, e0, Mtot, eta_val):
    """Positive residence-time magnitude |dt/de| from Peters evolution.

    ``|dt/de| = (15/304)(G Mtot/(c^3 eta)) rho_p(e)^4
    (1+e)^{5/2}/[e (1-e)^{3/2} (1+121 e^2/304)]``.
    Invert Peters (1964), Eq. (5.7), in the pericenter coordinates of
    O'Leary et al. (arXiv:0807.2638v2), Eq. (20). The trajectory is
    given by Khalaf et al. (arXiv:2609.12052v1), Eq. (S63).

    Args:
        e (float): Orbital eccentricity.
        rho_p0 (float): Initial dimensionless pericenter.
        e0 (float): Initial orbital eccentricity.
        Mtot (float): Binary total mass in solar masses.
        eta_val (Any): Symmetric mass ratio.

    Returns:
        float: Positive ``|dt/de|`` in seconds; eccentricity decreases with time.
    """
    rhop = rhop_evol(e, rho_p0, e0)
    # rg/c in seconds
    rg_over_c = (GN_km_Msun * Mtot) / c_km_sec
    
    prefac = (15.0 / 304.0) * (rg_over_c / eta_val)
    term_e = rhop**4 / (e * (1.0 + (121.0/304.0) * e**2))
    term_ecc = (1.0 + e)**2.5 / (1.0 - e)**1.5
    
    return prefac * term_e * term_ecc

_PETERS_TIME_NODES, _PETERS_TIME_WEIGHTS = np.polynomial.legendre.leggauss(32)


@njit
def _peters_time_scale(rho_p0, e0, Mtot, eta_val):
    """Return the time prefactor in Peters (1964), Eqs. (5.11) and (5.14).

    With ``K=121/304``, the invariant is
    ``A=rho_p0 (1+e0) e0^{-12/19} (1+K e0^2)^{-870/2299}``.
    The scale is ``(15/304) (G Mtot/(c^3 eta)) A^4`` in seconds.
    See also O'Leary et al. (arXiv:0807.2638v2), Eqs. (20)--(24).
    """
    invariant = rho_p0 * (1.0 + e0) / (
        e0**(12.0 / 19.0) * (1.0 + (121.0 / 304.0) * e0**2)**(870.0 / 2299.0)
    )
    return (15.0 / 304.0) * (GN_km_Msun * Mtot / c_km_sec) * invariant**4 / eta_val


@njit
def _peters_time_integral(u_min, u_max):
    """Integrate the dimensionless Peters time in a regular coordinate.

    For ``u=sqrt(e/(1-e))``, the transformed integrand is
    ``2 sqrt(e) e^{29/19} (1+K e^2)^{1181/2299}/(1+e)^{3/2}``,
    where ``e=u^2/(1+u^2)`` and ``K=121/304``.
    This removes the parabolic endpoint singularity of the eccentricity
    integrand in O'Leary et al. (arXiv:0807.2638v2), Eq. (24).
    """
    left = u_min
    integral = 0.0
    while left < u_max:
        right = min(u_max, max(1.0, 2.0 * left))
        half_width = 0.5 * (right - left)
        midpoint = left + half_width
        subtotal = 0.0
        for i in range(len(_PETERS_TIME_NODES)):
            u = midpoint + half_width * _PETERS_TIME_NODES[i]
            e = u**2 / (1.0 + u**2)
            value = (2.0 * e**(77.0 / 38.0) * (1.0 + (121.0 / 304.0) * e**2)**(1181.0 / 2299.0)
                     / (1.0 + e)**1.5)
            subtotal += _PETERS_TIME_WEIGHTS[i] * value
        integral += half_width * subtotal
        left = right
    return integral


@njit
def t_merge_peters(rho_p0, e_capture, Mtot, eta_val):
    """Time from capture to the last stable orbit in seconds.

    ``t_merge = integral_{e_LSO}^{e_capture} |dt/de| de``
    for ``e_capture > e_LSO``. Integrate in ``u=sqrt(e/(1-e))``
    to resolve near-parabolic capture. O'Leary et al.
    (arXiv:0807.2638v2), Eqs. (20), (23), and (24).
    """
    e_lso = eLSO(rho_p0, e_capture)
    if e_capture <= e_lso:
        return 0.0
    if e_capture == 1.0:
        return np.inf
    u_min = np.sqrt(e_lso / (1.0 - e_lso))
    u_capture = np.sqrt(e_capture / (1.0 - e_capture))
    return _peters_time_scale(rho_p0, e_capture, Mtot, eta_val) * _peters_time_integral(
        u_min, u_capture
    )


@njit
def find_e_before_merger(Mtot, eta_val, rho_p0, e_capture, Tobs_yr):
    """Return the eccentricity at the start of the observing window.

    Solve ``integral_{e_LSO}^{e_start}|dt/de| de = Tobs`` in the
    regular coordinate ``u=sqrt(e/(1-e))``, with the upper limit
    clipped at capture. O'Leary et al. (arXiv:0807.2638v2),
    Eqs. (20), (23) and (24). Tobs is supplied in years.
    """
    if Tobs_yr <= 0 or np.isinf(Tobs_yr):
        return e_capture
    e_lso = eLSO(rho_p0, e_capture)
    if e_capture <= e_lso:
        return e_capture
    target = Tobs_yr * YR_TO_SEC / _peters_time_scale(rho_p0, e_capture, Mtot, eta_val)
    u_min = np.sqrt(e_lso / (1.0 - e_lso))
    lo = u_min
    if e_capture == 1.0:
        hi = max(1.0, 2.0 * lo)
        while _peters_time_integral(u_min, hi) < target:
            hi *= 2.0
    else:
        hi = np.sqrt(e_capture / (1.0 - e_capture))
        if _peters_time_integral(u_min, hi) <= target:
            return e_capture
    for _ in range(56):
        mid = lo + 0.5 * (hi - lo)
        if mid == lo or mid == hi:
            break
        if _peters_time_integral(u_min, mid) < target:
            lo = mid
        else:
            hi = mid
    u = lo + 0.5 * (hi - lo)
    return u**2 / (1.0 + u**2)


@njit(fastmath=True)
def eLSO(rhop0, e0, e_min=1e-10, e_max=1.0):
    """Solve for ex such that rhop_evol(ex, rhop0, e0) = rhop_eLSO(ex) using bisection.

    Solve ``rho_p(e_LSO)(1+e_LSO) = 6+2 e_LSO`` on the search
    interval clipped to ``e <= e0``. Khalaf et al.
    (arXiv:2609.12052v1), Eq. (S63) and the following paragraph;
    O'Leary et al. (arXiv:0807.2638v2), Eq. (23).

    Args:
        rhop0 (Any): Initial dimensionless pericenter.
        e0 (float): Initial orbital eccentricity.
        e_min (float): Minimum eccentricity in the interpolation or integration range.
        e_max (float): Maximum eccentricity in the interpolation or integration range.

    Returns:
        float: Orbital eccentricity at the last stable orbit.
    """
    e_max = min(e_max, e0)
    f_lo = rhop_evol(e_min, rhop0, e0) - rhop_eLSO(e_min)
    f_hi = rhop_evol(e_max, rhop0, e0) - rhop_eLSO(e_max)
    
    if f_lo * f_hi > 0:
        return e_max if f_hi < 0 else e_min
        
    a = e_min
    b = e_max
    for _ in range(50):
        mid = (a + b) / 2
        f_mid = rhop_evol(mid, rhop0, e0) - rhop_eLSO(mid)
        if f_mid * f_lo < 0:
            b = mid
        else:
            a = mid
            f_lo = f_mid
    return (a + b) / 2

@njit(fastmath=True)
def dLmax_squared(M1, M2, rho_p0, e0 = 0.99, z=0, SNRLIM=8, Tobs = 0.0,
                  n_e=DETECTOR_ECCENTRICITY_NODES, detector_asd=None):
    """Angle-averaged inspiral reach squared in Mpc^2 for the selected detector.

    In Mpc^2 the implemented formula is
    ``D_max^2 = 10^{-12} (48/95) eta r_g^3 rho_p0^2/(SNRLIM^2 c_pc)
    integral_{e_LSO}^{e_start} (de/e)
    sum_{n=1}^{n_max(e)} g(n,e) s(e,e0)/[n^2 S_h(f_n)]``,
    where ``r_g=G Mtot/c^2`` is in pc and ``c_pc`` in pc/s.
    The code integrates in logit(e) and groups the high-n summands.

    O'Leary et al. (arXiv:0807.2638v2), Eqs. (48)--(56), and Gondan
    et al. (arXiv:1711.09989v2), Eqs. (C5)--(C8), give the
    ``n^{-2}`` harmonic weight absent from the printed reach in
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S62).

    At z=0, masses are in the supplied detector frame. The legacy z argument
    shifts frequencies only; use detector_dL2_redshifted for source-frame
    masses at nonzero redshift so the amplitude uses redshifted masses too.
    Noise input is ASD; the integrand squares it once to obtain the PSD.

    Args:
        M1 (float): Primary BH mass in solar masses.
        M2 (float): Secondary BH mass in solar masses.
        rho_p0 (float): Initial dimensionless pericenter.
        e0 (float): Initial orbital eccentricity.
        z (float): Cosmological redshift; see the function's mass-frame convention.
        SNRLIM (int): Signal-to-noise detection threshold.
        Tobs (float): Last pre-merger years to integrate; zero uses the full inspiral.
        n_e (int): Logit-e quadrature nodes; exposed for convergence checks.
        detector_asd (tuple | None): Frequency and ASD arrays for this detector.
            None uses the active noise curve for historical direct calls.

    Returns:
        float: Squared luminosity-distance reach in Mpc^2.
    """
    if detector_asd is None:
        _require_active_detector_asd()
        noise_frequency, noise_amplitude = Sh_f, Sh_h
    else:
        noise_frequency, noise_amplitude = detector_asd
        if len(noise_frequency) == 0:
            raise ValueError("Specify the secondary detector for out-of-table reach")
    if e0 <= 0.0 or e0 >= 1.0:
        raise ValueError("direct detector calculation requires 0 < e0 < 1")
    if Tobs < 0.0 or n_e < 2:
        raise ValueError("Tobs must be nonnegative and n_e at least 2")
    Mtot = M1 + M2
    eta_val = (M1*M2)/Mtot**2

    e_lso = eLSO(rho_p0, e0)
    
    # "Last Tobs years before merger" logic
    if Tobs > 0.0:
        # e_start_obs is the eccentricity when T_to_merger = Tobs
        # (clipped by capture eccentricity e0)
        e_start_obs = find_e_before_merger(Mtot, eta_val, rho_p0, e0, Tobs)
    else:
        e_start_obs = e0

    if e_start_obs <= e_lso:
        return 0.0

    # Eq. (55) is integrated over de/e. A uniform grid in logit(e)
    # resolves both the nearly circular LSO and the initial e ~ 1 phase.
    x_lso = np.log(e_lso / (1.0 - e_lso))
    x_start = np.log(e_start_obs / (1.0 - e_start_obs))
    dx = (x_start - x_lso) / (n_e - 1)
    
    integral_sum = 0.0
    for i in range(n_e):
        x = x_lso + i * dx
        e = 1.0 / (1.0 + np.exp(-x))
        rho_p = rhop_evol(e, rho_p0, e0)
        n_m = int(n_max(e))
        inner_sum = 0.0
        # Optimized n-sum with log-like stepping for high harmonics
        n = 1
        while n <= n_m:
            if n < 50:
                dn = 1
            elif n < 500:
                dn = 5
            else:
                dn = int(n / 50) # ~2% steps
            
            if n + dn > n_m:
                dn = n_m - n + 1
            
            # Evaluate at the midpoint of the step for better accuracy
            n_eval = n + (dn - 1) // 2

            f_n_e = f_n(n_eval, e, Mtot, rho_p, z)
            if noise_frequency[0] <= f_n_e <= noise_frequency[-1]:
                g_n_e = g_OLeary_2009(n_eval, e)
                s_n_e_e0 = s_OLeary_2009(e, e0)
                if detector_asd is None:
                    Sh_f_n_e = Sh_interp(f_n_e)**2
                else:
                    Sh_f_n_e = np.interp(f_n_e, noise_frequency, noise_amplitude)**2
                # Add the block contribution
                inner_sum += (g_n_e * s_n_e_e0 / n_eval**2 / Sh_f_n_e) * dn
            
            n += dn
        
        weight = 0.5 if (i == 0 or i == n_e - 1) else 1.0
        # de/e = (1-e) d(logit(e))
        integral_sum += weight * inner_sum * (1.0 - e)
    
    integral_val = integral_sum * dx
    
    # Prefactor from O'Leary 2009 / Gondan
    # The integral_val is in Hz because Sh is a one-sided PSD in Hz^-1.
    # (GN Mtot)^3 has units of pc^3
    # rho_p0 is dimensionless
    # dL^2 = (48/95) * eta * (GN Mtot)^3 * rho_p0^2 / SNR^2 * integral
    # We need result in Mpc^2
    
    # GN_PC_MSUN * Mtot is in parsecs (G M / c^2)
    # integral_val is in Hz (1/s)
    # To get pc^2 from pc^3 * s^-1, we multiply by s/pc = 1/c
    res = 48/95 * ( eta_val  
                    * (GN_PC_MSUN*Mtot)**3 * rho_p0**2 
                    / SNRLIM**2 
                    * integral_val   # in Hz
                    * (PC_TO_KM / CLIGHT) # inverse velocity to match units
                    / 1e12  ) # to convert PC^2 to MPC^2
    return res


 

# Detector amplitude spectral density tables.
#
# Every file is interpreted as two columns:
#   frequency [Hz], sqrt(S_h) [Hz^(-1/2)].
# ``dLmax_squared`` squares the interpolated ASD to obtain the PSD.
# The default remains aLIGO O4 to preserve the old behavior.  ET-D can be
# selected explicitly with ``set_detector_noise("ET_D")`` or by asking
# ``get_dL2_tabulation(detector="ET_D")``.
DEFAULT_DETECTOR_NAME = "aLIGO_O4"
DETECTOR_NOISE_FILES = {
    "aLIGO_DESIGN": "S_h_aLIGO.csv",
    "aLIGO_O4": "S_h_aLIGO_O4.csv",
    "ET_D": "ET_D_sensitivity_GWFAST_ASD.txt",
}
DETECTOR_ALIASES = {
    "aligo": "aLIGO_O4",
    "aligo_o4": "aLIGO_O4",
    "o4": "aLIGO_O4",
    "aligo_design": "aLIGO_DESIGN",
    "design": "aLIGO_DESIGN",
    "et": "ET_D",
    "et_d": "ET_D",
    "et-d": "ET_D",
    "einstein_telescope_d": "ET_D",
}


def normalize_detector_name(detector: str | None = None) -> str:
    """Return the canonical detector-noise key used by this module."""

    if detector is None:
        return DEFAULT_DETECTOR_NAME
    key = str(detector).strip()
    canonical = DETECTOR_ALIASES.get(key.lower(), key)
    if canonical not in DETECTOR_NOISE_FILES:
        allowed = ", ".join(sorted(DETECTOR_NOISE_FILES))
        raise ValueError(f"unknown detector={detector!r}; allowed detectors: {allowed}")
    return canonical


def detector_noise_path(detector: str | None = None) -> Path:
    """Return the local ASD table path for a detector."""

    name = normalize_detector_name(detector)
    return DETECTOR_INPUT_DIR / DETECTOR_NOISE_FILES[name]


def _load_detector_noise(detector: str | None = None) -> tuple[str, Path, np.ndarray, np.ndarray]:
    """Load and validate a detector ASD table."""

    name = normalize_detector_name(detector)
    path = detector_noise_path(name)
    try:
        frequency, strain_asd = load_detector_asd(path)
    except FileNotFoundError as exc:
        hint = "Install the scientific inputs."
        if name == "ET_D":
            hint = "Install the ET-D amplitude spectral density as described in docs/data.md."
        raise FileNotFoundError(f"Detector sensitivity file not found: {path}. {hint}") from exc
    return name, path, frequency, strain_asd


def _recompile_detector_dependent_numba() -> None:
    """Refresh direct evaluators that capture the active ASD, in dependency order.

    Recompiling a Numba callee does not relink already-compiled callers.
    Population kernels receive both curves as arguments and never capture
    the active detector, including when the caller omitted the detector name.
    """

    for function_name in (
        "_require_active_detector_asd",
        "Sh_interp",
        "dLmax_squared",
        "detector_dL2_redshifted",
        "detector_minus_cosmology_dL_Mpc",
        "zmax_from_detector_reach",
        "detection_volume_and_dLmax_Mpc",
        "precompute_dL2_grid",
        "precompute_dL2_grid_seq",
        "precompute_vdet_cosmo_grid",
    ):
        function = globals().get(function_name)
        if hasattr(function, "recompile"):
            function.recompile()


_detector_recompile_pending = False


def set_detector_noise(detector: str | None = None, *, recompile: bool = True) -> str:
    """Select the detector ASD used by ``Sh_interp`` and direct dL evaluations.

    Args:
        detector (str | None): Detector name/alias.  Supported canonical names
            are ``"aLIGO_O4"``, ``"aLIGO_DESIGN"``, and ``"ET_D"``.
        recompile (bool): Refresh direct Numba callers if the noise samples
            changed. False defers the refresh until the next enabled call.

    Returns:
        str: Canonical detector name now used by ``Sh_interp``.
    """

    global DETECTOR_NAME, Sh_path, Sh_f, Sh_h, _detector_recompile_pending
    name, path, frequency, amplitude = _load_detector_noise(detector)
    DETECTOR_NAME, Sh_path = name, path
    # The CSV may have been replaced in place since the last selection.
    if not (np.array_equal(frequency, Sh_f) and np.array_equal(amplitude, Sh_h)):
        Sh_f, Sh_h = frequency, amplitude
        _detector_recompile_pending = True
    if recompile and _detector_recompile_pending:
        _recompile_detector_dependent_numba()
        _detector_recompile_pending = False
    return DETECTOR_NAME


_DEFAULT_ASD_PATH = detector_noise_path(DEFAULT_DETECTOR_NAME)
_DEFAULT_ASD_MISSING = f"Detector sensitivity file not found: {_DEFAULT_ASD_PATH}. Install the scientific inputs."
try:
    DETECTOR_NAME, Sh_path, Sh_f, Sh_h = _load_detector_noise(DEFAULT_DETECTOR_NAME)
except FileNotFoundError:
    DETECTOR_NAME, Sh_path = DEFAULT_DETECTOR_NAME, _DEFAULT_ASD_PATH
    Sh_f, Sh_h = np.empty(0), np.empty(0)


@njit
def _require_active_detector_asd():
    """Reject direct detector calculations with no loaded ASD."""
    if len(Sh_f) == 0:
        raise FileNotFoundError(_DEFAULT_ASD_MISSING)


@njit(fastmath=True)
def Sh_interp(f):
    """Interpolate detector noise and suppress out-of-band frequencies.

    Within the tabulated band, interpolate
    ``A_h(f) = sqrt(S_h(f)) = (1-t) A_i+t A_{i+1}``, with
    ``t=(f-f_i)/(f_{i+1}-f_i)``. The reach uses the one-sided PSD
    ``S_h=A_h^2`` of Khalaf et al. (arXiv:2609.12052v1), Eq. (S62).
    The interpolation and out-of-band suppression are repository conventions.

    Args:
        f (float): Observed GW frequency in hertz.

    Returns:
        float: Interpolated amplitude spectral density in ``Hz^-1/2``.
    """
    _require_active_detector_asd()
    if f < Sh_f[0]:
        return Sh_h[0] * 1e100
    if f > Sh_f[-1]:
        return Sh_h[-1] * 1e100
    return np.interp(f, Sh_f, Sh_h)

def normalize_r_max_model(model: str | int = R_MAX_MODEL_DEFAULT) -> tuple[str, int]:
    """Return the canonical name and Numba selector for the outer-radius model.

    Args:
        model (str | int): Model name, alias, or integer selector.

    Returns:
        tuple[str, int]: Canonical model name and compiled-kernel selector.
    """
    if isinstance(model, (int, np.integer)):
        if int(model) == R_MAX_MODEL_M_SIGMA:
            return "m_sigma", R_MAX_MODEL_M_SIGMA
        if int(model) == R_MAX_MODEL_POWER_LAW:
            return "power_law", R_MAX_MODEL_POWER_LAW
    normalized = str(model).strip().lower().replace("-", "_")
    if normalized in {"m_sigma", "msigma", "sigma", "1_over_sigma2"}:
        return "m_sigma", R_MAX_MODEL_M_SIGMA
    if normalized in {"power_law", "powerlaw", "a_b", "ab"}:
        return "power_law", R_MAX_MODEL_POWER_LAW
    raise ValueError(
        f"unknown r_max_model={model!r}; use 'm_sigma' or 'power_law'"
    )


def _prepare_r_max_model_parameters(
    model: str | int,
    A: float | None,
    B: float | None,
) -> tuple[str, int, float, float]:
    """Validate an outer-radius choice and produce Numba-compatible values.

    Args:
        model (str | int): Model name, alias, or integer selector.
        A (float | None): Physical-radius power-law slope.
        B (float | None): Physical-radius power-law intercept.

    Returns:
        tuple[str, int, float, float]: Canonical name, selector, slope, and intercept.
    """
    name, selector = normalize_r_max_model(model)
    if selector == R_MAX_MODEL_POWER_LAW:
        if A is None or B is None or not np.isfinite(A) or not np.isfinite(B):
            raise ValueError(
                "r_infl_A and r_infl_B must be finite when "
                "r_max_model='power_law'"
            )
        return name, selector, float(A), float(B)
    return name, selector, 0.0, 0.0


@njit(fastmath=True)
def _r_max_over_rG_SMBH_numba(
    mSMBH,
    model=R_MAX_MODEL_POWER_LAW,
    A=R_INFL_A_DEFAULT,
    B=R_INFL_B_DEFAULT,
):
    """Radius of influence in central-SMBH gravitational radii.

    Write ``r_g=G M_SMBH/c^2``. The power-law result is
    ``r_0/r_g = 10^B (M_SMBH/(10^8 M_sun))^A pc/r_g``.
    For the historical M-sigma model it is ``r_0/r_g=(c/sigma)^2``,
    where ``sigma=200 km/s (M_SMBH/(3.097e8 M_sun))^{1/4.384}``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S69), (S70), (S72).
    The default A,B use Hannah et al. (arXiv:2407.10911v1), Eq. (16),
    with a project shift ``Delta B=log10(2)/(3-1.5)``.

    Args:
        mSMBH (float | np.ndarray): Central SMBH mass in solar masses.
        model (int): ``R_MAX_MODEL_M_SIGMA`` or ``R_MAX_MODEL_POWER_LAW``.
        A (float): Log-log slope of the physical influence radius.
        B (float): Base-10 log of the influence radius in pc at ``1e8 Msun``.

    Returns:
        float | np.ndarray: Radius of influence in central-SMBH gravitational radii.
    """
    if model == R_MAX_MODEL_POWER_LAW:
        r_infl_pc = 10.0**B * (mSMBH / 1.0e8)**A
        return r_infl_pc / (GN_PC_MSUN * mSMBH)
    M_star = 3.097e8
    alpha0 = 4.384
    sigma_star = 200/CLIGHT * (mSMBH/M_star)**(1/alpha0)
    return 1/sigma_star**2

def r_max_over_rG_SMBH(
    mSMBH,
    model: str | int = R_MAX_MODEL_DEFAULT,
    A: float | None = R_INFL_A_DEFAULT,
    B: float | None = R_INFL_B_DEFAULT,
):
    """Evaluate either supported influence-radius prescription in units of r_g.

    Write ``r_g=G M_SMBH/c^2``. The power-law result is
    ``r_0/r_g = 10^B (M_SMBH/(10^8 M_sun))^A pc/r_g``.
    For the historical M-sigma model it is ``r_0/r_g=(c/sigma)^2``,
    where ``sigma=200 km/s (M_SMBH/(3.097e8 M_sun))^{1/4.384}``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S69), (S70), (S72).
    The default A,B use Hannah et al. (arXiv:2407.10911v1), Eq. (16),
    with a project shift ``Delta B=log10(2)/(3-1.5)``.

    This Python-facing helper accepts the same string choices as the public
    rate functions.  The calculation itself is delegated to the compiled
    numeric implementation used inside the Monte Carlo kernels.

    Args:
        mSMBH (float | np.ndarray): Central SMBH mass in solar masses.
        model (str | int): ``"power_law"`` or historical ``"m_sigma"``.
        A (float | None): Slope of the physical influence-radius relation.
        B (float | None): Base-10 intercept in pc at ``1e8 Msun``.

    Returns:
        float | np.ndarray: Influence radius divided by the SMBH gravitational radius.
    """
    _, selector, A_value, B_value = _prepare_r_max_model_parameters(model, A, B)
    return _r_max_over_rG_SMBH_numba(mSMBH, selector, A_value, B_value)


@njit(fastmath=True)
def _r_min_over_rG_SMBH_numba(
    mBH,
    mSMBH,
    r_max_model=R_MAX_MODEL_POWER_LAW,
    r_infl_A=R_INFL_A_DEFAULT,
    r_infl_B=R_INFL_B_DEFAULT,
):
    """Inner BH-distribution radius in central-SMBH gravitational-radius units.

    Return ``r_min/r_g``, where ``r_g=G M_SMBH/c^2`` and
    ``r_min = 6.9e-5 pc (M_SMBH/(4e6 M_sun))^{0.69}
    (r_0/(3 pc))^{0.31} (M_BH/(20 M_sun))^{0.28}``.
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S41), with fiducial
    relaxation factors in Rasskazov & Kocsis (arXiv:1902.03242v2),
    Eq. (29b).

    Both masses are in Msun; the cutoff follows the Rasskazov prescription.

    Args:
        mBH (float | np.ndarray): Stellar-mass BH mass in solar masses.
        mSMBH (float | np.ndarray): Central SMBH mass in solar masses.
        r_max_model (int): Compiled outer-radius model selector.
        r_infl_A (float): Physical influence-radius power-law slope.
        r_infl_B (float): Physical influence-radius power-law intercept.

    Returns:
        float | np.ndarray: Inner BH-distribution radius in central-SMBH gravitational radii.
    """
    return   6.9e-5 * PC_TO_KM/GN_KM_MSUN/mSMBH\
            * (mSMBH/4e6)**0.69 \
            * (_r_max_over_rG_SMBH_numba(
                mSMBH, r_max_model, r_infl_A, r_infl_B
              )*GN_KM_MSUN*mSMBH/3/PC_TO_KM)**0.31\
            * (mBH/20)**0.28 


def r_min_over_rG_SMBH(
    mBH,
    mSMBH,
    r_max_model: str | int = R_MAX_MODEL_DEFAULT,
    r_infl_A: float | None = R_INFL_A_DEFAULT,
    r_infl_B: float | None = R_INFL_B_DEFAULT,
):
    """Return the inner radius consistently with the selected outer model.

    Return ``r_min/r_g``, where ``r_g=G M_SMBH/c^2`` and
    ``r_min = 6.9e-5 pc (M_SMBH/(4e6 M_sun))^{0.69}
    (r_0/(3 pc))^{0.31} (M_BH/(20 M_sun))^{0.28}``.
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S41), with fiducial
    relaxation factors in Rasskazov & Kocsis (arXiv:1902.03242v2),
    Eq. (29b).

    Args:
        mBH (float | np.ndarray): Stellar-mass BH mass in solar masses.
        mSMBH (float | np.ndarray): Central SMBH mass in solar masses.
        r_max_model (str | int): ``"power_law"`` or historical ``"m_sigma"``.
        r_infl_A (float | None): Physical influence-radius power-law slope.
        r_infl_B (float | None): Physical influence-radius power-law intercept.

    Returns:
        float | np.ndarray: Inner radius in central-SMBH gravitational radii.
    """
    _, selector, A_value, B_value = _prepare_r_max_model_parameters(
        r_max_model, r_infl_A, r_infl_B
    )
    return _r_min_over_rG_SMBH_numba(
        mBH, mSMBH, selector, A_value, B_value
    )

@njit(cache=not __package__)
def _bh_perturber_density(radii, hosts, masses, mass_weights, p0, mass_max,
                         radius_model, A, B, population, age_gyr, k):
    """Integrate the initial-mass cusp over perturbers at each host/radius.

    With ``u=r/r_g``, the quadrature estimates
    ``n_BH(u) = r_g^{-3} integral dm B(m) C_r(m) u^{-a(m)}
    1_{u_min(m)<=u<=u_0}``, where ``a(m)=3/2+p0 m/M_max``.
    Here ``C_r^{-1}=4 pi integral_{u_min(m)}^{u_0} u^{2-a(m)} du``
    and ``B(m)=2 k M_SMBH F(m) zeta(m)`` for migration or ``N_BH F(m)``
    for a fixed abundance. This mass integral uses the one-body cusp of
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S41)--(S45), for the
    third-body estimate Eq. (S66), and Rasskazov & Kocsis
    (arXiv:1902.03242v2), Eqs. (5), (7), and (18)--(23).
    """
    density = np.zeros(radii.size)
    for i in range(radii.size):
        rg_pc = GN_PC_MSUN * hosts[i]
        outer = _r_max_over_rG_SMBH_numba(hosts[i], radius_model, A, B)
        for j in range(masses.size):
            inner = _r_min_over_rG_SMBH_numba(masses[j], hosts[i], radius_model, A, B)
            if outer <= inner or radii[i] < inner or radii[i] > outer:
                continue
            alpha = 1.5 + p0 * masses[j] / mass_max
            abundance = 2.0e4 * hosts[i] / 4.3e6
            if population == 1:
                abundance = 2 * k * hosts[i] * migration_zeta(
                    masses[j], hosts[i], outer * rg_pc, age_gyr)
            density[i] += (mass_weights[j] * abundance
                           * radial_normalization(alpha, inner, outer)
                           * radii[i]**(-alpha) / rg_pc**3)
    return density


def bh_perturber_number_density(
    r_over_rG, MSMBH, *, MBH_MIN=5., MBH_MAX=100., beta=1.,
    p0=MASS_SEGREGATION_P0_DEFAULT, n_mass=129,
    r_max_model=R_MAX_MODEL_DEFAULT,
    r_infl_A=R_INFL_A_DEFAULT, r_infl_B=R_INFL_B_DEFAULT,
    population_model="rasskazov", population_age_gyr=12., population_k=.00286,
):
    """Local stellar-BH number density in pc^-3 for third-body diagnostics.

    With ``u=r/r_g``, the quadrature estimates
    ``n_BH(u) = r_g^{-3} integral dm B(m) C_r(m) u^{-a(m)}
    1_{u_min(m)<=u<=u_0}``, where ``a(m)=3/2+p0 m/M_max``.
    Here ``C_r^{-1}=4 pi integral_{u_min(m)}^{u_0} u^{2-a(m)} du``
    and ``B(m)=2 k M_SMBH F(m) zeta(m)`` for migration or ``N_BH F(m)``
    for a fixed abundance. This mass integral uses the one-body cusp of
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S41)--(S45), for the
    third-body estimate Eq. (S66), and Rasskazov & Kocsis
    (arXiv:1902.03242v2), Eqs. (5), (7), and (18)--(23).

    Broadcast ``r_over_rG`` (radius in host gravitational radii) and ``MSMBH``
    (solar masses). Integrate the same initial-mass PDF, radial cutoffs and
    normalized segregated cusp as the capture calculation, using ``n_mass``
    logarithmically spaced trapezoid nodes between MBH_MIN and MBH_MAX.
    The Rasskazov abundance is 2*k*MSMBH*F_initial(m)*zeta(m,MSMBH,r0,T).
    Only the initial-PDF quadrature weights are normalized; F_initial*zeta
    is never renormalized. ``fixed`` retains the historical abundance for
    reference comparisons. T is in Gyr and k in inverse solar masses.

    There is no velocity normalization, pair-counting factor or xi in this
    one-body density. Cloud mass loss of the surrounding perturbers is not
    evolved; their spatial cusp remains indexed by initial BH mass, as in
    the capture model. This helper does not specify an encounter cross section.
    """
    population = prepare_population(population_model, population_age_gyr, population_k)
    _, selector, A, B = _prepare_r_max_model_parameters(r_max_model, r_infl_A, r_infl_B)
    radii, hosts = np.broadcast_arrays(np.asarray(r_over_rG, dtype=float),
                                      np.asarray(MSMBH, dtype=float))
    if (not np.all(np.isfinite(radii) & (radii > 0))
            or not np.all(np.isfinite(hosts) & (hosts > 0))):
        raise ValueError("Require finite positive radii and host masses")
    if (not np.all(np.isfinite([MBH_MIN, MBH_MAX, beta, p0]))
            or not 0 < MBH_MIN < MBH_MAX or p0 < 0):
        raise ValueError("Require 0 < MBH_MIN < MBH_MAX, finite beta and p0 >= 0")
    if not isinstance(n_mass, (int, np.integer)) or n_mass < 2:
        raise ValueError("n_mass must be an integer >= 2")
    masses = np.geomspace(MBH_MIN, MBH_MAX, n_mass)
    dm = np.diff(masses)
    weights = np.r_[dm[0], dm[:-1] + dm[1:], dm[-1]] / 2
    weights *= np.array([bh_mass_pdf(m, beta, MBH_MIN, MBH_MAX) for m in masses])
    weights /= weights.sum()
    result = _bh_perturber_density(
        radii.ravel(), hosts.ravel(), masses, weights, p0, MBH_MAX,
        selector, A, B, population, population_age_gyr, population_k,
    ).reshape(radii.shape)
    return float(result) if result.ndim == 0 else result


@njit(fastmath=True)
def eta(q):
    """Symmetric mass ratio

    Definition ``eta = M1 M2/(M1+M2)^2 = q/(1+q)^2``.
    Khalaf et al. (arXiv:2609.12052v1), Sec. III.3 after Eq. (S62).

    Args:
        q (float | np.ndarray): Binary mass ratio ``M2/M1``.

    Returns:
        float | np.ndarray: Symmetric binary mass ratio.
    """
    return q/(1+q)**2
@njit(fastmath=True)
def c_eta(q):
    """Function of the symmetric mass ratio

    Define ``c_eta=(340 pi/3) eta``, so
    ``w_max,GW/c=2^{-7/4} rho_p^{-7/4} sqrt(c_eta)``.
    This inverts the focusing-limit pericenter bound in O'Leary et al.
    (arXiv:0807.2638v2), Eqs. (17) and (18).

    Args:
        q (float | np.ndarray): Binary mass ratio ``M2/M1``.

    Returns:
        float | np.ndarray: Mass-ratio coefficient entering the GW capture cross section.
    """
    return 340 * np.pi/ 3 * eta(q)

@njit(fastmath=True)
def interp_positive_loglog(x, x_grid, y_grid):
    """Log-log interpolation for strictly positive tabulated quantities.

    For a bracket ``x_i<=x<=x_{i+1}``, return
    ``exp[(1-t) log(y_i)+t log(y_{i+1})]``,
    ``t=log(x/x_i)/log(x_{i+1}/x_i)``. Use endpoint values outside
    the grid and floor ``y_i`` at ``10^{-300}``. This is the repository
    interpolation rule for the reach from O'Leary et al.
    (arXiv:0807.2638v2), Eq. (55).

    Args:
        x (float | np.ndarray): Evaluation or integration coordinate.
        x_grid (Any): Tabulated independent-coordinate values.
        y_grid (Any): Tabulated dependent-coordinate values.

    Returns:
        float | np.ndarray: Positive log-log interpolation evaluated at the target coordinate.
    """
    if x <= x_grid[0]:
        return max(y_grid[0], 1e-300)
    if x >= x_grid[-1]:
        return max(y_grid[-1], 1e-300)

    idx = np.searchsorted(x_grid, x) - 1
    x0 = x_grid[idx]
    x1 = x_grid[idx + 1]
    frac = (np.log(x) - np.log(x0)) / (np.log(x1) - np.log(x0))
    log_y0 = np.log(max(y_grid[idx], 1e-300))
    log_y1 = np.log(max(y_grid[idx + 1], 1e-300))
    return np.exp(log_y0 + frac * (log_y1 - log_y0))

@njit(fastmath=True)
def interpolate_equal_mass_dL2(Mtot, q, rho_p0, m_grid, r_grid, d_grid):
    """Interpolate a q=1 dL^2 table and apply the exact Tobs=0 eta scaling.

    ``D^2(Mtot,q,rho)=4 eta(q) exp[L(Mtot,rho)]``.
    Here ``L`` interpolates the equal-mass ``log(D^2)``, linearly in Mtot
    and log(rho). At fixed Mtot, e0, and Tobs=0, the SNR integral is
    independent of q and ``D^2 proportional to eta``. Gondan et al.
    (arXiv:1711.09989v2), Eq. (C5), and Khalaf et al.
    (arXiv:2609.12052v1), Eq. (S62).

    Args:
        Mtot (float): Binary total mass in solar masses.
        q (float | np.ndarray): Binary mass ratio ``M2/M1``.
        rho_p0 (float): Initial dimensionless pericenter.
        m_grid (Any): Tabulated total-mass grid.
        r_grid (Any): Tabulated dimensionless pericenter grid.
        d_grid (Any): Tabulated squared detector-distance values.

    Returns:
        float: Mass-ratio-rescaled squared detector-distance reach.
    """
    if Mtot < m_grid[0] or Mtot > m_grid[-1]:
        return -1.0

    idx = np.searchsorted(m_grid, Mtot) - 1
    idx = max(0, min(idx, len(m_grid) - 2))
    frac = (Mtot - m_grid[idx]) / (m_grid[idx + 1] - m_grid[idx])

    dL2_lo = interp_positive_loglog(rho_p0, r_grid, d_grid[idx, :])
    dL2_hi = interp_positive_loglog(rho_p0, r_grid, d_grid[idx + 1, :])
    log_dL2 = np.log(dL2_lo) + frac * (np.log(dL2_hi) - np.log(dL2_lo))
    return np.exp(log_dL2) * (eta(q) / 0.25)


@njit(fastmath=True)
def cosmology_E(z):
    """Dimensionless expansion factor for the adopted flat LambdaCDM cosmology.

    ``E(z)=H(z)/H0=sqrt(Omega_m (1+z)^3+Omega_Lambda)``,
    with ``Omega_m=0.315`` and ``Omega_Lambda=1-Omega_m``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S60) and (S61).
    """

    return np.sqrt(COSMOLOGY_OMEGA_M * (1.0 + z)**3 + COSMOLOGY_OMEGA_LAMBDA)


@njit(fastmath=True)
def luminosity_distance_lcdm_Mpc(z):
    """Luminosity distance in Mpc for the flat-LambdaCDM cosmology.

    ``d_L(z)=(1+z)(c/H0) integral_0^z dz'/E(z')``.
    Convert with ``c`` in km/s and ``H0=67.5 km/s/Mpc``.
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S61).
    """

    if z <= 0.0:
        return 0.0
    n_steps = COSMOLOGY_INTEGRATION_STEPS
    dz = z / n_steps
    integral = 0.0
    for i in range(n_steps + 1):
        zp = i * dz
        weight = 0.5 if (i == 0 or i == n_steps) else 1.0
        integral += weight / cosmology_E(zp)
    return (1.0 + z) * CLIGHT / COSMOLOGY_H0_KM_S_MPC * integral * dz


@njit(fastmath=True)
def comoving_volume_shell_lcdm_Mpc3(z):
    """Full-sky comoving volume element dVc/dz in Mpc^3.

    ``dV_C/dz = 4 pi (c/H0) d_L(z)^2/[(1+z)^2 E(z)]``.
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S60), in physical units.
    The ``4 pi`` covers the full sky.
    """

    dL = luminosity_distance_lcdm_Mpc(z)
    return (
        4.0 * np.pi * CLIGHT / COSMOLOGY_H0_KM_S_MPC
        * dL**2
        / ((1.0 + z)**2 * cosmology_E(z))
    )


@njit(fastmath=False)
def _detector_table_covers_mass(mass, grid):
    """Allow roundoff when reconstructing a detector-frame mass at a grid edge."""
    tolerance = 8.0 * np.finfo(np.float64).eps * max(1.0, abs(mass))
    return len(grid) > 0 and grid[0] - tolerance <= mass <= grid[-1] + tolerance


@njit(fastmath=False)
def detector_dL2_redshifted(
    M1,
    M2,
    q,
    rho_p0,
    e0,
    Tobs,
    z,
    m_grid,
    r_grid,
    d_grid,
    detector_asd=None,
):
    """Redshifted reach, using a caller-supplied table for the same e0.

    ``D_z^2(M1,M2,rho)=D_0^2((1+z)M1,(1+z)M2,rho)`` for
    detector-frame time conventions. This implements both ``Mtot_z^3``
    in the amplitude squared and ``Mtot_z^{-1}`` in harmonic frequencies.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S62) and (S64), with the
    harmonic weights of Gondan et al. (arXiv:1711.09989v2), Eq. (C5).

    Raw numerical tuples carry no provenance. Obtain matching tables with
    get_dL2_tabulation(e0=e0), or independently validate their eccentricity.
    Pass the matching detector_asd for direct fallback outside the table.
    """

    if len(m_grid) > 0:
        if not np.isfinite(e0) or not 0.0 < e0 < 1.0:
            raise ValueError("detector tables require finite 0 < e0 < 1")
        if Tobs != 0.0:
            raise ValueError("detector tables require Tobs=0; use direct evaluation")
    redshift_factor = 1.0 + z
    Mtot_z = redshift_factor * (M1 + M2)
    # Reconstructing Mtot from M1=Mtot/(1+q), M2=q*M1 can move an exact
    # grid endpoint by one ulp. Keep roundoff at the endpoint on the table;
    # genuine out-of-range masses still use direct detector integration.
    if _detector_table_covers_mass(Mtot_z, m_grid):
        table_mass = min(max(Mtot_z, m_grid[0]), m_grid[-1])
        return interpolate_equal_mass_dL2(table_mass, q, rho_p0, m_grid, r_grid, d_grid)
    return dLmax_squared(
        redshift_factor * M1,
        redshift_factor * M2,
        rho_p0,
        e0,
        Tobs=Tobs,
        detector_asd=detector_asd,
    )


@njit(fastmath=True)
def detector_minus_cosmology_dL_Mpc(
    M1,
    M2,
    q,
    rho_p0,
    e0,
    Tobs,
    z,
    m_grid,
    r_grid,
    d_grid,
    detector_asd=None,
):
    """Difference dL_detector((1+z) masses) - dL_cosmology(z).

    ``Delta D(z)=sqrt(max(D_z^2,0))-d_L(z)`` in Mpc. This is the
    root function for the horizon prescription in Khalaf et al.
    (arXiv:2609.12052v1), Eqs. (S61), (S62), and text following (S62).
    """

    dL2_detector = detector_dL2_redshifted(
        M1, M2, q, rho_p0, e0, Tobs, z, m_grid, r_grid, d_grid, detector_asd
    )
    if dL2_detector <= 0.0:
        detector_dL = 0.0
    else:
        detector_dL = np.sqrt(dL2_detector)
    return detector_dL - luminosity_distance_lcdm_Mpc(z)


@njit(fastmath=True)
def zmax_from_detector_reach(
    M1,
    M2,
    q,
    rho_p0,
    e0,
    Tobs,
    m_grid,
    r_grid,
    d_grid,
    detector_asd=None,
):
    """Solve dL_detector((1+z) masses) = dL_cosmology(z).

    Bisect ``D_z(M1,M2,rho)=d_L(z)`` on an expanding positive-z
    bracket, with the configured upper cap. Khalaf et al.
    (arXiv:2609.12052v1), Eqs. (S61), (S62), and text following (S62).
    For a table-only secondary detector, -1 flags missing coverage so
    the rate kernel can report the error outside its parallel loop.
    """

    table_only = detector_asd is not None and len(detector_asd[0]) == 0
    if table_only and not _detector_table_covers_mass(M1 + M2, m_grid):
        return -1.0
    f0 = detector_minus_cosmology_dL_Mpc(
        M1, M2, q, rho_p0, e0, Tobs, 0.0, m_grid, r_grid, d_grid, detector_asd
    )
    if f0 <= 0.0:
        return 0.0

    z_hi = 1e-4
    while True:
        # All bisection points lie between zero and this upper bracket.
        if table_only and not _detector_table_covers_mass((1.0 + z_hi) * (M1 + M2), m_grid):
            return -1.0
        f_hi = detector_minus_cosmology_dL_Mpc(
            M1, M2, q, rho_p0, e0, Tobs, z_hi, m_grid, r_grid, d_grid, detector_asd
        )
        if f_hi <= 0.0:
            break
        if z_hi >= COSMOLOGY_ZMAX_CAP:
            return COSMOLOGY_ZMAX_CAP
        z_hi = min(2.0 * z_hi, COSMOLOGY_ZMAX_CAP)

    z_lo = 0.0
    for _ in range(48):
        z_mid = 0.5 * (z_lo + z_hi)
        f_mid = detector_minus_cosmology_dL_Mpc(
            M1, M2, q, rho_p0, e0, Tobs, z_mid, m_grid, r_grid, d_grid, detector_asd
        )
        if f_mid > 0.0:
            z_lo = z_mid
        else:
            z_hi = z_mid
    return 0.5 * (z_lo + z_hi)


@njit(fastmath=True)
def time_dilated_comoving_volume_lcdm_Mpc3(zmax):
    """Integral int_0^zmax dz (dVc/dz)/(1+z).

    ``V_eff(z_max)=integral_0^{z_max} dz [dV_C(z)/dz]/(1+z)``, in Mpc^3.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S59)--(S61), for a
    redshift-independent source rate density. The factor ``1/(1+z)``
    converts source time to observer time.
    """

    if zmax <= 0.0:
        return 0.0
    n_steps = COSMOLOGY_INTEGRATION_STEPS
    dz = zmax / n_steps
    inv_E = np.zeros(n_steps + 1)
    comoving_integral = np.zeros(n_steps + 1)
    for i in range(n_steps + 1):
        z = i * dz
        inv_E[i] = 1.0 / cosmology_E(z)
        if i > 0:
            comoving_integral[i] = (
                comoving_integral[i - 1] + 0.5 * (inv_E[i - 1] + inv_E[i]) * dz
            )

    integral = 0.0
    for i in range(n_steps + 1):
        z = i * dz
        weight = 0.5 if (i == 0 or i == n_steps) else 1.0
        d_comoving = CLIGHT / COSMOLOGY_H0_KM_S_MPC * comoving_integral[i]
        dvc_dz = (
            4.0 * np.pi * CLIGHT / COSMOLOGY_H0_KM_S_MPC
            * d_comoving**2
            * inv_E[i]
        )
        integral += weight * dvc_dz / (1.0 + z)
    return integral * dz


@njit(fastmath=True)
def detection_volume_and_dLmax_Mpc(
    M1,
    M2,
    q,
    rho_p0,
    e0,
    Tobs,
    cosmological_volume,
    m_grid,
    r_grid,
    d_grid,
    detector_asd=None,
):
    """Return detector volume and its boundary luminosity distance.

    In the cosmological model return ``(V_eff,d_L(z_max))``, where
    ``V_eff=integral_0^{z_max} (dV_C/dz) dz/(1+z)``. In the Euclidean
    model return ``(4 pi D_0^3/3,D_0)`` with ``D_0=D_max(z=0)``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S59)--(S62), and
    Gondan et al. (arXiv:1711.09989v2), Eq. (C4), respectively.
    A table-only secondary detector returns (-1, -1) outside its coverage.
    """

    if cosmological_volume:
        zmax = zmax_from_detector_reach(
            M1, M2, q, rho_p0, e0, Tobs, m_grid, r_grid, d_grid, detector_asd
        )
        if zmax < 0.0:
            return -1.0, -1.0
        return (
            time_dilated_comoving_volume_lcdm_Mpc3(zmax),
            luminosity_distance_lcdm_Mpc(zmax),
        )

    if (detector_asd is not None and len(detector_asd[0]) == 0
            and not _detector_table_covers_mass(M1 + M2, m_grid)):
        return -1.0, -1.0
    dL2_interp = detector_dL2_redshifted(
        M1, M2, q, rho_p0, e0, Tobs, 0.0, m_grid, r_grid, d_grid, detector_asd
    )
    if dL2_interp <= 0.0:
        return 0.0, 0.0
    return (4.0 * np.pi / 3.0) * dL2_interp**1.5, np.sqrt(dL2_interp)


@njit(fastmath=True)
def interp_vdet_cosmo_table(Mtot, q, rho_p0, m_grid, q_grid, r_grid, v_grid, dl_grid):
    """Interpolate detector volume using the symmetric mass-ratio coordinate.

    Set ``q_d=min(q,1/q)``. The repository interpolation rule returns
    ``exp[sum_{i,j,k} t_i t_j t_k log(max(X_{ijk},10^{-300}))]`` for both
    ``X=V_eff`` and ``X=d_L(z_max)``, with trilinear weights in
    ``(Mtot,log(q_d),log(rho_p0))``. The volume and distance are from
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S59)--(S62).
    """

    if q <= 0.0:
        return -1.0, -1.0
    # Cloud evolution can make the original primary lighter than its companion.
    # Detector reach depends on eta and is invariant under q -> 1/q, while the
    # capture dynamics retain their original ordered q elsewhere in the kernel.
    q_detector = q if q <= 1.0 else 1.0 / q

    if (
        len(m_grid) == 0
        or Mtot < m_grid[0]
        or Mtot > m_grid[-1]
        or q_detector < q_grid[0]
        or q_detector > q_grid[-1]
    ):
        return -1.0, -1.0

    im = np.searchsorted(m_grid, Mtot) - 1
    im = max(0, min(im, len(m_grid) - 2))
    fm = (Mtot - m_grid[im]) / (m_grid[im + 1] - m_grid[im])

    iq = np.searchsorted(q_grid, q_detector) - 1
    iq = max(0, min(iq, len(q_grid) - 2))
    fq = (np.log(q_detector) - np.log(q_grid[iq])) / (np.log(q_grid[iq + 1]) - np.log(q_grid[iq]))

    ir = np.searchsorted(r_grid, rho_p0) - 1
    ir = max(0, min(ir, len(r_grid) - 2))
    fr = (np.log(rho_p0) - np.log(r_grid[ir])) / (np.log(r_grid[ir + 1]) - np.log(r_grid[ir]))

    log_v = 0.0
    log_dl = 0.0
    for dm in range(2):
        wm = (1.0 - fm) if dm == 0 else fm
        for dq in range(2):
            wq = (1.0 - fq) if dq == 0 else fq
            for dr in range(2):
                wr = (1.0 - fr) if dr == 0 else fr
                weight = wm * wq * wr
                log_v += weight * np.log(max(v_grid[im + dm, iq + dq, ir + dr], 1e-300))
                log_dl += weight * np.log(max(dl_grid[im + dm, iq + dq, ir + dr], 1e-300))
    return np.exp(log_v), np.exp(log_dl)


@njit(parallel=True, fastmath=True)
def precompute_vdet_cosmo_grid(Mtot_source_grid, q_grid, rho_grid, e0, Tobs, m_z_grid, r_z_grid, d_z_grid):
    """Precompute Vdet_cosmo(Mtot_source, q, rho_p0) using a redshifted dL2 table.

    At each source-frame grid point store ``D=d_L(z_max)`` in Mpc and
    ``V_eff = integral_0^{z_max} (dV_C/dz) dz/(1+z)`` in Mpc^3.
    The redshift solves ``D_max((1+z_max)Mtot,q,rho)=d_L(z_max)``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S59)--(S62), with the
    harmonic weights of Gondan et al. (arXiv:1711.09989v2), Eq. (C5).
    """

    # The horizon solver can leave the supplied distance grid at nonzero z.
    # Report a missing ASD before starting parallel workers.
    _require_active_detector_asd()
    nm = len(Mtot_source_grid)
    nq = len(q_grid)
    nr = len(rho_grid)
    v_grid = np.zeros((nm, nq, nr))
    dl_grid = np.zeros((nm, nq, nr))
    total = nm * nq * nr
    for flat in prange(total):
        ir = flat % nr
        iq = (flat // nr) % nq
        im = flat // (nr * nq)
        Mtot_source = Mtot_source_grid[im]
        q = q_grid[iq]
        M1 = Mtot_source / (1.0 + q)
        M2 = M1 * q
        volume, dL_max = detection_volume_and_dLmax_Mpc(
            M1, M2, q, rho_grid[ir], e0, Tobs, True, m_z_grid, r_z_grid, d_z_grid
        )
        v_grid[im, iq, ir] = volume
        dl_grid[im, iq, ir] = dL_max
    return v_grid, dl_grid


@njit(parallel=True, fastmath=True)
def precompute_dL2_grid(M1, M2, e0, rho_grid, Tobs=0.0, detector_asd=None):
    """Evaluate squared luminosity-distance reach over a grid in parallel.

    ``D_j^2=D_max^2(M1,M2,rho_grid[j];z=0,e0,Tobs)``, in Mpc^2.
    O'Leary et al. (arXiv:0807.2638v2), Eq. (55), and Gondan et al.
    (arXiv:1711.09989v2), Eq. (C5). The optional observing window
    uses the Peters time integral from O'Leary et al., Eq. (24).

    Args:
        M1 (float): Primary BH mass in solar masses.
        M2 (float): Secondary BH mass in solar masses.
        e0 (float): Initial orbital eccentricity.
        rho_grid (np.ndarray): Dimensionless pericenter grid.
        Tobs (float): Observation time in years.

    Returns:
        np.ndarray: Squared detector-distance reach on ``rho_grid``.
    """
    if detector_asd is None:
        _require_active_detector_asd()
    elif len(detector_asd[0]) == 0:
        raise ValueError("Specify the secondary detector for out-of-table reach")
    n_grid = len(rho_grid)
    dL2_grid = np.zeros(n_grid)
    for j in prange(n_grid):
        dL2_grid[j] = dLmax_squared(
            M1, M2, rho_grid[j], e0, Tobs=Tobs, detector_asd=detector_asd
        )
    return dL2_grid

_DL2_CACHE = {}
_VDET_COSMO_CACHE = {}


def dL2_tabulation_path(
    Tobs=0.0,
    detector: str | None = None,
    Mtot_min: float = DL2_MTOT_MIN_DEFAULT,
    Mtot_max: float = DL2_MTOT_MAX_DEFAULT,
    *,
    e0: float = DETECTOR_TABLE_E0,
) -> Path:
    """Return the detector/eccentricity-specific dL2 cache path.

    The default e0=.99 preserves the historical filename exactly.
    """

    eccentricity_suffix = _detector_eccentricity_suffix(e0)
    detector_name = normalize_detector_name(detector)
    detector_suffix = "" if detector_name == DEFAULT_DETECTOR_NAME else f"_{detector_name}"
    tobs_suffix = f"_Tobs_{Tobs}" if Tobs > 0 else ""
    default_mass_range = (
        np.isclose(Mtot_min, DL2_MTOT_MIN_DEFAULT)
        and np.isclose(Mtot_max, DL2_MTOT_MAX_DEFAULT)
    )
    mass_suffix = "" if default_mass_range else f"_Mtot_{Mtot_min:g}_{Mtot_max:g}"
    return DETECTOR_INPUT_DIR / f"dL2_tabulation{detector_suffix}{tobs_suffix}{mass_suffix}{eccentricity_suffix}.npz"


def _stored_detector_name(data: Any) -> str | None:
    """Read detector metadata from a dL2 npz file, if present."""

    if "detector_name" not in data.files:
        return None
    value = data["detector_name"]
    if value.shape == ():
        return str(value.item())
    return str(value)


def validate_detector_table_parameters(e0=DETECTOR_TABLE_E0, Tobs=0.0):
    """Reject parameters absent from the equal-mass detector table model.

    At fixed e0 and Tobs=0 the equal-mass squared distance scales with eta.
    Finite windows depend on eta through the start eccentricity and cannot
    use that rescaling.
    """
    if not np.isfinite(e0) or not 0.0 < e0 < 1.0:
        raise ValueError("detector tables require finite 0 < e0 < 1")
    if Tobs != 0.0:
        raise ValueError(
            "detector tables require Tobs=0; use direct evaluation"
        )


def _detector_eccentricity_suffix(e0):
    """Keep default paths unchanged; encode other floating-point e0 exactly."""
    validate_detector_table_parameters(e0=e0)
    return "" if e0 == DETECTOR_TABLE_E0 else f"_e0_{float(e0)!r}"


def _detector_eccentricity_cache_key(base_key, e0):
    """Preserve existing default keys while isolating every nondefault e0."""
    return base_key if e0 == DETECTOR_TABLE_E0 else (*base_key, float(e0))


def _detector_table_provenance(e0=DETECTOR_TABLE_E0):
    """Numerical/physical model and exact ASD used to build a detector table."""
    validate_detector_table_parameters(e0=e0)
    return {
        "detector_model_version": DETECTOR_MODEL_VERSION,
        "detector_e0": float(e0),
        "detector_eccentricity_nodes": DETECTOR_ECCENTRICITY_NODES,
        "detector_noise_sha256": hashlib.sha256(Path(Sh_path).read_bytes()).hexdigest(),
        "dl2_table_version": DL2_TABLE_VERSION,
    }


def _detector_table_provenance_matches(data, e0=DETECTOR_TABLE_E0):
    r"""Check cached detector model, noise-file hash, quadrature, version, and e0."""
    expected = _detector_table_provenance(e0=e0)
    return (
        all(key in data.files and data[key].shape == () and data[key].item() == value
            for key, value in expected.items())
        and "Tobs" in data.files and float(data["Tobs"]) == 0.0
    )


def generate_dL2_tabulation(
    n_M:int = 32,
    n_rho:int = 32,
    save_path=None,
    Tobs=0.0,
    detector: str | None = None,
    Mtot_min: float = DL2_MTOT_MIN_DEFAULT,
    Mtot_max: float = DL2_MTOT_MAX_DEFAULT,
    *,
    e0: float = DETECTOR_TABLE_E0,
    backend: str = "direct",
):
    """Generate a 2D grid of dL2(Mtot, rho_p0) for q=1 (eta=0.25).

    Each row stores ``D^2[i,j]=D_max^2(M_i/2,M_i/2,rho_j;z=0,e0,Tobs=0)``
    in Mpc^2. The reach uses O'Leary et al. (arXiv:0807.2638v2),
    Eq. (55), and Gondan et al. (arXiv:1711.09989v2), Eq. (C5).
    The mass arguments are in the detector frame.

    Args:
        n_M (int): Number of total-mass grid points.
        n_rho (int): Number of continuum-pericenter grid points.
        save_path (Any | None): Optional output path for the generated table.
        Tobs (float): Observation time in years.
        detector (str | None): Detector ASD used for the distance reach.
        Mtot_min (float): Minimum tabulated redshifted total mass in solar masses.
        Mtot_max (float): Maximum tabulated redshifted total mass in solar masses.
        e0 (float): Initial eccentricity shared by every table entry.
        backend (str): "direct" integrates each mass independently. "scipy"
            reuses the full-inspiral harmonic weights across masses.

    Returns:
        None: The function returns no value.
    """
    validate_detector_table_parameters(e0=e0, Tobs=Tobs)
    if backend not in ("direct", "scipy"):
        raise ValueError("distance table backend must be 'direct' or 'scipy'")
    detector_name = set_detector_noise(detector)
    if save_path is None:
        save_path = dL2_tabulation_path(
            Tobs=Tobs,
            detector=detector_name,
            Mtot_min=Mtot_min,
            Mtot_max=Mtot_max,
            e0=e0,
        )
    
    # ET spans several decades in redshifted mass. A geometric grid avoids the
    # 8--40 Msun hole produced by the historical stretched-linear grid when
    # Mtot_max is several thousand solar masses.
    if Mtot_max / Mtot_min >= 100.0:
        Mtot_grid = np.geomspace(Mtot_min, Mtot_max, n_M)
    else:
        mass_coord = np.linspace(0.0, 1.0, n_M)
        Mtot_grid = Mtot_min + (Mtot_max - Mtot_min) * mass_coord**1.4
    rho_grid = np.geomspace(8.0, 1e5, n_rho)
    
    nm = len(Mtot_grid)
    nr = len(rho_grid)
    print(
        f"Generating dL2(Mtot, rho) tabulation grid {nm}x{nr} "
        f"(detector={detector_name}, backend={backend}, normalized to q=1, e0={e0}, Tobs={Tobs}yr)..."
    )
    builder_info = {}
    if backend == "scipy":
        if __package__:
            from . import detector_tables_scipy as builder
        else:
            import detector_tables_scipy as builder
        dL2_grid = builder.build_dL2_grid(
            Mtot_grid, rho_grid, e0=e0, n_e=DETECTOR_ECCENTRICITY_NODES,
            asd_frequency=Sh_f, asd_amplitude=Sh_h)
        builder_info = builder.backend_provenance()
    else:
        dL2_grid = np.empty((nm, nr))
        for i, mass in enumerate(Mtot_grid):
            dL2_grid[i, :] = precompute_dL2_grid(mass/2, mass/2, e0, rho_grid, Tobs=Tobs)
    if not np.all(np.isfinite(dL2_grid)) or np.any(dL2_grid < 0):
        raise FloatingPointError("invalid squared distance in detector table")

    np.savez(
        save_path,
        table_version=DL2_TABLE_VERSION,
        detector_name=np.array(detector_name),
        detector_noise_file=np.array(str(Sh_path.name)),
        **_detector_table_provenance(e0=e0),
        **builder_info,
        Tobs=Tobs,
        Mtot_min=Mtot_min,
        Mtot_max=Mtot_max,
        Mtot_grid=Mtot_grid,
        rho_grid=rho_grid,
        dL2_grid=dL2_grid,
    )
    cache_key = _detector_eccentricity_cache_key(
        (detector_name, float(Tobs), float(Mtot_min), float(Mtot_max)), e0)
    _DL2_CACHE.pop(cache_key, None)
    print(f"Successfully saved dL2 tabulation to {save_path}")

def get_dL2_tabulation(
    Tobs=0.0,
    detector: str | None = None,
    Mtot_min: float = DL2_MTOT_MIN_DEFAULT,
    Mtot_max: float = DL2_MTOT_MAX_DEFAULT,
    *,
    e0: float = DETECTOR_TABLE_E0,
    allow_generate: bool = True,
):
    """Load, cache, or regenerate the detector-distance interpolation table.

    Each row stores ``D^2[i,j]=D_max^2(M_i/2,M_i/2,rho_j;z=0,e0,Tobs=0)``
    in Mpc^2. The reach uses O'Leary et al. (arXiv:0807.2638v2),
    Eq. (55), and Gondan et al. (arXiv:1711.09989v2), Eq. (C5).
    The mass arguments are in the detector frame.

    Args:
        Tobs (float): Observation time in years used to select the cache.
        detector (str | None): Detector ASD used for the distance reach.
        Mtot_min (float): Minimum tabulated redshifted total mass in solar masses.
        Mtot_max (float): Maximum tabulated redshifted total mass in solar masses.
        e0 (float): Initial eccentricity required in the table provenance.
        allow_generate (bool): If false, fail on missing or stale tables instead
            of starting an expensive table calculation.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Total-mass grid, pericenter
        grid, and squared-distance table.
    """
    global _DL2_CACHE
    validate_detector_table_parameters(e0=e0, Tobs=Tobs)
    detector_name = normalize_detector_name(detector)
    cache_key = _detector_eccentricity_cache_key(
        (detector_name, float(Tobs), float(Mtot_min), float(Mtot_max)), e0)
    if cache_key not in _DL2_CACHE:
        set_detector_noise(detector_name)
        path = dL2_tabulation_path(
            Tobs=Tobs,
            detector=detector_name,
            Mtot_min=Mtot_min,
            Mtot_max=Mtot_max,
            e0=e0,
        )
        if not path.exists():
            if not allow_generate:
                raise FileNotFoundError(f"Detector table missing: {path}; install matching inputs or generate it explicitly")
            generate_dL2_tabulation(
                Tobs=Tobs,
                save_path=path,
                detector=detector_name,
                Mtot_min=Mtot_min,
                Mtot_max=Mtot_max,
                e0=e0,
            )

        data = np.load(path)
        version = int(data['table_version']) if 'table_version' in data.files else 0
        stored_detector = _stored_detector_name(data)
        stored_mtot_min = float(data["Mtot_min"]) if "Mtot_min" in data.files else DL2_MTOT_MIN_DEFAULT
        stored_mtot_max = float(data["Mtot_max"]) if "Mtot_max" in data.files else DL2_MTOT_MAX_DEFAULT
        detector_mismatch = (
            stored_detector is not None and normalize_detector_name(stored_detector) != detector_name
        )
        missing_required_detector = stored_detector is None
        if (
            version != DL2_TABLE_VERSION
            or not _detector_table_provenance_matches(data, e0=e0)
            or detector_mismatch
            or missing_required_detector
            or not np.isclose(stored_mtot_min, Mtot_min)
            or not np.isclose(stored_mtot_max, Mtot_max)
        ):
            data.close()
            if not allow_generate:
                raise ValueError(f"Detector table stale: {path}; install matching inputs or regenerate it explicitly")
            print(f"Regenerating stale dL2 table at {path}...")
            generate_dL2_tabulation(
                Tobs=Tobs,
                save_path=path,
                detector=detector_name,
                Mtot_min=Mtot_min,
                Mtot_max=Mtot_max,
                e0=e0,
            )
            data = np.load(path)

        _DL2_CACHE[cache_key] = (
            data['Mtot_grid'],
            data['rho_grid'],
            data['dL2_grid'],
        )
        data.close()
    return _DL2_CACHE[cache_key]


def Vdet_cosmo_tabulation_path(
    Tobs=0.0,
    detector: str | None = None,
    Mtot_source_min: float = DL2_MTOT_MIN_DEFAULT,
    Mtot_source_max: float = VDET_COSMO_MTOT_SOURCE_MAX_DEFAULT,
    dL2_Mtot_z_max: float = VDET_COSMO_DL2_MTOT_Z_MAX_DEFAULT,
    *,
    e0: float = DETECTOR_TABLE_E0,
) -> Path:
    """Return the detector/eccentricity-specific cosmological volume path."""

    eccentricity_suffix = _detector_eccentricity_suffix(e0)
    detector_name = normalize_detector_name(detector)
    detector_suffix = "" if detector_name == DEFAULT_DETECTOR_NAME else f"_{detector_name}"
    tobs_suffix = f"_Tobs_{Tobs}" if Tobs > 0 else ""
    return (
        DETECTOR_INPUT_DIR
        / (
            f"Vdet_cosmo_tabulation{detector_suffix}{tobs_suffix}"
            f"_Msrc_{Mtot_source_min:g}_{Mtot_source_max:g}"
            f"_Mz_{dL2_Mtot_z_max:g}{eccentricity_suffix}.npz"
        )
    )


def generate_Vdet_cosmo_tabulation(
    n_M: int = 32,
    n_q: int = 24,
    n_rho: int = 32,
    save_path=None,
    Tobs=0.0,
    detector: str | None = None,
    Mtot_source_min: float = DL2_MTOT_MIN_DEFAULT,
    Mtot_source_max: float = VDET_COSMO_MTOT_SOURCE_MAX_DEFAULT,
    dL2_Mtot_z_max: float = VDET_COSMO_DL2_MTOT_Z_MAX_DEFAULT,
    dL2_n_M: int = 40,
    dL2_n_rho: int = 32,
    q_min: float = 1e-3,
    *,
    e0: float = DETECTOR_TABLE_E0,
):
    """Generate Vdet_cosmo(Mtot_source, q, rho_p0) for fast MC interpolation.

    At each source-frame grid point store ``D=d_L(z_max)`` in Mpc and
    ``V_eff = integral_0^{z_max} (dV_C/dz) dz/(1+z)`` in Mpc^3.
    The redshift solves ``D_max((1+z_max)Mtot,q,rho)=d_L(z_max)``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S59)--(S62), with the
    harmonic weights of Gondan et al. (arXiv:1711.09989v2), Eq. (C5).

    The table stores final cosmological volume, not a q=1 volume rescaled after
    the fact.  Mass-ratio dependence enters through the exact Tobs=0 eta
    scaling of the redshifted-mass dL2 table inside the zmax equation. Both
    tables use the requested e0, which is recorded in their provenance.
    """

    validate_detector_table_parameters(e0=e0, Tobs=Tobs)
    detector_name = set_detector_noise(detector)
    if detector_name == "ET_D":
        dL2_n_M = max(dL2_n_M, 96)
    if save_path is None:
        save_path = Vdet_cosmo_tabulation_path(
            Tobs=Tobs,
            detector=detector_name,
            Mtot_source_min=Mtot_source_min,
            Mtot_source_max=Mtot_source_max,
            dL2_Mtot_z_max=dL2_Mtot_z_max,
            e0=e0,
        )

    dL2_path = dL2_tabulation_path(
        Tobs=Tobs,
        detector=detector_name,
        Mtot_min=DL2_MTOT_MIN_DEFAULT,
        Mtot_max=dL2_Mtot_z_max,
        e0=e0,
    )
    regenerate_dL2 = not dL2_path.exists()
    if not regenerate_dL2:
        with np.load(dL2_path) as dL2_data:
            regenerate_dL2 = (
                len(dL2_data["Mtot_grid"]) < dL2_n_M
                or len(dL2_data["rho_grid"]) < dL2_n_rho
            )
    if regenerate_dL2:
        generate_dL2_tabulation(
            n_M=dL2_n_M,
            n_rho=dL2_n_rho,
            save_path=dL2_path,
            Tobs=Tobs,
            detector=detector_name,
            Mtot_min=DL2_MTOT_MIN_DEFAULT,
            Mtot_max=dL2_Mtot_z_max,
            e0=e0,
        )
    dL2_tab_data = get_dL2_tabulation(
        Tobs=Tobs,
        detector=detector_name,
        Mtot_min=DL2_MTOT_MIN_DEFAULT,
        Mtot_max=dL2_Mtot_z_max,
        e0=e0,
    )
    m_z_grid, r_z_grid, d_z_grid = dL2_tab_data

    mass_coord = np.linspace(0.0, 1.0, n_M)
    Mtot_source_grid = Mtot_source_min + (Mtot_source_max - Mtot_source_min) * mass_coord**1.4
    q_grid = np.geomspace(q_min, 1.0, n_q)
    rho_grid = np.geomspace(8.0, 1e4, n_rho)

    print(
        f"Generating Vdet_cosmo(Mtot_source, q, rho) grid "
        f"{n_M}x{n_q}x{n_rho} (detector={detector_name}, e0={e0}, "
        f"Msrc<= {Mtot_source_max:g} Msun, dL2 Mz<= {dL2_Mtot_z_max:g} Msun)..."
    )
    v_grid, dl_grid = precompute_vdet_cosmo_grid(
        Mtot_source_grid,
        q_grid,
        rho_grid,
        e0,
        Tobs,
        m_z_grid,
        r_z_grid,
        d_z_grid,
    )

    np.savez(
        save_path,
        table_version=VDET_COSMO_TABLE_VERSION,
        detector_name=np.array(detector_name),
        detector_noise_file=np.array(str(Sh_path.name)),
        **_detector_table_provenance(e0=e0),
        Tobs=Tobs,
        Mtot_source_min=Mtot_source_min,
        Mtot_source_max=Mtot_source_max,
        dL2_Mtot_z_max=dL2_Mtot_z_max,
        q_min=q_min,
        Mtot_source_grid=Mtot_source_grid,
        q_grid=q_grid,
        rho_grid=rho_grid,
        Vdet_grid=v_grid,
        dLmax_grid=dl_grid,
    )
    cache_key = _detector_eccentricity_cache_key(
        (
            detector_name,
            float(Tobs),
            float(Mtot_source_min),
            float(Mtot_source_max),
            float(dL2_Mtot_z_max),
        ), e0,
    )
    _VDET_COSMO_CACHE.pop(cache_key, None)
    print(f"Successfully saved Vdet_cosmo tabulation to {save_path}")


def get_Vdet_cosmo_tabulation(
    Tobs=0.0,
    detector: str | None = None,
    Mtot_source_min: float = DL2_MTOT_MIN_DEFAULT,
    Mtot_source_max: float = VDET_COSMO_MTOT_SOURCE_MAX_DEFAULT,
    dL2_Mtot_z_max: float = VDET_COSMO_DL2_MTOT_Z_MAX_DEFAULT,
    *,
    e0: float = DETECTOR_TABLE_E0,
    allow_generate: bool = True,
):
    """Load, cache, or generate a cosmological volume table at the given e0.

    At each source-frame grid point store ``D=d_L(z_max)`` in Mpc and
    ``V_eff = integral_0^{z_max} (dV_C/dz) dz/(1+z)`` in Mpc^3.
    The redshift solves ``D_max((1+z_max)Mtot,q,rho)=d_L(z_max)``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S59)--(S62), with the
    harmonic weights of Gondan et al. (arXiv:1711.09989v2), Eq. (C5).

    Set allow_generate=False to reject missing/stale inputs without starting
    an expensive table calculation. Valid in-memory tables may still be reused.
    """

    global _VDET_COSMO_CACHE
    validate_detector_table_parameters(e0=e0, Tobs=Tobs)
    detector_name = normalize_detector_name(detector)
    cache_key = _detector_eccentricity_cache_key((
        detector_name,
        float(Tobs),
        float(Mtot_source_min),
        float(Mtot_source_max),
        float(dL2_Mtot_z_max),
    ), e0)
    if cache_key not in _VDET_COSMO_CACHE:
        set_detector_noise(detector_name)
        path = Vdet_cosmo_tabulation_path(
            Tobs=Tobs,
            detector=detector_name,
            Mtot_source_min=Mtot_source_min,
            Mtot_source_max=Mtot_source_max,
            dL2_Mtot_z_max=dL2_Mtot_z_max,
            e0=e0,
        )
        if not path.exists():
            if not allow_generate:
                raise FileNotFoundError(f"Detector table missing: {path}; install matching inputs or generate it explicitly")
            generate_Vdet_cosmo_tabulation(
                Tobs=Tobs,
                save_path=path,
                detector=detector_name,
                Mtot_source_min=Mtot_source_min,
                Mtot_source_max=Mtot_source_max,
                dL2_Mtot_z_max=dL2_Mtot_z_max,
                e0=e0,
            )

        data = np.load(path)
        version = int(data["table_version"]) if "table_version" in data.files else 0
        stored_detector = _stored_detector_name(data)
        stored_mtot_source_min = (
            float(data["Mtot_source_min"])
            if "Mtot_source_min" in data.files
            else np.nan
        )
        stored_mtot_source_max = (
            float(data["Mtot_source_max"])
            if "Mtot_source_max" in data.files
            else np.nan
        )
        stored_dl2_mtot_z_max = (
            float(data["dL2_Mtot_z_max"])
            if "dL2_Mtot_z_max" in data.files
            else np.nan
        )
        detector_mismatch = (
            stored_detector is not None and normalize_detector_name(stored_detector) != detector_name
        )
        if (
            version != VDET_COSMO_TABLE_VERSION
            or not _detector_table_provenance_matches(data, e0=e0)
            or stored_detector is None
            or detector_mismatch
            or not np.isclose(stored_mtot_source_min, Mtot_source_min)
            or not np.isclose(stored_mtot_source_max, Mtot_source_max)
            or not np.isclose(stored_dl2_mtot_z_max, dL2_Mtot_z_max)
        ):
            data.close()
            if not allow_generate:
                raise ValueError(f"Detector table stale: {path}; install matching inputs or regenerate it explicitly")
            print(f"Regenerating stale Vdet_cosmo table at {path}...")
            generate_Vdet_cosmo_tabulation(
                Tobs=Tobs,
                save_path=path,
                detector=detector_name,
                Mtot_source_min=Mtot_source_min,
                Mtot_source_max=Mtot_source_max,
                dL2_Mtot_z_max=dL2_Mtot_z_max,
                e0=e0,
            )
            data = np.load(path)

        _VDET_COSMO_CACHE[cache_key] = (
            data["Mtot_source_grid"],
            data["q_grid"],
            data["rho_grid"],
            data["Vdet_grid"],
            data["dLmax_grid"],
        )
        data.close()
    return _VDET_COSMO_CACHE[cache_key]


@njit(fastmath=True)
def linear_loglog_patch(vs, ratio_pred, fac_test, alpha_ref, alpha_test):
    """Patch the low- and high-speed tails of the legacy capture ratio.

    This historical interpolation applies ``log10 R=a+b log10 w``
    on the low-speed side of the fitted threshold
    ``R_threshold=2 fac_test (alpha_test/alpha_ref)^{20/7}``.
    On the high-speed side it replaces sub-threshold ratios with one
    and floors the final ``R=sigma_cloud/sigma_GW`` at one. This
    patch is a repository choice for the capture model of Khalaf
    et al. (arXiv:2609.12052v1), Eqs. (2), (4), and (S36).

    Args:
        vs (Any): Dimensionless velocity grid.
        ratio_pred (Any): Predicted cloud-to-GW cross-section ratio.
        fac_test (Any): Reference scaling factor used by the logarithmic patch.
        alpha_ref (float): Reference gravitational fine-structure constant of the response table.
        alpha_test (float): Test gravitational fine-structure constant.

    Returns:
        np.ndarray: Patched cloud-to-GW capture ratio over the velocity grid.
    """
    eps = 1e-300
    ratio_safe = np.maximum(ratio_pred, eps)

    threshold = 2.0 * fac_test / (alpha_ref / alpha_test) ** (20 / 7.0)
    ratio_patched = ratio_pred.copy()

    # High-v: go to GW limit after the enhancement peak when below threshold
    idx_peak = int(np.argmax(ratio_safe))
    if idx_peak < len(vs) - 1:
        for i in range(idx_peak + 1, len(vs)):
            if ratio_safe[i] < threshold:
                ratio_patched[i] = 1.0

    # Low-v: linear fit in (log v, log ratio) near threshold crossing on low-v side
    # Manual filter for low indices
    if idx_peak > 3:
        min_diff = 1e30
        idx_patch = 0
        target_log = np.log10(max(threshold, eps))
        for i in range(idx_peak):
            diff = abs(np.log10(ratio_safe[i]) - target_log)
            if diff < min_diff:
                min_diff = diff
                idx_patch = i

        i0 = max(0, idx_patch - 6)
        i1 = min(idx_peak, idx_patch + 6)
        
        # Collect finite points for manual fit
        n_fit = 0
        sum_x, sum_y, sum_xx, sum_xy = 0.0, 0.0, 0.0, 0.0
        for i in range(i0, i1):
            if ratio_safe[i] > eps and vs[i] > eps:
                lx = np.log10(vs[i])
                ly = np.log10(ratio_safe[i])
                sum_x += lx
                sum_y += ly
                sum_xx += lx*lx
                sum_xy += lx*ly
                n_fit += 1

        if n_fit >= 2 and idx_patch > 0:
            denom = (n_fit * sum_xx - sum_x**2)
            if abs(denom) > 1e-20:
                slope = (n_fit * sum_xy - sum_x * sum_y) / denom
                intercept = (sum_y - slope * sum_x) / n_fit

                for i in range(0, idx_patch):
                    lv_extrap = np.log10(vs[i])
                    ratio_patched[i] = 10**(slope * lv_extrap + intercept)

    for i in range(len(ratio_patched)):
        if not np.isfinite(ratio_patched[i]):
            ratio_patched[i] = 1.0
        if ratio_patched[i] < 1.0:
            ratio_patched[i] = 1.0
    return ratio_patched

@njit(fastmath=True)
def qc_max(alpha, m, Xi=0.9):
    """Maximum achievable cloud mass qc = Mc/M1 for initial spin Xi.

    For ``x=alpha/m`` and ``X=x/(x^2+1/4)`` the legacy approximate
    result is ``q_c,max=X[1-sqrt(1-Xi_eff X)]/
    [Xi_eff (1-sqrt(1-X^2))]-1`` on its superradiant branch.
    ``Xi_eff`` is capped at the preceding mode's saturation spin
    when that mode is kinematically allowed. This analytic
    saturation approximation uses the Kerr threshold from Khalaf
    et al. (arXiv:2609.12052v1), Sec. I.1 and Eq. (S3), with
    ``omega approx mu`` and the mass-fraction definition of Eq. (S5).

    Args:
        alpha (float): Gravitational fine-structure constant.
        m (int | np.ndarray): Azimuthal quantum number or integer mode index.
        Xi (float): Dimensionless BH spin.

    Returns:
        float | np.ndarray: Maximum cloud-to-BH mass ratio allowed by spin extraction.
    """
    if Xi <= 0.0 or m <= 0:
        return 0.0

    m_min = np.ceil(2.0 * alpha)
    if m < m_min:
        return 0.0

    Xi_eff = Xi
    if m > m_min:
        mm1 = m - 1.0
        Xi_sat_prev = alpha / mm1 / (alpha**2 / mm1**2 + 0.25)
        if Xi_sat_prev < Xi_eff:
            Xi_eff = Xi_sat_prev

    y = alpha / m
    X = y / (y**2 + 0.25)
    if Xi_eff < X or y > 0.5:
        return 0.0

    denom = 1.0 - np.sqrt(max(0.0, 1.0 - X**2))
    if denom <= 0.0:
        return 0.0

    numerator = X / Xi_eff * (1.0 - np.sqrt(max(0.0, 1.0 - Xi_eff * X)))
    out = -1.0 + numerator / denom
    if not np.isfinite(out) or out < 0.0:
        return 0.0
    return float(out)


@njit(fastmath=True)
def alpha_saturated(chi, m):
    """Largest alpha that is superradiant for spin chi and azimuthal number m.

    Use ``alpha_sat = m chi/[2(1+sqrt(1-chi^2))]``, the Kerr
    threshold ``m Omega_H=mu`` at leading order in binding.
    Khalaf et al. (arXiv:2609.12052v1), Sec. I.1 and Eqs. (S2), (S3).

    Args:
        chi (float | np.ndarray): Dimensionless BH spin.
        m (int | np.ndarray): Azimuthal quantum number or integer mode index.

    Returns:
        float: Superradiant saturation coupling for the selected azimuthal mode.
    """
    if chi <= 0.0 or m <= 0:
        return 0.0
    chi_eff = min(chi, 1.0)
    return m * chi_eff / (2.0 * (1.0 + np.sqrt(max(0.0, 1.0 - chi_eff**2))))


@njit(fastmath=True)
def alpha_fin(alpha, m, chi):
    """Final alpha after extracting spin through the saturated cloud mode.

    On the superradiant branch, put ``F=m-alpha chi`` and
    ``alpha_f=[m^3-sqrt(m^6-16 m^2 alpha^2 F^2)]/(8 alpha F)``.
    This analytic approximation solves conservation along
    ``dJ/dM=m/mu`` together with ``m Omega_H=mu``. Compare Khalaf
    et al. (arXiv:2609.12052v1), Eqs. (S2), (S3), (S4c), and (S4d)
    for the full evolution and saturation condition.

    Args:
        alpha (float): Gravitational fine-structure constant.
        m (int | np.ndarray): Azimuthal quantum number or integer mode index.
        chi (float | np.ndarray): Dimensionless BH spin.

    Returns:
        float: Final gravitational coupling after superradiant extraction.
    """
    if alpha <= 0.0 or m <= 0 or chi <= 0.0:
        return 0.0
    if alpha >= alpha_saturated(chi, m):
        return 0.0

    fac = m - alpha * chi
    den = 8.0 * alpha * fac
    if abs(den) <= 1e-30:
        return 0.0

    discriminant = m**6 - 16.0 * m**2 * alpha**2 * fac**2
    if discriminant < 0.0:
        if discriminant > -1e-12:
            discriminant = 0.0
        else:
            return 0.0

    num = -m**3 + 8.0 * alpha**2 * fac + np.sqrt(discriminant)
    out = alpha - num / den
    if not np.isfinite(out) or out <= 0.0:
        return 0.0
    return out


@njit(fastmath=True)
def G_annihil_211(alpha: float, mu: float, qc: float) -> float:
    """211 cloud annihilation rate in Hz.

    The legacy rate parameter is
    ``Gamma_ann,211=0.01 q_c alpha^{13} (mu/hbar)``, in s^-1 for
    ``mu`` expressed as an energy. With ``q_c=alpha eps`` in the
    current-mass convention, the corresponding coefficient scales
    as ``alpha^{14} eps``. Compare the leading GW depletion term of
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S4a); this helper
    does not include the explicit factor two for particle loss.

    Args:
        alpha (float): Gravitational fine-structure constant.
        mu (float): Boson mass in electronvolts.
        qc (float): Cloud-to-primary mass ratio.

    Returns:
        float: Annihilation rate of the 211 cloud in hertz.
    """
    mu_Hz = mu * eV_to_Hz
    return qc * 1e-2 * alpha**13 * mu_Hz


@njit(fastmath=True)
def qc_211(t, alpha, mu, chi=0.9):
    """Final 211 cloud mass fraction after an evolution time t in years.

    The legacy analytic path returns zero for ``t<t_SR``, then
    ``q_c(t)=q_c,sat/[1+q_c,sat t A]`` with
    ``A=2(0.01) alpha_f^{11} alpha_i^2 (mu/hbar)`` expressed in yr^-1.
    Its growth gate is ``t_SR=log[10^{76} Delta chi (M/M_sun)^2/10]/
    (6 |2 Gamma_211|)``, using the growth rate in yr^-1. The
    factor six is specific to this legacy gate. Compare Khalaf
    et al. (arXiv:2609.12052v1), Eqs. (S3), (S4a), and (S5).

    Args:
        t (Any): Time since BH formation in years.
        alpha (float): Gravitational fine-structure constant.
        mu (float): Boson mass in electronvolts.
        chi (float | np.ndarray): Dimensionless BH spin.

    Returns:
        float | np.ndarray: Time-evolved 211 cloud-to-BH mass ratio.
    """
    if t < 0.0 or alpha <= 0.0 or mu <= 0.0 or chi <= 0.0:
        return 0.0
    if alpha >= alpha_saturated(chi, 1):
        return 0.0

    af211 = alpha_fin(alpha, 1, chi)
    if af211 <= 0.0:
        return 0.0

    delta_chi = chi - chi_saturated(af211, 1)
    M = Mbh_f(alpha, mu)
    growth_rate = abs(2.0 * Gnlm((2, 1, 1), alpha, chi, mu) * Hz_to_yr)
    log_argument = 1e76 * delta_chi * M**2 / (0.1 * 10.0**2)
    if delta_chi <= 0.0 or growth_rate <= 0.0 or log_argument <= 0.0:
        return 0.0

    tSR = np.log(log_argument) / growth_rate / 6.0
    if not np.isfinite(tSR) or t < tSR:
        return 0.0

    qc_initial = qc_max(af211, 1, chi)
    if qc_initial <= 0.0:
        return 0.0

    GW = 2.0 * 0.01 * af211**11 * alpha**2 * mu * eV_to_Hz * Hz_to_yr
    denominator = 1.0 + qc_initial * t * GW
    if denominator <= 0.0 or not np.isfinite(denominator):
        return 0.0
    return qc_initial / denominator


@njit(fastmath=True)
def sample_uniform_spin(Xi_min, Xi_max):
    """Sample a dimensionless initial spin from a uniform distribution.

    ``chi=chi_min+U(chi_max-chi_min)``, with ``U~Uniform(0,1)``.
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S54) and Sec. V.4.

    Args:
        Xi_min (float): Minimum initial dimensionless BH spin.
        Xi_max (float): Maximum initial dimensionless BH spin.

    Returns:
        float: Initial dimensionless BH spin drawn from the requested interval.
    """
    lo = min(Xi_min, Xi_max)
    hi = max(Xi_min, Xi_max)
    if hi <= lo:
        return lo
    return np.random.uniform(lo, hi)


@njit(fastmath=True)
def _gwtc5_spin_cdf_at(spin):
    """Integrate the piecewise-linear empirical spin PDF.

    For ``s=chi-chi_i`` in bin i,
    ``F(chi)=F_i+p_i s+(p_{i+1}-p_i)s^2/[2(chi_{i+1}-chi_i)]``.
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S54) and Sec. V.4,
    use this empirical spin prior. Piecewise interpolation is the
    repository implementation.
    """
    if spin <= GWTC5_SPIN_GRID[0]:
        return 0.0
    if spin >= GWTC5_SPIN_GRID[-1]:
        return 1.0
    index = np.searchsorted(GWTC5_SPIN_GRID, spin) - 1
    dx = spin - GWTC5_SPIN_GRID[index]
    segment_width = GWTC5_SPIN_GRID[index + 1] - GWTC5_SPIN_GRID[index]
    slope = (
        GWTC5_SPIN_PDF[index + 1] - GWTC5_SPIN_PDF[index]
    ) / segment_width
    return (
        GWTC5_SPIN_CDF[index]
        + GWTC5_SPIN_PDF[index] * dx
        + 0.5 * slope * dx * dx
    )


@njit
def _require_gwtc5_spin_distribution():
    """Reject empirical spin sampling with no loaded GWTC-5 table."""
    if len(GWTC5_SPIN_GRID) == 0:
        raise FileNotFoundError(_GWTC5_SPIN_MISSING)


@njit(fastmath=True)
def sample_gwtc5_spin(Xi_min, Xi_max):
    """Sample the normalized piecewise-linear GWTC-5 spin distribution.

    ``chi=F^{-1}[F(lo)+U(F(hi)-F(lo))]``, with
    ``U~Uniform(0,1)`` and the bounds clipped to the table. Quadratic
    inversion is exact within each linear-PDF interval. Khalaf et al.
    (arXiv:2609.12052v1), Eq. (S54) and Sec. V.4.
    """
    _require_gwtc5_spin_distribution()
    lo = max(min(Xi_min, Xi_max), GWTC5_SPIN_GRID[0])
    hi = min(max(Xi_min, Xi_max), GWTC5_SPIN_GRID[-1])
    if hi < lo:
        return np.nan
    if hi == lo:
        return lo

    cdf_lo = _gwtc5_spin_cdf_at(lo)
    cdf_hi = _gwtc5_spin_cdf_at(hi)
    if cdf_hi <= cdf_lo:
        return lo
    target = np.random.uniform(cdf_lo, cdf_hi)
    index = np.searchsorted(GWTC5_SPIN_CDF, target) - 1
    index = max(0, min(index, len(GWTC5_SPIN_GRID) - 2))

    area = target - GWTC5_SPIN_CDF[index]
    width = GWTC5_SPIN_GRID[index + 1] - GWTC5_SPIN_GRID[index]
    density_lo = GWTC5_SPIN_PDF[index]
    slope = (GWTC5_SPIN_PDF[index + 1] - density_lo) / width
    if abs(slope) <= 1e-14:
        offset = area / density_lo
    else:
        discriminant = max(0.0, density_lo * density_lo + 2.0 * slope * area)
        offset = 2.0 * area / (density_lo + math.sqrt(discriminant))
    return min(max(GWTC5_SPIN_GRID[index] + offset, lo), hi)


@njit(fastmath=True)
def _standard_normal_cdf(value):
    """Return the unit-normal CDF used by the truncated Gaussian spin sampler.

    ``Phi(x)=[1+erf(x/sqrt(2))]/2`` (standard-normal definition).
    Used for the Gaussian spin option of Khalaf et al.
    (arXiv:2609.12052v1), Eq. (S54) and Sec. V.4.
    """
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


@njit(fastmath=True)
def _standard_normal_ppf(probability):
    """Accurate rational approximation to the inverse standard-normal CDF.

    ``Phi^{-1}(p)=sqrt(2) erf^{-1}(2p-1)``, approximated by
    piecewise rational functions with clipped ``p``. This numerical
    step samples the spin prior of Khalaf et al. (arXiv:2609.12052v1),
    Eq. (S54) and Sec. V.4.
    """
    p = min(max(probability, 1e-15), 1.0 - 1e-15)
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            (((((-0.007784894002430293 * q - 0.3223964580411365) * q
                - 2.400758277161838) * q - 2.549732539343734) * q
              + 4.374664141464968) * q + 2.938163982698783)
            / ((((0.007784695709041462 * q + 0.3224671290700398) * q
                 + 2.445134137142996) * q + 3.754408661907416) * q + 1.0)
        )
    if p > p_high:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(
            (((((-0.007784894002430293 * q - 0.3223964580411365) * q
                - 2.400758277161838) * q - 2.549732539343734) * q
              + 4.374664141464968) * q + 2.938163982698783)
            / ((((0.007784695709041462 * q + 0.3224671290700398) * q
                 + 2.445134137142996) * q + 3.754408661907416) * q + 1.0)
        )
    q = p - 0.5
    r = q * q
    return (
        (((((-39.69683028665376 * r + 220.9460984245205) * r
            - 275.9285104469687) * r + 138.3577518672690) * r
          - 30.66479806614716) * r + 2.506628277459239) * q
        / (((((-54.47609879822406 * r + 161.5858368580409) * r
              - 155.6989798598866) * r + 66.80131188771972) * r
            - 13.28068155288572) * r + 1.0)
    )


@njit(fastmath=True)
def sample_gaussian_spin(
    Xi_min,
    Xi_max,
    gaussian_mean=GAUSSIAN_SPIN_MEAN_DEFAULT,
    gaussian_sigma=GAUSSIAN_SPIN_SIGMA_DEFAULT,
):
    """Sample a Gaussian spin distribution truncated to the physical bounds.

    For pre-truncation mean ``m_chi`` and dispersion ``sigma``, draw
    ``chi=m_chi+sigma Phi^{-1}(Phi(a)+U[Phi(b)-Phi(a)])``,
    where ``a=(lo-m_chi)/sigma``, ``b=(hi-m_chi)/sigma`` and
    ``U~Uniform(0,1)``. Khalaf et al. (arXiv:2609.12052v1),
    Eq. (S54) and Sec. V.4 describe this prior family.
    """
    lo = max(0.0, min(Xi_min, Xi_max))
    hi = min(1.0, max(Xi_min, Xi_max))
    if hi < lo:
        return np.nan
    if hi == lo:
        return lo
    if not np.isfinite(gaussian_mean) or not np.isfinite(gaussian_sigma):
        return np.nan
    if gaussian_sigma <= 0.0:
        return min(max(gaussian_mean, lo), hi)

    cdf_lo = _standard_normal_cdf((lo - gaussian_mean) / gaussian_sigma)
    cdf_hi = _standard_normal_cdf((hi - gaussian_mean) / gaussian_sigma)
    if cdf_hi <= cdf_lo:
        if gaussian_mean < lo:
            return lo
        if gaussian_mean > hi:
            return hi
        return min(max(gaussian_mean, lo), hi)
    probability = np.random.uniform(cdf_lo, cdf_hi)
    sample = gaussian_mean + gaussian_sigma * _standard_normal_ppf(probability)
    return min(max(sample, lo), hi)


@njit(fastmath=True)
def sample_initial_spin(
    spin_distribution,
    Xi_min,
    Xi_max,
    gaussian_mean=GAUSSIAN_SPIN_MEAN_DEFAULT,
    gaussian_sigma=GAUSSIAN_SPIN_SIGMA_DEFAULT,
):
    """Sample the selected initial-spin model.

    Draw ``chi=F_chi^{-1}(U)`` with ``U~Uniform(0,1)`` and
    ``F_chi`` the conditional CDF on the requested spin interval.
    The supported priors are uniform, empirical GWTC-5 and Gaussian.
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S54) and Sec. V.4.

    Args:
        spin_distribution (int): Numba-compatible distribution selector.
        Xi_min (float): Minimum dimensionless spin.
        Xi_max (float): Maximum dimensionless spin.
        gaussian_mean (float): Mean of the Gaussian prescription.
        gaussian_sigma (float): Standard deviation of the Gaussian prescription.

    Returns:
        float: Sampled initial dimensionless spin.
    """
    if spin_distribution == SPIN_DISTRIBUTION_UNIFORM:
        return sample_uniform_spin(Xi_min, Xi_max)
    if spin_distribution == SPIN_DISTRIBUTION_GWTC5:
        return sample_gwtc5_spin(Xi_min, Xi_max)
    if spin_distribution == SPIN_DISTRIBUTION_GAUSSIAN:
        return sample_gaussian_spin(
            Xi_min, Xi_max, gaussian_mean, gaussian_sigma
        )
    return np.nan


@njit(fastmath=True)
def sample_BH_age(distribution, fixed_age_yr, min_age_yr, max_age_yr):
    """Sample the primary BH age in years from the selected distribution.

    For the age interval ``[a,b]`` in years, draw ``t=a+U(b-a)``
    or ``t=exp[log(a)+U log(b/a)]`` for uniform or log-uniform
    sampling, with ``U~Uniform(0,1)``. The fixed branch returns the
    specified nonnegative age. Khalaf et al. (arXiv:2609.12052v1),
    Eq. (S54) and Sec. V.5.

    Args:
        distribution (Any): Integer selector for the BH-age probability distribution.
        fixed_age_yr (Any): Fixed primary-BH age in years.
        min_age_yr (Any): Minimum sampled primary-BH age in years.
        max_age_yr (Any): Maximum sampled primary-BH age in years.

    Returns:
        float: Primary-BH age in years drawn from the selected distribution.
    """
    if distribution == BH_AGE_FIXED:
        return max(0.0, fixed_age_yr)

    lo = max(0.0, min(min_age_yr, max_age_yr))
    hi = max(min_age_yr, max_age_yr)
    if hi <= lo:
        return lo

    if distribution == BH_AGE_LOG_UNIFORM:
        if lo <= 0.0:
            return 0.0
        return np.exp(np.random.uniform(np.log(lo), np.log(hi)))

    return np.random.uniform(lo, hi)


@njit(fastmath=True)
def sample_cloud_qc(
    alpha,
    mu,
    BH_age_yr,
    cloud_m,
    qc_fixed,
    integrate_spins,
    Xi_min,
    Xi_max,
):
    """Sample the current cloud mass fraction from spin and age assumptions.

    Return ``q_c=q_c,fixed`` when spin is fixed. Otherwise draw
    ``chi~Uniform(Xi_min,Xi_max)`` and return ``q_c^{211}(t,alpha,mu,chi)``
    for m=1 or the approximate ``q_c,max(alpha,m,chi)`` for higher m.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S3), (S5), and (S54)
    give the underlying saturation, mass-fraction and averaging model.

    Args:
        alpha (float): Gravitational fine-structure constant.
        mu (float): Boson mass in electronvolts.
        BH_age_yr (float): Time since primary-BH formation in years.
        cloud_m (int): Azimuthal quantum number used by the cloud model.
        qc_fixed (float): Fixed cloud fraction when spin integration is disabled.
        integrate_spins (bool): Sample initial spin and evolve the cloud.
        Xi_min (float): Minimum initial dimensionless spin.
        Xi_max (float): Maximum initial dimensionless spin.

    Returns:
        float: Cloud-to-primary mass ratio at the encounter time.
    """
    if integrate_spins:
        Xi = sample_uniform_spin(Xi_min, Xi_max)
        if cloud_m == 1: # for now only 211 is implemented
            return qc_211(BH_age_yr, alpha, mu, Xi)
        return qc_max(alpha, cloud_m, Xi)
    return qc_fixed


@njit(fastmath=True)
def capture_response_xi(velocity, q, qc, alpha):
    """Return the dimensionless cloud-response coordinate.

    ``xi=w^2/[2q q_c alpha^2(1+q)]`` with ``w=v_rel/c``.
    This is the historical repository coordinate; it equals
    ``(E_kin/M1)/(q_c q^2 alpha^2)``. Derived from the energy
    definitions in Khalaf et al. (arXiv:2609.12052v1), Eq. (S31)
    and Sec. II.5 before Eq. (S35).

    Args:
        velocity (Any): Relative velocity in units of the speed of light.
        q (Any): Binary mass ratio ``M2/M1``.
        qc (Any): Cloud-to-BH mass ratio.
        alpha (Any): Gravitational fine-structure constant.

    Returns:
        Any: ``xi = v^2 / (2 q qc alpha^2 (1 + q))``.
    """
    return velocity**2 / (2.0 * q * qc * alpha**2 * (1.0 + q))


@njit(fastmath=True)
def sample_inclination_row(n_incl, isotropic_inclinations, inclinations):
    """Sample a cloud-data inclination row.

    Use ``u=cos(iota)~Uniform(-1,1)`` and choose a row minimizing
    ``|cos(iota_j)-u|``, with uniform random selection among ties.
    This discretizes the isotropic angular law in Khalaf et al.
    (arXiv:2609.12052v1), Eq. (S54).

    Isotropy means uniform cos(i).  We draw cos(i) and use the nearest
    available tabulated inclination in cos-space, so denser future grids are
    used automatically when passed in the same row order as the cloud data.

    Args:
        n_incl (Any): Number of inclination rows in the cloud-response table.
        isotropic_inclinations (Any): Sample inclinations uniformly in cosine when true.
        inclinations (np.ndarray | Sequence[float]): Encounter inclination values in radians.

    Returns:
        int: Index of the sampled inclination row.
    """
    if n_incl <= 1:
        return 0
    if not isotropic_inclinations:
        return int(np.random.randint(0, n_incl))
    if len(inclinations) != n_incl:
        return int(np.random.randint(0, n_incl))

    cos_i = np.random.uniform(-1.0, 1.0)
    best_dist = abs(np.cos(inclinations[0]) - cos_i)
    for idx in range(1, n_incl):
        dist = abs(np.cos(inclinations[idx]) - cos_i)
        if dist < best_dist:
            best_dist = dist

    # Multiple orientation rows can share one inclination while carrying
    # different arguments of pericenter. Choose uniformly among those ties,
    # thereby sampling omega independently after the isotropic inclination.
    n_ties = 0
    for idx in range(n_incl):
        dist = abs(np.cos(inclinations[idx]) - cos_i)
        if abs(dist - best_dist) <= 1e-14:
            n_ties += 1
    selected_tie = int(np.random.randint(0, n_ties))
    tie_index = 0
    for idx in range(n_incl):
        dist = abs(np.cos(inclinations[idx]) - cos_i)
        if abs(dist - best_dist) <= 1e-14:
            if tie_index == selected_tie:
                return idx
            tie_index += 1
    return 0

@njit(fastmath=True)
def cloud_wbar_max_phys_legacy(
    vmax,
    wmax_GW,
    q,
    alpha,
    qc_current,
    chi_ref,
    S_data,
    isotropic_inclinations,
    inclinations,
    alpha_ref,
    inclination_index=-1,
):
    """Return the maximum physical wbar including cloud effects.

    Solve ``w R(w)^{-7/4}=w_max,GW`` and return ``w/vmax``.
    The legacy tabulation estimates ``R=sigma_cloud/sigma_GW`` as
    ``q_c^{2/7} alpha^{-10/7}(1+q)^{-1/7} S(xi(w))`` before its tail
    patch. This repository approximation inverts the focusing capture
    boundary in Khalaf et al. (arXiv:2609.12052v1), Eqs. (2), (4),
    and (S36), using the pure-GW speed exponent from O'Leary et al.
    (arXiv:0807.2638v2), Eq. (18).

    Args:
        vmax (float): Local single-object escape speed in units of c.
        wmax_GW (float): GW-only maximum asymptotic relative speed in units of c.
        q (float | np.ndarray): Binary mass ratio ``M2/M1``.
        alpha (float): Gravitational fine-structure constant.
        qc_current (Any): Cloud-to-primary mass ratio at the encounter time.
        chi_ref (Any): Reference response-coordinate grid. The archive key is
            historical; physically this is the ``xi`` grid.
        S_data (Any): Cloud response for each inclination on ``chi_ref``.
        isotropic_inclinations (Any): Sample inclinations uniformly in cosine when true.
        inclinations (np.ndarray | Sequence[float]): Encounter inclination values in radians.
        alpha_ref (float): Reference gravitational fine-structure constant of the response table.
        inclination_index (int): Preselected response row, or ``-1`` to sample it.

    Returns:
        float: Maximum dimensionless capture velocity including cloud dissipation.
    """
    if qc_current <= 0.0 or len(chi_ref) == 0 or S_data.shape[0] <= 1:
        return wmax_GW / vmax

    n_incl = S_data.shape[0] - 1
    idx_incl = inclination_index
    if idx_incl < 0 or idx_incl >= n_incl:
        idx_incl = sample_inclination_row(
            n_incl, isotropic_inclinations, inclinations
        )
    S_slice = S_data[idx_incl + 1]

    wbars_grid = np.linspace(0.0, 2.0, 500)
    ws_grid = vmax * wbars_grid
    xi_vals = capture_response_xi(ws_grid, q, qc_current, alpha)
    fac = (qc_current**(2.0 / 7.0) / alpha**(10.0 / 7.0)) / (1.0 + q)**(1.0 / 7.0)

    ratio_pred = np.zeros(500)
    for iw in range(500):
        ratio_pred[iw] = np.interp(xi_vals[iw], chi_ref, S_slice) * fac

    ratio_patched = linear_loglog_patch(ws_grid, ratio_pred, fac, alpha_ref, alpha)
    lhs_vals = ws_grid * (ratio_patched**-1.75)
    idx_w = np.searchsorted(lhs_vals, wmax_GW)

    if idx_w <= 0:
        return ws_grid[0] / vmax
    if idx_w >= len(ws_grid):
        return ws_grid[-1] / vmax

    v0 = lhs_vals[idx_w - 1]
    v1 = lhs_vals[idx_w]
    w0 = ws_grid[idx_w - 1]
    w1 = ws_grid[idx_w]
    if abs(v1 - v0) > 1e-20:
        w_sol = w0 + (wmax_GW - v0) * (w1 - w0) / (v1 - v0)
    else:
        w_sol = w0
    return w_sol / vmax


@njit(fastmath=True)
def cloud_wbar_max_phys(
    vmax,
    wmax_GW,
    q,
    alpha,
    qc_current,
    rho_p,
    yp_ref,
    K_data,
    isotropic_inclinations,
    inclinations,
    alpha_ref,
    inclination_index=-1,
    legacy_compatible=True,
    require_p_low=False,
    probability_threshold=0.1,
):
    """Return the cloud-modified maximum ``wbar`` at fixed pericenter.

    With ``y=alpha^2(1+q)rho_p``, ``K=(Delta E_orb/M1)/(q_c q^2 alpha^2)``
    and ``N_GW=85 pi/(12 sqrt(2))``, the implemented formula is
    ``wbar_max=(w_max,GW/vmax)
    sqrt(max(L,1-q_c y^{7/2} K/[N_GW sqrt(1+q) alpha^5]))``.
    The floor ``L`` is 1 in legacy-compatible mode and 0 otherwise.
    The optional cut uses ``K=0`` when ``q^2 P_kernel>P_threshold``.
    This is the signed energy balance from Khalaf et al.
    (arXiv:2609.12052v1), Eqs. (S23), (S24), (S31), and (S36);
    the floor is a repository option.

    ``rho_p`` is normalized by the total binary mass, so the table coordinate
    is ``yp = alpha**2 * (1 + q) * rho_p``.  The K table is converted directly
    to ``wmax_sq_enhancement=wmax_cloud**2/wmax_GW**2``.  The default retains
    the old policy that injection cannot reduce the GW-only capture limit.

    Args:
        vmax (float): Local single-object escape speed in units of c.
        wmax_GW (float): GW-only maximum asymptotic velocity.
        q (float): Binary mass ratio ``M2/M1``.
        alpha (float): Current gravitational fine-structure constant.
        qc_current (float): Current cloud-to-primary mass ratio.
        rho_p (float): Pericenter normalized by the total binary mass.
        yp_ref (np.ndarray): Tabulated ``rp/rB`` coordinate.
        K_data (np.ndarray): First row ``yp_ref``, then signed energy-kernel
            rows and, when available, the same number of probability-kernel
            rows.
        isotropic_inclinations (bool): Sample inclinations uniformly in cosine.
        inclinations (np.ndarray): Inclination grid in radians.
        alpha_ref (float): Reference alpha retained in the table payload.
        inclination_index (int): Fixed inclination row or ``-1`` to sample.
        legacy_compatible (bool): Floor the squared-cutoff enhancement at one.
        require_p_low (bool): Ignore the cloud kernel where the leading-order
            total transition probability exceeds ``probability_threshold``.
        probability_threshold (float): Maximum accepted ``P_b2b+P_b2f``.

    Returns:
        float: Maximum physical dimensionless capture velocity ``wbar``.
    """
    if qc_current <= 0.0 or len(yp_ref) == 0 or K_data.shape[0] <= 1:
        return wmax_GW / vmax

    n_incl = len(inclinations)
    if n_incl <= 0 or K_data.shape[0] < n_incl + 1:
        return wmax_GW / vmax
    idx_incl = inclination_index
    if idx_incl < 0 or idx_incl >= n_incl:
        idx_incl = sample_inclination_row(
            n_incl, isotropic_inclinations, inclinations
        )
    K_slice = K_data[idx_incl + 1]
    yp = alpha**2 * (1.0 + q) * rho_p
    K_value = np.interp(yp, yp_ref, K_slice)
    if require_p_low:
        probability_row = 1 + n_incl + idx_incl
        if probability_row >= K_data.shape[0]:
            return wmax_GW / vmax
        probability_kernel = np.interp(
            yp, yp_ref, K_data[probability_row]
        )
        if q**2 * probability_kernel > probability_threshold:
            K_value = 0.0
    enhancement_raw = 1.0 - (
        qc_current
        / (N_GW * np.sqrt(1.0 + q))
        * alpha**-5
        * yp**3.5
        * K_value
    )
    floor = 1.0 if legacy_compatible else 0.0
    wmax_sq_enhancement = max(floor, enhancement_raw)
    return wmax_GW / vmax * np.sqrt(wmax_sq_enhancement)

def load_cloud_data_legacy(
    cloud_state: tuple[int, int, int] = (2, 1, 1),
    results_dir: str | Path | None = None,
    required_q_values: tuple[float, ...] | None = (0.001, 0.1, 0.5, 1.0),
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
    """Load historical ``S`` tables for legacy notebook comparisons.

    Historical arrays tabulate a rescaled cross-section ratio
    ``S(xi) = (sigma_cloud/sigma_GW) alpha_ref^{10/7}
    (1+q)^{1/7}/q_c,ref^{2/7}``, where
    ``xi=w^2/[2q q_c,ref alpha_ref^2(1+q)]``. This older repository
    parameterization represents the focusing capture criterion in Khalaf
    et al. (arXiv:2609.12052v1), Eqs. (2), (4), and (S36).

    Args:
        cloud_state (tuple[int, int, int]): Initial hydrogenic cloud state.
        results_dir (str | Path | None): Directory containing ``S`` archives.
        required_q_values (tuple[float, ...] | None): Required mass ratios.

    Returns:
        tuple[np.ndarray, list[np.ndarray], np.ndarray, float]: Mass-ratio
        grid, stacked xi/response data, inclinations, and reference alpha.
    """
    cloud_state = tuple(int(value) for value in cloud_state)
    base_path = (
        Path(results_dir)
        if results_dir is not None
        else INPUT_DIR / "responses"
    )
    paths = discover_s_tables(base_path, cloud_state)
    tables = [load_s_table(path) for path in paths]
    reference = tables[0]
    data_list = []
    q_values = []
    for table, path in zip(tables, paths):
        if table.state != cloud_state:
            raise ValueError(f"{path} contains state {table.state}, expected {cloud_state}")
        if not np.array_equal(table.inclinations, reference.inclinations):
            raise ValueError(f"inconsistent inclination grid in {path}")
        if not np.isclose(table.alpha_ref, reference.alpha_ref, rtol=0.0, atol=1e-14):
            raise ValueError(f"inconsistent alpha_ref in {path}")
        if not np.isclose(table.qc_ref, reference.qc_ref, rtol=0.0, atol=1e-14):
            raise ValueError(f"inconsistent qc_ref in {path}")
        if (
            table.metadata.get("response_coordinate") != RESPONSE_COORDINATE_NAME
            or table.metadata.get("xi_formula") != RESPONSE_COORDINATE_FORMULA
        ):
            raise ValueError(
                f"{path} uses a stale response-coordinate normalization; "
                "regenerate it with generate_S.py --overwrite"
            )
        q_values.append(table.q)
        data_list.append(np.vstack([table.chi[np.newaxis, :], table.response]))
    q_array = np.asarray(q_values)
    if np.unique(q_array).size != q_array.size:
        raise ValueError(f"duplicate q tables found in {base_path}")
    if required_q_values is not None:
        missing = [
            q_required for q_required in required_q_values
            if not np.any(np.isclose(q_array, q_required, rtol=0.0, atol=1e-14))
        ]
        if missing:
            raise FileNotFoundError(
                f"missing S tables for state {cloud_state} and q={missing} in {base_path}"
            )
    return q_array, data_list, reference.inclinations.copy(), reference.alpha_ref


def load_cloud_data(
    cloud_state: tuple[int, int, int] = (2, 1, 1),
    results_dir: str | Path | None = None,
    required_q_values: tuple[float, ...] | None = (0.001, 0.1, 0.5, 1.0),
    selected_q_values: tuple[float, ...] | None = None,
    require_probability_kernel: bool = False,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
    """Load and validate all available enhancement tables for one cloud state.

    Modern arrays tabulate ``K(y)=(Delta E_orb/M1)/(q_c q^2 alpha^2)``
    and optionally ``P_kernel=P_tot/q^2`` at ``y=r_p/r_B``.
    Here ``K=-E_{s,q,theta}`` in the convention of Khalaf et al.
    (arXiv:2609.12052v1), Eqs. (S23), (S24), (S31), and (S32).

    Missing tables are a hard error. For legacy tables, each response row is
    one inclination. For angular tables, the ``(inclination, omega)`` axes are
    flattened without averaging and the returned inclination array repeats
    each inclination once per omega. ``sample_inclination_row`` then samples
    inclination isotropically and omega uniformly among the matching rows.

    Args:
        cloud_state (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
        results_dir (str | Path | None): Defaults to the regular-wave v2 library.
            Pass an explicit directory for historical or custom kernels.
        required_q_values (tuple[float, ...] | None): Mass-ratio values that must be present in the response data.
        selected_q_values (tuple[float, ...] | None): If provided, load only
            these mass-ratio tables and ignore other archives in the directory.
        require_probability_kernel (bool): Require and pack ``P_kernel`` rows
            for an optional runtime perturbativity cut.

    Returns:
        tuple[np.ndarray, list[np.ndarray], np.ndarray, float]: Mass-ratio
        grid, response arrays, physical inclination attached to every
        orientation row, and reference coupling.
    """
    cloud_state = tuple(int(value) for value in cloud_state)
    base_path = Path(results_dir) if results_dir is not None else PROJECT_ROOT / RESPONSE_LIBRARY
    paths = discover_enhancement_tables(base_path, cloud_state)
    tables = [load_enhancement_table(path) for path in paths]
    if results_dir is None:
        for path, table in zip(paths, tables):
            if table.metadata.get("continuum_version") != CONTINUUM_VERSION:
                raise ValueError(f"{path} does not contain continuum_version={CONTINUUM_VERSION}")
    if selected_q_values is not None:
        selected = np.asarray(selected_q_values, dtype=float)
        if (
            selected.ndim != 1
            or selected.size == 0
            or np.any(~np.isfinite(selected))
            or np.any(selected <= 0.0)
        ):
            raise ValueError("selected_q_values must contain positive finite q")
        keep = [
            index
            for index, table in enumerate(tables)
            if np.any(np.isclose(table.q, selected, rtol=0.0, atol=1e-14))
        ]
        paths = [paths[index] for index in keep]
        tables = [tables[index] for index in keep]
        if len(tables) != selected.size:
            found = tuple(float(table.q) for table in tables)
            raise FileNotFoundError(
                f"requested q={tuple(selected)} for state {cloud_state}, "
                f"but selected tables contain q={found}"
            )
    reference = tables[0]
    data_list = []
    q_values = []
    for table, path in zip(tables, paths):
        if table.state != cloud_state:
            raise ValueError(f"{path} contains state {table.state}, expected {cloud_state}")
        if not np.array_equal(table.inclinations, reference.inclinations):
            raise ValueError(f"inconsistent inclination grid in {path}")
        if not np.isclose(table.alpha_ref, reference.alpha_ref, rtol=0.0, atol=1e-14):
            raise ValueError(f"inconsistent alpha_ref in {path}")
        if not np.isclose(table.qc_ref, reference.qc_ref, rtol=0.0, atol=1e-14):
            raise ValueError(f"inconsistent qc_ref in {path}")
        if (table.pericenters is None) != (reference.pericenters is None):
            raise ValueError(f"inconsistent pericenter layout in {path}")
        if table.pericenters is not None and not np.array_equal(
            table.pericenters, reference.pericenters
        ):
            raise ValueError(f"inconsistent pericenter grid in {path}")
        q_values.append(table.q)
        kernel_rows = (
            table.K
            if table.K.ndim == 2
            else table.K.reshape(-1, table.K.shape[-1])
        )
        if require_probability_kernel and table.P_kernel is None:
            raise ValueError(
                f"{path} has no P_kernel; regenerate enhancement tables from "
                "the new energy-only-stopped encounter bundles"
            )
        if table.P_kernel is None:
            probability_rows = np.empty((0, table.yp.size), dtype=float)
        else:
            probability_rows = (
                table.P_kernel
                if table.P_kernel.ndim == 2
                else table.P_kernel.reshape(-1, table.P_kernel.shape[-1])
            )
            if probability_rows.shape != kernel_rows.shape:
                raise ValueError(f"K and P_kernel orientation grids differ in {path}")
        data_list.append(
            np.vstack([table.yp[np.newaxis, :], kernel_rows, probability_rows])
        )
    q_array = np.asarray(q_values)
    if np.unique(q_array).size != q_array.size:
        raise ValueError(f"duplicate q tables found in {base_path}")
    if required_q_values is not None:
        missing = [
            q_required
            for q_required in required_q_values
            if not np.any(np.isclose(q_array, q_required, rtol=0.0, atol=1e-14))
        ]
        if missing:
            raise FileNotFoundError(
                "missing enhancement tables for state "
                f"{cloud_state} and q={missing} in {base_path}"
            )
    orientation_inclinations = (
        reference.inclinations.copy()
        if reference.pericenters is None
        else np.repeat(reference.inclinations, reference.pericenters.size)
    )
    return q_array, data_list, orientation_inclinations, reference.alpha_ref


def prepare_cloud_choice_tab_data(
    results_dir: str | Path | None = None,
    required_q_values: tuple[float, ...] | None = (0.001, 0.1, 0.5, 1.0),
    selected_q_values: tuple[float, ...] | None = None,
    require_probability_kernel: bool = False,
) -> tuple[
    np.ndarray,
    list[np.ndarray],
    np.ndarray,
    float,
    np.ndarray,
    list[np.ndarray],
    np.ndarray,
    float,
]:
    """Load the response tables needed to let the MC choose 211 or 322.

    Modern arrays tabulate ``K(y)=(Delta E_orb/M1)/(q_c q^2 alpha^2)``
    and optionally ``P_kernel=P_tot/q^2`` at ``y=r_p/r_B``.
    Here ``K=-E_{s,q,theta}`` in the convention of Khalaf et al.
    (arXiv:2609.12052v1), Eqs. (S23), (S24), (S31), and (S32).

    The q_c table tells the Monte Carlo which cloud state actually exists and
    dominates at the sampled BH age.  Once the state is chosen, the capture
    enhancement is evaluated with the matching ``enhancement_211_*.npz`` or
    ``enhancement_322_*.npz`` response table.  This helper packages both states
    in one tuple that the Numba kernels can unpack without Python callbacks.

    Args:
        results_dir (str | Path | None): Directory containing enhancement tables.
            Defaults to regular-wave v2 for both states. Historical comparisons
            must pass their input directory explicitly.
        required_q_values (tuple[float, ...] | None): Mass-ratio values that
            must be present for each state.
        selected_q_values (tuple[float, ...] | None): If provided, include
            only these q tables in each state's Monte Carlo payload.
        require_probability_kernel (bool): Require probability kernels for
            the optional ``P_total`` validity cut.

    Returns:
        tuple: ``211`` response data followed by ``322`` response data, each
        in the same ``(q_grid, S_list, inclinations, alpha_ref)`` format
        returned by :func:`load_cloud_data`.
    """

    cloud_211 = load_cloud_data(
        (2, 1, 1),
        results_dir=results_dir,
        required_q_values=required_q_values,
        selected_q_values=selected_q_values,
        require_probability_kernel=require_probability_kernel,
    )
    cloud_322 = load_cloud_data(
        (3, 2, 2),
        results_dir=results_dir,
        required_q_values=required_q_values,
        selected_q_values=selected_q_values,
        require_probability_kernel=require_probability_kernel,
    )
    if not np.array_equal(cloud_211[2], cloud_322[2]):
        raise ValueError("211 and 322 enhancement tables use different inclination grids")
    return (
        cloud_211[0],
        cloud_211[1],
        cloud_211[2],
        cloud_211[3],
        cloud_322[0],
        cloud_322[1],
        cloud_322[2],
        cloud_322[3],
    )


def _validate_probability_kernel_payload(cloud_tab_data: object) -> None:
    """Require probability rows in every modern cloud response array.

    Each orientation needs the kernel ``P_kernel=P_tot/q_ref^2``
    used for the cut ``q^2 P_kernel <= P_threshold``, following
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S23) and (S24).

    Args:
        cloud_tab_data (object): One-state or automatic two-state payload.

    Returns:
        None: Raises when any selected table lacks probability rows.
    """
    if cloud_tab_data is None:
        raise ValueError("require_p_low=True requires cloud_tab_data")
    groups = (
        ((cloud_tab_data[1], cloud_tab_data[2]), (cloud_tab_data[5], cloud_tab_data[6]))
        if len(cloud_tab_data) >= 8
        else ((cloud_tab_data[1], cloud_tab_data[2]),)
    )
    for data_list, inclinations in groups:
        n_orientations = len(inclinations)
        expected_rows = 1 + 2 * n_orientations
        for data in data_list:
            if np.asarray(data).shape[0] < expected_rows:
                raise ValueError(
                    "require_p_low=True needs enhancement tables containing "
                    "P_kernel; regenerate them with generate_enhancement.py"
                )


def prepare_cloud_choice_tab_data_legacy(
    results_dir: str | Path | None = None,
    required_q_values: tuple[float, ...] | None = (0.001, 0.1, 0.5, 1.0),
) -> tuple[
    np.ndarray,
    list[np.ndarray],
    np.ndarray,
    float,
    np.ndarray,
    list[np.ndarray],
    np.ndarray,
    float,
]:
    """Load both historical S-table states for an old/new rate comparison.

    Historical arrays tabulate a rescaled cross-section ratio
    ``S(xi) = (sigma_cloud/sigma_GW) alpha_ref^{10/7}
    (1+q)^{1/7}/q_c,ref^{2/7}``, where
    ``xi=w^2/[2q q_c,ref alpha_ref^2(1+q)]``. This older repository
    parameterization represents the focusing capture criterion in Khalaf
    et al. (arXiv:2609.12052v1), Eqs. (2), (4), and (S36).

    This is the legacy counterpart of :func:`prepare_cloud_choice_tab_data`.
    Supplying its return value together with ``legacy_cloud_wbar=True`` lets
    the q_c evolution select 211 or 322 while retaining the historical
    S-function cutoff calculation.

    Args:
        results_dir (str | Path | None): Directory containing historical S tables.
        required_q_values (tuple[float, ...] | None): Required mass-ratio values.

    Returns:
        tuple: Legacy 211 response data followed by legacy 322 response data.
    """
    cloud_211 = load_cloud_data_legacy(
        (2, 1, 1), results_dir=results_dir, required_q_values=required_q_values
    )
    cloud_322 = load_cloud_data_legacy(
        (3, 2, 2), results_dir=results_dir, required_q_values=required_q_values
    )
    if not np.array_equal(cloud_211[2], cloud_322[2]):
        raise ValueError("211 and 322 legacy S tables use different inclination grids")
    return (*cloud_211, *cloud_322)


def default_rate_cloud_qc_table_path(project_dir=None):
    """Locate the original table for explicit historical comparisons."""
    root=Path(project_dir)/"data/input/cloud" if project_dir is not None else CLOUD_INPUT_DIR
    return root/'qc_table_alpha_f_chi.npz'


def prepare_cloud_qc_tab_data(
    filename: str | Path | None = None,
    *,
    effective_time_points: int | None = None,
    eps_convention: str = 'auto',
):
    """Prepare a tagged MC payload with explicit cloud-fraction convention.

    The physical output is ``q_c(t)=mu N(t)/M(t)``.
    For ``eps_i=N/(G M_i^2)`` this means
    ``q_c=alpha_i^2 eps_i/alpha(t)`` (Khalaf et al.,
    arXiv:2609.12052v1, Eq. (S5)). For the current-mass convention
    ``eps=N/(G M(t)^2)``, the identity is ``q_c=alpha(t) eps``.

    A metadata-declared (or explicitly specified) eps convention uses physical
    qc=mu*N/M(t) without a further mass correction. Branch-aware interpolation
    retains both coupled modes, even when one starts below its own SR threshold.
    Refined legacy v2 and corrected v5 grids use their own growth branches.
    The corrected branch adjusts the onset for a one-particle seed at the
    queried black-hole mass before reading either occupation or the BH state.
    Physical grids retain all saved time knots; effective_time_points applies
    only to the legacy SR-warped reader. Untagged old files retain their old
    current-mass eps convention unless eps_convention is explicitly supplied.
    The last payload entry is 1 for physical qc and 0 for legacy alpha_i*eps.
    Supply a path or set CLOUD_CAPTURE_QC_TABLE. For a historical comparison
    pass default_rate_cloud_qc_table_path() and the archived response directory.
    """
    if filename is None:
        filename = os.environ.get("CLOUD_CAPTURE_QC_TABLE")
        if not filename:
            raise ValueError("Pass a cloud table path or set CLOUD_CAPTURE_QC_TABLE")
    path = Path(filename).expanduser().resolve()
    with np.load(path,allow_pickle=False) as data:
        declared='eps_convention' in data.files
    if eps_convention!='legacy' and (declared or eps_convention!='auto'):
        # Missing trajectories remain missing; nearest-row imputation can
        # replace a BH mass history with a different initial-alpha history.
        return load_physical_cloud_qc_table(
            path, eps_convention=eps_convention, fill_failed=False
        ).as_fast_rates_tuple()
    if eps_convention=='auto':
        warnings.warn('Cloud table has no eps normalization metadata; preserving legacy current-mass '
            'eps and SR-warped interpolation. Specify eps_convention explicitly to use the physical reader.',
            RuntimeWarning,stacklevel=2)
    return (*load_cloud_qc_numba_table(path,effective_time_points=effective_time_points),0)


def _coerce_cloud_qc_tab_data(cloud_qc_tab_data):
    """Accept True/path/dataclass/tuple forms for public Python APIs.

    Documentation notes:
    Parameters:
        cloud_qc_tab_data (Mapping[str, Any]): Cloud qc tab data used by this routine.
    Returns:
        Any: Result produced by ``_coerce_cloud_qc_tab_data``.
    """

    if cloud_qc_tab_data is True:
        return prepare_cloud_qc_tab_data()
    if isinstance(cloud_qc_tab_data, (str, Path)):
        return prepare_cloud_qc_tab_data(cloud_qc_tab_data)
    if hasattr(cloud_qc_tab_data,'as_fast_rates_tuple'):
        return cloud_qc_tab_data.as_fast_rates_tuple()
    if hasattr(cloud_qc_tab_data, "as_numba_tuple"):
        # Old callers may have prepared a metadata-declared physical table
        # through the legacy class. Recover its declared convention safely.
        source=getattr(cloud_qc_tab_data,'source_path',None)
        if source is not None:
            with np.load(source,allow_pickle=False) as data:
                declared='eps_convention' in data.files
            if declared:return prepare_cloud_qc_tab_data(source)
        cloud_qc_tab_data=cloud_qc_tab_data.as_numba_tuple()
    if cloud_qc_tab_data is not None and len(cloud_qc_tab_data) not in (8,11,12):
        raise ValueError('Use prepare_cloud_qc_tab_data or a tagged physical MC payload; '
                         'the seven-entry qc() payload does not include BH state')
    if cloud_qc_tab_data is not None and len(cloud_qc_tab_data)==12 and cloud_qc_tab_data[-1] not in (0,1):
        raise ValueError('Unknown cloud-fraction payload convention tag')
    return cloud_qc_tab_data


@njit(cache=not __package__)
def _cloud_evolution_at_age(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,
        log_alpha_axis,log_f_axis,chi_axis,time_axis_211,log_qc211,
        time_axis_322,log_qc322,qc_floor,log_tau_axis,alpha_state_grid,chi_state_grid,
        is_physical):
    """One MC read: physical qc211, qc322, evolved alpha, evolved spin, validity.

    The physical output is ``q_c(t)=mu N(t)/M(t)``.
    For ``eps_i=N/(G M_i^2)`` this means
    ``q_c=alpha_i^2 eps_i/alpha(t)`` (Khalaf et al.,
    arXiv:2609.12052v1, Eq. (S5)). For the current-mass convention
    ``eps=N/(G M(t)^2)``, the identity is ``q_c=alpha(t) eps``.

    All query parameters are INITIAL. Legacy reader output is alpha_i*eps,
    with eps=N/(G*M(t)^2), hence multiply by alpha(t)/alpha_i once.
    Metadata-aware payloads already contain mu*N/M(t): do not rescale again.
    """
    alpha_now=alpha_initial;chi_now=chi_initial
    if is_physical:
        alpha_now,chi_now,ok=cloud_state_physical_from_table(t_yr,mu_eV,alpha_initial,f_GeV,
            chi_initial,log_alpha_axis,log_f_axis,chi_axis,log_tau_axis,alpha_state_grid,chi_state_grid)
        if not ok:return 0.,0.,alpha_initial,chi_initial,False
        q211,ok1=cloud_qc_physical_from_table(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,211,
            log_alpha_axis,log_f_axis,chi_axis,log_tau_axis,log_qc211,log_qc322,qc_floor)
        q322,ok2=cloud_qc_physical_from_table(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,322,
            log_alpha_axis,log_f_axis,chi_axis,log_tau_axis,log_qc211,log_qc322,qc_floor)
        if not(ok1 and ok2):return 0.,0.,alpha_initial,chi_initial,False
        return q211,q322,alpha_now,chi_now,True
    if len(log_tau_axis)>0:
        alpha_now,chi_now,ok=cloud_state_from_table(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,
            log_alpha_axis,log_f_axis,chi_axis,log_tau_axis,alpha_state_grid,chi_state_grid)
        if not ok:return 0.,0.,alpha_initial,chi_initial,False
    q211=cloud_qc_from_table(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,1,
        log_alpha_axis,log_f_axis,chi_axis,time_axis_211,log_qc211,time_axis_322,log_qc322,qc_floor)
    q322=cloud_qc_from_table(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,2,
        log_alpha_axis,log_f_axis,chi_axis,time_axis_211,log_qc211,time_axis_322,log_qc322,qc_floor)
    ratio=alpha_now/alpha_initial if alpha_initial>0 else 0.
    return max(q211,0.)*ratio,max(q322,0.)*ratio,alpha_now,chi_now,True


@njit
def _cloud_response_covers_q(q, mode, automatic, single_q, q211, q322):
    """Check perturber/cloud-host q support without moving the cloud's label.

    The supported mass ratio is ``q=M_perturber/M_cloud-host``,
    as used in Khalaf et al. (arXiv:2609.12052v1), Eq. (S31).
    The table covers the query when ``q_min<=q<=q_max``.
    """
    grid = single_q
    if automatic:
        grid = q322 if mode == 322.0 else q211
    return len(grid) > 0 and grid[0] <= q <= grid[-1]


@njit
def peak_frequency_wen_source(Mtot, rho_p, e):
    """Source-frame Wen (2003) fit, with rho_p = rp/(GM/c^2).

    ``f_peak = c^3 (1+e)^{-0.3046}/[pi G Mtot rho_p^{3/2}]`` in Hz.
    This follows by substituting ``a=r_p/(1-e)`` into the Wen fit
    in Gondan et al. (arXiv:1711.09989v2), Eq. (58).
    """
    return ((1.0 + e)**(-0.3046) * PCINV_TO_HZ
            / (np.pi * GN_PC_MSUN * Mtot * rho_p**1.5))


@njit
def eccentric_detection_volume(full_volume, source_frequency, target_frequency,
                               cosmological, apply_detection_volume):
    """Restrict a horizon volume to the observed-frequency eccentric subset.

    Use ``f_obs=f_source/(1+z)``, so ``z_f=f_source/f_target-1``.
    The cosmological selection returns ``V_cut=min(V_full,V_eff(z_f))``
    for nonnegative ``z_f``. Without cosmological weighting the full
    weight is kept when ``f_source >= f_target``. This implements the
    frequency category in Khalaf et al. (arXiv:2609.12052v1),
    Eq. (S67), with distance/redshift conventions (S59) and (S64).
    """
    if source_frequency < target_frequency:
        return 0.0
    if not apply_detection_volume or not cosmological:
        return full_volume
    z_limit = source_frequency / target_frequency - 1.0
    if z_limit >= COSMOLOGY_ZMAX_CAP:
        return full_volume
    return min(full_volume, time_dilated_comoving_volume_lcdm_Mpc3(z_limit))


def _fallback_detector_asd(detector, distance_table, volume_table, *, require_identity=False):
    """Resolve the noise curve for direct reach outside one detector's tables.

    Loaded tables are identified by object identity in their process cache.
    Raw primary tables retain the historic active-noise convention.
    A distinct raw secondary table without a declared detector can be
    interpolated but cannot safely be used for a direct fallback.
    """
    names = set()
    for table, cache in ((distance_table, _DL2_CACHE), (volume_table, _VDET_COSMO_CACHE)):
        if table is not None:
            names.update(key[0] for key, loaded in cache.items() if table is loaded)
    if detector is not None:
        names.add(normalize_detector_name(detector))
    if len(names) > 1:
        raise ValueError("Detector name and loaded detector tables must agree")
    if not names:
        if require_identity:
            return np.empty(0), np.empty(0)
        if len(Sh_f) == 0:
            raise FileNotFoundError(_DEFAULT_ASD_MISSING)
        return Sh_f, Sh_h
    _, _, frequencies, amplitudes = _load_detector_noise(names.pop())
    return frequencies, amplitudes


@njit
def _rate_noise_arrays(enabled, primary, secondary, mirror_primary):
    """Keep detector globals out of both compiled Monte Carlo kernels.

    The public rate functions resolve the selected detector before dispatch.
    Intrinsic-only runs need no input files. Even their compiled fallback
    branches receive array tuples, so Numba cannot freeze a default ASD there.
    """
    if primary is None:
        if enabled:
            raise ValueError("Supply detector_asd to the private kernel or use the public rate API")
        primary = (np.empty(0), np.empty(0))
    if secondary is None:
        if enabled and not mirror_primary:
            raise ValueError("Supply detector_asd_et for an independent secondary detector")
        secondary = primary
    return primary, secondary


def _validate_rate_conventions(e0, e_goal, f_goal, Tobs, detection_volume,
                               tables, MBH_MIN, MBH_MAX, MSMBH_MIN, MSMBH_MAX,
                               beta, p0, xi):
    """Validate the supported population and detector conventions at the API."""
    values = [e0, e_goal, f_goal, Tobs, MBH_MIN, MBH_MAX,
              MSMBH_MIN, MSMBH_MAX, beta, p0, xi]
    if not np.all(np.isfinite(values)):
        raise ValueError("Rate parameters must be finite")
    if not 0.0 < MBH_MIN < MBH_MAX or not 0.0 < MSMBH_MIN < MSMBH_MAX:
        raise ValueError("Mass integration bounds must be positive and increasing")
    if not 0.0 < e_goal <= e0 < 1.0 or f_goal <= 0.0 or Tobs < 0.0:
        raise ValueError("Require 0 < e_goal <= e0 < 1, f_goal > 0 and Tobs >= 0")
    if p0 < 0.0 or xi < 0.0:
        raise ValueError("This cusp model requires p0 >= 0 and xi >= 0")
    if detection_volume and any(table is not None for table in tables):
        validate_detector_table_parameters(e0, Tobs)


@njit(parallel=True, fastmath=False)
def _detection_rate_Mtot_q_single(
                            Mtot: float,
                            q: float,
                            n: int = 1000000,
                            beta: float = 2.35,
                            e0: float = 0.99,
                            p0: float = MASS_SEGREGATION_P0_DEFAULT,
                            xi: float = RATE_XI_DEFAULT,
                            detection_volume: bool = True,
                            cosmological_volume: bool = True,
                            dL2_tab_data: object = None,
                            Vdet_cosmo_tab_data: object = None,
                            mu: float = 2e-13,
                            qc: float = 0.01,
                            cloud: bool = False,
                            cloud_tab_data: object = None,
                            Tobs: float = 0.0,
                            f_goal: float = 10.0,
                            e_goal: float = 0.1,
                            integrate_spins: bool = True,
                            Xi_min: float = XI_MIN_DEFAULT,
                            Xi_max: float = XI_MAX_DEFAULT,
                            cloud_m: int = 1,
                            cloud_f_GeV: float = 1e19,
                            cloud_qc_tab_data: object = None,
                            BH_age_yr: float = BH_AGE_YR_DEFAULT,
                            BH_age_distribution: int = BH_AGE_DISTRIBUTION_DEFAULT,
                            BH_age_min_yr: float = BH_AGE_MIN_YR_DEFAULT,
                            BH_age_max_yr: float = BH_AGE_MAX_YR_DEFAULT,
                            isotropic_inclinations: bool = True,
                            cloud_inclinations: object = CLOUD_INCLINATIONS_DEFAULT,
                            MBH_MIN: float = MBH_MIN_DEFAULT,
                            MBH_MAX: float = MBH_MAX_DEFAULT,
                            MSMBH_MIN: float = MSMBH_MIN,
                            MSMBH_MAX: float = MSMBH_MAX,
                            r_max_model: int = R_MAX_MODEL_POWER_LAW,
                            r_infl_A: float = R_INFL_A_DEFAULT,
                            r_infl_B: float = R_INFL_B_DEFAULT,
                            legacy_cloud_wbar: bool = False,
                            dL2_tab_data_et: object = None,
                            Vdet_cosmo_tab_data_et: object = None,
                            spin_distribution: int = SPIN_DISTRIBUTION_UNIFORM,
                            gaussian_spin_mean: float = GAUSSIAN_SPIN_MEAN_DEFAULT,
                            gaussian_spin_sigma: float = GAUSSIAN_SPIN_SIGMA_DEFAULT,
                            require_p_low: bool = False,
                            probability_threshold: float = 0.1,
                            allow_invalid_cloud_state: bool = False,
                            allow_cloud_q_extrapolation: bool = False,
    population_model: int = 0,
    population_age_gyr: float = 12.0,
    population_k: float = 0.00286,
    detector_asd=None,
    detector_asd_et=None,
    mirror_primary=False,
) -> DetectionRateResult:
    """Return differential rates and independent event-category rates.

    Write the method's inputs as ``Mtot0=m10+m20`` and ``q0=m20/m10``.
    Then ``m10=Mtot0/(1+q0)``, ``m20=q0 m10``, and the initial-mass
    Jacobian yields ``d^2R_C/(dMtot0 dq0) = Mtot0/(1+q0)^2
    integral d rho_p0 [d^3R_merg/(dm10 dm20 d rho_p0)] A_C``.
    A_C includes the category selection evaluated on the evolved orbit
    and the available detector volume when requested. An ordinary
    cosmological detector cut uses
    ``A_C=1_C integral_0^{z_max}(dV_C/dz) dz/(1+z)``. The eccentric cut
    restricts that volume to ``f_peak,source/(1+z) >= f_goal``.
    Units are M_sun^-1 Mpc^-3 yr^-1 for intrinsic channels, including when
    ``detection_volume=False``, and M_sun^-1 yr^-1 for detector-weighted rates.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S58), (S59), and (S67).
    For the change of variables see Gondan et al. (arXiv:1711.09989v2),
    Eqs. (B58) and (C11).

    Use the local density in initial-mass coordinates
    ``I = 8 pi^2 r_g^2 c r^2 n1(r) n2(r) P12(wbar)/(vmax wbar)``,
    over ``max(r_min,1,r_min,2)<=r<=r_0`` and
    ``10^{-7}<=wbar<=min(2,wbar_max)``. The cusp of species i is
    ``n_i(r)=B_i(m_i0) C_r,i r^{-a_i}``, with its own radial
    normalization. The mass coordinates, PDF ``F(m_i0)`` and migration
    factor ``zeta(m_i0)`` use initial masses. The migration abundance is
    ``B_i=2 k M_SMBH F(m_i0) zeta(m_i0)``. The evolved encounter masses
    set ``p_i=p0 M_i/MBH_MAX``, ``a_i=3/2+p_i``, ``r_min,i`` and the
    binary radius ``r_g=G(M_1+M_2)/c^2``. The dimensionless escape speed
    is ``vmax=sqrt(2 G M_SMBH/(c^2 r))``, and ``P12=C_v1 C_v2 U12``
    is the normalized relative-speed density. Each intrinsic event
    weight includes ``xi (dn_gal/dM_SMBH) I`` times its inverse proposal
    measure, with the mass differential kept in the initial coordinates.
    The host mass function is
    ``dn_gal/dM_SMBH=Phi_* (M_SMBH/M_*)^{-1.25} exp(-M_SMBH/M_*)``,
    with ``Phi_*=3.2e-11 Mpc^{-3} M_sun^{-1}`` and ``M_*=1.3e8 M_sun``.
    An ordinary detector category multiplies the weight by
    ``V_eff 1_C``. The eccentric category restricts the volume to
    redshifts satisfying ``f_peak,source/(1+z) >= f_goal``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S42)--(S49),
    (S52)--(S59), (S65), and (S67), with the initial-mass abundance
    option of Rasskazov & Kocsis (arXiv:1902.03242v2), Eqs. (5), (7),
    (18)--(23), and (30).

    The independent mass cuts are M1 > 20 Msun, M1 > 50 Msun, q < 0.5,
    q < 0.3, and q < 0.1.

    Args:
        Mtot (float): Initial binary total mass in solar masses.
        q (float): Initial binary mass ratio ``M2/M1 <= 1``.
        n (int): Total number of Monte Carlo draws across all batches.
        beta (float): Power-law index of the stellar-mass BH distribution.
        e0 (float): Initial orbital eccentricity.
        p0 (float): Mass-segregation strength.
        xi (float): Multiplicative variance correction.
        detection_volume (bool): Apply detector-volume weighting when true.
        detector_asd (tuple): Frequency and ASD arrays from the public rate
            API, required for detector weighting in this private kernel.
        detector_asd_et (tuple): Secondary curve when using a second detector.
        cosmological_volume (bool): Use the redshifted-mass cosmological
            volume integral instead of the Euclidean ``4*pi*dL^3/3`` volume.
        dL2_tab_data (object): Precomputed detector-distance interpolation grids.
        Vdet_cosmo_tab_data (object): Precomputed cosmological detector-volume grids.
        mu (float): Boson mass in electronvolts.
        qc (float): Cloud-to-primary mass ratio.
        cloud (bool): Include cloud-induced dissipation when true.
        cloud_tab_data (object): Precomputed cloud-response tables and metadata.
        Tobs (float): Observation time in years.
        f_goal (float): Target observed GW frequency in hertz.
        e_goal (float): Target orbital eccentricity.
        integrate_spins (bool): Sample the initial BH-spin distribution when true.
        spin_distribution (int): Numba selector for the initial-spin model.
        gaussian_spin_mean (float): Mean of the Gaussian spin prescription.
        gaussian_spin_sigma (float): Pre-truncation Gaussian dispersion.
        Xi_min (float): Minimum initial dimensionless BH spin.
        Xi_max (float): Maximum initial dimensionless BH spin.
        cloud_m (int): Cloud azimuthal quantum number used by the mass-evolution model.
        cloud_f_GeV (float): Self-interaction scale used by the ODE cloud table.
        cloud_qc_tab_data (object): Optional Numba payload from
            ``prepare_cloud_qc_tab_data`` for physical table-backed q_c evolution.
        BH_age_yr (float): Fixed primary-BH age in years.
        BH_age_distribution (int): Integer selector for the BH-age probability distribution.
        BH_age_min_yr (float): Minimum sampled primary-BH age in years.
        BH_age_max_yr (float): Maximum sampled primary-BH age in years.
        isotropic_inclinations (bool): Sample inclinations uniformly in cosine when true.
        cloud_inclinations (object): Inclinations corresponding to rows of the cloud-response table.
        MBH_MIN (float): Minimum stellar-mass BH mass in solar masses.
        MBH_MAX (float): Maximum stellar-mass BH mass in solar masses.
        MSMBH_MIN (float): Minimum central SMBH mass in solar masses.
        MSMBH_MAX (float): Maximum central SMBH mass in solar masses.
        r_max_model (int): Numba selector for the SMBH influence-radius model.
        r_infl_A (float): Power-law slope for the physical influence radius.
        r_infl_B (float): Power-law intercept ``log10(r_infl/pc)`` at ``1e8 Msun``.
        legacy_cloud_wbar (bool): Use historical S-table capture logic.

    Returns:
        DetectionRateResult: One Monte Carlo estimate at fixed total mass and mass ratio.
    """
    detector_asd, detector_asd_et = _rate_noise_arrays(
        detection_volume, detector_asd, detector_asd_et, mirror_primary
    )
    M1 = Mtot/(1+q)
    M2 = M1*q
    if M1>MBH_MAX or M1<MBH_MIN or M2>MBH_MAX or M2<MBH_MIN:
        return DetectionRateResult(
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        )
    # The fixed-(Mtot, q) inputs define the initial binary.  If a cloud forms,
    # we update the primary mass using alpha_current and then update Mtot and q
    # locally for that Monte Carlo draw, exactly as in detection_rate_tot.
    M1_initial = M1
    M2_initial = M2
    Mtot_initial = Mtot
    q_initial = q

    logrho_p0_min = np.log(8.0)
    logrho_p0_max = np.log(1e4)
    V_rho = (logrho_p0_max - logrho_p0_min)
    
    # Pre-tabulate or Interpolate dLmax_squared
    rho_grid = np.geomspace(8.0, 1e4, 24)
    dL2_grid = np.zeros(24)
    m_grid = np.zeros(0)
    r_grid = np.zeros(0)
    d_grid = np.zeros((0, 0))
    v_m_grid = np.zeros(0)
    v_q_grid = np.zeros(0)
    v_r_grid = np.zeros(0)
    v_grid = np.zeros((0, 0, 0))
    v_dl_grid = np.zeros((0, 0, 0))
    if Vdet_cosmo_tab_data is not None:
        v_m_grid = Vdet_cosmo_tab_data[0]
        v_q_grid = Vdet_cosmo_tab_data[1]
        v_r_grid = Vdet_cosmo_tab_data[2]
        v_grid = Vdet_cosmo_tab_data[3]
        v_dl_grid = Vdet_cosmo_tab_data[4]
    m_grid_et = np.zeros(0)
    r_grid_et = np.zeros(0)
    d_grid_et = np.zeros((0, 0))
    if dL2_tab_data_et is not None:
        m_grid_et = dL2_tab_data_et[0]
        r_grid_et = dL2_tab_data_et[1]
        d_grid_et = dL2_tab_data_et[2]
    v_m_grid_et = np.zeros(0)
    v_q_grid_et = np.zeros(0)
    v_r_grid_et = np.zeros(0)
    v_grid_et = np.zeros((0, 0, 0))
    v_dl_grid_et = np.zeros((0, 0, 0))
    if Vdet_cosmo_tab_data_et is not None:
        v_m_grid_et = Vdet_cosmo_tab_data_et[0]
        v_q_grid_et = Vdet_cosmo_tab_data_et[1]
        v_r_grid_et = Vdet_cosmo_tab_data_et[2]
        v_grid_et = Vdet_cosmo_tab_data_et[3]
        v_dl_grid_et = Vdet_cosmo_tab_data_et[4]

    if detection_volume:
        used_interpolation = False
        if dL2_tab_data is not None:
            m_grid, r_grid, d_grid = dL2_tab_data
            if (not cosmological_volume) and m_grid[0] <= Mtot <= m_grid[-1]:
                # Retain the original rho knots and interpolate only in mass here.
                rho_grid = r_grid
                dL2_grid = np.zeros(len(r_grid))
                for j in range(len(r_grid)):
                    dL2_grid[j] = interpolate_equal_mass_dL2(
                        Mtot, q, r_grid[j], m_grid, r_grid, d_grid
                    )
                used_interpolation = True
        
        if (not cosmological_volume) and not used_interpolation:
            dL2_grid = precompute_dL2_grid(
                M1, M2, e0, rho_grid, Tobs=Tobs, detector_asd=detector_asd
            )
    
    MStar = 1.3e8 # MSUN
    c0 = 3.2e-11 #Msun^-1 Mpc^-3
    Range_M = (MSMBH_MAX - MSMBH_MIN)
    
    total_rate = 0.0
    total_merger_rate = 0.0
    eccentric_rate = 0.0
    eccentric_merger_rate = 0.0
    near_smbh_rate = 0.0
    near_smbh_merger_rate = 0.0
    m1_gt20_rate = 0.0
    m1_gt20_merger_rate = 0.0
    m1_gt50_rate = 0.0
    m1_gt50_merger_rate = 0.0
    q_lt05_rate = 0.0
    q_lt05_merger_rate = 0.0
    q_lt03_rate = 0.0
    q_lt03_merger_rate = 0.0
    q_lt01_rate = 0.0
    q_lt01_merger_rate = 0.0
    total_rate_et = 0.0
    eccentric_rate_et = 0.0
    near_smbh_rate_et = 0.0
    m1_gt20_rate_et = 0.0
    m1_gt50_rate_et = 0.0
    q_lt05_rate_et = 0.0
    q_lt03_rate_et = 0.0
    q_lt01_rate_et = 0.0
    total_theta = 0.0
    eccentric_theta = 0.0
    near_smbh_theta = 0.0
    m1_gt20_theta = 0.0
    m1_gt50_theta = 0.0
    q_lt05_theta = 0.0
    q_lt03_theta = 0.0
    q_lt01_theta = 0.0
    m1_gt50_q_lt03_rate = 0.0
    m1_gt50_q_lt03_merger_rate = 0.0
    m1_gt50_q_lt03_theta = 0.0
    m1_gt50_q_lt03_rate_et = 0.0

    # Cloud setup for fixed Mtot-q.
    #
    # Old behavior: cloud_tab_data is one state, and cloud_m chooses whether
    # the q_c model is 211-like or 322-like.
    #
    # New table-driven behavior: cloud_tab_data contains both 211 and 322
    # response tables, while cloud_qc_tab_data gives q_c211(t) and q_c322(t).
    # For each sampled spin and age, the MC keeps the cloud only if at least
    # one q_c exceeds CLOUD_EXISTENCE_QC_THRESHOLD, then uses the larger q_c
    # and its matching S-state table.
    cloud_active = False
    auto_cloud_choice = False
    chi_ref = np.zeros(0)
    S_data_cloud = np.zeros((6, 300))
    chi_ref_211 = np.zeros(0)
    S_data_cloud_211 = np.zeros((6, 300))
    chi_ref_322 = np.zeros(0)
    S_data_cloud_322 = np.zeros((6, 300))
    alpha_initial = 0.0
    alpha_ref = 0.1
    alpha_ref_211 = 0.1
    alpha_ref_322 = 0.1
    q_tabu_arr = np.zeros(0)
    s_data_list = [np.zeros((6, 300))]
    q_tabu_arr_211 = np.zeros(0)
    s_data_list_211 = [np.zeros((6, 300))]
    q_tabu_arr_322 = np.zeros(0)
    s_data_list_322 = [np.zeros((6, 300))]
    qc_log_alpha_axis = np.zeros(0)
    qc_log_f_axis = np.zeros(0)
    qc_chi_axis = np.zeros(0)
    qc_time_axis_211 = np.zeros(0)
    qc_log_grid_211 = np.zeros((1, 1, 1, 1), dtype=np.float32)
    qc_time_axis_322 = np.zeros(0)
    qc_log_grid_322 = np.zeros((1, 1, 1, 1), dtype=np.float32)
    qc_floor_table = 1e-12
    qc_log_tau_axis = np.zeros(0)
    qc_alpha_state_grid = np.zeros((1, 1, 1, 1), dtype=np.float32)
    qc_chi_state_grid = np.zeros((1, 1, 1, 1), dtype=np.float32)
    qc_table_is_physical = False

    if cloud and cloud_tab_data is not None:
        alpha_initial = alpha_f(mu, M1_initial)
        if len(cloud_tab_data) >= 8:
            q_tabu_arr_211 = cloud_tab_data[0]
            s_data_list_211 = cloud_tab_data[1]
            alpha_ref_211 = cloud_tab_data[3]
            q_tabu_arr_322 = cloud_tab_data[4]
            s_data_list_322 = cloud_tab_data[5]
            alpha_ref_322 = cloud_tab_data[7]
            auto_cloud_choice = True
            cloud_active = True
        else:
            q_tabu_arr = cloud_tab_data[0]
            s_data_list = cloud_tab_data[1]
            if len(cloud_tab_data) >= 4:
                alpha_ref = cloud_tab_data[3]
            cloud_active = True

    if cloud_qc_tab_data is not None:
        qc_log_alpha_axis = cloud_qc_tab_data[0]
        qc_log_f_axis = cloud_qc_tab_data[1]
        qc_chi_axis = cloud_qc_tab_data[2]
        qc_time_axis_211 = cloud_qc_tab_data[3]
        qc_log_grid_211 = cloud_qc_tab_data[4]
        qc_time_axis_322 = cloud_qc_tab_data[5]
        qc_log_grid_322 = cloud_qc_tab_data[6]
        qc_floor_table = cloud_qc_tab_data[7]
        if len(cloud_qc_tab_data) >= 11:
            qc_log_tau_axis = cloud_qc_tab_data[8]
            qc_alpha_state_grid = cloud_qc_tab_data[9]
            qc_chi_state_grid = cloud_qc_tab_data[10]
        if len(cloud_qc_tab_data) >= 12:
            qc_table_is_physical = cloud_qc_tab_data[11] == 1

    # Missing input errors must propagate outside the Numba worker loop.
    if cloud_active and integrate_spins and spin_distribution == SPIN_DISTRIBUTION_GWTC5:
        _require_gwtc5_spin_distribution()
    invalid_cloud_states = 0
    unsupported_cloud_ratios = 0
    missing_secondary_asd = 0
    for i in prange(n):
        # The input Mtot and q are the INITIAL binary parameters.  Reset them
        # at the beginning of every draw, then let the cloud module update M1
        # before any capture-rate quantity depending on the binary masses is
        # evaluated.
        M1 = M1_initial
        M2 = M2_initial
        Mtot = Mtot_initial
        q = q_initial
        mass_updated_by_cloud = False
        Xi_1 = np.nan

        # CLOUD MODULE:
        # Sample cloud parameters and evaluate the cloud-induced dissipation if applicable.
        # I moved it up so that we can then use the updated M1
        # in the rest of the calculation (e.g., for the GW-only capture rate).
        alpha_current = alpha_initial
        qc_current = 0.0
        cloud_mode_1 = 0.0
        state_valid = True
        cloud_q_extrapolated = False

        if cloud_active:
            # this is the initial alpha
            BH_age_1_yr = sample_BH_age(
                BH_age_distribution,
                BH_age_yr,
                BH_age_min_yr,
                BH_age_max_yr,
            )
            if integrate_spins:
                Xi_1 = sample_initial_spin(
                    spin_distribution, Xi_min, Xi_max,
                    gaussian_spin_mean, gaussian_spin_sigma,
                )
                qc211_current = 0.0
                qc322_current = 0.0
                if len(qc_log_alpha_axis) > 0:
                    qc211_current, qc322_current, alpha_current, chi_current, state_valid = _cloud_evolution_at_age(
                        BH_age_1_yr, mu, alpha_initial, cloud_f_GeV, Xi_1,
                        qc_log_alpha_axis, qc_log_f_axis, qc_chi_axis,
                        qc_time_axis_211, qc_log_grid_211, qc_time_axis_322, qc_log_grid_322,
                        qc_floor_table, qc_log_tau_axis, qc_alpha_state_grid, qc_chi_state_grid,
                        qc_table_is_physical,
                    )

                if auto_cloud_choice and len(qc_log_alpha_axis) > 0:
                    # q_c is already mu*N/M(t), for both modern and legacy inputs.
                    # Cloud-existence and dominance rule:
                    # important logic:
                    # 1) if both states are below 1e-6, treat this MC draw as no
                    #    cloud and keep the GW-only capture bound;
                    # 2) otherwise use the state with the larger q_c and evaluate
                    #    the enhancement with that state's S_*.npz response table.
                    if qc211_current > CLOUD_EXISTENCE_QC_THRESHOLD or qc322_current > CLOUD_EXISTENCE_QC_THRESHOLD:
                        if qc322_current > qc211_current:
                            qc_current = qc322_current
                            cloud_mode_1 = 322.0
                        else:
                            qc_current = qc211_current
                            cloud_mode_1 = 211.0
                else:
                    if len(qc_log_alpha_axis) > 0:
                        qc_current = qc211_current if cloud_m == 1 else qc322_current
                    elif cloud_m == 1:
                        qc_current = qc_211(BH_age_1_yr, alpha_initial, mu, Xi_1)
                    else:
                        qc_current = qc_max(alpha_initial, cloud_m, Xi_1)
                    cloud_mode_1 = 211.0 if cloud_m == 1 else 322.0
            else:
                qc_current = qc
                cloud_mode_1 = 211.0 if cloud_m == 1 else 322.0

            # Evolved BH state is independent of surviving cloud occupation.
            evolved_mass = M1
            if state_valid and integrate_spins and len(qc_log_alpha_axis) > 0:
                evolved_mass = Mbh_f(alpha_current, mu)
                state_valid = np.isfinite(evolved_mass) and evolved_mass > 0.0
            if not state_valid:
                invalid_cloud_states += 1
                if not allow_invalid_cloud_state:
                    continue
                alpha_current = alpha_initial
                chi_current = Xi_1
                qc_current = 0.0
                qc211_current = 0.0
                qc322_current = 0.0
                cloud_mode_1 = 0.0
            if state_valid and integrate_spins and len(qc_log_alpha_axis) > 0:
                M1 = evolved_mass
                Mtot = M1 + M2
                q = M2 / M1
                mass_updated_by_cloud = True
            if qc_current > 0.0 and 0.005 <= alpha_current <= 0.2:
                if not _cloud_response_covers_q(
                    q, cloud_mode_1, auto_cloud_choice,
                    q_tabu_arr, q_tabu_arr_211, q_tabu_arr_322,
                ):
                    unsupported_cloud_ratios += 1
                    cloud_q_extrapolated = True
                    if not allow_cloud_q_extrapolation:
                        continue
                # Find the nearest tabulated mass-ratio response table for
                # the dominant state selected above.
                if auto_cloud_choice and cloud_mode_1 == 322.0:
                    min_dq = 1e30
                    idx_q = 0
                    for iq in range(len(q_tabu_arr_322)):
                        dq = abs(q_tabu_arr_322[iq] - q)
                        if dq < min_dq:
                            min_dq = dq
                            idx_q = iq
                    S_data_cloud = s_data_list_322[idx_q]
                    chi_ref = S_data_cloud[0]
                    alpha_ref = alpha_ref_322
                elif auto_cloud_choice:
                    min_dq = 1e30
                    idx_q = 0
                    for iq in range(len(q_tabu_arr_211)):
                        dq = abs(q_tabu_arr_211[iq] - q)
                        if dq < min_dq:
                            min_dq = dq
                            idx_q = iq
                    S_data_cloud = s_data_list_211[idx_q]
                    chi_ref = S_data_cloud[0]
                    alpha_ref = alpha_ref_211
                else:
                    min_dq = 1e30
                    idx_q = 0
                    for iq in range(len(q_tabu_arr)):
                        dq = abs(q_tabu_arr[iq] - q)
                        if dq < min_dq:
                            min_dq = dq
                            idx_q = iq
                    S_data_cloud = s_data_list[idx_q]
                    chi_ref = S_data_cloud[0]

        # Cloud-host labels remain physical; observations use sorted masses.
        M1_obs = max(M1, M2)
        M2_obs = min(M1, M2)
        q_obs = M2_obs / M1_obs

        # 1. Sample rho_p0 (Log-uniform)
        logrho_p0 = np.random.uniform(logrho_p0_min, logrho_p0_max)
        rho_p0 = np.exp(logrho_p0)
        drhodlogrho = rho_p0  # Jacobian for log-sampling

        # 2. Sample MSMBH (Uniform in physical range)
        MSMBH = np.random.uniform(MSMBH_MIN, MSMBH_MAX)
        dMSMBH_factor = c0 * (MSMBH/MStar)**(-1.25) * np.exp(-MSMBH/MStar) * xi

        # 3. Sample r/rG (Log-uniform strictly within physical bounds per SMBH)
        rmax_over_rG = _r_max_over_rG_SMBH_numba(
            MSMBH, r_max_model, r_infl_A, r_infl_B
        )
        rmin1_over_rG = _r_min_over_rG_SMBH_numba(
            M1, MSMBH, r_max_model, r_infl_A, r_infl_B
        )
        rmin2_over_rG = _r_min_over_rG_SMBH_numba(
            M2, MSMBH, r_max_model, r_infl_A, r_infl_B
        )
        rmin_over_rG = max(rmin1_over_rG, rmin2_over_rG)

        if rmax_over_rG <= rmin_over_rG:
            continue

        log_r_min_local = np.log(rmin_over_rG)
        log_r_max_local = np.log(rmax_over_rG)
        Range_logr_local = (log_r_max_local - log_r_min_local)

        u_r = np.random.uniform(log_r_min_local, log_r_max_local)
        r_over_rG = np.exp(u_r)
        dr_over_rG_over_u = r_over_rG  # Jacobian for log-sampling

        # 4. Sample wbar (Uniform strictly within physical bounds)
        vmax = np.sqrt(2 / r_over_rG)  # v/c
        wmax_GW = 2**(-7/4) * rho_p0**(-7/4) * c_eta(q)**(0.5)
        # The cloud enters the rate only through this fixed-rho velocity
        # boundary.  Do not multiply the integrand by an additional
        # cross-section enhancement: rho_p is already an integration variable.
        wbar_max_phys = wmax_GW / vmax

        if cloud_active:
            if qc_current > 0.0 and 0.005 <= alpha_current <= 0.2:
                if legacy_cloud_wbar:
                    wbar_max_phys = cloud_wbar_max_phys_legacy(
                        vmax, wmax_GW, q, alpha_current, qc_current,
                        chi_ref, S_data_cloud, isotropic_inclinations,
                        cloud_inclinations, alpha_ref,
                    )
                else:
                    wbar_max_phys = cloud_wbar_max_phys(
                        vmax, wmax_GW, q, alpha_current, qc_current,
                        rho_p0, chi_ref, S_data_cloud, isotropic_inclinations,
                        cloud_inclinations, alpha_ref,
                        require_p_low=require_p_low,
                        probability_threshold=probability_threshold,
                    )
        
        wbar_max_local = min(2.0, wbar_max_phys)
        
        w_min_phys = 1e-7
        if wbar_max_local <= w_min_phys:
            continue
            
        log_w_min = np.log(w_min_phys)
        log_w_max = np.log(wbar_max_local)
        u_w = np.random.uniform(log_w_min, log_w_max)
        wbar = np.exp(u_w)
        dwbar_jacobian = wbar 
        Range_wbar_local = (log_w_max - log_w_min)

        # --- Integrand Calculation ---
        if detection_volume:
            if cosmological_volume:
                VDMAX = -1.0
                if len(v_m_grid) > 0:
                    VDMAX, _ = interp_vdet_cosmo_table(
                        Mtot, q, rho_p0, v_m_grid, v_q_grid, v_r_grid, v_grid, v_dl_grid
                    )
                if VDMAX < 0.0:
                    VDMAX, _ = detection_volume_and_dLmax_Mpc(
                        M1, M2, q, rho_p0, e0, Tobs, True, m_grid, r_grid, d_grid, detector_asd
                    )
            else:
                if mass_updated_by_cloud:
                    if dL2_tab_data is not None and len(m_grid) > 0 and m_grid[0] <= Mtot <= m_grid[-1]:
                        dL2_interp = interpolate_equal_mass_dL2(
                            Mtot, q, rho_p0, m_grid, r_grid, d_grid
                        )
                    else:
                        dL2_interp = dLmax_squared(
                            M1, M2, rho_p0, e0, Tobs=Tobs, detector_asd=detector_asd
                        )
                else:
                    dL2_interp = interp_positive_loglog(rho_p0, rho_grid, dL2_grid)
                if dL2_interp <= 0:
                    VDMAX = 0.0
                else:
                    VDMAX = (4*np.pi/3) * (dL2_interp)**(1.5) # Mpc^3
            if mirror_primary:
                VDMAX_ET = VDMAX
            elif cosmological_volume:
                VDMAX_ET = -1.0
                if len(v_m_grid_et) > 0:
                    VDMAX_ET, _ = interp_vdet_cosmo_table(
                        Mtot, q, rho_p0,
                        v_m_grid_et, v_q_grid_et, v_r_grid_et,
                        v_grid_et, v_dl_grid_et,
                    )
                if VDMAX_ET < 0.0:
                    VDMAX_ET, _ = detection_volume_and_dLmax_Mpc(
                        M1, M2, q, rho_p0, e0, Tobs, True,
                        m_grid_et, r_grid_et, d_grid_et, detector_asd_et,
                    )
            else:
                VDMAX_ET, _ = detection_volume_and_dLmax_Mpc(
                    M1, M2, q, rho_p0, e0, Tobs, False,
                    m_grid_et, r_grid_et, d_grid_et, detector_asd_et,
                )
            if VDMAX_ET < 0.0:
                missing_secondary_asd += 1
                continue
        else:
            VDMAX = 1.0
            VDMAX_ET = 1.0
            
        drho_p0_factor = drhodlogrho

        p1 = p0 * M1/MBH_MAX
        p2 = p0 * M2/MBH_MAX
        alpha_bh_density_1 = 1.5 + p1
        alpha_bh_density_2 = 1.5 + p2

        
        # Populations normalize on their own supports; only encounters use
        # the common lower bound. The helper includes the finite alpha=3 limit.
        C1r = radial_normalization(alpha_bh_density_1, rmin1_over_rG, rmax_over_rG)
        C2r = radial_normalization(alpha_bh_density_2, rmin2_over_rG, rmax_over_rG)
        
        NBH = 2e4 * (MSMBH/4.3e6)
        # The user-selected IMF is defined before cloud evolution.
        FM1 = _normalized_bh_mass_pdf(M1_initial, beta, MBH_MIN, MBH_MAX)
        FM2 = _normalized_bh_mass_pdf(M2_initial, beta, MBH_MIN, MBH_MAX)
        n1 = r_over_rG**(-alpha_bh_density_1)
        n2 = r_over_rG**(-alpha_bh_density_2)
        
        Cvbar1 = velocity_normalization(alpha_bh_density_1)
        Cvbar2 = velocity_normalization(alpha_bh_density_2)
        C1 = Cvbar1 * C1r * FM1 * NBH
        C2 = Cvbar2 * C2r * FM2 * NBH
        
        pc_scale_3 = (GN_PC_MSUN * MSMBH)**3
        C1_phys = C1 / pc_scale_3
        C2_phys = C2 / pc_scale_3

        dr_factor = (8 * np.pi**2 * (GN_PC_MSUN * Mtot)**2 
                                    * dr_over_rG_over_u 
                                    * r_over_rG**2
                                    * pc_scale_3
                                    * C1_phys * C2_phys * n1 * n2 / vmax
                                    * PCINV_TO_INVYR
                        )
        
        F12 = relative_speed_kernel(wbar, p1, p2)
        dwbar_factor = 1/wbar * F12 if wbar > 0 else 0.0
        
        conversion_M1_M2_to_Mtot_q = Mtot_initial/(1+q_initial)**2
        
        # Local weight for this sample (removed mass ranges for differential rate)
        Weight_local = V_rho * Range_M * Range_logr_local * Range_wbar_local * dwbar_jacobian
        
        f_val = drho_p0_factor * dMSMBH_factor * dr_factor * dwbar_factor
        f_val *= population_pair_weight(
            M1_initial, M2_initial, MSMBH, rmax_over_rG * GN_PC_MSUN * MSMBH,
            population_model, population_age_gyr, population_k)
        f_val *= conversion_M1_M2_to_Mtot_q
        
        if math.isfinite(f_val):
            merger_val = f_val * Weight_local
            detection_val = merger_val * VDMAX
            detection_val_et = merger_val * VDMAX_ET
            total_merger_rate += merger_val
            total_rate += detection_val
            total_rate_et += detection_val_et
            total_theta += 1.0
            
            # Eccentricity check: is peak frequency reached BEFORE circularizing below e_goal?
            e_cut = max(e_goal, eLSO(rho_p0, e0))
            rhop_e_cut = rhop_evol(e_cut, rho_p0, e0)
            f_peak_cut = peak_frequency_wen_source(Mtot, rhop_e_cut, e_cut)
            if f_peak_cut >= f_goal:
                eccentric_merger_rate += merger_val
                eccentric_rate += merger_val * eccentric_detection_volume(
                    VDMAX, f_peak_cut, f_goal, cosmological_volume, detection_volume)
                eccentric_rate_et += merger_val * eccentric_detection_volume(
                    VDMAX_ET, f_peak_cut, f_goal, cosmological_volume, detection_volume)
                eccentric_theta += 1.0
            
            if r_over_rG <= 500.0:
                near_smbh_merger_rate += merger_val
                near_smbh_rate += detection_val
                near_smbh_rate_et += detection_val_et
                near_smbh_theta += 1.0

            if M1_obs > 20.0:
                m1_gt20_merger_rate += merger_val
                m1_gt20_rate += detection_val
                m1_gt20_rate_et += detection_val_et
                m1_gt20_theta += 1.0

            if M1_obs > 50.0:
                m1_gt50_merger_rate += merger_val
                m1_gt50_rate += detection_val
                m1_gt50_rate_et += detection_val_et
                m1_gt50_theta += 1.0

            if q_obs < 0.5:
                q_lt05_merger_rate += merger_val
                q_lt05_rate += detection_val
                q_lt05_rate_et += detection_val_et
                q_lt05_theta += 1.0

            if q_obs < 0.3:
                q_lt03_merger_rate += merger_val
                q_lt03_rate += detection_val
                q_lt03_rate_et += detection_val_et
                q_lt03_theta += 1.0

            if M1_obs > 50.0 and q_obs < 0.3:
                m1_gt50_q_lt03_merger_rate += merger_val
                m1_gt50_q_lt03_rate += detection_val
                m1_gt50_q_lt03_rate_et += detection_val_et
                m1_gt50_q_lt03_theta += 1.0

            if q_obs < 0.1:
                q_lt01_merger_rate += merger_val
                q_lt01_rate += detection_val
                q_lt01_rate_et += detection_val_et
                q_lt01_theta += 1.0

    # return rate and acceptance
    if missing_secondary_asd > 0:
        raise ValueError("Specify detector_et for secondary detector reach outside the supplied tables")
    if invalid_cloud_states > 0 and not allow_invalid_cloud_state:
        raise ValueError("Invalid cloud evolution state: extend/check the input table; no GW-only fallback was applied")
    if unsupported_cloud_ratios > 0 and not allow_cloud_q_extrapolation:
        raise ValueError("Cloud host mass ratio outside response-table coverage; extend the q grid before running")
    rate = total_rate / n
    rate_merger = total_merger_rate / n
    acceptance = total_theta / n
    ecc_rate = eccentric_rate / n
    ecc_rate_merger = eccentric_merger_rate / n
    ecc_acc = eccentric_theta / n
    near_rate = near_smbh_rate / n
    near_rate_merger = near_smbh_merger_rate / n
    near_acc = near_smbh_theta / n
    return DetectionRateResult(
        rate, rate_merger, acceptance,
        ecc_rate, ecc_rate_merger, ecc_acc,
        near_rate, near_rate_merger, near_acc,
        m1_gt20_rate / n, m1_gt20_merger_rate / n, m1_gt20_theta / n,
        m1_gt50_rate / n, m1_gt50_merger_rate / n, m1_gt50_theta / n,
        q_lt03_rate / n, q_lt03_merger_rate / n, q_lt03_theta / n,
        q_lt01_rate / n, q_lt01_merger_rate / n, q_lt01_theta / n,
        total_rate_et / n, eccentric_rate_et / n, near_smbh_rate_et / n,
        m1_gt20_rate_et / n, m1_gt50_rate_et / n,
        q_lt03_rate_et / n, q_lt01_rate_et / n,
        q_lt05_rate / n, q_lt05_merger_rate / n, q_lt05_theta / n,
        q_lt05_rate_et / n,
        m1_gt50_q_lt03_rate / n, m1_gt50_q_lt03_merger_rate / n,
        m1_gt50_q_lt03_theta / n, m1_gt50_q_lt03_rate_et / n,
    )


def _summarize_rate_batches(
    batch_results: list[DetectionRateResult],
    n_samples: int,
) -> DetectionRateEstimate:
    """Combine equal-sized independent batch estimates.

    For B equal-size batches with matching rate components ``R_b``,
    ``R_bar=sum_b R_b/B``, ``s_R^2=sum_b (R_b-R_bar)^2/(B-1)``,
    and ``SE(R_bar)=s_R/sqrt(B)``. These summarize the Monte Carlo
    integrals of Khalaf et al. (arXiv:2609.12052v1), Eqs. (S58)
    and (S65), as in the batch comparison accompanying Fig. S9.

    Args:
        batch_results (list[DetectionRateResult]): Rate results returned by independent Monte Carlo batches.
        n_samples (int): Total number of Monte Carlo samples.

    Returns:
        DetectionRateEstimate: Mean, batch spread, and standard error for all rate quantities.
    """
    values = np.asarray(batch_results, dtype=float)
    n_batches = len(batch_results)
    mean_values = np.mean(values, axis=0)

    if n_batches > 1:
        std_values = np.std(values, axis=0, ddof=1)
        stderr_values = std_values / np.sqrt(n_batches)
    else:
        # One batch cannot estimate sampling uncertainty; zero is misleading.
        std_values = np.full(values.shape[1], np.nan, dtype=float)
        stderr_values = np.full(values.shape[1], np.nan, dtype=float)

    return DetectionRateEstimate(
        mean=DetectionRateResult(*mean_values),
        batch_std=DetectionRateResult(*std_values),
        stderr=DetectionRateResult(*stderr_values),
        n_samples=n_samples,
        n_batches=n_batches,
        samples_per_batch=n_samples // n_batches,
    )


def _samples_per_batch(n: int, n_batches: int) -> int:
    """Validate equal Monte Carlo batches and return their sample count.

    Args:
        n (int): Total number of Monte Carlo samples.
        n_batches (int): Number of independent equal-sized batches.

    Returns:
        int: Samples per batch.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if n_batches <= 0:
        raise ValueError("n_batches must be positive")
    if n_batches > n:
        raise ValueError("n_batches cannot exceed n")
    if n % n_batches != 0:
        raise ValueError("n must be divisible by n_batches")
    return n // n_batches


def _sample_batches_to_dict(
    batch_samples: list[np.ndarray],
) -> dict[str, np.ndarray]:
    """Convert sample matrices from independent batches into named arrays.

    Args:
        batch_samples (list[np.ndarray]): Sample matrices ordered by batch.

    Returns:
        dict[str, np.ndarray]: Column-oriented event catalog with sample and
        batch identifiers.
    """
    if not batch_samples:
        return {}
    combined = np.concatenate(batch_samples, axis=0)
    samples: dict[str, np.ndarray] = {
        name: combined[:, index].copy()
        for index, name in enumerate(DETECTION_SAMPLE_FIELDS)
    }
    for name in SAMPLE_BOOLEAN_FIELDS:
        samples[name] = np.nan_to_num(samples[name], nan=0.0).astype(bool)
    samples["rejection_code"] = np.nan_to_num(
        samples["rejection_code"], nan=REJECTION_NONFINITE_WEIGHT
    ).astype(np.int16)
    samples["sample_id"] = np.arange(combined.shape[0], dtype=np.int64)
    samples["batch_id"] = np.concatenate(
        [
            np.full(matrix.shape[0], batch_id, dtype=np.int32)
            for batch_id, matrix in enumerate(batch_samples)
        ]
    )
    return samples


def detection_rate_Mtot_q(
    Mtot: float,
    q: float,
    n: int = 1000000,
    beta: float = 2.35,
    e0: float = 0.99,
    p0: float = MASS_SEGREGATION_P0_DEFAULT,
    xi: float = RATE_XI_DEFAULT,
    detection_volume: bool = True,
    cosmological_volume: bool = True,
    dL2_tab_data: object = None,
    Vdet_cosmo_tab_data: object = None,
    mu: float = 2e-13,
    qc: float = 0.01,
    cloud: bool = False,
    cloud_tab_data: object = None,
    Tobs: float = 0.0,
    f_goal: float = 10.0,
    e_goal: float = 0.1,
    integrate_spins: bool = True,
    Xi_min: float = XI_MIN_DEFAULT,
    Xi_max: float = XI_MAX_DEFAULT,
    cloud_m: int = 1,
    cloud_f_GeV: float = 1e19,
    cloud_qc_tab_data: object = None,
    BH_age_yr: float = BH_AGE_YR_DEFAULT,
    BH_age_distribution: int = BH_AGE_DISTRIBUTION_DEFAULT,
    BH_age_min_yr: float = BH_AGE_MIN_YR_DEFAULT,
    BH_age_max_yr: float = BH_AGE_MAX_YR_DEFAULT,
    isotropic_inclinations: bool = True,
    cloud_inclinations: object = CLOUD_INCLINATIONS_DEFAULT,
    MBH_MIN: float = MBH_MIN_DEFAULT,
    MBH_MAX: float = MBH_MAX_DEFAULT,
    MSMBH_MIN: float = MSMBH_MIN,
    MSMBH_MAX: float = MSMBH_MAX,
    r_max_model: str | int = R_MAX_MODEL_DEFAULT,
    r_infl_A: float | None = R_INFL_A_DEFAULT,
    r_infl_B: float | None = R_INFL_B_DEFAULT,
    n_batches: int = 1,
    legacy_cloud_wbar: bool = False,
    dL2_tab_data_et: object = None,
    Vdet_cosmo_tab_data_et: object = None,
    spin_distribution: str | int = SPIN_DISTRIBUTION_DEFAULT,
    gaussian_spin_mean: float = GAUSSIAN_SPIN_MEAN_DEFAULT,
    gaussian_spin_sigma: float = GAUSSIAN_SPIN_SIGMA_DEFAULT,
    require_p_low: bool = False,
    probability_threshold: float = 0.1,
    invalid_cloud_state_policy: str = "gw_only",
    cloud_response_q_policy: str = "nearest",
    population_model: str = "rasskazov",
    population_age_gyr: float = 12.0,
    population_k: float = 0.00286,
    detector: str | None = None,
    detector_et: str | None = None,
) -> DetectionRateEstimate:
    """Estimate differential rates, optionally with batch uncertainties.

    Write the method's inputs as ``Mtot0=m10+m20`` and ``q0=m20/m10``.
    Then ``m10=Mtot0/(1+q0)``, ``m20=q0 m10``, and the initial-mass
    Jacobian yields ``d^2R_C/(dMtot0 dq0) = Mtot0/(1+q0)^2
    integral d rho_p0 [d^3R_merg/(dm10 dm20 d rho_p0)] A_C``.
    A_C includes the category selection evaluated on the evolved orbit
    and the available detector volume when requested. An ordinary
    cosmological detector cut uses
    ``A_C=1_C integral_0^{z_max}(dV_C/dz) dz/(1+z)``. The eccentric cut
    restricts that volume to ``f_peak,source/(1+z) >= f_goal``.
    Units are M_sun^-1 Mpc^-3 yr^-1 for intrinsic channels, including when
    ``detection_volume=False``, and M_sun^-1 yr^-1 for detector-weighted rates.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S58), (S59), and (S67).
    For the change of variables see Gondan et al. (arXiv:1711.09989v2),
    Eqs. (B58) and (C11).

    ``n`` is the total sample count. ``batch_std`` is the sample standard
    deviation of the equal-sized batch means, and ``stderr`` is that standard
    deviation divided by ``sqrt(n_batches)``.

    Args:
        Mtot (float): Initial binary total mass in solar masses.
        q (float): Initial binary mass ratio ``m20/m10``.
        n (int): Total Monte Carlo draws across all batches.
        beta (float): Power-law index of the stellar-mass BH distribution.
        e0 (float): Initial orbital eccentricity.
        p0 (float): Mass-segregation strength.
        xi (float): Multiplicative variance correction.
        detection_volume (bool): Apply detector-volume weighting when true.
        cosmological_volume (bool): Use the redshifted-mass cosmological
            volume integral instead of the Euclidean ``4*pi*dL^3/3`` volume.
        dL2_tab_data (object): Precomputed detector-distance interpolation grids.
        Vdet_cosmo_tab_data (object): Precomputed cosmological detector-volume grids.
        detector (str | None): Primary ASD for direct reach. Loaded grids
            identify their detector automatically, or use the active ASD for raw grids.
        detector_et (str | None): Secondary ASD for direct reach. Set this
            for a distinct raw secondary table that may need a direct fallback.
        mu (float): Boson mass in electronvolts.
        qc (float): Cloud-to-primary mass ratio.
        cloud (bool): Include cloud-induced dissipation when true.
        cloud_tab_data (object): Precomputed cloud-response tables and metadata.
        Tobs (float): Observation time in years.
        f_goal (float): Target observed GW frequency in hertz.
        e_goal (float): Target orbital eccentricity.
        integrate_spins (bool): Sample the initial BH-spin distribution when true.
        spin_distribution (str | int): Initial-spin prescription: ``"uniform"``,
            ``"GWTC-5"``, or ``"gaussian"``.
        gaussian_spin_mean (float): Mean of the Gaussian spin prescription.
        gaussian_spin_sigma (float): Standard deviation of the Gaussian spin
            prescription before truncation to ``[Xi_min, Xi_max]``.
        Xi_min (float): Minimum initial dimensionless BH spin.
        Xi_max (float): Maximum initial dimensionless BH spin.
        cloud_m (int): Cloud azimuthal quantum number used by the mass-evolution model.
        cloud_f_GeV (float): Self-interaction scale used by the ODE cloud table.
        cloud_qc_tab_data (object): Optional Numba payload from
            ``prepare_cloud_qc_tab_data`` for physical table-backed q_c evolution.
        BH_age_yr (float): Fixed primary-BH age in years.
        BH_age_distribution (int): Integer selector for the BH-age probability distribution.
        BH_age_min_yr (float): Minimum sampled primary-BH age in years.
        BH_age_max_yr (float): Maximum sampled primary-BH age in years.
        isotropic_inclinations (bool): Sample inclinations uniformly in cosine when true.
        cloud_inclinations (object): Inclinations corresponding to rows of the cloud-response table.
        MBH_MIN (float): Minimum stellar-mass BH mass in solar masses.
        MBH_MAX (float): Maximum stellar-mass BH mass in solar masses.
        MSMBH_MIN (float): Minimum central SMBH mass in solar masses.
        MSMBH_MAX (float): Maximum central SMBH mass in solar masses.
        r_max_model (str | int): ``"power_law"`` (default) for the direct
            ``A,B`` influence-radius fit, or ``"m_sigma"`` for the historical
            prescription.
        r_infl_A (float | None): Slope in
            ``log10(r_infl/pc)=A*log10(M_SMBH/1e8 Msun)+B``.
        r_infl_B (float | None): Intercept in that physical-radius relation.
        n_batches (int): Number of independent Monte Carlo batches.
        legacy_cloud_wbar (bool): Use historical S-table capture logic.
        require_p_low (bool): Ignore cloud energy-kernel points whose total
            transition probability exceeds ``probability_threshold``.
        probability_threshold (float): Maximum accepted total transition probability.
        population_model (str): Default "rasskazov" includes initial abundance
            and migration enhancement; "fixed" selects the historical abundance.
        population_age_gyr (float): Migration age, default 12 Gyr.
        population_k (float): Initial abundance coefficient, default 0.00286/Msun.
        invalid_cloud_state_policy (str): ``"error"`` rejects uncovered evolution
            states. Default ``"gw_only"`` keeps initial masses and uses GW
            capture for those draws; this is an approximation.
        cloud_response_q_policy (str): ``"error"`` rejects active responses
            outside the q grid. Default ``"nearest"`` uses the nearest edge
            response, without changing the physical binary mass ratio.

    Returns:
        DetectionRateEstimate: Batched differential detection and merger-rate estimate.
    """
    population_selector = prepare_population(population_model, population_age_gyr, population_k)
    batch_size = _samples_per_batch(n, n_batches)
    if invalid_cloud_state_policy not in ("error", "gw_only"):
        raise ValueError("invalid_cloud_state_policy must be error or gw_only")
    if cloud_response_q_policy not in ("error", "nearest"):
        raise ValueError("cloud_response_q_policy must be error or nearest")
    _validate_rate_conventions(
        e0, e_goal, f_goal, Tobs, detection_volume,
        (dL2_tab_data, Vdet_cosmo_tab_data, dL2_tab_data_et, Vdet_cosmo_tab_data_et),
        MBH_MIN, MBH_MAX, MSMBH_MIN, MSMBH_MAX, beta, p0, xi,
    )
    if not np.isfinite(Mtot) or Mtot <= 0.0 or not np.isfinite(q) or not 0.0 < q <= 1.0:
        raise ValueError("Initial fixed coordinates require Mtot > 0 and 0 < q <= 1")
    _, spin_distribution_selector = _prepare_spin_distribution(spin_distribution)
    if spin_distribution_selector == SPIN_DISTRIBUTION_GAUSSIAN:
        _validate_gaussian_spin_parameters(gaussian_spin_mean, gaussian_spin_sigma)
    _, r_max_model_selector, r_infl_A_value, r_infl_B_value = (
        _prepare_r_max_model_parameters(r_max_model, r_infl_A, r_infl_B)
    )
    # Preserve old notebook calls: when no ET payload is supplied, the added
    # ET fields mirror the primary detector. Production dual-detector scans
    # pass the detector-specific ET tables explicitly.
    mirror_primary = (
        detector_et is None
        and (dL2_tab_data_et is None or dL2_tab_data_et is dL2_tab_data)
        and (Vdet_cosmo_tab_data_et is None or Vdet_cosmo_tab_data_et is Vdet_cosmo_tab_data)
    )
    if mirror_primary:
        dL2_tab_data_et = dL2_tab_data
        Vdet_cosmo_tab_data_et = Vdet_cosmo_tab_data
    detector_asd = detector_asd_et = None
    if detection_volume:
        detector_asd = _fallback_detector_asd(detector, dL2_tab_data, Vdet_cosmo_tab_data)
        detector_asd_et = detector_asd if mirror_primary else _fallback_detector_asd(
            detector_et, dL2_tab_data_et, Vdet_cosmo_tab_data_et, require_identity=True,
        )
    cloud_qc_tab_data = _coerce_cloud_qc_tab_data(cloud_qc_tab_data)
    if not 0.0 < probability_threshold <= 1.0:
        raise ValueError("probability_threshold must lie in (0, 1]")
    if legacy_cloud_wbar and require_p_low:
        raise ValueError("require_p_low is unavailable with legacy_cloud_wbar")
    if legacy_cloud_wbar and cloud:
        if cloud_tab_data is None:
            raise ValueError(
                "legacy_cloud_wbar=True requires cloud_tab_data from "
                "load_cloud_data_legacy"
            )
    if cloud and cloud_qc_tab_data is not None and cloud_tab_data is None:
        cloud_tab_data = prepare_cloud_choice_tab_data(
            require_probability_kernel=require_p_low
        )
    if cloud and cloud_tab_data is None:
        raise ValueError("cloud=True requires explicit cloud response input tables")
    if cloud and (not np.isfinite(mu) or mu <= 0.0):
        raise ValueError("Cloud boson mass mu must be finite and positive")
    if cloud and require_p_low:
        _validate_probability_kernel_payload(cloud_tab_data)
    if cloud_tab_data is not None and len(cloud_tab_data) >= 3:
        cloud_inclinations = np.asarray(cloud_tab_data[2], dtype=float)
    results = [
        _detection_rate_Mtot_q_single(
            Mtot=Mtot, q=q, n=batch_size, beta=beta, e0=e0, p0=p0,
            xi=xi, detection_volume=detection_volume,
            cosmological_volume=cosmological_volume,
            dL2_tab_data=dL2_tab_data,
            Vdet_cosmo_tab_data=Vdet_cosmo_tab_data,
            mu=mu, qc=qc, cloud=cloud,
            cloud_tab_data=cloud_tab_data, Tobs=Tobs, f_goal=f_goal,
            e_goal=e_goal, integrate_spins=integrate_spins,
            spin_distribution=spin_distribution_selector,
            gaussian_spin_mean=gaussian_spin_mean,
            gaussian_spin_sigma=gaussian_spin_sigma,
            Xi_min=Xi_min, Xi_max=Xi_max, cloud_m=cloud_m,
            cloud_f_GeV=cloud_f_GeV, cloud_qc_tab_data=cloud_qc_tab_data,
            BH_age_yr=BH_age_yr,
            BH_age_distribution=BH_age_distribution,
            BH_age_min_yr=BH_age_min_yr,
            BH_age_max_yr=BH_age_max_yr,
            isotropic_inclinations=isotropic_inclinations,
            cloud_inclinations=cloud_inclinations,
            MBH_MIN=MBH_MIN, MBH_MAX=MBH_MAX,
            MSMBH_MIN=MSMBH_MIN, MSMBH_MAX=MSMBH_MAX,
            r_max_model=r_max_model_selector,
            r_infl_A=r_infl_A_value,
            r_infl_B=r_infl_B_value,
            legacy_cloud_wbar=legacy_cloud_wbar,
            require_p_low=require_p_low,
            probability_threshold=probability_threshold,
            population_model=population_selector,
            population_age_gyr=population_age_gyr,
            population_k=population_k,
            allow_invalid_cloud_state=(invalid_cloud_state_policy == "gw_only"),
            allow_cloud_q_extrapolation=(cloud_response_q_policy == "nearest"),
            dL2_tab_data_et=dL2_tab_data_et,
            Vdet_cosmo_tab_data_et=Vdet_cosmo_tab_data_et,
            detector_asd=detector_asd, detector_asd_et=detector_asd_et,
            mirror_primary=mirror_primary,
        )
        for _ in range(n_batches)
    ]
    return _summarize_rate_batches(results, n)


def detection_rate_tot_legacy(
    n: int = 1000000,
    beta: float = 2.35,
    e0: float = 0.99,
    p0: float = MASS_SEGREGATION_P0_DEFAULT,
    xi: float = RATE_XI_DEFAULT,
    detection_volume: bool = True,
    cosmological_volume: bool = True,
    dL2_tab_data: object = None,
    Vdet_cosmo_tab_data: object = None,
    mu: float = 2e-13,
    qc: float = 0.01,
    cloud: bool = False,
    cloud_tab_data: object = None,
    Tobs: float = 0.0,
    f_goal: float = 10.0,
    e_goal: float = 0.1,
    integrate_spins: bool = True,
    Xi_min: float = XI_MIN_DEFAULT,
    Xi_max: float = XI_MAX_DEFAULT,
    cloud_m: int = 1,
    cloud_f_GeV: float = 1e19,
    cloud_qc_tab_data: object = None,
    BH_age_yr: float = BH_AGE_YR_DEFAULT,
    BH_age_distribution: int = BH_AGE_DISTRIBUTION_DEFAULT,
    BH_age_min_yr: float = BH_AGE_MIN_YR_DEFAULT,
    BH_age_max_yr: float = BH_AGE_MAX_YR_DEFAULT,
    isotropic_inclinations: bool = True,
    cloud_inclinations: object = CLOUD_INCLINATIONS_DEFAULT,
    MBH_MIN: float = MBH_MIN_DEFAULT,
    MBH_MAX: float = MBH_MAX_DEFAULT,
    MSMBH_MIN: float = MSMBH_MIN,
    MSMBH_MAX: float = MSMBH_MAX,
    r_max_model: str | int = R_MAX_MODEL_DEFAULT,
    r_infl_A: float | None = R_INFL_A_DEFAULT,
    r_infl_B: float | None = R_INFL_B_DEFAULT,
    n_batches: int = 1,
    return_samples: bool = False,
    legacy_cloud_wbar: bool = False,
    dL2_tab_data_et: object = None,
    Vdet_cosmo_tab_data_et: object = None,
    spin_distribution: str | int = SPIN_DISTRIBUTION_DEFAULT,
    gaussian_spin_mean: float = GAUSSIAN_SPIN_MEAN_DEFAULT,
    gaussian_spin_sigma: float = GAUSSIAN_SPIN_SIGMA_DEFAULT,
    require_p_low: bool = True,
    probability_threshold: float = 0.1,
    invalid_cloud_state_policy: str = "gw_only",
    cloud_response_q_policy: str = "nearest",
    population_model: str = "rasskazov",
    population_age_gyr: float = 12.0,
    population_k: float = 0.00286,
    _importance_sampling: bool = False,
    _velocity_nodes: int = 4,
    _mass_strata: int = 10,
    detector: str | None = None,
    detector_et: str | None = None,
) -> DetectionRateEstimate | tuple[DetectionRateEstimate, dict[str, np.ndarray]]:
    """Estimate total rates, optionally with batch uncertainties.

    The target integral is ``R_C = integral_{m20<=m10} dm10 dm20
    d rho_p0 [d^3R_merg/(dm10 dm20 d rho_p0)] A_C``, where the host
    integration includes ``xi dn_gal/dM_SMBH``. Here ``A_C=1_C`` for
    intrinsic rates and ``A_C=1_C V_eff`` for ordinary detector cuts.
    In the cosmological model ``V_eff=integral_0^{z_max}(dV_C/dz) dz/(1+z)``.
    The eccentric detector channel restricts that integral to
    ``f_peak,source/(1+z) >= f_goal``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S56), (S58), (S59),
    (S65), and (S67).

    The legacy estimator averages
    ``W_i=I_i (Delta log(rho) Delta M_SMBH Delta log(r)
    Delta log(wbar) Delta m10 Delta m20) wbar_i``,
    where ``I_i`` already includes the log-radius and log-pericenter
    Jacobians and the selected detector/category weight.

    ``n`` is the total sample count. ``batch_std`` is the sample standard
    deviation of the equal-sized batch means, and ``stderr`` is that standard
    deviation divided by ``sqrt(n_batches)``.

    Args:
        n (int): Total number of Monte Carlo draws across all batches.
        beta (float): Power-law index of the stellar-mass BH distribution.
        e0 (float): Initial orbital eccentricity.
        p0 (float): Mass-segregation strength.
        xi (float): Multiplicative variance correction.
        detection_volume (bool): Apply detector-volume weighting when true.
        cosmological_volume (bool): Use the redshifted-mass cosmological
            volume integral instead of the Euclidean ``4*pi*dL^3/3`` volume.
        dL2_tab_data (object): Precomputed detector-distance interpolation grids.
        Vdet_cosmo_tab_data (object): Precomputed cosmological detector-volume grids.
        detector (str | None): Primary ASD for direct reach. Loaded grids
            identify their detector automatically, or use the active ASD for raw grids.
        detector_et (str | None): Secondary ASD for direct reach. Set this
            for a distinct raw secondary table that may need a direct fallback.
        mu (float): Boson mass in electronvolts.
        qc (float): Cloud-to-primary mass ratio.
        cloud (bool): Include cloud-induced dissipation when true.
        cloud_tab_data (object): Precomputed cloud-response tables and metadata.
        Tobs (float): Observation time in years.
        f_goal (float): Target observed GW frequency in hertz.
        e_goal (float): Target orbital eccentricity.
        integrate_spins (bool): Sample the initial BH-spin distribution when true.
        spin_distribution (str | int): Initial-spin prescription: ``"uniform"``,
            ``"GWTC-5"``, or ``"gaussian"``.
        gaussian_spin_mean (float): Mean of the Gaussian spin prescription.
        gaussian_spin_sigma (float): Standard deviation of the Gaussian spin
            prescription before truncation to ``[Xi_min, Xi_max]``.
        Xi_min (float): Minimum initial dimensionless BH spin.
        Xi_max (float): Maximum initial dimensionless BH spin.
        cloud_m (int): Cloud azimuthal quantum number used by the mass-evolution model.
        cloud_f_GeV (float): Self-interaction scale used by the ODE cloud table.
        cloud_qc_tab_data (object): Optional Numba payload from
            ``prepare_cloud_qc_tab_data`` for physical table-backed q_c evolution.
        BH_age_yr (float): Fixed primary-BH age in years.
        BH_age_distribution (int): Integer selector for the BH-age probability distribution.
        BH_age_min_yr (float): Minimum sampled primary-BH age in years.
        BH_age_max_yr (float): Maximum sampled primary-BH age in years.
        isotropic_inclinations (bool): Sample inclinations uniformly in cosine when true.
        cloud_inclinations (object): Inclinations corresponding to rows of the cloud-response table.
        MBH_MIN (float): Minimum stellar-mass BH mass in solar masses.
        MBH_MAX (float): Maximum stellar-mass BH mass in solar masses.
        MSMBH_MIN (float): Minimum central SMBH mass in solar masses.
        MSMBH_MAX (float): Maximum central SMBH mass in solar masses.
        r_max_model (str | int): ``"power_law"`` (default) for the direct
            ``A,B`` influence-radius fit, or ``"m_sigma"`` for the historical
            prescription.
        r_infl_A (float | None): Slope in
            ``log10(r_infl/pc)=A*log10(M_SMBH/1e8 Msun)+B``.
        r_infl_B (float | None): Intercept in that physical-radius relation.
        n_batches (int): Number of independent Monte Carlo batches.
        return_samples (bool): Return all attempted event draws when true.
        legacy_cloud_wbar (bool): Use historical S-table capture logic.
        require_p_low (bool): Ignore cloud energy-kernel points whose total
            transition probability exceeds ``probability_threshold``.
        probability_threshold (float): Maximum accepted total transition probability.
        population_model (str): Default "rasskazov" includes initial abundance
            and migration enhancement; "fixed" selects the historical abundance.
        population_age_gyr (float): Migration age, default 12 Gyr.
        population_k (float): Initial abundance coefficient, default 0.00286/Msun.
        invalid_cloud_state_policy (str): ``"error"`` rejects uncovered evolution
            states. Default ``"gw_only"`` keeps initial masses and uses GW
            capture for those draws; this is an approximation.
        cloud_response_q_policy (str): ``"error"`` rejects active responses
            outside the q grid. Default ``"nearest"`` uses the nearest edge
            response, without changing the physical binary mass ratio. With
            ``return_samples=True``, both approximations have per-draw flags.

    Returns:
        DetectionRateEstimate | tuple[DetectionRateEstimate, dict[str, np.ndarray]]:
        Batched estimate, optionally paired with the event catalog.
    """
    population_selector = prepare_population(population_model, population_age_gyr, population_k)
    batch_size = _samples_per_batch(n, n_batches)
    if _importance_sampling:
        if int(_mass_strata) != _mass_strata or _mass_strata < 1 or batch_size % (_mass_strata**2):
            raise ValueError("Each batch must contain a multiple of mass_strata**2 draws")
        if int(_velocity_nodes) != _velocity_nodes or _velocity_nodes < 4:
            raise ValueError("velocity_nodes must be an integer >= 4")
        nodes, weights = np.polynomial.legendre.leggauss(_velocity_nodes)
        velocity_nodes = (nodes + 1.0) / 2.0
        velocity_weights = weights / 2.0
    else:
        velocity_nodes = np.empty(0)
        velocity_weights = np.empty(0)
    if invalid_cloud_state_policy not in ("error", "gw_only"):
        raise ValueError("invalid_cloud_state_policy must be error or gw_only")
    if cloud_response_q_policy not in ("error", "nearest"):
        raise ValueError("cloud_response_q_policy must be error or nearest")
    _validate_rate_conventions(
        e0, e_goal, f_goal, Tobs, detection_volume,
        (dL2_tab_data, Vdet_cosmo_tab_data, dL2_tab_data_et, Vdet_cosmo_tab_data_et),
        MBH_MIN, MBH_MAX, MSMBH_MIN, MSMBH_MAX, beta, p0, xi,
    )
    _, spin_distribution_selector = (
        _prepare_spin_distribution(spin_distribution)
    )
    if spin_distribution_selector == SPIN_DISTRIBUTION_GAUSSIAN:
        _validate_gaussian_spin_parameters(gaussian_spin_mean, gaussian_spin_sigma)
    _, r_max_model_selector, r_infl_A_value, r_infl_B_value = (
        _prepare_r_max_model_parameters(r_max_model, r_infl_A, r_infl_B)
    )
    # Keep historical calls valid. A dual-detector production run supplies
    # explicit ET-D tables; otherwise the appended fields mirror the primary
    # detector rather than triggering hidden table generation.
    mirror_primary = (
        detector_et is None
        and (dL2_tab_data_et is None or dL2_tab_data_et is dL2_tab_data)
        and (Vdet_cosmo_tab_data_et is None or Vdet_cosmo_tab_data_et is Vdet_cosmo_tab_data)
    )
    if mirror_primary:
        dL2_tab_data_et = dL2_tab_data
        Vdet_cosmo_tab_data_et = Vdet_cosmo_tab_data
    detector_asd = detector_asd_et = None
    if detection_volume:
        detector_asd = _fallback_detector_asd(detector, dL2_tab_data, Vdet_cosmo_tab_data)
        detector_asd_et = detector_asd if mirror_primary else _fallback_detector_asd(
            detector_et, dL2_tab_data_et, Vdet_cosmo_tab_data_et, require_identity=True,
        )
    cloud_qc_tab_data = _coerce_cloud_qc_tab_data(cloud_qc_tab_data)
    if not 0.0 < probability_threshold <= 1.0:
        raise ValueError("probability_threshold must lie in (0, 1]")
    if legacy_cloud_wbar and require_p_low:
        raise ValueError("require_p_low is unavailable with legacy_cloud_wbar")
    if legacy_cloud_wbar and cloud:
        if cloud_tab_data is None:
            raise ValueError(
                "legacy_cloud_wbar=True requires cloud_tab_data from "
                "load_cloud_data_legacy"
            )
    if cloud and cloud_qc_tab_data is not None and cloud_tab_data is None:
        cloud_tab_data = prepare_cloud_choice_tab_data(
            require_probability_kernel=require_p_low
        )
    if cloud and cloud_tab_data is None:
        raise ValueError("cloud=True requires explicit cloud response input tables")
    if cloud and (not np.isfinite(mu) or mu <= 0.0):
        raise ValueError("Cloud boson mass mu must be finite and positive")
    if cloud and require_p_low:
        _validate_probability_kernel_payload(cloud_tab_data)
    if cloud_tab_data is not None and len(cloud_tab_data) >= 3:
        cloud_inclinations = np.asarray(cloud_tab_data[2], dtype=float)
    batch_outputs = [
        _detection_rate_tot_single(
            importance_sampling=_importance_sampling,
            velocity_nodes=velocity_nodes, velocity_weights=velocity_weights,
            mass_strata=_mass_strata,
            n=batch_size, beta=beta, e0=e0, p0=p0, xi=xi,
            detection_volume=detection_volume,
            cosmological_volume=cosmological_volume,
            dL2_tab_data=dL2_tab_data,
            Vdet_cosmo_tab_data=Vdet_cosmo_tab_data,
            mu=mu, qc=qc, cloud=cloud, cloud_tab_data=cloud_tab_data,
            Tobs=Tobs, f_goal=f_goal, e_goal=e_goal,
            integrate_spins=integrate_spins,
            spin_distribution=spin_distribution_selector,
            gaussian_spin_mean=gaussian_spin_mean,
            gaussian_spin_sigma=gaussian_spin_sigma,
            Xi_min=Xi_min, Xi_max=Xi_max,
            cloud_m=cloud_m, cloud_f_GeV=cloud_f_GeV,
            cloud_qc_tab_data=cloud_qc_tab_data, BH_age_yr=BH_age_yr,
            BH_age_distribution=BH_age_distribution,
            BH_age_min_yr=BH_age_min_yr,
            BH_age_max_yr=BH_age_max_yr,
            isotropic_inclinations=isotropic_inclinations,
            cloud_inclinations=cloud_inclinations,
            MBH_MIN=MBH_MIN, MBH_MAX=MBH_MAX,
            MSMBH_MIN=MSMBH_MIN, MSMBH_MAX=MSMBH_MAX,
            r_max_model=r_max_model_selector,
            r_infl_A=r_infl_A_value,
            r_infl_B=r_infl_B_value,
            collect_samples=return_samples,
            legacy_cloud_wbar=legacy_cloud_wbar,
            require_p_low=require_p_low,
            probability_threshold=probability_threshold,
            population_model=population_selector,
            population_age_gyr=population_age_gyr,
            population_k=population_k,
            allow_invalid_cloud_state=(invalid_cloud_state_policy == "gw_only"),
            allow_cloud_q_extrapolation=(cloud_response_q_policy == "nearest"),
            dL2_tab_data_et=dL2_tab_data_et,
            Vdet_cosmo_tab_data_et=Vdet_cosmo_tab_data_et,
            detector_asd=detector_asd, detector_asd_et=detector_asd_et,
            mirror_primary=mirror_primary,
        )
        for _ in range(n_batches)
    ]
    estimate = _summarize_rate_batches(
        [output[0] for output in batch_outputs], n
    )
    if not return_samples:
        return estimate
    samples = _sample_batches_to_dict([output[1] for output in batch_outputs])
    return estimate, samples


@njit(fastmath=True)
def precompute_dL2_grid_seq(M1, M2, e0, rho_grid, Tobs=0.0, detector_asd=None):
    """Evaluate squared luminosity-distance reach over a grid sequentially.

    ``D_j^2=D_max^2(M1,M2,rho_grid[j];z=0,e0,Tobs)``, in Mpc^2.
    O'Leary et al. (arXiv:0807.2638v2), Eqs. (24) and (55), and
    Gondan et al. (arXiv:1711.09989v2), Eq. (C5).

    Args:
        M1 (float): Primary BH mass in solar masses.
        M2 (float): Secondary BH mass in solar masses.
        e0 (float): Initial orbital eccentricity.
        rho_grid (np.ndarray): Dimensionless pericenter grid.
        Tobs (float): Observation time in years.

    Returns:
        np.ndarray: Squared detector-distance reach on ``rho_grid``.
    """
    n_grid = len(rho_grid)
    dL2_grid = np.zeros(n_grid)
    for j in range(n_grid):
        dL2_grid[j] = dLmax_squared(
            M1, M2, rho_grid[j], e0, Tobs=Tobs, detector_asd=detector_asd
        )
    return dL2_grid



@njit(cache=not __package__)
def _integrated_capture_speed(lower, upper, p1, p2, nodes, weights):
    """Integral of F12(w)/w with the production lower cut; split at w=1.

    ``Q=integral_{lower}^{upper} d wbar U12(wbar;p1,p2)/wbar``,
    evaluated by Gauss-Legendre quadrature after splitting at one.
    ``U12`` lacks the factors ``C_v1 C_v2``, which the rate caller adds.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S46), (S49), and (S53).
    """
    result = 0.0
    for part in range(2):
        lo = lower if part == 0 else max(lower, 1.0)
        hi = min(upper, 1.0) if part == 0 else upper
        if hi <= lo:
            continue
        for j in range(len(nodes)):
            speed = lo + (hi - lo) * nodes[j]
            result += (hi - lo) * weights[j] * relative_speed_kernel(speed, p1, p2) / speed
    return result


def merger_rate_tot(
    n=1_000_000, *, n_batches=20, velocity_nodes=4, mass_strata=10,
    return_samples=False, **parameters,
):
    """Intrinsic-only wrapper around the default stratified rate estimator.

    ``R_merg = integral_{m20<=m10} dm10 dm20 d rho_p0
    dM_SMBH xi (dn_gal/dM_SMBH) d^3Gamma/(dm10 dm20 d rho_p0)``,
    in Mpc^-3 yr^-1. The mass domain is the ordered initial-mass
    triangle. Khalaf et al. (arXiv:2609.12052v1), Eqs. (S53), (S54),
    and (S58); the mass limits are the same as in Eq. (S65).

    Integrates F12(w)/w by Gauss-Legendre quadrature, samples host mass
    log-uniformly with its exact inverse-density weight, and stratifies the
    original ordered mass triangle in two unit coordinates. Independent complete
    batches provide the MC standard error, which excludes quadrature bias.
    Compare velocity_nodes=4/8/32 before relying on precision claims.

    Returned catalogs work with plot_sample_distributions using merger_weight.
    wbar is NaN because speed was marginalized; acceptance is a proposal
    diagnostic, not a physical probability or directly comparable to the old
    sampler's acceptance. No detector-volume calculation is supported.
    """
    if parameters.pop("detection_volume", False):
        raise ValueError("merger_rate_tot is intrinsic-only")
    return detection_rate_tot(
        n=n, n_batches=n_batches, return_samples=return_samples,
        detection_volume=False, velocity_nodes=velocity_nodes,
        mass_strata=mass_strata, **parameters,
    )


def merger_rate_tot_legacy(n=1_000_000, *, n_batches=1, return_samples=False, **parameters):
    """Intrinsic-only wrapper retaining the original Monte Carlo estimator.

    ``R_merg = integral_{m20<=m10} dm10 dm20 d rho_p0
    dM_SMBH xi (dn_gal/dM_SMBH) d^3Gamma/(dm10 dm20 d rho_p0)``,
    in Mpc^-3 yr^-1. The mass domain is the ordered initial-mass
    triangle. Khalaf et al. (arXiv:2609.12052v1), Eqs. (S53), (S54),
    and (S58); the mass limits are the same as in Eq. (S65).
    """
    if parameters.pop("detection_volume", False):
        raise ValueError("merger_rate_tot_legacy is intrinsic-only")
    return detection_rate_tot_legacy(
        n=n, n_batches=n_batches, return_samples=return_samples,
        detection_volume=False, **parameters,
    )


def detection_rate_tot(
    n: int = 1000000,
    beta: float = 2.35,
    e0: float = 0.99,
    p0: float = MASS_SEGREGATION_P0_DEFAULT,
    xi: float = RATE_XI_DEFAULT,
    detection_volume: bool = True,
    cosmological_volume: bool = True,
    dL2_tab_data: object = None,
    Vdet_cosmo_tab_data: object = None,
    mu: float = 2e-13,
    qc: float = 0.01,
    cloud: bool = False,
    cloud_tab_data: object = None,
    Tobs: float = 0.0,
    f_goal: float = 10.0,
    e_goal: float = 0.1,
    integrate_spins: bool = True,
    Xi_min: float = XI_MIN_DEFAULT,
    Xi_max: float = XI_MAX_DEFAULT,
    cloud_m: int = 1,
    cloud_f_GeV: float = 1e19,
    cloud_qc_tab_data: object = None,
    BH_age_yr: float = BH_AGE_YR_DEFAULT,
    BH_age_distribution: int = BH_AGE_DISTRIBUTION_DEFAULT,
    BH_age_min_yr: float = BH_AGE_MIN_YR_DEFAULT,
    BH_age_max_yr: float = BH_AGE_MAX_YR_DEFAULT,
    isotropic_inclinations: bool = True,
    cloud_inclinations: object = CLOUD_INCLINATIONS_DEFAULT,
    MBH_MIN: float = MBH_MIN_DEFAULT,
    MBH_MAX: float = MBH_MAX_DEFAULT,
    MSMBH_MIN: float = MSMBH_MIN,
    MSMBH_MAX: float = MSMBH_MAX,
    r_max_model: str | int = R_MAX_MODEL_DEFAULT,
    r_infl_A: float | None = R_INFL_A_DEFAULT,
    r_infl_B: float | None = R_INFL_B_DEFAULT,
    n_batches: int = 20,
    return_samples: bool = False,
    legacy_cloud_wbar: bool = False,
    dL2_tab_data_et: object = None,
    Vdet_cosmo_tab_data_et: object = None,
    spin_distribution: str | int = SPIN_DISTRIBUTION_DEFAULT,
    gaussian_spin_mean: float = GAUSSIAN_SPIN_MEAN_DEFAULT,
    gaussian_spin_sigma: float = GAUSSIAN_SPIN_SIGMA_DEFAULT,
    require_p_low: bool = True,
    probability_threshold: float = 0.1,
    invalid_cloud_state_policy: str = "gw_only",
    cloud_response_q_policy: str = "nearest",
    population_model: str = "rasskazov",
    population_age_gyr: float = 12.0,
    population_k: float = 0.00286,
    velocity_nodes: int = 4,
    mass_strata: int = 10,
    detector: str | None = None,
    detector_et: str | None = None,
) -> DetectionRateEstimate | tuple[DetectionRateEstimate, dict[str, np.ndarray]]:
    """Estimate detector and merger rates with stratified importance sampling.

    The target integral is ``R_C = integral_{m20<=m10} dm10 dm20
    d rho_p0 [d^3R_merg/(dm10 dm20 d rho_p0)] A_C``, where the host
    integration includes ``xi dn_gal/dM_SMBH``. Here ``A_C=1_C`` for
    intrinsic rates and ``A_C=1_C V_eff`` for ordinary detector cuts.
    In the cosmological model ``V_eff=integral_0^{z_max}(dV_C/dz) dz/(1+z)``.
    The eccentric detector channel restricts that integral to
    ``f_peak,source/(1+z) >= f_goal``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S56), (S58), (S59),
    (S65), and (S67).

    Integrates relative speed with four Gauss-Legendre nodes per subinterval,
    splitting at ``wbar=1`` when the interval crosses one. This uses up to
    eight evaluations per outer draw. Host mass is sampled log-uniformly
    and the ordered initial masses are stratified.
    Each independent batch must contain a multiple of mass_strata**2 draws.
    Errors are batch standard errors, excluding quadrature bias. Compare
    velocity_nodes=4/8/32 for new regimes. Catalog wbar is NaN because speed is
    marginalized; use detection_weight or merger_weight for histograms.
    All physical parameters retain the defaults documented by the legacy API.

    Args:
        n (int): Total outer draws across all independent batches.
        beta (float): Exponent of the initial stellar-BH mass PDF.
        e0 (float): Initial eccentricity used by the detector inspiral model.
        p0 (float): Segregation slope, p_i=p0*M_i/MBH_MAX at encounter mass.
        xi (float): Scatter correction multiplying intrinsic and detected rates.
        detection_volume (bool): Weight detector channels by accessible volume.
            False leaves them as intrinsic channels; prefer merger_rate_tot.
        cosmological_volume (bool): Include cosmological volume/time dilation;
            False selects the Euclidean approximation.
        dL2_tab_data, Vdet_cosmo_tab_data (tuple | None): Matching distance and
            cosmological-volume tables; obtain them with the get_* helpers.
        mu (float): Boson mass in eV.
        qc (float): Fixed cloud fraction for the non-evolved cloud path.
        cloud (bool): Include the cloud-modified capture boundary.
        cloud_tab_data (tuple | None): Prepared capture-response payload.
        Tobs (float): Last pre-merger years used for direct SNR integration;
            zero includes the full inspiral and is required by detector tables.
        f_goal, e_goal (float): Observed frequency [Hz] and eccentricity cut.
        integrate_spins (bool): Sample initial spin in the cloud calculation.
        Xi_min, Xi_max (float): Bounds on dimensionless initial spin.
        cloud_m (int): Azimuthal mode for the analytic single-state cloud path.
        cloud_f_GeV (float): Self-interaction scale in GeV.
        cloud_qc_tab_data (object): Evolution table path or prepared payload,
            including evolved BH mass/spin when required.
        BH_age_yr, BH_age_min_yr, BH_age_max_yr (float): Fixed age or sampled
            cloud-age interval in years; not the migration accumulation time.
        BH_age_distribution (int): Fixed, uniform, or log-uniform age selector.
        isotropic_inclinations (bool): Use isotropic angular-cell probabilities.
        cloud_inclinations (array): Available inclination rows in radians.
        MBH_MIN, MBH_MAX (float): Initial stellar-BH mass bounds in Msun.
        MSMBH_MIN, MSMBH_MAX (float): Host SMBH mass bounds in Msun.
        r_max_model (str | int): Power-law or M-sigma influence-radius model.
        r_infl_A, r_infl_B (float): Coefficients of log10(rmax/pc) versus
            log10(MSMBH/1e8 Msun); ignored by M-sigma.
        n_batches (int): Equal-size independent batches for Monte Carlo errors.
        return_samples (bool): Also return the weighted per-draw catalog.
        legacy_cloud_wbar (bool): Explicitly select the historical S-table path.
        dL2_tab_data_et, Vdet_cosmo_tab_data_et (tuple | None): Optional ET tables.
        detector, detector_et (str | None): Noise curves for direct fallback.
            Tables from the get_* APIs retain their detector within the process.
        spin_distribution (str | int): Uniform, GWTC-5, or truncated Gaussian.
        gaussian_spin_mean, gaussian_spin_sigma (float): Underlying Gaussian
            parameters before truncation to the requested spin bounds.
        require_p_low (bool): Enforce the cloud transition-probability cut.
        probability_threshold (float): Maximum allowed transition probability.
        invalid_cloud_state_policy (str): 'gw_only' fallback or 'error'.
        cloud_response_q_policy (str): 'nearest' boundary response or 'error'.
        population_model (str): 'rasskazov' or the fixed BH-number prescription.
        population_age_gyr (float): Migration accumulation time in Gyr.
        population_k (float): Initial Rasskazov abundance coefficient in Msun^-1.
        velocity_nodes (int): Gauss--Legendre nodes on each side of wbar=1.
        mass_strata (int): Strata along each of the two initial-mass coordinates.

    Returns:
        DetectionRateEstimate | tuple: Estimate, optionally followed by a
        catalog dict. With detection_volume=True, detector channels are yr^-1;
        intrinsic channels are always Mpc^-3 yr^-1. mean, batch_std, and stderr
        retain those units. Catalog weights include inverse proposal densities
        and must be averaged over all draws, including zero-weight rejections.
    """
    parameters = locals().copy()
    parameters.pop("velocity_nodes")
    parameters.pop("mass_strata")
    return detection_rate_tot_legacy(
        **parameters, _importance_sampling=True,
        _velocity_nodes=velocity_nodes, _mass_strata=mass_strata,
    )


@njit(parallel=True, fastmath=False)
def _detection_rate_tot_single(n: int = 1000000,
                            beta: float = 2.35,
                            e0: float = 0.99,
                            p0: float = MASS_SEGREGATION_P0_DEFAULT,
                            xi: float = RATE_XI_DEFAULT,
                            detection_volume: bool = True,
                            cosmological_volume: bool = True,
                            dL2_tab_data: object = None,
                            Vdet_cosmo_tab_data: object = None,
                            mu: float = 2e-13,
                            qc: float = 0.01,
                            cloud: bool = False,
                            cloud_tab_data: object = None,
                            Tobs: float = 0.0,
                            f_goal: float = 10.0,
                            e_goal: float = 0.1,
                            integrate_spins: bool = True,
                            Xi_min: float = XI_MIN_DEFAULT,
                            Xi_max: float = XI_MAX_DEFAULT,
                            cloud_m: int = 1,
                            cloud_f_GeV: float = 1e19,
                            cloud_qc_tab_data: object = None,
                            BH_age_yr: float = BH_AGE_YR_DEFAULT,
                            BH_age_distribution: int = BH_AGE_DISTRIBUTION_DEFAULT,
                            BH_age_min_yr: float = BH_AGE_MIN_YR_DEFAULT,
                            BH_age_max_yr: float = BH_AGE_MAX_YR_DEFAULT,
                            isotropic_inclinations: bool = True,
                            cloud_inclinations: object = CLOUD_INCLINATIONS_DEFAULT,
                            MBH_MIN: float = MBH_MIN_DEFAULT,
                            MBH_MAX: float = MBH_MAX_DEFAULT,
                            MSMBH_MIN: float = MSMBH_MIN,
                            MSMBH_MAX: float = MSMBH_MAX,
                            r_max_model: int = R_MAX_MODEL_POWER_LAW,
                            r_infl_A: float = R_INFL_A_DEFAULT,
                            r_infl_B: float = R_INFL_B_DEFAULT,
                            collect_samples: bool = False,
                            legacy_cloud_wbar: bool = False,
                            dL2_tab_data_et: object = None,
                            Vdet_cosmo_tab_data_et: object = None,
                            spin_distribution: int = SPIN_DISTRIBUTION_UNIFORM,
                            gaussian_spin_mean: float = GAUSSIAN_SPIN_MEAN_DEFAULT,
                            gaussian_spin_sigma: float = GAUSSIAN_SPIN_SIGMA_DEFAULT,
                            require_p_low: bool = False,
                            probability_threshold: float = 0.1,
                            allow_invalid_cloud_state: bool = False,
                            allow_cloud_q_extrapolation: bool = False,
    population_model: int = 0,
    population_age_gyr: float = 12.0,
    population_k: float = 0.00286,
    importance_sampling: bool = False,
    velocity_nodes: object = None,
    velocity_weights: object = None,
    mass_strata: int = 10,
    detector_asd=None,
    detector_asd_et=None,
    mirror_primary=False,
) -> tuple[DetectionRateResult, np.ndarray]:
    """Shared kernel for default and legacy mass-integrated estimators.

    Use the local density in initial-mass coordinates
    ``I = 8 pi^2 r_g^2 c r^2 n1(r) n2(r) P12(wbar)/(vmax wbar)``,
    over ``max(r_min,1,r_min,2)<=r<=r_0`` and
    ``10^{-7}<=wbar<=min(2,wbar_max)``. The cusp of species i is
    ``n_i(r)=B_i(m_i0) C_r,i r^{-a_i}``, with its own radial
    normalization. The proposal, initial PDF ``F(m_i0)`` and migration
    factor ``zeta(m_i0)`` use initial masses. The migration abundance is
    ``B_i=2 k M_SMBH F(m_i0) zeta(m_i0)``. The evolved encounter masses
    set ``p_i=p0 M_i/MBH_MAX``, ``a_i=3/2+p_i``, ``r_min,i`` and the
    binary radius ``r_g=G(M_1+M_2)/c^2``. The dimensionless escape speed
    is ``vmax=sqrt(2 G M_SMBH/(c^2 r))``, and ``P12=C_v1 C_v2 U12``
    is the normalized relative-speed density. Each intrinsic event
    weight includes ``xi (dn_gal/dM_SMBH) I`` times its inverse proposal
    measure, with the mass differential kept in the initial coordinates.
    The host mass function is
    ``dn_gal/dM_SMBH=Phi_* (M_SMBH/M_*)^{-1.25} exp(-M_SMBH/M_*)``,
    with ``Phi_*=3.2e-11 Mpc^{-3} M_sun^{-1}`` and ``M_*=1.3e8 M_sun``.
    An ordinary detector category multiplies the weight by
    ``V_eff 1_C``. The eccentric category restricts the volume to
    redshifts satisfying ``f_peak,source/(1+z) >= f_goal``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S42)--(S49),
    (S52)--(S59), (S65), and (S67), with the initial-mass abundance
    option of Rasskazov & Kocsis (arXiv:1902.03242v2), Eqs. (5), (7),
    (18)--(23), and (30).

    The public detection_rate_tot supplies importance_sampling=True and its
    quadrature arrays. Direct calls default to the original random-speed
    estimator; detection_rate_tot_legacy uses that same legacy branch.

    Returns detection rates in 1/yr and merger rates in 1/yr/Mpc^3,
    and acceptance fractions for total, eccentric, near-SMBH, M1 > 20 Msun,
    M1 > 50 Msun, q < 0.5, q < 0.3, and q < 0.1 event categories.

    Args:
        n (int): Integer order, index, or principal quantum number used by the calculation.
        beta (float): Power-law index of the stellar-mass BH distribution.
        e0 (float): Initial orbital eccentricity.
        p0 (float): Mass-segregation strength.
        xi (float): Multiplicative variance correction.
        detection_volume (bool): Apply detector-volume weighting when true.
        detector_asd (tuple): Frequency and ASD arrays from the public rate
            API, required for detector weighting in this private kernel.
        detector_asd_et (tuple): Secondary curve when using a second detector.
        cosmological_volume (bool): Use the redshifted-mass cosmological
            volume integral instead of the Euclidean ``4*pi*dL^3/3`` volume.
        dL2_tab_data (object): Precomputed detector-distance interpolation grids.
        Vdet_cosmo_tab_data (object): Precomputed cosmological detector-volume grids.
        mu (float): Boson mass in electronvolts.
        qc (float): Cloud-to-primary mass ratio.
        cloud (bool): Include cloud-induced dissipation when true.
        cloud_tab_data (object): Precomputed cloud-response tables and metadata.
        Tobs (float): Observation time in years.
        f_goal (float): Target observed GW frequency in hertz.
        e_goal (float): Target orbital eccentricity.
        integrate_spins (bool): Sample the initial BH-spin distribution when true.
        spin_distribution (int): Numba selector for the initial-spin model.
        gaussian_spin_mean (float): Mean of the Gaussian spin prescription.
        gaussian_spin_sigma (float): Pre-truncation Gaussian dispersion.
        Xi_min (float): Minimum initial dimensionless BH spin.
        Xi_max (float): Maximum initial dimensionless BH spin.
        cloud_m (int): Cloud azimuthal quantum number used by the mass-evolution model.
        cloud_f_GeV (float): Self-interaction scale used by the ODE cloud table.
        cloud_qc_tab_data (object): Optional Numba payload from
            ``prepare_cloud_qc_tab_data`` for physical table-backed q_c evolution.
        BH_age_yr (float): Fixed primary-BH age in years.
        BH_age_distribution (int): Integer selector for the BH-age probability distribution.
        BH_age_min_yr (float): Minimum sampled primary-BH age in years.
        BH_age_max_yr (float): Maximum sampled primary-BH age in years.
        isotropic_inclinations (bool): Sample inclinations uniformly in cosine when true.
        cloud_inclinations (object): Inclinations corresponding to rows of the cloud-response table.
        MBH_MIN (float): Minimum stellar-mass BH mass in solar masses.
        MBH_MAX (float): Maximum stellar-mass BH mass in solar masses.
        MSMBH_MIN (float): Minimum central SMBH mass in solar masses.
        MSMBH_MAX (float): Maximum central SMBH mass in solar masses.
        r_max_model (int): Numba selector for the SMBH influence-radius model.
        r_infl_A (float): Power-law slope for the physical influence radius.
        r_infl_B (float): Power-law intercept ``log10(r_infl/pc)`` at ``1e8 Msun``.
        collect_samples (bool): Record one standardized catalog row per draw.
        legacy_cloud_wbar (bool): Use historical S-table capture logic.

    Returns:
        tuple[DetectionRateResult, np.ndarray]: One rate estimate and its
        optional event-sample matrix.
    """
    detector_asd, detector_asd_et = _rate_noise_arrays(
        detection_volume, detector_asd, detector_asd_et, mirror_primary
    )
    logrho_p0_min = np.log(8.0)
    logrho_p0_max = np.log(1e4)
    V_rho = (logrho_p0_max - logrho_p0_min)
    
    MStar = 1.3e8 # MSUN
    c0 = 3.2e-11 #Msun^-1 Mpc^-3
    Range_M = (MSMBH_MAX - MSMBH_MIN)
    Range_M1 = MBH_MAX - MBH_MIN

    total_rate = 0.0
    total_merger_rate = 0.0
    eccentric_rate = 0.0
    eccentric_merger_rate = 0.0
    near_smbh_rate = 0.0
    near_smbh_merger_rate = 0.0
    m1_gt20_rate = 0.0
    m1_gt20_merger_rate = 0.0
    m1_gt50_rate = 0.0
    m1_gt50_merger_rate = 0.0
    q_lt05_rate = 0.0
    q_lt05_merger_rate = 0.0
    q_lt03_rate = 0.0
    q_lt03_merger_rate = 0.0
    q_lt01_rate = 0.0
    q_lt01_merger_rate = 0.0
    total_rate_et = 0.0
    eccentric_rate_et = 0.0
    near_smbh_rate_et = 0.0
    m1_gt20_rate_et = 0.0
    m1_gt50_rate_et = 0.0
    q_lt05_rate_et = 0.0
    q_lt03_rate_et = 0.0
    q_lt01_rate_et = 0.0
    total_theta = 0.0
    eccentric_theta = 0.0
    near_smbh_theta = 0.0
    m1_gt20_theta = 0.0
    m1_gt50_theta = 0.0
    q_lt05_theta = 0.0
    q_lt03_theta = 0.0
    q_lt01_theta = 0.0
    m1_gt50_q_lt03_rate = 0.0
    m1_gt50_q_lt03_merger_rate = 0.0
    m1_gt50_q_lt03_theta = 0.0
    m1_gt50_q_lt03_rate_et = 0.0

    if collect_samples:
        sample_data = np.full((n, len(DETECTION_SAMPLE_FIELDS)), np.nan)
        sample_data[:, SAMPLE_REJECTION_CODE] = REJECTION_NONFINITE_WEIGHT
        sample_data[:, SAMPLE_VALID] = 0.0
    else:
        sample_data = np.empty((0, 0))

    # Unpack cloud response data if provided.
    #
    # A four-entry payload is the old single-state format:
    #   (q_grid, S_tables, inclinations, alpha_ref).
    # An eight-entry payload is the new automatic-choice format:
    #   [same four entries for 211] + [same four entries for 322].
    q_tabu_arr = np.zeros(0)
    s_data_list = [np.zeros((6, 300))]
    alpha_ref = 0.1
    auto_cloud_choice = False
    q_tabu_arr_211 = np.zeros(0)
    s_data_list_211 = [np.zeros((6, 300))]
    alpha_ref_211 = 0.1
    q_tabu_arr_322 = np.zeros(0)
    s_data_list_322 = [np.zeros((6, 300))]
    alpha_ref_322 = 0.1
    if cloud and cloud_tab_data is not None:
        if len(cloud_tab_data) >= 8:
            q_tabu_arr_211 = cloud_tab_data[0]
            s_data_list_211 = cloud_tab_data[1]
            alpha_ref_211 = cloud_tab_data[3]
            q_tabu_arr_322 = cloud_tab_data[4]
            s_data_list_322 = cloud_tab_data[5]
            alpha_ref_322 = cloud_tab_data[7]
            auto_cloud_choice = True
        else:
            q_tabu_arr = cloud_tab_data[0]
            s_data_list = cloud_tab_data[1]
            if len(cloud_tab_data) >= 4:
                alpha_ref = cloud_tab_data[3]

    qc_log_alpha_axis = np.zeros(0)
    qc_log_f_axis = np.zeros(0)
    qc_chi_axis = np.zeros(0)
    qc_time_axis_211 = np.zeros(0)
    qc_log_grid_211 = np.zeros((1, 1, 1, 1), dtype=np.float32)
    qc_time_axis_322 = np.zeros(0)
    qc_log_grid_322 = np.zeros((1, 1, 1, 1), dtype=np.float32)
    qc_floor_table = 1e-12
    qc_log_tau_axis = np.zeros(0)
    qc_alpha_state_grid = np.zeros((1, 1, 1, 1), dtype=np.float32)
    qc_chi_state_grid = np.zeros((1, 1, 1, 1), dtype=np.float32)
    qc_table_is_physical = False
    if cloud_qc_tab_data is not None:
        qc_log_alpha_axis = cloud_qc_tab_data[0]
        qc_log_f_axis = cloud_qc_tab_data[1]
        qc_chi_axis = cloud_qc_tab_data[2]
        qc_time_axis_211 = cloud_qc_tab_data[3]
        qc_log_grid_211 = cloud_qc_tab_data[4]
        qc_time_axis_322 = cloud_qc_tab_data[5]
        qc_log_grid_322 = cloud_qc_tab_data[6]
        qc_floor_table = cloud_qc_tab_data[7]
        if len(cloud_qc_tab_data) >= 11:
            qc_log_tau_axis = cloud_qc_tab_data[8]
            qc_alpha_state_grid = cloud_qc_tab_data[9]
            qc_chi_state_grid = cloud_qc_tab_data[10]
        if len(cloud_qc_tab_data) >= 12:
            qc_table_is_physical = cloud_qc_tab_data[11] == 1

    m_grid_tab = np.zeros(0)
    r_grid_tab = np.zeros(0)
    d_grid_tab = np.zeros((0, 0))
    if dL2_tab_data is not None:
        m_grid_tab = dL2_tab_data[0]
        r_grid_tab = dL2_tab_data[1]
        d_grid_tab = dL2_tab_data[2]
    v_m_grid_tab = np.zeros(0)
    v_q_grid_tab = np.zeros(0)
    v_r_grid_tab = np.zeros(0)
    v_grid_tab = np.zeros((0, 0, 0))
    v_dl_grid_tab = np.zeros((0, 0, 0))
    if Vdet_cosmo_tab_data is not None:
        v_m_grid_tab = Vdet_cosmo_tab_data[0]
        v_q_grid_tab = Vdet_cosmo_tab_data[1]
        v_r_grid_tab = Vdet_cosmo_tab_data[2]
        v_grid_tab = Vdet_cosmo_tab_data[3]
        v_dl_grid_tab = Vdet_cosmo_tab_data[4]
    m_grid_et = np.zeros(0)
    r_grid_et = np.zeros(0)
    d_grid_et = np.zeros((0, 0))
    if dL2_tab_data_et is not None:
        m_grid_et = dL2_tab_data_et[0]
        r_grid_et = dL2_tab_data_et[1]
        d_grid_et = dL2_tab_data_et[2]
    v_m_grid_et = np.zeros(0)
    v_q_grid_et = np.zeros(0)
    v_r_grid_et = np.zeros(0)
    v_grid_et = np.zeros((0, 0, 0))
    v_dl_grid_et = np.zeros((0, 0, 0))
    if Vdet_cosmo_tab_data_et is not None:
        v_m_grid_et = Vdet_cosmo_tab_data_et[0]
        v_q_grid_et = Vdet_cosmo_tab_data_et[1]
        v_r_grid_et = Vdet_cosmo_tab_data_et[2]
        v_grid_et = Vdet_cosmo_tab_data_et[3]
        v_dl_grid_et = Vdet_cosmo_tab_data_et[4]

    # Missing input errors must propagate outside the Numba worker loop.
    if cloud and cloud_tab_data is not None and integrate_spins and spin_distribution == SPIN_DISTRIBUTION_GWTC5:
        _require_gwtc5_spin_distribution()
    invalid_cloud_states = 0
    unsupported_cloud_ratios = 0
    missing_secondary_asd = 0
    for i in prange(n):
        # i need to sample M1 first because i need it to find alpha1
        # then I will UPDATE it to the new value of M1 after the cloud has evolved 
        if importance_sampling:
            # Equal allocation to a randomized grid in the two unit coordinates.
            # Mapping to the ordered mass triangle retains the original Jacobian.
            cell = i % (mass_strata * mass_strata)
            u1 = (cell // mass_strata + np.random.random()) / mass_strata
            u2 = (cell % mass_strata + np.random.random()) / mass_strata
            M1 = MBH_MIN + Range_M1 * u1
            M2 = MBH_MIN + (M1 - MBH_MIN) * u2
        else:
            M1 = np.random.uniform(MBH_MIN, MBH_MAX)
            M2 = np.random.uniform(MBH_MIN, M1)
        M1_initial = M1
        M2_initial = M2
        Range_M2_local = M1 - MBH_MIN
        Mtot = M1 + M2
        q = M2 / M1 
        if collect_samples:
            sample_data[i, SAMPLE_M1_initial] = M1
        
        # CLOUD MODULE: 
        # Sample cloud parameters and evaluate the cloud-induced dissipation if applicable.
        # I moved it up so that we can then use the updated M1 
        # in the rest of the calculation (e.g., for the GW-only capture rate).
        Xi_1 = np.nan
        BH_age_1_yr = np.nan
        alpha1_initial = np.nan
        alpha1_current = np.nan
        chi1_current = np.nan
        qc_current_1 = np.nan
        qc211_current_1 = np.nan
        qc322_current_1 = np.nan
        cloud_mode_1 = 0.0
        inclination_index = -1
        inclination = np.nan
        state_valid = True
        cloud_q_extrapolated = False

        if cloud and (len(q_tabu_arr) > 0 or auto_cloud_choice):
            # this is the initial alpha
            alpha1_initial = alpha_f(mu, M1)
            alpha1_current = alpha1_initial

            BH_age_1_yr = sample_BH_age(
                    BH_age_distribution,
                    BH_age_yr,
                    BH_age_min_yr,
                    BH_age_max_yr,
                )
            if auto_cloud_choice and integrate_spins and len(qc_log_alpha_axis) > 0:
                Xi_1 = sample_initial_spin(
                    spin_distribution, Xi_min, Xi_max,
                    gaussian_spin_mean, gaussian_spin_sigma,
                )
                chi1_current = Xi_1
                qc211_current_1, qc322_current_1, alpha1_current, chi1_current, state_valid = _cloud_evolution_at_age(
                    BH_age_1_yr, mu, alpha1_initial, cloud_f_GeV, Xi_1,
                    qc_log_alpha_axis, qc_log_f_axis, qc_chi_axis,
                    qc_time_axis_211, qc_log_grid_211, qc_time_axis_322, qc_log_grid_322,
                    qc_floor_table, qc_log_tau_axis, qc_alpha_state_grid, qc_chi_state_grid,
                    qc_table_is_physical,
                )
                qc_current_1 = 0.0
                # Both mode fractions are physical mu*N/M(t), with no extra rescaling.
                # Cloud-existence and dominance rule:
                # important logic:
                # 1) if both states are below 1e-6, treat this MC draw as no
                #    cloud and keep the GW-only capture bound;
                # 2) otherwise use the state with the larger q_c and evaluate
                #    the enhancement with that state's S_*.npz response table.
                if qc211_current_1 > CLOUD_EXISTENCE_QC_THRESHOLD or qc322_current_1 > CLOUD_EXISTENCE_QC_THRESHOLD:
                    if qc322_current_1 > qc211_current_1:
                        qc_current_1 = qc322_current_1
                        cloud_mode_1 = 322.0
                    else:
                        qc_current_1 = qc211_current_1
                        cloud_mode_1 = 211.0
            elif integrate_spins:
                Xi_1 = sample_initial_spin(
                    spin_distribution, Xi_min, Xi_max,
                    gaussian_spin_mean, gaussian_spin_sigma,
                )
                chi1_current = Xi_1
                if len(qc_log_alpha_axis) > 0:
                    qc211_current_1, qc322_current_1, alpha1_current, chi1_current, state_valid = _cloud_evolution_at_age(
                        BH_age_1_yr, mu, alpha1_initial, cloud_f_GeV, Xi_1,
                        qc_log_alpha_axis, qc_log_f_axis, qc_chi_axis,
                        qc_time_axis_211, qc_log_grid_211, qc_time_axis_322, qc_log_grid_322,
                        qc_floor_table, qc_log_tau_axis, qc_alpha_state_grid, qc_chi_state_grid,
                        qc_table_is_physical,
                    )
                    qc_current_1 = qc211_current_1 if cloud_m == 1 else qc322_current_1
                    if cloud_m == 1:
                        qc211_current_1 = qc_current_1
                    elif cloud_m == 2:
                        qc322_current_1 = qc_current_1
                    cloud_mode_1 = 211.0 if cloud_m == 1 else 322.0
                elif cloud_m == 1:
                    qc_current_1 = qc_211(
                        BH_age_1_yr, alpha1_initial, mu, Xi_1
                    )
                    qc211_current_1 = qc_current_1
                    cloud_mode_1 = 211.0
                else:
                    qc_current_1 = qc_max(alpha1_initial, cloud_m, Xi_1)
                    qc322_current_1 = qc_current_1
                    cloud_mode_1 = 322.0
            else:
                qc_current_1 = qc
                chi1_current = np.nan
                cloud_mode_1 = 211.0 if cloud_m == 1 else 322.0
        
            evolved_mass = M1
            if state_valid and integrate_spins and len(qc_log_alpha_axis) > 0:
                evolved_mass = Mbh_f(alpha1_current, mu)
                state_valid = np.isfinite(evolved_mass) and evolved_mass > 0.0
            if not state_valid:
                invalid_cloud_states += 1
                if not allow_invalid_cloud_state:
                    continue
                alpha1_current = alpha1_initial
                chi1_current = Xi_1
                qc_current_1 = 0.0
                qc211_current_1 = 0.0
                qc322_current_1 = 0.0
                cloud_mode_1 = 0.0
            if state_valid and integrate_spins and len(qc_log_alpha_axis) > 0:
                M1 = evolved_mass
                Mtot = M1 + M2
                q = M2 / M1
            if qc_current_1 > 0.0 and 0.005 <= alpha1_current <= 0.2:
                if not _cloud_response_covers_q(
                    q, cloud_mode_1, auto_cloud_choice,
                    q_tabu_arr, q_tabu_arr_211, q_tabu_arr_322,
                ):
                    unsupported_cloud_ratios += 1
                    cloud_q_extrapolated = True
                    if not allow_cloud_q_extrapolation:
                        continue
                # Find the nearest tabulated mass-ratio response table for
                # the dominant state selected above.
                if auto_cloud_choice and cloud_mode_1 == 322.0:
                    min_dq = 1e30
                    idx_q = 0
                    for iq in range(len(q_tabu_arr_322)):
                        dq = abs(q_tabu_arr_322[iq] - q)
                        if dq < min_dq:
                            min_dq = dq
                            idx_q = iq
                    S_data_1 = s_data_list_322[idx_q]
                    alpha_ref_1 = alpha_ref_322
                elif auto_cloud_choice:
                    min_dq = 1e30
                    idx_q = 0
                    for iq in range(len(q_tabu_arr_211)):
                        dq = abs(q_tabu_arr_211[iq] - q)
                        if dq < min_dq:
                            min_dq = dq
                            idx_q = iq
                    S_data_1 = s_data_list_211[idx_q]
                    alpha_ref_1 = alpha_ref_211
                else:
                    min_dq = 1e30
                    idx_q = 0
                    for iq in range(len(q_tabu_arr)):
                        dq = abs(q_tabu_arr[iq] - q)
                        if dq < min_dq:
                            min_dq = dq
                            idx_q = iq
                    S_data_1 = s_data_list[idx_q]
                    alpha_ref_1 = alpha_ref
                chi_ref_1 = S_data_1[0]
                n_incl = len(cloud_inclinations)
                inclination_index = sample_inclination_row(
                    n_incl, isotropic_inclinations, cloud_inclinations
                )
                if 0 <= inclination_index < len(cloud_inclinations):
                    inclination = cloud_inclinations[inclination_index]

        M1_obs = max(M1, M2)
        M2_obs = min(M1, M2)
        q_obs = M2_obs / M1_obs
        if collect_samples:
            sample_data[i, SAMPLE_M1] = M1_obs
            sample_data[i, SAMPLE_M2] = M2_obs
            sample_data[i, SAMPLE_MTOT] = Mtot
            sample_data[i, SAMPLE_Q] = q_obs
            sample_data[i, SAMPLE_M2_INITIAL] = M2_initial
            sample_data[i, SAMPLE_CLOUD_HOST_MASS] = M1
            sample_data[i, SAMPLE_CLOUD_HOST_Q] = q
            sample_data[i, SAMPLE_CLOUD_STATE_FALLBACK] = not state_valid
            sample_data[i, SAMPLE_CLOUD_RESPONSE_Q_EXTRAPOLATED] = cloud_q_extrapolated
            sample_data[i, SAMPLE_M1_GT20] = 1.0 if M1_obs > 20.0 else 0.0
            sample_data[i, SAMPLE_M1_GT50] = 1.0 if M1_obs > 50.0 else 0.0
            sample_data[i, SAMPLE_Q_LT05] = 1.0 if q_obs < 0.5 else 0.0
            sample_data[i, SAMPLE_Q_LT03] = 1.0 if q_obs < 0.3 else 0.0
            sample_data[i, SAMPLE_Q_LT01] = 1.0 if q_obs < 0.1 else 0.0

        # 1. Sample rho_p0
        logrho_p0 = np.random.uniform(logrho_p0_min, logrho_p0_max)
        rho_p0 = np.exp(logrho_p0)
        drhodlogrho = rho_p0 
        
        # 2. Sample MSMBH
        host_measure = Range_M
        if importance_sampling:
            host_log_range = np.log(MSMBH_MAX / MSMBH_MIN)
            MSMBH = MSMBH_MIN * np.exp(np.random.random() * host_log_range)
            host_measure = MSMBH * host_log_range  # inverse proposal density
        else:
            MSMBH = np.random.uniform(MSMBH_MIN, MSMBH_MAX)
        dMSMBH_factor = c0 * (MSMBH/MStar)**(-1.25) * np.exp(-MSMBH/MStar) * xi

        if collect_samples:
            sample_data[i, SAMPLE_RHO_P0] = rho_p0
            sample_data[i, SAMPLE_MSMBH] = MSMBH

        # 3. Sample r/rG
        rmax_over_rG = _r_max_over_rG_SMBH_numba(
            MSMBH, r_max_model, r_infl_A, r_infl_B
        )
        rmin1_over_rG = _r_min_over_rG_SMBH_numba(
            M1, MSMBH, r_max_model, r_infl_A, r_infl_B
        )
        rmin2_over_rG = _r_min_over_rG_SMBH_numba(
            M2, MSMBH, r_max_model, r_infl_A, r_infl_B
        )
        rmin_over_rG = max(rmin1_over_rG, rmin2_over_rG)

        if collect_samples:
            sample_data[i, SAMPLE_RMIN_OVER_RG] = rmin_over_rG
            sample_data[i, SAMPLE_RMAX_OVER_RG] = rmax_over_rG

        if rmax_over_rG <= rmin_over_rG:
            if collect_samples:
                sample_data[i, SAMPLE_REJECTION_CODE] = REJECTION_RADIAL_BOUNDS
            continue
            
        log_r_min_local = np.log(rmin_over_rG)
        log_r_max_local = np.log(rmax_over_rG)
        Range_logr_local = (log_r_max_local - log_r_min_local)
        
        u_r = np.random.uniform(log_r_min_local, log_r_max_local)
        r_over_rG = np.exp(u_r)

        if collect_samples:
            sample_data[i, SAMPLE_R_OVER_RG] = r_over_rG
            sample_data[i, SAMPLE_R_PC] = r_over_rG * GN_PC_MSUN * MSMBH

        # 4. Sample wbar
        vmax = np.sqrt(2 / r_over_rG)
        wmax_GW = 2**(-7/4) * rho_p0**(-7/4) * c_eta(q)**(0.5)

        # The cloud enters the rate only through this fixed-rho velocity
        # boundary.  Do not multiply the integrand by an additional
        # cross-section enhancement: rho_p is already an integration variable.
        wbar_max_phys = wmax_GW / vmax # Default (GW only)

        if cloud and (len(q_tabu_arr) > 0 or auto_cloud_choice):
            if qc_current_1 > 0.0 and 0.005 <= alpha1_current <= 0.2:
                if legacy_cloud_wbar:
                    wbar_max_phys = cloud_wbar_max_phys_legacy(
                        vmax,
                        wmax_GW,
                        q,
                        alpha1_current,
                        qc_current_1,
                        chi_ref_1,
                        S_data_1,
                        isotropic_inclinations,
                        cloud_inclinations,
                        alpha_ref_1,
                        inclination_index,
                    )
                else:
                    wbar_max_phys = cloud_wbar_max_phys(
                        vmax,
                        wmax_GW,
                        q,
                        alpha1_current,
                        qc_current_1,
                        rho_p0,
                        chi_ref_1,
                        S_data_1,
                        isotropic_inclinations,
                        cloud_inclinations,
                        alpha_ref_1,
                        inclination_index,
                        require_p_low=require_p_low,
                        probability_threshold=probability_threshold,
                    )
                
                
        if collect_samples:
            sample_data[i, SAMPLE_VMAX] = vmax
            sample_data[i, SAMPLE_WMAX_GW] = wmax_GW
            sample_data[i, SAMPLE_WBAR_MAX_PHYS] = wbar_max_phys
            sample_data[i, SAMPLE_XI1] = Xi_1
            sample_data[i, SAMPLE_BH_AGE1] = BH_age_1_yr
            sample_data[i, SAMPLE_CLOUD_ALPHA1] = alpha1_initial
            sample_data[i, SAMPLE_CLOUD_ALPHA1_CURRENT] = alpha1_current
            sample_data[i, SAMPLE_CLOUD_CHI1_CURRENT] = chi1_current
            sample_data[i, SAMPLE_QC1] = qc_current_1
            sample_data[i, SAMPLE_QC211_1] = qc211_current_1
            sample_data[i, SAMPLE_QC322_1] = qc322_current_1
            sample_data[i, SAMPLE_CLOUD_MODE_1] = cloud_mode_1
            sample_data[i, SAMPLE_INCLINATION_INDEX] = inclination_index
            sample_data[i, SAMPLE_INCLINATION] = inclination
        wbar_max_local = min(2.0, wbar_max_phys)
        if collect_samples:
            sample_data[i, SAMPLE_WBAR_MAX] = wbar_max_local
        
        w_min_phys = 1e-7
        if wbar_max_local <= w_min_phys:
            if collect_samples:
                sample_data[i, SAMPLE_REJECTION_CODE] = REJECTION_VELOCITY_BOUNDS
            continue
            
        if importance_sampling:
            # Velocity is marginalized; do not manufacture a sampled speed.
            wbar = np.nan
            dwbar_jacobian = 1.0
            Range_wbar_local = 1.0
        else:
            log_w_min = np.log(w_min_phys)
            log_w_max = np.log(wbar_max_local)
            u_w = np.random.uniform(log_w_min, log_w_max)
            wbar = np.exp(u_w)
            dwbar_jacobian = wbar
            Range_wbar_local = (log_w_max - log_w_min)

        if collect_samples:
            sample_data[i, SAMPLE_WBAR] = wbar

        # --- Integrand ---
        dL_max_Mpc = np.nan
        dL_max_et_Mpc = np.nan
        if detection_volume:
            if cosmological_volume and len(v_m_grid_tab) > 0:
                VDMAX, dL_max_Mpc = interp_vdet_cosmo_table(
                    Mtot,
                    q,
                    rho_p0,
                    v_m_grid_tab,
                    v_q_grid_tab,
                    v_r_grid_tab,
                    v_grid_tab,
                    v_dl_grid_tab,
                )
            else:
                VDMAX = -1.0
            if VDMAX < 0.0:
                VDMAX, dL_max_Mpc = detection_volume_and_dLmax_Mpc(
                    M1,
                    M2,
                    q,
                    rho_p0,
                    e0,
                    Tobs,
                    cosmological_volume,
                    m_grid_tab,
                    r_grid_tab,
                    d_grid_tab,
                    detector_asd,
                )
            if mirror_primary:
                VDMAX_ET, dL_max_et_Mpc = VDMAX, dL_max_Mpc
            elif cosmological_volume and len(v_m_grid_et) > 0:
                VDMAX_ET, dL_max_et_Mpc = interp_vdet_cosmo_table(
                    Mtot,
                    q,
                    rho_p0,
                    v_m_grid_et,
                    v_q_grid_et,
                    v_r_grid_et,
                    v_grid_et,
                    v_dl_grid_et,
                )
            else:
                VDMAX_ET = -1.0
            if VDMAX_ET < 0.0:
                VDMAX_ET, dL_max_et_Mpc = detection_volume_and_dLmax_Mpc(
                    M1,
                    M2,
                    q,
                    rho_p0,
                    e0,
                    Tobs,
                    cosmological_volume,
                    m_grid_et,
                    r_grid_et,
                    d_grid_et,
                    detector_asd_et,
                )
            if VDMAX_ET < 0.0:
                missing_secondary_asd += 1
                continue
        else:
            VDMAX = 1.0
            VDMAX_ET = 1.0

        if collect_samples:
            sample_data[i, SAMPLE_DL_MAX] = dL_max_Mpc
            sample_data[i, SAMPLE_DETECTION_VOLUME] = VDMAX
            sample_data[i, SAMPLE_DL_MAX_ET] = dL_max_et_Mpc
            sample_data[i, SAMPLE_DETECTION_VOLUME_ET] = VDMAX_ET
            
        drho_p0_factor = drhodlogrho

        p1 = p0 * M1/MBH_MAX
        p2 = p0 * M2/MBH_MAX
        alpha_bh_density_1 = 1.5 + p1
        alpha_bh_density_2 = 1.5 + p2

        if collect_samples:
            sample_data[i, SAMPLE_ALPHA_BH_DENSITY_1] = (
                alpha_bh_density_1 if M1 >= M2 else alpha_bh_density_2)
            sample_data[i, SAMPLE_ALPHA_BH_DENSITY_2] = (
                alpha_bh_density_2 if M1 >= M2 else alpha_bh_density_1)

        C1r = radial_normalization(alpha_bh_density_1, rmin1_over_rG, rmax_over_rG)
        C2r = radial_normalization(alpha_bh_density_2, rmin2_over_rG, rmax_over_rG)
        
        NBH = 2e4 * (MSMBH/4.3e6)
        FM1 = _normalized_bh_mass_pdf(M1_initial, beta, MBH_MIN, MBH_MAX)
        FM2 = _normalized_bh_mass_pdf(M2_initial, beta, MBH_MIN, MBH_MAX)
        
        Cvbar1 = velocity_normalization(alpha_bh_density_1)
        Cvbar2 = velocity_normalization(alpha_bh_density_2)
        C1, C2 = Cvbar1 * C1r * FM1 * NBH, Cvbar2 * C2r * FM2 * NBH
        
        pc_scale_3 = (GN_PC_MSUN * MSMBH)**3
        C1_phys, C2_phys = C1/pc_scale_3, C2/pc_scale_3

        dr_factor = (8 * np.pi**2 * (GN_PC_MSUN * Mtot)**2 
                                    * r_over_rG 
                                    * r_over_rG**2
                                    * pc_scale_3
                                    * C1_phys * C2_phys 
                                    * r_over_rG**(-alpha_bh_density_1)
                                    * r_over_rG**(-alpha_bh_density_2) / vmax
                                    * PCINV_TO_INVYR
                        )
        
        if importance_sampling and velocity_nodes is not None and velocity_weights is not None:
            dwbar_factor = _integrated_capture_speed(
                w_min_phys, wbar_max_local, p1, p2, velocity_nodes, velocity_weights)
        else:
            F12 = relative_speed_kernel(wbar, p1, p2)
            dwbar_factor = 1/wbar * F12 if wbar > 0 else 0.0
        
        # The sampled M2<=M1 triangle already counts each unordered pair once.
        Weight_local = V_rho * host_measure * Range_logr_local * Range_wbar_local \
                       * Range_M1 * Range_M2_local * dwbar_jacobian
        
        f_val = drho_p0_factor * dMSMBH_factor * dr_factor * dwbar_factor
        f_val *= population_pair_weight(
            M1_initial, M2_initial, MSMBH, rmax_over_rG * GN_PC_MSUN * MSMBH,
            population_model, population_age_gyr, population_k)

        if collect_samples:
            sample_data[i, SAMPLE_INTEGRAND] = f_val
            sample_data[i, SAMPLE_MC_VOLUME_WEIGHT] = Weight_local

        if math.isfinite(f_val):
            merger_val = f_val * Weight_local
            detection_val = merger_val * VDMAX
            detection_val_et = merger_val * VDMAX_ET

            if collect_samples:
                sample_data[i, SAMPLE_MERGER_WEIGHT] = merger_val
                sample_data[i, SAMPLE_DETECTION_WEIGHT] = detection_val
                sample_data[i, SAMPLE_DETECTION_WEIGHT_ET] = detection_val_et
                sample_data[i, SAMPLE_VALID] = 1.0
                sample_data[i, SAMPLE_REJECTION_CODE] = REJECTION_NONE
            total_merger_rate += merger_val
            total_rate += detection_val
            total_rate_et += detection_val_et
            total_theta += 1.0
            
            # Eccentricity check: is peak frequency reached BEFORE circularizing below e_goal?
            # Binary peak frequency in Hz at eccentricity e_goal
            rhop_e_goal = rhop_evol(e_goal, rho_p0, e0) 
            f_peak_at_e_goal = peak_frequency_wen_source(Mtot, rhop_e_goal, e_goal)
            e_cut = max(e_goal, eLSO(rho_p0, e0))
            f_peak_cut = peak_frequency_wen_source(
                Mtot, rhop_evol(e_cut, rho_p0, e0), e_cut)
            eccentric_detection_val = merger_val * eccentric_detection_volume(
                VDMAX, f_peak_cut, f_goal, cosmological_volume, detection_volume)
            eccentric_detection_val_et = merger_val * eccentric_detection_volume(
                VDMAX_ET, f_peak_cut, f_goal, cosmological_volume, detection_volume)
            if collect_samples:
                sample_data[i, SAMPLE_F_PEAK_E_GOAL] = f_peak_at_e_goal
                sample_data[i, SAMPLE_F_PEAK_ECCENTRIC_CUT] = f_peak_cut
                sample_data[i, SAMPLE_ECCENTRIC_DETECTION_WEIGHT] = eccentric_detection_val
                sample_data[i, SAMPLE_ECCENTRIC_DETECTION_WEIGHT_ET] = eccentric_detection_val_et
            if f_peak_cut >= f_goal:
                eccentric_merger_rate += merger_val
                eccentric_rate += eccentric_detection_val
                eccentric_rate_et += eccentric_detection_val_et
                eccentric_theta += 1.0
                if collect_samples:
                    sample_data[i, SAMPLE_ECCENTRIC_FLAG] = 1.0
            elif collect_samples:
                sample_data[i, SAMPLE_ECCENTRIC_FLAG] = 0.0
                
            if r_over_rG <= 500.0:
                near_smbh_merger_rate += merger_val
                near_smbh_rate += detection_val
                near_smbh_rate_et += detection_val_et
                near_smbh_theta += 1.0

            if collect_samples:
                sample_data[i, SAMPLE_NEAR_SMBH] = (
                    1.0 if r_over_rG <= 500.0 else 0.0
                )

            if M1_obs > 20.0:
                m1_gt20_merger_rate += merger_val
                m1_gt20_rate += detection_val
                m1_gt20_rate_et += detection_val_et
                m1_gt20_theta += 1.0

            if M1_obs > 50.0:
                m1_gt50_merger_rate += merger_val
                m1_gt50_rate += detection_val
                m1_gt50_rate_et += detection_val_et
                m1_gt50_theta += 1.0

            if q_obs < 0.5:
                q_lt05_merger_rate += merger_val
                q_lt05_rate += detection_val
                q_lt05_rate_et += detection_val_et
                q_lt05_theta += 1.0

            if q_obs < 0.3:
                q_lt03_merger_rate += merger_val
                q_lt03_rate += detection_val
                q_lt03_rate_et += detection_val_et
                q_lt03_theta += 1.0

            if M1_obs > 50.0 and q_obs < 0.3:
                m1_gt50_q_lt03_merger_rate += merger_val
                m1_gt50_q_lt03_rate += detection_val
                m1_gt50_q_lt03_rate_et += detection_val_et
                m1_gt50_q_lt03_theta += 1.0

            if q_obs < 0.1:
                q_lt01_merger_rate += merger_val
                q_lt01_rate += detection_val
                q_lt01_rate_et += detection_val_et
                q_lt01_theta += 1.0

    # return rate and acceptance
    if missing_secondary_asd > 0:
        raise ValueError("Specify detector_et for secondary detector reach outside the supplied tables")
    if invalid_cloud_states > 0 and not allow_invalid_cloud_state:
        raise ValueError("Invalid cloud evolution state: extend/check the input table; no GW-only fallback was applied")
    if unsupported_cloud_ratios > 0 and not allow_cloud_q_extrapolation:
        raise ValueError("Cloud host mass ratio outside response-table coverage; extend the q grid before running")
    rate = total_rate / n
    rate_merger = total_merger_rate / n
    acceptance = total_theta / n
    ecc_rate = eccentric_rate / n
    ecc_rate_merger = eccentric_merger_rate / n
    ecc_acc = eccentric_theta / n
    near_rate = near_smbh_rate / n
    near_rate_merger = near_smbh_merger_rate / n
    near_acc = near_smbh_theta / n

    result = DetectionRateResult(
        rate, rate_merger, acceptance,
        ecc_rate, ecc_rate_merger, ecc_acc,
        near_rate, near_rate_merger, near_acc,
        m1_gt20_rate / n, m1_gt20_merger_rate / n, m1_gt20_theta / n,
        m1_gt50_rate / n, m1_gt50_merger_rate / n, m1_gt50_theta / n,
        q_lt03_rate / n, q_lt03_merger_rate / n, q_lt03_theta / n,
        q_lt01_rate / n, q_lt01_merger_rate / n, q_lt01_theta / n,
        total_rate_et / n, eccentric_rate_et / n, near_smbh_rate_et / n,
        m1_gt20_rate_et / n, m1_gt50_rate_et / n,
        q_lt03_rate_et / n, q_lt01_rate_et / n,
        q_lt05_rate / n, q_lt05_merger_rate / n, q_lt05_theta / n,
        q_lt05_rate_et / n,
        m1_gt50_q_lt03_rate / n, m1_gt50_q_lt03_merger_rate / n,
        m1_gt50_q_lt03_theta / n, m1_gt50_q_lt03_rate_et / n,
    )
    return result, sample_data


def detection_run(
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    overwrite: bool = False,
    compress_samples: bool = False,
    **rate_parameters: Any,
) -> DetectionRun:
    """Execute, save, and return a standardized mass-integrated detection run.

    The target integral is ``R_C = integral_{m20<=m10} dm10 dm20
    d rho_p0 [d^3R_merg/(dm10 dm20 d rho_p0)] A_C``, where the host
    integration includes ``xi dn_gal/dM_SMBH``. Here ``A_C=1_C`` for
    intrinsic rates and ``A_C=1_C V_eff`` for ordinary detector cuts.
    In the cosmological model ``V_eff=integral_0^{z_max}(dV_C/dz) dz/(1+z)``.
    The eccentric detector channel restricts that integral to
    ``f_peak,source/(1+z) >= f_goal``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S56), (S58), (S59),
    (S65), and (S67).

    The default run identifier depends on ``MBH_MAX``, ``beta``, and ``mu``.
    Every attempted Monte Carlo event is saved, including rejected events.

    Args:
        output_dir (str | Path | None): Parent directory for run folders.
        run_id (str | None): Optional explicit run identifier.
        overwrite (bool): Replace an existing run with the same identifier.
        compress_samples (bool): Compress the event archive at additional CPU cost.
        **rate_parameters (Any): Arguments accepted by ``detection_rate_tot``.

    Returns:
        DetectionRun: Saved estimate, metadata, samples, and run location.
    """
    signature = inspect.signature(detection_rate_tot)
    bound = signature.bind_partial(**rate_parameters)
    bound.apply_defaults()
    parameters = dict(bound.arguments)
    parameters.pop("return_samples", None)

    default_id = detection_run_id(
        parameters["MBH_MAX"], parameters["beta"], parameters["mu"]
    )
    selected_run_id = run_id or default_id
    if not selected_run_id or any(char in selected_run_id for char in "/\\"):
        raise ValueError("run_id must be a non-empty filename-safe identifier")

    base_dir = (
        Path(output_dir)
        if output_dir is not None
        else OUTPUT_DIR / "rates" / "detection_run"
    )
    run_path = base_dir / selected_run_id
    if run_path.exists() and any(run_path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"detection run already exists: {run_path}; pass overwrite=True to replace it"
        )
    run_path.mkdir(parents=True, exist_ok=True)

    estimate, samples = detection_rate_tot(
        **parameters,
        return_samples=True,
    )

    rate_fields = np.asarray(DetectionRateResult._fields)
    rate_arrays = {
        "schema_version": np.asarray(DETECTION_RUN_SCHEMA_VERSION, dtype=np.int64),
        "fields": rate_fields,
        "mean": np.asarray(estimate.mean, dtype=float),
        "batch_std": np.asarray(estimate.batch_std, dtype=float),
        "stderr": np.asarray(estimate.stderr, dtype=float),
        "n_samples": np.asarray(estimate.n_samples, dtype=np.int64),
        "n_batches": np.asarray(estimate.n_batches, dtype=np.int64),
        "samples_per_batch": np.asarray(estimate.samples_per_batch, dtype=np.int64),
    }
    _atomic_save_npz(run_path / "rates.npz", False, rate_arrays)
    _atomic_save_npz(run_path / "samples.npz", compress_samples, samples)

    metadata = {
        "schema_version": DETECTION_RUN_SCHEMA_VERSION,
        "rate_model_version": RATE_MODEL_VERSION,
        "population_model_version": POPULATION_MODEL_VERSION,
        "population_mass_convention": POPULATION_MASS_CONVENTION,
        "eccentricity_frequency_convention": "Wen peak; observer-frame detection cut; stop at LSO",
        "cloud_missing_data_policy": parameters["invalid_cloud_state_policy"],
        "cloud_response_q_policy": parameters["cloud_response_q_policy"],
        "run_id": selected_run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            name: _serialize_run_parameter(value)
            for name, value in parameters.items()
        },
        "rate_fields": list(DetectionRateResult._fields),
        "sample_fields": list(samples),
        "sample_count": estimate.n_samples,
        "sample_storage": "npz_compressed" if compress_samples else "npz",
        "rejection_codes": {
            str(code): label for code, label in DETECTION_REJECTION_CODES.items()
        },
        "units": {
            "M1_initial": "Msun",
            "M2_initial": "Msun",
            "cloud_host_mass": "Msun",
            "cloud_host_q": "perturber/cloud-host mass ratio",
            "f_peak_eccentric_cut_Hz": "source-frame Hz, used for eccentric selection",
            "eccentric_detection_weight": "yr^-1 per MC draw",
            "eccentric_detection_weight_ET_D": "yr^-1 per MC draw",
            "r_over_rG": "dimensionless",
            "r_pc": "pc",
            "dL_max_Mpc": "Mpc",
            "detection_volume_Mpc3": "Mpc^3",
            "dL_max_ET_D_Mpc": "Mpc",
            "detection_volume_ET_D_Mpc3": "Mpc^3",
            "merger_weight": "Mpc^-3 yr^-1 per MC draw",
            "detection_weight": "yr^-1 per MC draw",
            "detection_weight_ET_D": "yr^-1 per MC draw",
            "BH_age_1_yr": "yr",
            "cloud_alpha1": "initial dimensionless alpha",
            "cloud_alpha1_current": "dimensionless alpha at BH age",
            "cloud_chi1_current": "dimensionless spin at BH age",
            "qc1": "selected physical cloud fraction mu*N/M1(t)",
            "qc211_1": "physical 211 fraction mu*N211/M1(t)",
            "qc322_1": "physical 322 fraction mu*N322/M1(t)",
            "f_peak_at_e_goal_Hz": "Hz",
        },
    }
    metadata_path = run_path / "metadata.json"
    temporary_metadata = metadata_path.with_suffix(".json.tmp")
    temporary_metadata.write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary_metadata.replace(metadata_path)

    return DetectionRun(
        run_id=selected_run_id,
        path=run_path,
        estimate=estimate,
        metadata=metadata,
        samples=samples,
    )


class ComparisonCatalogs:
    """Reuse seeded intrinsic catalogs across panels and Python sessions.

    Disk entries must match parameters, seed and input provenance. Audited
    source signatures allow reuse after the bundle CLI and docstring updates.
    """
    fields = ("M1", "Mtot", "q", "MSMBH", "r_pc", "merger_weight", "valid", "batch_id")

    @staticmethod
    def _compatible_hashes(input_hashes):
        """Canonicalize audited source digests for the comparison cache.

        Map known byte hashes even when an archive refers to older source.
        For fast_rates, verify the supplied byte hash and pin the full AST,
        including docstrings and the cache implementation. Only this method
        is excluded to avoid a self-referential digest.
        """
        import ast

        data_io_baseline = "ecf21bf3c05f9b5d9fe865a529f626779b50a7d8cfbfc41d19c27c2c9641b50f"
        fast_rates_baseline = "94f725b60e37fcd6eb856ff2bd695a61b1f73193d88cedd0d0c884a3649fbe78"
        reviewed_hashes = {
            # The data_io bundle CLI addition and the audited equation documentation.
            ("data_io.py", "be05641204f318958b5ca6ffb43a2b784c40f02e3c6a57dbe6a930ffff6a09e6"):
                data_io_baseline,
            ("data_io.py", "29891a1392f8eb882a2af38cf159e307a13983454bbeabb81867c30e77bf1731"):
                data_io_baseline,
            ("core.py", "9e1602d1c8ca39b6f2e39d0d3491d36e473e1e97f8317f78ef878d6de2206fbe"):
                "371e0e04aaf9b7aeb365e71c4b8cece08798b4672c5a64544a652fafd1100ee9",
            ("cloud_qc.py", "460423418749e2a962af5fadd20fabd419a33bc5c20e1c681718eba7b9cfd798"):
                "fcce9b0279fd49c4ca0fbbc7918df98e13063592f211d84e564a28257d2dcb8f",
            ("fast_rates.py", "b1eef6e05f1e4bcd017f256a8c1b3748551ac674632d04700006a057a3229a0a"):
                fast_rates_baseline,
        }
        reviewed_fast_rates_ast = {
            "5f2c9f5f40117bdab2c6d138c99685e50f70082db5e36d57d07a6cc8efb9a67e",
            "38f309112d1a32a4723ba624e0af594ab31892a09c29485d93ca6688d33f820b",
        }

        hashes = dict(input_hashes)
        for name, digest in hashes.items():
            path = Path(name)
            known = reviewed_hashes.get((path.name, digest))
            if known is not None:
                hashes[name] = known
                continue
            if path.name != "fast_rates.py" or not path.is_file():
                continue
            source = path.read_bytes()
            if hashlib.sha256(source).hexdigest() != digest:
                continue
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == "ComparisonCatalogs":
                    node.body = [
                        member for member in node.body
                        if not (isinstance(member, ast.FunctionDef)
                                and member.name == "_compatible_hashes")
                    ]
            signature = hashlib.sha256(ast.dump(tree).encode()).hexdigest()
            if signature in reviewed_fast_rates_ast:
                hashes[name] = fast_rates_baseline
        return hashes

    def __init__(self, parameters, output_dir, cloud_tab, qc_tab, cloud_table, input_hashes):
        self.parameters = dict(parameters)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cloud_tab = cloud_tab
        self.qc_tab = _coerce_cloud_qc_tab_data(qc_tab)
        physical_qc = self.qc_tab is not None and len(self.qc_tab) == 12 and self.qc_tab[-1] == 1
        self.eps_convention = "physical" if physical_qc else "legacy"
        self.cloud_table, self.input_hashes = cloud_table, dict(input_hashes)
        # Include the modules that prepare rate inputs, weights, and random draws.
        for name in ("rate_inputs.py", "rate_results.py", "rate_population.py", "rate_numerics.py"):
            path = Path(__file__).resolve().with_name(name)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            supplied = self.input_hashes.setdefault(str(path), digest)
            if supplied != digest:
                raise ValueError(f"Comparison inputs changed after hashing: {path}")
        self.cache_hashes = self._compatible_hashes(self.input_hashes)
        self.cache = {}

    def _comparison_hashes(self, parameters):
        """Pin the empirical prior only for runs that select it."""
        _, selector = _prepare_spin_distribution(
            parameters.get("spin_distribution", SPIN_DISTRIBUTION_DEFAULT)
        )
        if selector != SPIN_DISTRIBUTION_GWTC5:
            return self.input_hashes, self.cache_hashes
        if _GWTC5_SPIN_SHA256 is None:
            raise FileNotFoundError(_GWTC5_SPIN_MISSING)
        name = str(_GWTC5_SPIN_PATH)
        digest = hashlib.sha256(_GWTC5_SPIN_PATH.read_bytes()).hexdigest()
        if digest != _GWTC5_SPIN_SHA256 or self.input_hashes.get(name, digest) != digest:
            raise ValueError(f"GWTC-5 spin table changed. Restart Python and refresh inputs: {name}")
        return self.input_hashes | {name: digest}, self.cache_hashes | {name: digest}

    def _load(self, run_dir, parameters, seed, cache_hashes):
        """Load a complete archive; fail clearly rather than overwrite bad data."""
        for name in ("metadata.json", "rates.npz", "catalog.npz"):
            if not (run_dir / name).is_file():
                raise FileNotFoundError(f"Incomplete comparison cache: {run_dir / name}")
        metadata = json.loads((run_dir / "metadata.json").read_text())
        if (metadata["parameters"] != parameters or metadata["seed"] != seed
                or self._compatible_hashes(metadata["input_sha256"]) != cache_hashes
                or metadata.get("numba_threads") != 1
                or metadata.get("eps_convention") != self.eps_convention):
            raise ValueError(f"Comparison cache provenance mismatch: {run_dir}")
        with np.load(run_dir / "rates.npz", allow_pickle=False) as saved:
            fields = tuple(str(value) for value in saved["fields"])
            estimate = DetectionRateEstimate(
                **{name: _upgrade_detection_rate_values(fields, saved[name])
                   for name in ("mean", "batch_std", "stderr")},
                **{name: int(saved[name]) for name in (
                    "n_samples", "n_batches", "samples_per_batch")},
            )
        if (estimate.n_samples != parameters["n"]
                or estimate.n_batches != parameters["n_batches"]
                or estimate.samples_per_batch != parameters["n"] // parameters["n_batches"]):
            raise ValueError(f"Comparison cache sample counts mismatch: {run_dir}")
        with np.load(run_dir / "catalog.npz", allow_pickle=False) as saved:
            catalog = {field: saved[field] for field in self.fields}
        if any(values.shape != (parameters["n"],) for values in catalog.values()):
            raise ValueError(f"Comparison cache catalog shape mismatch: {run_dir}")
        return estimate, catalog

    def __call__(self, cloud, **prescription):
        """Load or estimate the intrinsic rate along with its event catalog.

        Each category is ``R_C=sum_i W_merg,i 1_C(i)/N`` in
        Mpc^-3 yr^-1, where the denominator includes rejected draws.
        The intrinsic rate measure is from Khalaf et al.
        (arXiv:2609.12052v1), Eqs. (S53), (S54), (S58), and (S65).
        """
        parameters = {**self.parameters, **prescription, 'cloud': cloud}
        seed = 12345 if cloud else 12346
        input_hashes, cache_hashes = self._comparison_hashes(parameters)
        key_data = dict(parameters=parameters, seed=seed, input_sha256=cache_hashes)
        if self.eps_convention == "physical":
            key_data["eps_convention"] = self.eps_convention
        cache_key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
        run_name = ('cloud_' if cloud else 'gw_') + cache_key[:16]
        run_dir = self.output_dir / run_name
        if cache_key not in self.cache and not run_dir.exists():
            # Earlier versions named directories with raw source hashes. Find
            # equivalent reviewed entries without renaming or rewriting them.
            prefix = 'cloud_' if cloud else 'gw_'
            for metadata_path in sorted(self.output_dir.glob(prefix + '*/metadata.json')):
                try:
                    metadata = json.loads(metadata_path.read_text())
                except (OSError, ValueError):
                    continue
                if (metadata.get('parameters') == parameters
                        and metadata.get('seed') == seed
                        and metadata.get('eps_convention') == self.eps_convention
                        and self._compatible_hashes(metadata.get('input_sha256', {})) == cache_hashes):
                    run_dir = metadata_path.parent
                    break
        if cache_key in self.cache:
            estimate, run_dir = self.cache[cache_key]
            with np.load(run_dir / 'catalog.npz', allow_pickle=False) as saved:
                catalog = {field: saved[field] for field in self.fields}
        elif run_dir.exists():
            estimate, catalog = self._load(run_dir, parameters, seed, cache_hashes)
            print(f"Loaded comparison catalog: {run_dir}", flush=True)
        else:
            print(f"Computing {('cloud' if cloud else 'GW')}: p0={parameters['p0']}, A={parameters['r_infl_A']}, B={parameters['r_infl_B']}, xi={parameters['xi']}", flush=True)
            previous_threads = get_num_threads()
            try:
                set_num_threads(1)
                seed_monte_carlo(seed)
                estimate, full_catalog = detection_rate_tot(**parameters, cloud_tab_data=self.cloud_tab, cloud_qc_tab_data=self.qc_tab, return_samples=True)
            finally:
                set_num_threads(previous_threads)
            catalog = {field: full_catalog[field] for field in self.fields}
            del full_catalog
            run_dir.mkdir(exist_ok=True)
            np.savez_compressed(run_dir / 'catalog.npz', **catalog)
            np.savez(run_dir / 'rates.npz', fields=np.asarray(DetectionRateResult._fields), mean=np.asarray(estimate.mean), batch_std=np.asarray(estimate.batch_std), stderr=np.asarray(estimate.stderr), n_samples=estimate.n_samples, n_batches=estimate.n_batches, samples_per_batch=estimate.samples_per_batch)
            metadata = dict(parameters=parameters, seed=seed, numba_threads=1, cloud_table=str(self.cloud_table), eps_convention=self.eps_convention, input_sha256=input_hashes, common_random_numbers=True, units='Mpc^-3 yr^-1 in archives; Gpc^-3 yr^-1 in printed rates and figures')
            (run_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        valid = catalog['valid'] & np.isfinite(catalog['merger_weight']) & (catalog['merger_weight'] > 0.0)
        batch_size = parameters['n'] // parameters['n_batches']
        np.testing.assert_array_equal(np.bincount(catalog['batch_id'], minlength=parameters['n_batches']), batch_size)
        for field, selected in (('rate_merger', valid), ('m1_gt50_rate_merger', valid & (catalog['M1'] > 50.0)), ('q_lt03_rate_merger', valid & (catalog['q'] < 0.3))):
            batch_values = np.bincount(catalog['batch_id'], weights=np.where(selected, catalog['merger_weight'], 0.0), minlength=parameters['n_batches']) / batch_size
            np.testing.assert_allclose(batch_values.mean(), getattr(estimate.mean, field), rtol=2e-10, atol=1e-25)
            np.testing.assert_allclose(batch_values.std(ddof=1), getattr(estimate.batch_std, field), rtol=2e-10, atol=1e-25)
            np.testing.assert_allclose(batch_values.std(ddof=1) / np.sqrt(parameters['n_batches']), getattr(estimate.stderr, field), rtol=2e-10, atol=1e-25)
            assert getattr(estimate.mean, field) <= estimate.mean.rate_merger
        self.cache[cache_key] = (estimate, run_dir)
        return (estimate, catalog)


def compare_cosmological_rate(label, *, n_samples, distance_table, volume_table, **case_kwargs):
    """Compare cosmological and Euclidean O4 rates using the same sampled binaries.

    Over the shared support define ``W_cos,i=W_merg,i V_eff,i`` and
    ``W_E,i=W_cos,i (4 pi D_i(0)^3/3)/V_eff,i``. Report the means
    over all attempted draws and the ratio ``R_cos/R_E``, for total
    and high-primary-mass channels. The effective volume is from
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S59), (S60); the
    Euclidean volume is Gondan et al. (arXiv:1711.09989v2), Eq. (C4).

    Args:
        label: Identifier included in each returned row.
        n_samples: Number of draws; must satisfy the default mass-strata layout.
        distance_table: Matching equal-mass (mass, rho, dL_squared) table in Mpc^2.
        volume_table: Matching cosmological volume/reach interpolation payload.
        **case_kwargs: Additional detection_rate_tot physical parameters.

    Returns:
        list: (label, subset, Euclidean rate, cosmological rate, ratio) rows
            for total and M1>50 subsets, with both rates in yr^-1. The fixed
            diagnostic uses beta=1.01, masses 5--100 Msun, and one batch.
    """
    _, samples = detection_rate_tot(n=n_samples, n_batches=1, beta=1.01, MBH_MIN=5.0, MBH_MAX=100.0, detection_volume=True, cosmological_volume=True, dL2_tab_data=distance_table, Vdet_cosmo_tab_data=volume_table, return_samples=True, **case_kwargs)
    m_grid, rho_grid, dL2_grid = distance_table
    V_new = samples['detection_volume_Mpc3']
    w_new = samples['detection_weight']
    valid = np.isfinite(V_new) & (V_new > 0.0) & np.isfinite(w_new) & (w_new != 0.0)
    V_old = np.full(len(w_new), np.nan)
    for i in np.flatnonzero(valid):
        dL2_old = interpolate_equal_mass_dL2(samples['Mtot'][i], samples['q'][i], samples['rho_p0'][i], m_grid, rho_grid, dL2_grid)
        if dL2_old > 0.0:
            V_old[i] = 4.0 * np.pi / 3.0 * dL2_old ** 1.5
    valid &= np.isfinite(V_old) & (V_old > 0.0)
    w_old = np.zeros_like(w_new)
    w_old[valid] = w_new[valid] * V_old[valid] / V_new[valid]
    rows = []
    for subset, selection in (('total', valid), ('M1 > 50', valid & (samples['m1_gt50'] > 0.5))):
        old_rate = np.sum(w_old[selection]) / len(w_old)
        new_rate = np.sum(w_new[selection]) / len(w_new)
        rows.append((label, subset, old_rate, new_rate, new_rate / old_rate))
    return rows
