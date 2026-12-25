"""Intrinsic GW capture in galactic nuclei, with reproducible Sobol integration.

The physical prescriptions follow ``fast_rates.py`` (the S11 notebook settings),
but integrate the pericenter analytically and expose the normalization choices.
No cloud model, detector selection, or cosmological volume enters this module.
Rates are source-time rates in Gpc^-3 yr^-1.  No redshift evolution is assumed.
"""

from dataclasses import dataclass
import math

import numpy as np
from numba import njit
from scipy.special import gammaln
from scipy.stats import qmc


# Match the numerical constants used by core.py / fast_rates.py.
G_PC_MSUN = 1.47662 / 3.0856e13  # G/c^2, pc / Msun
C_PC_YR = 299792.0 * (365.25 * 24 * 3600) / 3.0856e13
CHANNELS = ("total", "m1_gt50", "q_lt03", "joint")
CONVENTIONS = ("normalized", "legacy")


@dataclass(frozen=True)
class GNConfig:
    """Parameters for the intrinsic GW-only galactic-nucleus model.

    The adopted influence radius is r0/pc = 10^B (H/10^8 Msun)^A,
    and the cusp exponent is alpha_i = 3/2+p0 m_i/m_max, with H the SMBH
    mass. Khalaf et al. (arXiv:2609.12052v1), Eqs. (S40)-(S42), (S71)-(S72).
    """

    mass_min: float = 5.0
    p0: float = 0.5
    xi: float = 7.5
    host_min: float = 1e5
    host_max: float = 1e7
    r_infl_A: float = 0.75
    r_infl_B: float = 1.601
    rho_min: float = 8.0
    rho_max: float = 1e4
    primary_cut: float = 50.0
    q_cut: float = 0.3
    population: str = "fixed"
    accumulation_time_gyr: float = 12.0

    def __post_init__(self):
        if self.population not in ("fixed", "rasskazov"):
            raise ValueError("population must be fixed or rasskazov")
        if self.accumulation_time_gyr < 0:
            raise ValueError("accumulation_time_gyr must be nonnegative")
        if not all(np.isfinite(v) for k, v in vars(self).items() if k != "population"):
            raise ValueError("All GN parameters must be finite")
        if not (self.mass_min > 0 and 0 <= self.p0 < 1.5 and self.xi > 0):
            raise ValueError("Require mass_min>0, 0<=p0<1.5, xi>0")
        if not (0 < self.host_min < self.host_max):
            raise ValueError("Require 0<host_min<host_max")
        if not (0 < self.rho_min < self.rho_max and 0 < self.q_cut <= 1):
            raise ValueError("Require 0<rho_min<rho_max and 0<q_cut<=1")
        if self.primary_cut <= 0:
            raise ValueError("primary_cut must be positive")


@dataclass
class RateScan:
    """Arrays indexed by (convention, beta, Mmax, channel).

    For channel C, R_C = mean_s R_(s,C) and SE_C = std_s(R_(s,C))/sqrt(N_s),
    using independent Sobol scrambles s. This numerical summary is applied to
    the intrinsic rate of Khalaf et al. (arXiv:2609.12052v1), Eq. (S58).

    ``replicate_rates`` additionally has a leading independent-scramble axis.
    ``stderr`` is numerical integration error, not astrophysical uncertainty.
    """

    betas: np.ndarray
    mmax_values: np.ndarray
    rates: np.ndarray
    stderr: np.ndarray
    replicate_rates: np.ndarray
    config: GNConfig
    power: int
    scrambles: int
    seed: int
    velocity_nodes: int
    channels: tuple = CHANNELS
    conventions: tuple = CONVENTIONS


def _log_mass_normalization(beta, mass_min, mass_max):
    """Stable log normalization of m^-beta, including beta=1.

    ln C = -ln integral_(m_min)^(m_max) m^(-beta) dm.
    For beta = 1, C = 1/ln(m_max/m_min). Khalaf et al. (arXiv:2609.12052v1),
    Eq. (S44), using its continuous normalization at beta = 1.
    """
    exponent = 1.0 - np.asarray(beta, dtype=float)
    log_range = math.log(mass_max / mass_min)
    x = exponent * log_range
    ratio = np.ones_like(x)
    np.divide(np.expm1(x), x, out=ratio, where=(x != 0))
    return -exponent * math.log(mass_min) - math.log(log_range) - np.log(ratio)


def normalized_mass_pdf(mass, beta, mass_min, mass_max):
    """Unit-normalized truncated power law, with a continuous beta=1 limit.

    On [a,b], F(m) = m^(-beta) / integral_a^b x^(-beta) dx; F = 0 outside.
    At beta = 1 this gives 1 / [m ln(b/a)], the normalized limit of
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S44).
    """
    if not (np.isfinite(beta) and 0 < mass_min < mass_max):
        raise ValueError("Require finite beta and 0<mass_min<mass_max")
    mass = np.asarray(mass, dtype=float)
    safe_mass = np.maximum(mass, np.finfo(float).tiny)
    density = np.exp(_log_mass_normalization(beta, mass_min, mass_max)
                     - beta * np.log(safe_mass))
    return np.where((mass >= mass_min) & (mass <= mass_max), density, 0.0)


def velocity_normalization(alpha, convention="normalized"):
    """C_v for the 3D density C_v (1-vbar^2)^(alpha-3/2).

    C_v = Gamma(alpha+1) / [pi^(3/2) Gamma(alpha-1/2)] for alpha > 1/2.
    Then integral_(|u|<1) C_v (1-u^2)^(alpha-3/2) d^3u = 1, with u = v/v_esc.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S42), (S46).
    The historical branch multiplies C_v by (2 alpha-1)/(alpha-1)^2.
    """
    alpha = np.asarray(alpha, dtype=float)
    if np.any(alpha <= 0.5) or np.any(~np.isfinite(alpha)):
        raise ValueError("alpha must be finite and greater than 1/2")
    value = np.exp(gammaln(alpha + 1) - 1.5 * np.log(np.pi)
                   - gammaln(alpha - 0.5))
    if convention == "legacy":
        if np.any(alpha == 1):
            raise ValueError("Legacy velocity normalization is singular at alpha=1")
        value *= (2 * alpha - 1) / (alpha - 1)**2
    elif convention != "normalized":
        raise ValueError("Unknown normalization convention")
    return value


@njit(cache=not __package__)
def _relative_speed_integral(u, p1, p2, nodes, weights):
    """Unnormalized relative-speed PDF from Gondan et al. Appendix B.

    For 0 < u < 2, U(u) = 4 pi^2 u/(1+p2) times the integral from
    u-1 to 1 of x (1-x^2)^p1 [1-(x-u)^2]^(1+p2) dx; U = 0 outside.
    Here u = w/v_esc. Khalaf et al. (arXiv:2609.12052v1), Eqs. (S48)-(S49).

    For u<1 the negative-x part is paired with positive x before integration,
    avoiding catastrophic cancellation as u tends to zero.
    """
    if u <= 0.0 or u >= 2.0:
        return 0.0
    integral = 0.0
    if u < 1.0:
        split = 1.0 - u
        for k in range(len(nodes)):
            x = 0.5 * split * (nodes[k] + 1)
            base = max(0.0, 1.0 - x*x)**p1
            a = max(0.0, 1.0 - (x-u)**2)
            b = max(0.0, 1.0 - (x+u)**2)
            integral += 0.5 * split * weights[k] * x * base * (
                a**(p2+1) - b**(p2+1))
            x = split + 0.5 * u * (nodes[k] + 1)
            integral += 0.5 * u * weights[k] * x * (
                max(0.0, 1.0-x*x)**p1
                * max(0.0, 1.0-(x-u)**2)**(p2+1))
    else:
        width = 2.0 - u
        for k in range(len(nodes)):
            x = u - 1.0 + 0.5 * width * (nodes[k] + 1)
            integral += 0.5 * width * weights[k] * x * (
                max(0.0, 1.0-x*x)**p1
                * max(0.0, 1.0-(x-u)**2)**(p2+1))
    return 4 * math.pi**2 * u / (p2 + 1) * integral


def relative_speed_pdf(u, p1, p2, *, nodes=96, convention="normalized"):
    """Relative speed u=|v1-v2|/v_escape on [0,2].

    P(u) = C_v(3/2+p1) C_v(3/2+p2) U(u), u = |v1-v2|/v_esc.
    U is the convolution on [0,2] in Khalaf et al. (arXiv:2609.12052v1),
    Eqs. (S48)-(S49); the unit normalization uses Eq. (S46).
    The legacy choice uses the rescaled C_v from velocity_normalization.
    """
    if p1 < 0 or p2 < 0 or nodes < 8:
        raise ValueError("Require p1,p2>=0 and nodes>=8")
    x, w = np.polynomial.legendre.leggauss(nodes)
    values = np.asarray(u, dtype=float)
    cv = (velocity_normalization(1.5+p1, convention)
          * velocity_normalization(1.5+p2, convention))
    result = np.array([cv*_relative_speed_integral(float(v), p1, p2, x, w)
                       for v in values.ravel()]).reshape(values.shape)
    return result


def capture_pericenter_width(speed, eta, rho_min=8.0, rho_max=1e4):
    """Allowed pericenter width from the leading quadrupole GW capture bound.

    With w = v/c, eta = m1 m2/(m1+m2)^2 and rho = r_p c^2/(G M_tot),
    rho_cap = (340 pi eta/3)^(2/7) w^(-4/7)/2 and
    Delta_rho = max(0, min(rho_cap,rho_max)-rho_min). The capture radius
    is Eq. (18) of O'Leary et al. (arXiv:0807.2638v2); the finite window
    defaults to the bounds of Khalaf et al. (arXiv:2609.12052v1), Eq. (7).
    """
    speed = np.asarray(speed, dtype=float)
    if np.any(speed < 0) or not (0 < eta <= 0.25 and 0 < rho_min < rho_max):
        raise ValueError("Invalid relative speed, symmetric mass ratio, or bounds")
    with np.errstate(divide="ignore"):
        rho_capture = 0.5 * (340*math.pi/3 * eta)**(2/7) * speed**(-4/7)
    return np.maximum(0.0, np.minimum(rho_max, rho_capture) - rho_min)


@njit(cache=not __package__)
def rasskazov_zeta(mass, host_mass, radius_pc, time_gyr=12.0):
    """Return the fitted enhancement for instantaneous black-hole formation.

    zeta = 1 + 7.5 [1 - (1+1.016 (T/t_DF)^0.740)^(-0.1308)],
    t_DF/Gyr = 3.8 (m/10 Msun)^(-1) (r0/3 pc)^(3/2) (H/4e6 Msun)^(1/2).
    Rasskazov & Kocsis (arXiv:1902.03242v2), Eqs. (18c), (21)-(23), with
    gamma_in = 1.5 and gamma_out = 3.2.

    Masses are in Msun, influence radius in pc, and elapsed time in Gyr.
    """
    if mass <= 0 or host_mass <= 0 or radius_pc <= 0 or time_gyr < 0:
        raise ValueError("Require positive masses/radius and nonnegative time")
    tdf = 3.8 * (mass/10.0)**-1 * (radius_pc/3.0)**1.5 * (host_mass/4e6)**0.5
    return 1.0 + 7.5 * (-math.expm1(-0.1308 * math.log1p(1.016*(time_gyr/tdf)**0.740)))


@njit(cache=not __package__)
def _replicate(points, betas, log_mass_norms, mmax, parameters, nodes, weights, regions):
    """Estimate the selected intrinsic rates in one scrambled Sobol draw set.

    R_C = xi integral dH (dn_gal/dH) integral_(m2<=m1) dm1 dm2
    integral dr du (d^3 Gamma / dr du d rho) Delta_rho(w,eta) I_C.
    Here the differential kernel is the GW-only integrand before its capture
    step, Delta_rho is the allowed width, and I_C is the mass-cut indicator.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S51)-(S53), (S55)-(S58).
    The normalized and historical weights are evaluated on the same points."""
    (mmin, p0, xi, hmin, hmax, A, B, rho_min, rho_max, mcut, qcut, population, time_gyr) = parameters
    out = np.zeros((2, len(betas), len(regions)))
    log_mass_range = math.log(mmax/mmin)
    log_host_range = math.log(hmax/hmin)
    for row in points:
        # Logarithmic proposals resolve steep mass functions and central cusps.
        m1 = mmin * math.exp(log_mass_range * row[0])
        log_secondary_range = math.log(m1/mmin)
        m2 = mmin * math.exp(log_secondary_range * row[1])
        H = hmin * math.exp(log_host_range * row[2])
        rmax_pc = 10**B * (H/1e8)**A
        rmax = rmax_pc/(G_PC_MSUN*H)
        common_rmin = (6.9e-5/(G_PC_MSUN*H) * (H/4e6)**0.69
                       * (rmax_pc/3)**0.31)
        rmin1 = common_rmin * (m1/20)**0.28
        rmin2 = common_rmin * (m2/20)**0.28
        rmin = max(rmin1, rmin2)
        if rmin >= rmax:
            continue
        log_radial_range = math.log(rmax/rmin)
        s = rmin * math.exp(log_radial_range*row[3])
        vmax = math.sqrt(2/s)
        mass_ratio = m2/m1
        eta = mass_ratio/(1+mass_ratio)**2
        capture_coefficient = 0.5*(340*math.pi/3*eta)**(2/7)
        u_max = min(2.0, (capture_coefficient/rho_min)**(7/4)/vmax)
        u = u_max * row[4]
        if u <= 0:
            continue
        rho_width = min(rho_max, capture_coefficient*(vmax*u)**(-4/7))-rho_min
        if rho_width <= 0:
            continue
        p1, p2 = p0*m1/mmax, p0*m2/mmax
        a1, a2 = 1.5+p1, 1.5+p2
        cr1 = (3-a1)/(4*math.pi*(rmax**(3-a1)-rmin1**(3-a1)))
        cr2 = (3-a2)/(4*math.pi*(rmax**(3-a2)-rmin2**(3-a2)))
        cv1 = math.gamma(a1+1)/(math.pi**1.5*math.gamma(a1-0.5))
        cv2 = math.gamma(a2+1)/(math.pi**1.5*math.gamma(a2-0.5))
        speed_pdf = cv1*cv2*_relative_speed_integral(u, p1, p2, nodes, weights)
        nbh = 2e4 * H/4.3e6
        population_weight = 1.0
        if population == 1:
            # dN/dm = (2 eta_BH H) F(m) zeta(m,H), eta_BH=0.00286 / Msun.
            # Do not renormalize F*zeta: accumulation adds BHs.
            population_weight = (2*0.00286*H/nbh)**2 * (
                rasskazov_zeta(m1,H,rmax_pc,time_gyr)
                * rasskazov_zeta(m2,H,rmax_pc,time_gyr))
        host_density = 3.2e-11 * (H/1.3e8)**(-1.25) * math.exp(-H/1.3e8)
        kernel = (8*math.pi**2 * (G_PC_MSUN*(m1+m2))**2
                  * nbh**2 * cr1*cr2/(G_PC_MSUN*H)**3
                  * s**(2-a1-a2) * C_PC_YR * host_density * xi
                  * speed_pdf * rho_width/(vmax*u))
        jacobian = (m1*log_mass_range * m2*log_secondary_range
                    * H*log_host_range * s*log_radial_range * u_max)
        value = kernel*jacobian*1e9*population_weight
        # Legacy: unnormalized velocities, shared inner radial normalization,
        # and the extra factor two on the ordered triangular mass domain.
        legacy_factor = (2 * (2*a1-1)/(a1-1)**2 * (2*a2-1)/(a2-1)**2
            * (rmax**(3-a1)-rmin1**(3-a1))/(rmax**(3-a1)-rmin**(3-a1))
            * (rmax**(3-a2)-rmin2**(3-a2))/(rmax**(3-a2)-rmin**(3-a2)))
        selected = np.empty(len(regions), dtype=np.bool_)
        for channel in range(len(regions)):
            lo_m, hi_m, lo_q, hi_q = regions[channel]
            selected[channel] = lo_m < m1 < hi_m and lo_q < mass_ratio < hi_q
        log_mass_product = math.log(m1*m2)
        for b in range(len(betas)):
            v = value*math.exp(2*log_mass_norms[b]-betas[b]*log_mass_product)
            for convention in range(2):
                vconv = v if convention == 0 else v*legacy_factor
                for channel in range(len(regions)):
                    if selected[channel]:
                        out[convention,b,channel] += vconv
    return out/len(points)


def scan_rates(betas, mmax_values, *, config=GNConfig(), power=14,
               scrambles=8, seed=20261125, velocity_nodes=64, progress=None,
               regions=None):
    """Integrate GW-only rates for a beta/Mmax grid with paired normalizations.

    R_C = xi integral dH (dn_gal/dH) integral_(m2<=m1) dm1 dm2
    integral dr du (d^3 Gamma / dr du d rho) Delta_rho(w,eta) I_C.
    Here the differential kernel is the GW-only integrand before its capture
    step, Delta_rho is the allowed width, and I_C is the mass-cut indicator.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S51)-(S53), (S55)-(S58).
    The normalized and historical weights are evaluated on the same points.

    Each scramble has ``2**power`` Sobol points. The same points are reused
    across Mmax values to reduce numerical noise in contours; independent
    scrambles provide the numerical standard errors. Beta is reweighted exactly
    within each Mmax integration. ``progress(i,n,mmax)`` runs after each column.
    The primary-mass and mass-ratio channel names encode the configured
    thresholds, keeping ``m1_gt50`` and ``q_lt03`` for the defaults.
    Optional ``regions`` maps extra channel names to
    ``(m1_min, m1_max, q_min, q_max)``. These open-interval cuts are applied to
    each sample and appended to the four standard channels. This permits a
    comparison restricted to an observation's actually digitized support.
    """
    betas = np.atleast_1d(np.asarray(betas, dtype=float))
    masses = np.atleast_1d(np.asarray(mmax_values, dtype=float))
    if (betas.ndim != 1 or masses.ndim != 1 or not betas.size or not masses.size
            or np.any(~np.isfinite(betas)) or np.any(~np.isfinite(masses))
            or np.any(masses <= config.mass_min)):
        raise ValueError("Use nonempty finite 1D beta/Mmax arrays; Mmax>mass_min")
    if not (isinstance(power, int) and 4 <= power <= 24
            and isinstance(scrambles, int) and scrambles >= 2
            and isinstance(velocity_nodes, int) and velocity_nodes >= 8):
        raise ValueError("Require integer power in [4,24], scrambles>=2, nodes>=8")
    nodes, weights = np.polynomial.legendre.leggauss(velocity_nodes)
    bounds = [(0, np.inf, 0, 1), (config.primary_cut, np.inf, 0, 1),
              (0, np.inf, 0, config.q_cut),
              (config.primary_cut, np.inf, 0, config.q_cut)]
    mass_label = np.format_float_positional(float(config.primary_cut), trim="-")
    q_label = np.format_float_positional(float(config.q_cut), trim="-").replace(".", "")
    names = ["total", f"m1_gt{mass_label}", f"q_lt{q_label}", "joint"]
    for name, bound in (regions or {}).items():
        if name in names or not isinstance(name, str) or not name:
            raise ValueError("Extra region names must be nonempty and unique")
        if len(bound) != 4:
            raise ValueError("Each region needs m1_min,m1_max,q_min,q_max")
        lo_m, hi_m, lo_q, hi_q = np.asarray(bound, dtype=float)
        if not (0 <= lo_m < hi_m and 0 <= lo_q < hi_q <= 1
                and np.isfinite(lo_m) and np.isfinite(lo_q) and np.isfinite(hi_q)):
            raise ValueError("Invalid mass or mass-ratio region bounds")
        names.append(name)
        bounds.append(bound)
    bounds = np.asarray(bounds, dtype=float)
    points = [qmc.Sobol(5, scramble=True, seed=seed+i).random_base2(power)
              for i in range(scrambles)]
    estimates = np.zeros((scrambles, 2, len(betas), len(masses), len(names)))
    parameters = np.asarray([v for k,v in vars(config).items()
                             if k not in ("population", "accumulation_time_gyr")]
                            + [float(config.population == "rasskazov"),
                               config.accumulation_time_gyr])
    for j, mmax in enumerate(masses):
        normalizations = _log_mass_normalization(betas, config.mass_min, mmax)
        for replicate, sample in enumerate(points):
            estimates[replicate,:,:,j,:] = _replicate(
                sample, betas, normalizations, mmax, parameters, nodes, weights, bounds)
        if progress is not None:
            progress(j+1, len(masses), float(mmax))
    return RateScan(betas, masses, estimates.mean(axis=0),
                    estimates.std(axis=0, ddof=1)/math.sqrt(scrambles),
                    estimates, config, power, scrambles, seed, velocity_nodes,
                    channels=tuple(names))
