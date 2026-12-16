"""Accelerate corrected, full-inspiral detector tables with SciPy Bessel J.

The default discretization is the one in ``fast_rates.dLmax_squared``:
logit-e trapezoids, the same harmonic cutoff, and midpoint harmonic blocks.
Only Bessel evaluation and reuse across masses differ. This module does not
write tables or mutate the detector selected by ``fast_rates``. A caller must
save its normal table provenance plus ``backend_provenance()``.

``nmax_multiplier`` and ``block_scale`` are diagnostic controls: defaults
reproduce the direct calculation, larger cutoffs and smaller blocks test its
convergence. Finite observation windows are intentionally unsupported because
their starting eccentricity depends on the masses.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.special import jv

if __package__:
    from . import fast_rates as rates
else:
    import fast_rates as rates


BACKEND_VERSION = "scipy-jv-block-reuse-v1"


def backend_provenance():
    """Metadata to accompany the physical model and ASD table provenance."""
    return {
        "detector_builder_backend": BACKEND_VERSION,
        "detector_builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "detector_builder_scipy_version": scipy.__version__,
    }


@dataclass(frozen=True)
class RadiationKernel:
    """Mass-independent harmonic frequencies and quadrature weights.

    For x = ln[e/(1-e)], the discretized weight is
    W_(e,n) = Delta_n g(n,e) s(e,e0) (1-e) Delta_x / n^2,
    with half weight at the two endpoints. In G=c=1 units,
    M_tot f_n = n(1-e)^(3/2)/(2 pi rho_p(e)^(3/2)).
    O'Leary et al. (arXiv:0807.2638v2), Eqs. (52), (55)-(56), and
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S63)-(S64). In Eq. (56)
    the code uses the Peters-invariant factor (1+e0)^2.

    ``frequency_times_mass`` is Hz Msun; divide by total mass in Msun.
    ``weights`` already includes dn, de/e, and the logit trapezoid weights.
    A single column is retained in memory and can serve arbitrarily many
    masses or detector ASDs. No unbounded global kernel cache is used.
    """

    frequency_times_mass: np.ndarray
    weights: np.ndarray
    rho_p0: float
    e0: float
    n_e: int
    nmax_multiplier: float
    block_scale: float


def _positive_finite(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _harmonic_blocks(maximum, block_scale):
    starts, widths = [], []
    start = 1
    while start <= maximum:
        width = 1 if start < 50 else (5 if start < 500 else int(start / 50))
        if start >= 50:
            width = max(1, int(width * block_scale))
        starts.append(start)
        widths.append(width)
        start += width
    return np.asarray(starts, dtype=np.int64), np.asarray(widths, dtype=np.int64)


def prepare_radiation_kernel(rho_p0, *, e0=.99, n_e=4097,
                             nmax_multiplier=1., block_scale=1.):
    """Evaluate the harmonic weights for one initial pericenter column.

    Write J_k = J_(n+k)(n e). The Peters-Mathews power is
    g(n,e) = n^4/32 [A^2 + (1-e^2) B^2 + 4 J_0^2/(3 n^2)],
    A = J_(-2) - 2e J_(-1) + 2 J_0/n + 2e J_1 - J_2,
    B = J_(-2) - 2 J_0 + J_2. With h(e) = 1 + 121 e^2/304,
    s = (e/e0)^(24/19) [h(e)/h(e0)]^(1740/2299) (1+e0)^2
        (1-e^2)^(3/2) / [1 - 183 e^2/304 - 121 e^4/304].

    For x = ln[e/(1-e)], the discretized weight is
    W_(e,n) = Delta_n g(n,e) s(e,e0) (1-e) Delta_x / n^2,
    with half weight at the two endpoints. In G=c=1 units,
    M_tot f_n = n(1-e)^(3/2)/(2 pi rho_p(e)^(3/2)).
    O'Leary et al. (arXiv:0807.2638v2), Eqs. (52), (55)-(56), and
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S63)-(S64). In Eq. (56)
    the code uses the Peters-invariant factor (1+e0)^2.
    """
    rho_p0 = _positive_finite(rho_p0, "rho_p0")
    e0 = float(e0)
    if not np.isfinite(e0) or not 0 < e0 < 1:
        raise ValueError("e0 must satisfy 0 < e0 < 1")
    if not isinstance(n_e, (int, np.integer)) or n_e < 2:
        raise ValueError("n_e must be an integer at least 2")
    nmax_multiplier = _positive_finite(nmax_multiplier, "nmax_multiplier")
    block_scale = _positive_finite(block_scale, "block_scale")
    e_lso = rates.eLSO(rho_p0, e0)
    if e_lso >= e0:
        return RadiationKernel(np.empty(0), np.empty(0), rho_p0, e0,
                               n_e, nmax_multiplier, block_scale)

    x_lso = np.log(e_lso / (1 - e_lso))
    x_start = np.log(e0 / (1 - e0))
    dx = (x_start - x_lso) / (n_e - 1)
    e = 1 / (1 + np.exp(-(x_lso + np.arange(n_e) * dx)))
    n_max = np.floor(nmax_multiplier * 5 * np.sqrt(1 + e) / (1 - e)**1.5).astype(np.int64)
    starts, natural_widths = _harmonic_blocks(int(np.max(n_max)), block_scale)
    # Only the final block at a given e is clipped. The preceding natural
    # start/width sequence is exactly the scalar while-loop sequence.
    ie, ib = np.nonzero(starts[None, :] <= n_max[:, None])
    widths = np.minimum(natural_widths[ib], n_max[ie] - starts[ib] + 1)
    n = (starts[ib] + (widths - 1) // 2).astype(float)
    ee = e[ie]
    x = n * ee
    jm2, jm1, j0, jp1, jp2 = (jv(n + k, x) for k in (-2, -1, 0, 1, 2))
    a = jm2 - 2*ee*jm1 + 2*j0/n + 2*ee*jp1 - jp2
    b = jm2 - 2*j0 + jp2
    # Cast BEFORE fourth powers to prevent large-harmonic integer overflow.
    g = n**4/32 * (a*a + (1-ee*ee)*b*b + 4*j0*j0/(3*n*n))
    s = ((ee/e0)**(24/19) * (1 + 121/304*ee*ee)**(1740/2299)
         / (1 + 121/304*e0*e0)**(1740/2299)
         * (1 + e0)**2 * (1 - ee*ee)**1.5
         / (1 - 183/304*ee*ee - 121/304*ee**4))
    rho = (rho_p0 * (ee/e0)**(12/19) * (1+e0)/(1+ee)
           * ((304+121*ee*ee)/(304+121*e0*e0))**(870/2299))
    frequency_times_mass = (n * (1-ee)**1.5
                            / (2*np.pi*rates.GN_PC_MSUN*rho**1.5)
                            * rates.PCINV_TO_HZ)
    weights = g*s/(n*n) * widths * (1-ee) * dx
    weights[(ie == 0) | (ie == n_e-1)] *= .5
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise FloatingPointError("non-finite or negative radiation weights")
    return RadiationKernel(frequency_times_mass, weights, rho_p0, e0,
                           n_e, nmax_multiplier, block_scale)


def evaluate_radiation_kernel(mtot, kernel, *, asd_frequency=None,
                              asd_amplitude=None, snr=8., eta=.25):
    """Return full-inspiral z=0 dL squared [Mpc squared] for input masses.

    At z=0 in geometric units, d_L^2 = (48/95) eta M_tot^3 rho_p0^2
    / SNR^2 times sum_(e,n) W_(e,n)/ASD(f_n)^2 within the tabulated band.
    O'Leary et al. (arXiv:0807.2638v2), Eqs. (52), (55), (58);
    Gondan et al. (arXiv:1711.09989v2), Eqs. (C5), (C8), include n=1.
    The code uses (1+e0)^2 in s.

    ASD arrays default to the currently selected fast_rates detector. Explicit
    arrays must both be supplied, be positive, and have increasing frequency.
    The frequency band mask and linear ASD interpolation match the direct code.
    """
    masses = np.asarray(mtot, dtype=float)
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("mtot must contain positive finite masses")
    snr = _positive_finite(snr, "snr")
    eta = _positive_finite(eta, "eta")
    if eta > .25:
        raise ValueError("eta must not exceed 1/4")
    if (asd_frequency is None) != (asd_amplitude is None):
        raise ValueError("supply both ASD frequency and amplitude arrays")
    if asd_frequency is None:
        rates._require_active_detector_asd()
        asd_frequency, asd_amplitude = rates.Sh_f, rates.Sh_h
    ff, hh = np.asarray(asd_frequency, dtype=float), np.asarray(asd_amplitude, dtype=float)
    if (ff.ndim != 1 or hh.shape != ff.shape or len(ff) < 2
            or not np.all(np.isfinite(ff)) or not np.all(np.isfinite(hh))
            or np.any(ff <= 0) or np.any(hh <= 0) or np.any(np.diff(ff) <= 0)):
        raise ValueError("ASD must have positive values and increasing finite frequencies")
    out = np.empty(masses.shape)
    prefactor = (48/95 * eta * rates.GN_PC_MSUN**3 * kernel.rho_p0**2
                 / snr**2 * rates.PC_TO_KM/rates.CLIGHT / 1e12)
    for index in np.ndindex(masses.shape):
        mass = masses[index]
        frequency = kernel.frequency_times_mass / mass
        mask = (frequency >= ff[0]) & (frequency <= ff[-1])
        asd = np.interp(frequency[mask], ff, hh)
        out[index] = prefactor * mass**3 * np.sum(kernel.weights[mask] / asd**2)
    return float(out) if out.ndim == 0 else out


def build_dL2_grid(mtot_grid, rho_grid, *, e0=.99, n_e=4097,
                   nmax_multiplier=1., block_scale=1., asd_frequency=None,
                   asd_amplitude=None, snr=8., progress=None):
    """Build equal-mass dL squared on (Mtot, rho), without writing a cache.

    The table has D_ij = d_L,max(M_i,rho_j,e0; eta=1/4,z=0)^2 in Mpc^2.
    Each column sums g(n,e) s(e,e0) / [n^2 S_h(f_n)] with measure de/e.
    O'Leary et al. (arXiv:0807.2638v2), Eqs. (55), (58).

    ``progress`` optionally receives (completed_columns, total_columns,
    rho_p0, elapsed_seconds) after each rho column. The same prepared kernel
    serves all masses; each column is released before preparing the next.
    """
    masses, rhos = np.asarray(mtot_grid, dtype=float), np.asarray(rho_grid, dtype=float)
    if masses.ndim != 1 or rhos.ndim != 1 or not masses.size or not rhos.size:
        raise ValueError("mass and rho grids must be nonempty one-dimensional arrays")
    result = np.empty((len(masses), len(rhos)))
    started = time.perf_counter()
    for j, rho in enumerate(rhos):
        kernel = prepare_radiation_kernel(rho, e0=e0, n_e=n_e,
                                         nmax_multiplier=nmax_multiplier,
                                         block_scale=block_scale)
        result[:, j] = evaluate_radiation_kernel(
            masses, kernel, asd_frequency=asd_frequency,
            asd_amplitude=asd_amplitude, snr=snr)
        if progress is not None:
            progress(j+1, len(rhos), float(rho), time.perf_counter()-started)
    return result
