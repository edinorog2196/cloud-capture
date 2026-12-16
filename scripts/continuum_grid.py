"""Share continuum orbital integrals across the angular tracks of one encounter."""

import numpy as np
from numba import njit, prange

if __package__:
    from . import core
else:
    import core


@njit(cache=not __package__)
def _angular_coefficients(st1, l2, lomax, inclinations, ascending, pericenters):
    r"""Return C_{am_f,Lm'} = I_Ω W_{Lm'} D^L_{m_i-m_f,m'} for orientation a.

    Only L satisfying the triangle and parity rules and L+m' even contribute.
    See Khalaf et al. (arXiv:2609.12052), Eqs. (S18), (S20)–(S21).
    """
    _, l1, m1 = st1
    orders = np.arange(abs(l1 - l2), min(l1 + l2, lomax) + 1, 2)
    count = np.sum(orders + 1)
    coefficients = np.zeros((len(inclinations), 2*l2 + 1, count), np.complex128)
    offset = 0
    for lo in orders:
        for m2 in range(-l2, l2 + 1):
            overlap = core.IOmega(l1, m1, l2, m2, lo, m1 - m2)
            if overlap == 0:
                continue
            for j, mp in enumerate(range(-lo, lo + 1, 2)):
                factor = overlap * core.Wlm(lo, mp)
                for a in range(len(inclinations)):
                    rotation = core.wigner_D_element(
                        lo, m1 - m2, mp, ascending - np.pi/2,
                        inclinations[a], pericenters[a] + np.pi/2,
                    )
                    coefficients[a, m2 + l2, offset + j] = factor * rotation
        offset += lo + 1
    return orders, coefficients


@njit(cache=not __package__, fastmath=True, parallel=True)
def _shell(yp, alpha, q, qc, st1, rhos, weights, l2, orders, coefficients):
    r"""Compute the continuum triplet for every orientation at fixed final ell.

    A_{am_f} = sum_{L,m'} C_{am_f,Lm'} F_{Lm'}.
    Sum 8q^2 y_p^3 |A|^2/[2 pi (1+q)] times
    (1, q_c (E_i-E_k)/mu, q_c (m_i-m_f)/alpha) over m_f and integrate
    over rho. See Khalaf et al. (arXiv:2609.12052), Eqs. (S20)–(S24),
    (S28) and (S33)–(S34), with the same angular normalization as core.
    """
    ni, li, mi = st1
    initial_energy = core.Enlm_over_mu(st1, alpha, core.chi_saturated(alpha, mi))
    prefactor = 8.0 * q**2 * yp**3 / ((1.0 + q) * 2.0 * np.pi)
    values = np.zeros((len(rhos), len(coefficients), 3))
    for i in prange(len(rhos)):
        rho = rhos[i]
        delta = initial_energy - (1.0 + rho**2 * alpha**2 / 2.0)
        if delta >= 0.0:
            continue
        phase = np.sqrt(yp**3 / (1.0 + q)) * delta * np.sqrt(2.0) / alpha**2
        orbital = np.empty(coefficients.shape[2])
        k = 0
        for lo in orders:
            radii, overlap = core.radial_LUT_b2f(yp, lo, ni, li, rho, l2, core.B2F_XMAX)
            for mp in range(-lo, lo + 1, 2):
                orbital[k] = core.FF(yp, phase, lo, mp, radii, overlap, core.FILON_NUM_PTS_FAST)
                k += 1
        for a in range(len(coefficients)):
            for m2 in range(-l2, l2 + 1):
                amplitude = 0.0j
                for j in range(k):
                    amplitude += coefficients[a, m2 + l2, j] * orbital[j]
                p = weights[i] * prefactor * abs(amplitude)**2
                values[i, a, 0] += p
                values[i, a, 1] += qc * delta * p
                values[i, a, 2] += qc * (mi - m2) / alpha * p
    return values


def continuum_grid(config, pericenters, evaluated):
    r"""Prepare a function of y_p returning sum_ell (P_ell, dE_ell/M, dLz_ell/(GM²)).

    The returned array is indexed by inclination, argument of pericenter and
    observable. The caller fills the degenerate pole tracks. Shells and momentum
    nodes match core.compute_total_transfers_b2f, arXiv:2609.12052, Eqs. (S24),
    (S28), (S33) and (S34).
    """
    ii, jj = np.nonzero(evaluated)
    li = config.state[1]
    cutoff = config.b2f_lomax
    angles = {
        lf: _angular_coefficients(config.state, lf, cutoff, config.inclinations[ii],
                                  config.ascending, pericenters[jj])
        for lf in range(max(0, li - cutoff), li + cutoff + 1)
    }

    def evaluate(yp):
        r"""Sum the rho quadrature and final shells from arXiv:2609.12052, Eq. (S24)."""
        result = np.zeros((*evaluated.shape, 3))
        rhos, weights = core.get_rho_grid(
            yp, config.alpha, config.q, config.state, cutoff, max_pts=config.max_rho_pts,
        )
        if len(rhos):
            for lf, (orders, coefficients) in angles.items():
                values = _shell(yp, config.alpha, config.q, config.qc, config.state,
                                rhos, weights, lf, orders, coefficients)
                result[ii, jj] += values.sum(axis=0)
        return result

    return evaluate
