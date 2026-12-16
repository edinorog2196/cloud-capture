"""Strict recovery of two-active-mode legacy rows that failed verification.

Only use the pinned two-level flux. No extrapolation, fitting, or replacement
of a failed trajectory by a neighbouring trajectory is allowed.
"""
import math
from time import perf_counter
import warnings

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

if __package__:
    from . import cloud_evolution as evolution, cloud_grid as grid
else:
    import cloud_evolution as evolution
    import cloud_grid as grid


# Each tighter integration must check a different, coarser integration.
LEVELS = ((2e-11, .008), (2e-12, .004), (1e-12, .002))


class _NumericalFailure(RuntimeError):
    """The integrator could not finish in these coordinates."""


@njit(cache=not __package__)
def _coordinates(y, units):
    r"""Invert $z_i=\ln(1+L_i/k_i)$ for the dimensionless escaping flux integrals.

    $L_E,L_J$ start at zero. The conservative balance follows Foster and Rodd
    (arXiv:2611.18833), Eq. (S54). The logarithmic map is numerical.
    Bound only Newton trial coordinates outside the physical loss range.
    Accepted states are reconstructed directly, without clipping.
    """
    low, high = (-.5, 1.) if units[0] > 0 else (-12., .5)
    state = y.copy()
    for j in (2, 3):
        state[j] = units[j-2] * np.expm1(min(high, max(low, y[j])))
    return state


@njit(cache=not __package__)
def _rhs(x, y, scale, args, units):
    r"""Use $x=\ln(\tau/\tau_f)$, $\tau=\mu t$ and $z_i=\ln(1+L_i/k_i)$.

    $d z_i/dx=\tau_f e^x (dL_i/d\tau)/(k_i+L_i)$, while $\ln \varepsilon_s$
    keeps its original equation. The flux already supplies the factor $e^x$.
    See Khalaf et al. (arXiv:2609.12052), Eqs. (S4a,b), and Foster and
    Rodd (arXiv:2611.18833), Eq. (S54).
    """
    state = _coordinates(y, units)
    value = evolution._conservative_two_level_flux(x, state, *args) * scale
    for j in (2, 3):
        value[j] /= units[j-2] + state[j]
    return value


@njit(cache=not __package__)
def _jac(x, y, scale, args, units):
    r"""Apply $D^{-1}J D-\mathrm{diag}(0,0,\dot z_E,\dot z_J)$.

    $D=\mathrm{diag}(1,1,k_E e^{z_E},k_J e^{z_J})$ maps variations back to the
    cumulative losses in the balance of arXiv:2611.18833, Eq. (S54).
    This is the chain rule for the numerical coordinates in _rhs.
    """
    state = _coordinates(y, units)
    mat = evolution._conservative_two_level_jacobian(x, state, *args) * scale
    slope = _rhs(x, y, scale, args, units)
    for j in (2, 3):
        mat[:, j] *= units[j-2] + state[j]
        mat[j, :] /= units[j-2] + state[j]
        mat[j, j] -= slope[j]
    low, high = (-.5, 1.) if units[0] > 0 else (-12., .5)
    for j in (2, 3):
        if y[j] < low or y[j] > high:
            mat[:, j] = 0.
    return mat


def _curve(y, args, units, qc_max):
    r"""Recover $r=M/M_i$, $\alpha=\alpha_i r$, $\chi=J/(GM_i^2 r^2)$.

    Use the same flux balances as the original conservative solver
    (Foster and Rodd, arXiv:2611.18833, Eq. (S54)) and
    $q_s=\alpha_i\varepsilon_s/r$ (Khalaf et al., arXiv:2609.12052, Eq. (S5)).
    Recovery requires a full trajectory inside all physical event bounds.
    """
    alpha, total, angular = args[:3]
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite logarithmic state")
    low, high = (-.5, 1.) if units[0] > 0 else (-12., .5)
    if np.any((y[2:] < low) | (y[2:] > high)):
        raise ValueError("Accepted loss outside the solver coordinate range")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        first, second = np.exp(y[:2])
        energy, momentum = np.expm1(y[2:]) * np.asarray(units)[:, None]
        mass = 1. + alpha * (total - first - second - energy)
        spin = (angular - first - 2. * second - momentum) / mass**2
        q1, q2 = alpha * first / mass, alpha * second / mass
    if (np.any(mass <= .65) or np.any((spin <= 0.) | (spin >= 1.))
            or np.any(q1 + q2 >= qc_max) or min(energy.min(), momentum.min()) < -1e-10):
        raise ValueError("Recovery crossed a physical boundary")
    return np.column_stack((q1, q2, q1 + q2, spin, alpha * mass, first, second))


def _score(first, second):
    """Worst error divided by the existing extended legacy acceptance threshold."""
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Invalid comparison states")
    scale = 1e-7 + np.abs(second[:, :5]) * [.02, .02, .02, 1e-4, 1e-4]
    ratios = np.abs(first[:, :5] - second[:, :5]) / scale
    ratios[:, :3][np.maximum(first[:, :3], second[:, :3]) < 1e-5] = 0.
    return float(ratios.max())


def _integrate(clock, scale, args, units, qc_max, rtol, step):
    """Integrate on the log clock, with finite work and wall-time limits per solve."""
    start = perf_counter()
    calls = 0

    def rhs(x, y):
        nonlocal calls
        calls += 1
        if calls > 2_000_000 or (calls % 512 == 0 and perf_counter() - start > 900.):
            raise _NumericalFailure("Recovery solver work limit")
        return _rhs(x, y, scale, args, units)

    def boundary(x, y):
        # The first crossing of any of the four original downward limits
        # disqualifies a recovery that requires coverage to the final age.
        alpha, total, angular = args[:3]
        e1, e2 = math.exp(y[0]), math.exp(y[1])
        energy = units[0] * math.expm1(y[2])
        momentum = units[1] * math.expm1(y[3])
        mass = 1. + alpha * (total - e1 - e2 - energy)
        if mass <= .65:
            return mass - .65
        spin = (angular - e1 - 2. * e2 - momentum) / mass**2
        return min(qc_max - alpha * (e1 + e2) / mass, spin, 1. - spin, mass - .65)

    boundary.terminal = True
    boundary.direction = -1
    sol = solve_ivp(rhs, (clock[0], clock[-1]), [-100., -100., 0., 0.],
                    method=evolution._ConservativeRadau, max_step=step, rtol=rtol,
                    atol=rtol * np.array([.01, .01, 1e-5, 1e-5]),
                    jac=lambda x, y: _jac(x, y, scale, args, units), dense_output=True, events=boundary)
    if sol.status < 0:
        raise _NumericalFailure(sol.message)
    if sol.status != 0 or sol.t[-1] != clock[-1]:
        raise RuntimeError(f"Incomplete Radau integration: {sol.message}")
    return sol


def solve(config, index):
    r"""Refine a legacy row on $x=\ln(\mu t/\tau_f)$ with its original knots.

    See Khalaf et al. (arXiv:2609.12052), Eqs. (S4a,b) and (S5).
    Compare both modes, their sum, spin and mass on the union of both
    adaptive meshes and the production mesh before retaining any samples.

    Start with $k_E=k_J=1$. For roundoff-sensitive transitions, try
    $k_E=-1/\alpha_i,\ k_J=-j_i$, i.e. evolve the logs of normalized
    remaining energy and angular momentum. Both maps have zero initial
    coordinates and preserve the balance of arXiv:2611.18833, Eq. (S54).
    A change of coordinates requires two new independent integrations.
    """
    alpha, f, chi, mass = grid._case(config, index)
    qc_max = config['options'].get('qc_max', .1)
    if any(chi <= grid.chi_saturated(alpha, m) for m in (1, 2)):
        raise ValueError("Recovery requires two active modes")
    cutoff = grid.mu_f(alpha, mass) * 1e-9 * config['notebook_year_GeV'] * config['t_range_yr'][1]
    axis = grid._time_axis(config)
    tau, base = grid.dense_times(axis[axis <= cutoff])
    scale = tau[-1]
    clock = np.log(tau / scale)
    if np.any(np.diff(clock) <= 0):
        raise ValueError("Invalid recovery clock")
    seed = np.exp(-100.)
    args = (alpha, 2. * seed, chi + 3. * seed, (1. / np.sqrt(evolution.GN_GEV) / f)**4, True, True)
    nfev = njev = 0
    scores = []
    for chart, units in (('loss', (1., 1.)), ('remaining', (-1./alpha, -args[2]))):
        coarse = None
        for level, (rtol, step) in enumerate(LEVELS):
            try:
                fine = _integrate(clock, scale, args, units, qc_max, rtol, step)
            except _NumericalFailure as exc:
                # A physical stop must never be retried as a numerical failure.
                if chart == 'remaining':
                    raise
                warnings.warn(f"Case {index}, loss coordinates failed: {exc}", RuntimeWarning)
                break
            nfev += fine.nfev
            njev += fine.njev
            if coarse is not None:
                check = np.unique(np.r_[clock, coarse.t, fine.t])
                scores.append(_score(_curve(coarse.sol(check), args, units, qc_max),
                                     _curve(fine.sol(check), args, units, qc_max)))
                if scores[-1] <= 1.:
                    data = _curve(fine.sol(clock), args, units, qc_max)
                    accepted = _curve(fine.y[:, 1:-1], args, units, qc_max)
                    ages = scale * np.exp(fine.t[1:-1])
                    # Adjacent log steps can round to the same physical age.
                    keep = (ages > tau[0]) & (ages < scale) & (np.diff(ages, prepend=0.) > 0.)
                    adaptive = np.column_stack((ages[keep], accepted[keep][:, [5, 6, 3, 4]]))
                    extra = grid.retain_samples(tau, base, data, adaptive)
                    return dict(curve=data[base], extra=extra, nfev=nfev, njev=njev,
                                chart=chart, level=level, score=scores[-1])
            coarse = fine
    raise RuntimeError(f"No converged pair for case {index}, scores {scores}")
