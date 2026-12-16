"""Conservative 211 and 322 evolution and the historical two-level approximation."""
from array import array
from functools import lru_cache, partial
from time import perf_counter
from warnings import warn

import numpy as np
from numba import njit
from scipy.integrate import DenseOutput, Radau, solve_ivp
from scipy.linalg import LinAlgWarning
from scipy.linalg.lapack import dgetrf, dgetrs, zgetrf, zgetrs

if __package__:
    from . import cloud_legacy_dop as dop
else:
    import cloud_legacy_dop as dop

GN_GEV = 6.70861e-39  # Newton constant in inverse GeV squared



# Historical paper-model reproduction, shared with cloud_grid_legacy only.
def _draft_two_level_rhs(logF, lt, f, active_211=True, active_322=True):
    r"""Evaluate the legacy two-level ODE in $\lambda=\ln\tau$, $\tau=\mu t$.

    Write $x=\varepsilon_{211}$, $y=\varepsilon_{322}$,
    $\tilde r_+=1+\sqrt{1-\chi^2}$, and $U=(M_{\rm Pl}/f)^4$.
    The dimensionless rate coefficients are
    $S_1=0.04\alpha^8(\chi-2\alpha\tilde r_+)$,
    $S_2=8\times10^{-5}\alpha^{12}(\chi-\alpha\tilde r_+)$,
    $H=4\times10^{-7}\alpha^{11}U\tilde r_+$,
    $E=10^{-8}\alpha^8U$, $A_1=10^{-2}\alpha^{14}$,
    $A_2=3\times10^{-8}\alpha^{18}$ and $T=5\times10^{-6}\alpha^{10}$.
    The returned derivatives are
    $d\ln x/d\lambda=\tau(S_1-2Hxy+Ey^2-2A_1x+Ty)$,
    $d\ln y/d\lambda=\tau(S_2+Hx^2-2Exy-2A_2y-Tx)$,
    $d\ln\alpha/d\lambda=\tau\alpha(-S_1x-S_2y+Hx^2y)$ and
    $d\ln\chi/d\lambda=-\tau(S_1x+2S_2y)/\chi$.
    Each disabled mode has zero population in these rates and zero log derivative.

    The occupation and spin equations approximate Khalaf et al.
    (arXiv:2609.12052), Eqs. (S3) and (S4a–c). The historical kernel also
    includes the subleading GW terms of Baryakhtar et al. (arXiv:2011.11646),
    Eqs. (34), (35) and (101), with historical coefficients. The logarithmic
    mass derivative includes an extra $\alpha$ relative to Khalaf et al.,
    Eq. (S4d).
    """
    k211SR, k322SR, kBH, kinf = 4e-2, 8e-5, 4e-7, 1e-8
    kGW211, kGW322, kGW322_211 = 1e-2, 3e-8, 5e-6
    Mpl = GN_GEV ** -0.5
    leps211, leps322, lalpha, la = logF
    # LSODA evaluates trial points outside the accepted solution.  Keep those
    # evaluations finite and inside the physical alpha/spin domain.
    t = np.exp(np.clip(lt, -700.0, 700.0))
    a = np.exp(np.clip(la, -700.0, 0.0))
    al = np.exp(np.clip(lalpha, -700.0, 0.0))
    eps211 = np.exp(np.clip(leps211, -700.0, 100.0)) if active_211 else 0.0
    eps322 = np.exp(np.clip(leps322, -700.0, 100.0)) if active_322 else 0.0
    Mpl_f = Mpl / f
    rt_p = 1.0 + np.sqrt(np.maximum(0.0, 1.0 - a**2))
    rhsleps211 = t *\
                (k211SR * al**8 * ( a - 2 * al * rt_p )
                 - 2 * kBH * al**11 * Mpl_f**4 * rt_p * eps211 * eps322
                 + kinf * al**8 * Mpl_f**4 * eps322**2
                 - 2 * kGW211 * al**14 * eps211
                 + kGW322_211 * al**10 * eps322
                 )
    if not active_211:
        rhsleps211 = 0.0
    rhsleps322 = t *\
                ( k322SR * al**12 * ( a -  al * rt_p )
                 + kBH * al**11 * Mpl_f**4 * rt_p * eps211**2
                 - 2 * kinf * al**8 * Mpl_f**4 * eps322 * eps211
                 - 2 * kGW322 * al**18 * eps322
                 - kGW322_211 * al**10 * eps211
                 )
    if not active_322:
        rhsleps322 = 0.0
    rhslalpha  = t * al * (
                - k211SR * al**8 * ( a - 2 * al * rt_p ) * eps211
                - k322SR * al**12 * ( a - al * rt_p ) * eps322
                + kBH * al**11 * Mpl_f**4 * rt_p * eps211**2 * eps322
                )

    rhsla      = t * (
                - k211SR * al**8 * (1 - 2 * al / a * rt_p)*eps211
                - 2*k322SR * al**12 * (1 - al / a * rt_p)*eps322
                )

    return [rhsleps211,rhsleps322,rhslalpha,rhsla]

def solve_draft_two_level(initial_state, log_times, f_GeV, active_211=True,
                         active_322=True, method="LSODA", max_step=0.1,
                         rtol=1e-4, atol=(1e-4, 1e-4, 1e-7, 1e-7), qc_max=0.1):
    r"""Integrate $y=(\ln\varepsilon_{211},\ln\varepsilon_{322},\ln\alpha,\ln\chi)$
    on $\lambda=\ln(\mu t)$ with the historical notebook coefficients.

    See `_draft_two_level_rhs` for the implementation of the leading two-mode
    system of Khalaf et al. (arXiv:2609.12052), Eqs. (S4a–d), including the
    historical difference in Eq. (S4d). The solver stops at
    $\alpha_0(\varepsilon_{211}+\varepsilon_{322})=q_{c,\max}$, $\chi=1$
    or $\alpha=1$ and fills later samples with NaN.
    """
    log_times = np.asarray(log_times, dtype=float)
    alpha_initial = np.exp(initial_state[2])

    def ivp_rhs(log_time, state):
        r"""Evaluate $dy/d\ln(\mu t)$ with the legacy rates adapted from Khalaf et al. (arXiv:2609.12052), Eqs. (S4a–d)."""
        return _draft_two_level_rhs(state, log_time, f_GeV, active_211, active_322)

    def qc_limit(log_time, state):
        r"""Stop at $q_{c,\max}-\alpha_0(\varepsilon_{211}+\varepsilon_{322})=0$.

        This is a local cutoff using the fixed-mass approximation to
        Khalaf et al. (arXiv:2609.12052), Eq. (S5).
        """
        eps211 = np.exp(np.clip(state[0], -700.0, 100.0)) if active_211 else 0.0
        eps322 = np.exp(np.clip(state[1], -700.0, 100.0)) if active_322 else 0.0
        return qc_max - alpha_initial * (eps211 + eps322)

    def spin_upper_limit(log_time, state):
        r"""Stop when $-\ln\chi=0$ in the spin trajectory of Khalaf et al. (arXiv:2609.12052), Eq. (S4c)."""
        return -state[3]  # log(chi)=0 means chi=1

    def alpha_upper_limit(log_time, state):
        r"""Stop when $-\ln\alpha=0$ in the legacy adaptation of Khalaf et al. (arXiv:2609.12052), Eq. (S4d)."""
        return -state[2]  # log(alpha)=0 means alpha=1

    for event in (qc_limit, spin_upper_limit, alpha_upper_limit):
        event.terminal = True
        event.direction = -1

    solution = solve_ivp(
        ivp_rhs, (log_times[0], log_times[-1]), initial_state,
        method=method, t_eval=log_times, rtol=rtol, atol=atol,
        max_step=max_step, events=(qc_limit, spin_upper_limit, alpha_upper_limit),
    )
    output = np.full((len(log_times), len(initial_state)), np.nan)
    n_valid = solution.y.shape[1]
    if n_valid:
        output[:n_valid] = solution.y.T
    event_names = np.array(["qc_max", "chi=1", "alpha=1"])
    event_hit = [i for i, values in enumerate(solution.t_events) if len(values)]
    stop_reason = event_names[event_hit[0]] if event_hit else "final time"
    info = {
        "message": "Integration successful." if solution.success else solution.message,
        "backend": f"solve_ivp/{method}",
        "nst": np.array([max(n_valid - 1, 0)]),
        "nfe": np.array([solution.nfev]),
        "nje": np.array([getattr(solution, "njev", 0)]),
        "valid_output_count": n_valid,
        "terminated_by_event": solution.status == 1,
        "stop_reason": stop_reason,
    }
    return output, info


CONSERVATIVE_TWO_LEVEL_VERSION = 2
CONSERVATIVE_TWO_LEVEL_RTOL = 3e-8
CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F = 1e17


@njit(cache=not __package__)
def _radau_powers(times, start, step):
    r"""Return $(x,x^2,x^3)$ at $x=(t-t_0)/h$ in SciPy's multiplication order."""
    powers = np.empty((3, len(times)))
    for i in range(len(times)):
        x = (times[i] - start) / step
        powers[0,i] = x
        powers[1,i] = x*x
        powers[2,i] = x*x*x
    return powers


class _CloudRadauOutput(DenseOutput):
    """Evaluate SciPy's cubic with one powers buffer, including Newton predictors."""

    def __init__(self, source):
        super().__init__(source.t_old, source.t)
        self.source = source

    def _call_impl(self, t):
        source = self.source
        if t.ndim == 1 and t.dtype == np.float64:
            powers = _radau_powers(t, source.t_old, source.h)
            values = np.dot(source.Q, powers)
            values += source.y_old[:, None]
            return values
        return source(t)


@njit(cache=not __package__)
def _check_radau_vector(vector):
    """Check the real or complex solve vector without allocating a Boolean array."""
    for value in vector:
        if not np.isfinite(value):
            raise ValueError("array must not contain infs or NaNs")


class _CloudRadau(Radau):
    """Use the same dense LAPACK routines as SciPy without batch dispatch.

    Radau repeatedly factorizes real and complex double matrices and solves
    for one vector at a time. Keep its step controller, Newton iteration,
    counters and interpolant. Leave sparse systems to SciPy.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self.J, np.ndarray):
            self.lu = self._factor
            self.solve_lu = self._solve

    def _compute_dense_output(self):
        source = super()._compute_dense_output()
        # Keep the original interpolator for other SciPy layouts.
        if (getattr(source, 'order', None) == 2 and hasattr(source, 'h')
                and hasattr(source, 'Q') and hasattr(source, 'y_old')):
            return _CloudRadauOutput(source)
        return source

    def _factor(self, matrix):
        self.nlu += 1
        matrix = np.asarray_chkfinite(matrix)
        getrf, getrs = (zgetrf, zgetrs) if matrix.dtype == np.complex128 else (dgetrf, dgetrs)
        lu, pivots, info = getrf(matrix, overwrite_a=True)
        if info < 0:
            raise ValueError(f"Invalid argument {-info} to getrf")
        if info > 0:
            warn(f"Diagonal number {info} is exactly zero. Singular matrix.", LinAlgWarning)
        return lu, pivots, getrs

    @staticmethod
    def _solve(factor, rhs):
        lu, pivots, getrs = factor
        if isinstance(rhs, np.ndarray) and rhs.ndim == 1:
            _check_radau_vector(rhs)
        else:
            rhs = np.asarray_chkfinite(rhs)
        result, info = getrs(lu, pivots, rhs, overwrite_b=True)
        if info:
            raise ValueError(f"Invalid argument {-info} to getrs")
        return result


class _StiffCloudRadau(_CloudRadau):
    """Keep the Newton target reachable in stiff cloud collocation stages.

    Cancellation in the logarithmic rates can put SciPy's default Newton
    stopping criterion below the attainable accuracy. Express the floor
    as a fraction of the requested local error scale. Radau still checks
    its original embedded local error estimate before accepting a step.
    """

    newton_tol_floor = .01

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.newton_tol = max(self.newton_tol, self.newton_tol_floor)


class _ConservativeRadau(_StiffCloudRadau):
    """Use a 5% Newton floor for the fast, damped two-level oscillations."""

    newton_tol_floor = .05


class _ConservativeWorkLimit(RuntimeError):
    def __init__(self, method, evaluations):
        super().__init__(f"Conservative two-level solver exceeded its work limit ({method})")
        self.evaluations = evaluations


@njit(cache=not __package__)
def _conservative_two_level_flux(log_time, state, alpha_initial, total_initial,
                                 angular_initial, quartic, active_211, active_322):
    r"""Evolve $(\ln\varepsilon_1,\ln\varepsilon_2,L_E,L_J)$ in $\ln(\mu t)$.

    $L_E$ is escaped energy in units of $\mu G M_i^2$ and $L_J$ is
    escaped angular momentum in units of $G M_i^2$. With
    $r=1+\alpha_i(\sum_s\varepsilon_{s,i}-\sum_s\varepsilon_s-L_E)$,
    $j=j_i-\varepsilon_1-2\varepsilon_2-L_J$, use
    $\alpha=\alpha_i r$ and $\chi=j/r^2$.
    Retain the rounded historical population terms of Khalaf et al.
    (arXiv:2609.12052), Eqs. (S4a,b), and Baryakhtar et al.
    (arXiv:2011.11646), Eqs. (34), (35), and (101). For the emission event
    rates $E,A_1,A_2,T$ (scalar emission, two annihilations, and a 322-to-211
    GW transition), $dL_E/d(\mu t)=E+2A_1+2A_2$ and
    $dL_J/d(\mu t)=3E+2A_1+4A_2+T$. The transition energy is higher order
    in binding, and its angular momentum is retained. The BH balance
    follows Foster and Rodd (arXiv:2611.18833), Eq. (S54).
    """
    # Trial values can leave the physical domain before the event is located.
    # A physical occupation is bounded by the initial total angular momentum.
    log_trial_limit = max(2.0, np.log(angular_initial) + 1.0)
    log_211 = log_trial_limit if state[0].real > log_trial_limit else state[0]
    log_322 = log_trial_limit if state[1].real > log_trial_limit else state[1]
    eps_211 = np.exp(log_211) if active_211 else 0.0
    eps_322 = np.exp(log_322) if active_322 else 0.0
    mass = 1.0 + alpha_initial * (total_initial - eps_211 - eps_322 - state[2])
    if mass.real < 0.05:
        mass = 0.05
    angular = angular_initial - eps_211 - 2.0 * eps_322 - state[3]
    chi = angular / mass**2
    if chi.real >= 1.0:
        chi = 1.0
    elif chi.real <= -1.0:
        chi = -1.0
    alpha = alpha_initial * mass
    r_plus = 1.0 + np.sqrt(1.0 - chi**2)
    sr_211 = 4e-2 * alpha**8 * (chi - 2.0 * alpha * r_plus)
    sr_322 = 8e-5 * alpha**12 * (chi - alpha * r_plus)
    horizon = 4e-7 * alpha**11 * quartic * r_plus
    emission = 1e-8 * alpha**8 * quartic
    annihilation_211 = 1e-2 * alpha**14
    annihilation_322 = 3e-8 * alpha**18
    transition = 5e-6 * alpha**10

    change = np.zeros_like(state)
    if active_211:
        change[0] = (sr_211 - 2.0 * horizon * eps_211 * eps_322
                     + emission * eps_322**2 - 2.0 * annihilation_211 * eps_211
                     + transition * eps_322)
    if active_322:
        change[1] = (sr_322 + horizon * eps_211**2 - 2.0 * emission * eps_211 * eps_322
                     - 2.0 * annihilation_322 * eps_322 - transition * eps_211)
    escaping_scalar = emission * eps_211 * eps_322**2
    escaping_gw_211 = 2.0 * annihilation_211 * eps_211**2
    escaping_gw_322 = 2.0 * annihilation_322 * eps_322**2
    change[2] = escaping_scalar + escaping_gw_211 + escaping_gw_322
    change[3] = (3.0 * escaping_scalar + escaping_gw_211 + 2.0 * escaping_gw_322
                 + transition * eps_211 * eps_322)
    return np.exp(log_time) * change


@njit(cache=not __package__)
def _conservative_two_level_jacobian(log_time, state, alpha_initial, total_initial,
                                     angular_initial, quartic, active_211, active_322):
    r"""Differentiate the conservative $F=dy/d\ln(\mu t)$ with respect to $y$.

    The complex-step derivative $J_{ij}=\operatorname{Im}F_i(y+ih e_j)/h$
    uses the real trial state to select the same guards as the RHS. Its
    occupation and BH fluxes follow Khalaf et al. (arXiv:2609.12052),
    Eqs. (S4a,b), and Foster and Rodd (arXiv:2611.18833), Eq. (S54).
    """
    step = 1e-25
    shifted = state.astype(np.complex128)
    jacobian = np.empty((state.size, state.size))
    for index in range(state.size):
        shifted[index] += 1j * step
        flux = _conservative_two_level_flux(log_time, shifted, alpha_initial, total_initial,
                                          angular_initial, quartic, active_211, active_322)
        jacobian[:, index] = flux.imag / step
        shifted[index] = state[index]
    return jacobian


@njit(cache=not __package__, error_model="numpy")
def _conservative_dop_attempt(args, t, state, slope, step, atol, rtol, a, b, c, e3, e5, stages):
    """Specialize the DOP853 stages once for the conservative cloud flux.

    Passing the RHS dispatcher from Python would put its process-specific
    identity into the Numba cache key. Only numerical inputs vary here.
    """
    return dop._attempt(_conservative_two_level_flux, args, t, state, slope, step,
                        atol, rtol, a, b, c, e3, e5, stages)


def solve_conservative_two_level(initial_state, log_times, f_GeV, active_211=True,
                                 active_322=True, method="LSODA", max_step=0.08,
                                 rtol=CONSERVATIVE_TWO_LEVEL_RTOL, qc_max=0.1,
                                 max_nfev=1_000_000, max_runtime_s=120.0, use_jacobian=False,
                                 *, return_adaptive_samples=False, compiled_dop=False):
    r"""Integrate the two-level closure with fixed-initial-mass occupations.

    Input and output columns are
    $(\ln\varepsilon_{211},\ln\varepsilon_{322},\ln\alpha,\ln\chi)$,
    with $\varepsilon_s=N_s/(GM_i^2)$ and times $\ln(\mu t)$. Disabled
    columns retain their input log placeholder and contribute zero
    occupation to the fluxes.

    With $w_s=w_X=\mu$, the horizon number flux divided by $GM_i^2$ is
    $B=-S_1\varepsilon_1-S_2\varepsilon_2+H\varepsilon_1^2\varepsilon_2$,
    where $S_s$ and $H$ are in units of $\mu$. Then
    $d\ln\alpha/d(\mu t)=(\alpha_i^2/\alpha)B$ and
    $d\chi/d(\mu t)=-(\alpha_i/\alpha)^2(S_1\varepsilon_1+2 S_2\varepsilon_2)
     -2\chi\,d\ln\alpha/d(\mu t)$.
    This restores mass and angular momentum balance using the archived
    rounded occupation coefficients of Khalaf et al. (arXiv:2609.12052),
    Eqs. (S4a,b), and the flux law of Foster and Rodd (arXiv:2611.18833),
    Eq. (S54). The 211-only limit agrees with Baryakhtar et al.
    (arXiv:2011.11646), Eqs. (201)–(202).

    Uses cumulative radiation to reconstruct the BH state. Samples past a
    terminal event are NaN. The cloud event uses the physical total
    $q_c=\alpha_i^2(\varepsilon_1+\varepsilon_2)/\alpha(t)$ of
    Khalaf et al. (arXiv:2609.12052), Eq. (S5).

    Optionally record the states of accepted solver steps ordered by age
    in `info["adaptive_samples"]`, with columns
    $(\mu t,\varepsilon_{211},\varepsilon_{322},\chi,\alpha)$.
    The optional compiled DOP853 steps evaluate the same flux. SciPy
    supplies dense output and locates the physical stopping events.
    """
    initial = np.asarray(initial_state, dtype=float)
    times = np.asarray(log_times, dtype=float)
    if initial.shape != (4,) or not np.all(np.isfinite(initial)):
        raise ValueError("Expected four finite log initial state coordinates")
    if (times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times))
            or times[0] < -700 or times[-1] > 700 or np.any(np.diff(times) <= 0)):
        raise ValueError("log_times must be finite, strictly increasing and within exp range")
    if not (0 < f_GeV and 0 < qc_max < 1 and 0 < rtol < 1 and 0 < max_step < np.inf):
        raise ValueError("Require positive f_GeV, max_step, rtol and 0 < qc_max < 1")
    if not (max_nfev > 0 and 0 < max_runtime_s < np.inf):
        raise ValueError("Require positive solver work and runtime budgets")
    if initial[2] > np.log(0.2) or initial[3] >= 0 or np.any(initial[2:] < -700):
        raise ValueError("Require 0 < alpha_initial <= 0.2 and 0 < chi_initial < 1")
    alpha_initial, chi_initial = np.exp(initial[2:])
    active = np.array([active_211, active_322], dtype=bool)
    initial_populations = np.zeros(2)
    with np.errstate(over="ignore"):
        initial_populations[active] = np.exp(initial[:2][active])
    total_initial = initial_populations.sum()
    if not alpha_initial * total_initial < qc_max:
        raise ValueError("Initial physical cloud fraction exceeds qc_max")
    angular_initial = chi_initial + initial_populations @ np.array([1.0, 2.0])
    with np.errstate(over="ignore"):
        quartic = (1.0 / np.sqrt(GN_GEV) / f_GeV)**4
    if not np.isfinite(quartic):
        raise ValueError("Quartic coefficients overflow at the supplied f_GeV")

    def physical_state(state):
        r"""Reconstruct $(\varepsilon_s,r,\chi)$ from the two flux invariants."""
        populations = np.zeros_like(state[:2])
        populations[active] = np.exp(state[:2][active])
        mass = 1.0 + alpha_initial * (total_initial - populations.sum(axis=0) - state[2])
        angular = angular_initial - populations[0] - 2.0 * populations[1] - state[3]
        return populations, mass, angular / mass**2

    calls = 0
    started = perf_counter()

    def consume_evaluations(count):
        nonlocal calls
        previous_calls = calls
        calls += count
        if calls > max_nfev or (calls // 512 != previous_calls // 512
                               and perf_counter() - started > max_runtime_s):
            raise _ConservativeWorkLimit(method, calls)

    flux_arguments = (alpha_initial, total_initial, angular_initial,
                      quartic, active_211, active_322)

    def rhs(time, state):
        r"""Return $d(\ln\varepsilon_s,L_E,L_J)/d\ln(\mu t)$ from the flux equations."""
        nonlocal calls
        calls += 1
        if calls > max_nfev or (calls % 512 == 0 and perf_counter() - started > max_runtime_s):
            raise _ConservativeWorkLimit(method, calls)
        return _conservative_two_level_flux(time, state, *flux_arguments)

    def jacobian(time, state):
        r"""Return $\partial (dy/d\ln(\mu t))/\partial y$ for the conservative RHS."""
        return _conservative_two_level_jacobian(time, state, alpha_initial, total_initial,
                                                angular_initial, quartic, active_211, active_322)

    @lru_cache(maxsize=1)
    def event_values(log_211, log_322, energy_loss, angular_loss):
        r"""Share $(q_{c,\max}-q_c,\chi,1-\chi,r-0.65)$ at one state.

        Use the same conserved fluxes as physical_state and Eq. (S5) of
        Khalaf et al. (arXiv:2609.12052). Cache the four scalar values
        because root finding can revisit a time with a different state.
        """
        eps_211 = np.exp(log_211) if active_211 else 0.
        eps_322 = np.exp(log_322) if active_322 else 0.
        total = eps_211 + eps_322
        mass = 1. + alpha_initial * (total_initial - total - energy_loss)
        angular = angular_initial - eps_211 - 2. * eps_322 - angular_loss
        qc = alpha_initial * total / max(mass, .05)
        spin = angular / mass**2
        return qc_max - qc, spin, 1.0 - spin, mass - .65

    def cloud_limit(time, state):
        r"""Stop at $q_{c,\max}-\sum_s q_{c,s}=0$ using Eq. (S5) of arXiv:2609.12052."""
        return event_values(*state)[0]

    def spin_lower(time, state):
        r"""Stop at $\chi=0$ on the spin trajectory from arXiv:2611.18833, Eq. (S54)."""
        return event_values(*state)[1]

    def spin_upper(time, state):
        r"""Stop at $1-\chi=0$ on the spin trajectory from arXiv:2611.18833, Eq. (S54)."""
        return event_values(*state)[2]

    def mass_limit(time, state):
        r"""Stop at the local table limit $M/M_i=0.65$, along Eq. (S54) of arXiv:2611.18833."""
        return event_values(*state)[3]

    events = (cloud_limit, spin_lower, spin_upper, mass_limit)
    for event in events:
        event.terminal = True
        event.direction = -1
    if return_adaptive_samples:
        trace = array("d")

        def record_step(time, state):
            # solve_ivp invokes each event on accepted endpoints. A strictly
            # positive value avoids root searches through this recorder.
            trace.extend((time, *state))
            return 1.0

        events += (record_step,)
    integrator = _CloudRadau if method == "Radau" else method
    if method == "Radau" and use_jacobian and f_GeV <= CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F:
        integrator = _ConservativeRadau
    integrate = solve_ivp
    use_compiled_dop = method == "DOP853" and compiled_dop
    if use_compiled_dop:
        integrate = partial(dop.solve_legacy_dop853, event_values=event_values,
                            record=record_step if return_adaptive_samples else None)
        integrator = dop.compiled_dop853(_conservative_dop_attempt, flux_arguments,
                                         consume_evaluations)
    solution = integrate(rhs, (times[0], times[-1]), np.r_[initial[:2], 0., 0.],
                         method=integrator, t_eval=times, rtol=rtol,
                         atol=(rtol*.01, rtol*.01, rtol*1e-5, rtol*1e-5),
                         max_step=max_step, events=events,
                         **({"jac": jacobian} if use_jacobian and method != "DOP853" else {}))
    valid = len(solution.t)
    output = np.full((times.size, 4), np.nan)
    if valid:
        _, mass, chi = physical_state(solution.y)
        if np.any(mass <= 0.0) or np.any(~np.isfinite(chi)) or np.any((chi <= 0.0) | (chi >= 1.0)):
            raise RuntimeError("Conservative integration returned an invalid state")
        output[:valid, :2] = solution.y[:2].T
        output[:valid, 2] = np.log(alpha_initial * mass)
        output[:valid, 3] = np.log(chi)
    stop_reason = "final time" if solution.status == 0 else "solver failure"
    event_time = np.nan
    for reason, event in zip(("qc_max", "chi=0", "chi=1", "mass_domain"), solution.t_events):
        if len(event):
            stop_reason = reason
            event_time = float(event[0])
            break
    info = {
        "message": "Integration successful." if solution.success else solution.message,
        "backend": f"conservative/{method}{'-numba' if use_compiled_dop else ''}",
        "nst": np.array([max(valid - 1, 0)]),
        "nfe": np.array([solution.nfev]),
        "nje": np.array([solution.njev]),
        "valid_output_count": valid,
        "terminated_by_event": solution.status == 1,
        "stop_reason": stop_reason,
        "event_log_time": event_time,
    }
    if return_adaptive_samples:
        samples = np.empty((0, 5))
        if solution.success:
            raw = np.frombuffer(trace, dtype=np.float64).reshape(-1, 5)
            end = event_time if solution.status == 1 else times[-1]
            # The step locating a terminal event can extend past its root.
            raw = raw[(times[0] < raw[:, 0]) & (raw[:, 0] < end)]
            populations, mass, chi = physical_state(raw[:, 1:].T)
            q_total = alpha_initial * populations.sum(axis=0) / mass
            samples = np.column_stack((np.exp(raw[:, 0]), populations.T, chi, alpha_initial * mass))
            if (np.any(~np.isfinite(samples)) or np.any(np.diff(samples[:, 0]) <= 0.)
                    or np.any((chi <= 0.) | (chi >= 1.)) or np.any(mass < .65)
                    or np.any(q_total > qc_max * (1. + 1e-8))):
                raise RuntimeError("Conservative integration returned an invalid adaptive sample")
        info["adaptive_samples"] = samples
    return output, info


def solve_verified_two_level(initial_state, log_times, f_GeV, active_211=True,
                              active_322=True, method="auto", max_step=0.08, qc_max=0.1,
                              *, extended_work=False, return_adaptive_samples=False):
    r"""Check conservative mass, spin and $q_{c,s}$ at two stiff-solver settings.

    Compare the physical cloud fractions of Khalaf et al. (arXiv:2609.12052),
    Eq. (S5), at the saved knots using a $2\%$ relative and $10^{-7}$
    absolute tolerance. Match $\alpha$ and $\chi$ to $10^{-4}$ relative
    and $10^{-7}$ absolute, and agree on events to $10^{-3}$ in log age.
    These are numerical validation thresholds for the flux model. At strong
    coupling use Radau with a complex-step Jacobian and independently refine
    the tolerances and step limit. The weak-coupling check uses a second
    stiff integration method. Retries increase the work budget and can
    verify a further refinement when both Radau runs complete but disagree.
    If the tight check exhausts its budget, an extended strong-coupling
    retry checks at rtol $2\times10^{-8}$ and half the primary step limit,
    with the same trajectory tests and a tagged verification backend.
    For resolved relaxation oscillations a DOP853 retry verifies the
    entire trajectory with two step limits and tolerances $10^{-11}$
    and $5\times10^{-13}$. Both the common knots and accepted steps must
    satisfy the same physical tolerances as the stiff methods.
    In extended retries a cloud fraction needs the relative check when
    either estimate reaches $10^{-5}$. Apply this to each mode and to
    the total. Mass, spin, and termination still require agreement.
    Optional adaptive samples come from the accepted, verified trajectory.
    """
    strongly_coupled = f_GeV <= CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F
    if method == "auto":
        method = "Radau" if strongly_coupled else "LSODA"
    refined_radau = method == "refined_radau"
    if refined_radau:
        method = "Radau"
    explicit = method == "DOP853"
    options = dict(active_211=active_211, active_322=active_322, qc_max=qc_max, use_jacobian=not explicit)
    if extended_work:
        options.update(max_nfev=8_000_000, max_runtime_s=240.0)
    if explicit:
        max_step *= .5
        if extended_work:
            options.update(max_nfev=16_000_000, max_runtime_s=1800., compiled_dop=True)
        else:
            options.update(max_nfev=12_000_000, max_runtime_s=300.)
    primary_rtol = 1.e-11 if explicit else CONSERVATIVE_TWO_LEVEL_RTOL
    if refined_radau:
        max_step = min(max_step * .2, .02)
        primary_rtol = 2.e-9
    primary, info = solve_conservative_two_level(
        initial_state, log_times, f_GeV, method=method, max_step=max_step,
        rtol=primary_rtol,
        return_adaptive_samples=return_adaptive_samples, **options)
    if info["message"] != "Integration successful.":
        return primary, info
    # The rapid, lightly damped pair falls outside the stability wedges of
    # the higher-order BDF steps. Use an independently refined L-stable
    # integration in this regime.
    check_method = "Radau" if strongly_coupled else ("BDF" if method != "BDF" else "LSODA")
    # Retain the extended-work accuracy target in the roundoff-limited
    # strong-coupling regime. The output agreement tests are identical.
    check_rtol = 1e-8 if strongly_coupled and extended_work else CONSERVATIVE_TWO_LEVEL_RTOL / 10.0
    if explicit:
        check_method, check_rtol = "DOP853", 5.e-13
    if refined_radau:
        check_method, check_rtol = "Radau", 2.e-10
    alpha_initial = np.exp(initial_state[2])
    active = np.array([active_211, active_322], dtype=bool)

    def compare_states(first, second):
        first_qc = alpha_initial**2 * first[:, :2][:, active] / first[:, 2, None]
        second_qc = alpha_initial**2 * second[:, :2][:, active] / second[:, 2, None]
        if extended_work:
            if not (np.isfinite(first_qc).all() and np.isfinite(second_qc).all()):
                return False
            first_qc = np.column_stack((first_qc, first_qc.sum(axis=1)))
            second_qc = np.column_stack((second_qc, second_qc.sum(axis=1)))
            material = np.maximum(first_qc, second_qc) >= 1.e-5
            first_qc, second_qc = first_qc[material], second_qc[material]
        return (np.allclose(first_qc, second_qc, rtol=.02, atol=1e-7)
                and np.allclose(first[:, 2:], second[:, 2:], rtol=1e-4, atol=1e-7))

    def run_check(first_info, step, rtol, record):
        samples = first_info.get("adaptive_samples")
        original_times = np.asarray(log_times)
        times = original_times
        with_samples = samples is not None and len(samples) > 0
        if with_samples:
            sample_times = np.log(samples[:, 0])
            upper = np.searchsorted(original_times, sample_times)
            distance = np.minimum(
                np.abs(sample_times - original_times[np.maximum(upper - 1, 0)]),
                np.abs(sample_times - original_times[np.minimum(upper, len(original_times) - 1)]),
            )
            distinct = (distance > 1e-12) & np.r_[True, np.diff(sample_times) > 1e-12]
            samples, sample_times = samples[distinct], sample_times[distinct]
            first_info["adaptive_samples"] = samples
            # Verify the same phase of sharp pulses captured by the primary
            # solver. Requesting additional output does not change the steps.
            times, inverse = np.unique(np.r_[original_times, sample_times], return_inverse=True)
            at_original, at_samples = inverse[:len(original_times)], inverse[len(original_times):]
        checked, checked_info = solve_conservative_two_level(
            initial_state, times, f_GeV, method=check_method, max_step=step,
            rtol=rtol, return_adaptive_samples=record, **options)
        samples_agree = True
        if with_samples:
            count = checked_info["valid_output_count"]
            # A terminal root can be slightly earlier in the check. Save
            # only adaptive samples inside the common verified domain.
            overlap = at_samples < count
            first_info["adaptive_samples"] = samples[overlap]
            samples_agree = compare_states(samples[overlap][:, [1, 2, 4, 3]],
                                           np.exp(checked[at_samples[overlap]]))
            checked, checked_info["valid_output_count"] = checked[at_original], np.count_nonzero(
                at_original < count)
        return checked, checked_info, samples_agree

    def trajectories_agree(first, first_info, second, second_info):
        count = first_info["valid_output_count"]
        if (count == 0 or count != second_info["valid_output_count"]
                or first_info["stop_reason"] != second_info["stop_reason"]
                or second_info["message"] != "Integration successful."
                or not np.isclose(first_info["event_log_time"], second_info["event_log_time"],
                                  rtol=0., atol=1e-3, equal_nan=True)):
            return False
        return compare_states(np.exp(first[:count]), np.exp(second[:count]))

    record_check = return_adaptive_samples and extended_work and method == check_method == "Radau"
    fallback_evaluations = 0
    try:
        check, check_info, samples_agree = run_check(info, max_step / 2.0, check_rtol, record_check)
    except _ConservativeWorkLimit as error:
        if not (extended_work and strongly_coupled and method == check_method == "Radau"):
            raise
        fallback_evaluations = error.evaluations
        check_rtol = 2e-8
        check, check_info, samples_agree = run_check(info, max_step / 2.0, check_rtol, record_check)
    matches = samples_agree and trajectories_agree(primary, info, check, check_info)
    if (not matches and extended_work and method == check_method == "Radau"
            and not refined_radau
            and check_info["message"] == "Integration successful."):
        # Some rapid late transfers are resolved only in the refined run.
        # Verify that run against a third solve before accepting it.
        previous_nfe, previous_nje = info["nfe"], info["nje"]
        primary, info = check, check_info
        check, check_info, samples_agree = run_check(info, max_step / 4.0, check_rtol / 10.0, False)
        matches = samples_agree and trajectories_agree(primary, info, check, check_info)
        info["nfe"] += previous_nfe
        info["nje"] += previous_nje
    check_backend = check_info["backend"].rsplit("/", 1)[-1]
    info["backend"] += f"+{check_backend}"
    if refined_radau:
        info["backend"] += "-refined"
    if fallback_evaluations:
        info["backend"] += "@2e-8"
        info["nfe"] += fallback_evaluations
    info["nfe"] += check_info["nfe"]
    info["nje"] += check_info["nje"]
    if not matches:
        info["message"] = f"Convergence check failed ({method} versus {check_method})"
        info["stop_reason"] = "convergence_failure"
        info["valid_output_count"] = 0
        info["terminated_by_event"] = False
        info["event_log_time"] = np.nan
        primary[:] = np.nan
        if return_adaptive_samples:
            info["adaptive_samples"] = np.empty((0, 5))
    return primary, info
