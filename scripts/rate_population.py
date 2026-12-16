"""Initial BH abundance and Rasskazov dynamical-friction accumulation.

The fixed model retains N=20,000 M_SMBH/4.3e6. The Rasskazov model replaces
this with dN/dm=2 k M_SMBH F_initial(m) zeta(m,M_SMBH). It does not renormalize
F*zeta, change the host mass function, or select a different influence radius.
T is the accumulation time since formation, not the sampled cloud age.
"""
import math
import numpy as np
from numba import njit
from scipy.integrate import solve_ivp

POPULATION_MODEL_VERSION = "rasskazov_eq19_direct_ode_v1"


def _build_migration_table():
    # Universal Eq.19 trajectory, reversed from x=1 to the initial radius.
    # Integrate in log(tau) for uniform accuracy across all relevant hosts.
    r"""Integrate the universal reversed Eq.19 trajectory once at module import.

    For x = r_DF/r0 and tau = T/t_DF, dx/d ln(tau) =
    tau x^(-0.7) (6-5 x^(-0.2))^(-3/2), with x(0) = 1 at tau = 0.
    This is the time-reversed trajectory of Rasskazov & Kocsis (arXiv:1902.03242v2),
    Eqs. (19a)-(19b), specialized to slopes 1.5 and 3.2.
    The table stores zeta = 1+7.5(1-x^(-0.2)) from Eq. (23).

    Returns read-only log(tau) and zeta arrays used by compiled rate draws.
    The trajectory covers dimensionless tau=t/t_DF, not physical years.
    """
    log_tau = np.linspace(-24., 24., 8193)
    def rhs(logt, state):
        """For x = r_DF/r0 and tau = T/t_DF, dx/d ln(tau) =
        tau x^(-0.7) (6-5 x^(-0.2))^(-3/2), with x(0) = 1 at tau = 0.
        This is the time-reversed trajectory of Rasskazov & Kocsis (arXiv:1902.03242v2),
        Eqs. (19a)-(19b), specialized to slopes 1.5 and 3.2."""
        x = state[0]
        return [np.exp(logt)*x**(-.7)*(6-5*x**(-.2))**(-1.5)]
    solution = solve_ivp(rhs, (log_tau[0], log_tau[-1]),
                         [1+np.exp(log_tau[0])], t_eval=log_tau,
                         method='DOP853', rtol=2e-12, atol=2e-13)
    if not solution.success:
        raise RuntimeError(solution.message)
    zeta = 1+7.5*(-np.expm1(-.2*np.log(solution.y[0])))
    log_tau.setflags(write=False); zeta.setflags(write=False)
    return log_tau, zeta


_LOG_TAU, _ZETA = _build_migration_table()


def prepare_population(model, age_gyr, k):
    r"""Validate abundance parameters and return the compiled model selector.

    Args:
        model: "fixed" (returns 0) or "rasskazov" (returns 1).
        age_gyr: Nonnegative migration accumulation age in Gyr.
        k: Positive initial abundance coefficient in Msun^-1.

    Raises:
        ValueError: Unknown model or invalid finite age/abundance parameter."""
    if model not in ('fixed', 'rasskazov'):
        raise ValueError("population_model must be fixed or rasskazov")
    if not np.isfinite(age_gyr) or age_gyr < 0:
        raise ValueError("population_age_gyr must be finite and nonnegative")
    if not np.isfinite(k) or k <= 0:
        raise ValueError("population_k must be finite and positive (Msun^-1)")
    return int(model == 'rasskazov')


@njit(cache=not __package__)
def migration_zeta(mass_initial, host_mass, radius_pc, age_gyr=12.):
    """Return the accumulation factor at the specified physical radius and age.

    zeta(T) = 1+7.5[1-x(T/t_DF)^(-0.2)], where x = r_DF/r0 is obtained
    from the reversed decay ODE. t_DF/Gyr = 3.8 (m/10 Msun)^(-1)
    (r0/3 pc)^(3/2) (H/4e6 Msun)^(1/2), with H the host SMBH mass.
    Rasskazov & Kocsis (arXiv:1902.03242v2), Eqs. (18c), (19a)-(19b), (23).

    Interpolation is linear in ln(tau); at very small tau the code uses
    the limit zeta = 1 + 1.5 tau.
    """
    if mass_initial <= 0 or host_mass <= 0 or radius_pc <= 0 or age_gyr < 0:
        raise ValueError("Require positive masses/radius and nonnegative age")
    tdf = 3.8*(mass_initial/10)**-1*(radius_pc/3)**1.5*(host_mass/4e6)**.5
    tau = age_gyr/tdf
    if tau <= math.exp(_LOG_TAU[0]):
        return 1+1.5*tau
    log_tau = math.log(tau)
    if log_tau > _LOG_TAU[-1]:
        raise ValueError("Migration time exceeds validated direct-ODE table")
    return np.interp(log_tau, _LOG_TAU, _ZETA)


@njit(cache=not __package__)
def population_pair_weight(m1_initial, m2_initial, host_mass, radius_pc,
                           model=0, age_gyr=12., k=.00286):
    """Ratio to the fixed population, applied once to every weighted channel.

    W = (2 k H/N_fixed)^2 zeta(m1,H) zeta(m2,H),
    N_fixed = 2e4 H/(4.3e6 Msun); W = 1 for the fixed model.
    This ratio uses the accumulated abundance of Rasskazov & Kocsis (arXiv:1902.03242v2),
    Eqs. (22)-(24), (30), for both initial masses in one host.
    """
    if model == 0:
        return 1.
    if model != 1:
        raise ValueError("Invalid population selector")
    abundance_ratio = 2*k*4.3e6/2e4
    return (abundance_ratio**2
            * migration_zeta(m1_initial,host_mass,radius_pc,age_gyr)
            * migration_zeta(m2_initial,host_mass,radius_pc,age_gyr))
