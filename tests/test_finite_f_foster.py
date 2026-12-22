"""Independent checks of the two-level attractive quartic in Foster and Rodd."""

from math import pi, sqrt

import mpmath as mp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gamma, hyperu

from cloud_evolution import _mixed_coefficients


@pytest.fixture(scope="module")
def contact_amplitudes():
    """Project Eq. (4)'s contact source onto the waves of (S45) and (S49)."""
    # Integrals of Y_X* Y_b* Y_c^2 in the Condon–Shortley convention.
    angular_h = sqrt(15 / 2) / (10 * pi)
    angular_3 = sqrt(105 / 2) / (21 * pi)
    angular_5 = -angular_3 / (2 * sqrt(11))

    def radial_211(x):
        return x * np.exp(-x / 2) / sqrt(24)

    def radial_322(x):
        return (2 * x / 3)**2 * np.exp(-x / 3) / (9 * sqrt(30))

    beta = sqrt(7 / 18)
    nu = 1 / beta

    def horizon_integrand(x):
        z = 2 * beta * x
        whittaker = np.exp(-z / 2) * z * hyperu(1 - nu, 2, z)
        return x * whittaker * (-angular_h) * radial_211(x)**2 * radial_322(x)

    # I_lambda = -a_lambda/2 in Eq. (6), with a_lambda defined as in (S45).
    horizon = gamma(1 - nu) * quad(horizon_integrand, 0, 120, epsabs=1e-13)[0]

    def emission_integral(ell, angular):
        def integrand(x):
            wave = float(mp.coulombf(ell, -6, x / 6))
            return x * wave * (-angular) * radial_322(x)**2 * radial_211(x)

        # Convert the Coulomb overlap of (S49) to the Eq. (8) convention.
        return sqrt(12 / pi) * quad(integrand, 0, 120, epsabs=1e-13)[0]

    return horizon, np.array([emission_integral(3, angular_3),
                              emission_integral(5, angular_5)])


@pytest.mark.parametrize("alpha_initial,mass_ratio", [(0.1, 1.0), (0.19, 0.84)])
@pytest.mark.parametrize("gravity_on,coherent", [(False, True), (True, True), (True, False)])
def test_finite_f_normalized_rates(contact_amplitudes, alpha_initial, mass_ratio,
                                   gravity_on, coherent):
    """Convert the per-particle rates to fixed initial-mass occupations."""
    horizon_si, emission_si = contact_amplitudes
    # G = 1 and f is in unreduced Planck units. Eq. (4) defines q and lambda_bar.
    initial_mass, chi, f = 100.0, 0.87, 0.007
    mu = alpha_initial / initial_mass
    mass = initial_mass * mass_ratio
    alpha = mu * mass
    q = mu / mass
    lambda_bar = alpha * (mu / f)**2 / 8
    scale = initial_mass**2
    horizon_area = 8 * pi * mass**2 * (1 + sqrt(1 - chi**2))

    # Use the independent hydrogenic SG benchmarks (S45), (S49).
    # Restore the ell=5 squared amplitude using (S50).
    horizon_sg = -0.1828 / 2
    emission_sg = sqrt(12 / pi) * np.array([0.01532, 0.000443])
    fraction3 = emission_sg[0]**2 / (emission_sg @ emission_sg)
    horizon_norm = horizon_area * (alpha * mu)**3 / pi * scale**2
    emission_norm = 2 * pi * alpha**2 * mu * scale**2
    h_gravity = horizon_norm * (q * horizon_sg)**2 * gravity_on
    e_gravity = emission_norm * q**2 * (emission_sg @ emission_sg) * gravity_on

    if coherent:
        h_expected = horizon_norm * (q * horizon_sg * gravity_on + lambda_bar * horizon_si)**2
        e_amplitudes = q * emission_sg * gravity_on + lambda_bar * emission_si
        e_expected = emission_norm * (e_amplitudes @ e_amplitudes)
    else:
        h_expected = h_gravity + horizon_norm * (lambda_bar * horizon_si)**2
        e_expected = e_gravity + emission_norm * lambda_bar**2 * (emission_si @ emission_si)
    actual = _mixed_coefficients(h_gravity, e_gravity, alpha, mu, f**-4, chi,
                                 coherent, fraction3, alpha_initial)
    np.testing.assert_allclose(actual, (h_expected, e_expected), rtol=1e-8, atol=0)


def test_contact_emission_remains_at_the_ell3_cancellation(contact_amplitudes):
    """The ell=5 SI and SG contributions have the same sign."""
    _, (ell3_si, ell5_si) = contact_amplitudes
    ell3_sg, ell5_sg = sqrt(12 / pi) * np.array([0.01532, 0.000443])
    assert ell3_si < 0 < ell5_si
    alpha, alpha_initial, mu, chi = 0.1, 0.11, 1.0, 0.9
    f = alpha * sqrt(-ell3_si / (8 * ell3_sg))
    u = alpha**2 / (8 * f**2)
    norm = 2 * pi * mu * alpha_initial**4
    e_gravity = norm * (ell3_sg**2 + ell5_sg**2)
    fraction3 = norm * ell3_sg**2 / e_gravity
    _, actual = _mixed_coefficients(0.0, e_gravity, alpha, mu, f**-4, chi,
                                    True, fraction3, alpha_initial)
    assert actual == pytest.approx(norm * (ell5_sg + u * ell5_si)**2, rel=1e-8, abs=0)


@pytest.mark.requires_data
def test_solver_gev_conversion_at_foster_rodd_eq7(monkeypatch):
    """Use Eq. (7)'s physical f to test the Planck convention at the ODE boundary."""
    import cloud_evolution as ev

    class Captured(Exception):
        pass

    def capture(t, state, network, aa, cc, table, parameters, *bounds):
        alpha0, mu, _, fourth, sg, gw, coherent, special = parameters
        assert (sg, gw, coherent, special) == (1., 1., 1., 0.)
        # Eq. (6), leading hydrogenic limit, before the finite-alpha
        # corrections in the regulated grid. The printed f is rounded.
        h = 8 * (1 + sqrt(1 - .9**2)) * mu * alpha0**7 * .0914**2
        mixed, _ = ev._mixed_coefficients(h, 0., alpha0, mu, fourth,
                                           .9, True, network[19], alpha0)
        assert mixed / h < 1e-4
        raise Captured

    monkeypatch.setattr(ev, "_rhs", capture)
    # Call the initial RHS directly, without entering the Fortran solver.
    monkeypatch.setattr(ev, "solve_ivp", lambda fun, span, y, **kw: fun(span[0], y))
    with pytest.raises(Captured):
        ev.solve_cloud(alpha_initial=.1, f_GeV=6.1e16, basis="two_level",
                       chi_initial=.9, t_years=[.01, 1.e8])
