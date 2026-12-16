"""Independent physical normalization checks, not a copy of Eq. 56.

Imports select this checkout. The fast_rates module overview records units,
conventions, and primary sources for the independently derived identities.
"""

import pytest

pytestmark = pytest.mark.requires_data

from pathlib import Path
import sys

import numpy as np
from scipy.special import jv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fast_rates as rates


K = 121.0 / 304.0


def peters_mathews_power(n, e):
    """Independent Bessel evaluation of the quadrupole harmonic power."""
    j = lambda order: jv(order, n * e)
    return n**4 / 32.0 * (
        (j(n - 2) - 2 * e * j(n - 1) + 2 * j(n) / n
         + 2 * e * j(n + 1) - j(n + 2))**2
        + (1 - e**2) * (j(n - 2) - 2 * j(n) + j(n + 2))**2
        + 4 * j(n)**2 / (3 * n**2)
    )


def code_snr_density(e, e0, rho0, mass_time, eta, distance_time, n=2):
    """Eq. 55 density using this checkout's evolution factor and g."""
    return (
        48.0 / 95.0 * eta * mass_time**3 * rho0**2 / distance_time**2
        * rates.g_OLeary_2009(n, e) * rates.s_OLeary_2009(e, e0)
        / (n**2 * e)
    )


@pytest.mark.parametrize("e0", [0.1, 0.5, 0.9, 0.99, 0.9999])
@pytest.mark.parametrize("fraction,n", [(0.1, 1), (0.4, 2), (0.8, 5)])
def test_actual_eccentric_integrand_matches_power_times_residence_time(e0, fraction, n):
    e, rho0, mass_solar, eta, distance_time = fraction * e0, 40.0, 60.0, 0.21, 7.0
    mass_time = rates.GN_KM_MSUN * mass_solar / rates.CLIGHT
    # Derive a(e) directly from the Peters invariant, without using s(e,e0).
    a0 = mass_time * rho0 / (1 - e0)
    # Factor 1-e0^2 to avoid cancellation in this independent reference.
    a = (a0 * (e / e0)**(12.0 / 19.0) * ((1 - e0) * (1 + e0)) / (1 - e**2)
         * ((1 + K * e**2) / (1 + K * e0**2))**(870.0 / 2299.0))
    rho = rates.rhop_evol(e, rho0, e0)
    np.testing.assert_allclose(rho * mass_time / (1 - e), a, rtol=2e-14)

    power = 32.0 / 5.0 * eta**2 * mass_time**5 / a**5 * peters_mathews_power(n, e)
    frequency = rates.f_n(n, e, mass_solar, rho)
    dt_de = rates.dt_de_Peters(e, rho0, e0, mass_solar, eta)
    np.testing.assert_allclose(frequency, n * np.sqrt(mass_time / a**3) / (2 * np.pi), rtol=2e-14)
    expected_dt_de = (15.0 / 304.0 * a**4 / (eta * mass_time**3)
                      * (1 - e**2)**2.5 / (e * (1 + K * e**2)))
    np.testing.assert_allclose(dt_de, expected_dt_de, rtol=2e-14)

    # One-sided PSD Sh=1; one right-angle instrument, angle-averaged signal.
    physical = 2.0 / (5 * np.pi**2 * distance_time**2) * power / frequency**2 * dt_de
    actual = code_snr_density(e, e0, rho0, mass_time, eta, distance_time, n)
    np.testing.assert_allclose(actual, physical, rtol=2e-10)


@pytest.mark.parametrize("e0", [0.1, 0.5, 0.9, 0.99, 0.9999])
def test_circularized_tail_matches_standard_stationary_phase_waveform(e0):
    # Hold the PRESENT orbit fixed. Taking e0 -> 0 alone misses the printed
    # error, whose ratio also approaches one in that uninformative limit.
    e, a_over_mass, mass_time, eta, distance_time = 1e-4, 40.0, 3.0, 0.21, 7.0
    rho = a_over_mass * (1 - e)
    rho0 = rho / rates.rhop_evol(e, 1.0, e0)
    frequency = 1.0 / (np.pi * mass_time * a_over_mass**1.5)
    dlog_a_de = (12.0 / (19 * e) + 2 * e / (1 - e**2)
                 + 1740.0 * K * e / (2299 * (1 + K * e**2)))
    de_df = 1.0 / (1.5 * frequency * dlog_a_de)
    actual = code_snr_density(e, e0, rho0, mass_time, eta, distance_time) * de_df

    # Standard Newtonian SPA amplitude, inclination/sky averaged power 4/25.
    chirp_mass = mass_time * eta**(3.0 / 5.0)
    amplitude_squared = (5.0 / 24.0 * np.pi**(-4.0 / 3.0)
                         * chirp_mass**(5.0 / 3.0) / distance_time**2
                         * frequency**(-7.0 / 3.0))
    standard_snr_density = 4.0 * (4.0 / 25.0) * amplitude_squared
    # The finite-e physical correction is O(e^2); this tolerance resolves it
    # while excluding the 17%-50% normalization defect for these e0 values.
    np.testing.assert_allclose(actual, standard_snr_density, rtol=3e-7)


def test_present_orbit_does_not_depend_on_choice_of_initial_reference():
    e, rho, mass_time, eta, distance_time = 0.2, 25.0, 3.0, 0.21, 7.0
    densities = []
    for e0 in (0.3, 0.5, 0.9, 0.99, 0.9999):
        rho0 = rho / rates.rhop_evol(e, 1.0, e0)
        densities.append(code_snr_density(e, e0, rho0, mass_time, eta, distance_time))
    np.testing.assert_allclose(densities, densities[0], rtol=3e-14)


def test_circular_harmonic_and_nonzero_eccentric_first_harmonic():
    for n in (1, 2, 3, 8):
        assert rates.g_OLeary_2009(n, 0.0) == (1.0 if n == 2 else 0.0)
    for e in (0.1, 0.5, 0.9):
        expected = peters_mathews_power(1, e)
        assert expected > 0
        np.testing.assert_allclose(rates.g_OLeary_2009(1, e), expected, rtol=2e-12)


def test_printed_factor_fails_a_fixed_present_orbit_check():
    # A negative control: reinserting exactly the printed Eq. 56 factor must
    # break invariance, even without integrating an entire inspiral.
    e, rho, mass_time, eta, distance_time = 0.2, 25.0, 3.0, 0.21, 7.0
    printed_densities = []
    for e0 in (0.3, 0.99):
        rho0 = rho / rates.rhop_evol(e, 1.0, e0)
        corrected = code_snr_density(e, e0, rho0, mass_time, eta, distance_time)
        printed_densities.append(corrected * (1 + e0**2) / (1 + e0)**2)
    assert not np.isclose(*printed_densities, rtol=0.1, atol=0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
