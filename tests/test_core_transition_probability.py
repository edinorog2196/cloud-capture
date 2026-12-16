from pathlib import Path
import sys
import unittest
import pytest

import numpy as np
from mpmath import coulombf


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import core  # noqa: E402

from core import (  # noqa: E402
    Enlm_over_mu,
    chi_saturated,
    compute_total_dE_b2b,
    compute_total_dE_b2f,
    compute_total_dLz_b2b,
    compute_total_dLz_b2f,
    compute_total_dP_b2b,
    compute_total_dP_b2f,
    compute_total_transfers_b2b,
    compute_total_transfers_b2f,
    dE_b2b,
    dLz_b2b,
    dP_b2b,
    transfer_components_b2b,
)


@pytest.mark.slow
def test_production_b2f_reproduces_stable_211_kernel_beyond_old_example_edge():
    """Reproduce the regular-wave result for alpha=.05, q=.1 and iota=0."""
    from compute_transfer import PRODUCTION_TRANSFER_NUMERICS as settings
    assert core.get_rho_grid(10., .05, .1, (2, 1, 1), 2)[0].size == 0
    probability, energy, angular = compute_total_transfers_b2f(
        10., .05, .1, .01, (2, 1, 1), lomax=settings['b2f_lomax'],
        max_rho_pts=settings['max_rho_pts'], threshold=settings['threshold'])
    np.testing.assert_allclose([probability, energy],
        [8.493189400273522e-4, -3.6546193146689055e-9], rtol=1e-8)
    assert np.isfinite(angular)


@pytest.mark.parametrize("rho, ell, spacing, radius_max", [
    (0.1, 12, 0.16, 80.0),
    (0.1, 16, 0.16, 80.0),
    (35.0, 12, 0.40 / 35.0, 2.0),
])
def test_encounter_coulomb_grid_matches_regular_wave(rho, ell, spacing, radius_max):
    """Check high partial waves and the small-pericenter high-momentum regime."""
    radius = np.arange(spacing, radius_max, spacing)
    probe = np.linspace(0, radius.size - 1, 21, dtype=int)
    expected = np.array([
        float(coulombf(ell, -1.0 / rho, rho * radius[i])) for i in probe
    ])
    coulomb = core.coulomb_f_grid(radius, rho, ell)
    np.testing.assert_allclose(
        coulomb[probe], expected, rtol=0.0, atol=3e-5 * np.max(np.abs(expected)),
    )
    outer = radius[-1]
    np.testing.assert_allclose(core.Rkl(outer, rho, ell), 2*expected[-1]/outer, rtol=1e-6)


def test_scalar_coulomb_origin_and_public_cutoff():
    rho = .1
    scale = 2*np.pi/rho
    assert core.Rkl(0., rho, 0) == pytest.approx(2*rho*np.sqrt(scale / -np.expm1(-scale)))
    assert core.Rkl(0., rho, 12) == 0j
    assert core.Rkl(core.RKL_ZMAX/rho, rho, 12) == 0j


@pytest.mark.parametrize("lo", [0, 1, 2, 10])
def test_bound_free_radial_prefix_sum_matches_direct_quadrature(lo):
    """The fast radial accumulation preserves the recoil-subtracted kernel."""
    yp, ni, li, rho, lj = 0.2, 3, 2, 0.1, 12
    r, fast = core.radial_LUT_b2f(yp, lo, ni, li, rho, lj)
    z_max = core.IKR_ZMAX_FACTOR * ni
    count = max(
        core.B2F_MIN_ZPTS,
        int(z_max * rho * core.B2F_POINTS_PER_WAVELENGTH / (2 * np.pi)),
    )
    z = np.linspace(0.0, z_max, count)[1:]
    wave = core.coulomb_f_grid(z, rho, lj)
    bound = np.array([core.Rnl(radius, ni, li) for radius in z])
    base = 2.0 * z * bound * wave * (z[1] - z[0])
    base[-1] *= 0.5
    sample = np.arange(0, r.size, 23)
    direct = []
    for radius in r[sample]:
        kernel = (
            np.minimum(z, radius)**lo / np.maximum(z, radius)**(lo + 1)
        )
        if lo <= 1:
            kernel -= z**lo / radius**(lo + 1)
        direct.append(np.dot(base, kernel) * radius**(lo + 1))
    np.testing.assert_allclose(
        fast[sample], direct, rtol=2e-10, atol=1e-12 * np.max(np.abs(direct)),
    )


@pytest.mark.parametrize("yp, rho_max_cap", [
    (23.981756614375673, None),
    (1.0, 5e-5),
    (1.0, core.RHO_MIN_DEFAULT),
])
def test_bound_free_grid_empty_when_upper_limit_does_not_exceed_lower(yp, rho_max_cap):
    rhos, weights = core.get_rho_grid(
        yp, 0.1, 0.1, (2, 1, 1), 10, rho_max_cap=rho_max_cap,
    )
    assert rhos.size == weights.size == 0


@pytest.mark.slow
def test_stable_322_response_for_admitted_shipped_orientation():
    """At the q=.1 archive knot, the stable continuum converges with the cutoff."""
    yp, alpha, q, qc = 10.014383987540798, 0.1, 0.1, 0.01
    p_bound = 0.039241431352236476
    e_bound = -5.95342247600659e-8
    e_gw = core.dE_GW(yp, alpha, q)
    totals = []
    for lmax in (10, 12, 14):
        p_free, e_free, angular = compute_total_transfers_b2f(
            yp, alpha, q, qc, (3, 2, 2), lomax=lmax, max_rho_pts=1000,
        )
        assert 0 < p_bound + p_free < 0.1
        assert e_free < 0 and angular < 0
        totals.append(e_bound + e_free + e_gw)
    np.testing.assert_allclose(
        totals, [-3.452336284418615e-7, -3.456550558621344e-7, -3.457001187496519e-7],
        rtol=1e-8,
    )
    assert abs(totals[2] / totals[0] - 1) < 0.002


class CoreTransitionProbabilityTests(unittest.TestCase):
    def test_transfer_driver_uses_core_angular_momentum_apis(self):
        """The table generator dispatches directly to the shared kernels."""
        from compute_transfer import resolve_kernel, resolve_gw_loss

        self.assertIs(resolve_kernel("angular_momentum", "b2b"), core.compute_total_dLz_b2b)
        self.assertIs(resolve_kernel("angular_momentum", "b2f"), core.compute_total_dLz_b2f)
        self.assertIs(resolve_gw_loss("angular_momentum"), core.dL_GW)

    def test_bound_bound_diagonal_state_is_not_a_transition(self):
        """The initial state must contribute zero transition probability."""
        probability = dP_b2b(
            1.0,
            0.1,
            0.3,
            (2, 1, 1),
            (2, 1, 1),
            lomax=1,
        )

        self.assertEqual(probability, 0.0)

    def test_bound_bound_probability_matches_energy_normalization(self):
        """Check dE/M = qc times the level gap times transition probability."""
        yp = 1.0
        alpha = 0.1
        q = 0.1
        qc = 0.01
        initial = (2, 1, 1)
        final = (1, 0, 0)
        chi = chi_saturated(alpha, initial[-1])
        level_gap = Enlm_over_mu(initial, alpha, chi) - Enlm_over_mu(
            final, alpha, chi
        )

        probability = dP_b2b(
            yp, alpha, q, initial, final, lomax=1
        )
        energy = dE_b2b(
            yp, alpha, q, qc, initial, final, lomax=1
        )

        np.testing.assert_allclose(
            energy,
            qc * level_gap * probability,
            rtol=1.0e-12,
            atol=0.0,
        )

    def test_shared_bound_bound_kernel_matches_component_apis(self):
        """Probability, energy and angular momentum share one amplitude."""
        arguments = (1.0, 0.1, 0.1, 0.01, (2, 1, 1), (3, 2, 0))
        joint = transfer_components_b2b(*arguments, lomax=1)

        separate = (
            dP_b2b(
                arguments[0], arguments[1], arguments[2],
                arguments[4], arguments[5], lomax=1,
            ),
            dE_b2b(*arguments, lomax=1),
            dLz_b2b(*arguments, lomax=1),
        )
        # Numba's fastmath compilation can reassociate the component-only
        # wrappers slightly differently from the tuple-returning joint call.
        np.testing.assert_allclose(joint, separate, rtol=2.0e-11, atol=0.0)

    def test_joint_bound_bound_total_and_convergence_diagnostics(self):
        """Joint totals preserve wrappers and require three small shells."""
        common = dict(
            yp=1.0,
            alpha=0.1,
            q=0.1,
            st1=(2, 1, 1),
            lomax=1,
            nmax_initial=2,
            max_n_limit=5,
            threshold=1.0,
        )
        probability, energy, angular, diagnostics = compute_total_transfers_b2b(
            qc=0.01, return_diagnostics=True, **common
        )

        self.assertTrue(diagnostics["converged"])
        self.assertEqual(diagnostics["required_consecutive_small_shells"], 3)
        self.assertEqual(diagnostics["n_reached"], 5)
        self.assertEqual(len(diagnostics["shell_history"]), 3)
        np.testing.assert_allclose(
            probability,
            compute_total_dP_b2b(**common),
            rtol=1.0e-13,
            atol=0.0,
        )
        np.testing.assert_allclose(
            energy,
            compute_total_dE_b2b(qc=0.01, **common),
            rtol=1.0e-13,
            atol=0.0,
        )
        np.testing.assert_allclose(
            angular,
            compute_total_dLz_b2b(qc=0.01, **common),
            rtol=1.0e-13,
            atol=0.0,
        )

    def test_joint_bound_free_driver_evaluates_full_l2_range(self):
        """Bound-free totals never terminate before the finite l2 maximum."""
        common = dict(
            yp=1.0,
            alpha=0.1,
            q=0.1,
            st1=(2, 1, 1),
            lomax=1,
            max_rho_pts=8,
            rho_max_cap=0.1,
        )
        probability, energy, angular, diagnostics = compute_total_transfers_b2f(
            qc=0.01,
            return_diagnostics=True,
            **common,
        )

        self.assertTrue(diagnostics["evaluated_full_l2_range"])
        self.assertEqual(diagnostics["l2_min"], 0)
        self.assertEqual(diagnostics["l2_max"], 2)
        self.assertEqual(diagnostics["n_l2_shells"], 3)
        self.assertEqual(
            [entry["l2"] for entry in diagnostics["shell_history"]],
            [0, 1, 2],
        )
        self.assertTrue(np.all(np.isfinite([probability, energy, angular])))
        np.testing.assert_allclose(
            probability, compute_total_dP_b2f(**common), rtol=1.0e-12, atol=0.0
        )
        np.testing.assert_allclose(
            energy,
            compute_total_dE_b2f(qc=0.01, **common),
            rtol=1.0e-12,
            atol=0.0,
        )
        np.testing.assert_allclose(
            angular,
            compute_total_dLz_b2f(qc=0.01, **common),
            rtol=1.0e-12,
            atol=0.0,
        )


if __name__ == "__main__":
    unittest.main()
