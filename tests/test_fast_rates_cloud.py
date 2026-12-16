import pytest

pytestmark = [pytest.mark.requires_data, pytest.mark.usefixtures("python_rate_kernels")]
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fast_rates
from data_io import (
    RESPONSE_COORDINATE_FORMULA,
    RESPONSE_COORDINATE_NAME,
    enhancement_table_path,
    save_enhancement_table,
    save_s_table,
)


@njit
def _seed_age_sampler(seed):
    """Seed the serial Numba RNG used by sample_BH_age, independent of NumPy."""
    np.random.seed(seed)


def qc_max_reference(alpha, m, Xi=0.9):
    """Provide the qc max reference helper.

    Parameters:
        alpha (float): Alpha used by this routine.
        m (int): M used by this routine.
        Xi (Any): Xi used by this routine.

    Returns:
        Any: Result produced by ``qc_max_reference``.
    """
    if Xi <= 0.0:
        return 0.0
    m_min = np.ceil(2 * alpha)
    if m < m_min:
        return 0.0
    if m > m_min:
        Xi = min(alpha / (m - 1) / (alpha**2 / (m - 1) ** 2 + 0.25), Xi)
    y = alpha / m
    X = y / (y**2 + 0.25)
    return float(
        (
            -1.0
            + X
            / Xi
            * (1.0 - np.sqrt(1.0 - Xi * X))
            / (1.0 - np.sqrt(1.0 - X**2))
        )
        * np.heaviside(Xi - X, 1)
        * np.heaviside(0.5 - y, 1)
    )


class FastRatesCloudTests(unittest.TestCase):
    def test_hannah_radii_use_same_stellar_mass_conversion(self):
        masses = np.array([1e5, 4e6, 1e8])
        for key, A, B in [('hannah_default', .75, 1.40),
                          ('hannah_alternative', .62, 1.51)]:
            observed_pc = 10**B * (masses/1e8)**A
            params = fast_rates.R_INFL_PRESCRIPTIONS[key]
            converted_pc = fast_rates.r_max_over_rG_SMBH(
                masses, params['r_max_model'], params['r_infl_A'], params['r_infl_B'],
            ) * fast_rates.GN_PC_MSUN * masses
            # Allow only the stated three-decimal rounding of the intercept.
            np.testing.assert_allclose((converted_pc/observed_pc)**1.5, 2., rtol=.002)
        self.assertEqual(fast_rates.R_INFL_STELLAR_GAMMA, 1.5)

    def test_thomas_radius_encloses_twice_the_black_hole_mass(self):
        # Reconstruct Thomas Figs. 3-4 at several masses, independently of A/B.
        masses = np.array([1e5, 4e6, 1e8])
        core_kpc = 10**((np.log10(masses) - 10.27) / 1.17)
        soi_pc = 1e3 * 10**(-.01) * core_kpc**.95
        prescription = fast_rates.R_INFL_PRESCRIPTIONS['thomas']
        radius_pc = fast_rates.r_max_over_rG_SMBH(
            masses, prescription['r_max_model'],
            prescription['r_infl_A'], prescription['r_infl_B'],
        ) * fast_rates.GN_PC_MSUN * masses
        # M_star scales as r^(3-gamma), with gamma=3/2 for this conversion.
        np.testing.assert_allclose((radius_pc/soi_pc)**1.5, 2., rtol=1e-13)
        self.assertAlmostEqual(radius_pc[1], 1.6309655072712128, places=12)
        self.assertEqual(prescription['xi'], 3.)

    def test_default_rmax_uses_physical_power_law_and_rg_normalization(self):
        masses = np.array([1.0e6, 1.0e8])
        rmax_over_rg = fast_rates.r_max_over_rG_SMBH(masses)
        recovered_r_infl_pc = (
            rmax_over_rg * fast_rates.GN_PC_MSUN * masses
        )
        expected_pc = 10.0**1.601 * (masses / 1.0e8) ** 0.75

        np.testing.assert_allclose(recovered_r_infl_pc, expected_pc, rtol=1e-13)
        self.assertAlmostEqual(
            rmax_over_rg[0] / rmax_over_rg[1],
            (masses[0] / masses[1]) ** (0.75 - 1.0),
            places=13,
        )

    def test_historical_m_sigma_rmax_remains_selectable(self):
        mass = 4.0e6
        expected_sigma = (
            200.0
            / fast_rates.CLIGHT
            * (mass / 3.097e8) ** (1.0 / 4.384)
        )
        actual = fast_rates.r_max_over_rG_SMBH(
            mass, fast_rates.R_MAX_MODEL_M_SIGMA
        )

        self.assertAlmostEqual(actual, 1.0 / expected_sigma**2, places=12)

    def test_power_law_rate_model_requires_finite_A_and_B(self):
        with self.assertRaisesRegex(ValueError, "r_infl_A and r_infl_B"):
            fast_rates.detection_rate_tot_legacy(
                n=1,
                detection_volume=False,
                r_max_model="power_law",
                r_infl_A=None,
                r_infl_B=1.4,
            )


    def test_dual_detector_rates_use_independent_volume_tables(self):
        masses = np.array([8.0, 250.0])
        mass_ratios = np.array([1.0e-3, 1.0])
        pericenters = np.array([8.0, 1.0e4])
        shape = (2, 2, 2)
        d_l2 = (
            np.array([8.0, 5250.0]),
            pericenters,
            np.ones((2, 2)),
        )
        o4_volume = (
            masses,
            mass_ratios,
            pericenters,
            np.ones(shape),
            np.ones(shape),
        )
        et_volume = (
            masses,
            mass_ratios,
            pericenters,
            10.0 * np.ones(shape),
            2.0 * np.ones(shape),
        )

        result = fast_rates.detection_rate_tot_legacy(
            n=20,
            detection_volume=True,
            cosmological_volume=True,
            dL2_tab_data=d_l2,
            Vdet_cosmo_tab_data=o4_volume,
            dL2_tab_data_et=d_l2,
            Vdet_cosmo_tab_data_et=et_volume,
            cloud=False,
            MBH_MAX=30.0,
        )

        self.assertAlmostEqual(result.rate_et, 10.0 * result.rate, places=12)
        self.assertAlmostEqual(
            result.near_rate_et, 10.0 * result.near_rate, places=12
        )
        self.assertEqual(len(result.mean), len(fast_rates.DetectionRateResult._fields))
        self.assertEqual(len(tuple(result)), 21)

    def make_cloud_table(self, directory, q=1.0, inclinations=None, *, probability_kernel=False):
        """Provide the make cloud table helper.

        Parameters:
            directory (Any): Directory used by this routine.
            q (float): Q used by this routine.
            inclinations (float): Inclinations used by this routine.
            probability_kernel (bool): Include an explicitly valid zero-probability kernel.

        Returns:
            Any: Result produced by ``make_cloud_table``.
        """
        if inclinations is None:
            inclinations = fast_rates.CLOUD_INCLINATIONS_DEFAULT
        yp = np.array([0.0999999, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 30.00003])
        kernel = -np.ones((len(inclinations), yp.size))
        kernel[:, [0, -1]] = 0.0
        save_enhancement_table(
            enhancement_table_path(directory, (2, 1, 1), q),
            state=(2, 1, 1),
            q=q,
            alpha_ref=0.1,
            qc_ref=0.01,
            inclinations=inclinations,
            yp=yp,
            K=kernel,
            P_kernel=np.zeros_like(kernel) if probability_kernel else None,
            wmax_sq_enhancement=np.ones_like(kernel),
            trusted_yp_bounds=(0.1, 30.0),
        )

    def make_s_table(self, directory, q=1.0, inclinations=None):
        """Create one historical response table for legacy-loader tests.

        Args:
            directory (str | Path): Temporary table directory.
            q (float): Binary mass ratio.
            inclinations (np.ndarray | None): Optional inclination grid.

        Returns:
            None: The response archive is written to disk.
        """
        if inclinations is None:
            inclinations = fast_rates.CLOUD_INCLINATIONS_DEFAULT
        velocity = np.logspace(-8, -2, 8)
        chi = np.logspace(-6, 2, 8)
        response = np.ones((len(inclinations), velocity.size))
        sigma_gw = np.ones(velocity.size)
        save_s_table(
            Path(directory) / f"S_211_q_{q:g}.npz",
            state=(2, 1, 1),
            q=q,
            alpha_ref=0.1,
            qc_ref=0.01,
            inclinations=inclinations,
            velocity=velocity,
            chi=chi,
            response=response,
            sigma_capture=response,
            sigma_gw=sigma_gw,
            metadata={
                "response_coordinate": RESPONSE_COORDINATE_NAME,
                "xi_formula": RESPONSE_COORDINATE_FORMULA,
            },
        )

    def test_qc_max_matches_reference_formula(self):
        """Check that qc max matches reference formula behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        self.assertTrue(
            math.isclose(
                fast_rates.qc_max(0.1, 1, 0.9),
                qc_max_reference(0.1, 1, 0.9),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        )
        self.assertEqual(fast_rates.qc_max(0.1, 1, 0.1), 0.0)

    def test_qc_211_matches_legacy_formula(self):
        """Check that qc 211 matches legacy formula behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        cases = [
            (1e9, 0.03, 1e-13, 0.9, 0.024233718877407304),
            (1e9, 0.05, 2e-13, 0.9, 0.03540897147601647),
            (1e9, 0.10, 2e-13, 0.9, 0.00010007196542545907),
        ]

        for t, alpha, mu, chi, expected in cases:
            self.assertTrue(
                math.isclose(
                    fast_rates.qc_211(t, alpha, mu, chi),
                    expected,
                    rel_tol=1e-12,
                    abs_tol=1e-15,
                )
            )

    def test_qc_211_requires_cloud_growth_time(self):
        """Check that qc 211 requires cloud growth time behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        self.assertEqual(fast_rates.qc_211(0.0, 0.1, 2e-13, 0.9), 0.0)
        self.assertGreater(
            fast_rates.qc_211(
                fast_rates.BH_AGE_YR_DEFAULT,
                0.1,
                2e-13,
                0.9,
            ),
            0.0,
        )

    def test_capture_response_xi_includes_kinetic_factor_two(self):
        """Check that capture response xi includes kinetic factor two behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        velocity = np.array([1e-4, 2e-4])
        expected = velocity**2 / (2.0 * 0.5 * 0.01 * 0.1**2 * (1.0 + 0.5))

        np.testing.assert_allclose(
            fast_rates.capture_response_xi(velocity, 0.5, 0.01, 0.1),
            expected,
        )

    def test_G_annihil_211_matches_analytical_expression(self):
        """Check that G annihil 211 matches analytical expression behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        alpha = 0.1
        mu = 2e-13
        qc = 0.01
        expected = qc * 1e-2 * alpha**13 * mu * fast_rates.eV_to_Hz
        self.assertTrue(
            math.isclose(
                fast_rates.G_annihil_211(alpha, mu, qc),
                expected,
                rel_tol=1e-15,
                abs_tol=0.0,
            )
        )

    def test_fixed_BH_age_sampler(self):
        """Check that fixed BH age sampler behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        age = fast_rates.sample_BH_age(
            fast_rates.BH_AGE_FIXED,
            1e9,
            1e7,
            1e10,
        )
        self.assertEqual(age, 1e9)

    def test_BH_age_distribution_filename_tags(self):
        """Check that BH age distribution filename tags behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        self.assertEqual(
            fast_rates.BH_age_distribution_tag(fast_rates.BH_AGE_FIXED),
            "fixed_1e09yr",
        )
        self.assertEqual(
            fast_rates.BH_age_distribution_tag(fast_rates.BH_AGE_UNIFORM),
            "uniform_1e08_1e10yr",
        )
        self.assertEqual(
            fast_rates.BH_age_distribution_tag(fast_rates.BH_AGE_LOG_UNIFORM),
            "loguniform_1e08_1e10yr",
        )

    def test_uniform_BH_age_sampler(self):
        """Check that uniform BH age sampler behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        lo, hi = 1e7, 1e10
        _seed_age_sampler(12345)
        ages = np.array([
            fast_rates.sample_BH_age(
                fast_rates.BH_AGE_UNIFORM,
                1e9,
                lo,
                hi,
            )
            for _ in range(20_000)
        ])

        self.assertTrue(np.all((lo <= ages) & (ages <= hi)))
        self.assertTrue(
            math.isclose(np.mean(ages), 0.5 * (lo + hi), rel_tol=0.02)
        )

    def test_log_uniform_BH_age_sampler(self):
        """Check that log uniform BH age sampler behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        lo, hi = 1e7, 1e10
        _seed_age_sampler(12345)
        ages = np.array([
            fast_rates.sample_BH_age(
                fast_rates.BH_AGE_LOG_UNIFORM,
                1e9,
                lo,
                hi,
            )
            for _ in range(20_000)
        ])

        self.assertTrue(np.all((lo <= ages) & (ages <= hi)))
        self.assertTrue(
            math.isclose(
                np.mean(np.log(ages)),
                0.5 * (np.log(lo) + np.log(hi)),
                rel_tol=0.002,
            )
        )

    def test_load_cloud_data_reads_versioned_table(self):
        """Check that load cloud data reads versioned table behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            self.make_cloud_table(directory)
            q_tabu, data_list, inclinations, alpha_ref = fast_rates.load_cloud_data(
                results_dir=directory,
                required_q_values=(1.0,),
            )

        self.assertEqual(q_tabu.tolist(), [1.0])
        self.assertEqual(data_list[0].shape, (6, 8))
        np.testing.assert_array_equal(
            inclinations, fast_rates.CLOUD_INCLINATIONS_DEFAULT
        )
        self.assertEqual(alpha_ref, 0.1)

    def test_load_cloud_data_missing_directory_is_an_error(self):
        """Check that load cloud data missing directory is an error behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            with self.assertRaisesRegex(FileNotFoundError, "directory not found"):
                fast_rates.load_cloud_data(results_dir=missing)

    def test_load_cloud_data_missing_required_q_is_an_error(self):
        """Check that load cloud data missing required q is an error behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            self.make_cloud_table(directory, q=1.0)
            with self.assertRaisesRegex(FileNotFoundError, "missing enhancement tables"):
                fast_rates.load_cloud_data(
                    results_dir=directory,
                    required_q_values=(0.1, 1.0),
                )

    def test_load_cloud_data_legacy_reads_S_table(self):
        """Check that the retained legacy loader reads historical S archives.

        Returns:
            None: Assertions validate the legacy payload.
        """
        with tempfile.TemporaryDirectory() as directory:
            self.make_s_table(directory)
            q_grid, data, inclinations, alpha_ref = fast_rates.load_cloud_data_legacy(
                results_dir=directory, required_q_values=(1.0,)
            )

        np.testing.assert_array_equal(q_grid, [1.0])
        self.assertEqual(data[0].shape, (6, 8))
        np.testing.assert_array_equal(inclinations, fast_rates.CLOUD_INCLINATIONS_DEFAULT)
        self.assertEqual(alpha_ref, 0.1)

    def test_public_rate_apis_accept_fixed_state_legacy_capture(self):
        """Run both public rates end to end with the retained S-table solver.

        Returns:
            None: Assertions require finite legacy-mode rate outputs.
        """
        with tempfile.TemporaryDirectory() as directory:
            # Cover all sampled mass ratios; a q=1-only response has no
            # support for the unequal-mass binaries used by either API.
            for q in (0.01, 1.0):
                self.make_s_table(directory, q=q)
            cloud_data = fast_rates.load_cloud_data_legacy(
                results_dir=directory, required_q_values=(0.01, 1.0)
            )
            total = fast_rates.detection_rate_tot_legacy(
                n=8,
                detection_volume=False,
                cloud=True,
                cloud_tab_data=cloud_data,
                legacy_cloud_wbar=True,
                require_p_low=False,  # Historical S tables contain no probabilities.
                integrate_spins=False,
                mu=1e-13,
            )
            differential = fast_rates.detection_rate_Mtot_q(
                30.0,
                0.5,
                n=8,
                detection_volume=False,
                cloud=True,
                cloud_tab_data=cloud_data,
                legacy_cloud_wbar=True,
                require_p_low=False,
                integrate_spins=False,
                mu=1e-13,
            )

        self.assertTrue(np.all(np.isfinite(total)))
        self.assertTrue(np.all(np.isfinite(differential)))

    def test_total_rate_accepts_automatic_state_legacy_capture(self):
        """Run the retained S solver with the eight-entry two-state payload."""
        with tempfile.TemporaryDirectory() as directory:
            for q in (0.01, 1.0):
                self.make_s_table(directory, q=q)
            cloud_211 = fast_rates.load_cloud_data_legacy(
                (2, 1, 1), results_dir=directory, required_q_values=(0.01, 1.0)
            )
            cloud_data = (*cloud_211, *cloud_211)
            total = fast_rates.detection_rate_tot_legacy(
                n=8,
                detection_volume=False,
                cloud=True,
                cloud_tab_data=cloud_data,
                legacy_cloud_wbar=True,
                require_p_low=False,
                integrate_spins=False,
                mu=1e-13,
            )

        self.assertTrue(np.all(np.isfinite(total)))

    def test_isotropic_inclination_sampler_uses_cos_weights(self):
        """Check that isotropic inclination sampler uses cos weights behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        n = 100_000
        counts = np.zeros(5)
        for _ in range(n):
            idx = fast_rates.sample_inclination_row(
                5, True, fast_rates.CLOUD_INCLINATIONS_DEFAULT
            )
            counts[idx] += 1

        measured = counts / n
        expected = np.array(
            [
                0.125,
                0.25,
                0.25,
                0.25,
                0.125,
            ]
        )
        self.assertTrue(np.all(np.abs(measured - expected) < 0.01))

    def test_detection_rates_do_not_divide_by_loop_local_volume(self):
        """Check that detection rates do not divide by loop local volume behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        # Estimator regression: never generate a production-sized detector cache.
        dL2_tab_data = (np.array([1.0, 1e5]), np.array([8.0, 1e4]),
                        np.full((2, 2), 1e4))
        with tempfile.TemporaryDirectory() as directory:
            for q in (0.01, 1.0):
                self.make_cloud_table(directory, q=q, probability_kernel=True)
            cloud_tab_data = fast_rates.load_cloud_data(
                results_dir=directory,
                required_q_values=(0.01, 1.0),
                require_probability_kernel=True,
            )

            total_result = fast_rates.detection_rate_tot_legacy(
                n=64,
                detection_volume=True,
                cosmological_volume=False,
                cloud=True,
                dL2_tab_data=dL2_tab_data,
                cloud_tab_data=cloud_tab_data,
                require_p_low=True,
                integrate_spins=False,
                mu=1e-13,
            )
            differential_result = fast_rates.detection_rate_Mtot_q(
                30.0,
                0.5,
                n=64,
                detection_volume=True,
                cosmological_volume=False,
                cloud=True,
                dL2_tab_data=dL2_tab_data,
                cloud_tab_data=cloud_tab_data,
                require_p_low=True,
                integrate_spins=False,
                mu=1e-13,
            )

        self.assertTrue(np.all(np.isfinite(total_result)))
        self.assertTrue(np.all(np.isfinite(differential_result)))

    def test_no_detection_volume_returns_intrinsic_rates(self):
        """Check that no detection volume returns intrinsic rates behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        result = fast_rates.detection_rate_tot_legacy(
            n=64,
            detection_volume=False,
            cloud=False,
        )

        self.assertEqual(result[0], result[1])
        self.assertEqual(result[3], result[4])
        self.assertEqual(result[6], result[7])

    def test_lcdm_volume_has_euclidean_low_redshift_limit(self):
        """Check that LCDM volume tends to the all-sky Euclidean volume."""
        z = 1e-4
        d_l = fast_rates.luminosity_distance_lcdm_Mpc(z)
        volume = fast_rates.time_dilated_comoving_volume_lcdm_Mpc3(z)
        euclidean = 4.0 * math.pi / 3.0 * d_l**3

        self.assertTrue(
            math.isclose(volume, euclidean, rel_tol=1e-3, abs_tol=0.0)
        )

    def test_zmax_solves_against_redshifted_mass_table(self):
        """Check that zmax uses Mtot_z when evaluating the dL2 table."""
        m_grid = np.array([10.0, 50.0])
        r_grid = np.array([8.0, 16.0])
        d_grid = np.array(
            [
                [1.0e6, 1.0e6],
                [25.0e6, 25.0e6],
            ]
        )

        zmax = fast_rates.zmax_from_detector_reach(
            5.0, 5.0, 1.0, 8.0, 0.99, 0.0, m_grid, r_grid, d_grid
        )
        detector_d_l = math.sqrt(
            fast_rates.detector_dL2_redshifted(
                5.0, 5.0, 1.0, 8.0, 0.99, 0.0, zmax, m_grid, r_grid, d_grid
            )
        )
        cosmology_d_l = fast_rates.luminosity_distance_lcdm_Mpc(zmax)

        self.assertGreater(zmax, 0.0)
        self.assertTrue(
            math.isclose(detector_d_l, cosmology_d_l, rel_tol=1e-8, abs_tol=1e-8)
        )

    def test_vdet_interpolation_is_symmetric_for_q_above_one(self):
        """Cloud mass loss must not send q > 1 detector draws to root finding."""
        m_grid = np.array([10.0, 20.0])
        q_grid = np.array([0.1, 0.5, 1.0])
        r_grid = np.array([8.0, 16.0])
        v_grid = np.arange(1.0, 13.0).reshape(2, 3, 2)
        dl_grid = 10.0 * v_grid

        below_one = fast_rates.interp_vdet_cosmo_table(
            15.0, 0.8, 12.0, m_grid, q_grid, r_grid, v_grid, dl_grid
        )
        above_one = fast_rates.interp_vdet_cosmo_table(
            15.0, 1.25, 12.0, m_grid, q_grid, r_grid, v_grid, dl_grid
        )

        self.assertTrue(np.allclose(above_one, below_one, rtol=1e-13, atol=0.0))
        self.assertGreater(above_one[0], 0.0)

    def test_cosmology_cache_defaults_cover_post_cloud_mass_tail(self):
        """Production cache bounds include binaries shifted just below 10 Msun."""
        self.assertEqual(fast_rates.DL2_MTOT_MIN_DEFAULT, 8.0)
        self.assertEqual(
            fast_rates.dL2_tabulation_path(
                detector="aLIGO_O4", Mtot_max=400.0
            ).name,
            "dL2_tabulation_Mtot_8_400.npz",
        )
        self.assertEqual(
            fast_rates.Vdet_cosmo_tabulation_path(
                detector="aLIGO_O4",
                Mtot_source_min=8.0,
                Mtot_source_max=250.0,
                dL2_Mtot_z_max=400.0,
            ).name,
            "Vdet_cosmo_tabulation_Msrc_8_250_Mz_400.npz",
        )

    def test_independent_mass_and_mass_ratio_categories(self):
        """Check that independent mass and mass ratio categories behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        result = fast_rates.detection_rate_Mtot_q(
            255.0,
            0.275,
            n=64,
            detection_volume=False,
            cloud=False,
            MBH_MAX=250.0,
        )

        self.assertIsInstance(result, fast_rates.DetectionRateEstimate)
        self.assertIsInstance(result.mean, fast_rates.DetectionRateResult)
        self.assertGreater(result.acceptance, 0.0)

        self.assertEqual(result.m1_gt20_rate, result.rate)
        self.assertEqual(result.m1_gt20_rate_merger, result.rate_merger)
        self.assertEqual(result.m1_gt20_acceptance, result.acceptance)

        self.assertEqual(result.m1_gt50_rate, result.rate)
        self.assertEqual(result.m1_gt50_rate_merger, result.rate_merger)
        self.assertEqual(result.m1_gt50_acceptance, result.acceptance)

        self.assertEqual(result.q_lt05_rate, result.rate)
        self.assertEqual(result.q_lt05_rate_merger, result.rate_merger)
        self.assertEqual(result.q_lt05_acceptance, result.acceptance)
        self.assertEqual(result.q_lt03_rate, result.rate)
        self.assertEqual(result.q_lt03_rate_merger, result.rate_merger)
        self.assertEqual(result.q_lt03_acceptance, result.acceptance)
        self.assertEqual(result.q_lt01_rate, 0.0)
        self.assertEqual(result.q_lt01_rate_merger, 0.0)
        self.assertEqual(result.q_lt01_acceptance, 0.0)

    def test_mass_and_mass_ratio_categories_are_independent(self):
        """Check that mass and mass ratio categories are independent behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        result = fast_rates.detection_rate_Mtot_q(
            60.0,
            0.5,
            n=64,
            detection_volume=False,
            cloud=False,
            MBH_MAX=100.0,
        )

        self.assertEqual(result.m1_gt20_rate, result.rate)
        self.assertEqual(result.m1_gt50_rate, 0.0)
        self.assertEqual(result.q_lt05_rate, 0.0)
        self.assertEqual(result.q_lt03_rate, 0.0)
        self.assertEqual(result.q_lt01_rate, 0.0)

    def test_q_lt05_category(self):
        """Count q below 0.5 independently of the tighter q categories."""
        result = fast_rates.detection_rate_Mtot_q(
            60.0,
            0.4,
            n=64,
            detection_volume=False,
            cloud=False,
            MBH_MAX=100.0,
        )

        self.assertGreater(result.acceptance, 0.0)
        self.assertEqual(result.q_lt05_rate, result.rate)
        self.assertEqual(result.q_lt05_rate_merger, result.rate_merger)
        self.assertEqual(result.q_lt05_acceptance, result.acceptance)
        self.assertEqual(result.q_lt03_rate, 0.0)
        self.assertEqual(result.q_lt01_rate, 0.0)

    def test_q_lt01_category(self):
        """Check that q lt01 category behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        result = fast_rates.detection_rate_Mtot_q(
            75.6,
            0.08,
            n=64,
            detection_volume=False,
            cloud=False,
            MBH_MAX=100.0,
        )

        self.assertGreater(result.acceptance, 0.0)
        self.assertEqual(result.q_lt01_rate, result.rate)
        self.assertEqual(result.q_lt01_rate_merger, result.rate_merger)
        self.assertEqual(result.q_lt01_acceptance, result.acceptance)

    def test_batch_uncertainties(self):
        """Check that batch uncertainties behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        result = fast_rates.detection_rate_tot_legacy(
            n=80,
            n_batches=4,
            detection_volume=False,
            cloud=False,
        )

        self.assertEqual(result.n_samples, 80)
        self.assertEqual(result.n_batches, 4)
        self.assertEqual(result.samples_per_batch, 20)
        self.assertTrue(np.all(np.isfinite(result.mean)))
        self.assertTrue(np.all(np.isfinite(result.batch_std)))
        self.assertTrue(np.all(np.isfinite(result.stderr)))
        self.assertGreater(result.batch_std.rate, 0.0)
        np.testing.assert_allclose(
            np.asarray(result.stderr),
            np.asarray(result.batch_std) / np.sqrt(4),
        )

    def test_batches_must_be_equal_sized(self):
        """Check that batches must be equal sized behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with self.assertRaisesRegex(ValueError, "divisible"):
            fast_rates.detection_rate_tot_legacy(
                n=10,
                n_batches=3,
                detection_volume=False,
                cloud=False,
            )

    def test_detection_run_saves_and_loads_standardized_catalog(self):
        """Check that detection run saves and loads standardized catalog behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            run = fast_rates.detection_run(
                output_dir=directory,
                n=16,
                n_batches=2,
                mass_strata=1,  # Tiny serialization test; one complete mass stratum.
                detection_volume=False,
                cloud=False,
                MBH_MAX=30.0,
                beta=2.35,
                mu=2e-13,
            )
            loaded = fast_rates.load_detection_run(run.path)
            rates_only = fast_rates.load_detection_run(
                run.path, load_samples=False
            )
            nearest = fast_rates.load_detection_run(
                Path(directory)
                / fast_rates.detection_run_id(30.0, 2.35, 2.1e-13),
                load_samples=False,
            )

            self.assertEqual(run.run_id, "MBHmax_30_beta_2.35_mu_2e-13")
            self.assertEqual(
                run.metadata["schema_version"],
                fast_rates.DETECTION_RUN_SCHEMA_VERSION,
            )
            self.assertTrue((run.path / "metadata.json").is_file())
            self.assertTrue((run.path / "rates.npz").is_file())
            self.assertTrue((run.path / "samples.npz").is_file())
            self.assertEqual(loaded.metadata["parameters"]["velocity_nodes"], 4)
            self.assertEqual(loaded.metadata["parameters"]["mass_strata"], 1)
            self.assertTrue(np.all(np.isnan(loaded.samples["wbar"][loaded.samples["valid"]])))
            self.assertEqual(loaded.estimate.n_samples, 16)
            self.assertEqual(nearest.run_id, run.run_id)
            self.assertIsNone(rates_only.samples)
            self.assertEqual(len(loaded.samples["M1"]), 16)
            self.assertIn("alpha_bh_density_1", loaded.samples)
            self.assertIn("alpha_bh_density_2", loaded.samples)
            self.assertIn("detection_weight_ET_D", loaded.samples)
            self.assertNotIn("density_alpha1", loaded.samples)
            self.assertNotIn("density_alpha2", loaded.samples)
            np.testing.assert_array_equal(
                loaded.samples["sample_id"], np.arange(16)
            )
            np.testing.assert_array_equal(
                loaded.samples["batch_id"], np.repeat([0, 1], 8)
            )

            finite_radius = np.isfinite(loaded.samples["r_over_rG"])
            np.testing.assert_allclose(
                loaded.samples["r_pc"][finite_radius],
                loaded.samples["r_over_rG"][finite_radius]
                * fast_rates.GN_PC_MSUN
                * loaded.samples["MSMBH"][finite_radius],
            )
            self.assertAlmostEqual(
                loaded.estimate.rate_merger,
                np.nansum(loaded.samples["merger_weight"]) / 16,
            )
            self.assertAlmostEqual(
                loaded.estimate.rate,
                np.nansum(loaded.samples["detection_weight"]) / 16,
            )
            self.assertAlmostEqual(
                loaded.estimate.rate_et,
                np.nansum(loaded.samples["detection_weight_ET_D"]) / 16,
            )
            self.assertAlmostEqual(
                loaded.estimate.acceptance,
                np.count_nonzero(loaded.samples["valid"]) / 16,
            )
            np.testing.assert_array_equal(
                loaded.samples["rejection_code"][loaded.samples["valid"]],
                fast_rates.REJECTION_NONE,
            )

            with self.assertRaises(FileExistsError):
                fast_rates.detection_run(
                    output_dir=directory,
                    n=16,
                    n_batches=2,
                    detection_volume=False,
                    cloud=False,
                    MBH_MAX=30.0,
                    beta=2.35,
                    mu=2e-13,
                )

    def test_detection_run_id_finds_nearest_mu_for_plotting(self):
        """Select the nearest saved mu while matching MBH_MAX and beta.

        Returns:
            None: Verifies logarithmic nearest-neighbor run lookup.
        """
        with tempfile.TemporaryDirectory() as directory:
            for candidate_mu in (1.03e-13, 0.8e-14):
                run_id = fast_rates.detection_run_id(30.0, 2.35, candidate_mu)
                run_path = Path(directory) / run_id
                run_path.mkdir()
                metadata = {
                    "run_id": run_id,
                    "parameters": {
                        "MBH_MAX": 30.0,
                        "beta": 2.35,
                        "mu": candidate_mu,
                    },
                }
                (run_path / "metadata.json").write_text(
                    json.dumps(metadata), encoding="utf-8"
                )

            selected = fast_rates.detection_run_id(
                30.0,
                2.35,
                1e-13,
                available_dir=directory,
            )

        self.assertEqual(selected, "MBHmax_30_beta_2.35_mu_1.03e-13")

    def test_schema_one_density_names_are_upgraded_on_load(self):
        """Load legacy density-exponent fields under their unambiguous names.

        Returns:
            None: Verifies schema-one run compatibility.
        """
        with tempfile.TemporaryDirectory() as directory:
            run = fast_rates.detection_run(
                output_dir=directory,
                n=8,
                n_batches=2,
                mass_strata=1,
                detection_volume=False,
                cloud=False,
                MBH_MAX=30.0,
                beta=2.35,
                mu=2e-13,
            )
            metadata_path = run.path / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["schema_version"] = 1
            metadata["sample_fields"] = [
                "density_alpha1" if name == "alpha_bh_density_1"
                else "density_alpha2" if name == "alpha_bh_density_2"
                else name
                for name in metadata["sample_fields"]
            ]
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

            samples_path = run.path / "samples.npz"
            with np.load(samples_path, allow_pickle=False) as archive:
                arrays = {
                    "density_alpha1" if name == "alpha_bh_density_1"
                    else "density_alpha2" if name == "alpha_bh_density_2"
                    else name: np.asarray(archive[name])
                    for name in archive.files
                }
            np.savez(samples_path, **arrays)

            loaded = fast_rates.load_detection_run(run.path)

        self.assertEqual(loaded.metadata["source_schema_version"], 1)
        self.assertEqual(
            loaded.metadata["schema_version"],
            fast_rates.DETECTION_RUN_SCHEMA_VERSION,
        )
        self.assertIn("alpha_bh_density_1", loaded.samples)
        self.assertIn("alpha_bh_density_2", loaded.samples)
        self.assertNotIn("density_alpha1", loaded.samples)
        self.assertNotIn("density_alpha2", loaded.samples)

    def test_schema_two_rate_vector_loads_with_missing_et_rates(self):
        """Keep pre-ET O4 runs readable and mark unavailable ET rates."""

        with tempfile.TemporaryDirectory() as directory:
            run_path = Path(directory) / "legacy"
            run_path.mkdir()
            metadata = {
                "schema_version": 2,
                "run_id": "legacy",
                "rate_fields": list(fast_rates.LEGACY_DETECTION_RATE_FIELDS),
                "sample_fields": [],
            }
            (run_path / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            values = np.arange(
                len(fast_rates.LEGACY_DETECTION_RATE_FIELDS), dtype=float
            )
            np.savez(
                run_path / "rates.npz",
                fields=np.asarray(fast_rates.LEGACY_DETECTION_RATE_FIELDS),
                mean=values,
                batch_std=np.zeros_like(values),
                stderr=np.zeros_like(values),
                n_samples=np.asarray(10),
                n_batches=np.asarray(2),
                samples_per_batch=np.asarray(5),
            )

            loaded = fast_rates.load_detection_run(
                run_path, load_samples=False
            )

        self.assertEqual(loaded.estimate.rate, values[0])
        self.assertTrue(np.isnan(loaded.estimate.rate_et))
        self.assertTrue(np.isnan(loaded.estimate.q_lt05_rate))
        self.assertEqual(loaded.metadata["source_schema_version"], 2)

    def test_schema_three_rate_vector_loads_with_missing_q_lt05_rates(self):
        """Keep pre-q<0.5 O4+ET runs readable with unavailable new fields."""

        with tempfile.TemporaryDirectory() as directory:
            run_path = Path(directory) / "schema3"
            run_path.mkdir()
            metadata = {
                "schema_version": 3,
                "run_id": "schema3",
                "rate_fields": list(fast_rates.PRE_Q_LT05_DETECTION_RATE_FIELDS),
                "sample_fields": [],
            }
            (run_path / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            values = np.arange(
                len(fast_rates.PRE_Q_LT05_DETECTION_RATE_FIELDS), dtype=float
            )
            np.savez(
                run_path / "rates.npz",
                fields=np.asarray(fast_rates.PRE_Q_LT05_DETECTION_RATE_FIELDS),
                mean=values,
                batch_std=np.zeros_like(values),
                stderr=np.zeros_like(values),
                n_samples=np.asarray(10),
                n_batches=np.asarray(2),
                samples_per_batch=np.asarray(5),
            )

            loaded = fast_rates.load_detection_run(run_path, load_samples=False)

        self.assertEqual(loaded.estimate.rate_et, values[21])
        self.assertTrue(np.isnan(loaded.estimate.q_lt05_rate))
        self.assertTrue(np.isnan(loaded.estimate.q_lt05_rate_et))
        self.assertEqual(loaded.metadata["source_schema_version"], 3)


if __name__ == "__main__":
    unittest.main()
