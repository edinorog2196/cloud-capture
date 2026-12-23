import pytest

pytestmark = pytest.mark.requires_data
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fast_rates
from data_io import (
    discover_enhancement_tables,
    encounter_table_path,
    enhancement_table_path,
    load_enhancement_table,
    save_encounter_table,
    save_enhancement_table,
)
from generate_enhancement import (
    DEFAULT_ALPHA_REFS,
    N_GW,
    cloud_energy_kernel,
    generate_enhancement_table,
    pericenter_cross_section_enhancement_curve,
    tabulate_kernel,
)


class EnhancementRateTests(unittest.TestCase):
    def save_enhancement(self, directory, q=1.0, K_value=-2.0, **metadata):
        inclinations = np.array([0.0, np.pi])
        yp = np.array([0.0999999, 0.1, 1.0, 30.0, 30.00003])
        K = np.zeros((inclinations.size, yp.size))
        K[:, 1:-1] = K_value
        path = enhancement_table_path(directory, (2, 1, 1), q)
        save_enhancement_table(
            path,
            state=(2, 1, 1),
            q=q,
            alpha_ref=0.1,
            qc_ref=0.01,
            inclinations=inclinations,
            yp=yp,
            K=K,
            wmax_sq_enhancement=np.ones_like(K),
            trusted_yp_bounds=(0.1, 30.0),
            metadata={"test": True, **metadata},
        )
        return path

    def save_encounter_pair(
        self, directory, q=0.5, total_probability_kernel=0.05
    ):
        state = (2, 1, 1)
        alpha = DEFAULT_ALPHA_REFS[state]
        qc = 0.01
        inclinations = np.array([0.0, np.pi])
        yp = np.array([0.1, 1.0, 30.0])
        denominator = qc * q**2 * alpha**2
        for channel, values in (
            ("b2b", np.full((2, yp.size), denominator)),
            ("b2f", np.full((2, yp.size), -3.0 * denominator)),
        ):
            save_encounter_table(
                encounter_table_path(directory, state, channel, alpha, q),
                state=state,
                channel=channel,
                observable="energy",
                alpha=alpha,
                q=q,
                qc=qc,
                inclinations=inclinations,
                yp=yp,
                values=values,
                metadata={"completed_points": yp.size},
            )
        for channel, values in (
            (
                "b2b",
                np.full(
                    (2, yp.size), 0.4 * total_probability_kernel * q**2
                ),
            ),
            (
                "b2f",
                np.full(
                    (2, yp.size), 0.6 * total_probability_kernel * q**2
                ),
            ),
        ):
            save_encounter_table(
                encounter_table_path(
                    directory,
                    state,
                    channel,
                    alpha,
                    q,
                    observable="transition_probability",
                ),
                state=state,
                channel=channel,
                observable="transition_probability",
                alpha=alpha,
                q=q,
                qc=qc,
                inclinations=inclinations,
                yp=yp,
                values=values,
                metadata={"completed_points": yp.size},
            )

    def save_angular_encounter_pair(self, directory, q=0.5):
        """Write tables whose non-polar omega rows are intentionally distinct."""
        state = (2, 1, 1)
        alpha = DEFAULT_ALPHA_REFS[state]
        qc = 0.01
        inclinations = np.array([0.0, np.pi / 2.0, np.pi])
        pericenters = np.arange(4) * np.pi / 2.0
        yp = np.array([0.1, 1.0, 30.0])
        evaluated = np.ones(
            (inclinations.size, pericenters.size), dtype=bool
        )
        evaluated[[0, -1], 1:] = False
        denominator = qc * q**2 * alpha**2

        b2b = np.empty(
            (inclinations.size, pericenters.size, yp.size), dtype=float
        )
        b2f = np.empty_like(b2b)
        for i_inclination in range(inclinations.size):
            for i_pericenter in range(pericenters.size):
                omega_factor = (
                    1.0 if i_inclination in (0, 2) else 1.0 + i_pericenter
                )
                b2b[i_inclination, i_pericenter] = (
                    denominator * omega_factor
                )
                b2f[i_inclination, i_pericenter] = -3.0 * denominator

        for channel, values in (("b2b", b2b), ("b2f", b2f)):
            save_encounter_table(
                encounter_table_path(directory, state, channel, alpha, q),
                state=state,
                channel=channel,
                observable="energy",
                alpha=alpha,
                q=q,
                qc=qc,
                inclinations=inclinations,
                pericenters=pericenters,
                pericenter_evaluated_mask=evaluated,
                yp=yp,
                values=values,
                metadata={"completed_points": yp.size},
            )
        for channel, values in (
            ("b2b", np.full_like(b2b, 0.02 * q**2)),
            ("b2f", np.full_like(b2f, 0.03 * q**2)),
        ):
            save_encounter_table(
                encounter_table_path(
                    directory,
                    state,
                    channel,
                    alpha,
                    q,
                    observable="transition_probability",
                ),
                state=state,
                channel=channel,
                observable="transition_probability",
                alpha=alpha,
                q=q,
                qc=qc,
                inclinations=inclinations,
                pericenters=pericenters,
                pericenter_evaluated_mask=evaluated,
                yp=yp,
                values=values,
                metadata={"completed_points": yp.size},
            )

    def test_enhancement_table_round_trip_and_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            path_1 = self.save_enhancement(directory, q=1.0)
            self.save_enhancement(directory, q=0.1)
            table = load_enhancement_table(path_1)
            discovered = discover_enhancement_tables(directory, (2, 1, 1))
            discovered_q = [load_enhancement_table(path).q for path in discovered]

        self.assertEqual(table.state, (2, 1, 1))
        self.assertEqual(table.trusted_yp_min, 0.1)
        self.assertEqual(table.trusted_yp_max, 30.0)
        self.assertEqual(discovered_q, [0.1, 1.0])
        np.testing.assert_array_equal(table.K[:, [0, -1]], 0.0)

    def test_generator_normalizes_signed_kernel_and_adds_asymptotes(self):
        with tempfile.TemporaryDirectory() as directory:
            self.save_encounter_pair(directory)
            output = generate_enhancement_table(
                (2, 1, 1), 0.5, results_dir=directory, num_yp=5
            )
            table = load_enhancement_table(output)

        np.testing.assert_allclose(table.K[:, 2:-2], -2.0)
        outside = (table.yp < table.trusted_yp_min) | (table.yp > table.trusted_yp_max)
        np.testing.assert_array_equal(table.K[:, outside], 0.0)
        np.testing.assert_array_equal(
            table.wmax_sq_enhancement[:, outside], 1.0
        )
        self.assertTrue(np.all(table.wmax_sq_enhancement[:, 2:-2] > 1.0))
        self.assertEqual(table.yp[-1], 1e4)
        self.assertEqual(
            table.metadata["kernel_formula"],
            "K=((dE_b2b+dE_b2f)/M1)/(qc_ref*q^2*alpha_ref^2)",
        )
        self.assertEqual(
            table.metadata["energy_sign_convention"],
            "signed dE/M1; orbital energy loss is negative; no sign flip",
        )
        self.assertEqual(
            table.metadata["runtime_enhancement_formula"],
            "wmax_sq_enhancement=max(1,1-qc/(nGW*sqrt(1+q))"
            "*alpha^-5*yp^(7/2)*K)",
        )
        self.assertEqual(table.metadata["runtime_yp_formula"], "yp=alpha^2*(1+q)*rho_p_total_mass")

    def test_generator_can_optionally_bake_probability_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            self.save_encounter_pair(
                directory, q=0.5, total_probability_kernel=1.0
            )
            output = generate_enhancement_table(
                (2, 1, 1),
                0.5,
                results_dir=directory,
                num_yp=5,
                probability_threshold=0.1,
                mask_high_probability=True,
            )
            table = load_enhancement_table(output)

        np.testing.assert_allclose(table.P_kernel[:, 2:-2], 1.0)
        np.testing.assert_array_equal(table.K, 0.0)
        self.assertTrue(table.metadata["high_probability_mask_baked_in"])

    def test_cache_requires_the_requested_grid_mask_and_reference_array(self):
        with tempfile.TemporaryDirectory() as directory:
            self.save_encounter_pair(directory, q=0.5, total_probability_kernel=1.)
            settings = dict(results_dir=directory, num_yp=27, probability_threshold=.1,
                            mask_high_probability=True)
            path = generate_enhancement_table((2, 1, 1), .5, **settings)
            self.assertEqual(path, generate_enhancement_table((2, 1, 1), .5, **settings))
            for change in (dict(num_yp=45), dict(probability_threshold=.03),
                           dict(save_reference_enhancement=False)):
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "overwrite"):
                    generate_enhancement_table((2, 1, 1), .5, **(settings | change))
            generate_enhancement_table((2, 1, 1), .5, results_dir=directory, overwrite=True,
                                       num_yp=45, save_reference_enhancement=False)
            table = load_enhancement_table(path)
            self.assertEqual(table.yp[2:-2].size, 45)
            self.assertIsNone(table.wmax_sq_enhancement)

    def test_kernel_preserves_energy_sign_and_masks_invalid_small_yp(self):
        q = 0.5
        alpha = 0.05
        qc = 0.01
        denominator = qc * q**2 * alpha**2
        np.testing.assert_allclose(
            cloud_energy_kernel(
                np.array([-2.0 * denominator, 3.0 * denominator]),
                q=q,
                alpha_ref=alpha,
                qc_ref=qc,
            ),
            [-2.0, 3.0],
        )
        yp, kernel = tabulate_kernel(
            [lambda values: np.full_like(values, -2.0 * denominator)],
            q=q,
            alpha_ref=alpha,
            qc_ref=qc,
            trusted_yp_bounds=(0.1, 30.0),
            valid_yp_bounds=np.array([[1.0, 30.0]]),
            num_yp=5,
        )
        inside_global = (yp >= 0.1) & (yp <= 30.0)
        invalid_small = inside_global & (yp < 1.0)
        valid = inside_global & (yp >= 1.0)
        np.testing.assert_array_equal(kernel[0, invalid_small], 0.0)
        np.testing.assert_allclose(kernel[0, valid], -2.0)

    def test_cloud_wbar_uses_total_mass_rho_and_exact_enhancement(self):
        q = 0.5
        alpha = 0.1
        qc = 0.01
        yp = 1.0
        rho_p_total = yp / (alpha**2 * (1.0 + q))
        yp_ref = np.array([0.0999999, 1.0, 30.00003])
        K_data = np.vstack([yp_ref, np.array([0.0, -2.0, 0.0])])
        vmax = 0.1
        wmax_gw = 0.02
        result = fast_rates.cloud_wbar_max_phys(
            vmax,
            wmax_gw,
            q,
            alpha,
            qc,
            rho_p_total,
            yp_ref,
            K_data,
            False,
            np.array([0.0]),
            0.1,
            inclination_index=0,
        )
        enhancement = (
            1.0
            - qc / (N_GW * np.sqrt(1.0 + q))
            * alpha**-5 * yp**3.5 * -2.0
        )
        self.assertAlmostEqual(
            result, wmax_gw / vmax * np.sqrt(enhancement), places=12
        )

    def test_asymptotic_and_floor_policies(self):
        yp_ref = np.array([0.0999999, 1.0, 30.00003])
        inclinations = np.array([0.0])
        base_args = (0.1, 0.02, 0.5, 0.1, 0.01)
        outside_rho = 0.01 / (0.1**2 * 1.5)
        dissipative = np.vstack([yp_ref, np.array([0.0, -2.0, 0.0])])
        outside = fast_rates.cloud_wbar_max_phys(
            *base_args, outside_rho, yp_ref, dissipative, False, inclinations, 0.1, 0
        )
        self.assertAlmostEqual(outside, 0.2)

        inside_rho = 1.0 / (0.1**2 * 1.5)
        injecting = np.vstack([yp_ref, np.array([0.0, 2.0, 0.0])])
        legacy = fast_rates.cloud_wbar_max_phys(
            *base_args, inside_rho, yp_ref, injecting, False, inclinations, 0.1, 0
        )
        physical = fast_rates.cloud_wbar_max_phys(
            *base_args,
            inside_rho,
            yp_ref,
            injecting,
            False,
            inclinations,
            0.1,
            0,
            False,
        )
        self.assertAlmostEqual(legacy, 0.2)
        self.assertEqual(physical, 0.0)

    def test_probability_kernel_can_be_applied_or_ignored_at_runtime(self):
        q = 0.5
        alpha = 0.1
        yp = 1.0
        yp_ref = np.array([0.1, 1.0, 30.0])
        energy_kernel = np.array([0.0, -2.0, 0.0])
        # P_total = q^2 K_P = 0.25 * 0.8 = 0.2 at yp=1.
        probability_kernel = np.array([0.0, 0.8, 0.0])
        payload = np.vstack([yp_ref, energy_kernel, probability_kernel])
        args = (
            0.1,
            0.02,
            q,
            alpha,
            0.01,
            yp / (alpha**2 * (1.0 + q)),
            yp_ref,
            payload,
            False,
            np.array([0.0]),
            0.05,
        )

        without_cut = fast_rates.cloud_wbar_max_phys(
            *args, inclination_index=0, require_p_low=False
        )
        with_cut = fast_rates.cloud_wbar_max_phys(
            *args,
            inclination_index=0,
            require_p_low=True,
            probability_threshold=0.1,
        )

        self.assertGreater(without_cut, 0.02 / 0.1)
        self.assertAlmostEqual(with_cut, 0.02 / 0.1)

    def test_parametric_cross_section_curve_does_not_invert(self):
        yp_cloud = np.array([0.1, 1.0, 10.0])
        enhancement = np.array([[1.0, 128.0, 1.0]])
        yp_gw, rp_ratio = pericenter_cross_section_enhancement_curve(
            yp_cloud, enhancement
        )
        np.testing.assert_allclose(rp_ratio, [[1.0, 4.0, 1.0]])
        np.testing.assert_allclose(yp_gw, [[0.1, 0.25, 10.0]])
        np.testing.assert_allclose(yp_gw * rp_ratio, yp_cloud[np.newaxis, :])

    def test_nearest_response_keeps_first_tie_and_clamps_to_grid(self):
        grid = np.array([0.25, 0.50, 1.0])
        for q, expected in ((0.1, 0), (0.5, 1), (0.75, 1), (0.8, 2), (1.1, 2)):
            self.assertEqual(fast_rates._nearest_response_index(q, grid), expected)
        with self.assertRaisesRegex(ValueError, "grid is empty"):
            fast_rates._nearest_response_index(0.5, np.empty(0))

    def test_load_cloud_data_returns_sorted_K_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            self.save_enhancement(directory, q=1.0)
            self.save_enhancement(directory, q=0.1)
            q_grid, data, inclinations, alpha_ref = fast_rates.load_cloud_data(
                results_dir=directory, required_q_values=(0.1, 1.0)
            )

        np.testing.assert_array_equal(q_grid, [0.1, 1.0])
        self.assertEqual(data[0].shape, (3, 5))
        np.testing.assert_array_equal(data[0][1:, [0, -1]], 0.0)
        np.testing.assert_array_equal(inclinations, [0.0, np.pi])
        self.assertEqual(alpha_ref, 0.1)

    def test_load_cloud_data_can_ignore_stale_q_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            self.save_enhancement(directory, q=0.3)
            self.save_enhancement(directory, q=1.0)
            self.save_enhancement(directory, q=2.0)
            q_grid, _, _, _ = fast_rates.load_cloud_data(
                results_dir=directory,
                required_q_values=(0.3, 1.0),
                selected_q_values=(0.3, 1.0),
            )

        np.testing.assert_array_equal(q_grid, [0.3, 1.0])

    def test_load_cloud_data_default_requires_regular_wave_library(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(fast_rates, "PROJECT_ROOT", Path(directory)):
            original = Path(directory) / "data/input/responses"
            current = Path(directory) / fast_rates.RESPONSE_LIBRARY
            self.save_enhancement(original, q=0.5)
            with patch.object(fast_rates, "INPUT_DIR", original.parent):
                with self.assertRaisesRegex(FileNotFoundError, "responses_coulomb_v2"):
                    fast_rates.prepare_cloud_choice_tab_data(required_q_values=(0.5,))
            self.save_enhancement(current, q=0.5)
            with self.assertRaisesRegex(ValueError, "continuum_version"):
                fast_rates.load_cloud_data(required_q_values=(0.5,))
            self.save_enhancement(current, q=0.5, continuum_version=fast_rates.CONTINUUM_VERSION)
            q_grid, _, _, _ = fast_rates.load_cloud_data(required_q_values=(0.5,))
            np.testing.assert_array_equal(q_grid, [0.5])

    def test_omega_axis_survives_enhancement_generation_and_rate_loading(self):
        """Never average omega: flatten its rows only at the MC input boundary."""
        with tempfile.TemporaryDirectory() as directory:
            self.save_angular_encounter_pair(directory)
            output = generate_enhancement_table(
                (2, 1, 1),
                0.5,
                results_dir=directory,
                num_yp=5,
            )
            table = load_enhancement_table(output)
            q_grid, data, inclinations, alpha_ref = fast_rates.load_cloud_data(
                cloud_state=(2, 1, 1),
                results_dir=directory,
                required_q_values=(0.5,),
            )

        self.assertEqual(table.K.shape, (3, 4, 9))
        np.testing.assert_array_equal(
            table.pericenters, np.arange(4) * np.pi / 2.0
        )
        # The four equatorial omega kernels remain four different curves.
        self.assertEqual(np.unique(table.K[1, :, 2]).size, 4)
        np.testing.assert_array_equal(q_grid, [0.5])
        self.assertEqual(data[0].shape, (1 + 2 * 3 * 4, 9))
        np.testing.assert_allclose(table.P_kernel[..., 2:-2], 0.05)
        np.testing.assert_array_equal(
            inclinations,
            np.repeat([0.0, np.pi / 2.0, np.pi], 4),
        )
        self.assertEqual(alpha_ref, DEFAULT_ALPHA_REFS[(2, 1, 1)])

    def test_malformed_sentinels_and_reference_parameters_are_rejected(self):
        """Reject archives that violate asymptotic or reference invariants."""
        with tempfile.TemporaryDirectory() as directory:
            path = self.save_enhancement(directory)
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: np.asarray(archive[key]) for key in archive.files}
            bad_K = arrays["K"].copy()
            bad_K[0, 0] = 1e-3
            arrays["K"] = bad_K
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "endpoint sentinels"):
                load_enhancement_table(path)

            for field, invalid in (("q", -1.0), ("alpha_ref", np.nan), ("qc_ref", 0.0)):
                path = self.save_enhancement(directory)
                with np.load(path, allow_pickle=False) as archive:
                    arrays = {key: np.asarray(archive[key]) for key in archive.files}
                arrays[field] = np.asarray(invalid)
                np.savez_compressed(path, **arrays)
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    load_enhancement_table(path)

            inclinations = np.array([0.0, np.pi])
            yp = np.array([0.09, 0.1, 30.0, 30.01])
            bad_K = np.zeros((2, 4))
            bad_K[:, -1] = 1e-3
            with self.assertRaisesRegex(ValueError, "endpoint sentinels"):
                save_enhancement_table(
                    Path(directory) / "bad.npz",
                    state=(2, 1, 1),
                    q=1.0,
                    alpha_ref=0.1,
                    qc_ref=0.01,
                    inclinations=inclinations,
                    yp=yp,
                    K=bad_K,
                    trusted_yp_bounds=(0.1, 30.0),
                )

if __name__ == "__main__":
    unittest.main()
