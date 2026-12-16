from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from data_io import (
    CONTINUUM_VERSION,
    RESPONSE_COORDINATE_FORMULA,
    RESPONSE_COORDINATE_NAME,
    encounter_bundle_component,
    encounter_bundle_path,
    encounter_table_complete,
    encounter_table_path,
    load_encounter_bundle,
    load_encounter_component,
    load_encounter_table,
    load_s_table,
    response_library_fingerprint,
    save_encounter_bundle,
    save_encounter_table,
    save_s_table,
    s_table_path,
)
from generate_S import build_capture_response, capture_response_xi, generate_s_table
from encounter_analysis import _resolve_yp_window, read_and_interpolate_cloud


class DataIOTests(unittest.TestCase):
    def test_transfer_fingerprint_rejects_mixed_wave_revisions(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                response_library_fingerprint(directory)
            np.savez(Path(directory)/"322.npz", metadata_json=json.dumps(
                {"continuum_version": CONTINUUM_VERSION}))
            current = response_library_fingerprint(directory)
            np.savez(Path(directory)/"211.npz", metadata_json="{}")
            with self.assertRaisesRegex(ValueError, "211.npz"):
                response_library_fingerprint(directory)
            self.assertNotEqual(current, response_library_fingerprint(directory, historical=True))

    def encounter_bundle_payload(self):
        """Build a complete bundle with one perturbatively terminated track."""
        inclinations = np.array([0.0, np.pi / 2.0])
        pericenters = np.array([0.0, np.pi])
        yp = np.array([10.0, 1.0, 0.1])
        shape = (inclinations.size, pericenters.size, yp.size)
        computed = np.ones(shape, dtype=bool)
        valid = np.ones(shape, dtype=bool)
        cutoff = np.full(shape[:2], np.nan)

        # Retain the finite P>threshold crossing at yp=1 and intentionally do
        # not evaluate the smaller-pericenter sample.
        cutoff[1, 1] = 1.0
        valid[1, 1, 1:] = False
        computed[1, 1, 2] = False
        probability_b2b = np.full(shape, 0.01)
        probability_b2f = np.full(shape, 0.02)
        energy_b2b = np.full(shape, 1.0e-5)
        energy_b2f = np.full(shape, -2.0e-5)
        angular_momentum_b2b = np.full(shape, 3.0e-4)
        angular_momentum_b2f = np.full(shape, -4.0e-4)
        for array in (
            probability_b2b,
            probability_b2f,
            energy_b2b,
            energy_b2f,
            angular_momentum_b2b,
            angular_momentum_b2f,
        ):
            array[~computed] = np.nan
        probability_b2b[1, 1, 1] = 0.08
        probability_b2f[1, 1, 1] = 0.04
        return {
            "state": (2, 1, 1),
            "alpha": 0.05,
            "q": 0.1,
            "qc": 0.01,
            "inclinations": inclinations,
            "pericenters": pericenters,
            "yp": yp,
            "probability_b2b": probability_b2b,
            "energy_b2b": energy_b2b,
            "angular_momentum_b2b": angular_momentum_b2b,
            "probability_b2f": probability_b2f,
            "energy_b2f": energy_b2f,
            "angular_momentum_b2f": angular_momentum_b2f,
            "pericenter_evaluated_mask": np.array(
                [[True, False], [True, True]], dtype=bool
            ),
            "computed_mask": computed,
            "perturbative_valid_mask": valid,
            "cutoff_yp": cutoff,
            "metadata": {"probability_threshold": 0.1},
        }

    def test_encounter_bundle_round_trip_and_component_view(self):
        payload = self.encounter_bundle_payload()
        with tempfile.TemporaryDirectory() as directory:
            path = encounter_bundle_path(
                directory, payload["state"], payload["alpha"], payload["q"]
            )
            save_encounter_bundle(path, **payload)
            bundle = load_encounter_bundle(path)
            component = encounter_bundle_component(
                bundle, "b2b", "transition_probability"
            )

            self.assertFalse(path.with_suffix(".npz.tmp").exists())

        self.assertEqual(
            path.name,
            "211_encounter_bundle_alpha_0.05_q_0.1.npz",
        )
        self.assertTrue(bundle.is_complete)
        np.testing.assert_array_equal(
            bundle.pericenter_evaluated_mask,
            payload["pericenter_evaluated_mask"],
        )
        self.assertEqual(bundle.metadata["probability_threshold"], 0.1)
        self.assertTrue(np.isfinite(bundle.probability_b2b[1, 1, 1]))
        self.assertFalse(bundle.perturbative_valid_mask[1, 1, 1])
        self.assertTrue(np.isnan(component.values[1, 1, 1]))
        self.assertTrue(np.isnan(component.values[1, 1, 2]))
        self.assertEqual(component.observable, "transition_probability")

    def test_load_encounter_component_discovers_combined_bundle(self):
        payload = self.encounter_bundle_payload()
        with tempfile.TemporaryDirectory() as directory:
            path = encounter_bundle_path(
                directory, payload["state"], payload["alpha"], payload["q"]
            )
            save_encounter_bundle(path, **payload)
            component = load_encounter_component(
                directory,
                payload["state"],
                "b2f",
                payload["alpha"],
                payload["q"],
                observable="angular_momentum",
            )

        self.assertEqual(component.channel, "b2f")
        self.assertEqual(component.observable, "angular_momentum")
        self.assertEqual(component.values.shape, (2, 2, 3))
        self.assertTrue(np.isnan(component.values[1, 1, 1]))

    def test_energy_interpolators_read_combined_bundle_and_ignore_cutoff(self):
        payload = self.encounter_bundle_payload()
        # Put this fixture's cutoff at the final sample so every angular track
        # retains at least two valid points for linear interpolation.
        payload["cutoff_yp"][1, 1] = 0.1
        payload["computed_mask"][1, 1, 1:] = True
        payload["perturbative_valid_mask"][1, 1, 1] = True
        for name in (
            "probability_b2b",
            "probability_b2f",
            "energy_b2b",
            "energy_b2f",
            "angular_momentum_b2b",
            "angular_momentum_b2f",
        ):
            payload[name][1, 1, 2] = payload[name][1, 0, 2]
        payload["probability_b2b"][1, 1, 2] = 0.08
        payload["probability_b2f"][1, 1, 2] = 0.04
        with tempfile.TemporaryDirectory() as directory:
            save_encounter_bundle(
                encounter_bundle_path(
                    directory,
                    payload["state"],
                    payload["alpha"],
                    payload["q"],
                ),
                **payload,
            )
            interpolators = read_and_interpolate_cloud(
                payload["q"],
                payload["alpha"],
                cloud_state=payload["state"],
                yp_window=(0.1, 10.0),
                results_dir_name=directory,
            )

        self.assertEqual((len(interpolators), len(interpolators[0])), (2, 2))
        self.assertTrue(
            all(
                np.isfinite(interpolation(5.0))
                for row in interpolators
                for interpolation in row
            )
        )

    def test_incomplete_encounter_bundle_requires_opt_in(self):
        payload = self.encounter_bundle_payload()
        payload["computed_mask"][0, 0, 0] = False
        payload["perturbative_valid_mask"][0, 0, 0] = False
        for name in (
            "probability_b2b",
            "energy_b2b",
            "angular_momentum_b2b",
            "probability_b2f",
            "energy_b2f",
            "angular_momentum_b2f",
        ):
            payload[name][0, 0, 0] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.npz"
            save_encounter_bundle(path, **payload)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_encounter_bundle(path)
            partial = load_encounter_bundle(path, allow_incomplete=True)
        self.assertFalse(partial.is_complete)

    def test_encounter_bundle_rejects_nan_at_computed_sample(self):
        payload = self.encounter_bundle_payload()
        payload["energy_b2b"][0, 0, 0] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "NaN where computed_mask"):
                save_encounter_bundle(Path(directory) / "bad.npz", **payload)

    def test_encounter_bundle_rejects_valid_uncomputed_sample(self):
        payload = self.encounter_bundle_payload()
        payload["computed_mask"][0, 0, 0] = False
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "cannot be true"):
                save_encounter_bundle(Path(directory) / "bad.npz", **payload)

    def test_probability_table_path_and_round_trip(self):
        """Save and load transition probability through the encounter schema."""
        inclinations = np.array([0.0])
        yp = np.array([0.1, 1.0, 10.0])
        probability = np.array([[0.9, 0.2, 1.0e-4]])

        with tempfile.TemporaryDirectory() as directory:
            path = encounter_table_path(
                directory,
                (2, 1, 1),
                "b2f",
                0.05,
                1.0,
                observable="transition_probability",
            )
            save_encounter_table(
                path,
                state=(2, 1, 1),
                channel="b2f",
                observable="transition_probability",
                alpha=0.05,
                q=1.0,
                qc=0.01,
                inclinations=inclinations,
                yp=yp,
                values=probability,
                metadata={"completed_points": yp.size},
            )
            table = load_encounter_table(path)

        self.assertEqual(
            path.name,
            "211_b2f_flyby_dPs_alpha_0.05_q_1.npz",
        )
        self.assertEqual(table.observable, "transition_probability")
        np.testing.assert_array_equal(table.values, probability)

    def save_encounter_pair(self, directory, inclinations):
        """Save encounter pair.

        Parameters:
            directory (Any): Directory used by this routine.
            inclinations (float): Inclinations used by this routine.

        Returns:
            Any: Result produced by ``save_encounter_pair``.
        """
        yp = np.array([0.1, 1.0, 10.0])
        for channel, values in (
            ("b2b", np.zeros((len(inclinations), yp.size))),
            ("b2f", -np.ones((len(inclinations), yp.size))),
        ):
            path = encounter_table_path(
                directory, (2, 1, 1), channel, 0.1, 0.5
            )
            save_encounter_table(
                path,
                state=(2, 1, 1),
                channel=channel,
                observable="energy",
                alpha=0.1,
                q=0.5,
                qc=0.01,
                inclinations=inclinations,
                yp=yp,
                values=values,
                metadata={"completed_points": yp.size},
            )

    def test_encounter_table_round_trip_preserves_dynamic_inclinations(self):
        """Check that encounter table round trip preserves dynamic inclinations behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        inclinations = np.linspace(0.0, np.pi, 11)
        yp = np.geomspace(0.1, 20.0, 7)
        values = np.arange(inclinations.size * yp.size, dtype=float).reshape(
            inclinations.size, yp.size
        )

        with tempfile.TemporaryDirectory() as directory:
            path = encounter_table_path(
                directory, (3, 2, 2), "b2b", 0.1, 0.5
            )
            save_encounter_table(
                path,
                state=(3, 2, 2),
                channel="b2b",
                observable="energy",
                alpha=0.1,
                q=0.5,
                qc=0.01,
                inclinations=inclinations,
                yp=yp,
                values=values,
                metadata={"completed_points": yp.size},
            )
            table = load_encounter_table(path)

        self.assertEqual(table.state, (3, 2, 2))
        np.testing.assert_array_equal(table.inclinations, inclinations)
        np.testing.assert_array_equal(table.values, values)

    def test_encounter_table_round_trip_preserves_pericenter_axis(self):
        inclinations = np.array([0.0, np.pi / 2.0, np.pi])
        pericenters = np.arange(4) * np.pi / 2.0
        yp = np.geomspace(0.1, 20.0, 5)
        values = np.arange(
            inclinations.size * pericenters.size * yp.size, dtype=float
        ).reshape(inclinations.size, pericenters.size, yp.size)
        evaluated = np.ones((inclinations.size, pericenters.size), dtype=bool)
        evaluated[[0, -1], 1:] = False

        with tempfile.TemporaryDirectory() as directory:
            path = encounter_table_path(
                directory, (2, 1, 1), "b2b", 0.05, 1.0
            )
            save_encounter_table(
                path,
                state=(2, 1, 1),
                channel="b2b",
                observable="energy",
                alpha=0.05,
                q=1.0,
                qc=0.01,
                inclinations=inclinations,
                pericenters=pericenters,
                pericenter_evaluated_mask=evaluated,
                yp=yp,
                values=values,
                metadata={"completed_points": yp.size},
            )
            table = load_encounter_table(path)

        self.assertTrue(table.has_pericenter_grid)
        np.testing.assert_array_equal(table.pericenters, pericenters)
        np.testing.assert_array_equal(table.pericenter_evaluated_mask, evaluated)
        np.testing.assert_array_equal(table.values, values)

    def test_incomplete_encounter_table_is_rejected(self):
        """Check that incomplete encounter table is rejected behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = encounter_table_path(
                directory, (2, 1, 1), "b2f", 0.1, 1.0
            )
            save_encounter_table(
                path,
                state=(2, 1, 1),
                channel="b2f",
                observable="energy",
                alpha=0.1,
                q=1.0,
                qc=0.01,
                inclinations=[0.0, np.pi],
                yp=[0.1, 1.0, 10.0],
                values=np.zeros((2, 3)),
                metadata={"completed_points": 1},
            )
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_encounter_table(path)
            partial = load_encounter_table(path, allow_incomplete=True)

        self.assertEqual(partial.metadata["completed_points"], 1)

    def test_completion_check_requires_matching_inclinations(self):
        """Reject a complete checkpoint when its inclination grid is stale.

        Returns:
            None: Verifies point-count and inclination checks together.
        """
        inclinations = np.linspace(0.0, np.pi, 5)
        with tempfile.TemporaryDirectory() as directory:
            self.save_encounter_pair(directory, inclinations)
            path = encounter_table_path(
                directory, (2, 1, 1), "b2b", 0.1, 0.5
            )
            self.assertTrue(encounter_table_complete(path, 3, inclinations))
            self.assertFalse(
                encounter_table_complete(path, 3, np.linspace(0.0, np.pi, 7))
            )

    def test_capture_response_matches_historical_scaling(self):
        """Check that capture response matches historical scaling behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        velocity = np.array([1e-4, 2e-4])
        sigma_gw = np.array([2.0, 4.0])
        sigma_capture = np.array([[4.0, 12.0], [2.0, 8.0]])
        q = 0.1
        qc_ref = 0.01
        alpha_ref = 0.1
        xi, response = build_capture_response(
            velocity,
            sigma_capture,
            sigma_gw,
            q=q,
            qc_ref=qc_ref,
            alpha_ref=alpha_ref,
        )

        scale = qc_ref ** (2 / 7) / alpha_ref ** (10 / 7) / (1 + q) ** (1 / 7)
        expected_xi = velocity**2 / (2 * q * qc_ref * alpha_ref**2 * (1 + q))
        np.testing.assert_allclose(
            capture_response_xi(velocity, q=q, qc=qc_ref, alpha=alpha_ref),
            expected_xi,
        )
        np.testing.assert_allclose(xi, expected_xi)
        np.testing.assert_allclose(
            response, (sigma_capture / sigma_gw[np.newaxis, :]) / scale
        )

    def test_interpolator_reads_every_inclination_from_metadata(self):
        """Check that interpolator reads every inclination from metadata behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        inclinations = np.linspace(0.0, np.pi, 9)
        with tempfile.TemporaryDirectory() as directory:
            self.save_encounter_pair(directory, inclinations)
            interpolators = read_and_interpolate_cloud(
                0.5,
                0.1,
                cloud_state=(2, 1, 1),
                yp_window=(0.1, 10.0),
                results_dir_name=directory,
            )

        self.assertEqual(len(interpolators), len(inclinations))
        for interpolation in interpolators:
            self.assertAlmostEqual(float(interpolation(1.0)), -1.0)

    def test_default_interpolation_window_depends_on_cloud_state(self):
        """Check that default interpolation window depends on cloud state behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        self.assertEqual(_resolve_yp_window(None, (2, 1, 1)), (1e-2, 30.0))
        self.assertEqual(_resolve_yp_window(None, (3, 2, 2)), (1e-2, 50.0))
        self.assertEqual(_resolve_yp_window((0.1, 10.0), (2, 1, 1)), (0.1, 10.0))

    def test_s_table_round_trip(self):
        """Check that s table round trip behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        inclinations = np.array([0.0, np.pi / 3, np.pi / 2, 2 * np.pi / 3, np.pi])
        velocity = np.logspace(-8, -2, 6)
        chi = np.logspace(-6, 2, 6)
        response = np.ones((inclinations.size, velocity.size))

        with tempfile.TemporaryDirectory() as directory:
            path = s_table_path(directory, (2, 1, 1), 0.1)
            save_s_table(
                path,
                state=(2, 1, 1),
                q=0.1,
                alpha_ref=0.1,
                qc_ref=0.01,
                inclinations=inclinations,
                velocity=velocity,
                chi=chi,
                response=response,
                sigma_capture=response,
                sigma_gw=np.ones(velocity.size),
            )
            table = load_s_table(path)

        self.assertEqual(table.state, (2, 1, 1))
        np.testing.assert_array_equal(table.inclinations, inclinations)
        np.testing.assert_array_equal(table.response, response)

    def test_generate_s_table_uses_encounter_inclination_metadata(self):
        """Check that generate s table uses encounter inclination metadata behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        inclinations = np.linspace(0.0, np.pi, 7)
        with tempfile.TemporaryDirectory() as directory:
            self.save_encounter_pair(directory, inclinations)
            with (
                patch(
                    "generate_S.find_sigma_capture_over_rg2",
                    return_value=[2.0] * len(inclinations),
                ),
                patch("generate_S.sigma_GW_over_rg2", return_value=1.0),
            ):
                output = generate_s_table(
                    (2, 1, 1),
                    0.5,
                    results_dir=directory,
                    num_velocity=4,
                )
            table = load_s_table(output)

        self.assertEqual(output.name, "S_211_q_0.5.npz")
        np.testing.assert_array_equal(table.inclinations, inclinations)
        self.assertEqual(table.response.shape, (7, 4))
        self.assertEqual(table.metadata["response_coordinate"], RESPONSE_COORDINATE_NAME)
        self.assertEqual(table.metadata["xi_formula"], RESPONSE_COORDINATE_FORMULA)

    def test_generate_s_table_rejects_incompatible_existing_output(self):
        """Check that generate s table rejects incompatible existing output behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        inclinations = np.linspace(0.0, np.pi, 5)
        velocity = np.logspace(-8, -2, 6)
        response = np.ones((inclinations.size, velocity.size))
        with tempfile.TemporaryDirectory() as directory:
            self.save_encounter_pair(directory, inclinations)
            output = s_table_path(directory, (2, 1, 1), 0.5)
            save_s_table(
                output,
                state=(2, 1, 1),
                q=0.5,
                alpha_ref=0.2,
                qc_ref=0.01,
                inclinations=inclinations,
                velocity=velocity,
                chi=np.logspace(-6, 2, velocity.size),
                response=response,
                sigma_capture=response,
                sigma_gw=np.ones(velocity.size),
            )
            with self.assertRaisesRegex(ValueError, "use --overwrite"):
                generate_s_table((2, 1, 1), 0.5, results_dir=directory)



if __name__ == "__main__":
    unittest.main()
