from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compute_transfer import (  # noqa: E402
    build_parser,
    compute_combined_transfer,
    compute_transfer,
    config_from_args,
    output_path,
    parse_observable,
    parse_state,
)
from data_io import (  # noqa: E402
    load_encounter_bundle,
    load_encounter_table,
    save_encounter_bundle,
)


class ComputeTransferTests(unittest.TestCase):
    def test_example_preset_matches_combined_cluster_numerics(self):
        """Keep the laptop example's numerical cutoffs aligned with production."""
        import re
        import json
        from compute_transfer import PRODUCTION_TRANSFER_NUMERICS
        root = Path(__file__).resolve().parents[1]
        launcher = (root / 'cluster/launch_capture_transfers.slurm').read_text()
        for name, value in PRODUCTION_TRANSFER_NUMERICS.items():
            match = re.search(r'--' + name.replace('_', '-') + r'\s+([\d.e+-]+)', launcher)
            self.assertIsNotNone(match, name)
            self.assertEqual(float(match.group(1)), value)
        notebook = json.loads((root / 'examples/01_encounter_kernels.ipynb').read_text())
        source = ''.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
        self.assertIn('PRODUCTION_TRANSFER_NUMERICS.items()', source)

    @staticmethod
    def zero_gw(_yp, _alpha, _q):
        """Provide the zero gw helper.

        Parameters:
            _yp (Any):  yp used by this routine.
            _alpha (float):  alpha used by this routine.
            _q (float):  q used by this routine.

        Returns:
            Any: Result produced by ``zero_gw``.
        """
        return 0.0

    def make_config(self, directory: str, *extra: str):
        """Provide the make config helper.

        Parameters:
            directory (str): Directory used by this routine.
            *extra (str): Extra used by this routine.

        Returns:
            Any: Result produced by ``make_config``.
        """
        parser = build_parser()
        args = parser.parse_args(
            [
                "--state",
                "211",
                "--observable",
                "dE",
                "--channel",
                "b2b",
                "--alpha",
                "0.1",
                "--q",
                "0.5",
                "--results-dir",
                directory,
                "--inclinations",
                "0",
                "1.5707963267948966",
                "--n-yps",
                "3",
                "--yp-min",
                "0.1",
                "--yp-max",
                "10",
                "--nmax-initial",
                "3",
                "--max-n-limit",
                "3",
                *extra,
            ]
        )
        return config_from_args(args)

    def test_argument_aliases_are_normalized(self):
        """Check that argument aliases are normalized behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        self.assertEqual(parse_state("2,1,1"), (2, 1, 1))
        self.assertEqual(parse_observable("dE"), "energy")
        self.assertEqual(parse_observable("dLz"), "angular_momentum")
        self.assertEqual(parse_observable("dP"), "transition_probability")
        self.assertEqual(
            parse_observable("probability"), "transition_probability"
        )
        self.assertEqual(parse_observable("combined"), "all")

    def test_combined_mode_records_high_probability_without_stopping(self):
        """High transition probability is saved but does not stop the scan."""
        with tempfile.TemporaryDirectory() as directory:
            parser = build_parser()
            args = parser.parse_args(
                [
                    "--state", "211",
                    "--observable", "all",
                    "--channel", "both",
                    "--alpha", "0.05",
                    "--q", "0.01",
                    "--results-dir", directory,
                    "--inclinations", "0", "1.5707963267948966", "3.141592653589793",
                    "--pericenters", "0", "1.5707963267948966",
                    "--n-yps", "4",
                    "--yp-min", "0.1",
                    "--yp-max", "10",
                    "--probability-threshold", "0.1",
                ]
            )
            config = config_from_args(args)
            calls = {"b2b": 0, "b2f": 0}

            def b2b_kernel(*, yp, **_kwargs):
                calls["b2b"] += 1
                probability = 0.2 if yp < 1.0 else 0.01
                return probability, -2.0 * probability, 3.0 * probability

            def b2f_kernel(*, yp, **_kwargs):
                calls["b2f"] += 1
                probability = 0.01
                return probability, probability, -probability

            path = compute_combined_transfer(
                config,
                b2b_kernel=b2b_kernel,
                b2f_kernel=b2f_kernel,
                gw_loss=lambda *_args: -1.0e-12,
            )
            bundle = load_encounter_bundle(path)

        self.assertEqual(calls, {"b2b": 16, "b2f": 16})
        self.assertEqual(bundle.state, (2, 1, 1))
        self.assertEqual(bundle.q, 0.01)
        self.assertEqual(bundle.probability_b2b.shape, (3, 2, 4))
        np.testing.assert_array_equal(
            bundle.pericenter_evaluated_mask,
            [[True, False], [True, True], [True, False]],
        )
        # Both P_total > 0.1 samples remain finite and valid for the encounter
        # archive. The optional probability cut is applied only by fast_rates.
        np.testing.assert_array_equal(bundle.computed_mask[:, :, 2], True)
        np.testing.assert_array_equal(bundle.perturbative_valid_mask[:, :, 2], True)
        np.testing.assert_array_equal(bundle.computed_mask[:, :, 3], True)
        np.testing.assert_array_equal(bundle.perturbative_valid_mask[:, :, 3], True)
        self.assertTrue(np.isfinite(bundle.probability_b2b[:, :, 3]).all())
        self.assertTrue(np.isnan(bundle.cutoff_yp).all())
        self.assertFalse(bundle.metadata["probability_termination_enabled"])
        # Omega is redundant at the two poles and is copied from omega=0.
        np.testing.assert_allclose(
            bundle.energy_b2b[[0, 2], 0],
            bundle.energy_b2b[[0, 2], 1],
            equal_nan=True,
        )

    def test_combined_energy_boundary_applies_only_below_yp_one(self):
        with tempfile.TemporaryDirectory() as directory:
            parser = build_parser()
            config = config_from_args(
                parser.parse_args(
                    [
                        "--state", "211",
                        "--observable", "all",
                        "--channel", "both",
                        "--alpha", "0.05",
                        "--q", "0.01",
                        "--results-dir", directory,
                        "--inclinations", "0",
                        "--n-yps", "4",
                        "--yp-min", "0.1",
                        "--yp-max", "10",
                    ]
                )
            )
            calls = []

            def b2b_kernel(*, yp, **_kwargs):
                calls.append(yp)
                return 0.01, -0.5, 0.0

            path = compute_combined_transfer(
                config,
                b2b_kernel=b2b_kernel,
                b2f_kernel=lambda **_kwargs: (0.01, 0.0, 0.0),
                gw_loss=lambda *_args: -1.0,
            )
            bundle = load_encounter_bundle(path)

        # |dE_cloud|=0.5 < |dE_GW|=1 at every point, but the first two yp
        # values exceed one. The energy boundary therefore occurs at index 2.
        self.assertEqual(len(calls), 3)
        self.assertGreater(bundle.yp[1], 1.0)
        self.assertLess(bundle.yp[2], 1.0)
        self.assertTrue(bundle.perturbative_valid_mask[0, 0, 1])
        self.assertFalse(bundle.perturbative_valid_mask[0, 0, 2])
        self.assertFalse(bundle.computed_mask[0, 0, 3])
        self.assertEqual(bundle.cutoff_yp[0, 0], bundle.yp[2])

    def test_resume_retrofits_energy_boundary_without_recomputing(self):
        with tempfile.TemporaryDirectory() as directory:
            parser = build_parser()
            config = config_from_args(
                parser.parse_args(
                    [
                        "--state", "211",
                        "--observable", "all",
                        "--channel", "both",
                        "--alpha", "0.05",
                        "--q", "0.01",
                        "--results-dir", directory,
                        "--inclinations", "0",
                        "--n-yps", "4",
                        "--yp-min", "0.1",
                        "--yp-max", "10",
                    ]
                )
            )
            path = compute_combined_transfer(
                config,
                b2b_kernel=lambda **_kwargs: (0.01, -0.5, 0.0),
                b2f_kernel=lambda **_kwargs: (0.01, 0.0, 0.0),
                gw_loss=lambda *_args: -0.25,
            )

            def forbidden_kernel(**_kwargs):
                raise AssertionError("a complete checkpoint must not recompute")

            compute_combined_transfer(
                config,
                b2b_kernel=forbidden_kernel,
                b2f_kernel=forbidden_kernel,
                gw_loss=lambda *_args: -1.0,
            )
            bundle = load_encounter_bundle(path)

        self.assertEqual(bundle.cutoff_yp[0, 0], bundle.yp[2])
        self.assertTrue(bundle.computed_mask[0, 0, 2])
        self.assertFalse(bundle.perturbative_valid_mask[0, 0, 2])
        self.assertFalse(bundle.computed_mask[0, 0, 3])
        self.assertTrue(np.isnan(bundle.energy_b2b[0, 0, 3]))

    def test_resume_infers_progress_when_completed_metadata_is_stale(self):
        with tempfile.TemporaryDirectory() as directory:
            parser = build_parser()
            config = config_from_args(
                parser.parse_args(
                    [
                        "--state", "211",
                        "--observable", "all",
                        "--channel", "both",
                        "--alpha", "0.05",
                        "--q", "0.01",
                        "--results-dir", directory,
                        "--inclinations", "0",
                        "--n-yps", "4",
                        "--yp-min", "0.1",
                        "--yp-max", "10",
                    ]
                )
            )
            path = compute_combined_transfer(
                config,
                b2b_kernel=lambda **_kwargs: (0.01, -2.0, 0.0),
                b2f_kernel=lambda **_kwargs: (0.01, 0.0, 0.0),
                gw_loss=lambda *_args: -0.25,
            )
            stale = load_encounter_bundle(path)
            arrays = {
                name: np.array(getattr(stale, name), copy=True)
                for name in (
                    "probability_b2b",
                    "energy_b2b",
                    "angular_momentum_b2b",
                    "probability_b2f",
                    "energy_b2f",
                    "angular_momentum_b2f",
                )
            }
            computed = np.array(stale.computed_mask, copy=True)
            valid = np.array(stale.perturbative_valid_mask, copy=True)
            for array in arrays.values():
                array[..., -1] = np.nan
            computed[..., -1] = False
            valid[..., -1] = False
            save_encounter_bundle(
                path,
                state=stale.state,
                alpha=stale.alpha,
                q=stale.q,
                qc=stale.qc,
                inclinations=stale.inclinations,
                pericenters=stale.pericenters,
                yp=stale.yp,
                probability_b2b=arrays["probability_b2b"],
                energy_b2b=arrays["energy_b2b"],
                angular_momentum_b2b=arrays["angular_momentum_b2b"],
                probability_b2f=arrays["probability_b2f"],
                energy_b2f=arrays["energy_b2f"],
                angular_momentum_b2f=arrays["angular_momentum_b2f"],
                pericenter_evaluated_mask=stale.pericenter_evaluated_mask,
                computed_mask=computed,
                perturbative_valid_mask=valid,
                cutoff_yp=stale.cutoff_yp,
                ascending=stale.ascending,
                metadata={**stale.metadata, "completed_points": 4},
            )
            calls = {"b2b": 0, "b2f": 0}

            def resumed_b2b(**_kwargs):
                calls["b2b"] += 1
                return 0.01, -2.0, 0.0

            def resumed_b2f(**_kwargs):
                calls["b2f"] += 1
                return 0.01, 0.0, 0.0

            compute_combined_transfer(
                config,
                b2b_kernel=resumed_b2b,
                b2f_kernel=resumed_b2f,
                gw_loss=lambda *_args: -0.25,
            )
            repaired = load_encounter_bundle(path)

        self.assertEqual(calls, {"b2b": 1, "b2f": 1})
        self.assertTrue(repaired.is_complete)
        self.assertEqual(repaired.metadata["completed_points"], 4)

    def test_combined_mode_argument_pair_and_threshold_are_validated(self):
        parser = build_parser()
        base = ["--state", "211", "--alpha", "0.05", "--q", "1"]
        with self.assertRaisesRegex(ValueError, "requires --channel both"):
            config_from_args(
                parser.parse_args(
                    [*base, "--observable", "all", "--channel", "b2b"]
                )
            )
        with self.assertRaisesRegex(ValueError, "must not exceed 1"):
            config_from_args(
                parser.parse_args(
                    [
                        *base,
                        "--observable", "all",
                        "--channel", "both",
                        "--probability-threshold", "1.01",
                    ]
                )
            )

    def test_probability_computes_all_yps_without_gw_termination(self):
        """Probability must retain every requested point, even below yp=1."""
        with tempfile.TemporaryDirectory() as directory:
            parser = build_parser()
            args = parser.parse_args(
                [
                    "--state", "211",
                    "--observable", "dP",
                    "--channel", "b2b",
                    "--alpha", "0.05",
                    "--q", "1",
                    "--results-dir", directory,
                    "--inclinations", "0",
                    "--n-yps", "5",
                    "--yp-min", "0.1",
                    "--yp-max", "10",
                    "--nmax-initial", "3",
                    "--max-n-limit", "3",
                ]
            )
            config = config_from_args(args)
            calls = []

            def probability_kernel(**kwargs):
                calls.append(kwargs)
                self.assertNotIn("qc", kwargs)
                return 1.0e-30

            def forbidden_gw_loss(*_args):
                raise AssertionError("probability must not evaluate a GW loss")

            path = compute_transfer(
                config,
                kernel=probability_kernel,
                gw_loss=forbidden_gw_loss,
            )
            table = load_encounter_table(path)

        self.assertEqual(len(calls), 5)
        self.assertEqual(table.observable, "transition_probability")
        self.assertIn("_dPs_", path.name)
        np.testing.assert_allclose(table.values, 1.0e-30)
        self.assertFalse(table.metadata["gw_termination_enabled"])
        self.assertNotIn("gw_termination_fraction", table.metadata)
        self.assertEqual(
            table.metadata["qc_role"],
            "stored_for_schema_compatibility_not_used",
        )
        self.assertTrue(
            all(
                value is None
                for value in table.metadata["termination_yp_by_inclination"]
            )
        )

    def test_smoke_test_uses_separate_small_grid(self):
        """Check that smoke test uses separate small grid behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        parser = build_parser()
        args = parser.parse_args(
            [
                "--state",
                "322",
                "--observable",
                "energy",
                "--channel",
                "b2f",
                "--alpha",
                "0.2",
                "--q",
                "1",
                "--smoke-test",
            ]
        )
        config = config_from_args(args)
        self.assertEqual(config.n_yps, 1)
        np.testing.assert_array_equal(config.inclinations, [0.0])
        self.assertEqual(config.max_rho_pts, 50)
        self.assertEqual(config.results_dir.name, "smoke")

    def test_322_uses_larger_default_yp_max(self):
        """Check that 322 uses larger default yp max behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        parser = build_parser()

        def resolved_max(channel, *extra):
            """Provide the resolved max helper.

            Parameters:
                channel (Any): Channel used by this routine.
                *extra (Any): Extra used by this routine.

            Returns:
                Any: Result produced by ``resolved_max``.
            """
            args = parser.parse_args(
                [
                    "--state",
                    "322",
                    "--observable",
                    "dE",
                    "--channel",
                    channel,
                    "--alpha",
                    "0.2",
                    "--q",
                    "1",
                    *extra,
                ]
            )
            return config_from_args(args).yp_max

        self.assertEqual(resolved_max("b2f"), 40.0)
        self.assertEqual(resolved_max("b2b"), 200.0)
        self.assertEqual(resolved_max("b2f", "--yp-max", "75"), 75.0)

    def test_computation_writes_valid_table(self):
        """Check that computation writes valid table behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_config(directory)

            def kernel(*, yp, incl, alpha, q, **_kwargs):
                """Provide the kernel helper.

                Parameters:
                    yp (Any): Yp used by this routine.
                    incl (float): Incl used by this routine.
                    alpha (float): Alpha used by this routine.
                    q (float): Q used by this routine.
                    **_kwargs (Any):  kwargs used by this routine.

                Returns:
                    Any: Result produced by ``kernel``.
                """
                return yp + incl + alpha + q

            path = compute_transfer(config, kernel=kernel, gw_loss=self.zero_gw)
            table = load_encounter_table(path)

        self.assertEqual(table.metadata["completed_points"], 3)
        expected = (
            table.yp[np.newaxis, :]
            + table.inclinations[:, np.newaxis]
            + config.alpha
            + config.q
        )
        np.testing.assert_allclose(table.values, expected)

    def test_progress_log_reports_yp_computation_time(self):
        """Check that progress log reports yp computation time behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_config(directory)
            output = StringIO()

            with redirect_stdout(output):
                compute_transfer(
                    config,
                    kernel=lambda **_kwargs: 1.0,
                    gw_loss=self.zero_gw,
                )

        self.assertRegex(
            output.getvalue(),
            r"\[1/3\] yp=10 yp_seconds=\d+\.\d{3} "
            r"skipped_inclinations=0 terminated_now=0 saved .*\.npz",
        )

    def test_pericenter_grid_adds_axis_and_symmetry_fills_pole(self):
        """Store omega explicitly while evaluating it only once at iota=0."""
        with tempfile.TemporaryDirectory() as directory:
            parser = build_parser()
            args = parser.parse_args(
                [
                    "--state", "211",
                    "--observable", "dE",
                    "--channel", "b2b",
                    "--alpha", "0.05",
                    "--q", "1",
                    "--results-dir", directory,
                    "--inclinations", "0", "1.5707963267948966",
                    "--pericenters", "0", "1", "2",
                    "--n-yps", "2",
                    "--yp-min", "0.1",
                    "--yp-max", "1",
                    "--nmax-initial", "3",
                    "--max-n-limit", "3",
                ]
            )
            config = config_from_args(args)
            calls = []

            def kernel(*, yp, incl, pericenter, **_kwargs):
                calls.append((yp, incl, pericenter))
                return yp + incl + pericenter

            path = compute_transfer(
                config, kernel=kernel, gw_loss=self.zero_gw
            )
            table = load_encounter_table(path)

        self.assertEqual(table.values.shape, (2, 3, 2))
        np.testing.assert_array_equal(table.pericenters, [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(
            table.pericenter_evaluated_mask,
            [[True, False, False], [True, True, True]],
        )
        # Per yp: one pole evaluation plus three non-pole omega evaluations.
        self.assertEqual(len(calls), 8)
        np.testing.assert_allclose(
            table.values[0],
            np.repeat(table.values[0, :1], 3, axis=0),
        )
        self.assertEqual(
            len(
                table.metadata[
                    "termination_yp_by_inclination_and_pericenter"
                ]
            ),
            2,
        )

    def test_pericenter_grid_resumes_after_interrupted_yp(self):
        """Resume only after the last atomically completed yp column."""
        with tempfile.TemporaryDirectory() as directory:
            parser = build_parser()
            args = parser.parse_args(
                [
                    "--state", "211",
                    "--observable", "dE",
                    "--channel", "b2b",
                    "--alpha", "0.05",
                    "--q", "1",
                    "--results-dir", directory,
                    "--inclinations", "0", "1.5707963267948966",
                    "--pericenters", "0.2", "1.2", "2.2",
                    "--n-yps", "3",
                    "--yp-min", "0.1",
                    "--yp-max", "1",
                    "--nmax-initial", "3",
                    "--max-n-limit", "3",
                ]
            )
            config = config_from_args(args)
            first_calls = []

            def interrupted_kernel(*, yp, incl, pericenter, **_kwargs):
                first_calls.append((yp, incl, pericenter))
                if len(first_calls) == 5:
                    raise RuntimeError("simulated interruption")
                return yp + incl + pericenter

            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                compute_transfer(
                    config,
                    kernel=interrupted_kernel,
                    gw_loss=self.zero_gw,
                )
            checkpoint = load_encounter_table(
                output_path(config), allow_incomplete=True
            )
            self.assertEqual(checkpoint.metadata["completed_points"], 1)

            resumed_calls = []

            def resumed_kernel(*, yp, incl, pericenter, **_kwargs):
                resumed_calls.append((yp, incl, pericenter))
                return yp + incl + pericenter

            path = compute_transfer(
                config, kernel=resumed_kernel, gw_loss=self.zero_gw
            )
            table = load_encounter_table(path)

        # Two remaining yp columns, each with 1 pole + 3 non-pole evaluations.
        self.assertEqual(len(resumed_calls), 8)
        self.assertEqual(table.metadata["completed_points"], 3)
        np.testing.assert_array_equal(table.pericenters, [0.2, 1.2, 2.2])

    def test_gw_cutoff_is_per_inclination_and_only_below_one(self):
        """Check that gw cutoff is per inclination and only below one behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_config(directory, "--n-yps", "5")
            calls = [0, 0]

            def kernel(*, incl, **_kwargs):
                """Provide the kernel helper.

                Parameters:
                    incl (float): Incl used by this routine.
                    **_kwargs (Any):  kwargs used by this routine.

                Returns:
                    Any: Result produced by ``kernel``.
                """
                inclination_index = 0 if incl == 0.0 else 1
                calls[inclination_index] += 1
                return 0.5 if inclination_index == 0 else 2.0

            path = compute_transfer(
                config,
                kernel=kernel,
                gw_loss=lambda _yp, _alpha, _q: -10.0,
            )
            table = load_encounter_table(path)

        # The low result is retained through yp=1 and at the first point below
        # one; only subsequent, smaller radii are skipped and zero-filled.
        np.testing.assert_allclose(table.values[0], [0.5, 0.5, 0.5, 0.5, 0.0])
        np.testing.assert_allclose(table.values[1], 2.0)
        self.assertEqual(calls, [4, 5])
        self.assertAlmostEqual(
            table.metadata["termination_yp_by_inclination"][0], table.yp[3]
        )
        self.assertIsNone(table.metadata["termination_yp_by_inclination"][1])

    def test_resume_preserves_terminated_inclinations(self):
        """Check that resume preserves terminated inclinations behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_config(directory, "--n-yps", "5")

            def interrupted_kernel(*, yp, incl, **_kwargs):
                """Provide the interrupted kernel helper.

                Parameters:
                    yp (Any): Yp used by this routine.
                    incl (float): Incl used by this routine.
                    **_kwargs (Any):  kwargs used by this routine.

                Returns:
                    Any: Result produced by ``interrupted_kernel``.
                """
                if yp < 0.2 and incl > 0.0:
                    raise RuntimeError("simulated interruption after termination")
                return 0.5 if incl == 0.0 else 2.0

            with self.assertRaisesRegex(RuntimeError, "after termination"):
                compute_transfer(
                    config,
                    kernel=interrupted_kernel,
                    gw_loss=lambda _yp, _alpha, _q: -10.0,
                )

            resumed_calls = []

            def resumed_kernel(*, yp, incl, **_kwargs):
                """Provide the resumed kernel helper.

                Parameters:
                    yp (Any): Yp used by this routine.
                    incl (float): Incl used by this routine.
                    **_kwargs (Any):  kwargs used by this routine.

                Returns:
                    Any: Result produced by ``resumed_kernel``.
                """
                resumed_calls.append((yp, incl))
                return 2.0

            path = compute_transfer(
                config,
                kernel=resumed_kernel,
                gw_loss=lambda _yp, _alpha, _q: -10.0,
            )
            table = load_encounter_table(path)

        self.assertEqual(len(resumed_calls), 1)
        self.assertAlmostEqual(resumed_calls[0][0], 0.1)
        self.assertGreater(resumed_calls[0][1], 0.0)
        self.assertEqual(table.values[0, -1], 0.0)

    def test_interrupted_job_resumes_after_last_completed_yp(self):
        """Check that interrupted job resumes after last completed yp behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_config(directory)
            calls = 0

            def interrupted_kernel(*, yp, incl, **_kwargs):
                """Provide the interrupted kernel helper.

                Parameters:
                    yp (Any): Yp used by this routine.
                    incl (float): Incl used by this routine.
                    **_kwargs (Any):  kwargs used by this routine.

                Returns:
                    Any: Result produced by ``interrupted_kernel``.
                """
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise RuntimeError("simulated interruption")
                return yp + incl

            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                compute_transfer(
                    config, kernel=interrupted_kernel, gw_loss=self.zero_gw
                )

            partial = load_encounter_table(
                next(Path(directory).glob("*.npz")), allow_incomplete=True
            )
            self.assertEqual(partial.metadata["completed_points"], 1)

            resumed_calls = 0

            def resumed_kernel(*, yp, incl, **_kwargs):
                """Provide the resumed kernel helper.

                Parameters:
                    yp (Any): Yp used by this routine.
                    incl (float): Incl used by this routine.
                    **_kwargs (Any):  kwargs used by this routine.

                Returns:
                    Any: Result produced by ``resumed_kernel``.
                """
                nonlocal resumed_calls
                resumed_calls += 1
                return yp + incl

            path = compute_transfer(
                config, kernel=resumed_kernel, gw_loss=self.zero_gw
            )
            complete = load_encounter_table(path)

        self.assertEqual(resumed_calls, 4)
        self.assertEqual(complete.metadata["completed_points"], 3)

    def test_complete_table_is_skipped(self):
        """Check that complete table is skipped behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_config(directory)
            compute_transfer(
                config, kernel=lambda **_kwargs: 1.0, gw_loss=self.zero_gw
            )

            def should_not_run(**_kwargs):
                """Provide the should not run helper.

                Parameters:
                    **_kwargs (Any):  kwargs used by this routine.

                Returns:
                    Any: Result produced by ``should_not_run``.
                """
                raise AssertionError("complete output should be skipped")

            compute_transfer(config, kernel=should_not_run, gw_loss=self.zero_gw)

    def test_changed_numerical_settings_reject_existing_checkpoint(self):
        """Check that changed numerical settings reject existing checkpoint behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        with tempfile.TemporaryDirectory() as directory:
            config = self.make_config(directory)
            compute_transfer(
                config, kernel=lambda **_kwargs: 1.0, gw_loss=self.zero_gw
            )
            changed = config.__class__(
                **{**config.__dict__, "threshold": config.threshold / 10.0}
            )

            with self.assertRaisesRegex(ValueError, "does not match"):
                compute_transfer(
                    changed, kernel=lambda **_kwargs: 2.0, gw_loss=self.zero_gw
                )


if __name__ == "__main__":
    unittest.main()
