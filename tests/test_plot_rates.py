"""Tests for standardized detection-run plotting utilities."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba


def test_intrinsic_histogram_preserves_rate_units_and_batch_weights(tmp_path):
    from types import SimpleNamespace
    from plot_rates import plot_intrinsic_rate_distributions
    estimate = SimpleNamespace(n_samples=4, n_batches=2,
        mean=SimpleNamespace(rate_merger=2.5e-9),
        stderr=SimpleNamespace(rate_merger=1e-9))
    catalog = dict(x=np.array([.25, .75, 1.25, 1.75]),
        valid=np.ones(4, dtype=bool), batch_id=np.array([0, 0, 1, 1]),
        merger_weight=1e-9*np.array([1., 2., 3., 4.]))
    fig, axes = plot_intrinsic_rate_distributions(
        {'GW': (estimate, catalog)}, [('x', np.array([0., 1., 2.]), False, 'x', 'rate')],
        tmp_path/'intrinsic.pdf', title='Rate check')
    np.testing.assert_allclose(axes[0, 0].patches[0].get_data().values, [.75, 1.75])
    assert (tmp_path/'intrinsic.pdf').is_file()
    plt.close(fig)


def test_prescription_panels_use_shared_bins_and_show_totals(tmp_path):
    from types import SimpleNamespace
    from sample_plots import plot_population_prescriptions

    def catalogs(*, cloud, p0):
        assert cloud
        estimate = SimpleNamespace(n_samples=4, n_batches=2,
            mean=SimpleNamespace(rate_merger=2e-9),
            stderr=SimpleNamespace(rate_merger=1e-9))
        return estimate, dict(
            valid=np.ones(4, dtype=bool), batch_id=np.array([0, 0, 1, 1]),
            merger_weight=1e-9*np.array([1., 1., 3., 3.]),
            Mtot=np.array([22., 40., 52., 150.]), q=np.array([.1, .2, .4, p0]),
            r_pc=p0*np.geomspace(.01, 1., 4), MSMBH=np.geomspace(1e5, 1e7, 4),
        )

    catalogs.parameters = dict(MBH_MIN=5., MBH_MAX=100., MSMBH_MIN=1e5, MSMBH_MAX=1e7)
    fig, axes = plot_population_prescriptions(
        catalogs, {"first": dict(p0=.5), "second": dict(p0=.9)},
        tmp_path / "prescriptions.pdf", cloud=True, layout="segregation", title="Rate check",
    )
    for ax in axes.flat:
        first, second = (artist.get_data() for artist in ax.patches)
        np.testing.assert_array_equal(first.edges, second.edges)
        assert len(ax.collections) == 2
    assert [label.get_text() for label in fig.legends[0].texts] == ["first", "second"]
    assert sum("Gpc" in item.get_text() for item in fig.texts) == 2
    plt.close(fig)


from plot_rates import (
    _distribution_values,
    _poisson_rate_limits,
    _pi_fraction_label,
    extract_lvk_detection_rates,
    load_detection_run_f_scan_cases,
    load_lvk_detection_rates,
    plot_detection_rate_comparison,
    plot_detection_rate_f_scan,
    plot_lvk_exclusion_plane,
    plot_lvk_exclusion_plane_summary,
    plot_quantity_distribution,
    plot_rate_grid_panels,
    plot_sample_distributions,
)


class PlotRatesTests(unittest.TestCase):
    """Check filtering, output creation, and plotting smoke paths."""

    def tearDown(self) -> None:
        """Close figures created by each plotting test.

        Returns:
            None: Closes all Matplotlib figures.
        """
        plt.close("all")

    def test_distribution_values_excludes_rejected_samples(self) -> None:
        """Keep only accepted samples with positive finite weights.

        Returns:
            None: Verifies filtered values and weights.
        """
        samples = {
            "q": np.array([0.1, 0.2, 0.3, 0.4]),
            "valid": np.array([True, False, True, True]),
            "detection_weight": np.array([2.0, 100.0, 0.0, np.nan]),
        }

        values, weights = _distribution_values(
            samples, "q", "detection_weight", valid_only=True
        )

        np.testing.assert_array_equal(values, [0.1])
        np.testing.assert_array_equal(weights, [2.0])

    def test_distribution_is_normalized_with_logarithmic_bins(self) -> None:
        """Normalize weighted ``p(Q)`` with respect to the plotted quantity.

        Returns:
            None: Verifies the histogram integral is one.
        """
        samples = {
            "M1": np.array([1.0, 10.0, 100.0]),
            "valid": np.ones(3, dtype=bool),
            "detection_weight": np.array([1.0, 2.0, 3.0]),
        }
        _, density, edges = plot_quantity_distribution(
            samples,
            "M1",
            bins=np.array([1.0, 10.0, 100.0, 1000.0]),
            log_x=True,
        )

        self.assertAlmostEqual(float(np.sum(density * np.diff(edges))), 1.0)

    def test_inclination_distribution_displays_cosine_ticks(self) -> None:
        """Display the sampled cosine while retaining stored angles in radians.

        Returns:
            None: Verifies cosine coordinates and unchanged stored angle values.
        """
        angles = np.array(
            [0.0, np.pi / 3.0, np.pi / 2.0, 2.0 * np.pi / 3.0, np.pi]
        )
        samples = {
            "inclination": angles,
            "valid": np.ones(angles.size, dtype=bool),
            "detection_weight": np.ones(angles.size),
        }
        ax, _, edges = plot_quantity_distribution(samples, "inclination")

        self.assertGreaterEqual(edges[0], -1.)
        self.assertLessEqual(edges[-1], 1.)
        self.assertIn("cos", ax.get_xlabel())
        np.testing.assert_allclose(ax.get_xticks(), [-1., -.5, 0., .5, 1.], atol=1e-14)
        self.assertEqual([label.get_text() for label in ax.get_xticklabels()],
                         ["$-1$", "$-0.5$", "$0$", "$0.5$", "$1$"])
        np.testing.assert_array_equal(samples["inclination"], angles)
        self.assertEqual(
            _pi_fraction_label(5.0 * np.pi / 6.0),
            "$\\frac{5\\pi}{6}$",
        )

    def test_sample_distribution_pdf_is_written(self) -> None:
        """Write a nonempty multi-panel PDF from accepted events.

        Returns:
            None: Verifies the generated PDF artifact.
        """
        samples = {
            "M1": np.array([10.0, 20.0, 30.0]),
            "q": np.array([0.1, 0.2, 0.3]),
            "inclination": np.array([0.0, np.pi / 2.0, np.pi]),
            "valid": np.array([True, False, True]),
            "detection_weight": np.array([1.0, 50.0, 2.0]),
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "distributions.pdf"
            _, axes = plot_sample_distributions(
                samples,
                output,
                quantities=("M1", "q", "inclination"),
                valid_only=False,
                include_total=True,
                ncols=2,
            )
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)
            self.assertEqual(len(axes[0, 0].patches), 2)
            self.assertEqual(
                [text.get_text() for text in axes[0, 0].get_legend().get_texts()],
                ["All samples", "Valid samples"],
            )

    def test_cloud_fraction_cut_is_local_and_normalized(self) -> None:
        """Cut tiny cloud fractions without changing the catalog or other panels."""
        samples = {
            "qc1": np.array([0., 1e-6, 1e-5, 1e-3]),
            "q": np.array([0.1, 0.2, 0.3, 0.4]),
            "valid": np.ones(4, dtype=bool),
            "detection_weight": np.array([100., 100., 2., 3.]),
        }
        original = samples["qc1"].copy()
        _, density, edges = plot_quantity_distribution(
            samples, "qc1", bins=[1e-5, 1e-4, 1e-2]
        )
        np.testing.assert_allclose(density * np.diff(edges), [0.4, 0.6])
        np.testing.assert_array_equal(samples["qc1"], original)
        _, density, edges = plot_quantity_distribution(
            samples, "q", bins=[0., 0.25, 0.5]
        )
        np.testing.assert_allclose(density * np.diff(edges), [200 / 205, 5 / 205])

    def test_cloud_modes_are_weighted_probabilities(self) -> None:
        """Numerical mode identifiers must not set the probability bin widths."""
        samples = {
            "cloud_mode_1": np.array([0, 211, 322, 211]),
            "valid": np.ones(4, dtype=bool),
            "detection_weight": np.array([1., 2., 3., 4.]),
        }
        ax, probability, edges = plot_quantity_distribution(samples, "cloud_mode_1")
        np.testing.assert_allclose(probability, [0.1, 0.6, 0.3])
        np.testing.assert_allclose(np.diff(edges), 1.)
        self.assertIn("Probability", ax.get_ylabel())

    def test_sample_panel_ticks_and_empty_labels(self) -> None:
        """Keep log radii positive and empty quantities identifiable in overlays."""
        samples = {
            "inclination": np.linspace(0, np.pi, 13),
            "r_over_rG": np.geomspace(10, 1000, 13),
            "cloud_alpha1": np.linspace(0.02, 0.08, 13),
            "qc1": np.full(13, 1e-6),
            "wbar": np.full(13, np.nan),
            "valid": np.ones(13, dtype=bool),
        }
        with tempfile.TemporaryDirectory() as directory:
            fig, axes = plot_sample_distributions(
                samples, Path(directory) / "samples.pdf",
                quantities=tuple(samples)[:-1], ncols=3,
            )
            fig.canvas.draw()
        self.assertEqual(len(axes[0, 0].get_xticks()), 5)
        self.assertGreater(axes[0, 1].get_xlim()[0], 0)
        self.assertFalse(any(t.get_text() for t in axes[0, 2].get_xticklabels(minor=True)))
        self.assertIn("q_{c,1}", axes[1, 0].get_title())
        self.assertEqual(len(axes[1, 0].texts), 1)
        self.assertIn(r"integrated\ out", axes[1, 1].texts[0].get_text())

    def test_constant_positive_cloud_fraction_has_positive_log_bins(self) -> None:
        """A single positive value must not get the linear auto-range about zero."""
        samples = {"qc1": np.full(3, 1e-4), "valid": np.ones(3, dtype=bool)}
        _, density, edges = plot_quantity_distribution(samples, "qc1", weight_field=None)
        self.assertTrue(np.all(edges > 0))
        self.assertAlmostEqual(float(np.sum(density * np.diff(edges))), 1.)

    def test_sample_distributions_accept_logarithmic_y_scale(self) -> None:
        """Apply the requested logarithmic scale to every populated panel.

        Returns:
            None: Verifies each quantity axis uses logarithmic y scaling.
        """
        samples = {
            "M1": np.array([10.0, 20.0, 30.0]),
            "q": np.array([0.1, 0.2, 0.3]),
            "valid": np.ones(3, dtype=bool),
            "detection_weight": np.ones(3),
        }
        with tempfile.TemporaryDirectory() as directory:
            _, axes = plot_sample_distributions(
                samples,
                Path(directory) / "log_distributions.pdf",
                quantities=("M1", "q"),
                log_y=True,
                ncols=2,
            )

        self.assertEqual(axes[0, 0].get_yscale(), "log")
        self.assertEqual(axes[0, 1].get_yscale(), "log")

    def test_sample_distributions_compare_valid_with_custom_cut(self) -> None:
        """Overlay the valid baseline and a user-supplied selected population.

        Returns:
            None: Verifies custom-mask composition and legend labels.
        """
        samples = {
            "M1": np.array([10.0, 20.0, 30.0, 40.0]),
            "q": np.array([0.1, 0.2, 0.3, 0.4]),
            "valid": np.array([True, False, True, True]),
            "detection_weight": np.ones(4),
        }
        selection = (samples["M1"] >= 30.0) & (samples["q"] < 0.4)
        with tempfile.TemporaryDirectory() as directory:
            _, axes = plot_sample_distributions(
                samples,
                Path(directory) / "selected.pdf",
                quantities=("M1", "q"),
                valid_only=True,
                include_total=True,
                selection_mask=selection,
                selection_label=r"$M_1\geq30,\ q<0.4$",
                ncols=2,
            )

        self.assertEqual(len(axes[0, 0].patches), 2)
        self.assertEqual(
            [text.get_text() for text in axes[0, 0].get_legend().get_texts()],
            ["Valid", r"$M_1\geq30,\ q<0.4$"],
        )

    def test_sample_distribution_rejects_wrong_mask_shape(self) -> None:
        """Reject a selection mask that does not align with the event catalog.

        Returns:
            None: Verifies explicit shape validation.
        """
        samples = {
            "M1": np.array([10.0, 20.0]),
            "valid": np.ones(2, dtype=bool),
        }
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "selection_mask has shape"):
                plot_sample_distributions(
                    samples,
                    Path(directory) / "bad.pdf",
                    quantities=("M1",),
                    selection_mask=np.ones(3, dtype=bool),
                )

    def test_lvk_rate_extraction_uses_snr_and_interval_containment(self) -> None:
        """Count catalog rows with inclusive SNR and 90% interval containment.

        Returns:
            None: Verifies category counts and generated summary values.
        """
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "catalog.csv"
            catalog.write_text(
                "\n".join(
                    [
                        "Event,M1_Val,M1_Up,M1_Low,M2_Val,M2_Up,M2_Low,SNR_Val",
                        "A,60,4,-4,10,1,-1,9",
                        "B,80,5,-5,30,3,-2,7",
                        "C,30,5,-5,20,2,-2,10",
                        "D,10,1,-1,8,1,-1,8",
                        "E,45,10,-5,10,2,-1,9",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            output = Path(directory) / "rates.csv"

            rows = extract_lvk_detection_rates(
                catalog, output, snr_threshold=8.0, tobs_yr=1.0
            )

            counts = {row["rate_field"]: row["count"] for row in rows}
            self.assertEqual(counts["rate"], 4)
            self.assertEqual(counts["m1_gt50_rate"], 1)
            self.assertEqual(counts["q_lt05_rate"], 2)
            self.assertEqual(counts["q_lt03_rate"], 1)
            self.assertEqual(counts["q_lt01_rate"], 0)
            self.assertAlmostEqual(rows[0]["containment_interval_level"], 0.90)
            self.assertAlmostEqual(rows[0]["containment_interval_scale"], 1.0)
            self.assertAlmostEqual(rows[0]["poisson_confidence_level"], 0.90)
            self.assertAlmostEqual(rows[0]["poisson_68_confidence_level"], 0.68)
            self.assertLess(
                rows[0]["poisson_68_rate_upper_yr"],
                rows[0]["poisson_rate_upper_yr"],
            )
            self.assertTrue(output.is_file())
            loaded = load_lvk_detection_rates(output)
            expected_68 = _poisson_rate_limits(
                loaded["rate"]["count"],
                loaded["rate"]["tobs_yr"],
                0.68,
            )
            self.assertAlmostEqual(
                loaded["rate"]["poisson_68_rate_upper_yr"],
                expected_68["poisson_rate_upper_yr"],
            )

    def test_lvk_detector_snr_policy_requires_selected_detector_snr(self) -> None:
        """Distinguish detector-online selection from detector-SNR selection.

        Returns:
            None: Verifies the strict policy requires every reported selected
            detector SNR to pass threshold.
        """
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "catalog.csv"
            catalog.write_text(
                "\n".join(
                    [
                        "Event,M1_Val,M1_Up,M1_Low,M2_Val,M2_Up,M2_Low,SNR_Val,Inst,cWB_SNR_L,GstLAL_SNR_L,MBTA_SNR_L,PyCBC_SNR_L",
                        "A,60,4,-4,10,1,-1,10,L,9,8.5,,",
                        "B,60,4,-4,10,1,-1,10,L,9,7.5,,",
                        "C,60,4,-4,10,1,-1,10,L,,,,",
                        "D,60,4,-4,10,1,-1,10,H,,,,",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            online_rows = extract_lvk_detection_rates(
                catalog,
                output_path=None,
                snr_threshold=8.0,
                tobs_yr=1.0,
                detector_selection="L",
                detector_snr_policy="online",
            )
            strict_rows = extract_lvk_detection_rates(
                catalog,
                output_path=None,
                snr_threshold=8.0,
                tobs_yr=1.0,
                detector_selection="L",
                detector_snr_policy="all_reported_pipelines",
            )
            any_rows = extract_lvk_detection_rates(
                catalog,
                output_path=None,
                snr_threshold=8.0,
                tobs_yr=1.0,
                detector_selection="L",
                detector_snr_policy="any_pipeline",
            )

            online_counts = {row["rate_field"]: row["count"] for row in online_rows}
            strict_counts = {row["rate_field"]: row["count"] for row in strict_rows}
            any_counts = {row["rate_field"]: row["count"] for row in any_rows}
            self.assertEqual(online_counts["rate"], 3)
            self.assertEqual(any_counts["rate"], 2)
            self.assertEqual(strict_counts["rate"], 1)
            self.assertEqual(strict_counts["m1_gt50_rate"], 1)
            self.assertEqual(strict_rows[0]["selected_catalog_events"], 1)
            self.assertEqual(
                strict_rows[0]["detector_snr_policy"],
                "all_reported_pipelines",
            )

    def test_rate_comparison_and_grid_smoke_paths(self) -> None:
        """Render line and pixel-grid plots from standardized data shapes.

        Returns:
            None: Verifies both plotting entry points return axes.
        """
        mus = np.logspace(-14, -12, 3)
        series = {
            "case": {
                "rate": np.array([1.0, 6.0, 7.0]),
                "rate_stderr": np.array([0.1, 0.2, 0.3]),
                "metadata": {
                    "parameters": {
                        "BH_age_distribution_tag": "loguniform_1e7_1e10yr",
                        "MBH_MIN": 5.0,
                        "MBH_MAX": 30.0,
                        "beta": 2.35,
                        "Xi_min": 0.0,
                        "Xi_max": 0.998,
                    }
                },
            }
        }
        line_figure, line_axes = plot_detection_rate_comparison(
            mus, series, fields=(("rate", "total", "C0", "-"),)
        )
        no_band_figure, no_band_axes = plot_detection_rate_comparison(
            mus,
            series,
            fields=(("rate", "total", "C0", "-"),),
            show_stderr=False,
        )
        self.assertEqual(line_axes.shape, (1, 1))
        self.assertEqual(len(line_figure.legends), 1)
        self.assertIsNone(line_axes[0, 0].get_legend())
        self.assertEqual(len(line_axes[0, 0].collections), 1)
        self.assertEqual(len(no_band_axes[0, 0].collections), 0)

        with tempfile.TemporaryDirectory() as directory:
            lvk_rates = Path(directory) / "lvk_rates.csv"
            lvk_rates.write_text(
                "\n".join(
                    [
                        "rate_field,category,constraint,count,total_catalog_events,"
                        "snr_threshold,containment_interval_level,"
                        "containment_interval_scale,tobs_days,tobs_yr,rate_yr,"
                        "poisson_stderr_yr,selection_method,notes",
                        "rate,total,SNR_Val >= 8,2,3,8,0.9,1,365.25,1,2,"
                        "1.414,test,test",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            overlay_series = {
                **series,
                "quiet": {
                    "rate": np.array([0.1, 0.2, 0.3]),
                    "rate_stderr": np.array([0.01, 0.01, 0.01]),
                },
            }
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                overlay_figure, overlay_axes = plot_detection_rate_comparison(
                    mus,
                    overlay_series,
                    fields=(("rate", "total", "C0", "--"),),
                    show_LVK_rate=True,
                    lvk_rate_path=lvk_rates,
                )
                overlay_result = plot_detection_rate_comparison(
                    mus,
                    overlay_series,
                    fields=(("rate", "total", "C0", "--"),),
                    show_LVK_rate=True,
                    lvk_rate_path=lvk_rates,
                )
                overlay_result_68 = plot_detection_rate_comparison(
                    mus,
                    overlay_series,
                    fields=(("rate", "total", "C0", "--"),),
                    show_LVK_rate=True,
                    lvk_rate_path=lvk_rates,
                    lvk_poisson_confidence_level=0.68,
                )
                overlay_result_both = plot_detection_rate_comparison(
                    mus,
                    {"case": series["case"]},
                    fields=(("rate", "total", "C0", "--"),),
                    show_LVK_rate=True,
                    lvk_rate_path=lvk_rates,
                    lvk_poisson_confidence_level=(0.68, 0.90),
                )
                overlay_result_upper_limits = plot_detection_rate_comparison(
                    mus,
                    {"case": series["case"]},
                    fields=(("rate", "total", "C0", "--"),),
                    show_LVK_rate=True,
                    lvk_rate_path=lvk_rates,
                    lvk_poisson_confidence_level=(0.68, 0.90),
                    lvk_poisson_interval_kind="upper_limit",
                )
            overlay_figure.canvas.draw()

        self.assertEqual(overlay_axes.shape, (1, 2))
        self.assertEqual(len(overlay_axes[0, 0].containers), 1)
        self.assertEqual(len(overlay_figure.legends), 1)
        overlay_lvk_label = next(
            text.get_text()
            for text in overlay_figure.legends[0].get_texts()
            if "LLO" in text.get_text()
        )
        self.assertNotIn("SNR", overlay_lvk_label)
        overlay_lvk_line = next(
            line
            for line in overlay_axes[0, 0].lines
            if "LLO" in line.get_label()
        )
        self.assertEqual(overlay_lvk_line.get_linestyle(), "--")
        self.assertIn("upper=", printed.getvalue())
        self.assertIn("Excluded grid points", printed.getvalue())
        self.assertIn("\33[32m", printed.getvalue())
        self.assertIn("\33[33m", printed.getvalue())
        self.assertIn("excluded mu intervals", printed.getvalue())
        self.assertIn("tBH=log_uniform_1e7_1e10yr", printed.getvalue())
        self.assertIn("mbhmax=30", printed.getvalue())
        self.assertIn("beta=2.35", printed.getvalue())
        self.assertIn("chi=Xi=[0, 0.998]", printed.getvalue())
        quiet_lines = [
            line for line in printed.getvalue().splitlines() if "case=quiet" in line
        ]
        self.assertTrue(quiet_lines)
        self.assertTrue(all("\33[32m" not in line for line in quiet_lines))
        self.assertIn("rate", overlay_result.lvk_limits)
        self.assertIn("rate", overlay_result.exclusions["case"])
        self.assertAlmostEqual(
            overlay_result.exclusions["case"]["rate"]["confidence_level"], 0.90
        )
        self.assertAlmostEqual(
            overlay_result_68.exclusions["case"]["rate"]["confidence_level"], 0.68
        )
        self.assertLess(
            overlay_result_68.exclusions["case"]["rate"]["lvk_rate_upper_yr"],
            overlay_result.exclusions["case"]["rate"]["lvk_rate_upper_yr"],
        )
        self.assertEqual(
            set(overlay_result_both.exclusions["case"]),
            {"rate__cl68", "rate__cl90"},
        )
        both_axis = overlay_result_both.axes[0, 0]
        self.assertEqual([patch.get_alpha() for patch in both_axis.patches], [0.16, 0.08])
        band_edges = [
            line
            for line in both_axis.lines
            if line.get_label() == "_nolegend_"
            and np.asarray(line.get_ydata()).size > 1
            and np.all(np.asarray(line.get_ydata()) == np.asarray(line.get_ydata())[0])
        ]
        # The current plot deliberately draws only the upper posterior limits.
        self.assertEqual(len(band_edges), 2)
        np.testing.assert_allclose(
            sorted(float(line.get_ydata()[0]) for line in band_edges),
            sorted(overlay_result_both.exclusions["case"][key]["lvk_rate_upper_limit_yr"]
                   for key in ("rate__cl68", "rate__cl90")),
        )
        self.assertEqual(
            {line.get_linestyle() for line in band_edges},
            {"--", ":"},
        )
        self.assertEqual(
            sum("LLO" in text.get_text() for text in overlay_result_both.figure.legends[0].get_texts()),
            1,
        )
        upper_axis = overlay_result_upper_limits.axes[0, 0]
        self.assertEqual(len(upper_axis.patches), 2)
        displayed_upper_edges = [
            float(patch.get_y() + patch.get_height())
            for patch in upper_axis.patches
        ]
        expected_upper_edges = [
            overlay_result_upper_limits.exclusions["case"][key][
                "lvk_rate_upper_limit_yr"
            ]
            for key in ("rate__cl68", "rate__cl90")
        ]
        np.testing.assert_allclose(displayed_upper_edges, expected_upper_edges)
        self.assertLess(expected_upper_edges[0], expected_upper_edges[1])
        upper_band_edges = [
            line
            for line in upper_axis.lines
            if line.get_label() == "_nolegend_"
            and np.asarray(line.get_ydata()).size > 1
            and np.all(
                np.asarray(line.get_ydata()) == np.asarray(line.get_ydata())[0]
            )
        ]
        self.assertEqual(len(upper_band_edges), 2)
        self.assertEqual(
            sum(
                "LLO" in text.get_text()
                for text in overlay_result_upper_limits.figure.legends[0].get_texts()
            ),
            1,
        )
        with self.assertRaisesRegex(ValueError, "lvk_poisson_interval_kind"):
            plot_detection_rate_comparison(
                mus,
                series,
                fields=(("rate", "total", "C0", "--"),),
                lvk_poisson_interval_kind="equal_tail",
            )
        with tempfile.TemporaryDirectory() as directory:
            zero_count_rates = Path(directory) / "zero_count_rates.csv"
            zero_count_rates.write_text(
                "\n".join(
                    [
                        "rate_field,category,constraint,count,total_catalog_events,"
                        "snr_threshold,containment_interval_level,"
                        "containment_interval_scale,tobs_days,tobs_yr,rate_yr,"
                        "poisson_stderr_yr,selection_method,notes",
                        "rate,total,SNR_Val >= 8,0,3,8,0.9,1,365.25,1,0,"
                        "0,test,test",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            above_limit_result = plot_detection_rate_comparison(
                mus,
                {
                    "above": {
                        "rate": np.array([10.0, 20.0, 30.0]),
                        "rate_stderr": np.array([0.1, 0.1, 0.1]),
                    }
                },
                fields=(("rate", "total", "C0", "-"),),
                show_LVK_rate=True,
                lvk_rate_path=zero_count_rates,
                lvk_poisson_confidence_level=(0.68, 0.90),
                lvk_poisson_interval_kind="upper_limit",
                lvk_poisson_border_linestyles=("--", ":"),
                ylim=(0.1, 100.0),
                print_LVK_limits=False,
            )
        above_axis = above_limit_result.axes[0, 0]
        self.assertEqual(above_axis.get_ylim(), (0.1, 100.0))
        self.assertEqual(len(above_axis.patches), 2)
        np.testing.assert_allclose(
            [patch.get_y() for patch in above_axis.patches],
            [above_axis.get_ylim()[0], above_axis.get_ylim()[0]],
        )
        self.assertTrue(
            all(patch.get_height() > 0.0 for patch in above_axis.patches)
        )
        above_borders = [
            line
            for line in above_axis.lines
            if line.get_label() == "_nolegend_"
            and np.asarray(line.get_ydata()).size > 1
            and np.all(
                np.asarray(line.get_ydata()) == np.asarray(line.get_ydata())[0]
            )
        ]
        self.assertEqual(
            [line.get_linestyle() for line in above_borders],
            ["--", ":"],
        )
        np.testing.assert_array_equal(
            overlay_result.exclusions["case"]["rate"]["excluded"],
            np.array([False, True, True]),
        )

        fs = np.array([1e15, 1e16])
        f_scan_series = {
            "case": {
                "rate": np.array([[1.0, 6.0, 7.0], [0.8, 1.5, 8.0]]),
                "rate_stderr": np.full((2, 3), 0.1),
                "BH_age_distribution_tag": "fixed_1e8yr",
                "MBH_MIN": 5.0,
                "MBH_MAX": 50.0,
                "beta": 2.0,
                "chi_distribution": "uniform",
            }
        }
        no_band_f_figure, no_band_f_axes = plot_detection_rate_f_scan(
            mus,
            fs,
            f_scan_series,
            show_stderr=False,
        )
        self.assertEqual(len(no_band_f_axes[0, 0].collections), 0)
        with tempfile.TemporaryDirectory() as directory:
            lvk_rates = Path(directory) / "lvk_rates.csv"
            lvk_rates.write_text(
                "\n".join(
                    [
                        "rate_field,category,constraint,count,total_catalog_events,"
                        "snr_threshold,containment_interval_level,"
                        "containment_interval_scale,tobs_days,tobs_yr,rate_yr,"
                        "poisson_stderr_yr,selection_method,notes",
                        "rate,total,SNR_Val >= 8,2,3,8,0.9,1,365.25,1,2,"
                        "1.414,test,test",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                f_figure, f_axes = plot_detection_rate_f_scan(
                    mus,
                    fs,
                    f_scan_series,
                    field_linestyle=":",
                    show_LVK_rate=True,
                    lvk_rate_path=lvk_rates,
                )
                f_result = plot_detection_rate_f_scan(
                    mus,
                    fs,
                    f_scan_series,
                    field_linestyle=":",
                    show_LVK_rate=True,
                    lvk_rate_path=lvk_rates,
                )
            f_figure.canvas.draw()

        self.assertEqual(f_axes.shape, (1, 2))
        self.assertEqual(len(f_axes[0, 0].lines), 5)
        self.assertEqual(len(f_figure.legends), 1)
        f_lvk_label = next(
            text.get_text()
            for text in f_figure.legends[0].get_texts()
            if "LLO" in text.get_text()
        )
        self.assertNotIn("SNR", f_lvk_label)
        f_lvk_line = next(
            line for line in f_axes[0, 0].lines if "LLO" in line.get_label()
        )
        self.assertEqual(f_lvk_line.get_linestyle(), ":")
        self.assertIn("upper=", printed.getvalue())
        self.assertIn("central = two-sided exact Poisson interval", printed.getvalue())
        self.assertIn("Excluded grid points", printed.getvalue())
        self.assertIn("\33[32m", printed.getvalue())
        self.assertIn("\33[33m", printed.getvalue())
        self.assertIn("excluded mu intervals", printed.getvalue())
        self.assertIn("f=1e+15 GeV", printed.getvalue())
        self.assertIn("f=1e+16 GeV", printed.getvalue())
        self.assertIn("tBH=fixed_1e8yr", printed.getvalue())
        self.assertIn("mbhmax=50", printed.getvalue())
        self.assertIn("beta=2", printed.getvalue())
        self.assertIn("chi=uniform", printed.getvalue())
        self.assertEqual(f_result.exclusions["case"]["rate"]["excluded"].shape, (2, 3))
        self.assertAlmostEqual(
            f_result.exclusions["case"]["rate"]["confidence_level"], 0.90
        )

        grid = {
            30.0: {
                "mus": mus,
                "betas": np.array([1.0, 2.0]),
                "detection_rate": np.ones((2, 3)),
            },
            100.0: {
                "mus": mus,
                "betas": np.array([1.0, 2.0]),
                "detection_rate": 2.0 * np.ones((2, 3)),
            },
        }
        _, grid_axes = plot_rate_grid_panels(
            grid, "detection_rate", display="pixels"
        )
        self.assertEqual(grid_axes.shape, (2,))

    def test_rate_comparison_cycles_markers_and_fill(self) -> None:
        """Assign field markers in order and alternate hollow/filled faces."""

        mus = np.array([1e-14, 1e-13])
        fields = tuple(
            (f"rate_{index}", f"rate {index}", f"C{index}", "-")
            for index in range(3)
        )
        series = {
            "case": {
                field: np.array([1.0, 2.0])
                for field, _, _, _ in fields
            }
        }
        for field, _, _, _ in fields:
            series["case"][f"{field}_stderr"] = np.array([0.1, 0.1])

        result = plot_detection_rate_comparison(
            mus,
            series,
            fields=fields,
            smooth_sigma=0.0,
            ncols=1,
        )
        containers = result.axes[0, 0].containers
        lines = [container.lines[0] for container in containers]

        self.assertEqual(
            [container.get_label() for container in containers],
            [label for _, label, _, _ in fields],
        )
        self.assertEqual([line.get_marker() for line in lines], ["o", "x", "*"])
        self.assertEqual(lines[0].get_markerfacecolor(), "none")
        self.assertEqual(lines[1].get_markerfacecolor(), "C1")
        self.assertEqual(lines[2].get_markerfacecolor(), "none")

    def test_rate_plots_show_x_tick_labels_in_every_panel(self) -> None:
        """Keep x tick labels visible in every row of shared-axis plots."""

        mus = np.array([1e-14, 1e-13, 1e-12])
        cases = {
            f"case {index}": {"rate": np.array([1.0, 2.0, 3.0])}
            for index in range(3)
        }
        comparison = plot_detection_rate_comparison(
            mus,
            cases,
            fields=(("rate", "total", "C0", "-"),),
            smooth_sigma=0.0,
            ncols=2,
        )
        comparison.figure.canvas.draw()

        fs = np.array([1e15])
        f_cases = {
            label: {"rate": np.array([[1.0, 2.0, 3.0]])}
            for label in cases
        }
        f_scan = plot_detection_rate_f_scan(
            mus,
            fs,
            f_cases,
            ncols=2,
        )
        f_scan.figure.canvas.draw()

        for result in (comparison, f_scan):
            for ax in result.axes.flat[:3]:
                self.assertTrue(any(label.get_visible() for label in ax.get_xticklabels()))

    def test_lvk_exclusion_plane_loads_detection_run_grid(self) -> None:
        """Build a four-panel LVK exclusion plane from saved run folders.

        Returns:
            None: Verifies detection-run loading and exclusion masks.
        """
        mus = np.array([1e-14, 1e-13])
        fs = np.array([1e15, 1e16])
        fields = np.array(["m1_gt50_rate", "q_lt03_rate"])
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "detection_run"
            run_dir.mkdir()
            for mbh_max in (50.0, 100.0):
                for beta in (1.01, 2.35):
                    for f_value in fs:
                        for mu in mus:
                            run_id = (
                                f"MBHmax_{mbh_max:g}_beta_{beta:g}"
                                f"_mu_{mu:g}_f_{f_value:g}"
                            )
                            path = run_dir / run_id
                            path.mkdir()
                            metadata = {
                                "run_id": run_id,
                                "schema_version": 2,
                                "parameters": {
                                    "BH_age_distribution": 2,
                                    "BH_age_min_yr": 1e8,
                                    "BH_age_max_yr": 1e10,
                                    "MBH_MIN": 5.0,
                                    "MBH_MAX": mbh_max,
                                    "Xi_min": 0.0,
                                    "Xi_max": 0.998,
                                    "beta": beta,
                                    "cloud_f_GeV": f_value,
                                    "mu": mu,
                                },
                            }
                            (path / "metadata.json").write_text(
                                json.dumps(metadata), encoding="utf-8"
                            )
                            m1_rate = 4.0 if mu == mus[-1] else 0.2
                            q_rate = 5.0 if f_value == fs[0] else 0.1
                            np.savez(
                                path / "rates.npz",
                                fields=fields,
                                mean=np.array([m1_rate, q_rate]),
                                stderr=np.array([0.1, 0.1]),
                            )

            lvk_rates = Path(directory) / "lvk_rates.csv"
            lvk_rates.write_text(
                "\n".join(
                    [
                        "rate_field,category,constraint,count,total_catalog_events,"
                        "snr_threshold,containment_interval_level,"
                        "containment_interval_scale,tobs_days,tobs_yr,rate_yr,"
                        "poisson_stderr_yr,selection_method,notes",
                        "m1_gt50_rate,M1 > 50,test,0,3,8,0.9,1,365.25,1,0,0,test,test",
                        "q_lt03_rate,q < 0.3,test,0,3,8,0.9,1,365.25,1,0,0,test,test",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            loaded = load_detection_run_f_scan_cases(run_dir)
            result = plot_lvk_exclusion_plane(
                run_dir=run_dir,
                lvk_rate_path=lvk_rates,
                smooth_sigma=0.5,
            )
            result.figure.canvas.draw()
            pixel_result = plot_lvk_exclusion_plane(
                run_dir=run_dir,
                lvk_rate_path=lvk_rates,
                display="pixels",
                show_pixel_borders=True,
            )
            pixel_result.figure.canvas.draw()
            summary_result = plot_lvk_exclusion_plane_summary(
                run_dir=run_dir,
                fields=(("m1_gt50_rate", r"$M_1>50$", "C3"),),
                lvk_rate_path=lvk_rates,
                lvk_poisson_confidence_level=(0.68, 0.90),
                lvk_poisson_confidence_colors=("magenta", "cyan"),
                beta_linewidths={1.01: 1.0, 2.35: 3.0},
                fill_contours=False,
            )
            summary_result.figure.canvas.draw()
            original_axis = summary_result.axes[0, 0]
            original_collections = len(original_axis.collections)
            overlay_result = plot_lvk_exclusion_plane_summary(
                run_dir=run_dir,
                fields=(("m1_gt50_rate", r"$M_1>50$", "C0"),),
                lvk_rate_path=lvk_rates,
                beta_values=(1.01,),
                fill_contours=False,
                show_field_legend=False,
                show_case_legend=False,
                ax=original_axis,
            )
            self.assertIs(overlay_result.figure, summary_result.figure)
            self.assertIs(overlay_result.axes[0, 0], original_axis)
            self.assertGreater(len(original_axis.collections), original_collections)
            overlay_result.figure.canvas.draw()
            with self.assertRaisesRegex(ValueError, "same length"):
                plot_lvk_exclusion_plane_summary(
                    run_dir=run_dir,
                    fields=(("m1_gt50_rate", r"$M_1>50$", "C3"),),
                    lvk_rate_path=lvk_rates,
                    lvk_poisson_confidence_level=(0.68, 0.90),
                    lvk_poisson_confidence_colors=("magenta",),
                )

        self.assertEqual(len(loaded), 4)
        self.assertEqual(result.axes.shape, (2, 2))
        self.assertTrue(
            any(
                collection.__class__.__name__ == "QuadMesh"
                for collection in pixel_result.axes.flat[0].collections
            )
        )
        pixel_mesh = next(
            collection
            for collection in pixel_result.axes.flat[0].collections
            if collection.__class__.__name__ == "QuadMesh"
        )
        self.assertTrue(np.all(pixel_mesh.get_coordinates() > 0.0))
        self.assertGreater(pixel_mesh.get_linewidths()[0], 0.0)
        self.assertEqual(len(result.figure.legends), 1)
        legend_labels = [
            text.get_text() for text in result.figure.legends[0].get_texts()
        ]
        self.assertIn(r"$M_1>50\,M_\odot$ raw", legend_labels)
        self.assertIn(r"$M_1>50\,M_\odot$ conservative", legend_labels)
        self.assertIn(r"$q<0.3$ raw", legend_labels)
        self.assertIn(r"$q<0.3$ conservative", legend_labels)
        self.assertEqual(set(result.lvk_limits), {"m1_gt50_rate", "q_lt03_rate"})
        first_summary_case = next(iter(summary_result.exclusions.values()))
        self.assertEqual(
            set(first_summary_case),
            {"m1_gt50_rate__cl68", "m1_gt50_rate__cl90"},
        )
        summary_legend_labels = {
            text.get_text()
            for legend in summary_result.axes[0, 0].get_figure().legends
            for text in legend.get_texts()
        }
        axis_legends = list(summary_result.axes[0, 0].artists)
        current_legend = summary_result.axes[0, 0].get_legend()
        if current_legend is not None:
            axis_legends.append(current_legend)
        for legend in axis_legends:
            if hasattr(legend, "get_texts"):
                summary_legend_labels.update(
                    text.get_text() for text in legend.get_texts()
                )
        self.assertTrue(any("68" in label for label in summary_legend_labels))
        self.assertTrue(any("90" in label for label in summary_legend_labels))
        contour_colors = {
            tuple(color)
            for collection in summary_result.axes[0, 0].collections
            for color in collection.get_edgecolors()
        }
        self.assertIn(to_rgba("magenta"), contour_colors)
        self.assertIn(to_rgba("cyan"), contour_colors)
        contour_widths = {
            float(width)
            for collection in summary_result.axes[0, 0].collections
            for width in collection.get_linewidths()
        }
        self.assertTrue({1.0, 3.0}.issubset(contour_widths))
        first_case = next(iter(result.exclusions.values()))
        np.testing.assert_array_equal(
            first_case["m1_gt50_rate"]["excluded"],
            np.array([[False, True], [False, True]]),
        )
        np.testing.assert_array_equal(
            first_case["q_lt03_rate"]["excluded"],
            np.array([[True, True], [False, False]]),
        )

    def test_f_scan_loader_selects_et_rate_fields(self) -> None:
        """Expose ET values under the same notebook-facing field names."""

        with tempfile.TemporaryDirectory() as directory:
            run_path = Path(directory) / "run"
            run_path.mkdir()
            metadata = {
                "schema_version": 3,
                "run_id": "run",
                "detector_configuration": {"detector": "O4", "et_detector": "ET-D",
                                           "et_columns_active": True},
                "parameters": {
                    "MBH_MAX": 100.0,
                    "MBH_MIN": 5.0,
                    "beta": 1.0,
                    "mu": 1.0e-13,
                    "cloud_f_GeV": 1.0e16,
                },
            }
            (run_path / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            np.savez(
                run_path / "rates.npz",
                fields=np.asarray(
                    ["rate", "rate_et", "q_lt05_rate", "q_lt05_rate_et"]
                ),
                mean=np.asarray([2.0, 20.0, 1.0, 10.0]),
                stderr=np.asarray([0.2, 2.0, 0.1, 1.0]),
            )

            requested = ("rate", "q_lt05_rate")
            o4 = load_detection_run_f_scan_cases(directory, fields=requested)
            et = load_detection_run_f_scan_cases(
                directory, fields=requested, rate_detector="ET"
            )

        o4_case = next(iter(o4.values()))
        et_case = next(iter(et.values()))
        self.assertEqual(float(o4_case["rate"][0, 0]), 2.0)
        self.assertEqual(float(et_case["rate"][0, 0]), 20.0)
        self.assertEqual(float(o4_case["q_lt05_rate"][0, 0]), 1.0)
        self.assertEqual(float(et_case["q_lt05_rate"][0, 0]), 10.0)


if __name__ == "__main__":
    unittest.main()
