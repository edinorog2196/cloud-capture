"""Post-calculation variance corrections leave saved runs and LVK data intact."""

import pytest

pytestmark = pytest.mark.requires_data

from copy import deepcopy
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fast_rates
import plot_rates
from detection_scan_summary import (
    is_detection_rate_field,
    pack_detection_summary,
    rescale_detection_metadata,
    rescale_detection_rate_values,
    validate_xi_rescale,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def saved_scan(tmp_path):
    directory = tmp_path / "runs"
    fields = fast_rates.DetectionRateResult._fields
    for i_f, f_gev in enumerate((1e15, 1e16)):
        for i_mu, mu in enumerate((1e-14, 1e-13, 1e-12)):
            path = directory / f"run_{i_f}_{i_mu}"
            path.mkdir(parents=True)
            base = (0.3, 1.5, 5.0)[i_mu]
            values = np.asarray([
                (base * (10 if field.endswith("_et") else 1))
                if is_detection_rate_field(field) else 0.25
                for field in fields
            ])
            np.savez(
                path / "rates.npz", schema_version=fast_rates.DETECTION_RUN_SCHEMA_VERSION,
                fields=fields, mean=values, stderr=values * 0.05,
                batch_std=values * 0.1, n_samples=20, n_batches=2, samples_per_batch=10,
            )
            samples = {
                "M1": np.array([10., 20.]), "valid": np.array([True, False]),
                "merger_weight": np.array([1., 0.]),
                "detection_weight": np.array([2., 0.]),
                "detection_weight_ET_D": np.array([20., 0.]),
                "eccentric_detection_weight": np.array([1.5, 0.]),
                "eccentric_detection_weight_ET_D": np.array([15., 0.]),
            }
            np.savez(path / "samples.npz", **samples)
            metadata = {
                "schema_version": fast_rates.DETECTION_RUN_SCHEMA_VERSION,
                "run_id": path.name, "sample_fields": list(samples),
                "detector_configuration": {"detector": "aLIGO_O4", "et_detector": "ET_D",
                                           "et_columns_active": True},
                "parameters": {"xi": 3., "mu": mu, "cloud_f_GeV": f_gev,
                               "MBH_MAX": 100., "MBH_MIN": 5., "beta": 1.},
            }
            (path / "metadata.json").write_text(json.dumps(metadata))
    summary = tmp_path / "summary.npz"
    pack_detection_summary(directory, summary, expected_count=6)
    lvk = tmp_path / "lvk.csv"
    lvk.write_text(
        "rate_field,category,count,total_catalog_events,snr_threshold,"
        "tobs_days,tobs_yr,rate_yr,poisson_stderr_yr\n"
        "rate,total,0,3,8,365.25,1,0,0\n"
    )
    return directory, summary, lvk


@pytest.mark.parametrize("factor", [0., 1., 2.5])
def test_array_scaling_excludes_acceptances_and_retains_missing(factor):
    fields = fast_rates.DetectionRateResult._fields
    values = np.arange(2 * len(fields), dtype=float).reshape(2, -1)
    values[1, -1] = np.nan
    original = values.copy()
    scaled = rescale_detection_rate_values(fields, values, factor)
    for i, field in enumerate(fields):
        expected = values[:, i] * factor if is_detection_rate_field(field) else values[:, i]
        np.testing.assert_allclose(scaled[:, i], expected, equal_nan=True)
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("factor", [-1., np.nan, np.inf, [2.], None])
def test_invalid_xi_rescale_fails_before_reading(tmp_path, factor):
    with pytest.raises(ValueError, match="xi_rescale"):
        validate_xi_rescale(factor)
    with pytest.raises(ValueError, match="xi_rescale"):
        fast_rates.load_detection_run(tmp_path / "missing", xi_rescale=factor)
    with pytest.raises(ValueError, match="xi_rescale"):
        plot_rates.load_detection_run_f_scan_cases(tmp_path / "missing", xi_rescale=factor)


def test_single_run_rates_errors_samples_and_metadata(saved_scan):
    directory, summary, _ = saved_scan
    path = directory / "run_0_0"
    snapshots = {file: file.read_bytes() for file in path.iterdir()}
    raw = fast_rates.load_detection_run(path)
    scaled = fast_rates.load_detection_run(path, xi_rescale=2.)
    for component in ("mean", "batch_std", "stderr"):
        for field in fast_rates.DetectionRateResult._fields:
            expected = getattr(getattr(raw.estimate, component), field)
            if is_detection_rate_field(field):
                expected *= 2.
            assert getattr(getattr(scaled.estimate, component), field) == expected
    assert scaled.estimate.n_samples == raw.estimate.n_samples
    assert scaled.estimate.n_batches == raw.estimate.n_batches
    assert scaled.estimate.samples_per_batch == raw.estimate.samples_per_batch
    assert scaled.metadata["parameters"]["xi"] == 3.
    assert scaled.metadata["xi_effective"] == 6.
    assert scaled.metadata["xi_rescale"] == 2.
    assert "xi_rescale" not in raw.metadata
    for name, values in raw.samples.items():
        factor = 2. if "weight" in name else 1.
        np.testing.assert_array_equal(scaled.samples[name], values * factor)
    assert all(file.read_bytes() == content for file, content in snapshots.items())


def test_legacy_fields_still_load_with_nan_padding(tmp_path):
    fields = fast_rates.LEGACY_DETECTION_RATE_FIELDS
    (tmp_path / "metadata.json").write_text(json.dumps({"run_id": "old", "schema_version": 1}))
    np.savez(tmp_path / "rates.npz", fields=fields, mean=np.ones(len(fields)),
             batch_std=np.ones(len(fields)), stderr=np.ones(len(fields)),
             n_samples=20, n_batches=2, samples_per_batch=10)
    run = fast_rates.load_detection_run(tmp_path, load_samples=False, xi_rescale=0.)
    assert run.estimate.rate == 0.
    assert run.estimate.acceptance == 1.
    assert np.isnan(run.estimate.rate_et)
    assert np.isnan(run.estimate.q_lt05_rate)
    assert "xi_effective" not in run.metadata


@pytest.mark.parametrize("source_kind", ["summary", "directory"])
@pytest.mark.parametrize("detector", ["O4", "ET"])
def test_summary_and_directory_rescale_all_selected_rates(saved_scan, source_kind, detector):
    directory, summary, _ = saved_scan
    source = summary if source_kind == "summary" else directory
    digest = hashlib.sha256(summary.read_bytes()).hexdigest()
    fields = ("rate", "e_rate", "rate_merger", "q_lt05_rate", "q_lt03_rate", "acceptance")
    raw = next(iter(plot_rates.load_detection_run_f_scan_cases(
        source, fields=fields, rate_detector=detector,
    ).values()))
    scaled = next(iter(plot_rates.load_detection_run_f_scan_cases(
        source, fields=fields, rate_detector=detector, xi_rescale=2.,
    ).values()))
    for field in fields:
        for suffix in ("", "_stderr"):
            factor = 1 if field == "acceptance" else 2
            np.testing.assert_array_equal(scaled[field + suffix], raw[field + suffix] * factor)
    np.testing.assert_array_equal(raw["mus"], scaled["mus"])
    assert scaled["metadata"]["parameters"]["xi"] == 3.
    assert scaled["metadata"]["xi_effective"] == 6.
    assert hashlib.sha256(summary.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("kind", ["comparison", "f_scan", "plane", "plane_summary"])
@pytest.mark.parametrize("preloaded", [False, True])
def test_plot_rescales_once_and_keeps_lvk_limits(saved_scan, kind, preloaded):
    _, summary, lvk = saved_scan
    cases = plot_rates.load_detection_run_f_scan_cases(summary, fields=("rate",))
    original = deepcopy(cases)
    data = next(iter(cases.values()))
    fields = (("rate", "total", "C0", "-"),)

    def draw(factor):
        common = dict(xi_rescale=factor, smooth_sigma=0., lvk_rate_path=lvk,
                      print_LVK_limits=False)
        if kind == "comparison":
            if preloaded:
                sliced = {label: {**item, "rate": item["rate"][0],
                                  "rate_stderr": item["rate_stderr"][0]}
                          for label, item in cases.items()}
                return plot_rates.plot_detection_rate_comparison(
                    data["mus"], sliced, fields=fields, show_LVK_rate=True, **common)
            return plot_rates.plot_detection_rate_comparison(
                summary, fields=fields, show_LVK_rate=True, f_GeV=1e15, **common)
        if kind == "f_scan":
            if preloaded:
                return plot_rates.plot_detection_rate_f_scan(
                    data["mus"], data["fs_GeV"], cases, show_LVK_rate=True, **common)
            return plot_rates.plot_detection_rate_f_scan(summary, show_LVK_rate=True, **common)
        function = (plot_rates.plot_lvk_exclusion_plane if kind == "plane"
                    else plot_rates.plot_lvk_exclusion_plane_summary)
        return function(cases if preloaded else summary, fields=fields, **common)

    raw, scaled = draw(1.), draw(2.)
    raw_exclusion = next(iter(raw.exclusions.values()))["rate"]
    scaled_exclusion = next(iter(scaled.exclusions.values()))["rate"]
    for name in ("model_rate_yr", "model_stderr_yr"):
        np.testing.assert_allclose(scaled_exclusion[name], 2 * raw_exclusion[name])
    for name in ("lvk_rate_yr", "lvk_rate_upper_limit_yr", "lvk_count"):
        assert scaled_exclusion[name] == raw_exclusion[name]
    assert np.count_nonzero(scaled_exclusion["excluded"]) > np.count_nonzero(raw_exclusion["excluded"])
    assert np.count_nonzero(scaled_exclusion["excluded_conservative"]) > np.count_nonzero(raw_exclusion["excluded_conservative"])
    scaled.figure.canvas.draw()
    for label, item in original.items():
        np.testing.assert_array_equal(cases[label]["rate"], item["rate"])
        assert cases[label]["metadata"].keys() == item["metadata"].keys()
        parameters = cases[label]["metadata"]["parameters"]
        assert parameters.keys() == item["metadata"]["parameters"].keys()
        for key, value in item["metadata"]["parameters"].items():
            np.testing.assert_array_equal(parameters[key], value)


def test_preloaded_rescaling_is_not_automatically_reapplied(saved_scan):
    _, summary, lvk = saved_scan
    cases = plot_rates.load_detection_run_f_scan_cases(summary, fields=("rate",), xi_rescale=2.)
    data = next(iter(cases.values()))
    plot = plot_rates.plot_lvk_exclusion_plane_summary(
        cases, fields=(("rate", "total", "C0", "-"),), lvk_rate_path=lvk)
    plotted = next(iter(plot.series_by_case.values()))
    np.testing.assert_array_equal(plotted["rate"], data["rate"])
    assert plotted["metadata"]["xi_rescale"] == 2.
    again = plot_rates._rescale_rate_cases(cases, 2.)
    assert next(iter(again.values()))["metadata"]["xi_rescale"] == 4.
    assert next(iter(again.values()))["metadata"]["xi_effective"] == 12.


def test_grid_scaling_preserves_fraction_grids():
    data = {100.: {"mus": np.array([1e-14, 1e-13]), "betas": np.array([0.5, 1.]),
                   "rate": np.array([[1., 2.], [3., 4.]]),
                   "acceptance": np.full((2, 2), .25)}}
    _, axes = plot_rates.plot_rate_grid_panels(data, "rate", log10=False, xi_rescale=2.)
    np.testing.assert_array_equal(np.asarray(axes[0].collections[0].get_array()).reshape(2, 2),
                                  data[100.]["rate"] * 2)
    _, axes = plot_rates.plot_rate_grid_panels(data, "acceptance", log10=False, xi_rescale=2.)
    np.testing.assert_array_equal(np.asarray(axes[0].collections[0].get_array()).reshape(2, 2),
                                  data[100.]["acceptance"])


def test_metadata_correction_preserves_original_and_handles_unknown_xi():
    raw = {"parameters": {"xi": 3.}}
    scaled = rescale_detection_metadata(raw, 2.)
    assert raw == {"parameters": {"xi": 3.}}
    assert scaled["parameters"]["xi"] == 3.
    assert scaled["xi_effective"] == 6.
    assert "xi_effective" not in rescale_detection_metadata({}, 2.)
