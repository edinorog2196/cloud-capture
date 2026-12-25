import pytest

pytestmark = pytest.mark.requires_data
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fast_rates


def _draw(selector, count=30_000, lo=0.0, hi=0.998, mean=0.7, sigma=0.5):
    return np.array(
        [
            fast_rates.sample_initial_spin(selector, lo, hi, mean, sigma)
            for _ in range(count)
        ]
    )


def test_serial_spin_histograms_are_repeatable():
    from sample_plots import seed_spin_histograms

    selectors = (fast_rates.SPIN_DISTRIBUTION_UNIFORM, fast_rates.SPIN_DISTRIBUTION_GWTC5,
                 fast_rates.SPIN_DISTRIBUTION_GAUSSIAN)
    seed_spin_histograms(12345)
    expected = [_draw(selector, count=64, sigma=.15) for selector in selectors]
    seed_spin_histograms(12345)
    actual = [_draw(selector, count=64, sigma=.15) for selector in selectors]
    np.testing.assert_array_equal(actual, expected)


def test_gwtc5_table_is_normalized_and_has_monotone_cdf():
    assert fast_rates.GWTC5_SPIN_GRID[0] == 0.0
    assert fast_rates.GWTC5_SPIN_GRID[-1] == 0.998
    assert np.trapezoid(
        fast_rates.GWTC5_SPIN_PDF, fast_rates.GWTC5_SPIN_GRID
    ) == pytest.approx(1.0, abs=1e-14)
    assert fast_rates.GWTC5_SPIN_CDF[0] == 0.0
    assert fast_rates.GWTC5_SPIN_CDF[-1] == 1.0
    assert np.all(np.diff(fast_rates.GWTC5_SPIN_CDF) > 0.0)


@pytest.mark.parametrize(
    ("name", "selector"),
    [
        ("uniform", fast_rates.SPIN_DISTRIBUTION_UNIFORM),
        ("GWTC-5", fast_rates.SPIN_DISTRIBUTION_GWTC5),
        ("gwtc5", fast_rates.SPIN_DISTRIBUTION_GWTC5),
        ("gaussian", fast_rates.SPIN_DISTRIBUTION_GAUSSIAN),
    ],
)
def test_spin_distribution_names_resolve(name, selector):
    _, actual = fast_rates._prepare_spin_distribution(name)
    assert actual == selector


def test_unknown_spin_distribution_is_rejected():
    with pytest.raises(ValueError, match="spin_distribution"):
        fast_rates._prepare_spin_distribution("unknown")


def test_gwtc5_samples_match_tabulated_distribution():
    samples = _draw(fast_rates.SPIN_DISTRIBUTION_GWTC5)
    x0 = fast_rates.GWTC5_SPIN_GRID[:-1]
    dx = np.diff(fast_rates.GWTC5_SPIN_GRID)
    y0 = fast_rates.GWTC5_SPIN_PDF[:-1]
    slope = np.diff(fast_rates.GWTC5_SPIN_PDF) / dx
    expected_mean = np.sum(
        x0 * y0 * dx
        + 0.5 * (x0 * slope + y0) * dx**2
        + slope * dx**3 / 3.0
    )
    assert samples.min() >= fast_rates.GWTC5_SPIN_GRID[0]
    assert samples.max() <= fast_rates.GWTC5_SPIN_GRID[-1]
    assert samples.mean() == pytest.approx(expected_mean, abs=0.006)
    for spin, expected_cdf in zip(
        fast_rates.GWTC5_SPIN_GRID[::8], fast_rates.GWTC5_SPIN_CDF[::8]
    ):
        assert np.mean(samples <= spin) == pytest.approx(expected_cdf, abs=0.015)


def test_gwtc5_samples_are_conditioned_on_requested_bounds():
    samples = _draw(
        fast_rates.SPIN_DISTRIBUTION_GWTC5, count=10_000, lo=0.2, hi=0.4
    )
    assert np.all((samples >= 0.2) & (samples <= 0.4))


def test_spin_samplers_handle_degenerate_and_disjoint_bounds():
    assert fast_rates.sample_initial_spin(
        fast_rates.SPIN_DISTRIBUTION_GWTC5, 0.3, 0.3
    ) == 0.3
    assert fast_rates.sample_initial_spin(
        fast_rates.SPIN_DISTRIBUTION_GAUSSIAN, 0.3, 0.3
    ) == 0.3
    assert np.isnan(
        fast_rates.sample_initial_spin(
            fast_rates.SPIN_DISTRIBUTION_GWTC5, 1.1, 1.2
        )
    )
    assert np.isnan(
        fast_rates.sample_initial_spin(
            fast_rates.SPIN_DISTRIBUTION_GAUSSIAN, 1.1, 1.2
        )
    )


def test_gaussian_samples_match_truncated_default_moments():
    samples = _draw(fast_rates.SPIN_DISTRIBUTION_GAUSSIAN)
    assert np.all((samples >= 0.0) & (samples <= 0.998))
    assert samples.mean() == pytest.approx(0.55684, abs=0.006)
    assert samples.std() == pytest.approx(0.26602, abs=0.006)


def test_gaussian_tuning_and_reversed_bounds_are_respected():
    samples = _draw(
        fast_rates.SPIN_DISTRIBUTION_GAUSSIAN,
        count=20_000,
        lo=0.9,
        hi=0.1,
        mean=0.6,
        sigma=0.05,
    )
    assert np.all((samples >= 0.1) & (samples <= 0.9))
    assert samples.mean() == pytest.approx(0.6, abs=0.003)
    assert samples.std() == pytest.approx(0.05, abs=0.003)


def test_gaussian_public_api_rejects_invalid_width():
    with pytest.raises(ValueError, match="gaussian_spin_sigma"):
        fast_rates.detection_rate_tot_legacy(
            n=1,
            detection_volume=False,
            spin_distribution="gaussian",
            gaussian_spin_sigma=0.0,
        )
