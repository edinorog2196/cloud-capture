"""Pre-capture BH passage rates, growth clocks and count distributions."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.stats import poisson

from cloud_capture import flyby, plot_third_body
from cloud_capture.core import mu_f
from cloud_capture.fast_rates import GN_PC_MSUN, PC_TO_YR


def test_gravitational_focusing_minus_larger_of_gw_capture_and_plunge():
    # One monoenergetic perturber population, v/c below and above the crossover.
    mass, third, n = 80., 20., 1.e6
    rg = GN_PC_MSUN*(mass+third)
    for v in (.001, .15):
        lo = max(8., .5*(340*np.pi*.16/(3*v**2))**(2./7.))
        cuts = np.array([lo/2, 1000., 2000.])
        out = np.zeros((3, 1))
        flyby._accumulate_passages(
            out, np.array([n]), third, np.array([mass]), np.array([rg]),
            np.array([.4]), np.array([v]), cuts, np.ones(1), np.ones((2, 1)), .5)
        areas = np.pi*rg**2*(cuts**2 + 2*cuts/v**2)
        excluded = np.pi*rg**2*(lo**2 + 2*lo/v**2)
        np.testing.assert_allclose(out[:, 0], n*v*np.maximum(areas-excluded, 0)/PC_TO_YR)


def test_bohr_cut_and_velocity_quadrature():
    # Specify actual host mass independently of the mass-ordered binary labels.
    r = np.array([1.e5, 1.e6, 1.e7])
    sample = dict(cloud_host_mass=np.array([25., 50., 85.]), MSMBH=np.full(3, 4.3e6),
                  cloud_alpha1_current=np.array([.02, .04, .06]), vmax=np.sqrt(2/r),
                  r_over_rG=r)
    cuts = (4., 10., 20., 30.)
    rates = flyby._flyby_rates(sample, cuts)
    assert np.all(rates[0] > 0) and np.all(np.diff(rates, axis=0) > 0)
    refined = flyby._flyby_rates(sample, cuts, n_speed=24, n_slope=65)
    np.testing.assert_allclose(rates, refined, rtol=1.e-4, atol=0.)
    # At the same mass, R=10r_B doubles when alpha falls by sqrt(2).
    rescaled = dict(sample, cloud_alpha1_current=sample["cloud_alpha1_current"]/np.sqrt(2))
    np.testing.assert_allclose(flyby._flyby_rates(rescaled, (10.,))[0], rates[2], atol=0.)
    with pytest.raises(ValueError):
        flyby._flyby_rates(sample, (0.,))


def test_211_regrowth_matches_supplement():
    for alpha, expected in ((.02, 2.3e8), (.03, 6.6e6)):
        mu = mu_f(alpha, 100.)
        assert flyby._regrowth_time(mu, alpha, .7) == pytest.approx(expected, rel=.01)
        assert np.isinf(flyby._regrowth_time(mu, alpha, .01))


def test_flyby_counts_are_a_mixture_over_hosts():
    s = dict(mu=1.e-13, radii=np.array([10.]), rates=np.array([[1.e-9, 1.e-8]]),
             age=np.array([1.e8, 2.e9]), onset=np.array([1.e5, 1.e9]), t180=np.array([2.e5, 3.e9]),
             batch=np.arange(2), batches=2, intrinsic=np.array([1., 3.]), joint=np.array([1., 0.]))
    expected = s["rates"][0]*(s["age"]-s["onset"])
    p = flyby.flyby_summary(s, "intrinsic", 10.)
    wt = s["intrinsic"]
    assert p["since_onset"] == pytest.approx(np.average(poisson.sf(0, expected), weights=wt))
    assert p["two_or_more"] == pytest.approx(np.average(poisson.sf(1, expected), weights=wt))
    assert p["since_birth"] > p["since_onset"] > p["during_growth"]
    assert p["since_180"] == pytest.approx(.25*poisson.sf(0, (1.e8-2.e5)*1.e-9))
    assert flyby.flyby_summary(s, "joint", 10.)["since_onset"] == pytest.approx(
        poisson.sf(0, expected[0]))
    bins = flyby.flyby_counts(s, "intrinsic", 10.)
    assert np.all(bins >= 0.)
    assert bins.sum() == pytest.approx(1.)
    assert bins[1:].sum() == pytest.approx(p["since_onset"])
    assert bins[2:].sum() == pytest.approx(p["two_or_more"])
    assert bins[-1] == pytest.approx(np.average(poisson.sf(99, expected), weights=wt), abs=0.)
    with pytest.raises(ValueError, match="cutoff"):
        flyby.flyby_summary(s, "intrinsic", 4.)
    fig = plot_third_body.plot_flyby_histograms([s, dict(s, mu=5.e-14)])
    try:
        fig.canvas.draw()
        assert len(fig.axes) == 4
        np.testing.assert_allclose([b.get_height() for b in fig.axes[1].patches], 100*bins)
    finally:
        plt.close(fig)


def test_wide_cut_histogram_keeps_short_waits():
    s = dict(mu=5.e-14, radii=np.array([10., 30.]), rates=np.array([[1./440.], [1./50.]]),
             age=np.array([1.e9]), onset=np.array([1.e6]), t180=np.array([2.e6]),
             batch=np.array([0]), batches=2, intrinsic=np.ones(1))
    fig = plot_third_body.plot_flyby_histograms([s], radius=30.)
    try:
        assert fig.axes[0].get_xlim()[0] <= np.log10(50.)
        assert fig.axes[1].patches[-1].get_height() == pytest.approx(100.)
    finally:
        plt.close(fig)


def test_growth_clock_finds_known_log_age_crossing():
    # q_211=1e-5 at 1e5 yr on a grid linear in ln(t), ln(q).
    mu = 1.e-13
    log_tau = np.log(mu*1.e-9*flyby.YR_GEV_INV*np.array([1., 1.e10]))
    grid = np.tile(np.log([1.e-8, 1.e-2]), (2, 2, 2, 1))
    qc = (np.log([.01, .04]), np.log([1.e18, 1.e19]), np.array([.1, .9]),
          None, grid, None, grid, 1.e-30, log_tau)
    alpha, spin = np.array([.02]), np.array([.7])
    onset = flyby._growth_times(np.array([1.e9]), alpha, spin, mu, qc)
    assert onset[0] == pytest.approx(1.e5, rel=2.e-6)
    with pytest.raises(ValueError, match="bracketed"):
        flyby._growth_times(np.array([1.e4]), alpha, spin, mu, qc)
