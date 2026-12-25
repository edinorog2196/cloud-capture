"""Kernel normalization, permanent losses, secondary spin budget and rate ratios."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.special import roots_legendre

from cloud_capture import flyby_depletion as dep, plot_third_body as plots


def test_mark_sampling_and_parabolic_support():
    lo, hi, w2 = 30., 2000., 1.e-5
    for u in [0., .1, .9, 1.]:
        r = dep._sample_rho(lo, hi, w2, u)
        assert (r-lo)*(r+lo+2./w2) == pytest.approx(u*(hi-lo)*(hi+lo+2./w2), abs=1.e-7)
    mass = np.array([10., 100.])
    params = (70., .04, .001, mass, np.ones(2)*1.e7, np.array([1.]),
              np.ones((2, 2, 1)), np.array([10., 30.]))
    cdf, _, upper, total = dep._mark_cdf(*params, .1)
    assert cdf[0] == cdf[1] == total[1] > total[0] > 0.
    assert upper[0]*1.e-6 <= .1
    assert dep._mark_cdf(*params, .1, np.inf)[-1][1] > total[1]
    assert dep._mark_cdf(*params, .0001)[-1][1] < total[1]


def test_secondary_cannot_grow_without_seed_or_reuse_spin():
    assert dep._grow_secondary(0., .01, 8.) == (0., .01)
    assert dep._grow_secondary(.002, 0., 20.) == (.002, 0.)
    q, left = dep._grow_secondary(.002, .01, 2.)
    assert q+left == pytest.approx(.012)
    assert q > .002
    final, remaining = dep._grow_secondary(q*.2, left, 1.e4)
    assert remaining == pytest.approx(0.)
    assert final == pytest.approx(q*.2+left)


def _one_history(p_mass, energy=0., extend=False):
    # One event at a deterministic time and pericenter, no subsequent passage.
    class Draw:
        times = iter([.5, 2.])

        def random(self):
            return .5

        def exponential(self):
            return next(self.times)

    response = np.ones((1, 1, 2, 4))*np.array([.01, p_mass, .01, energy])
    axis = np.log([.1, 100.])
    grid = (np.array([1.]), np.array([1.]), axis, response, axis, response)
    return dep._apply_history.py_func(
        Draw(), 1., 1., np.array([.02, .02]), 60., .05, .001, 1.e-13, grid,
        np.ones(1), np.array([800.]), np.array([820.]),
        (np.array([60.]), np.array([1.])), np.array([1., 10.]), extend, False)


def test_irreversible_211_split_assisted_capture_and_unsupported_passages():
    a, b = _one_history(.04)
    assert a[0] == 1.  # Nested smaller pericenter cut misses the passage.
    np.testing.assert_allclose(b[:3], [.95, .99, .0002])
    assert b[8] == pytest.approx(.01)
    assert b[6] == 1.
    captured = _one_history(.04, energy=-.1)[1]
    assert captured[7] == 1. and captured[0] == 1.
    untrusted = _one_history(.3)[1]
    assert untrusted[5] == 1. and untrusted[0] == 1.
    assert .69 < _one_history(.3, extend=True)[1, 0] < 1.
    assert dep._probability_scale(.1, True) == 1.
    assert dep._probability_scale(10., True)*10. <= 1.


def test_final_capture_reweights_only_the_extra_squared_speed():
    z, w = roots_legendre(4)
    args = .35, .06, (1.+z)/2., w/2.
    gw, full = .12, 3.
    den = dep._velocity_weight(full, *args)
    assert dep._capture_ratio(1., gw, full, *args, den) == 1.
    assert dep._capture_ratio(.01, gw, gw, *args, den) == 1.
    # Cap only *after* scaling the physical upper speed.
    assert dep._capture_ratio(.5, gw, full, *args, den) == pytest.approx(1.)
    assert dep._capture_ratio(0., gw, full, *args, den) == pytest.approx(
        dep._velocity_weight(gw, *args)/den)
    count, norm = dep._replicas(np.array([1., 3., 2.]), np.array([0, 0, 1]), 2, 100,
                                np.random.default_rng(42))
    np.testing.assert_array_equal(count, [25, 75, 100])
    np.testing.assert_array_equal(norm, [4., 2.])


def test_depletion_plot():
    cases = [dict(mu=mu, radius=r, loss211=.025, ionized=.01, depleted=.02, depleted_se=.001)
             for mu in [1.e-13, 5.e-14] for r in (10., 30.)]
    fig = plots.plot_flyby_depletion(dict(fiducial=cases, strong=cases))
    try:
        fig.canvas.draw()
        assert len(fig.axes[0].patches) == 8
        assert len(fig.axes[1].containers) == 2
    finally:
        plt.close(fig)
