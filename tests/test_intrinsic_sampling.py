"""Validate quadrature and the default and legacy rate-sampling interfaces."""

import pytest

pytestmark = pytest.mark.requires_data
import numpy as np
from scipy.integrate import quad
import fast_rates as rates
from rate_numerics import relative_speed_kernel, histogram_sampling_diagnostics


@pytest.mark.parametrize("nodes", [4, 8, 32])
@pytest.mark.parametrize("p1,p2", [(0.,0.),(.025,.5),(.5,.5),(.1,.9)])
@pytest.mark.parametrize("upper", [1e-5,.01,.7,1.1,2.])
def test_speed_marginalization(p1,p2,upper,nodes):
    x,w=np.polynomial.legendre.leggauss(nodes)
    actual=rates._integrated_capture_speed(1e-7,upper,p1,p2,(x+1)/2,w/2)
    expected=quad(lambda v: relative_speed_kernel(v,p1,p2)/v,
                  1e-7,upper,points=[1.] if upper>1 else None,
                  epsabs=1e-18,epsrel=1e-8)[0]
    np.testing.assert_allclose(actual,expected,rtol=3e-5 if nodes == 4 else 1e-6,atol=1e-20)


def test_requires_complete_strata_and_no_detector_volume():
    with pytest.raises(ValueError,match="intrinsic-only"):
        rates.merger_rate_tot(detection_volume=True)
    with pytest.raises(ValueError,match="mass_strata"):
        rates.merger_rate_tot(n=1010,n_batches=10)
    with pytest.raises(ValueError,match="velocity_nodes"):
        rates.merger_rate_tot(n=1000,n_batches=10,velocity_nodes=0)


def test_batch_diagnostics_integrate_to_total():
    samples=dict(q=np.tile([.1,.8],4),merger_weight=np.arange(1.,9.),
                 valid=np.ones(8,bool),batch_id=np.repeat(np.arange(4),2))
    d=histogram_sampling_diagnostics(samples,"q",[0,.5,1.])
    np.testing.assert_allclose(np.sum(d["rate"]*.5),4.5)
    expected=np.std(np.array([[1,2],[3,4],[5,6],[7,8]]),axis=0,ddof=1)/2
    np.testing.assert_allclose(d["stderr"],expected)


def test_detector_importance_constant_volume_and_batch_errors(rate_execution):
    """A constant selection volume must scale every draw and batch exactly."""
    from numba import get_num_threads, set_num_threads
    from rate_numerics import seed_monte_carlo
    previous = get_num_threads()
    try:
        set_num_threads(1)
        seed_monte_carlo(109)
        volume = 12345.
        table = (np.array([8.,250.]), np.array([.001,1.]),
                 np.array([8.,1e4]), np.full((2,2,2), volume),
                 np.full((2,2,2), 100.))
        distance = (np.array([8.,400.]), np.array([8.,1e4]), np.full((2,2),1e4))
        estimate, samples = rates.detection_rate_tot(
            n=400, n_batches=4, return_samples=True,
            detection_volume=True, cosmological_volume=True, cloud=False,
            Vdet_cosmo_tab_data=table, dL2_tab_data=distance,
            MBH_MIN=5., MBH_MAX=100., e0=.99, e_goal=.03)
        valid = samples['valid']
        np.testing.assert_allclose(samples['detection_weight'][valid],
                                   volume*samples['merger_weight'][valid], rtol=2e-12)
        np.testing.assert_allclose(estimate.mean.rate, volume*estimate.mean.rate_merger,
                                   rtol=2e-12)
        np.testing.assert_allclose(estimate.stderr.rate, volume*estimate.stderr.rate_merger,
                                   rtol=2e-12)
        assert 0 <= estimate.mean.eccentric_rate <= estimate.mean.rate
        assert np.all(np.isnan(samples['wbar'][valid]))
    finally:
        set_num_threads(previous)


def test_canonical_defaults_and_legacy_names():
    import inspect
    from run_detection_rate_task import bound_rate_parameters
    for function in (rates.detection_rate_tot, rates.merger_rate_tot):
        signature = inspect.signature(function)
        assert signature.parameters['n'].default == 1_000_000
        assert signature.parameters['n_batches'].default == 20
        assert signature.parameters['velocity_nodes'].default == 4
        assert signature.parameters['mass_strata'].default == 10
    parameters = bound_rate_parameters(dict(n=1_000_000, MBH_MAX=100.))
    assert parameters['velocity_nodes'] == 4
    assert parameters['mass_strata'] == 10
    assert parameters['MBH_MAX'] == 100.
    assert 'parameters' not in parameters  # Preserve the full physical signature.
    assert inspect.signature(rates.detection_rate_tot_legacy).parameters['n_batches'].default == 1
    assert callable(rates.merger_rate_tot_legacy)


def test_production_entrypoints_select_four_node_kernel(monkeypatch):
    """Trace the real public dispatchers without recomputing a rate integral."""
    import run_detection_rate_task as worker
    calls = []

    def record_kernel(**parameters):
        calls.append(parameters)
        return rates.DetectionRateResult(*np.zeros(len(rates.DetectionRateResult._fields))), np.empty((0, len(rates.DETECTION_SAMPLE_FIELDS)))

    monkeypatch.setattr(rates, '_detection_rate_tot_single', record_kernel)
    assert worker.detection_rate_tot is rates.detection_rate_tot
    for function in (worker.detection_rate_tot, rates.merger_rate_tot):
        calls.clear()
        estimate = function(n=2000, detection_volume=False, population_model='fixed')
        assert estimate.n_batches == 20 and len(calls) == 20
        assert all(p['n'] == 100 and p['importance_sampling'] for p in calls)
        assert all(len(p['velocity_nodes']) == 4 and p['mass_strata'] == 10 for p in calls)
        for p in calls:
            np.testing.assert_allclose(p['velocity_weights'].sum(), 1.)
    calls.clear()
    rates.detection_rate_tot_legacy(n=200, detection_volume=False, population_model='fixed')
    assert len(calls) == 1 and not calls[0]['importance_sampling']
