"""Compiled cloud-state failures and depleted-state evolution, without stubs."""

import pytest

pytestmark = [pytest.mark.requires_data, pytest.mark.slow]

from pathlib import Path
import sys

import numpy as np
from numba import config, get_num_threads, set_num_threads

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fast_rates as rates
from cloud_qc import YR_GEV_INV


@pytest.fixture(autouse=True)
def two_workers_when_available():
    """Exercise the real prange counter reductions, including parallel runs."""
    previous = get_num_threads()
    set_num_threads(min(2, config.NUMBA_NUM_THREADS))
    yield
    set_num_threads(previous)


def physical_payload(*, cloud_fraction=.01, invalid_field=None):
    """Finite Cartesian coordinates and constant, directly interpolable states."""
    mu, age = 1e-13, 1e9
    log_alpha = np.log(np.array([.001, .3]))
    log_f = np.log(np.array([1e18, 1e20]))
    spin = np.array([.1, .9])
    log_tau_center = np.log(mu*1e-9*YR_GEV_INV*age)
    log_tau = np.array([log_tau_center-1.,log_tau_center+1.])
    shape = (2,2,2,2)
    floor = 1e-30
    # Match the actual physical-table loader's float32 grid payload.
    log_q211 = np.full(shape,np.log(max(cloud_fraction,floor)),dtype=np.float32)
    log_q322 = np.full(shape,np.log(floor),dtype=np.float32)
    mass_ratio = np.full(shape,.9,dtype=np.float32)
    spin_now = np.full(shape,.5,dtype=np.float32)
    if invalid_field == "mass_ratio":
        mass_ratio[:] = np.nan
    elif invalid_field == "cloud_fraction":
        log_q211[:] = np.nan
    return (log_alpha,log_f,spin,log_tau,log_q211,log_tau,log_q322,
            floor,log_tau,mass_ratio,spin_now,1)


def response_payload(*, energy=(0., 0.)):
    """A genuine one-orientation constant-energy kernel at each q endpoint."""
    yp = np.array([1e-8,1e6])
    q = np.array([.001,1.])
    data = [np.vstack((yp,np.full_like(yp,value),np.zeros_like(yp)))
            for value in energy]
    return q,data,np.array([0.]),.1


def physical_rate_kwargs(payload, response=None):
    # The narrow initial mass interval ensures every evolved host is lighter
    # than its companion: q_host>1 deterministically, without RNG patching.
    return dict(n=16,beta=1.,p0=.5,detection_volume=False,cloud=True,
                cloud_tab_data=response_payload() if response is None else response,
                cloud_qc_tab_data=payload,
                cloud_inclinations=np.array([0.]),require_p_low=True,
                integrate_spins=True,Xi_min=.6,Xi_max=.6,mu=1e-13,
                cloud_f_GeV=1e19,BH_age_distribution=rates.BH_AGE_FIXED,
                BH_age_yr=1e9,MBH_MIN=59.,MBH_MAX=61.)


def invoke_compiled(kind, payload):
    kwargs = physical_rate_kwargs(payload)
    if kind == "fixed":
        function = rates._detection_rate_Mtot_q_single
        result = function(119.,59./60.,**kwargs)
        assert function.nopython_signatures
        return result,None
    function = rates._detection_rate_tot_single
    result,catalog = function(collect_samples=True,**kwargs)
    assert function.nopython_signatures
    return result,catalog


def invoke_public_compiled(kind, payload, *, response=None, **policies):
    """Exercise public policy translation and the actual parallel Numba bodies."""
    kwargs = physical_rate_kwargs(payload,response)
    kwargs.update(policies)
    if kind == "fixed":
        estimate = rates.detection_rate_Mtot_q(119.,59./60.,**kwargs)
        assert rates._detection_rate_Mtot_q_single.nopython_signatures
        return estimate.mean,None
    estimate,samples = rates.detection_rate_tot_legacy(return_samples=True,**kwargs)
    assert rates._detection_rate_tot_single.nopython_signatures
    return estimate.mean,samples


@pytest.mark.parametrize("kind", ["fixed","total"])
@pytest.mark.parametrize("invalid_field", ["mass_ratio","cloud_fraction"])
def test_compiled_invalid_physical_grid_raises_instead_of_gw_fallback(kind,invalid_field):
    with pytest.raises(ValueError,match="Invalid cloud evolution state"):
        invoke_compiled(kind,physical_payload(invalid_field=invalid_field))


@pytest.mark.parametrize("kind", ["fixed","total"])
def test_compiled_unsupported_cloud_host_ratio_raises_after_parallel_loop(kind):
    # Actual valid interpolation gives a 10% lighter host with a surviving cloud.
    # Its q>1 is outside the provided response grid for every attempted sample.
    with pytest.raises(ValueError,match="outside response-table coverage"):
        invoke_compiled(kind,physical_payload(cloud_fraction=.01))


@pytest.mark.parametrize("kind", ["fixed","total"])
def test_compiled_valid_depleted_cloud_retains_evolved_mass_without_response_veto(kind):
    result,catalog = invoke_compiled(kind,physical_payload(cloud_fraction=0.))
    assert np.isfinite(result.rate_merger) and result.rate_merger > 0.
    assert result.acceptance > 0.
    if catalog is not None:
        samples = {name:catalog[:,index]
                   for index,name in enumerate(rates.DETECTION_SAMPLE_FIELDS)}
        np.testing.assert_allclose(samples["cloud_host_mass"],float(np.float32(.9))*samples["M1_initial"],rtol=2e-13)
        np.testing.assert_array_equal(samples["M1"],samples["M2_initial"])
        np.testing.assert_allclose(samples["M2"],samples["cloud_host_mass"],rtol=2e-13)
        assert np.all(samples["cloud_host_q"]>1.)
        assert np.all(samples["q"]<1.)
        assert np.all(samples["qc1"]==0.)


@pytest.mark.parametrize("kind", ["fixed","total"])
@pytest.mark.parametrize("invalid_field", ["mass_ratio","cloud_fraction"])
@pytest.mark.parametrize("explicit_policy", [False, True])
def test_public_gw_only_policy_retains_initial_mass_and_marks_fallback(kind,invalid_field,explicit_policy):
    result,samples = invoke_public_compiled(
        kind,physical_payload(invalid_field=invalid_field),
        **({"invalid_cloud_state_policy": "gw_only"} if explicit_policy else {}),
    )
    assert np.all(np.isfinite(result))
    assert result.rate_merger > 0. and result.acceptance > 0.
    if samples is not None:
        np.testing.assert_array_equal(samples["cloud_state_fallback"],1.)
        np.testing.assert_array_equal(samples["cloud_response_q_extrapolated"],0.)
        np.testing.assert_array_equal(samples["cloud_host_mass"],samples["M1_initial"])
        np.testing.assert_array_equal(samples["M1"],samples["M1_initial"])
        np.testing.assert_array_equal(samples["M2"],samples["M2_initial"])
        np.testing.assert_array_equal(samples["cloud_alpha1_current"],samples["cloud_alpha1"])
        for field in ("qc1","qc211_1","qc322_1","cloud_mode_1"):
            np.testing.assert_array_equal(samples[field],0.)
        valid = samples["valid"].astype(bool)
        assert np.any(valid)
        np.testing.assert_allclose(
            samples["wbar_max_phys"][valid],
            samples["wmax_GW"][valid]/samples["vmax"][valid],rtol=2e-13,
        )


@pytest.mark.parametrize("kind", ["fixed","total"])
@pytest.mark.parametrize("explicit_policy", [False, True])
def test_public_nearest_policy_uses_boundary_response_and_marks_extrapolation(kind,explicit_policy):
    # Distinct endpoint kernels ensure the q>1 policy uses the upper response,
    # rather than dropping the cloud or accidentally selecting the lower table.
    result,samples = invoke_public_compiled(
        kind,physical_payload(),response=response_payload(energy=(-3.,-1.)),
        **({"cloud_response_q_policy": "nearest"} if explicit_policy else {}),
    )
    assert np.all(np.isfinite(result))
    assert result.rate_merger > 0. and result.acceptance > 0.
    if samples is not None:
        np.testing.assert_array_equal(samples["cloud_state_fallback"],0.)
        np.testing.assert_array_equal(samples["cloud_response_q_extrapolated"],1.)
        np.testing.assert_allclose(samples["cloud_host_mass"],
                                   float(np.float32(.9))*samples["M1_initial"],rtol=2e-13)
        assert np.all(samples["cloud_host_q"]>1.)
        assert np.all(samples["q"]<1.)
        valid = samples["valid"].astype(bool)
        assert np.any(valid)
        q_host = samples["cloud_host_q"][valid]
        alpha = samples["cloud_alpha1_current"][valid]
        qc = samples["qc1"][valid]
        # Energy conservation: -DeltaE/M_host=qc*q_host^2*alpha^2
        # for K=-1, so the added squared relative speed is 2*qc*q*(1+q)*alpha^2.
        expected = np.sqrt(samples["wmax_GW"][valid]**2
                           +2.*qc*q_host*(1.+q_host)*alpha**2)/samples["vmax"][valid]
        np.testing.assert_allclose(samples["wbar_max_phys"][valid],expected,rtol=3e-13)
        assert np.all(samples["wbar_max_phys"][valid]
                      > samples["wmax_GW"][valid]/samples["vmax"][valid])


@pytest.mark.parametrize("kind", ["fixed","total"])
@pytest.mark.parametrize("failure", ["invalid_state","unsupported_q"])
@pytest.mark.parametrize("enable_other_policy", [False,True])
def test_public_strict_policy_is_not_disabled_by_other_policy(kind,failure,enable_other_policy):
    if failure == "invalid_state":
        payload = physical_payload(invalid_field="mass_ratio")
        policies = dict(invalid_cloud_state_policy="error",
                        cloud_response_q_policy="nearest" if enable_other_policy else "error")
        message = "Invalid cloud evolution state"
    else:
        payload = physical_payload()
        policies = dict(cloud_response_q_policy="error",
                        invalid_cloud_state_policy="gw_only" if enable_other_policy else "error")
        message = "outside response-table coverage"
    with pytest.raises(ValueError,match=message):
        invoke_public_compiled(kind,payload,**policies)


@pytest.mark.parametrize("kind", ["fixed","total"])
@pytest.mark.parametrize("policy,invalid_value", [
    ("invalid_cloud_state_policy","nearest"),
    ("invalid_cloud_state_policy",None),
    ("cloud_response_q_policy","gw_only"),
    ("cloud_response_q_policy",None),
])
def test_public_policy_validation_rejects_unknown_values(kind,policy,invalid_value):
    function = rates.detection_rate_Mtot_q if kind == "fixed" else rates.detection_rate_tot
    args = (119.,59./60.) if kind == "fixed" else ()
    with pytest.raises(ValueError,match=policy):
        function(*args,n=100,n_batches=1,detection_volume=False,**{policy:invalid_value})
