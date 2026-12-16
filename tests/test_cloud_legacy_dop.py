"""Checks for the compiled explicit stages and the legacy retry policy."""

import numpy as np
import pytest
from scipy.integrate import DOP853, solve_ivp

import cloud_evolution as evolution
import cloud_legacy_dop as dop


def _inputs():
    return [-100., -100., np.log(.14), np.log(.94)], np.linspace(5., 30., 700), 4.e18


def _solve(*, compiled_dop=False, max_nfev=100_000):
    return evolution.solve_conservative_two_level(
        *_inputs(), method="DOP853", max_step=.06, rtol=5.e-9, qc_max=.003,
        max_nfev=max_nfev, compiled_dop=compiled_dop, return_adaptive_samples=True,
    )


def test_compiled_trial_keeps_tableau_order_and_embedded_errors():
    rhs = evolution._conservative_two_level_flux
    args = (.14, .01, .94, 1.e9, True, True)
    state = np.array([-5., -6., 0., 0.])
    t, step = 18., .01
    atol, rtol = np.array([1.e-13, 1.e-13, 1.e-16, 1.e-16]), 1.e-11
    slope = rhs(t, state, *args)
    a, b, c, e3, e5 = DOP853.A, DOP853.B, DOP853.C, DOP853.E3, DOP853.E5
    stages = np.empty((len(c) + 1, len(state)))
    endpoint, derivative, error = dop._attempt(
        rhs, args, t, state, slope, step, atol, rtol, a, b, c, e3, e5, stages)
    bound_stages = np.empty_like(stages)
    bound = evolution._conservative_dop_attempt(
        args, t, state, slope, step, atol, rtol, a, b, c, e3, e5, bound_stages)
    np.testing.assert_array_equal(bound_stages, stages)
    for value, reference_value in zip(bound, (endpoint, derivative, error)):
        np.testing.assert_array_equal(value, reference_value)

    # Original allocating algorithm. Matrix multiplication may reassociate
    # the sums and change the next accepted step for an oscillating cloud.
    reference = [slope]

    def combine(weights):
        return sum((value * weight for value, weight in zip(reference, weights)), np.zeros_like(state))

    for i in range(1, len(c)):
        trial = state + step * combine(a[i, :i])
        reference.append(rhs(t + c[i] * step, trial, *args))
    expected = state + step * combine(b)
    reference.append(rhs(t + step, expected, *args))
    np.testing.assert_array_equal(stages, reference)
    np.testing.assert_array_equal(endpoint, expected)
    np.testing.assert_array_equal(derivative, reference[-1])
    scale = atol + rtol * np.maximum(np.abs(state), np.abs(expected))
    norm3, norm5 = (np.dot(vector, vector) for vector in (combine(e3) / scale, combine(e5) / scale))
    expected_error = step * norm5 / np.sqrt(len(state) * (norm5 + .01 * norm3))
    assert error == pytest.approx(expected_error, rel=1.e-14, abs=0.)


def test_dense_knots_match_native_scipy_exactly(monkeypatch):
    candidate, info = _solve(compiled_dop=True)
    monkeypatch.setattr(dop, "_LegacyDenseOutput", lambda source: source)
    reference, native_info = _solve(compiled_dop=True)
    np.testing.assert_array_equal(candidate, reference)
    for key in ("adaptive_samples", "event_log_time", "nfe"):
        np.testing.assert_array_equal(info[key], native_info[key])


@pytest.mark.parametrize("record", [True, False])
@pytest.mark.parametrize("stop", [True, False])
def test_grid_driver_preserves_step_trace_events_and_work(monkeypatch, record, stop):
    initial, _, f = _inputs()
    # Exercise multiple requested knots in one step and large intervals
    # without output. Include a terminal crossing between requested knots.
    times = np.r_[np.linspace(5., 5.1, 100), 8., 12., 30. if stop else 16.]
    options = dict(method="DOP853", compiled_dop=True, qc_max=.003,
                   return_adaptive_samples=record, max_step=.06, rtol=5.e-9)
    actual, info = evolution.solve_conservative_two_level(initial, times, f, **options)

    def scipy_driver(*args, event_values, record, **kwargs):
        return solve_ivp(*args, **kwargs)

    monkeypatch.setattr(dop, "solve_legacy_dop853", scipy_driver)
    expected, reference = evolution.solve_conservative_two_level(initial, times, f, **options)
    assert info["stop_reason"] == ("qc_max" if stop else "final time")
    np.testing.assert_array_equal(actual, expected)
    assert info.keys() == reference.keys()
    for key in info:
        np.testing.assert_array_equal(info[key], reference[key])


def test_unrecognized_event_contract_uses_scipy():
    def upward(t, y):
        return y[0] - .5

    upward.direction = 1
    upward.terminal = True
    solution = dop.solve_legacy_dop853(
        lambda t, y: np.ones_like(y), (0., 1.), [0.], method=DOP853, events=(upward,),
        t_eval=np.linspace(0., 1., 20), event_values=None)
    assert solution.status == 1
    assert solution.t_events[0][0] == pytest.approx(.5)


def test_compiled_dop853_matches_the_physical_stop_and_dense_solution():
    reference, reference_info = _solve()
    candidate, info = _solve(compiled_dop=True)
    assert info["backend"] == "conservative/DOP853-numba"
    assert info["stop_reason"] == reference_info["stop_reason"] == "qc_max"
    assert info["valid_output_count"] == reference_info["valid_output_count"]
    count = info["valid_output_count"]
    assert count < len(candidate)
    np.testing.assert_allclose(info["event_log_time"], reference_info["event_log_time"],
                               rtol=0., atol=5.e-8)
    np.testing.assert_allclose(candidate[:count], reference[:count], rtol=2.e-8, atol=1.e-7)
    assert np.isnan(candidate[count:]).all()
    assert np.all(np.diff(info["adaptive_samples"][:, 0]) > 0)


def test_compiled_dop853_enforces_the_rhs_budget():
    with pytest.raises(evolution._ConservativeWorkLimit) as caught:
        _solve(compiled_dop=True, max_nfev=40)
    assert 40 < caught.value.evaluations <= 52


def test_verified_retry_uses_a_refined_compiled_pair(monkeypatch):
    calls = []
    original = evolution.solve_conservative_two_level

    def observe(*args, **kwargs):
        calls.append((kwargs["compiled_dop"], kwargs["rtol"], kwargs["max_step"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(evolution, "solve_conservative_two_level", observe)
    _, info = evolution.solve_verified_two_level(
        *_inputs(), method="DOP853", qc_max=.003, extended_work=True,
        return_adaptive_samples=True,
    )
    assert info["message"] == "Integration successful."
    assert info["backend"] == "conservative/DOP853-numba+DOP853-numba"
    assert info["stop_reason"] == "qc_max"
    assert calls == [(True, 1.e-11, .04), (True, 5.e-13, .02)]


def test_subthreshold_modes_do_not_hide_a_material_total(monkeypatch):
    def stub_pair(initial_state, log_times, f_GeV, **kwargs):
        alpha_initial = np.exp(initial_state[2])
        eps = (7.e-6 if kwargs["rtol"] > 1.e-8 else 8.e-6) / alpha_initial
        output = np.tile(np.log([eps, eps, alpha_initial, .8]), (len(log_times), 1))
        return output, dict(message="Integration successful.", backend="conservative/LSODA",
                            event_log_time=np.nan, stop_reason="final time",
                            valid_output_count=len(log_times), nfe=np.array([1]), nje=np.array([0]))

    monkeypatch.setattr(evolution, "solve_conservative_two_level", stub_pair)
    _, info = evolution.solve_verified_two_level(*_inputs(), method="LSODA", extended_work=True)
    assert info["stop_reason"] == "convergence_failure"


def test_grid_retry_reports_the_complete_compiled_pair_name(tmp_path):
    import cloud_grid as grid

    config = grid.prepare(tmp_path, model="legacy", alpha=[.14], f_GeV=[5.e16],
                          chi=[.94], t_range_yr=(.01, 1000.), time_points=32,
                          options={"qc_max": .003})
    case = grid._case(config, 0)
    row = grid._solve_two_level_case("legacy", *case, grid._time_axis(config),
                                     config, extended_work=True)
    assert row["valid"]
    assert row["backend"] == "conservative/DOP853-numba+DOP853-numba"
