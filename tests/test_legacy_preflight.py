"""Conservative legacy regressions at the production age and parameters."""

import numpy as np
import pytest

import cloud_evolution
import cloud_grid
import cloud_grid_legacy


@pytest.fixture
def production_legacy_row(tmp_path):
    manifest = cloud_grid.prepare(tmp_path, model="legacy")
    assert len(manifest["mu_times"]) == 604
    assert manifest["t_range_yr"][1] == 15.e9
    # Reuse the established strong-coupling benchmark with the new time axis.
    return .2, 3.1622776601683795e15, .998, manifest["mu_times"]


def test_strong_coupling_reaches_last_production_knot(production_legacy_row):
    alpha, f_GeV, chi, mu_times = production_legacy_row
    values, details = cloud_grid_legacy.solve_parameter_table(
        [[alpha, f_GeV, chi]], mu_times, model="legacy", progress=False,
        return_diagnostics=True, return_adaptive_samples=True)
    assert details["valid_case"][0] and not details["solver_retried"][0]
    assert details["backend"][0] == "conservative/Radau+Radau"
    assert details["stop_reason"][0] == "final time"
    assert np.isfinite(values).all()
    qc = alpha**2 * values[0, :, :2] / values[0, :, 3, None]
    assert np.all(qc >= 0) and np.all(qc.sum(axis=1) < .1)
    # 15 Gyr endpoint, cross-checked with Radau at rtol=2e-10 and max_step=.025.
    np.testing.assert_allclose(values[0, -1, 1:], [8.13132682e-5, .368889888, .191186852],
                               rtol=2e-5)
    tau, eps_211, eps_322, spin, alpha_at_step = details["adaptive_samples"][0].T
    assert np.all(np.diff(tau) > 0) and mu_times[0] < tau[0] < tau[-1] < mu_times[-1]
    assert np.all((spin > 0) & (spin < 1))
    q_steps = alpha**2 * (eps_211 + eps_322) / alpha_at_step
    assert 0 < q_steps.max() < .1


def test_strong_coupling_verifies_physical_event_on_production_knots(production_legacy_row):
    alpha, f_GeV, chi, mu_times = production_legacy_row
    qc_max = 1e-5
    values, details = cloud_grid_legacy.solve_parameter_table(
        [[alpha, f_GeV, chi]], mu_times, model="legacy", qc_max=qc_max,
        progress=False, return_diagnostics=True, return_adaptive_samples=True)
    assert details["valid_case"][0]
    assert details["backend"][0] == "conservative/Radau+Radau"
    assert details["physical_limit_reached"][0]
    assert details["stop_reason"][0] == "qc_max"
    prefix = np.isfinite(values[0]).all(axis=1)
    assert 1 < prefix.sum() < len(mu_times)
    assert prefix.tolist() == [True] * prefix.sum() + [False] * (~prefix).sum()
    assert np.isnan(values[0, ~prefix]).all()
    eps_211, eps_322, _, alpha_at_knot = values[0, prefix].T
    assert np.all(alpha**2 * (eps_211 + eps_322) / alpha_at_knot <= qc_max)
    tau, eps_211, eps_322, _, alpha_at_step = details["adaptive_samples"][0].T
    assert tau[-1] < mu_times[prefix.sum()]
    assert np.all(alpha**2 * (eps_211 + eps_322) / alpha_at_step <= qc_max)


@pytest.mark.parametrize("active", [(True, True), (True, False), (False, True)])
def test_legacy_events_recompute_at_same_time_when_state_changes(monkeypatch, active):
    initial = np.log([.001, .002, .1, .9])

    class Checked(Exception):
        pass

    def inspect_events(rhs, span, state, *, events, **options):
        assert len(events) == 4
        assert all(event.terminal and event.direction == -1 for event in events)
        for values in ((.03, .02, .01, .02), (.06, .01, .02, .04)):
            # Reuse the same array and time as can happen during root finding.
            state[:] = [np.log(values[0]), np.log(values[1]), *values[2:]]
            delta = (np.array(values[:2]) - [.001, .002]) * active
            mass = 1. - .1 * (delta.sum() + values[2])
            spin = (.9 - delta @ [1., 2.] - values[3]) / mass**2
            q = .1 * (np.array(values[:2]) @ active) / mass
            np.testing.assert_allclose([event(4., state) for event in events],
                                       [.1-q, spin, 1.-spin, mass-.65], atol=1.e-15, rtol=0.)
        raise Checked

    monkeypatch.setattr(cloud_evolution, "solve_ivp", inspect_events)
    with pytest.raises(Checked):
        cloud_evolution.solve_conservative_two_level(initial, [1., 4.], 1.e18, *active)


def test_stiff_retry_requires_agreement_of_refined_trajectories(monkeypatch):
    initial = np.array([-100., -100., np.log(.2), np.log(.998)])
    attempts = []

    def trajectory(initial, times, f_GeV, *, method, max_step, rtol=3e-8, **options):
        assert method == "Radau" and options["use_jacobian"]
        attempts.append((rtol, max_step))
        values = np.tile(initial, (len(times), 1))
        values[-1, 3] = np.log(.36 if rtol > 1e-8 else .37)
        return values, dict(
            message="Integration successful.", backend="conservative/Radau",
            nfe=np.array([5]), nje=np.array([1]), valid_output_count=len(times),
            stop_reason="final time", event_log_time=np.nan,
        )

    monkeypatch.setattr(cloud_evolution, "solve_conservative_two_level", trajectory)
    values, info = cloud_evolution.solve_verified_two_level(
        initial, [0., 1.], 1e17, extended_work=True)
    np.testing.assert_allclose(attempts, [(3e-8, .08), (1e-8, .04), (1e-9, .02)],
                               rtol=1e-14, atol=0)
    assert info["message"] == "Integration successful."
    assert info["backend"] == "conservative/Radau+Radau"
    assert info["nfe"][0] == 15
    assert np.exp(values[-1, 3]) == pytest.approx(.37)


def test_adaptive_states_must_agree_with_check_at_distinct_times(monkeypatch):
    initial = np.array([-100., -100., np.log(.2), np.log(.998)])
    calls = []

    def trajectory(initial, times, f_GeV, *, return_adaptive_samples, **options):
        calls.append(np.asarray(times))
        values = np.tile(initial, (len(times), 1))
        info = dict(message="Integration successful.", backend="conservative/Radau",
                    nfe=np.array([5]), nje=np.array([1]), valid_output_count=len(times),
                    stop_reason="final time", event_log_time=np.nan)
        if return_adaptive_samples:
            tau = np.exp(.5)
            info["adaptive_samples"] = np.array([
                [tau, .02, 0., .998, .2],
                [np.nextafter(tau, np.inf), .02, 0., .998, .2],
            ])
        return values, info

    monkeypatch.setattr(cloud_evolution, "solve_conservative_two_level", trajectory)
    values, info = cloud_evolution.solve_verified_two_level(
        initial, [0., 1.], 1e17, return_adaptive_samples=True)
    np.testing.assert_allclose(calls[1], [0., .5, 1.], rtol=1e-14, atol=0)
    assert info["stop_reason"] == "convergence_failure"
    assert info["valid_output_count"] == 0
    assert info["adaptive_samples"].shape == (0, 5)
    assert np.isnan(values).all()


def test_extended_work_limit_uses_tagged_half_step_check(monkeypatch):
    initial = np.array([-100., -100., np.log(.2), np.log(.998)])
    attempts = []

    def trajectory(initial, times, f_GeV, *, method, max_step, rtol=3e-8, **options):
        attempts.append((rtol, max_step))
        if rtol == 1e-8:
            raise cloud_evolution._ConservativeWorkLimit(method, 42)
        return np.tile(initial, (len(times), 1)), dict(
            message="Integration successful.", backend="conservative/Radau",
            nfe=np.array([5]), nje=np.array([1]), valid_output_count=len(times),
            stop_reason="final time", event_log_time=np.nan,
        )

    monkeypatch.setattr(cloud_evolution, "solve_conservative_two_level", trajectory)
    values, info = cloud_evolution.solve_verified_two_level(
        initial, [0., 1.], 1e17, extended_work=True)
    np.testing.assert_allclose(attempts, [(3e-8, .08), (1e-8, .04), (2e-8, .04)],
                               rtol=1e-14, atol=0)
    assert info["message"] == "Integration successful."
    assert info["backend"] == "conservative/Radau+Radau@2e-8"
    assert info["nfe"][0] == 52
    assert np.isfinite(values).all()
