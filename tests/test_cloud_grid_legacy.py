"""Legacy generation and reader round trips without installed input tables."""
import numpy as np
import pytest

import cloud_grid_legacy as legacy
from cloud_qc import load_cloud_qc_table, cloud_state_from_table


def test_generated_table_preserves_modes_cutoffs_and_reader(tmp_path):
    path = tmp_path / "legacy.npz"
    diagnostics = legacy.generate_table(
        path, alpha=[.08, .1], f_GeV=[1e19, 1e18], chi=[.9, .01],
        t_range_yr=(.01, 1e6), time_points=24, progress=False)
    assert np.all(diagnostics["valid_case"])
    with np.load(path, allow_pickle=False) as data:
        rows, results = data["parameter_table"], data["results"]
        assert data["result_columns"].tolist() == ["eps211", "eps322", "a_st", "alpha"]
        assert rows.shape == (8, 3)
        assert np.all(data["ode_backend"] == np.where(rows[:, 2] == .01, "skipped", "solve_ivp/LSODA"))
        for i, (alpha, _, spin) in enumerate(rows):
            end = data["case_last_time_index"][i]
            assert data["mu_times"][end] == data["case_tau_max"][i]
            assert np.all(np.isnan(results[i, end+1:]))
            if spin == .01:
                np.testing.assert_allclose(results[i, :end+1, :2], 0)
                np.testing.assert_allclose(results[i, :end+1, 2], spin)
                np.testing.assert_allclose(results[i, :end+1, 3], alpha)
            else:
                # A growing, evolving cloud, not just a saved seed.
                assert np.nanmax(alpha * results[i, :, 0]) > 1e-4
                assert np.nanmin(results[i, :, 3]) < alpha
                assert np.nanmax(alpha * results[i, :, :2].sum(axis=1)) <= .1 * (1+1e-8)
    table = load_cloud_qc_table(path)
    assert table.failed_rows_filled == 0
    state = cloud_state_from_table(
        1., legacy.mu_f(.08, 5.), .08, 1e19, .01,
        table.log_alpha_axis, table.log_f_axis, table.chi_axis,
        table.log_tau_axis, table.alpha_grid, table.chi_grid)
    np.testing.assert_allclose(state[:2], [.08, .01])
    assert state[2]
    with pytest.raises(FileExistsError):
        legacy.generate_table(path)


def test_single_active_mode_and_physical_stop():
    # Spin between the 211 and 322 thresholds: only 322 may grow.
    tau = np.geomspace(1e5, 1e12, 24)
    result, info = legacy.solve_parameter_table(
        [[.1, 1e19, .3]], tau, progress=False, return_diagnostics=True)
    assert not info["superradiant_211"][0] and info["superradiant_322"][0]
    assert info["valid_case"][0]
    assert np.all(result[0, :, 0] == 0)
    # Low cap terminates an active trajectory: preserve NaNs after the stop.
    tau = np.geomspace(1e5, 1e16, 60)
    result, info = legacy.solve_parameter_table(
        [[.1, 1e19, .9]], tau, qc_max=1e-4, progress=False, return_diagnostics=True)
    assert info["physical_limit_reached"][0] and info["valid_case"][0]
    assert info["stop_reason"][0] == "qc_max"
    assert np.isnan(result[0, -1]).all()
    assert np.nanmax(.1 * result[0, :, :2].sum(axis=1)) <= 1e-4 * (1+1e-8)


def test_failed_solver_is_retried_and_not_saved_as_zero(monkeypatch):
    methods = []

    def fail(*args, **kwargs):
        methods.append(kwargs["method"])
        raise RuntimeError("integration failed")

    monkeypatch.setattr(legacy, "solve_draft_two_level", fail)
    result, info = legacy.solve_parameter_table(
        [[.1, 1e19, .9]], [1., 2.], progress=False, return_diagnostics=True)
    assert methods == ["LSODA", "Radau"]
    assert info["solver_retried"][0] and not info["valid_case"][0]
    assert np.isnan(result).all()
    assert "integration failed" in info["message"][0]


@pytest.mark.parametrize("kwargs", [dict(alpha=[.1, np.nan]), dict(chi=[.1, 1.]),
    dict(f_GeV=[1e19, 1e19]), dict(t_range_yr=(1., np.inf)), dict(time_points=1)])
def test_invalid_grid_rejected_before_solving(tmp_path, kwargs):
    with pytest.raises(ValueError):
        legacy.generate_table(tmp_path / "invalid.npz", **kwargs)
    assert not (tmp_path / "invalid.npz").exists()


def test_conservative_fluxes_recover_direct_horizon_mass_and_spin_balance():
    from cloud_evolution import _conservative_two_level_flux

    ai, chi_i = .11, .94
    eps_initial = np.array([1e-4, 2e-4])
    eps = np.array([.16, .021])
    lost_energy, lost_angular = .03, .06
    j_initial = chi_i + eps_initial @ [1., 2.]
    state = np.r_[np.log(eps), lost_energy, lost_angular]
    quartic = (1.22e19 / 3e17)**4
    flux = _conservative_two_level_flux(
        0., state, ai, eps_initial.sum(), j_initial, quartic, True, True,
    )
    mass = 1 + ai * (eps_initial.sum() - eps.sum() - lost_energy)
    chi = (j_initial - eps @ [1., 2.] - lost_angular) / mass**2
    alpha = ai * mass
    r_plus = 1 + np.sqrt(1 - chi**2)
    sr = np.array([.04 * alpha**8 * (chi - 2 * alpha * r_plus),
                   8e-5 * alpha**12 * (chi - alpha * r_plus)]) * eps
    horizon = 4e-7 * alpha**11 * quartic * r_plus * eps[0]**2 * eps[1]
    occupation_change = flux[:2] * eps
    mass_change = -ai * (occupation_change.sum() + flux[2])
    angular_change = -(occupation_change @ [1., 2.] + flux[3])
    np.testing.assert_allclose(mass_change, ai * (horizon - sr.sum()), rtol=1e-12)
    np.testing.assert_allclose(angular_change, -(sr @ [1., 2.]), rtol=1e-12)
    np.testing.assert_allclose(ai * mass_change / alpha,
                               ai**2 / alpha * (horizon - sr.sum()), rtol=1e-12)


def test_conservative_complex_step_jacobian_matches_rhs():
    from cloud_evolution import _conservative_two_level_flux, _conservative_two_level_jacobian

    state = np.r_[np.log([.16, .021]), .03, .06]
    direction = np.array([.2, -.5, .1, .4])
    parameters = (.11, .0003, .9405, (1.22e19 / 3e17)**4, True, True)
    step = 1e-5
    forward = _conservative_two_level_flux(7., state + step * direction, *parameters)
    backward = _conservative_two_level_flux(7., state - step * direction, *parameters)
    jacobian = _conservative_two_level_jacobian(7., state, *parameters)
    np.testing.assert_allclose(jacobian @ direction, (forward - backward) / (2 * step), rtol=1e-8)


def test_conservative_late_322_agrees_across_stiff_methods():
    from cloud_evolution import solve_conservative_two_level, solve_verified_two_level

    ai, chi, mass, f = .1, .998, 20., 1e19
    initial = np.array([-100., -100., np.log(ai), np.log(chi)])
    years = np.array([.01, 10., 100., 1e6, 1e8, 1e9, 1e10])
    log_times = np.log(years * legacy.mu_f(ai, mass) * 1e-9 * legacy.yr)
    default, verification = solve_verified_two_level(initial, log_times, f)
    assert verification["message"] == "Integration successful."
    assert verification["backend"] == "conservative/LSODA+BDF"
    outputs = []
    for method in ("LSODA", "Radau", "BDF"):
        solution, info = solve_conservative_two_level(
            initial, log_times, f, method=method, max_step=.04, rtol=1e-9)
        assert info["message"] == "Integration successful."
        outputs.append(np.exp(solution))
    for curve in [np.exp(default), *outputs]:
        assert np.all(curve[-2:, 1] > curve[-2:, 0])
        np.testing.assert_allclose(ai**2 * curve[-2:, 1] / curve[-2:, 2],
                                   [.00849058, .00849058], rtol=2e-4)
        np.testing.assert_allclose(curve[-2:, 2] / ai, .9236706, rtol=2e-5)


def test_unverified_trajectory_is_rejected(monkeypatch):
    import cloud_evolution

    initial = [-100., -100., np.log(.1), np.log(.9)]

    def disagree(initial, times, f, *, method, **opts):
        out = np.tile(initial, (2, 1))
        out[-1, 0] = np.log(.01 if method == "LSODA" else .02)
        return out, dict(message="Integration successful.", stop_reason="final time",
                         valid_output_count=2, event_log_time=np.nan,
                         nfe=np.array([1]), nje=np.array([0]), backend=method)

    monkeypatch.setattr(cloud_evolution, "solve_conservative_two_level", disagree)
    values, info = cloud_evolution.solve_verified_two_level(initial, [1., 5.], 1e19)
    assert np.isnan(values).all()
    assert info["valid_output_count"] == 0
    assert info["stop_reason"] == "convergence_failure"


def test_conservative_serial_table_uses_physical_fraction(tmp_path):
    from cloud_qc import qc

    path = tmp_path / "conservative.npz"
    diagnostics = legacy.generate_table(
        path, model="legacy", alpha=[.08, .1], f_GeV=[1e19, 1e18], chi=[.9, .01],
        t_range_yr=(.01, 1e6), time_points=24, progress=False,
    )
    assert np.all(diagnostics["valid_case"])
    with np.load(path, allow_pickle=False) as data:
        assert str(data["cloud_model"]) == "legacy"
        assert int(data["cloud_model_version"]) == 2
        assert str(data["eps_convention"]) == "N/(G*M_initial^2)"
        row = data["results"][0]
        times = data["mu_times"] / (data["case_mu_eV"][0] * 1e-9 * legacy.yr)
        index = int(np.nanargmax(row[:, 0]))
    actual = qc(times[index], .9, .08, 1e19, mode=211, filename=path)
    np.testing.assert_allclose(actual, .08**2 * row[index, 0] / row[index, 3], rtol=1e-6)
    with pytest.raises(ValueError, match="conservative legacy model"):
        load_cloud_qc_table(path)
