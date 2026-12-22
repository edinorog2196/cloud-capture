"""Corrected cloud regression checks for physical populations and stiff trials."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cloud_evolution as cloud


def test_corrected_solver_auto_selects_stiff_regime_and_honors_override():
    assert cloud.corrected_solver_method(.15, 1.e17) == 'stiff_radau'
    assert cloud.corrected_solver_method(.149, 1.e17) == 'Radau'
    assert cloud.corrected_solver_method(.2, 1.01e17) == 'LSODA'
    assert cloud.corrected_solver_method(.2, 1.e17, 'BDF') == 'BDF'


@pytest.mark.requires_data
def test_superradiance_conserves_angular_momentum_above_old_population_cap(monkeypatch):
    times = np.r_[np.geomspace(.01, 4.e8, 96), np.linspace(4.05e8, 4.5e8, 75)]
    options = dict(alpha_initial=.012772425905464882, chi_initial=.998,
                   mass_initial_msun=5., include_gw=False, include_sg=False,
                   t_years=times, rtol=1.e-8, atol=1.e-11)
    result = cloud.solve_cloud(**options)
    assert result['stop_reason'] == 'final_time'
    assert result['occupation'][0].max() > .89
    magnetic_numbers = np.array([level.m for level in cloud.a.LEVELS_33])
    total_j = result['chi'] * result['mass_ratio']**2 + magnetic_numbers @ result['occupation']
    np.testing.assert_allclose(total_j, total_j[0], rtol=0., atol=3.e-7)

    limit = .011
    real_integrator = cloud.solve_ivp
    event_states = []
    event_times = []
    def capture_event(*args, **kwargs):
        solution = real_integrator(*args, **kwargs)
        event_states.extend(solution.y_events[0])
        event_times.extend(solution.t_events[0])
        return solution

    monkeypatch.setattr(cloud, 'solve_ivp', capture_event)
    stopped = cloud.solve_cloud(**options, qc_max=limit, capture_samples=True)
    count = stopped['valid_output_count']
    assert stopped['stop_reason'] == 'qc_limit'
    assert 0 < count < len(times)
    assert len(event_states) == 1
    assert np.exp(event_states[0][0]) > .8
    event_population = np.exp(event_states[0][:-2])
    assert options['alpha_initial'] * event_population.sum() / event_states[0][-2] == pytest.approx(limit)
    assert stopped['qc_total'][count-1] <= limit
    assert result['qc_total'][count] > limit
    assert np.all(np.isnan(stopped['occupation'][:, count:]))
    accepted = stopped['adaptive_samples']
    assert accepted.ndim == 2 and accepted.shape[1] == 5 and len(accepted) > count
    assert np.isfinite(accepted).all() and np.all(np.diff(accepted[:, 0]) > 0.)
    mu_rate = stopped['mu_eV'] * cloud.a.eV_to_Hz
    assert accepted[0, 0] == pytest.approx(stopped['mu_times'][0])
    assert accepted[-1, 0] <= mu_rate * np.exp(event_times[0])
    np.testing.assert_allclose(accepted[0, 1:],
                               [*stopped['occupation'][:2, 0], .998, options['alpha_initial']])
    assert np.all(accepted[:, 1:3].sum(axis=1) * options['alpha_initial']**2 / accepted[:, 4] <= limit)


@pytest.mark.requires_data
def test_extreme_trial_state_has_finite_rhs_and_jacobian():
    network = cloud._network('full', 'mass_quadrupole')
    alpha = .2
    mu = cloud.a.mu_f(alpha, 5.) * cloud.a.eV_to_Hz
    seed = 1. / (cloud.a.GN_GEV * (5. * cloud.a.MSUN_GEV)**2)
    alpha_axis = np.array([.13, .205])
    spin_axis = np.array([1.e-7, .9999999])
    table = np.ones((2, 2, len(network[8])))
    parameters = np.array([alpha, mu, seed, 1.e9, 1., 1., 1., 1.])
    age = np.log(1.e11 * cloud.a.yr_to_sec)
    state = np.r_[np.resize([-1.e12, 1.e12], len(network[0])), 2000., 30000.]
    rhs = cloud._rhs(age, state, network, alpha_axis, spin_axis, table, parameters)
    jac = cloud._jacobian(age, state, network, alpha_axis, spin_axis, table, parameters)
    assert np.isfinite(rhs).all()
    assert np.isfinite(jac).all()
    np.testing.assert_array_equal(jac, 0.)


@pytest.mark.requires_data
def test_microscopic_population_coordinate_keeps_physical_decay_rate():
    network = cloud._network('two_level', 'mass_quadrupole')
    alpha, spin = .2, .01
    mu = cloud.a.mu_f(alpha, 5.) * cloud.a.eV_to_Hz
    seed = 1. / (cloud.a.GN_GEV * (5. * cloud.a.MSUN_GEV)**2)
    switch = cloud._log_population_switch(seed)
    state = np.array([switch-.75, switch+.25, 1., spin])
    alpha_axis = np.array([.13, .205])
    spin_axis = np.array([1.e-7, .9999999])
    table = np.zeros((2, 2, len(network[8])))
    parameters = np.array([alpha, mu, seed, 0., 0., 0., 0., 0.])
    _, gamma = cloud.a._level_frequencies_and_rates(*network[:4], alpha, spin, mu)
    assert np.all(gamma < 0.)
    rhs = cloud._rhs(0., state, network, alpha_axis, spin_axis, table, parameters)
    jac = cloud._jacobian(0., state, network, alpha_axis, spin_axis, table, parameters)
    # The first population is n'/4. The second is logarithmic and n=n'.
    np.testing.assert_allclose(rhs[:2], gamma * [.25, 1.], rtol=1.e-14)
    np.testing.assert_allclose(jac[:2, :2], np.diag([gamma[0], 0.]), rtol=1.e-14)


@pytest.mark.requires_data
def test_corrected_solver_rejects_an_accepted_step_using_trial_mass_bound(monkeypatch):
    def impl(_rhs, _t_span, initial, *, events, **options):
        assert options['method'] is cloud._StiffCloudRadau
        invalid = initial.copy()
        invalid[-2] = 2.
        events[0](0., invalid)
        pytest.fail('Accepted-step validation did not reject the trial state')

    monkeypatch.setattr(cloud, 'solve_ivp', impl)
    with pytest.raises(RuntimeError, match='Accepted state outside'):
        cloud.solve_cloud(alpha_initial=.2, f_GeV=np.inf, include_sg=False,
                          t_years=[.001, 1.e8], method='stiff_radau')


@pytest.mark.requires_data
def test_no_cloud_has_empty_adaptive_output():
    result = cloud.solve_cloud(alpha_initial=.005, f_GeV=np.inf, chi_initial=.01,
                               t_years=[.01, 1.], capture_samples=True)
    assert result['stop_reason'] == 'no_cloud_within_horizon'
    assert result['adaptive_samples'].shape == (0, 5)
