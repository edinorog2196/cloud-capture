"""Production time resolution, measured growth and recovery checks."""
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

import cloud_grid as grid
from cloud_qc import YR_GEV_INV, qc
from cloud_sampling import SAMPLING, dense_times, merge_samples, retain_samples
from core import mu_f


@pytest.mark.parametrize('near_tie', [False, True])
def test_refinement_preserves_separated_pulses_and_stopped_tail(near_tie):
    # Kinks on separate intervals need different numbers of refinements.
    t = np.exp(np.linspace(50., 56., 121))
    i = np.arange(len(t))
    q = np.exp(np.interp(i, [3, 13, 16], np.log([.001, .0012, .001])))
    p = np.exp(np.interp(i, [85, 87, 96], np.log([.0002, .00035, .0002])))
    spin = np.interp(i, [101, 106, 110], [.8, .796, .8])
    alpha = np.full_like(t, .1)
    curve = np.column_stack((q, p, q+p, spin, alpha, q/alpha, p/alpha))
    # A narrow accepted-step excursion lies between regular samples.
    step = np.sqrt(t[54]*t[55])
    adaptive = np.array([[step, .01, .005, .8, .1]])
    if near_tie:
        # Distinct accepted times can coincide after taking logarithms.
        adaptive = np.vstack((adaptive, [np.nextafter(step, np.inf), .01, .0054, .8, .1]))
    extra = retain_samples(t, i[::20], curve[:116], adaptive)
    expected = np.r_[t[[3, 13, 16, 54]], adaptive[:, 0], t[[55, 85, 87, 96, 106, 110, 115]]]
    np.testing.assert_array_equal(extra[:, 0], expected)
    np.testing.assert_array_equal(extra[4:4+len(adaptive)], adaptive)


def test_constant_no_cloud_needs_no_extra_samples():
    t = np.geomspace(1., 1.e20, 33)
    curve = np.tile([0., 0., 0., .4, .05, 0., 0.], (len(t), 1))
    assert retain_samples(t, np.array([0, 32]), curve).shape == (0, 5)


def test_adaptive_sampling_keeps_original_knots_and_last_valid_sample():
    tau = np.geomspace(1., 1.e5, 61)
    t, base = dense_times(tau)
    np.testing.assert_array_equal(t[base], tau)
    t = t[:base[-3]+4]
    q = .01 / (1 + np.exp(-np.clip(75*np.log(t/550.), -400, 400)))
    zero = np.zeros_like(t)
    curve = np.column_stack([q,zero,q,.9-70*q,.02-q/50.,50*q,zero])
    extra = retain_samples(t,base,curve)
    extra_t = extra[:,0]
    assert t[-1] in extra_t and np.isfinite(extra_t).all()
    knots = np.sort(np.r_[tau[tau <= t[-1]],extra_t[np.isfinite(extra_t)]])
    indices = np.searchsorted(t, knots)
    interp = np.exp(np.interp(np.log(t),np.log(knots),np.log(q[indices])))
    assert np.max(abs(interp-q)) < .00151*q.max()
    dup = extra.copy()
    dup[0,0] = tau[0]
    with pytest.raises(ValueError, match='Duplicate'):
        merge_samples(tau, np.ones((1,len(tau),4)), dup[None])


@pytest.mark.parametrize('damage', ['count', 'finite', 'extra'])
def test_resume_and_publication_detect_corrupted_rows(tmp_path, damage):
    directory = tmp_path/'grid'
    grid.prepare(directory, model='legacy', alpha=[.1], chi=[.01], f_GeV=[1e19],
                 time_points=10, shards=1)
    grid.run_shard(directory,0)
    archive = grid.publish(directory,tmp_path/'download')
    with h5py.File(directory/'shard_0000.h5','r+') as f:
        if damage == 'count':
            f['valid_output_count'][0] = 0
        elif damage == 'finite':
            f['results'][0,0,3] += .012
        else:
            f['extra'][0] = np.array([11.,.3,.2,.1,.05])
    with pytest.raises(ValueError, match='invalid saved trajectory'):
        grid.status(directory, read_closed_shards=True)
    with pytest.raises(ValueError, match='Source shards changed'):
        grid.publish(directory,tmp_path/'download')
    with pytest.raises(ValueError, match='invalid saved trajectory'):
        grid.pack(directory,tmp_path/'bad.npz')
    with pytest.raises(ValueError, match='checksum'):
        grid.run_shard(directory,0)
    assert grid.run_shard(directory,0,retry_failed=True)['cases_run'] == 1
    assert grid.run_shard(directory,0,retry_failed=True)['cases_run'] == 0
    recovered = grid.publish(directory,tmp_path/'new')
    with np.load(recovered) as a, np.load(archive) as b:
        np.testing.assert_array_equal(a['results'],b['results'])


@pytest.mark.slow
@pytest.mark.requires_data
@pytest.mark.parametrize('model,age_myr', [('legacy',197.20470957091763), ('corrected',356.53028077120763)])
def test_rate_lookup_resolves_production_211_growth(tmp_path, model, age_myr):
    import fast_rates as rates
    from cloud_table_plots import SavedCloudTable
    default = grid.prepare(tmp_path/'template',model=model)
    ax = default['axes']
    a,b = ax['alpha'][15:17]
    f,chi = ax['f_GeV'][0],ax['chi'][6]
    folder = tmp_path/model
    cfg = grid.prepare(folder,model=model,alpha=[a,b],f_GeV=ax['f_GeV'][:2],chi=ax['chi'][6:8],
                       mu_times=default['mu_times'],shards=1,pin_channels=model=='corrected')
    assert grid.run_shard(folder,0)['failed'] == 0
    path = grid.publish(folder,tmp_path/'download')
    payload = rates.prepare_cloud_qc_tab_data(path)
    with np.load(path) as data:
        assert json.loads(str(data['manifest_json']))['sampling'] == SAMPLING
        assert data['extra_offsets'][1] > 0
    for x in [a,np.sqrt(a*b),b]:
        mu=mu_f(x,5.)
        unit=mu*1e-9*YR_GEV_INV
        tau=np.asarray(cfg['mu_times'])
        tau=tau[tau<=unit*cfg['t_range_yr'][1]]
        query=np.geomspace(age_myr*.65e6,age_myr*1.55e6,151)
        query=np.r_[query,age_myr*1e6]
        ages=np.unique(np.r_[tau,query*unit])
        if model=='legacy':
            truth=grid._solve_two_level_case(model,x,f,chi,5.,ages,cfg)
            assert truth['valid']
        else:
            truth=grid.solve_cloud(alpha_initial=x,f_GeV=f,chi_initial=chi,mass_initial_msun=5.,
                t_years=ages/(mu*grid.eV_to_Hz*grid.yr_to_sec),channel_sha256=cfg['auger_channels_sha256'])
        idx=np.searchsorted(ages,query*unit)
        read=np.array([rates._cloud_evolution_at_age(t,mu,x,f,chi,*payload[:11],True) for t in query])
        assert read[:,4].all()
        target=truth['qc'][0,idx]
        assert np.max(abs(target-read[:,0])) < .02*target.max()
        assert np.max(abs(truth['chi'][idx]-read[:,3])) < .02
        np.testing.assert_allclose(read[-1,0],qc(query[-1],chi,x,f,filename=path),rtol=1.e-6,atol=1.e-12)
        assert read[-1,0] == pytest.approx(target[-1],rel=.01,abs=1.e-8)
    # A physical horizon at the target alpha falls between the two row cutoffs.
    x=np.sqrt(a*b)
    assert cfg['t_range_yr'][1] == 15.e9
    assert np.isfinite(qc(.999*15.e9,chi,x,f,filename=path))
    with pytest.raises(ValueError,match='outside'):
        qc(1.001*15.e9,chi,x,f,filename=path)
    assert len(SavedCloudTable(path).curve(0)['time_years']) > len(default['mu_times'])


def test_missing_onset_is_continuous_on_cell_face_and_at_last_knot():
    from cloud_qc import _phase_value
    # 2x2x2 corners. On the lower f face, two distinct growth ages
    # bracket the query. Both upper f corners lack a crossing.
    t = np.arange(9., dtype=float)
    y = np.empty((8,9))
    headers = np.empty((8,5))
    for k in range(8):
        crossing = 3. if k < 4 else 7.
        if k%4 >= 2:
            crossing = np.nan
        y[k] = (t-crossing) if np.isfinite(crossing) else -50.
        headers[k] = [9,8,crossing,np.nan,k*9]
    clock = np.r_[headers.ravel(),np.tile(t,8)]
    grid = y.reshape(1,1,1,-1)
    def read(u, v, when):
        z, ok = _phase_value(when,0,0,0,u,v,0.,clock,grid,2,2)
        assert ok
        return z
    assert read(.5,0.,5.) == pytest.approx(0.)
    assert read(.5,1.e-10,5.) == pytest.approx(read(.5,0.,5.),abs=1.e-8)
    clock[2] = 8.
    assert read(0.,0.,8.) == y[0,-1]


def test_regrowth_crossing_rejects_chatter_and_short_pulses():
    from cloud_sampling import ONSET_Q, _regrowth_crossing

    times = np.array([0., .5, 1., 3., 3.99, 4., 4.01, 5., 5.1, 5.2, 6., 6.4, 6.8])
    logq = np.log(ONSET_Q * np.array([.1, 3., .1, .2, .7, 3., .7, .99, 1.04, .8, .3, 3., 3.]))
    assert np.isnan(_regrowth_crossing(times[:10], logq[:10]))
    expected = np.interp(np.log(ONSET_Q), logq[10:12], times[10:12])
    assert _regrowth_crossing(times, logq) == pytest.approx(expected)


def test_refined_reader_aligns_regrowth_for_both_modes_and_black_hole(tmp_path):
    from itertools import product

    from cloud_qc import cloud_state_physical_from_table, load_physical_cloud_qc_table
    from cloud_sampling import ONSET_Q, PHASE_HEADER_WIDTH

    parameters = np.array(list(product([.1, .11], [1e18, 1e19], [.8, .9])))
    log_times = np.linspace(0., 18., 361)
    times = np.exp(log_times)
    data = []
    for alpha, f, spin in parameters:
        rise = 8. if alpha == .1 else 10.
        log_rel = np.interp(log_times, [0., 1., 2., 3., 5., rise-1., rise, rise+.5, 14., 18.],
                            [-4., -4., 2., -3., -4., -3., 0., 1.2, 1.2, .3])
        if f == 1e19:
            log_rel[log_times >= 5.] = -4.
        ratio = 1 + .005*log_rel
        q322 = ONSET_Q*np.exp(log_rel)
        eps322 = q322*ratio/alpha
        curve = np.column_stack((eps322/np.e, eps322, spin-.015*log_rel, alpha*ratio))
        if f == 1e19:
            curve[log_times > 16.] = np.nan
        data.append(curve)

    path = tmp_path/'refined.npz'
    np.savez(path, parameter_table=parameters, mu_times=times, results=data,
             result_columns=['eps211','eps322','a_st','alpha'], Mbh_initial_reference=5.,
             eps_convention='initial_mass', manifest_json=json.dumps({'sampling': SAMPLING}),
             case_tau_max=np.full(len(parameters), times[-1]), extra=np.empty((0,5)),
             extra_offsets=np.zeros(len(parameters)+1, dtype=int))
    table = load_physical_cloud_qc_table(path)
    nrows = len(parameters)
    header = table.log_tau_axis[:nrows*PHASE_HEADER_WIDTH].reshape(nrows, PHASE_HEADER_WIDTH)
    np.testing.assert_allclose(header[:,5], [8., 8., np.nan, np.nan, 10., 10., np.nan, np.nan])
    assert table.log_qc322.shape == (1, 1, 1, nrows*len(times))
    alpha = np.sqrt(.1*.11)
    mu = 1/(1.e-9*YR_GEV_INV)

    q211, q322 = qc(np.exp(9.), .8, alpha, 1e18, mode='both', filename=path, mu_eV=mu)
    assert q322 == pytest.approx(ONSET_Q, rel=1.e-6)
    assert q211 == pytest.approx(ONSET_Q/np.e, rel=1.e-6)
    current_alpha, spin, valid = cloud_state_physical_from_table(np.exp(9.), mu, alpha, 1e18, .8,
        table.log_alpha_axis, table.log_f_axis, table.chi_axis, table.log_tau_axis,
        table.mass_ratio_grid, table.chi_grid)
    assert valid
    assert current_alpha == pytest.approx(alpha)
    assert spin == pytest.approx(.8)

    ages = np.exp(np.linspace(7.5, 10.5, 121))
    growth = qc(ages, .8, alpha, 1e18, mode=322, filename=path, mu_eV=mu)
    assert np.all(np.diff(growth) >= 0.)
    close_to_face = qc(ages, .8, alpha, 1e18*(1+1.e-8), mode=322, filename=path, mu_eV=mu)
    np.testing.assert_allclose(close_to_face,growth,rtol=1.e-7)

    # Exact saved knots bypass the phase shift, including the end of a stopped row.
    assert qc(np.exp(8.), .8, .1, 1e18, mode=322, filename=path, mu_eV=mu) == pytest.approx(ONSET_Q)
    assert qc(np.exp(16.), .8, .1, 1e19, mode=322, filename=path, mu_eV=mu) == pytest.approx(ONSET_Q*np.exp(-4.))
    with pytest.raises(ValueError, match='stopped'):
        qc(np.exp(16.01), .8, .1, 1e19, mode=322, filename=path, mu_eV=mu)


def test_growth_branch_keeps_legacy_positional_mode():
    from cloud_sampling import growth_branch
    assert growth_branch(.1, .9) == growth_branch(.1, .9, corrected=False)
    assert growth_branch(.1, .9, 2)[0] == 2
    assert growth_branch(.1, .9, 2) != growth_branch(.1, .9, 2, corrected=True)
