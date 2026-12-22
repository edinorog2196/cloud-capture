"""Regression cases for branch changes, finite-f sampling and interrupted grid work."""
import json
from itertools import product

import numpy as np
import pytest
from scipy.optimize import brentq

import cloud_grid as grid
import cloud_qc as reader
from cloud_sampling import SAMPLING, growth_branch
from core import Enlm_over_mu, mu_f


def _toy_grid(path, alpha, spin, model, *, scale=1., stop=False):
    parameters = np.array(list(product(alpha, [1.e18, 1.e19], spin)))
    times = np.exp(np.array([1., 2., 3., 4.]))
    values = np.empty((len(parameters), len(times), 4))
    for i,(x,_,c) in enumerate(parameters):
        branch = growth_branch(x, c, corrected=model == 'corrected')[0]
        values[i] = [0., .001*scale if branch == 2 else 0., c, x]
        if stop and branch == 0:
            values[i,-1] = np.nan
    np.savez(path, parameter_table=parameters, mu_times=times, results=values,
             result_columns=['eps211','eps322','a_st','alpha'], Mbh_initial_reference=5.,
             eps_convention='initial_mass', manifest_json=json.dumps({'sampling': SAMPLING}),
             cloud_model=model, case_tau_max=np.full(len(parameters), times[-1]),
             extra=np.empty((0,5)), extra_offsets=np.zeros(len(parameters)+1, dtype=int))


@pytest.mark.parametrize('model', ['legacy', 'corrected'])
def test_mixed_cell_preserves_live_mode_and_stopped_tails(tmp_path, model):
    path = tmp_path/'mixed.npz'
    args = (path, [.15,.151], [.29,.31], model)
    _toy_grid(*args)
    mu = 1/(1.e-9*reader.YR_GEV_INV)
    def lookup(spin):
        return reader.qc(np.exp(3.5), spin, .15, 1.e19, mode=322, mu_eV=mu, filename=path)
    assert lookup(.29) == 0.
    assert lookup(.30) > 1.e-5
    assert lookup(.31) == pytest.approx(.15e-3, rel=1.e-6)
    table = reader.load_physical_cloud_qc_table(path)
    assert reader.load_physical_cloud_qc_table(path) is table
    replacement = tmp_path/'replacement.npz'
    _toy_grid(replacement, *args[1:], scale=2., stop=True)
    replacement.replace(path)
    assert lookup(.31) == pytest.approx(.3e-3, rel=1.e-6)
    with pytest.raises(ValueError,match='stopped'):
        lookup(.30)


@pytest.mark.parametrize('model', ['legacy', 'corrected'])
def test_unsampled_322_strip_only_allows_negligible_growth(tmp_path, model):
    a,_,c = grid.production_axes(model)
    spin, alpha = .020081632653061173, .005355979664598452
    assert growth_branch(alpha, spin, corrected=model=='corrected')[0] == 2
    assert {growth_branch(x, y, corrected=model=='corrected')[0] for x,y in product(a[1:3],c[-2:])} == {0,1}
    path = tmp_path/'strip.npz'
    _toy_grid(path, a[1:3], c[-2:], model)
    mu = 1/(1.e-9*reader.YR_GEV_INV)
    assert reader.qc(np.exp(3.),spin,alpha,1e19,mode='both',mu_eV=mu,filename=path) == (0.,0.)
    # This guard must not extrapolate outside the available time interval.
    with pytest.raises(ValueError,match='outside'):
        reader.qc(np.exp(5.),spin,alpha,1e19,mu_eV=mu,filename=path)


def _published_cell(directory, model, alpha, f, spin):
    cfg = grid.prepare(directory/'reference',model=model)
    axes = []
    for key, value in zip(grid.AXES,(alpha,f,spin)):
        values = np.sort(cfg['axes'][key])
        high = min(max(1,np.searchsorted(values,value)),len(values)-1)
        axes.append(values[high-1:high+1])
    folder = directory/'grid'
    grid.prepare(folder,model=model,alpha=axes[0],f_GeV=axes[1],chi=axes[2],
                 mu_times=cfg['mu_times'],shards=1,pin_channels=model=='corrected')
    result = grid.run_shard(folder,0)
    if result['failed']:
        result = grid.run_shard(folder,0,retry_failed=True)
    assert not result['failed']
    return grid.publish(folder,directory/'download')


@pytest.mark.slow
@pytest.mark.requires_data
@pytest.mark.parametrize('model,reference', [('legacy',5.29801e-4), ('corrected',1.00442e-4)])
def test_322_onset_in_production_cell(tmp_path, model, reference):
    path = _published_cell(tmp_path,model,.15,1.e19,.30)
    values = reader.qc(1.e9,[.29229,.30],.15,1.e19,mode=322,Mbh=9.59775351,filename=path)
    assert values[0] < 1.e-6
    assert values[1] == pytest.approx(reference,rel=.01)


@pytest.mark.slow
@pytest.mark.requires_data
def test_211_just_above_threshold_allows_later_322(tmp_path):
    alpha = .09744601086310424
    def detuning(c):
        return c-2.*alpha*(1.+np.sqrt(1.-c*c))*Enlm_over_mu((2,1,1),alpha,c)
    critical = brentq(detuning,.3,.5)
    path = _published_cell(tmp_path,'corrected',alpha,1.e19,critical)
    q1,q2 = reader.qc([5.e6,1.e9],critical+np.array([1.e-6,1.e-8]),alpha,1.e19,
                        mode='both',filename=path)
    assert max(q1) < 1.e-6 and q2[0] < 1.e-6
    assert q1[0] == pytest.approx(1.09e-7, rel=.06)
    # A weak, detectable cloud should not be attenuated twice.
    assert reader.qc(1.e6,critical+2.e-5,alpha,1.e19,filename=path) > 1.e-6
    assert q2[1] == pytest.approx(3.18479e-5,rel=.04)
    # The onset marker chooses a clock. It must not introduce a step in
    # the accessible 211 population as the extraction scale crosses it.
    from cloud_sampling import ONSET_Q
    def excess_budget(c):
        excess = growth_branch(alpha, c, corrected=True)[2]
        return alpha*excess/(1.-2.*alpha*(c-excess))-ONSET_Q
    center = brentq(excess_budget,critical,critical+.003)
    q1,q2 = reader.qc(8.3e4,center+np.array([-1.e-7,1.e-7]),alpha,1.e19,
                      mode='both',filename=path)
    np.testing.assert_allclose(q1,1.037e-5,rtol=.06)
    assert max(q2) < 1.e-6
    assert abs(q1[0]-q1[1]) < 3.e-8
    # Tight Radau at scan mass 29 is below threshold through 609 Myr.
    # The next checkpoint already has a resolved 322 cloud.
    q1,q2 = reader.qc([5.59947725e8,6.09490129e8,6.63415887e8],center+1.e-7,
                       alpha,1.e19,mode='both',filename=path,Mbh=94.28094964402605)
    assert max(q1[:2]) < 1.e-6 and max(q2[:2]) < 1.e-6
    assert q2[2] == pytest.approx(7.29e-6,rel=.15)


@pytest.mark.slow
@pytest.mark.requires_data
def test_finite_f_interference_keeps_211_at_rate_node(tmp_path):
    x,f,c = .10054045463520472, 5.994842503189421e16, .8971836734693878
    path = _published_cell(tmp_path,'corrected',x,f,c)
    q1,q2 = reader.qc(1.e8,c,x,f,mode='both',filename=path)
    assert q1 == pytest.approx(8.863e-5,rel=.01)
    assert q2 == pytest.approx(1.749e-8,rel=.02)
    assert reader.qc(1.e8,c,x,5.6234132519e16,filename=path) > 1.e-6


@pytest.mark.slow
def test_oscillatory_two_level_retry_is_verified(tmp_path):
    cfg = grid.prepare(tmp_path,model='legacy',t_range_yr=(.01,1.e11))
    x,f,c = .1, 5.994842503189421e16, .9
    tau = np.array(cfg['mu_times'])
    times = tau[tau <= mu_f(x,5.)*1.e-9*cfg['notebook_year_GeV']*1.e11]
    result = grid._solve_two_level_case('legacy',x,f,c,5.,times,cfg,extended_work=True)
    assert result['valid'] and result['valid_output_count'] == len(times)
    assert result['backend'] == 'conservative/DOP853-numba+DOP853-numba'
    assert len(result['adaptive_samples']) > len(times)
    assert result['qc'][1,-1] == pytest.approx(.00217304,rel=.01)


def test_weak_322_burst_is_kept_separate_from_late_growth():
    from cloud_sampling import _precursor_peak
    t = np.log([1.,2.,3.,4.,5.,6.,7.,8.,9.])
    logq = np.log([1.e-30,4.e-6,8.86e-6,2.e-6,1.e-7,3.e-6,1.1e-5,3.e-5,2.e-5])
    assert _precursor_peak(t,logq,6) == t[2]
    logq[4] = np.log(1.e-6)
    assert np.isnan(_precursor_peak(t,logq,6))
    logq[:5] = np.log(1.e-7)
    assert np.isnan(_precursor_peak(t,logq,6))


@pytest.mark.slow
@pytest.mark.requires_data
def test_early_322_pulse_does_not_advance_late_transfer_in_adjacent_row(tmp_path):
    x,c = .0956,.37651797244028945
    path = _published_cell(tmp_path,'corrected',x,1.e19,c)
    q1,q2 = reader.qc([3.e6,1.e7,5.e7],c,x,1.e19,mode='both',filename=path)
    assert np.all(q1[:2] > 1.e-6) and np.all(q1[:2] > q2[:2])
    assert q2[-1] > max(q1[-1],1.e-6)
