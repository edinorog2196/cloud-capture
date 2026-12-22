"""Saved-table visualization and reader compatibility, without ODE solves."""
from pathlib import Path
import sys
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
from cloud_table_plots import SavedCloudTable,plot_grid,plot_case,plot_interpolated_scans
from core import mu_f
from cloud_qc import YR_GEV_INV


@pytest.fixture
def saved_table(tmp_path):
    # Synthetic curves exercise shapes, masks and plotting, not physics fits.
    alpha=np.array([.03,.05,.07,.1]);f=np.array([1e19,1e17,1e15]);chi=np.array([.9,.6,.4])
    parameters=np.array([[a,b,c] for a in alpha for b in f for c in chi])
    mus=np.array([mu_f(a,5.) for a in alpha])
    cutoffs=mus*1e-9*YR_GEV_INV*1e11
    tau=np.unique(np.r_[np.geomspace(mus.min()*1e-9*YR_GEV_INV*.01,cutoffs.max(),80),cutoffs])
    results=np.full((len(parameters),len(tau),4),np.nan)
    valid=np.ones(len(parameters),bool);stopped=np.zeros(len(parameters),bool)
    for i,(a,b,c) in enumerate(parameters):
        t=tau/(mu_f(a,5.)*1e-9*YR_GEV_INV)
        growth=(1-np.exp(-t/1e7))
        results[i]=np.column_stack((.01*growth,.002*growth,c-.05*growth,a*(1-.01*growth)))
        results[i,t>1e11]=np.nan
    valid[1]=False;results[1]=np.nan
    stopped[2]=True;results[2,len(tau)//2:]=np.nan
    path=tmp_path/'grid.npz'
    np.savez_compressed(path,parameter_table=parameters,mu_times=tau,results=results,
        result_columns=np.array(['eps211','eps322','a_st','alpha']),valid_cases=valid,
        physical_limit_reached=stopped,Mbh_initial_reference=5.,t_range_yr=np.array([.01,1e11]),
        manifest_json=json.dumps({'options':{'basis':'full'}}))
    return SavedCloudTable(path)


def test_curves_preserve_raw_normalization_and_masks(saved_table):
    table=saved_table
    assert table.summary()['failed']==1 and table.summary()['physical_stops']==1
    physical=table.curve(0);legacy=table.curve(0,qc_convention='legacy')
    a=table.parameters[0,0]
    np.testing.assert_allclose(physical['qc211'],a**2*table.results[0,:,0]/table.results[0,:,3],equal_nan=True)
    np.testing.assert_allclose(legacy['qc211'],a*table.results[0,:,0],equal_nan=True)
    assert np.isnan(table.curve(1)['qc211']).all()
    assert np.isnan(table.curve(2)['qc211'][len(table.tau)//2:]).all()
    assert table.nearest_row(.07,1e17,.6)==table.rows[(.07,1e17,.6)]
    with pytest.raises(ValueError,match='outside'):table.nearest_row(.3,1e17,.6)


def test_saved_grid_and_selected_case_render_without_solving(saved_table,tmp_path,monkeypatch):
    import cloud_evolution
    def forbidden(**kwargs):raise AssertionError('Visualization attempted an ODE solve')
    monkeypatch.setattr(cloud_evolution,'solve_cloud',forbidden)
    monkeypatch.setattr(cloud_evolution,'solve_verified_two_level',forbidden)
    fig,axes,report=plot_grid(saved_table,nsamples=4,dominant_only=False)
    assert axes.shape==(3,4) and report['skipped_failed_curves']==1
    assert axes[0,0].get_xlim()[1] == pytest.approx(15.e9)
    fig.savefig(tmp_path/'grid.png',dpi=60)
    assert (tmp_path/'grid.png').stat().st_size>1000
    plt.close(fig)
    fig,axes,curve=plot_case(saved_table,.07,1e17,.6)
    assert len(axes)==3 and curve['valid']
    fig.savefig(tmp_path/'case.png',dpi=60);plt.close(fig)
    a,f,c=saved_table.parameters[1]
    with pytest.raises(ValueError,match='failed'):plot_case(saved_table,a,f,c)


def test_interpolated_scans_use_existing_reader_and_fill_failed_rows(saved_table,tmp_path):
    times=np.geomspace(1e6,1e8,24)
    with pytest.warns(RuntimeWarning,match='Filled 1 failed'):
        curves=saved_table.interpolated(times,.07,1e17,.6,effective_time_points=32)
    assert curves.shape==(4,24) and np.isfinite(curves).all()
    physical=saved_table.interpolated(times,.07,1e17,.6,qc_convention='physical',effective_time_points=32)
    np.testing.assert_allclose(physical[:2],curves[:2]/curves[2])
    fig,axes=plot_interpolated_scans(saved_table,nscan=3,times=times,effective_time_points=32)
    assert axes.shape==(4,3)
    fig.savefig(tmp_path/'scans.png',dpi=60);plt.close(fig)


@pytest.mark.parametrize("model", ["legacy", "corrected"])
def test_tagged_scans_use_physical_grid_without_sr_gate_or_tail_filling(saved_table, tmp_path, model):
    with np.load(saved_table.path) as saved:
        source = dict(saved)
    source['valid_cases'][1] = True
    source['results'][1] = source['results'][0]
    path = tmp_path / f"{model}.npz"
    np.savez(path, **source, cloud_model=model, eps_convention="N/(G*M_initial^2)")
    table = SavedCloudTable(path)
    # Sample a knot before and after the terminal event on the same trajectory.
    row = 2
    raw = table.curve(row)
    indices = [len(table.tau)//2-1, len(table.tau)//2+1]
    scans = table.interpolated(raw['time_years'][indices], *table.parameters[row])
    assert table.scan_convention == 'physical'
    np.testing.assert_allclose(scans[:2, 0], [raw[key][indices[0]] for key in ('qc211','qc322')],
                               rtol=2e-6, atol=1e-20)
    assert np.isnan(scans[:, 1]).all()
    with pytest.raises(ValueError, match='physical'):
        table.interpolated([1e7], *table.parameters[row], qc_convention='legacy')


def _refined_table(saved_table, tmp_path, model):
    """Include empty, one-knot and two-knot slices on descending f and spin axes."""
    from cloud_sampling import SAMPLING
    with np.load(saved_table.path) as archive:
        data = dict(archive)
    data['valid_cases'][1] = True
    data['results'][1] = data['results'][0]
    tau = data['mu_times']
    extra, offsets = [], [0]
    for i, row in enumerate(data['results']):
        for j in range(1, i % 3+1):
            extra.append(np.r_[np.sqrt(tau[j]*tau[j+1]), .5*(row[j]+row[j+1])])
        offsets.append(len(extra))
    cutoffs = np.array([mu_f(a, 5.)*1e-9*YR_GEV_INV*1e11 for a in data['parameter_table'][:, 0]])
    path = tmp_path / f'refined-{model}.npz'
    data.update(cloud_model=model, eps_convention='N/(G*M_initial^2)', case_tau_max=cutoffs,
                manifest_json=json.dumps({'sampling': SAMPLING}), extra_offsets=offsets, extra=extra)
    np.savez_compressed(path, **data)
    return path


@pytest.mark.parametrize('model', ['legacy', 'corrected'])
def test_refined_plot_rows_and_local_interpolation_match_full_reader(saved_table, tmp_path, model):
    path = _refined_table(saved_table, tmp_path, model)
    full = SavedCloudTable(path)
    small = SavedCloudTable(path, selective=True)
    assert small.summary()['loaded_rows'] == 0
    assert small.results is None and small.extra is None
    small.prefetch_plots(nsamples=1, case=full.parameters[2], nscan=2)
    for row in (0, 1, 2, 9, len(full.parameters)-1):
        expected, actual = full.curve(row), small.curve(row)
        for key in ('time_years', 'qc211', 'qc322', 'alpha', 'chi'):
            np.testing.assert_array_equal(actual[key], expected[key])
    for point in (full.parameters[2], (.051, 8e16, .65), (.079, 3e18, .75), full.parameters[-1]):
        times = np.geomspace(1e3, 1e9, 15)
        expected = full.interpolated(times, *point)
        actual = small.interpolated(times, *point)
        np.testing.assert_allclose(actual, expected, equal_nan=True, rtol=1e-12)
        if np.array_equal(point, full.parameters[2]):
            assert np.isnan(actual[:, -1]).all()  # physical stop
        else:
            assert np.isfinite(actual).any()
    assert small.summary()['loaded_rows'] < len(full.parameters)


def test_refined_plot_rejects_bad_offsets_or_replaced_file(saved_table, tmp_path):
    path = _refined_table(saved_table, tmp_path, 'legacy')
    small = SavedCloudTable(path, selective=True)
    small.curve(0)
    with np.load(path) as archive:
        data = dict(archive)
    data['extra_offsets'][2] = -1
    np.savez(path, **data)
    with pytest.raises(ValueError, match='changed on disk'):
        small.curve(1)
    with pytest.raises(ValueError, match='refined'):
        SavedCloudTable(path, selective=True)


def test_refinement_preserves_paper_panel_coordinates():
    from cloud_grid import production_axes
    table = SavedCloudTable.__new__(SavedCloudTable)
    axes = []
    for model in ('historical', 'legacy', 'corrected'):
        table.axes = [np.sort(a) for a in production_axes(model)]
        axes.append(table.panel_axes(6))
    np.testing.assert_allclose(axes[0], axes[1], rtol=1e-12)
    np.testing.assert_allclose(axes[0], axes[2], rtol=1e-12)
    assert np.all(np.diff(axes[0][0]) > 0) and np.all(np.diff(axes[0][1]) < 0)


def test_corrected_plot_uses_requested_parameters_and_only_displays_211_322(monkeypatch):
    """The two visible modes follow the changing mass of the full system."""
    import cloud_evolution
    from cloud_table_plots import plot_two_level_evolution

    def trajectory(**options):
        times = options.pop("t_years")
        assert times[0] == .01 and times[-1] == 15e9
        assert options == dict(alpha_initial=.1, chi_initial=.91, mass_initial_msun=20., f_GeV=5e17)
        alpha = np.linspace(.1, .095, times.size)
        alpha[-1] = np.nan
        return dict(levels=np.array(["433", "322", "211"]),
                    occupation=np.broadcast_to([[.4], [.02], [.03]], (3, times.size)),
                    alpha=alpha, chi=np.full_like(alpha, .91), stop_reason="physical_stop",
                    valid_output_count=times.size - 1, cache_hit=False)

    monkeypatch.setattr(cloud_evolution, "solve_cloud_cached", trajectory)
    with matplotlib.rc_context():
        fig, axes, reports = plot_two_level_evolution(model="corrected", chi_initial=.91, f_values=(5e17,))
        try:
            mass = axes[1].lines[0].get_ydata()
            for line, eps in zip(axes[0].lines[:2], (.03, .02)):
                np.testing.assert_allclose(line.get_ydata(), .1 * eps / mass, equal_nan=True)
            assert reports[0]["stop_reason"] == "physical_stop"
            assert reports[0]["backend"] == "LSODA"
        finally:
            plt.close(fig)
