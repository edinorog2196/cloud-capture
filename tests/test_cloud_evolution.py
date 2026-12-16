"""Two-level evolution, stiff integration and resumable grid storage."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
import cloud_evolution as c
import cloud_grid as g


def test_pre_correction_grid_is_rejected(tmp_path):
    import json
    directory = tmp_path/'old_grid'
    g.prepare(directory, alpha=[.1], f_GeV=[1e19], chi=[.9], shards=1, time_points=4)
    path = directory/'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['engine_version'] = 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Engine version mismatch'):
        g.run_shard(directory, 0)


def test_radau_predictor_powers_match_scipy_for_extrapolation_and_knots():
    for times in (np.empty(0), np.array([1.25]), np.linspace(.7, 2.76, 37)[::2]):
        x = (times-1.25)/.014
        expected = np.cumprod(np.tile(x, (3, 1)), axis=0)
        np.testing.assert_array_equal(c._radau_powers(times, 1.25, .014), expected)


@pytest.mark.parametrize('size', [4, 35])
def test_cloud_radau_preserves_scipy_step_sequence_and_events(size):
    from scipy.integrate import Radau, solve_ivp
    rng = np.random.default_rng(size)
    matrix = rng.normal(scale=.02, size=(size, size)) - np.diag(np.geomspace(1., 1.e4, size))

    def event(t, y):
        return y[0] - .75

    event.terminal = True
    options = dict(jac=matrix, events=event, dense_output=True, rtol=1.e-7, atol=1.e-10)
    args = (lambda t, y: matrix @ y, (0., 1.), np.ones(size))
    reference = solve_ivp(*args, method=Radau, **options)
    fast = solve_ivp(*args, method=c._CloudRadau, **options)
    assert fast.status == reference.status == 1
    assert fast.nlu == reference.nlu > 0
    assert fast.nfev == reference.nfev
    for name in ('t', 'y', 't_events', 'y_events'):
        np.testing.assert_array_equal(getattr(fast, name), getattr(reference, name))
    points = np.linspace(0., fast.t[-1], 311)
    np.testing.assert_array_equal(fast.sol(points), reference.sol(points))


def test_cloud_radau_rejects_nonfinite_linear_systems():
    solver = c._CloudRadau(lambda t, y: -y, 0., np.ones(2), 1.)
    for dtype in (np.float64, np.complex128):
        with pytest.raises(ValueError):
            solver.lu(np.full((2, 2), np.nan, dtype=dtype))
        lu = solver.lu(np.eye(2, dtype=dtype))
        with pytest.raises(ValueError):
            solver.solve_lu(lu, np.array([np.inf, 1.], dtype=dtype))
        if dtype == np.complex128:
            with pytest.raises(ValueError):
                solver.solve_lu(lu, np.array([complex(1., np.nan), 1.]))
        with pytest.warns(c.LinAlgWarning, match='Singular matrix'):
            solver.lu(np.zeros((2, 2), dtype=dtype))


def test_default_notebook_grid_layout_is_exact(tmp_path):
    config=g.prepare(tmp_path/'grid')
    n=__import__('json').loads((tmp_path/'grid/manifest.json').read_text())
    alpha, f, chi = g.production_axes('legacy')
    assert (len(alpha),len(f),len(chi)) == (93,64,51)
    assert set([.05,.1,.15,.2]) <= set(alpha) and .9 in chi
    scan = np.logspace(19,15,64)
    assert np.isin(scan, f).all()
    assert np.prod([len(values) for values in config['axes'].values()]) == 303552
    for actual, expected in zip(g.production_axes('legacy'), (alpha,scan,chi)):
        np.testing.assert_array_equal(actual, expected)
    assert list(map(len, g.production_axes('historical'))) == [60,25,50]
    for name,expected in zip(g.AXES,(alpha,f,chi,[5.])):
        np.testing.assert_array_equal(config['axes'][name],expected)
    mus=np.array([g.mu_f(x,5.) for x in alpha])
    expected_tau=np.unique(np.r_[np.geomspace(mus.min()*1e-9*4.79428e31*.01,
        mus.max()*1e-9*4.79428e31*15e9,512),mus*1e-9*4.79428e31*15e9])
    np.testing.assert_array_equal(n['mu_times'],expected_tau)
    assert g._case(config,0)==[alpha[0],f[0],chi[0],5.]
    assert g._case(config,len(chi))==[alpha[0],f[1],chi[0],5.]
    assert g._case(config,len(alpha)*len(chi)*len(f)-1)==[alpha[-1],f[-1],chi[-1],5.]
    assert max(g.prepare(tmp_path/'lower',alpha_max=.15)['axes']['alpha'])==.15
    with pytest.raises(ValueError,match='0.2'):g.prepare(tmp_path/'bad',alpha_max=.21)


@pytest.mark.requires_data
def test_notebook_npz_export_loads_in_existing_reader(tmp_path):
    from cloud_qc import load_physical_cloud_qc_table, load_cloud_qc_table
    directory=tmp_path/'legacy'
    config=g.prepare(directory,alpha=[.05,.1],f_GeV=[1e19,1e15],chi=[.9,.05],
        time_points=32,t_range_yr=(.01,1e8),shards=2)
    assert g.run_shard(directory,0,limit=1)['cases_run']==1
    with pytest.raises(ValueError,match='Incomplete'):g.pack(directory,tmp_path/'legacy.npz')
    g.run_shard(directory,0);g.run_shard(directory,1)
    assert g.run_shard(directory,1)['cases_run']==0
    destination=g.pack(directory,tmp_path/'legacy.npz')
    with np.load(destination,allow_pickle=False) as saved:
        # Keep every keyword written by the original notebook, not only the
        # handful currently consumed by cloud_qc.py.
        # Frozen legacy export schema; no dependency on a historical notebook.
        assert {'skipped_no_superradiance', 'Mbh_initial_reference', 'parameter_columns', 'parameter_table', 'ode_warnings', 'mu_times', 'ode_messages', 'case_tau_max', 'ode_backend', 'solver_retried', 'case_last_time_index', 'physical_limit_reached', 'superradiant_322', 'result_columns', 'ode_warning_count', 'total_runtime_s', 'ode_jacobian_evaluations', 'ode_steps', 'superradiant_211', 't_range_yr', 'ode_function_evaluations', 'valid_cases', 'case_mu_eV', 'runtime_s', 'results'} <= set(saved.files)
        assert saved['result_columns'].tolist()==['eps211','eps322','a_st','alpha']
        assert saved['parameter_columns'].tolist()==['alpha_initial','f_GeV','chi_initial']
        expected=np.array([[alpha,f,chi] for alpha in [.05,.1] for f in [1e19,1e15] for chi in [.9,.05]])
        np.testing.assert_array_equal(saved['parameter_table'],expected)
        assert saved['results'].shape==(8,len(config['mu_times']),4)
        assert saved['results'].dtype==np.float64
        assert saved['valid_cases'].all()
        for i,last in enumerate(saved['case_last_time_index']):
            assert np.isfinite(saved['results'][i,:last+1]).all()
            assert np.isnan(saved['results'][i,last+1:]).all()
        with __import__('h5py').File(directory/'shard_0000.h5','r') as shard:
            expected_curve=shard['results'][0][:,[5,6,3,4]]
            np.testing.assert_array_equal(saved['results'][0],expected_curve)
    with pytest.raises(ValueError, match="load_physical_cloud_qc_table"):
        load_cloud_qc_table(destination)
    table=load_physical_cloud_qc_table(destination)
    assert table.failed_rows_filled==0
    np.testing.assert_allclose(np.exp(table.log_alpha_axis),[.05,.1])


def test_status_never_opens_unreported_live_hdf5(tmp_path,monkeypatch):
    directory=tmp_path/'grid'
    g.prepare(directory,alpha=[.1],f_GeV=[1e19],chi=[.9],shards=1,time_points=4)
    shard=directory/'shard_0000.h5'
    shard.write_bytes(b'partially written HDF5 metadata')
    def forbidden(*args,**kwargs):raise AssertionError('Live HDF5 must not be opened')
    with monkeypatch.context() as scope:
        scope.setattr(g.h5py,'File',forbidden)
        report=g.status(directory)
    assert report['pending']==1
    assert report['unreported_shards']==[shard.name]
    audit=g.status(directory,read_closed_shards=True)
    assert shard.name in audit['unreadable_shards']
    with pytest.raises(ValueError,match='Unreadable'):
        g.pack(directory,tmp_path/'bad.npz',allow_incomplete=True)


def test_log_status_deduplicates_and_ignores_incomplete_lines(tmp_path):
    directory=tmp_path/'grid'
    g.prepare(directory,alpha=[.1],f_GeV=[1e19],chi=[.9,.05],shards=1,time_points=4)
    _,digest=g._manifest(directory)
    log=tmp_path/'worker.log'
    log.write_text(f'grid_manifest_sha256={digest} shard=0\n'
        'case 0: status=1, 0.005s\ncase 1: status=2, 0.100s\n'
        'case 0: status=3, 0.020s\ncase 1: sta')
    report=g.status(directory,logs=str(tmp_path/'*.log'))
    assert (report['pending'],report['complete'],report['failed'],report['physical_stop'])==(0,0,1,1)
    log.write_text('grid_manifest_sha256=wrong shard=0\n')
    with pytest.raises(ValueError,match='Log manifest mismatch'):
        g.status(directory,logs=str(log))


@pytest.mark.requires_data
def test_progress_monitor_while_another_process_holds_writer_open(tmp_path,monkeypatch):
    import subprocess,time
    directory=tmp_path/'grid'
    g.prepare(directory,alpha=[.1],f_GeV=[1e19],chi=[.05],shards=1,time_points=4)
    marker=tmp_path/'ready';release=tmp_path/'release'
    script='''
import sys,time
from pathlib import Path
import cloud_grid as g
directory,marker,release=map(Path,sys.argv[1:])
original=g._solve_two_level_case
def blocked(*args, **kwargs):
    marker.write_text('ready')
    deadline=time.monotonic()+20
    while not release.exists():
        if time.monotonic()>deadline:raise RuntimeError('test timeout')
        time.sleep(.01)
    return original(*args, **kwargs)
g._solve_two_level_case=blocked
g.run_shard(directory,0)
'''
    process=subprocess.Popen([sys.executable,'-c',script,str(directory),str(marker),str(release)],
        cwd=Path(g.__file__).parent,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        deadline=time.monotonic()+15
        while not marker.exists() and process.poll() is None and time.monotonic()<deadline:
            time.sleep(.02)
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            pytest.fail(f"Writer exited before monitor check: {stdout} {stderr}")
        assert marker.exists(),'Writer did not start'
        def forbidden(*args,**kwargs):raise AssertionError('Monitor opened HDF5')
        with monkeypatch.context() as scope:
            scope.setattr(g.h5py,'File',forbidden)
            report=g.status(directory)
            assert report['pending']==1 and report['writing_shards']==['shard_0000.h5']
            with pytest.raises(ValueError,match='still writing'):
                g.pack(directory,tmp_path/'live.npz',allow_incomplete=True)
        release.touch()
        stdout,stderr=process.communicate(timeout=30)
        assert process.returncode==0,(stdout,stderr)
        assert g.status(directory)['complete']==1
        assert not g.status(directory)['writing_shards']
    finally:
        release.touch()
        if process.poll() is None:
            process.terminate();process.communicate(timeout=10)


@pytest.mark.parametrize("model", ["legacy", "historical"])
def test_sharded_two_level_model_metadata_and_resume(tmp_path, model):
    directory = tmp_path / model
    config = g.prepare(
        directory, model=model, alpha=[.05, .1], f_GeV=[1e19, 1e18],
        chi=[.9, .04], time_points=12, t_range_yr=(.01, 1e7), shards=2,
    )
    assert g.run_shard(directory, 0, limit=1)["cases_run"] == 1
    with pytest.raises(ValueError, match="Incomplete grid"):
        g.pack(directory, tmp_path / "full.npz")
    assert g.run_shard(directory, 0)["cases_run"] == 3
    assert g.run_shard(directory, 0)["cases_run"] == 0
    assert g.run_shard(directory, 1)["cases_run"] == 4
    report = g.status(directory, read_closed_shards=True)
    assert report["complete"] == 8
    assert report["cloud_model"] == model
    packed = g.pack(directory, tmp_path / "full.npz")
    with np.load(packed, allow_pickle=False) as data:
        assert str(data["cloud_model"]) == model
        assert int(data["cloud_model_version"]) == config["cloud_model_version"]
        assert bool(data["valid_cases"].all())
        assert ("eps_convention" in data) == (model == "legacy")


def test_pack_rejects_foreign_shard_even_with_expected_filename(tmp_path):
    from shutil import copyfile

    first, second = tmp_path / "first", tmp_path / "second"
    options = dict(alpha=[.1], f_GeV=[1e19], chi=[.04], time_points=4, shards=1)
    g.prepare(first, model="legacy", **options)
    g.prepare(second, model="historical", **options)
    g.run_shard(second, 0)
    copyfile(second / "shard_0000.h5", first / "shard_0000.h5")
    with pytest.raises(ValueError, match="different manifest"):
        g.pack(first, tmp_path / "invalid.npz")


def test_retry_failed_legacy_extends_work_without_changing_manifest(tmp_path, monkeypatch):
    import cloud_grid_legacy as legacy

    folder = tmp_path / "legacy"
    g.prepare(folder, model="legacy", alpha=[.1], f_GeV=[1e15], chi=[.05, .9],
              time_points=12, t_range_yr=(.01, 1e4), shards=1)
    manifest = (folder / "manifest.json").read_bytes()
    original = legacy.solve_verified_two_level
    attempts = []

    def needs_extended_budget(initial, times, f, *, extended_work=False, **options):
        attempts.append(extended_work)
        if not extended_work:
            raise RuntimeError("work limit exceeded")
        return original(initial, times, f, extended_work=True, **options)

    monkeypatch.setattr(legacy, "solve_verified_two_level", needs_extended_budget)
    assert g.run_shard(folder, 0)["cases_run"] == 2
    assert g.status(folder)["failed"] == 1
    assert g.run_shard(folder, 0)["cases_run"] == 0
    assert g.run_shard(folder, 0, retry_failed=True)["cases_run"] == 1
    assert g.run_shard(folder, 0, retry_failed=True)["cases_run"] == 0
    assert (folder / "manifest.json").read_bytes() == manifest
    assert attempts == [False, True]
    packed = g.pack(folder, tmp_path / "retried.npz")
    with np.load(packed) as table:
        assert table["valid_cases"].all()
        np.testing.assert_array_equal(table["solver_retried"], [False, True])
        assert table["ode_backend"][1] == "conservative/Radau+Radau"
