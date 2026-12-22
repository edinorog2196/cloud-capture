"""Two-level and corrected evolution, stiff integration and resumable grid storage."""
from hashlib import sha256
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
from hashlib import sha256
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


@pytest.mark.parametrize('alpha0,mass', [(.07, 1.), (.15, .93)])
@pytest.mark.requires_data
def test_annihilation_matches_paper_equations_9_and_10(monkeypatch, alpha0, mass):
    """Isolate annihilation in both solvers; no SR or transition cancellation."""
    n = np.array([.03, .12])
    mu = c.a.mu_f(alpha0, 10.) * c.a.eV_to_Hz
    alpha = alpha0 * mass
    # Eq. 10 followed by Eq. 9, with n=N/(G M0^2), r=M/M0:
    # dn/dt = -mu D alpha^(4 ell+10) n^2/r^2.
    d = np.array([.011*(1-2.65*alpha), 6.5e-7*(1-1.74*alpha)])
    expected = -mu*d*alpha**np.array([14, 18])*n/mass**2
    state = np.r_[np.log(n), mass, .5*mass**2]

    # Capture the actual reference RHS, suppressing unrelated physics.
    captured = []
    class Captured(Exception): pass
    def capture(fun, *args, **kwargs):
        captured.append(fun)
        raise Captured()
    def no_sr(principal, *args):
        return np.ones(len(principal)), np.zeros(len(principal))
    with monkeypatch.context() as scope:
        scope.setattr(c.a, 'solve_ivp', capture)
        scope.setattr(c.a, '_level_frequencies_and_rates', no_sr)
        with pytest.raises(Captured):
            c.a.evolve_figure3([], two_level=True, alpha_initial=alpha0,
                include_scattering=False, include_gw_transitions=False,
                t_years=np.array([.01, 1.]), progress=False)
        reference = captured[0](0., state)
    np.testing.assert_allclose(reference, np.r_[expected, 0., 0.], rtol=2e-14)

    network = list(c._network('two_level', 'mass_quadrupole'))
    network[3] = np.full(2, -1000.)  # SR coefficients underflow to zero.
    for index in range(12, 17):
        network[index] = network[index][:0]  # No bound transitions.
    network = tuple(network)
    aa, cc = np.array([.01, .2]), np.array([0., 1.])
    table = np.zeros((2, 2, len(network[8])))
    params = np.array([alpha0, mu, 0., 0., 0., 1., 1., 0.])
    actual = c._rhs(0., state, network, aa, cc, table, params)
    np.testing.assert_allclose(actual, np.r_[expected, 0., 0.], rtol=2e-14)
    jac = c._jacobian(0., state, network, aa, cc, table, params)
    np.testing.assert_allclose(jac[:2, :2], np.diag(expected), rtol=2e-14)


@pytest.mark.requires_data
def test_compiled_population_jacobian_matches_directional_derivative():
    net=c._network('full','multipole')
    aa,cc,table=c.absorption_grid(.1)
    mu=c.a.mu_f(.1,10)*c.a.eV_to_Hz
    params=np.array([.1,mu,1e-78,(1/np.sqrt(c.a.GN_GEV)/1e17)**4,1.,1.,1.,0.])
    y=np.r_[np.linspace(-19,-9,33),.99,.4]
    time=np.log(1e8*c.a.yr_to_sec)
    jac=c._jacobian(time,y,net,aa,cc,table,params)
    rng=np.random.default_rng(1234)
    for _ in range(4):
        direction=np.r_[rng.normal(size=33),0.,0.]
        step=1e-5
        fd=(c._rhs(time,y+step*direction,net,aa,cc,table,params)
            -c._rhs(time,y-step*direction,net,aa,cc,table,params))/(2*step)
        # SR contributes a large population-independent log derivative. Its
        # subtraction limits the precision of a finite-difference check.
        roundoff=50*np.finfo(float).eps*np.abs(c._rhs(time,y,net,aa,cc,table,params))/step
        assert np.all(np.abs(jac@direction-fd)<2e-6*np.abs(fd)+roundoff+1e-8)


def test_corrected_physics_manifest_rejects_changed_defaults(tmp_path):
    import json
    config = g.prepare(tmp_path, model="corrected", alpha=[.1], f_GeV=[1e19], chi=[.9], time_points=8)
    assert config['engine_version'] == 5
    assert config['physics'] == c.DEFAULT_CORRECTED_PHYSICS
    assert config['physics']['gw_model'] == 'multipole'
    config['physics']['gw_model'] = 'mass_quadrupole'
    (tmp_path/'manifest.json').write_text(json.dumps(config))
    with pytest.raises(ValueError, match='physics mismatch'):
        g.run_shard(tmp_path, 0)


@pytest.mark.requires_data
def test_fused_scattering_matches_unfused_kernel_with_si_and_reverse_channels():
    net=c._network('full','multipole')
    aa,cc,table=c.absorption_grid(.1)
    n=np.geomspace(1e-18,1e-3,33);seed=1e-78
    mu=c.a.mu_f(.1,10)*c.a.eV_to_Hz
    for chi in [.15,.9]:
        freq,_=c.a._level_frequencies_and_rates(net[0],net[1],net[2],net[3],.099,chi,mu)
        omega_x=freq[net[9]]+freq[net[10]]-freq[net[8]]
        detuning=omega_x-net[11]*chi/(2*.099*(1+np.sqrt(1-chi**2)))
        for sg,fourth in [(0.,0.),(0.,1e12),(1.,0.),(1.,1e12)]:
            params=np.array([.1,mu,seed,fourth,sg,1.,1.,1.])
            absorption=c.a._bilinear_same_grid(table,aa,cc,.099,chi)*detuning*mu*.1**4*sg
            emission=net[7]*mu*.1**4*sg
            if fourth:
                ih,ie=net[18]
                absorption[ih],emission[ie]=c._mixed_coefficients(absorption[ih],emission[ie],
                    .099,mu,fourth,chi,True,net[19],.1)
            expected=c.a._accumulate_scattering(n,seed,*net[4:7],emission,*net[8:11],
                absorption,omega_x,net[11])
            actual=c._fused_scattering(n,seed,freq,net,c._interpolation_cell(aa,cc,.099,chi),
                table,params,.099,chi)
            for result,reference in zip(actual,expected):
                np.testing.assert_allclose(result,reference,rtol=3e-13,atol=1e-85)


def test_scattering_groups_require_contiguous_pairs_and_distinct_destinations():
    # Returning to (1,1) must start a new block. Coalescing those runs
    # would change the order of the floating-point additions.
    b = np.array([0, 2, 0, 2, 0])
    c_in = np.array([1, 1, 1, 1, 1])
    d_in = np.array([1, 1, 2, 1, 1])
    empty = np.empty(0, dtype=int)
    network = [None]*4 + [b, c_in, d_in, None, empty, empty, empty]
    emission, absorption = c._scattering_groups(network)
    np.testing.assert_array_equal(emission, [0, 2, 3, 5])
    np.testing.assert_array_equal(absorption, [0])
    b[2] = 2
    assert c._scattering_groups(network) is None


@pytest.mark.requires_data
def test_grouped_corrected_rhs_and_jacobian_are_exact_after_compaction():
    aa, cc, table = c.absorption_grid(.1)
    network, table = c._compact_zero_absorption(c._network('full', 'multipole'), table)
    groups = c._scattering_groups(network)
    assert all(len(offsets) < len(network[k]) for offsets, k in zip(groups, (4, 8)))
    mu = c.a.mu_f(.1, 5.)*c.a.eV_to_Hz
    seed = 1./(c.a.GN_GEV*(5.*c.a.MSUN_GEV)**2)
    rng = np.random.default_rng(100)
    for spin, quartic, coherent in ((.03, 0., 1.), (.72, 1.e12, 0.), (.998, 1.e12, 1.)):
        state = np.r_[rng.uniform(-200., -4., 33), .99, spin*.99**2]
        state[0:3] = [-2., -5., c._log_population_switch(seed)-.25]
        params = np.array([.1, mu, seed, quartic, 1., 1., coherent, 0.])
        args = (37., state, network, aa, cc, table, params, np.log(64.), 1.4)
        for kernel in (c._rhs, c._jacobian):
            np.testing.assert_array_equal(kernel(*args, groups), kernel(*args, None))


@pytest.mark.requires_data
def test_compact_channel_lookup_keeps_signed_detuning_and_full_flux():
    aa, cc, table = c.absorption_grid(.1)
    net, table = c._compact_zero_absorption(c._network('full', 'multipole'), table)
    wide = list(net)
    for k in (4, 5, 6, 8, 9, 10, 11):
        wide[k] = net[k].astype(np.int64)
        wide[k].setflags(write=False)
    assert net[11].min() < 0 < net[11].max()
    seed = 1./(c.a.GN_GEV*(5.*c.a.MSUN_GEV)**2)
    params = np.array([.1, c.a.mu_f(.1, 5.)*c.a.eV_to_Hz, seed, 1.e12, 1., 1., 1., 0.])
    for spin in (.03, .95):
        state = np.r_[np.linspace(-196., -4., 33), .98, spin*.98**2]
        inputs = aa, cc, table, params, np.log(64.), 1.4, c._scattering_groups(net)
        for kernel in (c._rhs, c._jacobian):
            np.testing.assert_array_equal(kernel(37., state, net, *inputs),
                                          kernel(37., state, tuple(wide), *inputs))


def test_gw_grid_cache_tracks_order_and_model_and_repairs_corruption(tmp_path, monkeypatch):
    levels = c.a.LEVELS_33[:4]
    calculate = c.a.gw_transition_network
    expected = calculate(levels, 'multipole')
    calls = []

    def counted(levels, model):
        calls.append(model)
        return calculate(levels, model)

    monkeypatch.setattr(c.a, "gw_transition_network", counted)
    for _ in range(2):
        actual = c._grid_gw_network(levels, 'multipole', tmp_path)
        for a, b in zip(expected, actual):
            np.testing.assert_array_equal(a, b, strict=True)
    assert calls == ['multipole']
    path, = tmp_path.glob("gw_transitions_*.npz")
    path.write_bytes(b"interrupted")
    repaired = c._grid_gw_network(levels, 'multipole', tmp_path)
    for a, b in zip(expected, repaired):
        np.testing.assert_array_equal(a, b, strict=True)
    c._grid_gw_network(levels[::-1], 'multipole', tmp_path)
    c._grid_gw_network(levels, 'mass_quadrupole', tmp_path)
    assert calls == ['multipole', 'multipole', 'multipole', 'mass_quadrupole']
    assert len(list(tmp_path.glob("gw_transitions_*.npz"))) == 3


def test_gw_grid_cache_failure_preserves_direct_network(tmp_path):
    levels = c.a.LEVELS_33[:4]
    directory = tmp_path / 'unavailable'
    directory.touch()
    with pytest.warns(RuntimeWarning, match="Could not persist GW"):
        actual = c._grid_gw_network(levels, 'multipole', directory)
    for a, b in zip(c.a.gw_transition_network(levels, 'multipole'), actual):
        np.testing.assert_array_equal(a, b, strict=True)


def test_cloud_endpoint_checks_cover_linear_tail_dense_samples_and_nonfinite_values():
    lower = np.array([-231.01, -231.02])
    y = np.array([-4., -230., .99, .8])
    limits = (lower, -230., 4., 1.4)
    assert c._check_cloud_state(y, *limits)
    y[1] = -230.5
    assert not c._check_cloud_state(y, *limits)
    for i, value in ((0, np.nan), (0, 4.1), (1, -231.03), (1, -np.inf), (2, .05),
                     (2, 1.4), (2, np.nan), (3, .99), (3, np.nan), (3, -np.inf)):
        invalid = y.copy()
        invalid[i] = value
        with pytest.raises(RuntimeError, match='Accepted state'):
            c._check_cloud_state(invalid, *limits)
        with pytest.raises(RuntimeError, match='Accepted state'):
            c._check_cloud_output(np.column_stack((y, invalid, y)), *limits)


@pytest.mark.parametrize('count', [2, 33])
@pytest.mark.parametrize('quartic', [0., 1e12])
def test_zero_absorption_compaction_keeps_fluxes_and_jacobian(count, quartic):
    levels = c.a.LEVELS_33[:count]
    empty = np.empty(0, dtype=np.int64)
    network = (
        np.array([level.n for level in levels]),
        np.array([level.ell for level in levels]),
        np.array([level.m for level in levels]), np.zeros(count),
        np.array([0]), np.array([1]), np.array([1]), np.array([2e-5]),
        np.array([0, 1, 1]), np.array([1, 0, 1]), np.array([1, 0, 0]),
        np.array([2, 0, -1]), empty, empty, np.empty(0),
        np.empty(0, dtype=np.bool_), empty, np.zeros(count),
        np.array([1, 0]), .6,
    )
    aa = np.array([.09, .11])
    cc = np.array([.1, .9])
    table = np.zeros((2, 2, 3), dtype=np.float32)
    table[0, 1, 2] = .11
    for array in (*network[:-1], table):
        array.setflags(write=False)

    compacted, small_table = c._compact_zero_absorption(network, table)
    assert len(compacted[8]) == 2
    assert compacted[18].tolist() == [0, 0]
    np.testing.assert_array_equal(small_table, table[:, :, 1:])
    assert not small_table.flags.writeable
    again, same_table = c._compact_zero_absorption(network, table)
    assert again is compacted and same_table is small_table

    # The zero gravitational contact column contributes for finite f. The
    # last column is nonzero only at one node but contributes in this cell.
    params = np.array([.1, 1., 1e-78, quartic, 1., 1., 1., 0.])
    state = np.r_[np.linspace(-12., -6., count), .99, .72]
    for kernel in (c._rhs, c._jacobian):
        original = kernel(6., state, network, aa, cc, table, params)
        result = kernel(6., state, compacted, aa, cc, small_table, params)
        np.testing.assert_array_equal(result, original)

    updated = table.copy()
    updated[1, 0, 0] = .12
    updated.setflags(write=False)
    restored_network, restored_table = c._compact_zero_absorption(network, updated)
    assert restored_network is network and restored_table is updated


@pytest.mark.requires_data
def test_normalized_absorption_table_scales_to_direct_coefficients():
    alpha=.1;mu_eV=c.a.mu_f(alpha,10)
    channels=[ch for ch in c.load_channels() if max(ch.b,ch.c,ch.d)<2]
    aa=np.array([.095,.1]);cc=np.array([.7,.9])
    _,direct=c.a.build_absorption_rate_grid(channels,c.a.LEVELS_33[:2],aa,cc,
        alpha,mu_eV,progress=False)
    _,normalized=c.a.build_absorption_rate_grid(channels,c.a.LEVELS_33[:2],aa,cc,
        1.,1/c.a.eV_to_Hz,progress=False,factor_out_detuning=True)
    assert (normalized>=0).all()
    for i,alpha_at_node in enumerate(aa):
        for j,chi in enumerate(cc):
            frequencies=[c.a._frequency(level,alpha_at_node,chi) for level in c.a.LEVELS_33[:2]]
            horizon=chi/(2*alpha_at_node*(1+np.sqrt(1-chi**2)))
            detuning=np.array([frequencies[ch.c]+frequencies[ch.d]-frequencies[ch.b]-ch.m_x*horizon
                               for ch in channels if ch.kind=='absorption'])
            expected=normalized[i,j]*detuning*(mu_eV*c.a.eV_to_Hz)*alpha**4
            np.testing.assert_allclose(direct[i,j],expected,rtol=1e-12,atol=1e-80)


@pytest.mark.requires_data
def test_compiled_gravitational_rhs_matches_reference_equations(monkeypatch):
    aa,cc,table=c.absorption_grid(.1)
    mu=c.a.mu_f(.1,10)*c.a.eV_to_Hz
    captured=[]
    class Captured(Exception):pass
    def capture(fun,*args,**kwargs):
        captured.append(fun)
        raise Captured()
    monkeypatch.setattr(c.a,'solve_ivp',capture)
    with pytest.raises(Captured):
        c.a.evolve_figure3(c.load_channels(),progress=False,
            t_years=np.array([.01,1e10]),
            prepared_rate_grid=(aa,cc,table.astype(float)*mu*.1**4),
            prepared_rate_grid_is_prefactor=True)
    net=c._network('full','multipole')
    seed=1/(c.a.GN_GEV*(10*c.a.MSUN_GEV)**2)
    parameters=np.array([.1,mu,seed,0.,1.,1.,1.,0.])
    for chi in [.25,.6,.9]:
        y=np.r_[np.linspace(-25,-10,33),.99,chi*.99**2]
        time=np.log(1e8*c.a.yr_to_sec)
        expected=captured[0](time,y)
        actual=c._rhs(time,y,net,aa,cc,table,parameters)
        np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=1e-10)


@pytest.mark.requires_data
def test_physical_horizon_zero_controls_real_channel_rhs_and_jacobian():
    from scipy.optimize import brentq

    channel=next(ch for ch in c.load_channels()
                 if (ch.b,ch.c,ch.d,ch.kind)==(2,1,1,'absorption'))
    assert channel.m_x==channel.ell_x==1
    alpha0,alpha=.2,.196
    aa=np.linspace(.65*alpha0,1.025*alpha0,16)
    cc=np.linspace(1e-7,.95,56)
    arguments=([channel],c.a.LEVELS_33,aa,cc,1.,1/c.a.eV_to_Hz)
    _,signed=c.a.build_absorption_rate_grid(*arguments,progress=False,use_numba=False)
    _,prefactor=c.a.build_absorption_rate_grid(*arguments,progress=False,
                                               factor_out_detuning=True)
    assert (prefactor>0).all()
    b,spawn=channel.b,channel.c

    def partner_frequency(chi):
        bound=c.a.LEVELS_33
        return 2*c.a._frequency(bound[spawn],alpha,chi)-c.a._frequency(bound[b],alpha,chi)

    def detuning(chi):
        return partner_frequency(chi)-chi/(2*alpha*(1+np.sqrt(1-chi**2)))

    root=brentq(detuning,.67,.69)
    assert root==pytest.approx(.6780171245018932,abs=1e-12)
    old_sign_test=.6782438358657079
    assert c.a._bilinear_same_grid(signed.astype(np.float32),aa,cc,alpha,old_sign_test)[0]>0
    assert detuning(old_sign_test)<0

    # Isolate this real self-scattering channel while retaining the normal
    # horizon state, population derivatives, and black-hole flux weights.
    network=list(c._network('full','multipole'))
    network[3]=np.full(len(network[0]),-1000.)
    for index in range(4,8):
        network[index]=network[index][:0]
    column=np.flatnonzero((network[8]==b)&(network[9]==spawn)&(network[10]==spawn))[0]
    for index in range(8,12):
        network[index]=network[index][column:column+1]
    network=tuple(network)
    population=np.full(len(network[0]),.01)
    population[b]=.04
    seed=.005
    parameters=np.array([alpha0,1.,seed,0.,1.,0.,0.,0.])
    mass=alpha/alpha0
    for chi in (root-2e-4,root,old_sign_test):
        y=np.r_[np.log(population),mass,chi*mass**2]
        coefficient=c.a._bilinear_same_grid(prefactor,aa,cc,alpha,chi)[0]*alpha0**4*detuning(chi)
        forward=population[spawn]**2*(population[b]+seed)
        reverse=population[b]*(population[spawn]+seed)**2
        rate=coefficient*(forward if chi<=root else reverse)
        expected=np.zeros(len(y))
        expected[[b,spawn,-2,-1]]=rate*np.array([
            1/population[b],-2/population[spawn],alpha0*partner_frequency(chi),1.,
        ])
        rhs=c._rhs(0.,y,network,aa,cc,prefactor,parameters)
        np.testing.assert_allclose(rhs,expected,rtol=1e-10,atol=1e-27)
        horizon=partner_frequency(chi)-detuning(chi)
        assert rhs[-2]-alpha0*horizon*rhs[-1]>=-1e-34
        jac=c._jacobian(0.,y,network,aa,cc,prefactor,parameters)
        for idx in (b,spawn):
            step=np.zeros(len(y))
            step[idx]=1e-5
            fd=(c._rhs(0.,y+step,network,aa,cc,prefactor,parameters)
                -c._rhs(0.,y-step,network,aa,cc,prefactor,parameters))/(2*step[idx])
            np.testing.assert_allclose(jac[:,idx],fd,rtol=1e-9,atol=1e-27)


@pytest.mark.requires_data
def test_trajectory_cache_and_physical_normalization(tmp_path):
    options=dict(alpha_initial=.1,chi_initial=.9,f_GeV=1e15,
        t_years=np.geomspace(.01,1e10,100))
    first=c.solve_cloud_cached(cache_directory=tmp_path,**options)
    second=c.solve_cloud_cached(cache_directory=tmp_path,**options)
    assert not first['cache_hit'] and second['cache_hit']
    np.testing.assert_array_equal(first['qc'],second['qc'])
    np.testing.assert_allclose(first['qc'],.1*first['occupation']/first['mass_ratio'])
    assert first['stop_reason']=='final_time'
    path,=tmp_path.glob('cloud_*.npz')
    with np.load(path) as saved:
        payload=dict(saved)
    payload['qc']=np.zeros_like(payload['qc'])
    np.savez_compressed(path,**payload)
    recovered=c.solve_cloud_cached(cache_directory=tmp_path,**options)
    assert not recovered['cache_hit']
    np.testing.assert_array_equal(first['qc'],recovered['qc'])
    assert c.solve_cloud_cached(cache_directory=tmp_path,**options)['cache_hit']


@pytest.mark.parametrize("budget", [{}, {"max_nfev": 2048, "max_runtime_s": 60.}])
def test_corrected_retry_preserves_accuracy_and_honors_explicit_budget(tmp_path, monkeypatch, budget):
    import h5py

    g.prepare(tmp_path, model="corrected", alpha=[.1], f_GeV=[1e15], chi=[.9],
              time_points=8, shards=1, options=budget)
    attempts = []

    def exhausted(**options):
        attempts.append(options)
        raise RuntimeError("Solver work/time budget exceeded; case not accepted")

    monkeypatch.setattr(g, "solve_cloud", exhausted)
    assert g.run_shard(tmp_path, 0)["new_failures"] == 1
    assert g.run_shard(tmp_path, 0, retry_failed=True)["failed"] == 1
    retry = attempts[1]
    assert (retry["method"], retry["rtol"], retry["atol"], retry["max_step"]) == (
        "stiff_radau", 5.e-6, 5.e-9, .04)
    assert retry["max_nfev"] == budget.get("max_nfev", 12_000_000)
    assert retry["max_runtime_s"] == budget.get("max_runtime_s", 3*3600.)
    with h5py.File(tmp_path/"shard_0000.h5") as shard:
        assert shard["valid_output_count"][0] == 0
        assert np.isnan(shard["results"][0]).all()


def test_absorption_cache_is_keyed_by_exact_channel_input(tmp_path, monkeypatch):
    import pickle

    path = tmp_path / f'qc_auger_channels_v{c.a.CHANNEL_CACHE_VERSION}.pkl'

    def coefficients(channels, levels, alpha, chi, *args, **kwargs):
        return None, np.full((len(alpha), len(chi), len(channels)), channels[0].epsilon)

    monkeypatch.setattr(c.a, 'build_absorption_rate_grid', coefficients)
    outputs = []
    digests = []
    for epsilon in (.125, .25):
        payload = pickle.dumps([c.a.Channel(1, 0, 0, epsilon, 0, 0, 'absorption')])
        path.write_bytes(payload)
        digest = sha256(payload).hexdigest()
        digests.append(digest)
        _, _, table = c.absorption_grid(.1, cache_directory=tmp_path, n_alpha=2, n_chi=2,
                                        channel_sha256=digest)
        outputs.append(table[0, 0, 0])
    assert outputs == [.125, .25]
    assert len(list(tmp_path.glob('cloud_absorption_*.npz'))) == 2
    with pytest.raises(ValueError, match='Auger channel cache SHA-256 mismatch'):
        c.absorption_grid(.1, cache_directory=tmp_path, n_alpha=2, n_chi=2,
                          channel_sha256=digests[0])
    _, _, latest=c.absorption_grid(.1,cache_directory=tmp_path,n_alpha=2,n_chi=2,
                                 channel_sha256=digests[-1])
    for derived in tmp_path.glob('cloud_absorption_*.npz'):
        with np.load(derived) as saved:
            payload=dict(saved)
        payload['table']=np.zeros_like(payload['table'])
        np.savez_compressed(derived,**payload)
    _, _, repaired=c.absorption_grid(.1,cache_directory=tmp_path,n_alpha=2,n_chi=2,
                                   channel_sha256=digests[-1])
    np.testing.assert_array_equal(latest,repaired)
    assert not repaired.flags.writeable
    for derived in tmp_path.glob('cloud_absorption_*.npz'):
        archive=derived.read_bytes()
        derived.write_bytes(archive[:len(archive)//2])
    _, _, repaired=c.absorption_grid(.1,cache_directory=tmp_path,n_alpha=2,n_chi=2,
                                   channel_sha256=digests[-1])
    np.testing.assert_array_equal(latest,repaired)


def test_trajectory_digest_is_checked_even_on_cache_hit(tmp_path,monkeypatch):
    channel_path=tmp_path/'channels.pkl'
    first_bytes,second_bytes=b'first payload',b'other payload'
    channel_path.write_bytes(first_bytes)
    monkeypatch.setattr(c,'_channel_cache_path',lambda cache_directory=None:channel_path)
    cache=tmp_path/'trajectories'
    calls=[]

    def fake_solve(**options):
        calls.append(options['channel_sha256'])
        return dict(time_years=np.array([1.,2.]),mu_times=np.array([1.,2.]),
            occupation=np.array([[0.,0.]]),qc=np.array([[0.,0.]]),qc_total=np.array([0.,0.]),
            mass_ratio=np.array([1.,1.]),chi=np.array([.9,.9]),alpha=np.array([.1,.1]),
            levels=np.array(['211']),mu_eV=1.,nfev=0,njev=0,nlu=0,valid_output_count=2,
            runtime_s=0.,stop_reason='final_time',
            physics={'engine_version':c.ENGINE_VERSION,'channel_sha256':calls[-1]})

    monkeypatch.setattr(c,'solve_cloud',fake_solve)
    first=c.solve_cloud_cached(cache_directory=cache,channel_sha256=sha256(first_bytes).hexdigest())
    assert c.solve_cloud_cached(cache_directory=cache,channel_sha256=first['physics']['channel_sha256'])['cache_hit']
    channel_path.write_bytes(second_bytes)
    with pytest.raises(ValueError,match='Auger channel cache SHA-256 mismatch'):
        c.solve_cloud_cached(cache_directory=cache,channel_sha256=first['physics']['channel_sha256'])
    assert not c.solve_cloud_cached(cache_directory=cache,channel_sha256=sha256(second_bytes).hexdigest())['cache_hit']
    assert len(set(calls))==len(calls)==2


@pytest.mark.requires_data
@pytest.mark.parametrize("alpha, n322, spin", [
    (.05, 1.206e-7, .1957), (.10, 2.596e-4, .1942),
    (.15, 5.898e-4, .2869), (.20, 3.978e-4, .3760),
])
def test_foster_rodd_pure_gravity_anchors(alpha, n322, spin):
    """Approximate traced values from arXiv:2611.18833v1, Figs. 3 and S1.

    These are checkpoints for the gravitational cascade. The allowed offsets
    include the local rate approximations as well as plot-reading uncertainty.
    """
    r = c.solve_cloud(alpha_initial=alpha, chi_initial=.9, mass_initial_msun=10.,
                      f_GeV=np.inf, t_years=[1.e-5, 1.e5, 1.e8, 1.e10])
    assert r["stop_reason"] == "final_time"
    assert r["occupation"][1, -1] == pytest.approx(n322, rel=.10, abs=0.)
    assert r["chi"][-1] == pytest.approx(spin, abs=.001)
    if alpha == .1:
        assert r["occupation"][0, 1] == pytest.approx(5.168e-4, rel=.05)
        assert r["occupation"][1, 2] == pytest.approx(6.949e-4, rel=.04)


@pytest.mark.slow
@pytest.mark.requires_data
def test_published_322_regrowth_matches_direct_evolution(tmp_path):
    """Exercise a real cell around Fig. 3 at the production time resolution."""
    import fast_rates as rates

    cfg = g.prepare(tmp_path/"template", model="corrected")
    axes = cfg["axes"]
    i = np.searchsorted(axes["alpha"], .1)
    j = np.searchsorted(-np.array(axes["chi"]), -.9)
    folder = tmp_path/"cell"
    cell = g.prepare(folder, model="corrected", alpha=axes["alpha"][i-1:i+1],
                     chi=axes["chi"][j-1:j+1], f_GeV=axes["f_GeV"][:2],
                     mu_times=cfg["mu_times"], shards=2, pin_channels=True)
    for shard in range(2):
        assert g.run_shard(folder, shard)["failed"] == 0
    data = rates.prepare_cloud_qc_tab_data(g.publish(folder, tmp_path/"packed"))
    ages = np.unique(np.r_[np.geomspace(3e7, 1.2e8, 101), 1e8])
    direct = c.solve_cloud(t_years=np.r_[1.e-5, ages], f_GeV=1.e19,
                           channel_sha256=cell["auger_channels_sha256"])
    values = np.array([rates._cloud_evolution_at_age(t, c.a.mu_f(.1, 10.), .1,
                       1.e19, .9, *data[:11], True) for t in ages])
    assert values[:, 4].all() and direct["stop_reason"] == "final_time"
    err = np.abs(values[:, 1] / direct["qc"][1, 1:] - 1.)
    assert err[np.searchsorted(ages, 1e8)] < .02
    assert np.median(err) < .02
