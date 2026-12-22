"""Resumable, one-file-per-worker qc grids. No jobs are submitted by this module.

Use ``python cloud_grid.py --help``. Shards never share an HDF5 writer.
The default grid follows the production NPZ layout.
HDF5 shards are internal checkpoint files; no jobs are submitted here.
"""
import argparse
import glob
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
from time import perf_counter
import warnings
import zipfile
from uuid import uuid4

import h5py
import numpy as np

if __package__:
    from . import cloud_grid_pack as pack_io
    from .cloud_evolution import (
        CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F, CONSERVATIVE_TWO_LEVEL_VERSION,
        DEFAULT_CORRECTED_PHYSICS, ENGINE_VERSION,
        channel_cache_sha256, corrected_solver_method, solve_cloud,
    )
    from .cloud_grid_legacy import solve_parameter_table
    from .cloud_sampling import DEFAULT_QC_MAX_AGE_YR, SAMPLING, dense_times, retain_samples
    from .core import Enlm_over_mu, chi_saturated, eV_to_Hz, mu_f, yr_to_sec
    from .data_io import file_sha256
else:
    import cloud_grid_pack as pack_io
    from cloud_evolution import (
        CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F, CONSERVATIVE_TWO_LEVEL_VERSION,
        DEFAULT_CORRECTED_PHYSICS, ENGINE_VERSION,
        channel_cache_sha256, corrected_solver_method, solve_cloud,
    )
    from cloud_grid_legacy import solve_parameter_table
    from cloud_sampling import DEFAULT_QC_MAX_AGE_YR, SAMPLING, dense_times, retain_samples
    from core import Enlm_over_mu, chi_saturated, eV_to_Hz, mu_f, yr_to_sec
    from data_io import file_sha256

COLUMNS=('qc211','qc322','qc_total','chi','alpha','eps211','eps322')
AXES=('alpha','f_GeV','chi','mass_msun')
MODEL_VERSIONS = {'legacy': CONSERVATIVE_TWO_LEVEL_VERSION, 'corrected': ENGINE_VERSION, 'historical': 1}
_LEGACY_REUSE_BYTES = 64 * 1024**2


def production_axes(model, alpha_max=.2):
    """Return the shared input grid for paired rate scans, or the paper archive axes.

    Use every production decay constant. For the corrected model add three
    log midpoints across the observed quartic interference feature.
    Halve the log-alpha intervals above
    0.03, where 322 growth and finite-f interference compete within the age
    window. Preserve the old alpha and spin nodes and include the benchmark
    points from Foster and Rodd (arXiv:2611.18833), Figs. 3 and S1.
    """
    if model not in MODEL_VERSIONS:
        raise ValueError('Unknown cloud model')
    if not .005 < alpha_max <= .2:
        raise ValueError('Require 0.005<alpha_max<=0.2')
    alpha = np.geomspace(.005, alpha_max, 60)
    spin = np.linspace(.998, .01, 50)
    if model == 'historical':
        return alpha, np.logspace(19, 15, 25), spin
    mid = np.sqrt(alpha[:-1]*alpha[1:])[alpha[:-1] >= .03]
    anchors = np.array([.05, .10, .15])
    alpha = np.unique(np.r_[alpha, mid, anchors[anchors < alpha_max]])
    f = np.logspace(19, 15, 64)
    if model == 'corrected':
        mid_f = np.sqrt(f[:-1]*f[1:])
        f = np.sort(np.r_[f, mid_f[(mid_f >= 4.5e16) & (mid_f <= 6.9e16)]])[::-1]
    return alpha, f, np.sort(np.r_[spin, .9])[::-1]


def notebook_time_axis(alpha, reference_mass=5., t_range_yr=(.01, DEFAULT_QC_MAX_AGE_YR), time_points=512):
    r"""Return the base time axis and physical cutoffs in notebook units.

    $\tau_{ik}=\mu_i t_k$ with $\mu_i=\alpha_i/(G M_i)$, as in Khalaf et al.
    (arXiv:2609.12052), Eqs. (S4a–d). Include every row's upper endpoint.
    The original notebook rounds the conversion to $4.79428 \times 10^{31}$
    inverse GeV per year.
    """
    unit = 4.79428e31
    mus = np.array([mu_f(x, reference_mass) for x in alpha])
    cutoffs = mus*1e-9*unit*t_range_yr[1]
    base = np.geomspace(mus.min()*1e-9*unit*t_range_yr[0], cutoffs.max(), int(time_points))
    return np.unique(np.r_[base, cutoffs]), cutoffs, unit


def _source_id():
    """Identify the solver and checkpoint implementation used for this grid."""
    files = ('cloud_evolution.py','cloud_grid.py','cloud_grid_legacy.py','cloud_legacy_dop.py',
             'cloud_sampling.py','cloud_qc.py','qc_auger.py','core.py',
             'cloud_grid_pack.py','cloud_legacy_refine.py')
    return {name: file_sha256(Path(__file__).with_name(name)) for name in files}


def _pilot_grid(model, alpha_max, age_range):
    """Select production nodes and keep the full clock, including known stiff rows."""
    axes = production_axes(model, alpha_max)
    # Targets select corrected case 314345 and legacy case 201067 on the
    # production axes. Nearby parameter combinations exercise the other branches.
    hard_point = {'corrected': (.194, 1.e15, .373),
                  'legacy': (.081, 3.87e16, .514),
                  'historical': (.1, 1.e15, .05)}[model]
    selected = {}
    for name, axis, easy, hard in zip(AXES[:3], axes, (.05, 1.e19, .9), hard_point):
        indices = np.unique([np.abs(np.log(axis / x)).argmin() for x in (easy, hard)])
        selected[name] = axis[indices]
    selected['mu_times'] = notebook_time_axis(axes[0], t_range_yr=age_range)[0]
    return selected


def _corrected_physics(options):
    """Resolve the physical choices recorded in each corrected manifest."""
    options = options or {}
    if 'quartic_closure' in options:
        raise ValueError('The quartic closure is fixed by the engine version')
    return {name: options.get(name, default)
            for name, default in DEFAULT_CORRECTED_PHYSICS.items()}


def check_timing_source(older, current, path):
    """Timing hints must refer to exactly the same case order and model."""
    for field in ('layout', 'cloud_model', 'engine_version', 'physics', 'auger_channels_sha256'):
        if older.get(field) != current.get(field):
            raise ValueError(f'Timing source has incompatible {field}: {path}')
    for axis in AXES:
        before, after = older['axes'][axis], current['axes'][axis]
        if len(before) != len(after) or not np.allclose(before, after, rtol=1e-13, atol=0):
            raise ValueError(f'Timing source has incompatible {axis} coordinates: {path}')


def _timed_partition(config, root):
    """Split costly stretches of a previous table without importing any solutions."""
    model, version = config['cloud_model'], config['engine_version']
    path = Path(root) / 'download' / f'qc_table_alpha_f_chi_{model}_v{version}.npz'
    if not path.is_file():
        return None  # The scheduler can still rank uniform shards from old snapshots.
    total = int(np.prod([len(config['axes'][axis]) for axis in AXES]))
    with np.load(path, allow_pickle=False) as prior:
        check_timing_source(json.loads(str(prior['manifest_json'])), config, path)
        seconds = prior['runtime_s']
        valid = prior['valid_cases']
        if (bool(prior['incomplete']) or valid.shape != (total,) or valid.dtype.kind != 'b'
                or not valid.all() or seconds.shape != (total,) or seconds.dtype.kind != 'f'
                or not np.isfinite(seconds).all() or np.any(seconds < 0)
                or not np.isfinite(seconds.sum())):
            raise ValueError(f'Invalid timing data in {path}')
    if not seconds.any():
        return None
    # Reserve a quarter of the weight for row count. Even stretches of cheap
    # cases cost checkpoint I/O and should stay within about 4x the usual size.
    shards = config['shards']
    work = np.cumsum(.25 + .75 * seconds / seconds.mean())
    targets = np.linspace(0., work[-1], shards + 1)[1:-1]
    edges = [0]
    for i, stop in enumerate(np.searchsorted(work, targets) + 1, start=1):
        # A single slow trajectory can straddle multiple targets.
        edges.append(min(total - shards + i, max(edges[-1]+1, int(stop))))
    edges.append(total)
    cost = np.add.reduceat(seconds, edges[:-1])
    order = np.argsort(-cost, kind='stable').tolist()
    return dict(edges=edges, order=order, runtime_sha256=sha256(seconds.tobytes()).hexdigest())


def _check_partition(config):
    if 'partition' not in config:
        return
    total = int(np.prod([len(config['axes'][axis]) for axis in AXES]))
    shards, plan = config['shards'], config['partition']
    edges, order = plan['edges'], plan['order']
    if (not re.fullmatch('[a-f0-9]{64}', plan.get('runtime_sha256', ''))
            or len(edges) != shards+1 or edges[0] != 0 or edges[-1] != total
            or any(type(x) is not int for x in edges + order)
            or any(a >= b for a, b in zip(edges, edges[1:]))
            or sorted(order) != list(range(shards))):
        raise ValueError('Invalid timing-based grid partition')


def prepare(directory, *, alpha=None, f_GeV=None, chi=None, alpha_max=.2,
            Mbh_initial_reference=5., t_range_yr=(.01,DEFAULT_QC_MAX_AGE_YR), time_points=512,
            mu_times=None, shards=480, options=None, model='legacy', pin_channels=False,
            dry_run=False, timing_root=None):
    r"""Prepare a notebook-layout manifest for the selected cloud model.

    Rows share $M_i$ and the time axis $\tau=\mu t$, with
    $\mu=\alpha_i/(GM_i)$ and each row's cutoff $\tau_{\rm max}=\mu t_{\rm max}$.
    The columns store $\varepsilon_s=N_s/(GM_i^2)$, $\chi(t)$ and $\alpha(t)$,
    so $q_{c,s}=\alpha_i^2\varepsilon_s/\alpha(t)$ as in Khalaf et al.
    (arXiv:2609.12052), Eq. (S5). Two-level evolution follows Eqs. (S4a,b).
    The corrected solver includes Auger transitions from Foster and Rodd
    (arXiv:2611.18833), Eqs. (S51)–(S54).

    Set pin_channels to require the same Auger cache content in every worker.
    Set dry_run to validate and return the manifest without writing it.
    An optional timing_root supplies previous runtimes for a fresh partition.
    """
    if model not in MODEL_VERSIONS:
        raise ValueError('Choose legacy, corrected or historical evolution')
    if pin_channels and model != 'corrected':
        raise ValueError('Only corrected grids use an Auger channel cache')
    options = options or {}
    if 'channel_sha256' in options:
        raise ValueError('Use pin_channels to set the Auger input digest')
    if model != 'corrected' and set(options) - {'method', 'max_step', 'qc_max'}:
        raise ValueError('Two-level grid options are method, max_step and qc_max')
    directory = Path(directory)
    if dry_run:
        for parent in (directory, *directory.parents):
            if (parent.exists() or parent.is_symlink()) and not parent.is_dir():
                raise NotADirectoryError(f'Grid path contains a file: {parent}')
    else:
        directory.mkdir(parents=True, exist_ok=True)
    defaults = production_axes(model, alpha_max)
    axes = [axis if custom is None else np.asarray(custom, float)
            for axis, custom in zip(defaults, (alpha, f_GeV, chi))]
    for axis in axes:
        if axis.ndim!=1 or not len(axis) or np.any(~np.isfinite(axis)) or np.any(axis<=0):
            raise ValueError('Axes must be finite, positive, nonempty vectors')
        delta=np.diff(axis)
        if len(delta) and not (np.all(delta>0) or np.all(delta<0)):
            raise ValueError('Each axis must be strictly monotonic')
    if max(axes[0])>.2 or max(axes[2])>=1:raise ValueError('Require alpha<=0.2, chi<1')
    tmin,tmax=map(float,t_range_yr)
    if not 0<tmin<tmax<np.inf or not 0<Mbh_initial_reference<np.inf or time_points<2:
        raise ValueError('Invalid time range, reference mass or time_points')
    default_tau, cutoffs, notebook_year_GeV = notebook_time_axis(
        axes[0], Mbh_initial_reference, (tmin,tmax), time_points)
    tau = default_tau if mu_times is None else np.asarray(mu_times,float)
    if tau.ndim!=1 or len(tau)<2 or np.any(~np.isfinite(tau)) or np.any(tau<=0) or np.any(np.diff(tau)<=0):
        raise ValueError('mu_times must be finite, positive and strictly increasing')
    if any(np.count_nonzero(tau<=cutoff)<2 for cutoff in cutoffs):
        raise ValueError('Each alpha needs at least two time samples before its cutoff')
    forbidden={'alpha_initial','chi_initial','mass_initial_msun','f_GeV','t_years'}
    if forbidden.intersection(options or {}):raise ValueError('Case parameters belong in the axes')
    count=int(np.prod([len(x) for x in axes]))
    if shards<1:raise ValueError('shards must be positive')
    config=dict(schema=4,layout='notebook_npz',engine_version=MODEL_VERSIONS[model],
        source_sha256=_source_id(),
        cloud_model=model,cloud_model_version=MODEL_VERSIONS[model],
        axes={k:x.tolist() for k,x in zip(AXES,axes+[np.array([Mbh_initial_reference])])},
        mu_times=tau.tolist(),Mbh_initial_reference=float(Mbh_initial_reference),
        t_range_yr=[tmin,tmax],notebook_year_GeV=notebook_year_GeV,
        shards=min(int(shards),count),options=options,columns=list(COLUMNS),
        result_columns=['eps211','eps322','a_st','alpha'],
        eps_convention='N/(G*M_initial^2)' if model != 'historical' else None,
        time_convention='tau=mu*t')
    if model == 'corrected':
        config['physics'] = _corrected_physics(options)
    if (model == 'legacy' and not options and (tmin, tmax) == (.01, DEFAULT_QC_MAX_AGE_YR)
            and np.isin(cutoffs, tau).all()):
        config['legacy_log_retry'] = True
    if model != 'historical':
        config['sampling'] = SAMPLING
    if pin_channels:
        config['auger_channels_sha256'] = channel_cache_sha256()
    path=directory/'manifest.json'
    # A resume must keep exactly the partition used to write its checkpoints,
    # even if the earlier timing table is no longer mounted.
    if path.exists():
        partition = json.loads(path.read_text()).get('partition')
    else:
        partition = _timed_partition(config, timing_root) if timing_root else None
    if partition is not None:
        config['partition'] = partition
        _check_partition(config)
    payload=json.dumps(config,sort_keys=True,indent=2)+'\n'
    if path.exists():
        existing=path.read_text()
        if existing==payload:
            return config
        raise ValueError('Directory contains a different grid; choose a new directory')
    if not dry_run:
        path.write_text(payload)
    return config


def _time_axis(config):
    r"""Return the shared dimensionless time axis $\tau=\mu t$."""
    return np.asarray(config['mu_times'])


def _manifest(directory):
    payload=(Path(directory)/'manifest.json').read_text()
    config=json.loads(payload)
    model = config.get('cloud_model')
    expected = MODEL_VERSIONS.get(model)
    if (expected is None or config['engine_version'] != expected
            or config.get('cloud_model_version', expected) != expected):
        raise ValueError(f'Engine version mismatch for {model}; prepare a new directory')
    if config.get('layout') != 'notebook_npz':
        raise ValueError('Expected a notebook-layout grid manifest')
    if 'channel_sha256' in config.get('options', {}):
        raise ValueError('A grid manifest cannot set the Auger input digest in solver options')
    if model == 'corrected' and config.get('physics') != _corrected_physics(config['options']):
        raise ValueError('Corrected physics mismatch, prepare a new grid directory')
    if model != 'corrected' and set(config.get('options', {})) - {'method', 'max_step', 'qc_max'}:
        raise ValueError('Unexpected two-level solver options')
    if 'source_sha256' in config and config['source_sha256'] != _source_id():
        raise ValueError('Grid solver sources changed, restore the matching release or use a new directory')
    if config.get('sampling') is not None and config['sampling'] != SAMPLING:
        raise ValueError('Unsupported grid sampling, prepare a new directory')
    _check_partition(config)
    return config,sha256(payload.encode()).hexdigest()


def _case(config,index):
    axes=[config['axes'][k] for k in AXES]
    coordinate=np.unravel_index(index,tuple(map(len,axes)))
    return [axes[k][j] for k,j in enumerate(coordinate)]


def _shard_bounds(total, config, shard):
    shards = config['shards']
    if not 0 <= shard < shards:
        raise ValueError(f'Shard {shard} is outside the manifest range 0..{shards-1}')
    if 'partition' in config:
        edges = config['partition']['edges']
        return edges[shard], edges[shard+1]
    return total * shard // shards, total * (shard + 1) // shards


def _validate_shard(saved, path, digest, low, high, time_count):
    if (saved.attrs.get('manifest_sha256') != digest
            or saved.attrs.get('first_case') != low):
        raise ValueError(f'Shard {path.name} belongs to a different manifest or case range')
    required = {'results', 'status', 'nfev', 'runtime_s', 'valid_output_count', 'message'}
    if missing := required.difference(saved):
        raise ValueError(f"Shard {path} is missing datasets {', '.join(sorted(missing))}. "
                         'If this is an interrupted empty checkpoint, move it aside before retrying.')
    if (saved['status'].shape != (high - low,)
            or saved['results'].shape != (high - low, time_count, len(COLUMNS))):
        raise ValueError(f'Shard {path.name} has an incompatible shape')


def _ensure_shard_diagnostics(saved, rows):
    """Add current diagnostic columns independently when resuming older shards."""
    for name, dtype in {
        'njev':'i8', 'nlu':'i8', 'warning_count':'i4', 'retried':bool,
        'warnings':h5py.string_dtype(), 'backend':h5py.string_dtype(),
    }.items():
        if name not in saved:
            saved.create_dataset(name, shape=(rows,), dtype=dtype)


def _initialize_shard(path, digest, low, high, time_count):
    """Publish a checkpoint only after all of its required datasets are on disk."""
    with tempfile.TemporaryDirectory(prefix='.shard_init_', dir=path.parent) as directory:
        temporary = Path(directory)/path.name
        with h5py.File(temporary, 'w') as saved:
            saved.attrs['manifest_sha256'] = digest
            saved.attrs['first_case'] = low
            rows = high - low
            saved.create_dataset('results', shape=(rows,time_count,len(COLUMNS)),
                dtype='f8', fillvalue=np.nan,
                chunks=(1,time_count,len(COLUMNS)), compression='lzf')
            saved.create_dataset('status', data=np.zeros(rows, dtype='u1'))
            saved.create_dataset('nfev', data=np.zeros(rows, dtype='i8'))
            saved.create_dataset('runtime_s', data=np.zeros(rows))
            saved.create_dataset('valid_output_count', data=np.zeros(rows, dtype='i4'))
            saved.create_dataset('message', shape=(rows,), dtype=h5py.string_dtype())
            _ensure_shard_diagnostics(saved, rows)
        try:
            path.hardlink_to(temporary)
        except FileExistsError:
            # Another worker initialized this path. The HDF5 writer lock
            # and manifest validation still apply when either worker opens it.
            pass


def _solve_two_level_case(model, alpha, f, chi, mass, times, config, *, extended_work=False):
    r"""Tabulate $(q_c,\chi,\alpha,\varepsilon_s)$ for either two-level model.

    The occupation rates follow Khalaf et al. (arXiv:2609.12052), Eqs. (S4a,b).
    The repaired model uses Eq. (S5) for the cloud fraction.
    """
    values, details = solve_parameter_table(
        [[alpha, f, chi]], times, model=model, Mbh_initial_reference=mass,
        t_max_yr=config['t_range_yr'][1], return_diagnostics=True,
        progress=False, extended_work=extended_work,
        return_adaptive_samples=(model=='legacy' and 'sampling' in config), **config['options'])
    row = values[0]
    population = row[:, :2].T
    factor = alpha**2 / row[:, 3] if model == 'legacy' else alpha
    qc = factor * population
    valid = bool(details['valid_case'][0])
    message = details['stop_reason'][0] if valid else details['message'][0]
    return dict(
        qc=qc, qc_total=qc.sum(axis=0), chi=row[:, 2], alpha=row[:, 3],
        adaptive_samples=details.get('adaptive_samples', [None])[0],
        occupation=population, nfev=details['function_evaluations'][0],
        njev=details['jacobian_evaluations'][0], nlu=0,
        valid_output_count=np.count_nonzero(np.all(np.isfinite(row), axis=1)),
        stop_reason=message, valid=valid,
        physical_stop=bool(details['physical_limit_reached'][0]),
        backend=details['backend'][0], retried=details['solver_retried'][0],
        warning_count=details['warning_count'][0], warning_text=details['warnings'][0],
    )


def _retry_legacy_convergence(config, index, failed):
    """Use the verified recovery solver only after the extended two-mode retry."""
    if (not config.get('legacy_log_retry') or config['cloud_model'] != 'legacy'
            or config['options'] or failed['valid'] or failed['physical_stop']
            or not failed['stop_reason'].startswith('Convergence check failed (')):
        return failed
    alpha, _, chi, _ = _case(config, index)
    if any(chi <= chi_saturated(alpha, m) for m in (1, 2)):
        return failed
    if __package__:
        from .cloud_legacy_refine import solve
    else:
        from cloud_legacy_refine import solve
    print(f"case {index} verifying logarithmic retry after {failed['stop_reason']}", flush=True)
    result = solve(config, index)
    curve, extra = result['curve'], result['extra']
    if (not 0 <= result['score'] <= 1. or extra.ndim != 2 or extra.shape[1] != 5
            or not np.isfinite(extra).all() or np.any(np.diff(extra[:, 0]) <= 0)):
        raise ValueError('Invalid logarithmic retry')
    return dict(verified_curve=curve, verified_extra=extra, valid_output_count=len(curve),
                nfev=result['nfev'], njev=result['njev'], nlu=0, retried=True,
                backend=f"logR-{result['chart']}-L{result['level']}",
                stop_reason=f"final time (logR error/tolerance={result['score']:.17g})")


def _legacy_322_key(alpha, f, chi):
    r"""Identify identical legacy 322-only equations and verification methods.

    For $\chi_{*,322}<\chi_i\leq\chi_{*,211}$ the legacy model fixes
    $\varepsilon_{211}=0$. All $f^{-4}$ terms in the active occupation and
    escaping fluxes then vanish (Khalaf et al., arXiv:2609.12052,
    Eqs. (S4a,b), and the flux balance in `_conservative_two_level_flux`).
    Retain the strong/weak split because it changes the integration pair.
    Restrict reuse to production decay constants so out-of-range inputs
    always go through the original coefficient validation.
    """
    if 1.e15 <= f <= 1.e19 and chi_saturated(alpha, 2) < chi <= chi_saturated(alpha, 1):
        return chi, f <= CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F
    return None


def _row_digest(saved, row, status):
    """Hash the committed status, valid length, trajectory and additional samples."""
    h = sha256(np.asarray([status, saved['valid_output_count'][row]], dtype='<i8').tobytes())
    h.update(np.asarray(saved['results'][row], dtype='<f8').tobytes())
    if 'extra' in saved:
        h.update(np.asarray(saved['extra'][row], dtype='<f8').tobytes())
    return h.hexdigest().encode('ascii')


def _source_hashes(directory):
    """Bind a published NPZ to the precise closed checkpoint files."""
    return np.asarray([file_sha256(path) for path in sorted(Path(directory).glob('shard_*.h5'),
                       key=lambda p:int(p.stem.split('_')[-1]))])


def _write_progress(path,digest,low,states,runtimes,phase):
    """Publish committed counters atomically, separately from the HDF5 writer."""
    progress=path.with_suffix('.status.json')
    payload=dict(manifest_sha256=digest,first_case=int(low),case_count=len(states),
        counts=np.bincount(states,minlength=4).tolist(),phase=phase,
        completed_runtime_s=runtimes[states==1].tolist())
    temporary=progress.with_suffix(f'.{uuid4().hex}.tmp')
    temporary.write_text(json.dumps(payload))
    temporary.replace(progress)


def run_shard(directory, shard, *, retry_failed=False, limit=None):
    r"""Evolve assigned trajectories and commit their status after flushing results.

    The stored values include $q_{c,s}=\mu N_s/M(t)$, $\chi(t)$,
    $\alpha(t)$ and $\varepsilon_s=N_s/(GM_i^2)$. Notebook-layout
    rows use $t=\tau/\mu$ up to the per-row cutoff.
    Foster and Rodd (arXiv:2611.18833), Eqs. (S51)–(S54), specify the
    Auger dynamics. Khalaf et al. (arXiv:2609.12052), Eq. (S5),
    specifies the cloud fraction convention.

    Status codes are 0 for pending or interrupted, 1 for complete,
    2 for failed, and 3 for a physical stop. Retried legacy failures use
    an extended bounded work budget. Eligible two-mode convergence failures
    then use the logarithmic pair in cloud_legacy_refine.solve. A logR
    backend records the coordinate choice and the accepted refinement level.
    A backend suffix `@reuse:i` indicates an identical 322-only trajectory
    from case i in this shard. Such rows have zero new RHS/Jacobian calls.
    """
    directory=Path(directory); config,digest=_manifest(directory)
    count=int(np.prod([len(config['axes'][k]) for k in AXES]))
    low, high = _shard_bounds(count, config, shard)
    model=config['cloud_model']
    pinned_channels = config.get('auger_channels_sha256')
    if pinned_channels is not None and channel_cache_sha256() != pinned_channels:
        raise ValueError('Auger channel cache SHA-256 mismatch. '
                         'Restore the pinned input or prepare a new grid directory.')
    times=_time_axis(config)
    refined = 'sampling' in config
    path=directory/f'shard_{shard:04d}.h5'
    start=perf_counter(); done=0
    new_failures = 0
    print(f'grid_manifest_sha256={digest} shard={shard}',flush=True)
    if not path.exists():
        _initialize_shard(path, digest, low, high, len(times))
    # Never run two workers with the same shard ID. HDF5 locking rejects it.
    with h5py.File(path,'r+') as checkpoint:
        _validate_shard(checkpoint, path, digest, low, high, len(times))
        _ensure_shard_diagnostics(checkpoint, high-low)
        if refined and 'extra' not in checkpoint:
            if np.any(checkpoint['status'][:]):
                raise ValueError('Missing refinement data in populated shard')
            checkpoint.create_dataset('extra', shape=(high-low,), dtype=h5py.vlen_dtype(np.dtype('f8')))
        if 'row_sha256' not in checkpoint:
            checkpoint.create_dataset('row_sha256', shape=(high-low,), dtype='S64')
        # Keep HDF5 handles while this file is open. Each row still gets a
        # readback checksum and two flushes before reporting completion.
        out = dict(checkpoint.items())
        states=out['status'][:]
        runtimes=out['runtime_s'][:]
        checkpoint.flush()
        _write_progress(path,digest,low,states,runtimes,'running')
        last_progress=perf_counter()
        clock = None
        single_mode = {}
        for row,index in enumerate(range(low,high)):
            status=int(states[row])
            fresh = status == 0
            if status in (1,3):
                if out['row_sha256'][row] == _row_digest(out, row, status):
                    continue
                if not retry_failed:
                    raise ValueError(f'Invalid saved trajectory checksum for case {index}, retry the shard')
                # A damaged completed row is a fresh solve, not a numerical failure.
                status = states[row] = out['status'][row] = 0
                runtimes[row] = out['runtime_s'][row] = 0.
                checkpoint.flush()
            if status == 2 and not retry_failed:
                continue
            if limit is not None and done>=limit:break
            alpha,f,chi,mass=_case(config,index)
            case_start=perf_counter()
            caught=[]
            warnings_from_solver=0
            warning_text=''
            try:
                # Contiguous rows at fixed alpha and mass share both clocks.
                if clock != (alpha, mass):
                    clock = None
                    single_mode.clear()
                    remaining_bytes = _LEGACY_REUSE_BYTES
                    mu=mu_f(alpha,mass)
                    cutoff=mu*1e-9*config['notebook_year_GeV']*config['t_range_yr'][1]
                    case_times=times[times<=cutoff]
                    if refined:
                        case_times, base = dense_times(case_times)
                    if model == 'corrected':
                        years = case_times / (mu * eV_to_Hz * yr_to_sec)
                    clock = (alpha, mass)
                key = _legacy_322_key(alpha, f, chi) if model=='legacy' and fresh else None
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('once')
                    if model=='corrected':
                        options = config['options'].copy()
                        # Run the manifest's explicit prescription even when the user
                        # did not provide any overrides at preparation time.
                        options.update({k:v for k,v in config['physics'].items()
                                        if k != 'quartic_closure'})
                        if refined:
                            options['capture_samples'] = True
                        if pinned_channels is not None:
                            options['channel_sha256'] = pinned_channels
                        if status == 2:
                            # Stiff high-alpha rows can produce nonfinite Newton
                            # iterates. Restart with smaller steps and tighter
                            # error tolerances, preserving all physics options.
                            if options.get('method', 'auto') in ('auto','Radau'):
                                options['method'] = 'stiff_radau'
                            options['max_step'] = options.get('max_step', .08) / 2
                            options['rtol'] = options.get('rtol', 1e-5) / 2
                            options['atol'] = options.get('atol', 1e-8) / 2
                            # A resolved 322 burst can require >4M calls before
                            # 0.1 Gyr. Give the refined retry its own budget.
                            options.setdefault('max_runtime_s', 3 * 3600.)
                            options.setdefault('max_nfev', 12_000_000)
                        r=solve_cloud(alpha_initial=alpha,f_GeV=f,chi_initial=chi,
                            mass_initial_msun=mass,t_years=years,**options)
                        method = corrected_solver_method(alpha,f,options.get('method','auto'))
                        r['backend'] = f"{method}-retry" if status == 2 else f"numba/{method}"
                    elif key in single_mode:
                        r=single_mode[key]
                    else:
                        r=_solve_two_level_case(model,alpha,f,chi,mass,case_times,config,
                            extended_work=(model=='legacy' and status==2))
                        if model == 'legacy' and status == 2 and not r['valid']:
                            r = _retry_legacy_convergence(config, index, r)
                warnings_from_solver=r.get('warning_count',0)
                warning_text=r.get('warning_text','')
                out['backend'][row]=r.get('backend','')
                out['retried'][row]=status==2 or r.get('retried',False)
                # The logarithmic solver has already selected the adaptive knots
                # on its verified pair of meshes. Never decimate them again.
                sampled = 'verified_curve' in r
                result = r['verified_curve'] if sampled else np.column_stack((
                    r['qc'][0],r['qc'][1],r['qc_total'],r['chi'],r['alpha'],
                    r['occupation'][0],r['occupation'][1]))
                valid_count=int(r['valid_output_count'])
                required = len(base) if sampled else len(case_times)
                complete = valid_count == required
                stopped=r.get('physical_stop',r['stop_reason'] in ('qc_limit','spin_zero','mass_domain'))
                if not r.get('valid',True):
                    raise RuntimeError(r['stop_reason'])
                if (result.shape != (required, len(COLUMNS))
                        or not 0 < valid_count <= required or (not complete and not stopped)
                        or not np.all(np.isfinite(result[:valid_count]))
                        or not np.all(np.isnan(result[valid_count:]))):
                    raise ValueError('Trajectory has no valid samples or an inconsistent stopped tail')
                if sampled:
                    out['extra'][row] = r['verified_extra'].ravel()
                elif refined:
                    samples = retain_samples(case_times,base,result[:valid_count],r.get('adaptive_samples'))
                    out['extra'][row] = samples.ravel()
                    valid_count = int(np.count_nonzero(base < valid_count))
                    result = result[base]
                out['results'][row]=np.nan
                out['results'][row,:len(result)]=result
                out['nfev'][row]=r['nfev'];out['valid_output_count'][row]=valid_count
                out['njev'][row]=r['njev'];out['nlu'][row]=r['nlu']
                out['message'][row]=r['stop_reason']
                new_status=3 if stopped else 1
            except Exception as error:
                if status == 0:
                    new_failures += 1
                print(f"case {index} failed: {type(error).__name__}: {error}", flush=True)
                out['results'][row]=np.nan
                out['message'][row]=f'{type(error).__name__}: {error}'
                out['valid_output_count'][row]=0
                new_status=2
            out['warning_count'][row]=len(caught)+warnings_from_solver
            summaries=[warning_text, *(str(w.message) for w in caught)]
            out['warnings'][row]=' | '.join(filter(None, summaries))
            runtimes[row]=perf_counter()-case_start
            out['runtime_s'][row]=runtimes[row]
            out['row_sha256'][row] = _row_digest(out, row, new_status)
            checkpoint.flush();out['status'][row]=new_status;checkpoint.flush()
            states[row]=new_status
            # Only share a committed, independently verified, warning-free
            # result. Revalidate and resample every copy just like a new row.
            if (new_status==1 and key is not None and key not in single_mode
                    and not caught and not warnings_from_solver and not r.get('retried')):
                # The number of adaptive points varies substantially by row.
                size = sum(v.nbytes for v in r.values() if isinstance(v, np.ndarray))
                if size <= remaining_bytes:
                    single_mode[key] = dict(r, backend=f"{r['backend']}@reuse:{index}",
                                            nfev=0, njev=0, nlu=0)
                    remaining_bytes -= size
            done+=1
            # At most one metadata replacement per second, including fast skips.
            if perf_counter()-last_progress>=1.:
                _write_progress(path,digest,low,states,runtimes,'running')
                last_progress=perf_counter()
            print(f'case {index}: status={new_status}, {runtimes[row]:.3f}s',flush=True)
    # Publish "closed" only AFTER the HDF5 file has closed successfully.
    _write_progress(path,digest,low,states,runtimes,'closed')
    return dict(cases_run=done, failed=int(np.count_nonzero(states == 2)), new_failures=new_failures,
                runtime_s=perf_counter()-start, path=str(path))


def status(directory, *, logs=None, read_closed_shards=False, _verify_rows=True):
    """Monitor without opening live HDF5 files.

    --logs supports already-running older workers. --read-closed-shards is
    an explicit audit for AFTER all workers finish, including legacy shards.
    """
    config,digest=_manifest(directory)
    total=int(np.prod([len(config['axes'][k]) for k in AXES]))
    model=config['cloud_model']
    time_count=len(_time_axis(config))
    counts=np.zeros(4,dtype=int)
    runtimes=[]
    if logs is not None:
        seen={};paths=sorted(glob.glob(str(logs)),key=lambda p:(Path(p).stat().st_mtime_ns,p))
        pattern=re.compile(r'^case (\d+): status=([123]), ([0-9.eE+-]+)s$')
        for filename in paths:
            with open(filename) as stream:
                for line in stream:
                    if line.startswith('grid_manifest_sha256=') and line.split()[0].split('=',1)[1]!=digest:
                        raise ValueError(f'Log manifest mismatch: {filename}')
                    match=pattern.match(line.strip())
                    if match:
                        index,state,runtime=match.groups();index=int(index)
                        if not 0<=index<total:raise ValueError(f'Case index outside manifest in {filename}')
                        seen[index]=(int(state),float(runtime))
        for state,runtime in seen.values():
            counts[state]+=1
            if state==1:runtimes.append(runtime)
        counts[0]=total-len(seen)
        return dict(zip(('pending','complete','failed','physical_stop'),map(int,counts)),
            cloud_model=model,cloud_model_version=config['engine_version'],
            median_runtime_s=float(np.median(runtimes)) if runtimes else None,
            source='worker logs',log_files=len(paths),
            note='Pending includes unreported cases. Counts deduplicate case IDs; pack audits HDF5 after workers finish.')
    writing=[];unreported=[];unreadable={}
    seen_shards=set()
    for path in sorted(Path(directory).glob('shard_*.h5')):
        shard = int(path.stem.split('_')[-1])
        low, high = _shard_bounds(total,config,shard)
        if shard in seen_shards:
            raise ValueError(f'Duplicate shard index {shard}: {path}')
        seen_shards.add(shard)
        progress=path.with_suffix('.status.json')
        snapshot=None
        if progress.exists():
            snapshot=json.loads(progress.read_text())
            if snapshot['manifest_sha256']!=digest:raise ValueError('Progress manifest mismatch')
            if snapshot['first_case']!=low or snapshot['case_count']!=high-low:
                raise ValueError(f'Progress range mismatch: {progress}')
            if snapshot['phase']=='running':writing.append(path.name)
        if read_closed_shards and path.name not in writing:
            try:
                with h5py.File(path,'r') as saved:
                    _validate_shard(saved,path,digest,low,high,time_count)
                    states=saved['status'][:]
                    if np.any(states>3):
                        raise ValueError(f'Shard {path.name} has unknown status codes')
                    if _verify_rows:
                        for row in np.flatnonzero((states == 1) | (states == 3)):
                            if ('row_sha256' not in saved or
                                    saved['row_sha256'][row] != _row_digest(saved,row,states[row])):
                                raise ValueError(f'Shard {path.name} has an invalid saved trajectory for case {low+row}')
                    counts+=np.bincount(states,minlength=4)
                    runtimes.extend(saved['runtime_s'][:][states==1])
                continue
            except (OSError,RuntimeError,KeyError) as error:
                unreadable[path.name]=str(error)
                continue
        if snapshot is None:
            unreported.append(path.name)
            continue
        snapshot_counts=np.asarray(snapshot['counts'],dtype=int)
        if snapshot_counts.shape!=(4,) or np.any(snapshot_counts<0) or snapshot_counts.sum()!=high-low:
            raise ValueError(f'Progress counts mismatch: {progress}')
        counts+=snapshot_counts
        runtimes.extend(snapshot['completed_runtime_s'])
    counts[0]+=total-int(counts.sum())
    return dict(zip(('pending','complete','failed','physical_stop'),map(int,counts)),
        cloud_model=model,cloud_model_version=config['engine_version'],
        missing_shards=sorted(set(range(config['shards']))-seen_shards),
        median_runtime_s=float(np.median(runtimes)) if runtimes else None,
        writing_shards=writing,unreported_shards=unreported,unreadable_shards=unreadable,
        source='closed HDF5 audit / progress snapshots' if read_closed_shards else 'atomic progress snapshots',
        note='Pending includes unreported cases. For older running workers use --logs; read-closed-shards only after jobs finish.')


def _packing_status(directory,allow_incomplete):
    # The packer verifies each trajectory as it streams, or checks the entire
    # shard digest when reusing a previously published table.
    report=status(directory,read_closed_shards=True,_verify_rows=False)
    if report['writing_shards']:
        raise ValueError('Workers are still writing; pack only after all workers finish')
    if report['unreadable_shards']:
        raise ValueError(f'Unreadable shards after close: {report["unreadable_shards"]}')
    if (report['pending'] or report['failed']) and not allow_incomplete:
        raise ValueError(f"Incomplete grid for {report['cloud_model']}: "
                         f"{report['pending']} pending, {report['failed']} failed; "
                         "run missing shards and use run-shard --retry-failed for failures")
    return report


def _notebook_block(batch, low, path, metadata, extra_stream, method):
    """Verify saved bytes before selecting notebook fields from the same buffer."""
    states = batch['status']
    end = low + len(states)
    if np.any(states > 3):
        raise ValueError(f'Shard {path.name} has unknown status codes')
    for key, source in (('runtime_s', 'runtime_s'), ('ode_warning_count', 'warning_count'),
                        ('ode_warnings', 'warnings'), ('ode_messages', 'message'),
                        ('ode_backend', 'backend'), ('solver_retried', 'retried')):
        if source in batch:
            metadata[key][low:end] = batch[source]
    valid = (states == 1) | (states == 3)
    metadata['valid_cases'][low:end] = valid
    metadata['physical_limit_reached'][low:end] = states == 3
    curves = batch['results']
    for row in np.flatnonzero(valid):
        i = low + row
        if ('row_sha256' not in batch or
                batch['row_sha256'][row] != _row_digest(batch, row, states[row])):
            raise ValueError(f'Shard {path.name} has an invalid saved trajectory for case {i}')
        n = int(batch['valid_output_count'][row])
        expected = metadata['case_last_time_index'][i] + 1
        if (not 0 < n <= expected or (states[row] == 1 and n != expected)
                or not np.isfinite(curves[row, :n]).all() or not np.isnan(curves[row, n:]).all()):
            raise ValueError(f'Shard {path.name} has an invalid saved trajectory for case {i}')
        if 'extra_offsets' in metadata:
            knots = np.asarray(batch['extra'][row], dtype='f8').reshape(-1, 5)
            if knots.size:
                if (not np.isfinite(knots).all() or knots[0, 0] <= 0
                        or np.any(np.diff(knots[:, 0]) <= 0)):
                    raise ValueError(f'Invalid adaptive samples for case {i}')
                extra_stream.write(knots.tobytes())
                metadata['extra_offsets'][i+1] = len(knots)
        metadata['ode_function_evaluations'][i] = batch['nfev'][row]
        metadata['ode_jacobian_evaluations'][i] = batch['njev'][row]
        if not metadata['ode_backend'][i] and metadata['cloud_model'] == 'corrected':
            alpha, f, _ = metadata['parameter_table'][i]
            backend = corrected_solver_method(alpha, f, method)
            metadata['ode_backend'][i] = f'numba/{backend}'
        metadata['skipped_no_superradiance'][i] = (
            batch['message'][row] in ('no_cloud_within_horizon', 'no superradiant mode')
            and not (metadata['superradiant_211'][i] or metadata['superradiant_322'][i]))
    block = np.take(curves, [5, 6, 3, 4], axis=2)
    block[~valid] = np.nan
    return block


def _notebook_blocks(paths, config, digest, metadata, extra, allow_incomplete):
    """Read shards in case order. Only diagnostic exports may contain NaN gaps."""
    total, nt = len(metadata['valid_cases']), len(config['mu_times'])
    next_row = 0
    for index, path in enumerate(paths):
        shard = int(path.stem.split('_')[-1])
        low, high = _shard_bounds(total, config, shard)
        if low < next_row:
            raise ValueError(f'Duplicate shard index {shard}')
        while next_row < low:
            size = min(128, low - next_row)
            yield np.full((size, nt, 4), np.nan)
            next_row += size
        try:
            with pack_io.open_shard(path, file_sha256) as (source, checksum):
                metadata['shard_sha256'][index] = checksum
                _validate_shard(source, path, digest, low, high, nt)
                if 'sampling' in config and 'extra' not in source:
                    raise ValueError(f'Missing adaptive samples in {path.name}')
                for start, batch in pack_io.blocks(source):
                    pending = np.count_nonzero(batch['status'] == 0)
                    failed = np.count_nonzero(batch['status'] == 2)
                    if not allow_incomplete and (pending or failed):
                        raise ValueError(f'Incomplete grid, {pending} pending, {failed} failed '
                                         f'in {path.name} block starting at case {low+start}')
                    yield _notebook_block(batch, low+start, path, metadata, extra,
                                          config['options'].get('method', 'auto'))
        except (OSError, RuntimeError, KeyError) as error:
            raise ValueError(f'Unreadable shard {path.name}: {error}') from error
        next_row = high
    while next_row < total:
        size = min(128, total - next_row)
        yield np.full((size, nt, 4), np.nan)
        next_row += size
    metadata['incomplete'] = np.array(not metadata['valid_cases'].all())
    if metadata['incomplete'] and not allow_incomplete:
        raise ValueError('Incomplete grid after reading checkpoints')
    metadata['total_runtime_s'] = np.array(metadata['runtime_s'].sum())
    if 'extra_offsets' in metadata:
        offsets = metadata['extra_offsets']
        np.cumsum(offsets, out=offsets)


def pack(directory, destination, *, allow_incomplete=False):
    r"""Pack the notebook-compatible $\tau=\mu t$ table with bounded memory.

    Store $\varepsilon_s=N_s/(GM_i^2)$, $\chi(t)$ and $\alpha(t)$.
    The physical conversion is $q_{c,s}=\alpha_i^2\varepsilon_s/\alpha(t)$
    from Khalaf et al. (arXiv:2609.12052), Eq. (S5).
    Saved initial SR labels use $m\Omega_H>\omega_{n\ell m}$, Eq. (S3).
    The two-level models use the leading approximation $\omega_{n\ell m}=\mu$.
    """
    directory=Path(directory);config,digest=_manifest(directory)
    # Check progress without opening any live checkpoint. Validate the HDF5
    # states themselves in the streaming pass, including shards without markers.
    print(f"QC pack {config['cloud_model']} checking progress snapshots", flush=True)
    report = status(directory)
    if report['writing_shards']:
        raise ValueError('Workers are still writing; pack only after all workers finish')
    if report['missing_shards'] and not allow_incomplete:
        raise ValueError(f"Incomplete grid, missing shards: {report['missing_shards']}")
    paths = sorted(directory.glob('shard_*.h5'), key=lambda p: int(p.stem.split('_')[-1]))
    model=config['cloud_model']
    print(f'QC pack {model} reading {len(paths)} shards', flush=True)
    destination=Path(destination)
    if destination.suffix!='.npz':raise ValueError('Notebook-layout output must end in .npz')
    if destination.exists():raise FileExistsError(destination)
    axes=[config['axes'][k] for k in AXES[:3]]
    parameters=np.array([[alpha,f,chi] for alpha in axes[0] for f in axes[1] for chi in axes[2]])
    total=len(parameters);nt=len(config['mu_times'])
    # All fields/column names from the original notebook's np.savez call.
    mu=np.repeat([mu_f(alpha,config['Mbh_initial_reference']) for alpha in axes[0]],
                 len(axes[1])*len(axes[2]))
    cutoffs=mu*1e-9*config['notebook_year_GeV']*config['t_range_yr'][1]
    last=np.searchsorted(config['mu_times'],cutoffs,side='right')-1
    def initial_sr(m):
        # Match the bound frequencies of the corrected solver. The legacy
        # and historical models use the leading w = omega/mu = 1 instead.
        level = (m+1, m, m)
        labels=np.array([chi_saturated(alpha*(Enlm_over_mu(level,alpha,chi)
                         if model == 'corrected' else 1.),m) < chi
                         for alpha in axes[0] for chi in axes[2]])
        return np.repeat(labels.reshape(len(axes[0]), -1), len(axes[1]), axis=0).ravel()
    sr211, sr322 = initial_sr(1), initial_sr(2)
    metadata=dict(parameter_table=parameters, shard_sha256=np.empty(len(paths), dtype='U64'),
        parameter_columns=np.array(['alpha_initial','f_GeV','chi_initial']),
        mu_times=np.array(config['mu_times']),Mbh_initial_reference=np.array(config['Mbh_initial_reference']),
        case_mu_eV=mu,case_tau_max=cutoffs,case_last_time_index=last,
        t_range_yr=np.array(config['t_range_yr']),result_columns=np.array(config['result_columns']),
        runtime_s=np.zeros(total),ode_steps=np.full(total,-1,dtype=np.int64),
        ode_function_evaluations=np.zeros(total,dtype=np.int64),
        ode_jacobian_evaluations=np.zeros(total,dtype=np.int64),
        ode_messages=np.full(total,'Pending',dtype='U80'),ode_backend=np.full(total,'',dtype='U40'),
        ode_warning_count=np.zeros(total,dtype=np.int64),ode_warnings=np.full(total,'',dtype='U500'),
        valid_cases=np.zeros(total,dtype=bool),physical_limit_reached=np.zeros(total,dtype=bool),
        superradiant_211=sr211,superradiant_322=sr322,
        skipped_no_superradiance=np.zeros(total,dtype=bool),solver_retried=np.zeros(total,dtype=bool),
        manifest_json=np.array(json.dumps(config,sort_keys=True)),
        cloud_model=np.array(model),cloud_model_version=np.array(config['engine_version']),
        incomplete=np.array(bool(report['pending'] or report['failed'])),
        ode_steps_note=np.array('-1: accepted internal step count not exposed by solve_ivp with t_eval'))
    if model!='historical':
        metadata['eps_convention']=np.array(config['eps_convention'])
        metadata['physical_qc_formula']=np.array('alpha_initial * eps / (alpha(t)/alpha_initial)')
    else:
        metadata['historical_qc_formula']=np.array('alpha_initial * eps')
    if 'sampling' in config:
        metadata['extra_offsets'] = np.zeros(total + 1, dtype=np.int64)

    def stream_rows(extra):
        return _notebook_blocks(paths, config, digest, metadata, extra, allow_incomplete)

    def verify():
        if not np.array_equal(metadata['shard_sha256'], _source_hashes(directory)):
            raise RuntimeError('Shards changed during packing')

    return pack_io.write_archive(destination, (total, nt, 4), metadata, stream_rows, verify)


def publish(directory, download_dir):
    """Pack a completed run and publish a portable SHA-256 file beside the NPZ.

    Repeated submissions can finish an interrupted publication. A different
    manifest or a damaged existing product requires a fresh destination.
    """
    config, _ = _manifest(directory)
    model = config['cloud_model']
    version = config['engine_version']
    download_dir = Path(download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)
    path = download_dir / f'qc_table_alpha_f_chi_{model}_v{version}.npz'
    checksum = path.with_suffix('.npz.sha256')
    if path.exists():
        _packing_status(directory, allow_incomplete=False)
        with np.load(path, allow_pickle=False) as saved:
            if ('shard_sha256' not in saved.files
                    or not np.array_equal(saved['shard_sha256'], _source_hashes(directory))):
                raise ValueError(f'Source shards changed since publication, use a fresh destination: {path}')
            if (json.loads(str(saved['manifest_json'])) != config or bool(saved['incomplete'])
                    or not saved['valid_cases'].all()):
                raise ValueError(f'Existing table does not match this complete run: {path}')
        if not checksum.exists():
            # Packing finished before the previous job could publish the digest.
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f'Corrupt table: {path}')
    else:
        pack(directory, path)
    print(f'QC pack {model} computing final SHA-256', flush=True)
    line = f'{file_sha256(path)}  {path.name}\n'
    if checksum.exists():
        if checksum.read_text() != line:
            raise ValueError(f'Checksum mismatch: {path}')
    else:
        with tempfile.TemporaryDirectory(dir=download_dir) as staging:
            temporary = Path(staging) / checksum.name
            temporary.write_text(line)
            checksum.hardlink_to(temporary)
    return path


def main():
    r"""Dispatch the prepare, run-shard, status, pack or publish command.

    Reads command-line arguments and writes only the requested grid products;
    Slurm submission is handled by the cluster wrappers, not this function."""
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('directory');prep.add_argument('--shards',type=int,default=480)
    prep.add_argument('--model',choices=tuple(MODEL_VERSIONS),default='legacy',
                      help='legacy: conserved two-level; corrected: Auger; historical: archived two-level')
    prep.add_argument('--pilot',action='store_true',help='Prepare an eight-case pilot')
    prep.add_argument('--t-max-gyr',type=float,default=DEFAULT_QC_MAX_AGE_YR/1.e9,
                      help='Maximum age at the reference black-hole mass, in Gyr (default: 15)')
    prep.add_argument('--alpha-max',type=float,default=.2,help='Largest alpha, at most 0.2')
    prep.add_argument('--timing-root', type=Path, help='Balance new shards using previous table runtimes')
    prep.add_argument('--pin-channels',action='store_true',
                      help='Require the same installed Auger input in all corrected workers')
    prep.add_argument('--dry-run', action='store_true',
                      help='Check compatibility and print the shard count without writing a manifest')
    run=sub.add_parser('run-shard');run.add_argument('directory');run.add_argument('shard',type=int)
    run.add_argument('--retry-failed',action='store_true');run.add_argument('--limit',type=int)
    stat=sub.add_parser('status');stat.add_argument('directory')
    stat.add_argument('--logs',help='Quoted glob of this run\'s worker logs; supports old running workers')
    stat.add_argument('--read-closed-shards',action='store_true',help='Audit HDF5 only AFTER all workers have finished')
    merge=sub.add_parser('pack');merge.add_argument('directory');merge.add_argument('destination')
    merge.add_argument('--allow-incomplete',action='store_true')
    publish_cmd = sub.add_parser('publish', help='Pack a complete run and write its SHA-256 file')
    publish_cmd.add_argument('directory')
    publish_cmd.add_argument('download_dir')
    args=vars(parser.parse_args());command=args.pop('command')
    if command=='prepare':
        args['t_range_yr']=(.01,args.pop('t_max_gyr')*1.e9)
        if args.pop('pilot'):
            args.update(_pilot_grid(args['model'], args['alpha_max'], args['t_range_yr']))
        result = prepare(**args)
        if args['dry_run']:
            print(result['shards'])
        else:
            count = int(np.prod([len(x) for x in result['axes'].values()]))
            print(f'Prepared {count} cases; none run')
    elif command == 'run-shard':
        report = run_shard(**args)
        print(report, flush=True)
        if report['new_failures'] and args['retry_failed'] and args['limit'] is None:
            # Reopen only this worker's checkpoint. Completed and stopped
            # trajectories are skipped, including those from this first pass.
            report = run_shard(**args)
            print(report, flush=True)
        if report['failed']:
            raise SystemExit(f"{report['failed']} cases failed in {report['path']}")
    elif command=='status':print(json.dumps(status(**args),indent=2))
    elif command=='publish':print(publish(**args))
    else:print(pack(**args))


if __name__=='__main__':main()
