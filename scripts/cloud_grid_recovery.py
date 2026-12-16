"""Recover only failed, retried legacy rows from a closed balanced array.

The original manifest, checkpoints, and solver sources stay unchanged.
Workers save separate verified patches. Publication only modifies temporary
copies of affected shards and includes recovery provenance in the NPZ.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings
import zipfile

import h5py
import numpy as np

if __package__:
    from . import cloud_grid as grid, cloud_grid_schedule as schedule, cloud_legacy_refine as refine
else:
    import cloud_grid as grid
    import cloud_grid_schedule as schedule
    import cloud_legacy_refine as refine


def _work(directory):
    return directory.with_name(directory.name + '_recovery')


def _identity(directory):
    config, digest = grid._manifest(directory)
    if (config.get('cloud_model') != 'legacy' or config.get('layout') != 'notebook_npz'
            or config.get('sampling') != grid.SAMPLING or config.get('options') != {}
            or config.get('source_sha256') != grid._source_id()
            or config.get('t_range_yr') != [.01, 15.e9]):
        raise ValueError('Expected the pinned 15 Gyr legacy grid with standard options')
    sources = {path.name: grid.file_sha256(path)
               for path in (Path(__file__), Path(refine.__file__), Path(schedule.__file__))}
    return config, dict(manifest_sha256=digest, recovery_sources=sources)


def _failed_rows(path, config, digest, shard):
    total = math.prod(len(config['axes'][key]) for key in grid.AXES)
    low, high = grid._shard_bounds(total, config, shard)
    progress = json.loads(path.with_suffix('.status.json').read_text())
    if progress['phase'] != 'closed' or progress['manifest_sha256'] != digest:
        raise ValueError(f'Expected a closed checkpoint for this manifest: {path}')
    with h5py.File(path, 'r') as saved:
        grid._validate_shard(saved, path, digest, low, high, len(config['mu_times']))
        states = saved['status'][:]
        if not np.isin(states, [1, 2, 3]).all():
            raise ValueError(f'Unfinished or invalid rows in {path}')
        failed = np.flatnonzero(states == 2)
        if (not len(failed) or progress['first_case'] != low or progress['case_count'] != high-low
                or progress['counts'] != np.bincount(states, minlength=4).tolist()):
            raise ValueError(f'Inconsistent failure marker or progress in {path}')
        for row in failed:
            alpha, _, chi, _ = grid._case(config, low + int(row))
            if any(chi <= grid.chi_saturated(alpha, m) for m in (1, 2)):
                raise ValueError(f'Case {low+row} requires a different active-mode selection')
            if (not saved['retried'][row] or
                    not saved['message'].asstr()[row].startswith('RuntimeError: Convergence check failed (')
                    or saved['row_sha256'][row] != grid._row_digest(saved, row, 2)):
                raise ValueError(f'Case {low+row} is not a verified convergence failure')
        return (low + failed).tolist()


def plan(directory, dry_run=False):
    """Read failed checkpoints only. Require a terminal scheduler marker for every shard."""
    config, identity = _identity(directory)
    markers = directory / '.schedule'
    done = {p.stem for p in markers.glob('shard_*.done')}
    failed = {p.stem for p in markers.glob('shard_*.failed')}
    expected = {f'shard_{i:04d}' for i in range(config['shards'])}
    if (done | failed) != expected:
        raise ValueError('Missing or unexpected scheduler markers. Check the original balanced array.')
    print(f'Checking {len(done)} completed shard markers...', file=sys.stderr, flush=True)
    for name in sorted(done):
        if not schedule.is_done(markers / (name + '.done'), directory / (name + '.h5'),
                                identity['manifest_sha256']):
            raise ValueError(f'Stale completion marker for {name}')
    tasks = []
    hashes = {}
    # Successful resumption can leave an earlier array's failure marker.
    for name in sorted(failed - done):
        path = directory / (name + '.h5')
        shard = int(name.split('_')[1])
        rows = _failed_rows(path, config, identity['manifest_sha256'], shard)
        if rows:
            hashes[name] = grid.file_sha256(path)
            tasks.extend([name, i] for i in rows)
    payload = dict(**identity, tasks=tasks, original_shards=hashes)
    print(f'Found {len(tasks)} convergence failures in {len(hashes)} legacy shards.', file=sys.stderr)
    target = _work(directory) / 'plan.json'
    if target.exists() and json.loads(target.read_text()) != payload:
        raise ValueError(f'Recovery inputs changed. Preserve the previous work separately: {target.parent}')
    if not dry_run and tasks and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as temp:
            draft = Path(temp) / target.name
            draft.write_text(json.dumps(payload, sort_keys=True) + '\n')
            target.hardlink_to(draft)
    return len(tasks)


def _load(directory):
    config, identity = _identity(directory)
    raw = (_work(directory) / 'plan.json').read_bytes()
    payload = json.loads(raw)
    if any(payload[k] != v for k, v in identity.items()):
        raise ValueError('Recovery sources or original grid changed since planning')
    return config, payload, sha256(raw).hexdigest()


def _read_patch(path, digest, index, config):
    """Fail closed on a mismatched, damaged, or unverified cached row."""
    with np.load(path, allow_pickle=False) as data:
        row = dict(data)
    alpha, _, _, mass = grid._case(config, index)
    cutoff = grid.mu_f(alpha, mass) * 1e-9 * config['notebook_year_GeV'] * config['t_range_yr'][1]
    n = np.searchsorted(config['mu_times'], cutoff, side='right')
    curve, extra = row['curve'], row['extra']
    if (str(row['digest']) != digest or row['index'].item() != index
            or str(row['chart']) not in ('loss', 'remaining')
            or not 0 <= row['score'].item() <= 1. or not 1 <= row['level'].item() < len(refine.LEVELS)
            or curve.shape != (n, len(grid.COLUMNS)) or not np.isfinite(curve).all()
            or extra.ndim != 2 or extra.shape[1] != 5 or not np.isfinite(extra).all()
            or np.any(np.diff(extra[:, 0]) <= 0.)):
        raise ValueError(f'Invalid recovery patch for case {index}')
    return row


def worker(directory, slot):
    """One array element per failed row, never opening the source HDF5 for writing."""
    config, payload, digest = _load(directory)
    if not 0 <= slot < len(payload['tasks']):
        raise ValueError('Invalid recovery array index')
    name, index = payload['tasks'][slot]
    target = _work(directory) / f'case_{index}.npz'
    if not target.exists():
        start = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = refine.solve(config, index)
        with TemporaryDirectory(dir=target.parent) as temporary:
            draft = Path(temporary) / target.name
            np.savez(draft, digest=digest, index=index, runtime_s=perf_counter()-start,
                     warning_count=len(caught), warnings=' | '.join(str(w.message) for w in caught),
                     **result)
            _read_patch(draft, digest, index, config)
            target.hardlink_to(draft)
    row = _read_patch(target, digest, index, config)
    print(f"{name} case {index} level={row['level']} score={row['score']:.6g}")


def _apply(saved, index, patch, digest):
    row = index - int(saved.attrs['first_case'])
    if not 0 <= row < len(saved['status']) or saved['status'][row] != 2:
        raise ValueError(f'Cannot replace case {index}, expected a failed row')
    n = len(patch['curve'])
    saved['results'][row] = np.nan
    saved['results'][row, :n] = patch['curve']
    saved['extra'][row] = patch['extra'].ravel()
    saved['valid_output_count'][row] = n
    saved['message'][row] = 'final time'
    saved['backend'][row] = f"logR-{patch['chart']}-L{int(patch['level'])}@{digest[:16]}"
    for key in ('nfev', 'njev', 'runtime_s', 'warning_count', 'warnings'):
        saved[key][row] = patch[key].item()
    saved['retried'][row] = True
    saved['nlu'][row] = 0
    saved.flush()
    saved['row_sha256'][row] = grid._row_digest(saved, row, 1)
    saved['status'][row] = 1


def publish(directory, download):
    """Assemble a private read-only view of original shards plus repaired copies."""
    config, payload, digest = _load(directory)
    plan(directory, dry_run=True)  # Include any previously unreported failures or source changes.
    report = dict(**payload, plan_sha256=digest, levels=refine.LEVELS, checks={})
    download.mkdir(parents=True, exist_ok=True)
    output = download / f"qc_table_alpha_f_chi_legacy_v{config['engine_version']}.npz"
    with TemporaryDirectory(dir=_work(directory)) as scratch:
        view = Path(scratch)
        shutil.copyfile(directory / 'manifest.json', view / 'manifest.json')
        for shard in range(config['shards']):
            name = f'shard_{shard:04d}'
            path = directory / (name + '.h5')
            target = view / path.name
            if name not in payload['original_shards']:
                target.symlink_to(path.resolve(strict=True))
                continue
            shutil.copyfile(path, target)
            if grid.file_sha256(target) != payload['original_shards'][name]:
                raise ValueError(f'Source shard changed: {name}')
            with h5py.File(target, 'r+') as saved:
                for source, index in payload['tasks']:
                    if source != name:
                        continue
                    patch = _read_patch(_work(directory) / f'case_{index}.npz', digest, index, config)
                    _apply(saved, index, patch, digest)
                    report['checks'][str(index)] = [str(patch['chart']), int(patch['level']), float(patch['score'])]
        record = json.dumps(report, sort_keys=True)
        if not output.exists():
            with TemporaryDirectory(dir=download) as staging:
                archive = Path(staging) / output.name
                grid.pack(view, archive)
                with zipfile.ZipFile(archive, 'a', compression=zipfile.ZIP_DEFLATED) as z:
                    with z.open('recovery_json.npy', 'w') as stream:
                        np.lib.format.write_array(stream, np.asarray(record), allow_pickle=False)
                output.hardlink_to(archive)
        with np.load(output, allow_pickle=False) as existing:
            if 'recovery_json' not in existing or str(existing['recovery_json']) != record:
                raise ValueError('A different legacy publication already exists')
        return grid.publish(view, download)


def main():
    """Plan a standalone legacy recovery, solve one row or publish its table."""
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest='action', required=True)
    for name in ('plan', 'worker', 'publish'):
        action = actions.add_parser(name)
        action.add_argument('directory', type=Path)
        if name == 'plan':
            action.add_argument('--dry-run', action='store_true')
        elif name == 'publish':
            action.add_argument('download', type=Path)
    args = cli.parse_args()
    if args.action == 'plan':
        print(plan(args.directory, args.dry_run))
    elif args.action == 'worker':
        worker(args.directory, int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:
        print(publish(args.directory, args.download))


if __name__ == '__main__':
    main()
