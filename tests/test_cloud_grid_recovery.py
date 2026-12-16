"""Convergence, checkpoint integrity, and full publication for the targeted retry."""
import json

import h5py
import numpy as np
import pytest

import cloud_evolution as evolution
import cloud_grid as grid
import cloud_grid_recovery as recovery
import cloud_grid_schedule as schedule
import cloud_legacy_refine as refine


@pytest.mark.parametrize('units', [(1., 1.), (-10., -.83)])
def test_clock_state_and_jacobian(units):
    args = (.1, 0., .83, 1.e9, True, True)
    losses = np.array([.03, .08])
    y = np.r_[-2., -3., np.log1p(losses / units)]
    x, scale = -3.1, 5.e20
    old = np.r_[y[:2], losses]
    np.testing.assert_allclose(refine._coordinates(y, units), old)
    before = evolution._conservative_two_level_flux(np.log(scale) + x, old, *args)
    after = refine._rhs(x, y, scale, args, units)
    np.testing.assert_allclose(after * np.r_[1., 1., units + losses], before, rtol=2e-13)
    diag = refine._curve(y[:, None], args, units, .1)[0]
    r = 1. - .1 * (np.exp(-2.) + np.exp(-3.) + losses[0])
    np.testing.assert_allclose(diag[:2], .1 * np.exp(y[:2]) / r)
    np.testing.assert_allclose(diag[3], (.83 - np.exp(-2.) - 2*np.exp(-3.) - losses[1]) / r**2)
    h = 2e-6
    finite = np.column_stack([(refine._rhs(x, y + d, scale, args, units)
                               - refine._rhs(x, y - d, scale, args, units)) / (2*h)
                              for d in h * np.eye(4)])
    np.testing.assert_allclose(refine._jac(x, y, scale, args, units), finite, rtol=3e-6, atol=1e-7)


def test_material_total_and_spin_are_always_checked():
    first = np.array([[4e-6, 4e-6, 8e-6, .7, .1, 0., 0.]])
    other = first.copy()
    other[0, :3] = [0., 0., 0.]
    assert refine._score(first, other) == 0
    other[0, :3] = [5e-6, 5e-6, 1e-5]
    assert refine._score(first, other) > 1.
    other[0, :3] = first[0, :3]
    other[0, 3] += .0001
    assert refine._score(first, other) > 1.
    other[0, 1] = np.nan
    with pytest.raises(ValueError, match='Invalid comparison'):
        refine._score(first, other)


def test_terminal_event_cannot_be_published_as_complete(tmp_path):
    cfg = grid.prepare(tmp_path, model='legacy', alpha=[.1], f_GeV=[1e19], chi=[.9],
                       options={'qc_max': 1e-4}, time_points=20)
    with pytest.raises(RuntimeError, match='Incomplete Radau'):
        refine.solve(cfg, 0)


@pytest.fixture
def closed_legacy(tmp_path, monkeypatch):
    directory = tmp_path / 'legacy'
    grid.prepare(directory, model='legacy', alpha=[.065], f_GeV=[9.e16],
                 chi=[.9, .12, .05, .01], shards=2, mu_times=np.geomspace(1e6, 2e6, 8))
    schedule.prepare_plan(directory)
    original = grid._solve_two_level_case

    def fail_one(model, a, f, chi, *args, **kwargs):
        row = original(model, a, f, chi, *args, **kwargs)
        if chi == .9:
            row.update(valid=False, stop_reason='Convergence check failed (Radau versus Radau)')
        return row

    monkeypatch.setattr(grid, '_solve_two_level_case', fail_one)
    with pytest.raises(SystemExit, match='Unresolved failures'):
        schedule.work(directory, '101')
    assert grid.status(directory)['failed'] == 1
    return directory


def test_verified_resume_pack_and_unchanged_sources(closed_legacy, monkeypatch):
    directory = closed_legacy
    work = recovery._work(directory)
    target = directory.parent / 'download'
    before = {p: grid.file_sha256(p) for p in directory.rglob('*') if p.is_file()}
    assert recovery.plan(directory, dry_run=True) == 1
    assert not work.exists()
    assert recovery.plan(directory) == 1
    with pytest.raises(FileNotFoundError):
        recovery.publish(directory, target)
    assert not list(target.glob('*.npz'))
    recovery.worker(directory, 0)
    monkeypatch.setattr(refine, 'solve', lambda *_: pytest.fail('Cached patch was not reused'))
    recovery.worker(directory, 0)
    out = recovery.publish(directory, target)
    with np.load(out, allow_pickle=False) as archive:
        assert archive['valid_cases'].all() and not archive['incomplete']
        assert archive['solver_retried'][0]
        assert archive['ode_backend'][0].startswith('logR-')
        assert json.loads(str(archive['recovery_json']))['tasks'] == [['shard_0000', 0]]
        for index in (1, 2, 3):
            with h5py.File(directory / f'shard_{index // 2:04d}.h5', 'r') as h5:
                row = h5['results'][index % 2]
                np.testing.assert_array_equal(archive['results'][index], row[:, [5, 6, 3, 4]])
    assert out.with_suffix('.npz.sha256').read_text() == f'{grid.file_sha256(out)}  {out.name}\n'
    assert recovery.publish(directory, target) == out
    assert before == {p: grid.file_sha256(p) for p in directory.rglob('*') if p.is_file()}


@pytest.mark.parametrize('problem', ['pending', 'wrong_error', 'other_grid', 'unclosed', 'missing_marker'])
def test_plan_refuses_nonconvergence_resumes(closed_legacy, problem):
    directory = closed_legacy
    if problem == 'missing_marker':
        (directory / '.schedule/shard_0001.done').unlink()
    elif problem == 'unclosed':
        status = directory / 'shard_0000.status.json'
        status.write_text(json.dumps(dict(json.loads(status.read_text()), phase='running')))
    elif problem == 'other_grid':
        manifest = directory / 'manifest.json'
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), t_range_yr=[.01, 1e11])))
    else:
        with h5py.File(directory / 'shard_0000.h5', 'r+') as h5:
            if problem == 'pending':
                h5['status'][0] = 0
            else:
                h5['message'][0] = 'RuntimeError: unexpected solver error'
    with pytest.raises(ValueError):
        recovery.plan(directory)
    assert not recovery._work(directory).exists()


def test_invalid_patch_blocks_publication(closed_legacy):
    directory = closed_legacy
    target = directory.parent / 'download'
    recovery.plan(directory)
    recovery.worker(directory, 0)
    patch = recovery._work(directory) / 'case_0.npz'
    with np.load(patch) as data:
        invalid = dict(data)
    invalid['score'] = 1.01
    np.savez(patch, **invalid)
    with pytest.raises(ValueError, match="Invalid recovery patch"):
        recovery.publish(directory, target)
    assert not list(target.glob('*.npz'))


@pytest.mark.slow
@pytest.mark.parametrize('index', [177888, 181164, 233342, 295402])
def test_production_rows(tmp_path, index):
    cfg = grid.prepare(tmp_path, model='legacy', shards=1920)
    r = refine.solve(cfg, index)
    assert 0 <= r['score'] <= 1.
    assert len(r['extra']) > 0
    np.testing.assert_allclose(r['curve'][:, 0] + r['curve'][:, 1], r['curve'][:, 2])
    np.testing.assert_allclose(r['curve'][0, 3:5], grid._case(cfg, index)[2::-2])


def test_completion_markers_and_snapshot_must_be_current(closed_legacy):
    directory = closed_legacy
    markers = directory / '.schedule'
    (markers / 'shard_0001.failed').write_text('99')
    assert recovery.plan(directory, dry_run=True) == 1
    status = directory / 'shard_0000.status.json'
    old = status.read_bytes()
    status.write_text(json.dumps(dict(json.loads(old), counts=[0, 2, 0, 0])))
    with pytest.raises(ValueError, match='Inconsistent'):
        recovery.plan(directory)
    status.write_bytes(old)
    marker = markers / 'shard_0001.done'
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), checkpoint=[0, 0])))
    with pytest.raises(ValueError, match='Stale completion'):
        recovery.plan(directory)


def test_invalid_mode_selection_rejected_in_preview(closed_legacy, monkeypatch):
    monkeypatch.setattr(grid, 'chi_saturated', lambda a, m: .95 if m == 1 else .2)
    with pytest.raises(ValueError, match='active-mode'):
        recovery.plan(closed_legacy, dry_run=True)


def test_integration_failure_needs_fresh_pair(closed_legacy, monkeypatch):
    cfg, _ = grid._manifest(closed_legacy)
    original = refine._integrate
    attempts = []

    def fail_first(clock, scale, args, units, *rest):
        attempts.append(units)
        if units[0] > 0:
            raise refine._NumericalFailure('roundoff')
        return original(clock, scale, args, units, *rest)

    monkeypatch.setattr(refine, '_integrate', fail_first)
    with pytest.warns(RuntimeWarning, match='roundoff'):
        result = refine.solve(cfg, 0)
    assert result['chart'] == 'remaining' and len(attempts) == 3
    assert attempts[1] == attempts[2] != attempts[0]


def test_no_converged_pair_blocks_patch(closed_legacy, monkeypatch):
    recovery.plan(closed_legacy)
    monkeypatch.setattr(refine, '_score', lambda *_: 1.01)
    with pytest.raises(RuntimeError, match='No converged pair'):
        recovery.worker(closed_legacy, 0)
    assert not list(recovery._work(closed_legacy).glob('case_*.npz'))
