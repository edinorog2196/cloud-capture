"""Check the streamed archive, load balancing and automatic convergence fallback."""
from hashlib import sha256
import json
import zipfile

import h5py
import numpy as np
import pytest

import cloud_grid as grid
import cloud_grid_pack as pack_io
import cloud_grid_schedule as schedule
import cloud_legacy_refine as refine


def _seed(folder):
    cfg = grid.prepare(folder, model="legacy", alpha=[.1], f_GeV=[1e19],
                       chi=[.04, .03, .02, .01], time_points=12, shards=1)
    assert grid.run_shard(folder, 0)["failed"] == 0
    path = folder / 'shard_0000.h5'
    with h5py.File(path, 'r+') as shard:
        # Exercise empty rows, a short physical stop, and an irregular sample.
        shard['valid_output_count'][2] = 3
        shard['status'][2] = 3
        shard['results'][2, 3:] = np.nan
        shard['extra'][1] = np.array([np.mean(cfg['mu_times'][:2]), 0., 0., .03, .1])
        for row in (1, 2):
            shard['row_sha256'][row] = grid._row_digest(shard, row, shard['status'][row])
    return path


def test_single_pass_blocks_and_spill_preserve_all_members(tmp_path, monkeypatch, capsys):
    folder = tmp_path / 'legacy'
    source = _seed(folder)
    original = grid.pack(folder, tmp_path / 'first.npz')
    scratch = tmp_path / 'node'
    scratch.mkdir()
    monkeypatch.setenv('QC_PACK_TMPDIR', str(scratch))
    monkeypatch.setattr(pack_io, '_EXTRA_RAM', 1)
    monkeypatch.setattr(pack_io, '_IMAGE_LIMIT', 1)
    monkeypatch.setattr(pack_io, '_BLOCK_BYTES', 1)
    saved = grid.publish(folder, tmp_path / 'download')
    with zipfile.ZipFile(original) as a, zipfile.ZipFile(saved) as b:
        assert a.namelist() == b.namelist()
        for name in a.namelist():
            assert a.read(name) == b.read(name)
    with np.load(saved) as data, h5py.File(source) as h5:
        assert data['shard_sha256'][0] == sha256(source.read_bytes()).hexdigest()
        assert data['extra_offsets'].tolist() == [0, 0, 1, 1, 1]
        assert data['physical_limit_reached'].tolist() == [False, False, True, False]
        expected = h5['results'][:][:, :, [5, 6, 3, 4]]
        np.testing.assert_array_equal(data['results'], expected)
    assert 'verified 4/4 rows' in capsys.readouterr().out
    assert not list(scratch.iterdir())
    assert not list(saved.parent.glob('qc_pack_*'))


@pytest.mark.parametrize('fault', ['writer', 'changed', 'samples'])
def test_failed_stream_never_publishes(tmp_path, monkeypatch, fault):
    directory = tmp_path / 'legacy'
    path = _seed(directory)
    if fault == 'writer':
        real_submit = pack_io.ThreadPoolExecutor.submit

        def fail(*args):
            raise OSError('compression failure')

        monkeypatch.setattr(pack_io.ThreadPoolExecutor, 'submit',
                            lambda self, fn, block: real_submit(self, fail, block))
        expected = 'compression failure'
    elif fault == 'changed':
        hashes = grid._source_hashes

        def change_before_audit(root):
            with h5py.File(path, 'r+') as saved:
                saved['nfev'][0] += 1
            return hashes(root)

        monkeypatch.setattr(grid, '_source_hashes', change_before_audit)
        expected = 'Shards changed'
    else:
        with h5py.File(path, 'r+') as saved:
            saved['extra'][0] = np.array([1., 0., np.nan, .04, .1])
            saved['row_sha256'][0] = grid._row_digest(saved, 0, 1)
        expected = 'adaptive samples'
    target = tmp_path / 'download'
    with pytest.raises((OSError, RuntimeError, ValueError), match=expected):
        grid.publish(directory, target)
    assert not list(target.iterdir())


def test_timing_partition_splits_expensive_range_and_survives_resume(tmp_path):
    opts = dict(model='legacy', alpha=[.1], f_GeV=[1e19], chi=np.linspace(.1,.01,40),
                time_points=12, shards=4)
    prior = tmp_path / 'old'
    (prior / 'download').mkdir(parents=True)
    source = prior / 'download/qc_table_alpha_f_chi_legacy_v2.npz'
    older = grid.prepare(prior / 'legacy', **opts)
    seconds = np.ones(40)
    seconds[10:20] = 100.
    np.savez(source, runtime_s=seconds, manifest_json=json.dumps(older), incomplete=False,
             valid_cases=np.ones(len(seconds), dtype=bool))
    directory = tmp_path / 'new'
    dry = grid.prepare(directory, timing_root=prior, dry_run=True, **opts)
    assert not directory.exists()
    cfg = grid.prepare(directory, timing_root=prior, **opts)
    assert cfg == dry
    source.unlink()
    assert grid.prepare(directory, **opts) == cfg
    edges = cfg['partition']['edges']
    assert np.add.reduceat(seconds, edges[:-1]).max() < 500.
    plan = schedule.prepare_plan(directory, prior / 'legacy')
    assert plan['order'] == cfg['partition']['order']
    schedule.work(directory, '1001')
    assert grid.status(directory, read_closed_shards=True)['complete'] == 40
    with np.load(grid.publish(directory, tmp_path / 'download')) as data:
        np.testing.assert_array_equal(data['results'][:,0,2], opts['chi'])
        assert data['valid_cases'].all()
    # The previous timing source can itself have variable-sized shards.
    costs, _ = schedule.snapshot_costs(directory, cfg)
    assert [(start, stop) for start, stop, _ in costs] == list(zip(edges, edges[1:]))
    cfg['partition']['edges'][1] = 0
    (directory/'manifest.json').write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='partition'):
        grid.publish(directory, tmp_path / 'other')


@pytest.mark.parametrize('fault', ['wrong_axis', 'incomplete', 'nonfinite'])
def test_invalid_timing_hints_are_rejected(tmp_path, fault):
    opts = dict(model='legacy', alpha=[.1], f_GeV=[1e19], chi=[.1,.02], shards=2)
    previous = grid.prepare(tmp_path/'previous', **opts)
    if fault == 'wrong_axis':
        previous['axes']['chi'].reverse()
    (tmp_path/'download').mkdir()
    np.savez(tmp_path/'download/qc_table_alpha_f_chi_legacy_v2.npz',
             manifest_json=json.dumps(previous), incomplete=fault == 'incomplete',
             valid_cases=[True, True], runtime_s=[1., np.nan if fault == 'nonfinite' else 10.])
    with pytest.raises(ValueError, match='[Tt]iming'):
        grid.prepare(tmp_path/'next', timing_root=tmp_path, **opts)
    assert not (tmp_path/'next/manifest.json').exists()


@pytest.mark.parametrize('fault', [None, 'single', 'wrong_error', 'score', 'truncated'])
def test_automatic_retry_requires_an_eligible_verified_pair(tmp_path, monkeypatch, fault):
    folder = tmp_path / 'legacy'
    chi = .2 if fault == 'single' else .9
    cfg = grid.prepare(folder, model='legacy', alpha=[.065], f_GeV=[9.e16], chi=[chi],
                       time_points=7)
    assert cfg['legacy_log_retry']
    assert 'cloud_legacy_refine.py' in cfg['source_sha256']
    schedule.prepare_plan(folder)
    calls = []

    def failed(*args, extended_work=False, **kwargs):
        calls.append(extended_work)
        reason = 'other' if fault == 'wrong_error' else 'Convergence check failed (Radau versus Radau)'
        return dict(valid=False, physical_stop=False, stop_reason=reason, nfev=1, njev=1,
                    nlu=0, qc=np.zeros((2, 1)), occupation=np.zeros((2, 1)), alpha=[.065],
                    chi=[chi], qc_total=[0.], valid_output_count=0)

    def verified(config, index):
        calls.append('log')
        n = len(config['mu_times']) - (fault == 'truncated')
        return dict(curve=np.tile([0., 0., 0., chi, .065, 0., 0.], (n,1)),
                    extra=np.array([[np.mean(config['mu_times'][:2]), 0., 0., chi, .065]]),
                    chart='loss', level=1, score=1.001 if fault == 'score' else .5, nfev=15, njev=2)

    monkeypatch.setattr(grid, '_solve_two_level_case', failed)
    monkeypatch.setattr(refine, 'solve', verified)
    if fault is not None:
        with pytest.raises(SystemExit, match='Unresolved'):
            schedule.work(folder, '101')
        with pytest.raises(ValueError, match='1 failed'):
            grid.publish(folder, tmp_path / 'download')
    else:
        schedule.work(folder, '101')
        schedule.work(folder, '102')
        with np.load(grid.publish(folder, tmp_path / 'download')) as data:
            assert data['valid_cases'].all() and data['solver_retried'].all()
            assert data['ode_backend'][0] == 'logR-loss-L1'
            assert 'error/tolerance=0.5' in data['ode_messages'][0]
            assert data['extra_offsets'].tolist() == [0, 1]
    assert calls == ([False, True] if fault in ('single', 'wrong_error') else [False, True, 'log'])


def test_corrected_manifest_guards_physics_and_channel_identity(tmp_path, monkeypatch):
    options = dict(alpha=[.1], f_GeV=[1e19], chi=[.3], time_points=12)
    assert grid.prepare(tmp_path, dry_run=True, **options)["cloud_model"] == "legacy"
    with pytest.raises(ValueError, match="Only corrected"):
        grid.prepare(tmp_path, pin_channels=True, **options)
    monkeypatch.setattr(grid, "channel_cache_sha256", lambda: "a" * 64)
    cfg = grid.prepare(tmp_path, model="corrected", pin_channels=True, **options)
    assert cfg["engine_version"] == cfg["cloud_model_version"] == 5
    assert cfg["physics"] == grid.DEFAULT_CORRECTED_PHYSICS
    assert cfg["auger_channels_sha256"] == "a" * 64
    monkeypatch.setattr(grid, "channel_cache_sha256", lambda: "b" * 64)
    with pytest.raises(ValueError, match="cache SHA-256 mismatch"):
        grid.run_shard(tmp_path, 0)
    cfg["physics"]["include_gw"] = False
    (tmp_path / "manifest.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="physics mismatch"):
        grid.run_shard(tmp_path, 0)
    assert not list(tmp_path.glob("shard_*.h5"))
