"""Slurm plans and publication safety for the two-level cloud grid."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

import cloud_grid as grid


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def preview_project(tmp_path):
    project = tmp_path / 'checkout'
    (project / 'scripts').mkdir(parents=True)
    for source in (ROOT / 'scripts').glob('*.py'):
        shutil.copy2(source, project / 'scripts' / source.name)
    for name in ('cluster/launch_cloud_grid.slurm', 'cluster/slurm_mail.sh', 'data/input/manifest.json',
                 'cluster/launch_balanced_cloud_grid.sh', 'cluster/submission_lock.sh'):
        destination = project / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    slurm_calls = tmp_path / 'unexpected-slurm-calls'
    for command in ('sbatch', 'squeue'):
        executable = bin_dir / command
        executable.write_text('#!/bin/bash\nprintf "%s\\n" "$0" >> "$SLURM_CALLS"\nexit 91\n')
        executable.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", SLURM_CALLS=str(slurm_calls),
               PROJECT=str(project), PYTHON=sys.executable, SUBMIT_DRY_RUN='1', TMPDIR=str(tmp_path),
               NUMBA_CACHE_LOCATOR_CLASSES='InTreeCacheLocator',
               GRID_ROOT='runs/test grid', QC_PILOT='0', QC_SHARDS='480', QC_CONCURRENCY='60')
    yield project, env
    assert not slurm_calls.exists()
    assert not list(tmp_path.glob('cloud-grid-preview.*'))


@pytest.mark.parametrize(('pilot', 'shards', 'concurrency', 'count', 'limit'), [
    ('0', '480', '60', 480, 60),
    ('1', '240', '3', 8, 3),
    ('1', '2', '60', 2, 2),
])
def test_preview_plans_arrays_without_writing(preview_project, pilot, shards, concurrency, count, limit):
    project, env = preview_project
    before = set(project.rglob('*'))
    env.update(QC_PILOT=pilot, QC_SHARDS=shards, QC_CONCURRENCY=concurrency)
    result = subprocess.run(['bash', 'cluster/launch_cloud_grid.slurm', 'submit', 'legacy'],
                            cwd=project, env=env, check=True, capture_output=True, text=True)
    worker, merge = [shlex.split(line) for line in result.stdout.splitlines() if line.startswith('sbatch ')]
    root = project / (env['GRID_ROOT'] + ('_pilot' if pilot == '1' else ''))
    model = str(root / 'legacy')
    assert f'--array=0-{count - 1}%{limit}' in worker
    assert worker[-3:] == ['worker', model, '--retry-failed']
    assert '--array=0-0' in merge and '--dependency=afterok:ARRAY_ID' in merge
    assert '--cpus-per-task=2' in merge
    assert merge[-3:] == ['pack', model, str(root / 'download')]
    assert f'Slurm job slots: {count + 1}' in result.stdout
    assert set(project.rglob('*')) == before


@pytest.mark.parametrize(("settings", "expected"), [
    ({}, []),
    ({"SBATCH_MAIL_TYPE": "FAIL"}, ["--mail-type=FAIL"]),
    ({"SBATCH_MAIL_USER": "qc@example.org"}, ["--mail-user=qc@example.org", "--mail-type=END,FAIL"]),
])
def test_preview_mail_options_for_worker_and_merge(preview_project, settings, expected):
    project, env = preview_project
    env.pop("SBATCH_MAIL_USER", None)
    env.pop("SBATCH_MAIL_TYPE", None)
    env.update(settings)
    preview = subprocess.run(["bash", "cluster/launch_cloud_grid.slurm", "submit", "legacy"],
                             cwd=project, env=env, check=True, capture_output=True, text=True)
    commands = [shlex.split(line) for line in preview.stdout.splitlines() if line.startswith("sbatch ")]
    assert len(commands) == 2
    assert ("Slurm mail disabled" in preview.stderr) == (not expected)
    for command in commands:
        assert [arg for arg in command if arg.startswith("--mail-")] == expected


@pytest.mark.parametrize("override", [False, True])
def test_grid_preview_uses_private_mail_file_unless_overridden(preview_project, override):
    project, env = preview_project
    (project / "cluster/mail.conf").write_text("saved@example.org\n")
    env.update(SBATCH_MAIL_USER="override@example.org" if override else "", SBATCH_MAIL_TYPE="FAIL")
    result = subprocess.run(["bash", "cluster/launch_cloud_grid.slurm", "submit", "legacy"],
                            cwd=project, env=env, check=True, capture_output=True, text=True)
    address = "override@example.org" if override else "saved@example.org"
    assert f"Slurm mail: {address} (FAIL)" in result.stdout
    assert result.stdout.count(f"--mail-user={address}") == result.stdout.count("--mail-user=") == 2
    assert result.stdout.count("--mail-type=FAIL") == 2


def test_private_mail_file_is_data_and_invalid_settings_stop_submission(preview_project):
    project, env = preview_project
    (project / "cluster/mail.conf").write_text("qc@example.org\ntouch unexpected\n")
    result = subprocess.run(["bash", "cluster/launch_cloud_grid.slurm", "submit", "legacy"],
                            cwd=project, env=dict(env, SBATCH_MAIL_USER=""), capture_output=True, text=True)
    assert result.returncode == 2 and "Expected one email address" in result.stderr
    assert "sbatch " not in result.stdout and not (project / "unexpected").exists()


def test_preview_checks_existing_manifest_without_changing_it(preview_project):
    project, env = preview_project
    env['QC_SHARDS'] = '4'
    directory = project / env['GRID_ROOT'] / 'legacy'
    grid.prepare(directory, model='legacy', shards=4)
    manifest = directory / 'manifest.json'
    payload = manifest.read_bytes()
    timestamp = manifest.stat().st_mtime_ns
    (directory / 'submitted.jobs').write_text('array 123\n')
    before = set(project.rglob('*'))
    args = ['bash', 'cluster/launch_cloud_grid.slurm', 'submit', 'legacy']
    result = subprocess.run(args, cwd=project, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--array=0-3%4' in result.stdout
    assert manifest.read_bytes() == payload and manifest.stat().st_mtime_ns == timestamp
    assert set(project.rglob('*')) == before

    env['QC_SHARDS'] = '3'
    result = subprocess.run(args, cwd=project, env=env, capture_output=True, text=True)
    assert result.returncode and 'Directory contains a different grid' in result.stderr
    assert manifest.read_bytes() == payload and manifest.stat().st_mtime_ns == timestamp
    assert set(project.rglob('*')) == before
    assert 'sbatch ' not in result.stdout


def test_preview_rejects_unknown_model_before_printing_any_commands(preview_project):
    project, env = preview_project
    before = set(project.rglob('*'))
    result = subprocess.run(['bash', 'cluster/launch_cloud_grid.slurm', 'submit', 'unknown'],
                            cwd=project, env=env, capture_output=True, text=True)
    assert result.returncode and 'Choose both, legacy, corrected or historical' in result.stderr
    assert 'sbatch ' not in result.stdout
    assert set(project.rglob('*')) == before


@pytest.mark.parametrize("action,model", [("submit", "both"), ("balanced", "corrected")])
def test_corrected_preview_checks_channels_before_submission(preview_project, action, model):
    project, env = preview_project
    env["QC_PILOT"] = "1"
    args = ["bash", "cluster/launch_cloud_grid.slurm", action, model]
    missing = subprocess.run(args, cwd=project, env=env, capture_output=True, text=True)
    assert missing.returncode and "qc_auger_channels_v8.pkl" in missing.stderr + missing.stdout
    assert "sbatch " not in missing.stdout
    channels = Path("data/input/cloud/qc_auger_channels_v8.pkl")
    if not (ROOT / channels).exists():
        pytest.skip("Requires the checksummed Auger input")
    (project / channels.parent).mkdir(parents=True)
    shutil.copy2(ROOT / channels, project / channels)
    result = subprocess.run(args, cwd=project, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("sbatch ") == (4 if model == "both" else 2)
    assert "_pilot/corrected" in result.stdout
    assert ("_pilot/legacy" in result.stdout) == (model == "both")
    assert not (project / "runs").exists()


def test_default_pilot_submits_one_dependent_merge(tmp_path):
    # Record Slurm arguments and return site-style job IDs without submitting.
    sbatch = tmp_path / "sbatch"
    calls = tmp_path / "calls"
    sbatch.write_text(
        '#!/bin/bash\n'
        'echo "$*" >> "$CALLS"\n'
        'echo "$((100 + $(wc -l < "$CALLS")));cluster"\n'
    )
    sbatch.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", CALLS=str(calls),
               PROJECT=str(ROOT), PYTHON=sys.executable, QC_PILOT="1", QC_SHARDS="240",
               SBATCH_MAIL_USER="qc@example.org", SBATCH_MAIL_TYPE="BEGIN,FAIL",
               QC_CONCURRENCY="3", GRID_ROOT=str(tmp_path / "grids"), SUBMIT_DRY_RUN="0")
    subprocess.run(["bash", "cluster/launch_cloud_grid.slurm", "submit"], cwd=ROOT,
                   env=env, check=True, capture_output=True, text=True)
    commands = calls.read_text().splitlines()
    assert len(commands) == 2
    for command in commands:
        options = command.split("cluster/launch_cloud_grid.slurm", 1)[0].split()
        assert [arg for arg in options if arg.startswith("--mail-")] == [
            "--mail-user=qc@example.org", "--mail-type=BEGIN,FAIL"]
    directory = tmp_path / "grids_pilot" / "legacy"
    config = json.loads((directory / "manifest.json").read_text())
    assert config["cloud_model"] == "legacy" and config["shards"] == 8
    worker, merge = commands
    assert "--array=0-7%3" in worker and f"worker {directory} --retry-failed" in worker
    assert "--dependency=afterok:101" in merge and "--array=0-0" in merge
    assert f"pack {directory} {directory.parent / 'download'}" in merge
    preview = subprocess.run(["bash", "cluster/launch_cloud_grid.slurm", "submit"], cwd=ROOT,
                             env=dict(env, SUBMIT_DRY_RUN="1"), check=True, capture_output=True, text=True)
    assert preview.stdout.count("--array=0-7%3") == 1
    assert preview.stdout.count("--dependency=afterok:ARRAY_ID") == 1
    assert "Slurm job slots: 9" in preview.stdout
    assert calls.read_text().splitlines() == commands


def test_publish_is_complete_checked_and_repeatable(tmp_path):
    directory, download = tmp_path / "grid", tmp_path / "download"
    options = dict(model="legacy", shards=2, alpha=[.08,.1], f_GeV=[1e18],
                   chi=[.01], time_points=8)
    grid.prepare(directory, **options)
    grid.run_shard(directory, 0)
    with pytest.raises(ValueError, match="Incomplete"):
        grid.publish(directory, download)
    assert not list(download.glob("*.npz"))
    grid.run_shard(directory, 1)
    path = grid.publish(directory, download)
    checksum = path.with_suffix(".npz.sha256")
    assert checksum.read_text() == hashlib.sha256(path.read_bytes()).hexdigest() + "  " + path.name + "\n"
    assert grid.publish(directory, download) == path
    same_manifest = tmp_path / "empty_run"
    grid.prepare(same_manifest, **options)
    assert (same_manifest/"manifest.json").read_bytes() == (directory/"manifest.json").read_bytes()
    with pytest.raises(ValueError, match="2 pending"):
        grid.publish(same_manifest, download)
    with np.load(path) as data:
        assert data["cloud_model"] == "legacy" and data["valid_cases"].all()
    checksum.write_text("wrong digest\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        grid.publish(directory, download)


def test_legacy_322_reuse_preserves_verified_rows_and_backend(tmp_path, monkeypatch):
    directory = tmp_path / "grid"
    config = grid.prepare(directory, model="legacy", alpha=[.1, .11], chi=[.3],
                          f_GeV=[1.e19, 1.e18, 1.e17, 1.e15], time_points=32, shards=1)
    solve = grid._solve_two_level_case
    calls = []

    def counted(model, alpha, f, *args, **kwargs):
        calls.append((alpha, f))
        return solve(model, alpha, f, *args, **kwargs)

    monkeypatch.setattr(grid, "_solve_two_level_case", counted)
    assert grid.run_shard(directory, 0)["failed"] == 0
    assert calls == [(alpha, f) for alpha in (.1, .11) for f in (1.e19, 1.e17)]
    assert grid.run_shard(directory, 0)["cases_run"] == 0
    with np.load(grid.publish(directory, tmp_path / "downloads")) as table:
        for i in (1, 3, 5, 7):
            backend = table["ode_backend"][i-1]
            assert backend == ("conservative/LSODA+BDF" if i % 4 == 1 else "conservative/Radau+Radau")
            assert table["ode_backend"][i] == f"{backend}@reuse:{i-1}"
            assert table["ode_function_evaluations"][i-1] > 0
            assert table["ode_function_evaluations"][i] == table["ode_jacobian_evaluations"][i] == 0
            alpha, f, chi, mass = grid._case(config, i)
            tau = table["mu_times"][:table["case_last_time_index"][i]+1]
            dense, base = grid.dense_times(tau)
            independent = solve("legacy", alpha, f, chi, mass, dense, config)
            expected = np.column_stack((*independent["occupation"], independent["chi"], independent["alpha"]))
            np.testing.assert_array_equal(table["results"][i, :len(tau)], expected[base])
            lo, mid, hi = table["extra_offsets"][i-1:i+2]
            np.testing.assert_array_equal(table["extra"][lo:mid], table["extra"][mid:hi])


def test_legacy_322_reuse_excludes_other_modes_and_unsafe_coefficients():
    alpha = .15
    threshold = grid.chi_saturated(alpha, 1)
    assert grid._legacy_322_key(alpha, 1.e17, threshold) == (threshold, True)
    assert grid._legacy_322_key(alpha, 1.e17, np.nextafter(threshold, 1.)) is None
    assert grid._legacy_322_key(alpha, 1.e17, grid.chi_saturated(alpha, 2)) is None
    assert grid._legacy_322_key(alpha, 1.e-100, threshold) is None


@pytest.mark.parametrize("reason", ["warning", "budget", "retry"])
def test_legacy_322_reuse_requires_clean_primary_solve_and_space(tmp_path, monkeypatch, reason):
    grid.prepare(tmp_path, model="legacy", alpha=[.1], chi=[.3], f_GeV=[1.e19, 1.e18],
                 time_points=8, t_range_yr=(.01, 1.e3), shards=1)
    if reason == "budget":
        monkeypatch.setattr(grid, "_LEGACY_REUSE_BYTES", 0)
    solve = grid._solve_two_level_case
    calls = []

    def checked(*args, **kwargs):
        calls.append(kwargs["extended_work"])
        if reason == "retry" and len(calls) == 1:
            raise RuntimeError("simulated solver work limit")
        row = solve(*args, **kwargs)
        if reason == "warning" and len(calls) == 1:
            row.update(warning_count=1, warning_text="simulated solver warning")
        return row

    monkeypatch.setattr(grid, "_solve_two_level_case", checked)
    if reason == "retry":
        assert grid.run_shard(tmp_path, 0, limit=1)["failed"] == 1
    assert grid.run_shard(tmp_path, 0, retry_failed=True)["failed"] == 0
    assert calls == ([False, True, False] if reason == "retry" else [False, False])


def test_checksum_repair_reports_pending_row_before_restart(tmp_path):
    grid.prepare(tmp_path, model="legacy", alpha=[.1], chi=[.3], f_GeV=[1.e19, 1.e18],
                 time_points=8, t_range_yr=(.01, 1.e3), shards=1)
    assert grid.run_shard(tmp_path, 0)["failed"] == 0
    path = tmp_path / "shard_0000.h5"
    with grid.h5py.File(path, "r+") as saved:
        saved["row_sha256"][1] = b"damaged"
    assert grid.run_shard(tmp_path, 0, retry_failed=True, limit=0)["cases_run"] == 0
    progress = json.loads(path.with_suffix(".status.json").read_text())
    assert progress["phase"] == "closed" and progress["counts"] == [1, 1, 0, 0]
    with grid.h5py.File(path, "r") as saved:
        assert saved["status"][1] == saved["runtime_s"][1] == 0
    assert grid.run_shard(tmp_path, 0, retry_failed=True)["cases_run"] == 1
    with grid.h5py.File(path, "r") as saved:
        assert saved["nfev"][1] > 0 and saved["status"][1] == 1


def test_pilot_merge_closes_scratch_before_cleanup_and_recovers_checksum(tmp_path, monkeypatch):
    directory, download = tmp_path / "grid", tmp_path / "download"
    grid.prepare(directory, model="legacy", alpha=[.1], f_GeV=[1e19], chi=[.01], time_points=8)
    samples = np.array([[1., 2.e-25, 3.e-30, .01, .1]])
    monkeypatch.setattr(grid, "retain_samples", lambda *args: samples)
    grid.run_shard(directory, 0)

    # An open mapping can leave an NFS placeholder until after rmdir.
    # Track only the scratch resources, without keeping any mappings alive.
    import weakref
    mappings = []
    streams = []
    original_open = Path.open

    class TrackedMap(np.memmap):
        def __new__(cls, *args, **kwargs):
            array = super().__new__(cls, *args, **kwargs)
            mappings.append(weakref.ref(array._mmap))
            return array

    def track_open(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        if path.parent.name.startswith("qc_pack_"):
            streams.append(stream)
        return stream

    class SharedDirectory(grid.tempfile.TemporaryDirectory):
        def cleanup(self):
            if Path(self.name).name.startswith("qc_pack_"):
                assert all(ref() is None or ref().closed for ref in mappings)
                assert all(stream.closed for stream in streams)
            super().cleanup()

    monkeypatch.setattr(grid.np, "memmap", TrackedMap)
    monkeypatch.setattr(Path, "open", track_open)
    monkeypatch.setattr(grid.tempfile, "TemporaryDirectory", SharedDirectory)
    download.mkdir()
    path = grid.pack(directory, download / "qc_table_alpha_f_chi_legacy_v2.npz")
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["extra"], samples)
        np.testing.assert_array_equal(saved["extra_offsets"], [0, 1])
    assert not list(download.glob("qc_pack_*"))
    checksum = path.with_suffix(".npz.sha256")
    assert not checksum.exists()
    monkeypatch.setattr(grid, "pack", lambda *args: pytest.fail("Repacked a completed NPZ"))
    assert grid.publish(directory, download) == path
    assert checksum.read_text() == f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"


def test_partial_packing_preserves_gaps_and_empty_samples(tmp_path):
    directory = tmp_path / "grid"
    grid.prepare(directory, model="legacy", alpha=[.06,.07,.08,.09,.1], f_GeV=[1e19],
                 chi=[.01], time_points=8, shards=5)
    for shard in (3, 1):
        grid.run_shard(directory, shard)
    with np.load(grid.pack(directory, tmp_path / "partial.npz", allow_incomplete=True)) as saved:
        assert saved["incomplete"]
        assert saved["valid_cases"].tolist() == [False, True, False, True, False]
        assert np.isnan(saved["results"][[0, 2, 4]]).all()
        np.testing.assert_array_equal(saved["results"][[1, 3], 0, 3], [.07, .09])
        assert saved["extra"].shape == (0, 5)
        assert saved["extra_offsets"].tolist() == [0] * 6


@pytest.mark.parametrize('interrupted_dataset', ['status', 'warnings'])
def test_interrupted_shard_initialization_does_not_leave_partial_checkpoint(
        tmp_path, monkeypatch, interrupted_dataset):
    directory = tmp_path / "grid"
    grid.prepare(directory, model="legacy", alpha=[.1], f_GeV=[1e18], chi=[.01], time_points=8)
    path = directory / "shard_0000.h5"
    create_dataset = grid.h5py.Group.create_dataset

    def interrupt(group, name, *args, **kwargs):
        if name == interrupted_dataset:
            raise OSError("interrupted checkpoint initialization")
        return create_dataset(group, name, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(grid.h5py.Group, "create_dataset", interrupt)
        with pytest.raises(OSError, match="interrupted checkpoint"):
            grid.run_shard(directory, 0)
    assert not path.exists()
    assert grid.status(directory)['missing_shards'] == [0]
    assert grid.run_shard(directory, 0)['cases_run'] == 1
    assert grid.run_shard(directory, 0)['cases_run'] == 0


def test_old_partial_checkpoint_reports_recovery_path(tmp_path):
    grid.prepare(tmp_path, model="legacy", alpha=[.1], f_GeV=[1e18], chi=[.01], time_points=8)
    _, digest = grid._manifest(tmp_path)
    path = tmp_path / "shard_0000.h5"
    with grid.h5py.File(path, 'w') as partial:
        partial.attrs['manifest_sha256'] = digest
        partial.attrs['first_case'] = 0
    with pytest.raises(ValueError, match="missing datasets.*move it aside"):
        grid.run_shard(tmp_path, 0, retry_failed=True)
    assert path.exists()


def test_resume_rejects_changed_solver_source(tmp_path, monkeypatch):
    grid.prepare(tmp_path, model='legacy', alpha=[.1], f_GeV=[1.e18], chi=[.01], time_points=8)
    monkeypatch.setattr(grid, '_source_id', lambda: {'cloud_evolution.py':'different'})
    with pytest.raises(ValueError, match='sources changed'):
        grid.run_shard(tmp_path,0,retry_failed=True)
    assert not (tmp_path/'shard_0000.h5').exists()


def test_repeat_submit_does_not_duplicate_live_array_after_merge_rejection(tmp_path):
    sbatch, squeue = tmp_path/'sbatch', tmp_path/'squeue'
    sbatch.write_text('#!/bin/bash\necho "$*" >> "$CALLS"\n'
                      '[[ "$*" == *"--dependency="* ]] && exit 9\necho 912\n')
    squeue.write_text(
        '#!/bin/bash\n'
        '[[ $# == 5 && $1 == -u && $2 == "$(id -un)" && $3 == -h && $4 == -o && $5 == %F ]] || exit 2\n'
        'echo 912\n'
    )
    for executable in (sbatch,squeue):
        executable.chmod(0o755)
    calls = tmp_path/'calls'
    env = dict(os.environ,PATH=f"{tmp_path}:{os.environ['PATH']}",CALLS=str(calls),
               PROJECT=str(ROOT),PYTHON=sys.executable,GRID_ROOT=str(tmp_path/'run'),
               SUBMIT_DRY_RUN='0',QC_PILOT='1')
    args = ['bash','cluster/launch_cloud_grid.slurm','submit','legacy']
    initial = subprocess.run(args,cwd=ROOT,env=env,capture_output=True,text=True)
    assert initial.returncode == 9
    retry = subprocess.run(args,cwd=ROOT,env=env,capture_output=True,text=True)
    assert retry.returncode and '912 is still active' in retry.stderr
    assert len(calls.read_text().splitlines()) == 2


def test_simultaneous_cloud_submissions_share_one_worker_and_merge(tmp_path):
    sbatch, squeue = tmp_path / "sbatch", tmp_path / "squeue"
    sbatch.write_text(
        '#!/bin/bash\n'
        'echo "$*" >> "$CALLS"\n'
        'if [[ "$*" == *"--dependency="* ]]; then echo 202; exit; fi\n'
        'touch "$STARTED"\n'
        'for ((i=0; i<1000; i++)); do\n'
        '    if [[ -e "$RELEASE" ]]; then echo 201; exit; fi\n'
        '    sleep 0.03\n'
        'done\n'
        'exit 3\n'
    )
    squeue.write_text('#!/bin/bash\nprintf "201\\n202\\n"\n')
    for path in (sbatch, squeue):
        path.chmod(0o755)
    calls, started, release = (tmp_path / name for name in ("calls", "started", "release"))
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", CALLS=str(calls),
               PROJECT=str(ROOT), PYTHON=sys.executable, GRID_ROOT=str(tmp_path / "run"),
               SUBMIT_DRY_RUN="0", QC_PILOT="1", STARTED=str(started), RELEASE=str(release))
    args = ["bash", "cluster/launch_cloud_grid.slurm", "submit", "legacy"]
    with subprocess.Popen(args, cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as first:
        try:
            end = time.monotonic() + 10
            while not started.exists() and time.monotonic() < end and first.poll() is None:
                time.sleep(.02)
            assert started.exists(), "first submitter did not reach mock sbatch"
            second = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=5)
            assert second.returncode != 0 and "Another submission is in progress" in second.stderr
        finally:
            release.touch()
        _, stderr = first.communicate(timeout=10)
        assert first.returncode == 0, stderr
    assert len(calls.read_text().splitlines()) == 2
    history = tmp_path / "run_pilot/legacy/submitted.jobs"
    assert history.read_text().splitlines() == ["array 201", "merge 202"]
    third = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=5)
    assert third.returncode != 0 and "201 is still active" in third.stderr


def test_unconfirmed_cloud_submission_blocks_restarts(tmp_path):
    sbatch = tmp_path / "sbatch"
    sbatch.write_text('#!/bin/bash\necho x >> "$CALLS"\necho unexpected-output\n')
    sbatch.chmod(0o755)
    calls = tmp_path / "calls"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", CALLS=str(calls),
               PROJECT=str(ROOT), PYTHON=sys.executable, GRID_ROOT=str(tmp_path / "run"),
               SUBMIT_DRY_RUN="0", QC_PILOT="1")
    args = ["bash", "cluster/launch_cloud_grid.slurm", "submit", "legacy"]
    first = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)
    assert first.returncode and "Unrecognized sbatch result" in first.stderr
    second = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)
    assert second.returncode and "Unconfirmed Slurm submission" in second.stderr
    assert calls.read_text().splitlines() == ["x"]
