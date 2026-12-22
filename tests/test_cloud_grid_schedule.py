"""Compare concurrent microshards and canonical QC tables on a real tiny grid."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep

import numpy as np
import pytest

import cloud_grid_schedule as schedule
from core import eV_to_Hz, yr_to_sec

grid = schedule.grid
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model", ("legacy", pytest.param("corrected", marks=pytest.mark.requires_data)))
def test_checkpoint_schedule_preserves_packed_output(tmp_path, model):
    options = dict(
        model=model, alpha=[.045, .065], f_GeV=[1e19, 1e17], chi=[.9, .2],
        t_range_yr=(.01, 1e8), time_points=12, pin_channels=model == "corrected",
    )
    original = tmp_path / "canonical"
    target = tmp_path / "scheduled"
    grid.prepare(original, shards=2, **options)
    for shard in range(2):
        assert schedule.solve(original, shard)["failed"] == 0
    grid.prepare(target, shards=8, **options)
    plan = schedule.prepare_plan(target, original)
    assert plan["timing_ranges"] == 2
    assert schedule.prepare_plan(target) == plan

    worker = [sys.executable, "-B", str(Path(schedule.__file__).resolve()), "worker", str(target)]
    limits = dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    env = dict(os.environ, **limits, SLURM_ARRAY_JOB_ID="901")
    with subprocess.Popen(worker, env=env, stdout=subprocess.PIPE, text=True) as first:
        second = subprocess.run(
            worker, env=dict(env, SLURM_ARRAY_TASK_ID="1"), capture_output=True,
            text=True, timeout=90, check=True,
        )
        first_logs, _ = first.communicate(timeout=90)
        assert first.returncode == 0
    claimed = [line for line in (first_logs + "\n" + second.stdout).splitlines() if line.startswith("Claimed ")]
    assert sorted(claimed) == [f"Claimed shard_{idx:04d}" for idx in range(8)]

    recovered = subprocess.run(worker, env=env, capture_output=True, text=True, timeout=90, check=True)
    assert "Claimed " not in recovered.stdout
    report = grid.status(target, read_closed_shards=True)
    assert report["pending"] == report["failed"] == 0
    assert report["complete"] + report["physical_stop"] == 8
    baseline = grid.publish(original, tmp_path / "old")
    optimized = grid.publish(target, tmp_path / "new")
    assert grid.publish(target, tmp_path / "new") == optimized
    assert optimized.with_suffix(".npz.sha256").read_text() == f"{grid.file_sha256(optimized)}  {optimized.name}\n"
    with np.load(baseline, allow_pickle=False) as old, np.load(optimized, allow_pickle=False) as new:
        assert set(old.files) == set(new.files)
        for key in old.files:
            if key not in {"manifest_json", "shard_sha256", "runtime_s", "total_runtime_s"}:
                np.testing.assert_array_equal(old[key], new[key], err_msg=key)


def test_priority_uses_estimated_cost():
    config = dict(
        shards=8, axes=dict(alpha=[.045, .065], f_GeV=[1e19, 1e17], chi=[.9, .2], mass_msun=[5.]),
    )
    assert schedule.priority(config, [(0, 2, 10.), (2, 4, 2.), (4, 8, 1.)]) == [1, 0, 3, 2, 7, 6, 5, 4]


@pytest.mark.parametrize("model", ("legacy", "corrected"))
def test_old_timing_snapshot_is_usable_at_lower_age(tmp_path, model):
    options = dict(model=model, alpha=[.045], f_GeV=[1e19], chi=[.2], time_points=8)
    old = tmp_path / "old"
    new = tmp_path / "new"
    grid.prepare(old, t_range_yr=(.01, 100e9), **options)
    grid.prepare(new, t_range_yr=(.01, 15e9), **options)
    _, digest = grid._manifest(old)
    grid._write_progress(old / "shard_0000.h5", digest, 0, np.array([1]), np.array([1.]), "closed")
    assert schedule.prepare_plan(new, old)["timing_manifest_sha256"] == digest


def test_failed_shard_waits_for_next_array(tmp_path, monkeypatch):
    directory = tmp_path / "grid"
    grid.prepare(directory, model="legacy", alpha=[.045], f_GeV=[1e19], chi=[.1])
    schedule.prepare_plan(directory)
    attempts = []

    def solve(path, shard):
        attempts.append(shard)
        return {"failed": 1}

    monkeypatch.setattr(schedule, "solve", solve)
    with pytest.raises(SystemExit, match="Unresolved failures"):
        schedule.work(directory, run_id="900")
    schedule.work(directory, run_id="900")
    assert attempts == [0]
    with pytest.raises(SystemExit, match="Unresolved failures"):
        schedule.work(directory, run_id="901")
    assert attempts == [0, 0]


def test_worker_exit_resumes_committed_rows(tmp_path):
    directory = tmp_path / "grid"
    grid.prepare(
        directory, model="legacy", alpha=[.045], f_GeV=[1e19], chi=[.01, .02],
        t_range_yr=(.01, 15e9), time_points=8, shards=1,
    )
    schedule.prepare_plan(directory)
    ready = tmp_path / "ready"
    interruptible_worker = """
from pathlib import Path
import sys
import time
import cloud_grid_schedule as schedule

real = schedule.grid._solve_two_level_case
calls = 0

def block_second_row(*args, **kwargs):
    global calls
    calls += 1
    if calls == 2:
        Path(sys.argv[2]).touch()
        time.sleep(120)
    return real(*args, **kwargs)

schedule.grid._solve_two_level_case = block_second_row
schedule.work(Path(sys.argv[1]), run_id="900")
"""
    env = dict(os.environ, PYTHONPATH=str(Path(schedule.__file__).parent))
    interrupted = subprocess.Popen(
        [sys.executable, "-B", "-c", interruptible_worker, str(directory), str(ready)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = monotonic() + 30
        while not ready.exists() and interrupted.poll() is None and monotonic() < deadline:
            sleep(.05)
    finally:
        if interrupted.poll() is None:
            interrupted.kill()
        original, errors = interrupted.communicate(timeout=10)
    assert ready.exists(), errors
    assert "case 0: status=1" in original
    assert "case 1: status=1" not in original
    resumed = subprocess.run(
        [sys.executable, "-B", str(schedule.__file__), "worker", str(directory)],
        env=dict(env, SLURM_ARRAY_JOB_ID="901"), capture_output=True, text=True, timeout=30, check=True,
    )
    assert "case 0: status=1" not in resumed.stdout
    assert "case 1: status=1" in resumed.stdout
    assert grid.status(directory, read_closed_shards=True)["complete"] == 2


@pytest.mark.parametrize(("pilot", "command"), ((0, "balanced"), (1, "balanced"), (0, "pilot-then-full")))
@pytest.mark.parametrize("model", ("legacy", pytest.param("corrected", marks=pytest.mark.requires_data)))
def test_launcher_requests_physical_max_age(tmp_path, pilot, command, model):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "scripts").symlink_to(ROOT / "scripts")
    (checkout / "cluster").mkdir()
    for name in ("launch_cloud_grid.slurm", "launch_balanced_cloud_grid.sh", "submission_lock.sh", "slurm_mail.sh"):
        shutil.copy2(ROOT / "cluster" / name, checkout / "cluster" / name)
    (checkout / "cluster/mail.conf").write_text("grid@example.org\n")
    executable = tmp_path / "sbatch"
    executable.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$*" >> "$SCHEDULE_TEST_JOBS"\nwc -l < "$SCHEDULE_TEST_JOBS" | tr -d " "\n'
    )
    executable.chmod(0o700)
    jobs = tmp_path / "jobs.log"
    schedule_root = tmp_path / "schedule"
    launcher = checkout / "cluster/launch_cloud_grid.slurm"
    env = dict(
        os.environ, PYTHON=sys.executable, PATH=f"{tmp_path}:{os.environ['PATH']}",
        PROJECT=str(checkout), QC_PILOT=str(pilot), SUBMIT_DRY_RUN="0", GRID_ROOT=str(schedule_root),
        QC_WORKERS="120", QC_TIMING_ROOT=str(tmp_path / "missing"), SCHEDULE_TEST_JOBS=str(jobs),
    )
    env.pop("SBATCH_MAIL_USER", None)
    env.pop("SBATCH_MAIL_TYPE", None)
    result = subprocess.run(
        ["bash", str(launcher), command, *([] if model == "legacy" else [model])], cwd=checkout, env=env, capture_output=True, text=True,
        check=True, timeout=90,
    )
    commands = jobs.read_text().splitlines()
    assert all('--cpus-per-task=1 ' in command for command in commands[::2])
    assert all('--cpus-per-task=2 ' in command for command in commands[1::2])
    assert "Slurm mail: grid@example.org (END,FAIL)" in result.stdout
    for submission in commands:
        assert [arg for arg in submission.split() if arg.startswith("--mail-")] == [
            "--mail-user=grid@example.org", "--mail-type=END,FAIL"]
    first_id = 1
    if command == "pilot-then-full":
        assert len(commands) == 4
        assert "--array=0-7" in commands[0]
        assert "--dependency=afterok:1 " in commands[1]
        assert "--dependency=afterok:2 " in commands[2]
        assert "--kill-on-invalid-dep=yes" in commands[2]
        commands = commands[2:]
        first_id = 3
    assert len(commands) == 2
    expected_array = "--array=0-7" if pilot else "--array=0-119"
    assert expected_array in commands[0]
    assert f"--dependency=afterok:{first_id} " in commands[1]
    folder = schedule_root.with_name(schedule_root.name + "_pilot") if pilot else schedule_root
    config = json.loads((folder / model / "manifest.json").read_text())
    assert config["t_range_yr"][1] == 15e9
    tau = grid._time_axis(config)
    full_axes = grid.production_axes(model)
    np.testing.assert_array_equal(tau, grid.notebook_time_axis(full_axes[0])[0])
    if pilot:
        case = 314345 if model == "corrected" else 201067
        indices = np.unravel_index(case, tuple(map(len, full_axes)))
        for axis, index, name in zip(full_axes, indices, grid.AXES[:3]):
            assert axis[index] in config["axes"][name]
    for alpha in config["axes"]["alpha"]:
        mu = grid.mu_f(alpha, config["Mbh_initial_reference"])
        cutoff = mu * 1e-9 * config["notebook_year_GeV"] * config["t_range_yr"][1]
        last = tau[tau <= cutoff][-1]
        rate_in_years = mu * eV_to_Hz * yr_to_sec
        physical_upper_age = last / rate_in_years
        assert 14.999e9 < physical_upper_age <= 15e9
