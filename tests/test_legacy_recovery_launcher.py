"""Exercise legacy recovery submission without contacting Slurm."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = "cluster/launch_cloud_grid.slurm"


@pytest.fixture
def recovery_project(tmp_path):
    project = tmp_path / "checkout"
    (project / "cluster").mkdir(parents=True)
    (project / "scripts").mkdir()
    for name in (LAUNCHER, "cluster/slurm_mail.sh", "cluster/submission_lock.sh"):
        shutil.copy2(ROOT / name, project / name)
    (project / "scripts/cloud_grid_recovery.py").write_text(
        'import json, os, sys\n'
        'from pathlib import Path\n'
        'operation, grid, *args = sys.argv[1:]\n'
        'assert grid == str(Path(os.environ["TEST_GRID"]) / "legacy")\n'
        'if operation == "plan":\n'
        '    if args != ["--dry-run"]:\n'
        '        assert not args\n'
        '        (Path(grid) / "plan.json").write_text("planned")\n'
        '    print(os.environ["TEST_COUNT"])\n'
        'elif operation == "worker":\n'
        '    assert not args\n'
        '    print(os.environ["SLURM_ARRAY_TASK_ID"])\n'
        'elif operation == "publish":\n'
        '    assert args == [str(Path(os.environ["TEST_GRID"]) / "download")]\n'
        '    print(json.dumps([operation, grid, *args]))\n'
        'else:\n'
        '    raise ValueError(operation)\n'
    )
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    sbatch = binary_dir / "sbatch"
    sbatch.write_text(
        '#!/bin/bash\n'
        'printf "%q " "$@" >> "$SBATCH_CALLS"\n'
        'printf "\\n" >> "$SBATCH_CALLS"\n'
        'case " $* " in\n'
        '    *" --job-name=qc-repair-legacy "*) echo "321;testcluster" ;;\n'
        '    *" --job-name=qc-repair-pack-legacy "*) echo 654 ;;\n'
        '    *) exit 91 ;;\n'
        'esac\n'
    )
    squeue = binary_dir / "squeue"
    squeue.write_text(
        '#!/bin/bash\n'
        '[[ $# == 5 && $1 == -u && $2 == "$(id -un)" && $3 == -h && $4 == -o && $5 == %F ]] || exit 92\n'
        'touch "$SQUEUE_CALLS"\n'
        'printf "%s\\n" "$TEST_ACTIVE_JOBS"\n'
    )
    for command in (sbatch, squeue):
        command.chmod(0o755)
    grid = project / "production grid"
    (grid / "legacy").mkdir(parents=True)
    (grid / "legacy/manifest.json").touch()
    (grid / "legacy/submitted.jobs").write_text("array 101\npack 102\n")
    (grid / "historical").mkdir()
    (grid / "historical/submitted.jobs").write_text("array 902\npack 903\n")
    env = {
        "PATH": f"{binary_dir}:{os.environ['PATH']}",
        "PROJECT": str(project),
        "PYTHON": sys.executable,
        "TMPDIR": str(tmp_path),
        "GRID_ROOT": grid.name,
        "TEST_GRID": str(grid),
        "TEST_COUNT": "187",
        "TEST_ACTIVE_JOBS": "902\n903",
        "SBATCH_CALLS": str(tmp_path / "sbatch.args"),
        "SQUEUE_CALLS": str(tmp_path / "squeue.args"),
    }
    return project, grid, env


def launch(project, env, *args):
    return subprocess.run(
        ["bash", LAUNCHER, *(args or ("recover-legacy",))], cwd=project, env=env,
        capture_output=True, text=True, timeout=10,
    )


def test_dry_run_uses_mail_and_makes_no_changes(recovery_project):
    project, grid, env = recovery_project
    before = set(project.rglob("*"))
    env.update(SUBMIT_DRY_RUN="1", SBATCH_MAIL_USER="test@example.org", QC_EXPECT_FAILED="187")
    result = launch(project, env)
    assert result.returncode == 0, result.stderr
    worker, pack = [shlex.split(line) for line in result.stdout.splitlines() if line.startswith("sbatch ")]
    assert worker[-2:] == ["recovery-worker", str(grid / "legacy")]
    assert {"--job-name=qc-repair-legacy", "--cpus-per-task=1", "--array=0-186%32"} <= set(worker)
    assert pack[-3:] == ["recovery-pack", str(grid / "legacy"), str(grid / "download")]
    assert {"--job-name=qc-repair-pack-legacy", "--dependency=afterok:ARRAY_ID",
            "--kill-on-invalid-dep=yes", "--array=0-0", "--mem=16G", "--time=12:00:00"} <= set(pack)
    for command in (worker, pack):
        assert {"--mail-user=test@example.org", "--mail-type=END,FAIL"} <= set(command)
    assert set(project.rglob("*")) == before
    assert not Path(env["SBATCH_CALLS"]).exists()
    assert not Path(env["SQUEUE_CALLS"]).exists()
    assert not list(Path(env["TMPDIR"]).glob("cloud-grid-preview.*"))


def test_submission_ignores_historical_and_records_real_dependency(recovery_project):
    project, grid, env = recovery_project
    env.update(QC_WORKERS="21", QC_PACK_MEM="32G", QC_PACK_TIME="08:00:00")
    result = launch(project, env)
    assert result.returncode == 0, result.stderr
    worker, pack = [shlex.split(line) for line in Path(env["SBATCH_CALLS"]).read_text().splitlines()]
    assert "--array=0-186%21" in worker
    assert {"--dependency=afterok:321", "--mem=32G", "--time=08:00:00"} <= set(pack)
    assert (grid / "legacy/plan.json").exists()
    assert (grid / "legacy/submitted.jobs").read_text() == "array 101\npack 102\narray 321\nmerge 654\n"
    assert not (grid / "legacy/submitted.jobs.pending").exists()
    assert (grid / "historical/submitted.jobs").read_text() == "array 902\npack 903\n"
    assert Path(env["SQUEUE_CALLS"]).exists()

    run_worker = launch(project, dict(env, SLURM_ARRAY_TASK_ID="186"), *worker[-2:])
    assert run_worker.returncode == 0 and run_worker.stdout.strip() == "186"
    run_pack = launch(project, env, *pack[-3:])
    assert run_pack.returncode == 0 and json.loads(run_pack.stdout) == [
        "publish", str(grid / "legacy"), str(grid / "download"),
    ]


@pytest.mark.parametrize(("settings", "message"), [
    ({"GRID_ROOT": ""}, "Set GRID_ROOT explicitly"),
    ({"GRID_ROOT": "missing"}, "existing full production grid"),
    ({"GRID_ROOT": "production grid_pilot/"}, "existing full production grid"),
    ({"QC_PILOT": "1"}, "use recover-legacy with QC_PILOT=0"),
    ({"TEST_ACTIVE_JOBS": "101\n902"}, "101 is still active"),
    ({"TEST_ACTIVE_JOBS": "102\n902"}, "102 is still active"),
    ({"QC_EXPECT_FAILED": "188"}, "Expected 188 failed legacy cases, found 187"),
    ({"QC_WORKERS": "0"}, "QC_WORKERS must be positive"),
    ({"TEST_COUNT": "unexpected"}, "Invalid failed-case count"),
])
def test_recovery_guards_block_submission(recovery_project, settings, message):
    project, grid, env = recovery_project
    (project / "production grid_pilot").symlink_to(grid, target_is_directory=True)
    result = launch(project, dict(env, **settings))
    assert result.returncode != 0 and message in result.stderr
    assert not Path(env["SBATCH_CALLS"]).exists()
    if "still active" in message:
        assert not (grid / "legacy/plan.json").exists()


def test_empty_plan_does_not_submit(recovery_project):
    project, _, env = recovery_project
    result = launch(project, dict(env, TEST_COUNT="0", QC_EXPECT_FAILED="0"))
    assert result.returncode == 0 and "No failed legacy cases" in result.stdout
    assert not Path(env["SBATCH_CALLS"]).exists()
