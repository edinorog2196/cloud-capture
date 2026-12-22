"""Submission-only checks: no real Slurm calls or scientific computations."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import run_detection_rate_task as rate_task
from fast_rates import R_INFL_A_THOMAS, R_INFL_B_THOMAS


CLUSTER = Path(__file__).resolve().parents[1] / "cluster"


@pytest.fixture
def suite_env(tmp_path):
    (tmp_path / "cluster").symlink_to(CLUSTER, target_is_directory=True)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    python = bindir / "python"
    python.write_text("#!/bin/bash\nexit 0\n")
    python.chmod(0o755)
    sbatch = bindir / "sbatch"
    sbatch.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "p = pathlib.Path(os.environ['MOCK_LOG'])\n"
        "calls = json.loads(p.read_text()) if p.exists() else []\n"
        "calls.append(sys.argv[1:])\n"
        "p.write_text(json.dumps(calls))\n"
        "if os.environ.get('FAIL_PACK') == '1' and any("
        "'pack_detection_scan_summary.slurm' in x for x in sys.argv): sys.exit(7)\n"
        "print(1000 + len(calls))\n"
    )
    sbatch.chmod(0o755)
    return dict(
        os.environ, PROJECT=str(tmp_path), PYTHON=str(python),
        PATH=str(bindir) + os.pathsep + os.environ["PATH"],
        MOCK_LOG=str(tmp_path / "calls.json"), TOTAL_TASKS="2",
        ARRAY_COUNT="1", WORKERS_PER_ARRAY="2", SUBMIT_DRY_RUN="0", QC_REBUILD_MODEL="legacy",
    )


def run_suite(env, *cases):
    return subprocess.run(
        ["bash", str(CLUSTER / "launch_suite.sh"), *cases],
        env=env, text=True, capture_output=True,
    )


@pytest.mark.parametrize("script", ["launch_suite.sh", "submit_detection_rate_scan.sh",
                                     "launch_detection_rates.slurm", "pack_detection_scan_summary.slurm"])
@pytest.mark.parametrize("model,tag,stem", [
    ("", "qcl2cv2", "legacy_v2"), ("corrected", "qca5cv2", "corrected_v5"),
])
def test_rate_jobs_never_implicitly_use_archived_inputs(suite_env, script, model, tag, stem):
    suite_env.pop("QC_REBUILD_MODEL")
    if model:
        suite_env["QC_REBUILD_MODEL"] = model
    suite_env.pop("CLOUD_CAPTURE_HISTORICAL", None)
    suite_env.update(QC_TABLE_VARIANT="original", QC_TABLE="old.npz", RESULTS_DIR="old",
                     SUBMIT_DRY_RUN="1", DRY_RUN="1", TASK_ID="0")
    run = subprocess.run(["bash", str(CLUSTER / script)], env=suite_env,
                         text=True, capture_output=True)
    assert run.returncode == 0, run.stderr
    assert f"_{tag}_" in run.stdout and "old.npz" not in run.stdout
    if script != "pack_detection_scan_summary.slurm":
        assert f"qc_table_alpha_f_chi_{stem}.npz" in run.stdout
        assert "responses_coulomb_v2" in run.stdout
    assert not Path(suite_env["MOCK_LOG"]).exists()


def test_continuation_waits_for_pack_and_passes_remaining_cases(suite_env):
    suite_env.update(SBATCH_MAIL_USER="rates@example.org", SBATCH_MAIL_TYPE="BEGIN,END,FAIL")
    result = run_suite(suite_env, "spin_gaussian", "mmax80", "p0_07")
    assert result.returncode == 0, result.stderr
    calls = json.loads(Path(suite_env["MOCK_LOG"]).read_text())
    assert len(calls) == 4  # prep, one array, pack, continuation; no second scan
    for call in calls:
        assert [arg for arg in call if arg.startswith("--mail-")] == [
            "--mail-user=rates@example.org", "--mail-type=BEGIN,END,FAIL"]
    assert "--dependency=afterok:1001" in calls[1]
    assert "--dependency=afterok:1002" in calls[2]
    assert "--dependency=afterok:1003" in calls[3]
    for call in calls[1:]:
        assert "--kill-on-invalid-dep=yes" in call
        assert "--wait" not in call
    assert calls[3][-3:] == [str(Path(suite_env["PROJECT"]) / "cluster/launch_suite.sh"),
                            "mmax80", "p0_07"]
    assert "GAUSSIAN_SPIN_SIGMA=0.15" in " ".join(calls[0])


def test_full_legacy_suite_uses_256_cpus_and_stays_legacy(suite_env):
    for key in ("ARRAY_COUNT", "WORKERS_PER_ARRAY", "TOTAL_TASKS", "ARRAY_CONCURRENCY",
                "SBATCH_CPUS_PER_TASK", "RATE_WORKER_MEM"):
        suite_env.pop(key, None)
    suite_env["QC_REBUILD_MODEL"] = "legacy"
    preview = run_suite(dict(suite_env, SUBMIT_DRY_RUN="1"))
    assert preview.returncode == 0, preview.stderr
    assert preview.stdout.count("qc_rebuild_model=legacy") == 14
    assert preview.stdout.count("max_workers=64 cpus_per_worker=4 max_rate_cpus=256") == 14
    assert preview.stdout.count("qc_tag=qcl2cv2") == 14
    assert not Path(suite_env["MOCK_LOG"]).exists()
    result = run_suite(suite_env)
    assert result.returncode == 0, result.stderr
    calls = json.loads(Path(suite_env["MOCK_LOG"]).read_text())
    assert len(calls) == 7  # preparation, four arrays, pack, continuation
    assert "--mem=32G" in calls[0]
    for i, args in enumerate(calls[1:5]):
        assert {"--array=0-248%16", "--cpus-per-task=4", "--mem=30G"} <= set(args)
        assert f"TASK_OFFSET={249*i},TASK_STRIDE=996," in " ".join(args)
        assert "qc_table_alpha_f_chi_legacy_v2.npz" in " ".join(args)
    assert "--dependency=afterok:1002:1003:1004:1005" in calls[5]
    assert "--dependency=afterok:1006" in calls[6]
    assert "radius_thomas" in calls[6]


def test_queued_legacy_continuation_reads_worker_memory_at_submission(suite_env, tmp_path):
    suite_env.update(QC_REBUILD_MODEL="legacy", RATE_WORKER_MEM="32G", GRID_ROOT=str(tmp_path))
    first = run_suite(suite_env, "legacy_p01", "radius_thomas")
    assert first.returncode == 0, first.stderr
    log = Path(suite_env["MOCK_LOG"])
    calls = json.loads(log.read_text())
    assert "--mem=32G" in calls[1]
    assert calls[-1][-1] == "radius_thomas"
    (tmp_path / "legacy_rate_worker_mem").write_text("30G\n")
    second = run_suite(suite_env, calls[-1][-1])
    assert second.returncode == 0, second.stderr
    calls = json.loads(log.read_text())
    assert "--mem=32G" in calls[4] and "--mem=30G" in calls[5]
    assert "rate_worker_memory=30G" in second.stdout
    assert "rate_prepare_memory=32G" in second.stdout
    assert "qc_table_alpha_f_chi_legacy_v2.npz" in " ".join(calls[5])


def test_queued_legacy_scan_can_pool_all_workers_after_submission(suite_env, tmp_path):
    suite_env.update(QC_REBUILD_MODEL="legacy", GRID_ROOT=str(tmp_path),
                     TOTAL_TASKS="12288", ARRAY_COUNT="4", WORKERS_PER_ARRAY="249",
                     ARRAY_CONCURRENCY="16", SBATCH_CPUS_PER_TASK="4", RATE_WORKER_MEM="32G")
    first = run_suite(suite_env, "legacy_p01", "spin_gwtc5", "spin_gaussian")
    assert first.returncode == 0, first.stderr
    log = Path(suite_env["MOCK_LOG"])
    calls = json.loads(log.read_text())
    assert len(calls) == 7 and "--array=0-248%16" in calls[1]
    (tmp_path / "legacy_rate_single_array").touch()
    (tmp_path / "legacy_rate_worker_mem").write_text("30G\n")
    second = run_suite(suite_env, *calls[-1][-2:])
    assert second.returncode == 0, second.stderr
    assert "arrays=1 workers_per_array=996 task_stride=996" in second.stdout
    assert "max_workers=64 cpus_per_worker=4 max_rate_cpus=256" in second.stdout
    prep, workers, pack, continuation = json.loads(log.read_text())[len(calls):]
    assert "--mem=32G" in prep
    assert {"--array=0-995%64", "--cpus-per-task=4", "--mem=30G",
            "--dependency=afterok:1008"} <= set(workers)
    assert "TASK_OFFSET=0,TASK_STRIDE=996," in " ".join(workers)
    assert "qcl2cv2_spinGWTC5" in " ".join(workers)
    assert "--dependency=afterok:1009" in pack
    assert "--dependency=afterok:1010" in continuation
    assert continuation[-1] == "spin_gaussian"


def test_single_array_marker_preserves_other_layouts_and_limits(suite_env, tmp_path):
    suite_env.update(GRID_ROOT=str(tmp_path), SUBMIT_DRY_RUN="1",
                     ARRAY_COUNT="4", WORKERS_PER_ARRAY="249", TOTAL_TASKS="12288",
                     ARRAY_CONCURRENCY="8")
    (tmp_path / "legacy_rate_single_array").touch()
    preview = run_suite(suite_env, "legacy_p01")
    assert preview.returncode == 0, preview.stderr
    assert "arrays=1 workers_per_array=996 task_stride=996\n  per-array concurrency=32" in preview.stdout
    assert "arrays=4" not in preview.stdout
    for changes, expected in [({"TOTAL_TASKS": "250"}, "arrays=2 workers_per_array=249"),
                              ({"WORKERS_PER_ARRAY": "10"}, "arrays=4 workers_per_array=10")]:
        preview = run_suite(dict(suite_env, QC_REBUILD_MODEL="legacy", **changes), "legacy_p01")
        assert preview.returncode == 0, preview.stderr
        assert expected in preview.stdout


def test_legacy_memory_file_is_validated_and_scoped_to_legacy(suite_env, tmp_path):
    suite_env.update(QC_REBUILD_MODEL="legacy", GRID_ROOT=str(tmp_path))
    suite_env.pop("RATE_WORKER_MEM", None)
    (tmp_path / "legacy_rate_worker_mem").write_text("30G\n32G\n")
    bad = run_suite(suite_env, "legacy_p01")
    assert bad.returncode == 2 and "Expected one memory request" in bad.stderr
    assert not Path(suite_env["MOCK_LOG"]).exists()
    preview = run_suite(dict(suite_env, SUBMIT_DRY_RUN="1", QC_REBUILD_MODEL="", CLOUD_CAPTURE_HISTORICAL="1"), "legacy_p01")
    assert preview.returncode == 0, preview.stderr
    assert "rate_worker_memory=8G" in preview.stdout
    assert "rate_prepare_memory=8G" in preview.stdout


def test_preview_counts_partial_arrays_and_worker_overrides(suite_env):
    suite_env.update(QC_REBUILD_MODEL="legacy", ARRAY_COUNT="4", WORKERS_PER_ARRAY="10",
                     ARRAY_CONCURRENCY="3", TOTAL_TASKS="12", SBATCH_CPUS_PER_TASK="2")
    result = run_suite(suite_env, "legacy_p01")
    assert result.returncode == 0, result.stderr
    assert "max_workers=5 cpus_per_worker=2 max_rate_cpus=10" in result.stdout
    calls = json.loads(Path(suite_env["MOCK_LOG"]).read_text())
    assert "--array=0-9%3" in calls[1] and "--array=0-1%3" in calls[2]
    assert all("--cpus-per-task=2" in call for call in calls[:3])


def test_last_case_does_not_submit_continuation(suite_env):
    # A continuation uses the script's /bin/bash and inherits the previous tail.
    result = subprocess.run(
        [str(CLUSTER / "launch_suite.sh"), "p0_07"],
        env=dict(suite_env, SUITE_NEXT_CASES="p0_07"), text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert len(json.loads(Path(suite_env["MOCK_LOG"]).read_text())) == 3


def test_pack_submission_failure_stops_chain(suite_env):
    result = run_suite(dict(suite_env, FAIL_PACK="1"), "spin_gaussian", "mmax80")
    assert result.returncode == 7
    assert len(json.loads(Path(suite_env["MOCK_LOG"]).read_text())) == 3


def test_dry_run_previews_all_cases_without_submission(suite_env):
    result = run_suite(dict(suite_env, SUBMIT_DRY_RUN="1"))
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("Suite case:") == 14
    assert result.stdout.count("Suite case: radius_thomas") == 1
    assert result.stdout.count("qc_tag=qcl2cv2") == 14
    assert not Path(suite_env["MOCK_LOG"]).exists()


def test_default_suite_starts_with_fiducial_and_exports_sampling_budget(suite_env):
    suite_env.pop("N_SAMPLES", None)
    suite_env.pop("N_BATCHES", None)
    result = run_suite(suite_env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0] == "Suite case: legacy_p01"
    assert "velocity_nodes=4 mass_strata=10" in result.stdout
    calls = json.loads(Path(suite_env["MOCK_LOG"]).read_text())
    assert len(calls) == 4
    assert "N_SAMPLES=1000000" in " ".join(calls[1])
    assert "N_BATCHES=20" in " ".join(calls[1])
    assert "spinuniform_plow0p1" in " ".join(calls[1])
    remaining = calls[3][calls[3].index(str(Path(suite_env["PROJECT"]) / "cluster/launch_suite.sh")) + 1:]
    assert remaining[0] == "spin_gwtc5" and remaining[-1] == "p0_07"
    assert len(remaining) == 13
    assert remaining[remaining.index("radius_alternative") + 1] == "radius_thomas"
    assert "--dependency=afterok:1003" in calls[3]


@pytest.mark.parametrize("model,qc_tag", [
    ("", "qclegacy"), ("legacy", "qcl2cv2"), ("corrected", "qca5cv2"),
])
def test_suite_summary_names_match_notebook(suite_env, model, qc_tag):
    suite_env.pop("N_SAMPLES", None)
    if not model:
        suite_env["CLOUD_CAPTURE_HISTORICAL"] = "1"
    result = run_suite(dict(suite_env, SUBMIT_DRY_RUN="1", QC_REBUILD_MODEL=model))
    assert result.returncode == 0, result.stderr
    notebook = json.loads((CLUSTER.parent / "notebooks/rate_analysis.ipynb").read_text())
    setup = next(''.join(c['source']) for c in notebook['cells']
                 if c['cell_type'] == 'code' and 'summary_cases = ' in ''.join(c['source']))
    # Execute just the filename mapping. The complete setup also opens rate tables.
    mapping = setup[setup.index("summary_cases = "):setup.index("summary_for = ")]
    namespace = dict(SUMMARY_DIR=Path(suite_env["PROJECT"]), qc_tag=qc_tag,
                     FIDUCIAL_PROBABILITY_THRESHOLD=0.1, R_INFL_A_THOMAS=R_INFL_A_THOMAS,
                     R_INFL_B_THOMAS=R_INFL_B_THOMAS,
                     rate_summary_inputs=rate_task.rate_summary_inputs)
    exec(compile(mapping, "rate_analysis.ipynb summary paths", "exec"), namespace)
    paths = namespace["SUMMARIES"]
    seen = []
    for block in result.stdout.split("Suite case: ")[1:]:
        name = block.splitlines()[0]
        summary = next(line.split("summary_file=", 1)[1] for line in block.splitlines() if "summary_file=" in line)
        notebook_case = "fiducial" if name == "legacy_p01" else name
        assert Path(summary).name == paths[notebook_case].name
        seen.append(notebook_case)
    assert sorted(seen) == sorted(paths)
    if model == "legacy":
        sums = (CLUSTER.parent / "data/production/rates.sha256").read_text().splitlines()
        assert len(sums) == len(paths) == 14
        assert {line.split()[1] for line in sums} == {path.name for path in paths.values()}
        for line in sums:
            digest, name = line.split()
            assert len(bytes.fromhex(digest)) == 32 and "_qcl2cv2_" in name


def test_paired_preview_covers_each_model_once(suite_env):
    result = run_suite(dict(suite_env, SUBMIT_DRY_RUN="1", QC_REBUILD_MODEL="both"))
    assert result.returncode == 0, result.stderr
    blocks = result.stdout.split("Suite case: ")[1:]
    assert len(blocks) == 28
    assert [b.splitlines()[0] for b in blocks[:14]] == [b.splitlines()[0] for b in blocks[14:]]
    for group, model, tag in ((blocks[:14], "legacy", "qcl2cv2"), (blocks[14:], "corrected", "qca5cv2")):
        assert sum(b.startswith("radius_thomas\n") for b in group) == 1
        assert all(f"qc_rebuild_model={model}" in b and f"qc_tag={tag}" in b for b in group)
    assert not Path(suite_env["MOCK_LOG"]).exists()


def test_paired_continuation_switches_model_after_pack(suite_env):
    # Replay the actual continuation arguments with the previous model still exported.
    first = run_suite(dict(suite_env, QC_REBUILD_MODEL="both"), "radius_thomas")
    assert first.returncode == 0, first.stderr
    log = Path(suite_env["MOCK_LOG"])
    calls = json.loads(log.read_text())
    assert len(calls) == 4
    assert "--dependency=afterok:1003" in calls[-1]
    assert "--kill-on-invalid-dep=yes" in calls[-1]
    assert "qc_table_alpha_f_chi_legacy_v2.npz" in " ".join(calls[1])
    script = str(Path(suite_env["PROJECT"]) / "cluster/launch_suite.sh")
    remaining = calls[-1][calls[-1].index(script) + 1:]
    assert remaining == ["corrected:radius_thomas"]
    second = run_suite(dict(suite_env, QC_REBUILD_MODEL="legacy", QC_TABLE="stale.npz"), *remaining)
    assert second.returncode == 0, second.stderr
    calls = json.loads(log.read_text())
    assert len(calls) == 7
    assert "qc_table_alpha_f_chi_corrected_v5.npz" in " ".join(calls[5])
    assert "_qca5cv2_" in " ".join(calls[6])


def test_paired_suite_rejects_bad_case_before_submission(suite_env):
    run = run_suite(dict(suite_env, QC_REBUILD_MODEL="both"), "legacy_p01", "typo")
    assert run.returncode == 2 and "Unknown suite case" in run.stderr
    assert not Path(suite_env["MOCK_LOG"]).exists()


def test_suite_rejects_unsupported_model_before_submission(suite_env):
    run = run_suite(dict(suite_env, QC_REBUILD_MODEL="unknown"), "legacy_p01")
    assert run.returncode == 2 and "QC_REBUILD_MODEL must be legacy" in run.stderr
    assert not Path(suite_env["MOCK_LOG"]).exists()


def test_suite_rejects_bad_case_before_submission(suite_env):
    run = run_suite(suite_env, "legacy_p01", "typo")
    assert run.returncode == 2 and "Unknown suite case" in run.stderr
    assert not Path(suite_env["MOCK_LOG"]).exists()


def test_radius_reruns_chain_after_packing(suite_env):
    result = run_suite(suite_env, 'radius_alternative', 'radius_thomas')
    assert result.returncode == 0, result.stderr
    calls = json.loads(Path(suite_env['MOCK_LOG']).read_text())
    assert len(calls) == 4
    assert 'R_INFL_B=1.711' in ' '.join(calls[1])
    assert '--dependency=afterok:1003' in calls[3]
    assert calls[3][-1] == 'radius_thomas'
    preview = run_suite(dict(suite_env, SUBMIT_DRY_RUN='1'), 'radius_thomas')
    assert preview.returncode == 0, preview.stderr
    assert 'rinfA0p811965811965812B1p3475242706135948' in preview.stdout


def test_standalone_worker_and_packer_default_to_one_million(suite_env):
    suite_env.pop("N_SAMPLES", None)
    suite_env.pop("N_BATCHES", None)
    env = dict(suite_env, DRY_RUN="1", TASK_ID="0")
    for script in ("launch_detection_rates.slurm", "pack_detection_scan_summary.slurm"):
        result = subprocess.run(["bash", str(CLUSTER / script)], env=env,
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        assert "_qnearest_1M_O4_" in result.stdout
        assert "_4M_" not in result.stdout
        if script == "launch_detection_rates.slurm":
            assert "--n-samples 1000000" in result.stdout
            assert "--n-batches 20" in result.stdout


def test_cluster_package_excludes_unlisted_local_tools(tmp_path, monkeypatch):
    import importlib.util
    import tarfile

    spec = importlib.util.spec_from_file_location("build_package", CLUSTER / "build_package.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "DESTINATION", tmp_path)
    monkeypatch.setattr(builder, "_input_blobs", lambda: {})
    for folder, names in builder.RELEASE_FILES.items():
        for name in names:
            path = tmp_path / folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((CLUSTER.parent / folder / name).read_bytes())
    for name in ("scripts/local.py", "scripts/encounter_api/local.py", "cluster/local.sh",
                 "cluster/local.slurm", "cluster/mail.conf", "cluster/local.env"):
        (tmp_path / name).write_text("private sentinel")
    builder.build()
    with tarfile.open(tmp_path / (builder.NAME + ".tar.gz")) as archive:
        names = {item.name.split("/", 1)[1] for item in archive.getmembers()}
        assert {"data/production/cloud.sha256", "data/production/rates.sha256", "scripts/qc_auger.py"} <= names
        for item in archive.getmembers():
            assert b"private sentinel" not in archive.extractfile(item).read()
