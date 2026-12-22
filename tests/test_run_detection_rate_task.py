from __future__ import annotations

import pytest

pytestmark = pytest.mark.requires_data

import json
import inspect
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

import run_detection_rate_task as rate_task
from fast_rates import DetectionRateEstimate, DetectionRateResult
import fast_rates


def test_rate_input_selection_requires_an_explicit_historical_choice(monkeypatch, tmp_path):
    for name in ("CLOUD_CAPTURE_HISTORICAL", "CLOUD_CAPTURE_QC_TABLE", "CLOUD_CAPTURE_RESPONSES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", ["run_detection_rate_task.py", "--total-tasks", "1"])
    with pytest.raises(ValueError, match="--qc-rebuild-model"):
        rate_task.main()


def test_notebook_rate_inputs_ignore_shell_settings(monkeypatch, tmp_path):
    historical_qc = tmp_path / "archived.npz"
    np.savez(historical_qc, results=[])
    rebuilt = tmp_path / "new.npz"
    np.savez(rebuilt, cloud_model="legacy", cloud_model_version=2)
    monkeypatch.setenv("CLOUD_CAPTURE_HISTORICAL", "1")
    monkeypatch.setenv("CLOUD_CAPTURE_QC_TABLE", str(historical_qc))
    monkeypatch.setenv("CLOUD_CAPTURE_RESPONSES", str(tmp_path / "old"))
    calls = []
    monkeypatch.setattr(rate_task, "validate_omega_kernel_grid",
                        lambda path, continuum_version: calls.append((path, continuum_version)))
    monkeypatch.setattr(rate_task, "validate_rebuilt_qc_table",
                        lambda path, model: calls.append((path, model)))
    with pytest.raises(ValueError, match="Selected corrected.*contains legacy"):
        rate_task.notebook_rate_provenance(rebuilt, tmp_path, expected_model="corrected")
    with pytest.raises(ValueError, match="HISTORICAL=True"):
        rate_task.notebook_rate_provenance(historical_qc, tmp_path)
    with pytest.raises(ValueError, match="HISTORICAL=False"):
        rate_task.notebook_rate_provenance(rebuilt, tmp_path, historical=True)
    provenance = rate_task.notebook_rate_provenance(rebuilt, tmp_path)
    assert provenance["kernel_continuum_version"] == rate_task.REBUILT_CONTINUUM_VERSION
    assert calls == [(rebuilt, "legacy"), (tmp_path, rate_task.REBUILT_CONTINUUM_VERSION)]
    monkeypatch.delenv("CLOUD_CAPTURE_HISTORICAL")
    archived = rate_task.notebook_rate_provenance(historical_qc, tmp_path, historical=True)
    assert archived["cloud_qc_table_sha256"] == rate_task.file_sha256(historical_qc)
    assert calls[-1] == (tmp_path, None)


def test_unknown_grid_cannot_be_selected_as_historical(tmp_path):
    path = tmp_path / "unrecognized.npz"
    np.savez(path, cloud_model="other", cloud_model_version=2)
    for historical in (True, False):
        with pytest.raises(ValueError, match="Unsupported cloud model"):
            rate_task.notebook_rate_provenance(path, tmp_path, historical=historical)


@pytest.mark.parametrize("model,version", [("legacy", 2), ("corrected", 5)])
def test_rate_cli_selects_rebuilt_inputs_even_in_historical_environment(monkeypatch, tmp_path, model, version):
    monkeypatch.setenv("GRID_ROOT", "chosen")
    monkeypatch.setenv("CLOUD_CAPTURE_HISTORICAL", "1")
    monkeypatch.setattr(sys, "argv", ["run_detection_rate_task.py", "--project-dir", str(tmp_path),
                                     "--total-tasks", "1", "--qc-rebuild-model", model, "--validate-kernels"])
    calls = []
    monkeypatch.setattr(rate_task, "validate_omega_kernel_grid",
                        lambda path, continuum_version: calls.append((path, continuum_version)))
    monkeypatch.setattr(rate_task, "validate_rebuilt_qc_table",
                        lambda path, name: calls.append((path, name)))
    monkeypatch.setattr(rate_task, "rebuilt_qc_provenance", lambda path: {})
    rate_task.main()
    assert calls == [
        (tmp_path / "data/output/responses_coulomb_v2", rate_task.REBUILT_CONTINUUM_VERSION),
        (tmp_path / f"chosen/download/qc_table_alpha_f_chi_{model}_v{version}.npz", model),
    ]


def test_corrected_table_path_cannot_bypass_physics_checks(monkeypatch, tmp_path):
    path = tmp_path / "corrected.npz"
    np.savez(path, cloud_model="corrected", cloud_model_version=5, manifest_json="{}")
    monkeypatch.setenv("CLOUD_CAPTURE_HISTORICAL", "1")
    monkeypatch.setattr(sys, "argv", ["run_detection_rate_task.py", "--qc-table", str(path),
                                     "--total-tasks", "1", "--validate-kernels"])
    with pytest.raises(ValueError, match="Auger v8 channel checksum"):
        rate_task.main()


def test_cli_defaults_select_production_cosmology_scan(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["run_detection_rate_task.py"])

    args = rate_task.parse_args()

    assert args.n_samples == 1_000_000
    assert args.n_batches == 20
    assert args.population_model == "rasskazov"
    assert args.invalid_cloud_state_policy == "gw_only"
    assert args.cloud_response_q_policy == "nearest"
    assert args.p0 == 0.5
    assert args.require_p_low is False
    assert args.probability_threshold == 0.1
    assert args.spin_distribution == "uniform"
    assert args.gaussian_spin_mean == 0.7
    assert args.gaussian_spin_sigma == 0.5
    assert args.bh_age_min_yr == 1e8
    assert args.bh_age_max_yr == 1e10
    assert args.detector == "aLIGO_O4"
    assert args.et_detector == "none"
    assert args.r_max_model == "power_law"
    assert args.r_infl_A == fast_rates.R_INFL_A_DEFAULT
    assert args.r_infl_B == fast_rates.R_INFL_B_DEFAULT
    assert args.bh_dists is None
    assert args.mtot_source_min == 8.0
    assert args.mtot_source_max == 250.0
    assert args.dl2_mtot_z_max == 400.0
    assert args.et_dl2_mtot_z_max == 5250.0
    assert args.task_stride == 0
    assert args.total_tasks is None


def test_rate_defaults_and_explicit_historical_overrides():
    defaults = dict(population_model="rasskazov", invalid_cloud_state_policy="gw_only",
                    cloud_response_q_policy="nearest")
    for function in (fast_rates.detection_rate_tot, fast_rates.detection_rate_Mtot_q):
        signature = inspect.signature(function)
        for name, value in defaults.items():
            assert signature.parameters[name].default == value
    bound = rate_task.bound_rate_parameters(dict(n=8, n_batches=2))
    for name, value in defaults.items():
        assert bound[name] == value
    overrides = dict(population_model="fixed", invalid_cloud_state_policy="error",
                     cloud_response_q_policy="error")
    bound = rate_task.bound_rate_parameters(dict(n=8, n_batches=2, **overrides))
    for name, value in overrides.items():
        assert bound[name] == value


def test_cli_accepts_gwtc5_and_tunable_gaussian(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_detection_rate_task.py",
            "--spin-distribution",
            "gaussian",
            "--gaussian-spin-mean",
            "0.65",
            "--gaussian-spin-sigma",
            "0.2",
        ],
    )
    args = rate_task.parse_args()
    assert args.spin_distribution == "gaussian"
    assert args.gaussian_spin_mean == 0.65
    assert args.gaussian_spin_sigma == 0.2

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_detection_rate_task.py", "--spin-distribution", "GWTC-5"],
    )
    assert rate_task.parse_args().spin_distribution == "GWTC-5"


def test_cli_accepts_mass_segregation_p0(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_detection_rate_task.py", "--p0", "0.3"],
    )
    assert rate_task.parse_args().p0 == 0.3


@pytest.mark.parametrize("xi", [0.0, 3.0, 7.5])
def test_rate_xi_cli_and_builder(monkeypatch, xi) -> None:
    monkeypatch.setattr(sys, "argv", ["run_detection_rate_task.py", "--xi", str(xi)])
    assert rate_task.parse_args().xi == xi
    parameters = rate_task.build_cosmological_rate_parameters(
        n_samples=20, n_batches=2,
        selection={"f_GeV": 1e18, "beta": 1.5, "m_bh_min": 5.0,
                   "m_bh_max": 100.0, "mu": 2e-13},
        d_l2_tab=object(), vdet_cosmo_tab=object(),
        cloud_tab=object(), cloud_qc_tab=object(), xi=xi,
    )
    assert parameters["xi"] == xi


def test_rate_xi_defaults_remain_three(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["run_detection_rate_task.py"])
    assert rate_task.parse_args().xi == 3.0
    for name, function in vars(fast_rates).items():
        if name.startswith("detection_rate") and callable(function):
            parameter = inspect.signature(function).parameters.get("xi")
            if parameter is not None:
                assert parameter.default == 3.0, name


@pytest.mark.parametrize("xi", ["-1", "nan", "inf"])
def test_rate_xi_rejects_invalid_before_computation(monkeypatch, tmp_path, xi) -> None:
    monkeypatch.setattr(sys, "argv", [
        "run_detection_rate_task.py", f"--xi={xi}",
        "--project-dir", str(tmp_path), "--prepare-inputs",
    ])
    with pytest.raises(ValueError, match="--xi must be finite and non-negative"):
        rate_task.main()


@pytest.mark.parametrize("stored,requested", [(3.0, 3.0), (3.0, 7.5), (None, 3.0)])
def test_rate_xi_resume_checks(stored, requested) -> None:
    parameters = {} if stored is None else {"xi": stored}
    mismatches = rate_task.existing_run_configuration_mismatches(
        {"parameters": parameters}, n_samples=20, n_batches=2,
        detector="aLIGO_O4", mtot_source_max=250, dl2_mtot_z_max=400,
        xi=requested,
    )
    assert ("xi" in mismatches) == (stored != requested)


def test_rate_xi_saved_and_packed(tmp_path) -> None:
    from detection_scan_summary import pack_detection_summary

    result = DetectionRateResult(*([0.0] * len(DetectionRateResult._fields)))
    estimate = DetectionRateEstimate(
        mean=result, batch_std=result, stderr=result,
        n_samples=20, n_batches=2, samples_per_batch=10,
    )
    runs = tmp_path / "runs"
    rate_task.save_rate_only_run(
        runs / "case", "case", estimate,
        rate_task.bound_rate_parameters({"n": 20, "n_batches": 2, "xi": 7.5}),
        overwrite=False,
    )
    loaded = rate_task.existing_rate_only_run(runs / "case")
    assert loaded.metadata["parameters"]["xi"] == 7.5
    summary = tmp_path / "summary.npz"
    pack_detection_summary(runs, summary, expected_count=1)
    with np.load(summary, allow_pickle=False) as archive:
        assert json.loads(archive["metadata_json"][0])["parameters"]["xi"] == 7.5


@pytest.fixture
def publish_rate_point(tmp_path):
    result = DetectionRateResult(*([0.0] * len(DetectionRateResult._fields)))
    estimate = DetectionRateEstimate(result, result, result, 20, 2, 10)
    run = tmp_path / "runs" / "case"

    def publish(xi=3., *, overwrite=False):
        parameters = rate_task.bound_rate_parameters({"n": 20, "n_batches": 2, "xi": xi})
        rate_task.save_rate_only_run(run, "case", estimate, parameters, overwrite=overwrite)

    return run, publish


@pytest.mark.parametrize("surviving_name", ["rates.npz", "metadata.json", "rates.npz.tmp", "metadata.json.tmp"])
def test_publish_recovers_interrupted_rate_point_and_preserves_files(publish_rate_point, surviving_name):
    from detection_scan_summary import pack_detection_summary

    run, publish = publish_rate_point
    run.mkdir(parents=True)
    (run / surviving_name).write_bytes(b"interrupted point data")
    assert rate_task.existing_rate_only_run(run) is None
    publish()
    assert rate_task.existing_rate_only_run(run).metadata["parameters"]["xi"] == 3.
    preserved, = run.parent.glob(f".rate_publication/previous/*/case/{surviving_name}")
    assert preserved.read_bytes() == b"interrupted point data"
    pack_detection_summary(run.parent, run.parent / "scan.npz", expected_count=1, require_joint_fields=True)


def test_failed_staged_write_does_not_publish_or_modify_existing_rate_point(publish_rate_point, monkeypatch):
    run, publish = publish_rate_point
    writer = rate_task._atomic_save_npz

    def interrupted_write(path, compressed, arrays):
        writer(path, compressed, arrays)
        raise OSError("interrupted staged write")

    with monkeypatch.context() as patch:
        patch.setattr(rate_task, "_atomic_save_npz", interrupted_write)
        with pytest.raises(OSError, match="interrupted staged write"):
            publish()
    assert not run.exists()
    publish()
    original = {path.name: path.read_bytes() for path in run.iterdir()}
    with monkeypatch.context() as patch:
        patch.setattr(rate_task, "_atomic_save_npz", interrupted_write)
        with pytest.raises(OSError, match="interrupted staged write"):
            publish(xi=7.5, overwrite=True)
    assert {path.name: path.read_bytes() for path in run.iterdir()} == original


def test_publish_protects_completed_and_unrelated_outputs(publish_rate_point):
    run, publish = publish_rate_point
    run.mkdir(parents=True)
    marker = run / "user-notes.txt"
    marker.write_text("existing work")
    with pytest.raises(FileExistsError, match="detection run already exists"):
        publish()
    assert marker.read_text() == "existing work"
    marker.unlink()
    publish()
    with pytest.raises(FileExistsError, match="detection run already exists"):
        publish(xi=7.5)
    assert rate_task.existing_rate_only_run(run).metadata["parameters"]["xi"] == 3.
    publish(xi=7.5, overwrite=True)
    assert rate_task.existing_rate_only_run(run).metadata["parameters"]["xi"] == 7.5
    preserved, = run.parent.glob(".rate_publication/previous/*/case")
    assert rate_task.existing_rate_only_run(preserved).metadata["parameters"]["xi"] == 3.


def test_publish_restores_existing_output_when_new_directory_cannot_be_installed(publish_rate_point, monkeypatch):
    run, publish = publish_rate_point
    publish()
    rename = Path.rename

    def interrupted_rename(src, destination):
        if src.name == "run" and src.parent.name.startswith("stage-"):
            raise OSError("could not install staged point")
        return rename(src, destination)

    monkeypatch.setattr(Path, "rename", interrupted_rename)
    with pytest.raises(OSError, match="could not install staged point"):
        publish(xi=7.5, overwrite=True)
    assert rate_task.existing_rate_only_run(run).metadata["parameters"]["xi"] == 3.


@pytest.mark.parametrize("column,match", [("mean", "Invalid mean rate outputs"),
                                         ("samples_per_batch", "Inconsistent rate sample and batch counts")])
def test_resume_rejects_changed_rate_data_with_unchanged_metadata(publish_rate_point, column, match):
    run, publish = publish_rate_point
    publish()
    rates = run / "rates.npz"
    with np.load(rates, allow_pickle=False) as saved:
        arrays = dict(saved)
    arrays[column].flat[0] = -1
    np.savez(rates, **arrays)
    with pytest.raises(ValueError, match=match):
        rate_task.existing_rate_only_run(run)


@pytest.mark.parametrize("xi,tag", [("3", "xi3"), ("7.5", "xi7p5")])
def test_rate_xi_shell_dry_runs(tmp_path, xi, tag) -> None:
    project = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    env = {
        "PATH": os.environ["PATH"], "PROJECT": str(tmp_path),
        "PYTHON": sys.executable, "XI": xi, "SUBMIT_DRY_RUN": "1", "QC_REBUILD_MODEL": "legacy",
    }
    submit = subprocess.run(
        ["bash", str(project / "submit_detection_rate_scan.sh")], env=env,
        capture_output=True, text=True, check=True,
    )
    assert f"_{tag}_" in submit.stdout
    assert f"variance_correction_xi={xi}" in submit.stdout
    worker = subprocess.run(
        ["bash", str(project / "launch_detection_rates.slurm")],
        env={**env, "DRY_RUN": "1", "TASK_ID": "0"},
        capture_output=True, text=True, check=True,
    )
    assert f"--xi {xi}" in worker.stdout
    assert f"_{tag}_" in worker.stdout


def test_historical_qc_table_shell_default(tmp_path):
    table_name, tag = "qc_table_alpha_f_chi.npz", "qclegacy"
    project = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    qc_table = tmp_path / "data/input/cloud" / table_name
    env = {
        "PATH": os.environ["PATH"],
        "PROJECT": str(tmp_path),
        "PYTHON": sys.executable,
        "SUBMIT_DRY_RUN": "1", "CLOUD_CAPTURE_HISTORICAL": "1",
    }

    submit = subprocess.run(
        ["bash", str(project / "submit_detection_rate_scan.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"qc_table={qc_table}" in submit.stdout
    assert f"_{tag}_" in submit.stdout

    worker = subprocess.run(
        ["bash", str(project / "launch_detection_rates.slurm")],
        env={**env, "DRY_RUN": "1", "TASK_ID": "0"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"--qc-table {qc_table}" in worker.stdout
    assert f"_{tag}_" in worker.stdout

    pack = subprocess.run(
        ["bash", str(project / "pack_detection_scan_summary.slurm")],
        env={**env, "DRY_RUN": "1"}, capture_output=True, text=True, check=True,
    )
    assert f"_{tag}_" in pack.stdout


@pytest.mark.parametrize("grid_root", [None, "custom_grid"])
@pytest.mark.parametrize("model,version,tag", [("legacy", 2, "qcl2cv2"), ("corrected", 5, "qca5cv2")])
def test_rebuilt_rate_launchers_preview_selected_paths(tmp_path, model, version, tag, grid_root):
    cluster = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    (tmp_path / "cluster").symlink_to(cluster, target_is_directory=True)
    expected_table = tmp_path / (grid_root or "data/output/qc_rebuild_v5_15gyr") / "download" / f"qc_table_alpha_f_chi_{model}_v{version}.npz"
    expected_responses = tmp_path / "data/output/responses_coulomb_v2"
    env = {
        "PATH": os.environ["PATH"], "PROJECT": str(tmp_path),
        "PYTHON": sys.executable, "SUBMIT_DRY_RUN": "1",
        "QC_REBUILD_MODEL": model,
        "QC_TABLE": str(tmp_path / "archived_qc.npz"),
        "RESULTS_DIR": str(tmp_path / "archived_responses"),
    }
    if grid_root is not None:
        env["GRID_ROOT"] = grid_root
    for argv in (["submit_detection_rate_scan.sh"], ["launch_suite.sh", "legacy_p01", "spin_gaussian"]):
        result = subprocess.run(
            ["bash", str(cluster / argv[0]), *argv[1:]], env=env,
            capture_output=True, text=True, check=True,
        )
        assert result.stdout.count(f"qc_table={expected_table}") == (len(argv[1:]) or 1)
        assert f"angular_kernels={expected_responses}" in result.stdout
        assert f"qc_rebuild_model={model}" in result.stdout
        summary_names = [Path(line.strip().removeprefix("summary_file=")).name
                         for line in result.stdout.splitlines() if "summary_file=" in line]
        assert all(f"_{tag}_" in name and len(os.fsencode(name)) <= 255 for name in summary_names)
        assert "archived_" not in result.stdout
    worker = subprocess.run(
        ["bash", str(cluster / "launch_detection_rates.slurm")], capture_output=True, text=True, check=True,
        env={**env, "DRY_RUN": "1", "TASK_ID": "0"},
    )
    assert f"--qc-rebuild-model {model}" in worker.stdout
    assert f"--qc-table {expected_table}" in worker.stdout
    assert f"--results-dir {expected_responses}" in worker.stdout
    assert "archived_" not in worker.stdout


def test_rebuilt_submit_rejects_long_output_names(tmp_path):
    cluster = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    result = subprocess.run(
        ["bash", str(cluster / "submit_detection_rate_scan.sh")], capture_output=True, text=True,
        env={"PATH": os.environ["PATH"], "PROJECT": str(tmp_path), "PYTHON": sys.executable,
             "SUBMIT_DRY_RUN": "1", "QC_REBUILD_MODEL": "legacy", "RUN_SUFFIX": "x" * 255},
    )
    assert result.returncode == 2
    assert "output names exceed 255 bytes" in result.stderr


@pytest.mark.parametrize("model", ["legacy", "corrected"])
def test_rebuilt_preflight_and_continuation_preserve_inputs(tmp_path, model):
    cluster = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    python_stub = tmp_path / "python-preflight"
    python_stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$PREFLIGHT_LOG"\n')
    sbatch_stub = tmp_path / "sbatch"
    sbatch_stub.write_text(
        '#!/bin/bash\nprintf "%s|%s|%s|%s|%s\\n" "$QC_REBUILD_MODEL" "$GRID_ROOT" '
        '"${PREPARE_INPUTS:-unset}" "${DRY_RUN:-unset}" "$*" >> "$SBATCH_LOG"\necho 243\n'
    )
    for stub in (python_stub, sbatch_stub):
        stub.chmod(0o755)
    preflight_log, sbatch_log = tmp_path / "preflight.log", tmp_path / "sbatch.log"
    root = tmp_path / "qc"
    subprocess.run(
        ["bash", str(cluster / "submit_detection_rate_scan.sh")], capture_output=True, text=True, check=True,
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}", "PROJECT": str(tmp_path),
             "PYTHON": str(python_stub), "QC_REBUILD_MODEL": model, "GRID_ROOT": str(root),
             "PREFLIGHT_LOG": str(preflight_log), "SBATCH_LOG": str(sbatch_log),
             "WORKERS_PER_ARRAY": "1", "ARRAY_COUNT": "1", "TOTAL_TASKS": "1",
             "SUITE_NEXT_CASES": "spin_gaussian", "PREPARE_INPUTS": "1", "DRY_RUN": "1"},
    )
    args = preflight_log.read_text().splitlines()
    assert args[args.index("--qc-rebuild-model") + 1] == model
    assert args[args.index("--qc-table") + 1] == str(root / "download" / rate_task.rebuilt_qc_filename(model))
    assert args[args.index("--results-dir") + 1] == str(tmp_path / "data/output/responses_coulomb_v2")
    recorded_calls = sbatch_log.read_text().splitlines()
    assert len(recorded_calls) == 4
    assert all(line.startswith(f"{model}|{root}|unset|unset|") for line in recorded_calls)
    assert recorded_calls[-1].endswith("launch_suite.sh spin_gaussian")


@pytest.mark.parametrize("override_B", [None, "1.4"])
def test_rinfl_shell_defaults_match_fast_rates_and_allow_overrides(tmp_path, override_B):
    project = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    env = {
        "PATH": os.environ["PATH"], "PROJECT": str(tmp_path),
        "PYTHON": sys.executable, "SUBMIT_DRY_RUN": "1", "QC_REBUILD_MODEL": "legacy",
    }
    if override_B is not None:
        env["R_INFL_B"] = override_B
    expected_A = fast_rates.R_INFL_A_DEFAULT
    expected_B = fast_rates.R_INFL_B_DEFAULT if override_B is None else float(override_B)
    tag = f"rinfA{expected_A:g}B{expected_B:g}".replace(".", "p")
    submit = subprocess.run(
        ["bash", str(project / "submit_detection_rate_scan.sh")], env=env,
        capture_output=True, text=True, check=True,
    )
    assert f"r_infl_A={expected_A:g} r_infl_B={expected_B:g}" in submit.stdout
    assert tag in submit.stdout
    worker = subprocess.run(
        ["bash", str(project / "launch_detection_rates.slurm")],
        env={**env, "DRY_RUN": "1", "TASK_ID": "0"},
        capture_output=True, text=True, check=True,
    )
    assert f"--r-infl-A {expected_A:g}" in worker.stdout
    assert f"--r-infl-B {expected_B:g}" in worker.stdout
    if override_B is None:
        assert tag in worker.stdout
        # The standalone pack-job fallback must name the same default run.
        pack_source = (project / "pack_detection_scan_summary.slurm").read_text()
        assert pack_source.count(tag) == 2


@pytest.mark.parametrize("spec", [
    None,
    "5:100:0.5",
    "5:100:0.5;5:100:1;5:100:1.5",
    "5:80:1;5:100:1",
    "5:100:0.5;5:100:0.75;5:100:1;5:100:1.1;5:100:1.2;5:100:1.5;5:100:1.75;5:100:2",
])
def test_submission_counts_selected_cases(tmp_path, spec):
    project = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    env = {
        "PATH": os.environ["PATH"], "PROJECT": str(tmp_path),
        "PYTHON": sys.executable, "SUBMIT_DRY_RUN": "1", "QC_REBUILD_MODEL": "legacy",
    }
    if spec is not None:
        env["BH_DISTS"] = spec
    n_cases = len(rate_task.parse_bh_dists(spec))
    total = n_cases * len(rate_task.f_scan_grid()) * len(rate_task.mu_scan_grid())
    run = subprocess.run(
        ["bash", str(project / "submit_detection_rate_scan.sh")], env=env,
        capture_output=True, text=True, check=True,
    )
    assert f"Submitting {total} rate points:" in run.stdout
    assert f"cases={n_cases} grid_per_case=64x64 grid_total_tasks={total} expected_count={total}" in run.stdout
    assert "n_samples=1000000" in run.stdout


@pytest.mark.parametrize("total", ["0", "-1", "abc", "28672"])
def test_submission_rejects_invalid_or_stale_task_total(tmp_path, total):
    project = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    run = subprocess.run(
        ["bash", str(project / "submit_detection_rate_scan.sh")],
        env={"PATH": os.environ["PATH"], "PROJECT": str(tmp_path),
             "PYTHON": sys.executable, "SUBMIT_DRY_RUN": "1", "QC_REBUILD_MODEL": "legacy",
             "BH_DISTS": "5:100:1", "TOTAL_TASKS": total},
        capture_output=True, text=True,
    )
    assert run.returncode == 2
    assert "ERROR: TOTAL_TASKS" in run.stderr


@pytest.mark.parametrize("spec,error", [
    ("5:100:1;5.0:100.00:1e0", "Duplicate BH population case"),
    ("5:100:1;5:100:1.00000000001", "Duplicate rate task output ID"),
    ("nan:100:1", "BH population values must be positive"),
])
def test_submission_rejects_task_identity_collisions_in_preflight(tmp_path, spec, error):
    project = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    result = subprocess.run(
        ["bash", str(project / "submit_detection_rate_scan.sh")],
        env={**os.environ, "PROJECT": str(tmp_path), "PYTHON": sys.executable,
             "SUBMIT_DRY_RUN": "1", "QC_REBUILD_MODEL": "legacy", "BH_DISTS": spec},
        capture_output=True, text=True,
    )
    assert result.returncode and error in result.stderr


def test_custom_minima_change_the_rate_scan_paths(tmp_path):
    project = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    result = subprocess.run(
        ["bash", str(project / "submit_detection_rate_scan.sh")],
        env={**os.environ, "PROJECT": str(tmp_path), "PYTHON": sys.executable,
             "SUBMIT_DRY_RUN": "1", "QC_REBUILD_MODEL": "legacy", "BH_DISTS": "20:100:1", "MTOT_SOURCE_MIN": "15"},
        capture_output=True, text=True, check=True,
    )
    paths = [line for line in result.stdout.splitlines()
             if line.strip().startswith(("output_dir=", "summary_file="))]
    assert len(paths) == 2
    assert all("_Mmin20_Msrcmin15" in line for line in paths)


@pytest.mark.parametrize("total_override", [None, "2"])
def test_submission_exports_matching_worker_and_pack_counts(tmp_path, total_override):
    project = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    # Record local fake submissions: never contact Slurm or compute rates.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "submissions.jsonl"
    sbatch = bin_dir / "sbatch"
    sbatch.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "log = Path(os.environ['SUBMISSION_LOG'])\n"
        "with log.open('a') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "print(1000 + len(log.read_text().splitlines()))\n"
    )
    sbatch.chmod(0o755)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/run_detection_rate_task.py").write_text("# Stub kernel validation.\n")
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}", "PROJECT": str(tmp_path),
        "PYTHON": sys.executable, "SUBMISSION_LOG": str(log), "CLOUD_CAPTURE_HISTORICAL": "1",
        "BH_DISTS": "5:100:0.5;5:100:1;5:100:1.5",
    }
    if total_override is not None:
        env["TOTAL_TASKS"] = total_override
    total = 12288 if total_override is None else int(total_override)
    subprocess.run(
        ["bash", str(project / "submit_detection_rate_scan.sh")], env=env,
        capture_output=True, text=True, check=True,
    )
    submissions = [json.loads(line) for line in log.read_text().splitlines()]
    workers = submissions[1:-1]
    assert len(workers) == (4 if total_override is None else 1)
    for args in submissions[:-1]:
        exported = next(arg for arg in args if arg.startswith("--export="))
        assert f"TOTAL_TASKS={total}," in exported
    if total_override is not None:
        assert "--array=0-1%16" in workers[0]
    pack_export = next(arg for arg in submissions[-1] if arg.startswith("--export="))
    assert pack_export.endswith(f",EXPECTED_COUNT={total}")
    assert "beta0p5-1-1p5_" in pack_export
    plan = next(item for item in pack_export.split(",") if item.startswith("SCAN_PLAN="))
    for args in submissions[:-1]:
        assert plan + "," in next(arg for arg in args if arg.startswith("--export="))


def test_pack_job_uses_the_expected_scan_grid_file(tmp_path):
    project = Path(rate_task.__file__).resolve().parents[1] / "cluster"
    plan = tmp_path / "plan.json"
    result = subprocess.run(
        ["bash", str(project / "pack_detection_scan_summary.slurm")],
        env={**os.environ, "PROJECT": str(tmp_path), "PYTHON": sys.executable,
             "DRY_RUN": "1", "QC_REBUILD_MODEL": "legacy", "SCAN_PLAN": str(plan)},
        capture_output=True, text=True, check=True,
    )
    assert f"--expected-grid-file {plan}" in result.stdout


def test_cli_accepts_log_uniform_bh_age_bounds(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_detection_rate_task.py",
            "--bh-age-min-yr",
            "1e7",
            "--bh-age-max-yr",
            "5e9",
        ],
    )
    args = rate_task.parse_args()
    assert args.bh_age_min_yr == 1e7
    assert args.bh_age_max_yr == 5e9


def test_strided_workers_cover_full_grid_once() -> None:
    total_tasks = 69_632
    stride = 7_000

    covered = [
        task_id
        for start in range(stride)
        for task_id in rate_task.strided_task_ids(start, stride, total_tasks)
    ]

    assert len(covered) == total_tasks
    assert sorted(covered) == list(range(total_tasks))


def test_default_bh_population_grid() -> None:
    assert rate_task.DEFAULT_BH_DISTS == (
        (5.0, 100.0, 0.50),
        (5.0, 100.0, 1.00),
        (5.0, 100.0, 1.50),
    )


def test_parse_custom_bh_population_grid() -> None:
    expected = (
        (5.0, 100.0, 0.5),
        (5.0, 100.0, 0.75),
        (5.0, 100.0, 1.01),
        (5.0, 100.0, 1.1),
    )
    assert rate_task.parse_bh_dists("5:100:0.5,5:100:0.75,5:100:1.01,5:100:1.1") == expected
    assert rate_task.parse_bh_dists("5:100:0.5;5:100:0.75;5:100:1.01;5:100:1.1") == expected
    assert rate_task.parse_bh_dists(
        "5:100:0.5;5:100:0.75;5:100:1.01;5:100:1.1;"
        "5:100:1.2;5:100:1.5;5:100:1.75;5:100:2"
    ) == expected + (
        (5.0, 100.0, 1.2),
        (5.0, 100.0, 1.5),
        (5.0, 100.0, 1.75),
        (5.0, 100.0, 2.0),
    )


def test_omega_kernel_validation_accepts_selected_grid_and_ignores_q2(
    monkeypatch, tmp_path
) -> None:
    paths_by_state = {}
    tables_by_path = {}
    for state in ((2, 1, 1), (3, 2, 2)):
        paths = []
        for q in (*rate_task.REQUIRED_OMEGA_KERNEL_Q, 2.0):
            path = tmp_path / f"{state}_{q}.npz"
            paths.append(path)
            tables_by_path[path] = SimpleNamespace(
                state=state,
                q=q,
                alpha_ref=0.05 if state == (2, 1, 1) else 0.1,
                qc_ref=0.01,
                trusted_yp_min=0.1,
                trusted_yp_max=30.0 if state == (2, 1, 1) else 50.0,
                inclinations=np.linspace(0.0, np.pi, 9),
                pericenters=rate_task.REQUIRED_OMEGA_GRID.copy(),
                pericenter_evaluated_mask=np.ones((9, 8), dtype=bool),
                yp=np.geomspace(1e-3, 1e4, 10),
                K=np.zeros((9, 8, 10)),
                P_kernel=np.zeros((9, 8, 10)),
                metadata={"high_probability_mask_baked_in": False},
            )
        paths_by_state[state] = paths

    monkeypatch.setattr(
        rate_task,
        "discover_enhancement_tables",
        lambda directory, state: paths_by_state[state],
    )
    monkeypatch.setattr(
        rate_task,
        "load_enhancement_table",
        lambda path: tables_by_path[path],
    )

    with pytest.raises(ValueError, match="Expected eight response tables"):
        rate_task.validate_omega_kernel_grid(tmp_path)
    fingerprint = rate_task.validate_omega_kernel_grid(tmp_path, continuum_version=None)
    assert len(fingerprint) == 64
    continuum = rate_task.REBUILT_CONTINUUM_VERSION
    with pytest.raises(ValueError, match="Expected eight response tables"):
        rate_task.validate_omega_kernel_grid(tmp_path, continuum_version=continuum)
    for paths in paths_by_state.values():
        paths.pop()
        for path in paths:
            tables_by_path[path].metadata["continuum_version"] = continuum
    assert rate_task.validate_omega_kernel_grid(tmp_path, continuum_version=continuum) == fingerprint
    for state in paths_by_state:
        table = tables_by_path[paths_by_state[state][0]]
        table.metadata.pop("continuum_version")
        with pytest.raises(ValueError, match=f"continuum_version={continuum}"):
            rate_task.validate_omega_kernel_grid(tmp_path, continuum_version=continuum)
        table.metadata["continuum_version"] = continuum


@pytest.mark.parametrize("max_age", [15.e9, 100.e9])
@pytest.mark.parametrize("model,version", [("legacy", 2), ("corrected", 5)])
def test_rebuilt_qc_preflight_checks_published_grid(tmp_path, model, version, max_age, monkeypatch):
    from cloud_evolution import DEFAULT_CORRECTED_PHYSICS
    from cloud_grid import prepare

    import cloud_grid
    # Exercise real NPZ headers and cutoffs on a reduced Cartesian product.
    axes = tuple(a[[0, -1]] for a in cloud_grid.production_axes(model))
    monkeypatch.setattr(cloud_grid, "production_axes", lambda model, alpha_max=.2: axes)
    grid = prepare(tmp_path / "grid", model=model, t_range_yr=(.01, max_age))
    assert grid["cloud_model_version"] == version
    if model == "corrected":
        grid["auger_channels_sha256"] = rate_task.REBUILT_AUGER_CHANNELS_SHA256
        assert grid["physics"] == DEFAULT_CORRECTED_PHYSICS
    else:
        assert "physics" not in grid
    path = tmp_path / "cloud.npz"
    coordinates = np.stack(
        np.meshgrid(*(grid["axes"][name] for name in ("alpha", "f_GeV", "chi")), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    payload = {
        "cloud_model": model, "cloud_model_version": grid["cloud_model_version"],
        "eps_convention": grid["eps_convention"], "manifest_json": json.dumps(grid),
        "incomplete": False, "valid_cases": np.ones(len(coordinates), dtype=bool),
        "case_tau_max": np.repeat(cloud_grid.notebook_time_axis(axes[0], t_range_yr=(.01,max_age))[1], 4),
        "t_range_yr": np.array([.01,max_age]),
        "Mbh_initial_reference": 5., "result_columns": grid["result_columns"],
        "parameter_table": coordinates, "mu_times": grid["mu_times"],
        "results": np.zeros((len(coordinates),len(grid["mu_times"]),4)),
        "extra": np.empty((0,5)), "extra_offsets": np.zeros(len(coordinates)+1, dtype=int),
        "shard_sha256": ["e"*64]*grid["shards"],
    }

    def write(**overrides):
        np.savez(path, **(payload | overrides))
        digest = rate_task.file_sha256(path)
        path.with_suffix(".npz.sha256").write_text(f"{digest}  {path.name}\n")
        return digest

    digest = write()
    assert rate_task.validate_rebuilt_qc_table(path, model) == digest
    provenance = rate_task.rebuilt_qc_provenance(path)
    assert provenance["cloud_qc_model"] == model
    assert provenance["cloud_qc_model_version"] == version
    assert provenance["kernel_continuum_version"] == rate_task.REBUILT_CONTINUUM_VERSION
    np.savez(path, **(payload | {"results": np.ones(1)}))
    with pytest.raises(ValueError, match="checksum mismatch"):
        rate_task.validate_rebuilt_qc_table(path, model)
    for damage, message in (({"results": np.empty(0)}, "results tensor"),
                            ({"extra": np.ones((2, 5))}, "extra tensor"),
                            ({"extra_offsets": np.zeros(3)}, "offsets"),
                            ({"case_tau_max": np.ones(len(coordinates))}, "production trajectories")):
        write(**damage)
        with pytest.raises(ValueError, match=message):
            rate_task.validate_rebuilt_qc_table(path, model)
    write(incomplete=True)
    with pytest.raises(ValueError, match="not a complete rebuilt"):
        rate_task.validate_rebuilt_qc_table(path, model)
    write(cloud_model_version=version - 1)
    with pytest.raises(ValueError, match=f"not a complete rebuilt {model} v{version}"):
        rate_task.validate_rebuilt_qc_table(path, model)
    with pytest.raises(ValueError, match=f"Select a rebuilt {model} v{version}"):
        rate_task.rebuilt_qc_provenance(path)
    write(manifest_json=json.dumps(grid | {"engine_version": version - 1}))
    with pytest.raises(ValueError, match="missing verified production trajectories"):
        rate_task.validate_rebuilt_qc_table(path, model)
    write(t_range_yr=np.array([.01, 99.e9]))
    with pytest.raises(ValueError, match="production age range"):
        rate_task.validate_rebuilt_qc_table(path, model)
    pilot = prepare(tmp_path / "pilot", model=model, alpha=[.05, .1], t_range_yr=(.01, max_age))
    write(manifest_json=json.dumps(pilot))
    with pytest.raises(ValueError, match="production alpha grid"):
        rate_task.validate_rebuilt_qc_table(path, model)
    write(parameter_table=np.roll(coordinates, 1, axis=0))
    with pytest.raises(ValueError, match="incorrect production coordinate rows"):
        rate_task.validate_rebuilt_qc_table(path, model)
    if model == "corrected":
        assert provenance["cloud_qc_physics"] == DEFAULT_CORRECTED_PHYSICS
        write(manifest_json=json.dumps(grid | {"auger_channels_sha256": "wrong"}))
        with pytest.raises(ValueError, match="Auger v8 channel checksum"):
            rate_task.validate_rebuilt_qc_table(path, model)
        for physics in (None, DEFAULT_CORRECTED_PHYSICS | {"gw_model": "mass_quadrupole"}):
            write(manifest_json=json.dumps(grid | {"physics": physics}))
            with pytest.raises(ValueError, match="corrected v5 production physics"):
                rate_task.validate_rebuilt_qc_table(path, model)
            with pytest.raises(ValueError, match="corrected v5 production physics"):
                rate_task.rebuilt_qc_provenance(path)
    else:
        assert "cloud_qc_physics" not in provenance
    np.savez(path, eps_convention=grid["eps_convention"])
    with pytest.raises(ValueError, match="not a complete rebuilt"):
        rate_task.validate_rebuilt_qc_table(path, model)
    assert rate_task.rebuilt_qc_provenance(path) == {}


def test_build_parameters_requires_vdet_cosmology() -> None:
    d_l2_tab = object()
    vdet_cosmo_tab = object()
    cloud_tab = object()
    cloud_qc_tab = object()
    selection = {
        "f_GeV": 1e18,
        "beta": 1.5,
        "m_bh_min": 5.0,
        "m_bh_max": 100.0,
        "mu": 2e-13,
    }

    parameters = rate_task.build_cosmological_rate_parameters(
        n_samples=1_000_000,
        n_batches=20,
        selection=selection,
        d_l2_tab=d_l2_tab,
        vdet_cosmo_tab=vdet_cosmo_tab,
        cloud_tab=cloud_tab,
        cloud_qc_tab=cloud_qc_tab,
    )

    assert parameters["n"] == 1_000_000
    assert parameters["n_batches"] == 20
    assert parameters["detection_volume"] is True
    assert parameters["cosmological_volume"] is True
    assert parameters["cloud"] is True
    assert parameters["dL2_tab_data"] is d_l2_tab
    assert parameters["Vdet_cosmo_tab_data"] is vdet_cosmo_tab
    # Legacy programmatic calls without explicit ET tables remain valid and
    # mirror the primary detector payload.
    assert parameters["dL2_tab_data_et"] is d_l2_tab
    assert parameters["Vdet_cosmo_tab_data_et"] is vdet_cosmo_tab
    assert parameters["cloud_tab_data"] is cloud_tab
    assert parameters["cloud_qc_tab_data"] is cloud_qc_tab
    assert parameters["r_max_model"] == "power_law"
    assert parameters["r_infl_A"] == fast_rates.R_INFL_A_DEFAULT
    assert parameters["r_infl_B"] == fast_rates.R_INFL_B_DEFAULT
    assert parameters["p0"] == 0.5
    assert parameters["require_p_low"] is False
    assert parameters["probability_threshold"] == 0.1
    assert parameters["spin_distribution"] == "uniform"
    assert parameters["gaussian_spin_mean"] == 0.7
    assert parameters["gaussian_spin_sigma"] == 0.5
    assert parameters["BH_age_distribution"] == rate_task.BH_AGE_LOG_UNIFORM
    assert parameters["BH_age_min_yr"] == 1e8
    assert parameters["BH_age_max_yr"] == 1e10


def test_build_parameters_propagates_log_uniform_bh_age_bounds() -> None:
    marker = object()
    selection = {
        "f_GeV": 1e18,
        "beta": 1.5,
        "m_bh_min": 5.0,
        "m_bh_max": 100.0,
        "mu": 2e-13,
    }
    parameters = rate_task.build_cosmological_rate_parameters(
        n_samples=20,
        n_batches=2,
        selection=selection,
        d_l2_tab=marker,
        vdet_cosmo_tab=marker,
        cloud_tab=marker,
        cloud_qc_tab=marker,
        bh_age_min_yr=1e7,
        bh_age_max_yr=5e9,
    )
    assert parameters["BH_age_distribution"] == rate_task.BH_AGE_LOG_UNIFORM
    assert parameters["BH_age_min_yr"] == 1e7
    assert parameters["BH_age_max_yr"] == 5e9


def test_build_parameters_propagates_gaussian_tuning() -> None:
    marker = object()
    selection = {
        "f_GeV": 1e18,
        "beta": 1.5,
        "m_bh_min": 5.0,
        "m_bh_max": 100.0,
        "mu": 2e-13,
    }
    parameters = rate_task.build_cosmological_rate_parameters(
        n_samples=20,
        n_batches=2,
        selection=selection,
        d_l2_tab=marker,
        vdet_cosmo_tab=marker,
        cloud_tab=marker,
        cloud_qc_tab=marker,
        spin_distribution="gaussian",
        gaussian_spin_mean=0.65,
        gaussian_spin_sigma=0.2,
    )
    assert parameters["spin_distribution"] == "gaussian"
    assert parameters["gaussian_spin_mean"] == 0.65
    assert parameters["gaussian_spin_sigma"] == 0.2


def test_build_parameters_propagates_mass_segregation_p0() -> None:
    marker = object()
    selection = {
        "f_GeV": 1e18,
        "beta": 1.5,
        "m_bh_min": 5.0,
        "m_bh_max": 100.0,
        "mu": 2e-13,
    }
    parameters = rate_task.build_cosmological_rate_parameters(
        n_samples=20,
        n_batches=2,
        selection=selection,
        d_l2_tab=marker,
        vdet_cosmo_tab=marker,
        cloud_tab=marker,
        cloud_qc_tab=marker,
        p0=0.3,
    )
    assert parameters["p0"] == 0.3


def test_et_table_validation_requires_full_redshifted_mass_range() -> None:
    rho = np.array([8.0, 1.0e4])
    source_mass = np.array([8.0, 250.0])
    q_grid = np.array([1.0e-3, 1.0])
    shape = (2, 2, 2)
    vdet = (
        source_mass,
        q_grid,
        rho,
        np.ones(shape),
        np.ones(shape),
    )
    old_et_d_l2 = (
        np.array([10.0, 200.0]),
        rho,
        np.ones((2, 2)),
    )

    with pytest.raises(ValueError, match="ET_D.*redshifted mass"):
        rate_task.validate_detector_table_ranges(
            old_et_d_l2,
            vdet,
            detector="ET_D",
            mtot_source_min=8.0,
            mtot_source_max=250.0,
            mtot_redshifted_max=5250.0,
        )


def test_negative_rate_estimate_is_rejected_before_save() -> None:
    zero_result = DetectionRateResult(*([0.0] * len(DetectionRateResult._fields)))
    negative_result = zero_result._replace(rate=-1.0)
    estimate = DetectionRateEstimate(
        mean=negative_result,
        batch_std=zero_result,
        stderr=zero_result,
        n_samples=1_000_000,
        n_batches=20,
        samples_per_batch=50_000,
    )

    with pytest.raises(ValueError, match="Invalid mean rate outputs"):
        rate_task.validate_nonnegative_rate_estimate(estimate)


def test_existing_run_configuration_rejects_non_cosmological_resume() -> None:
    metadata = {
        "parameters": {
            "n": 100_000,
            "n_batches": 20,
            "detection_volume": True,
            "cosmological_volume": False,
            "cloud": True,
            "dL2_tab_data": {"provided": True},
        },
        "detector_configuration": {"detector": "aLIGO_O4"},
    }

    mismatches = rate_task.existing_run_configuration_mismatches(
        metadata,
        n_samples=1_000_000,
        n_batches=20,
        detector="aLIGO_O4",
        mtot_source_max=250.0,
        dl2_mtot_z_max=400.0,
    )

    assert "n" in mismatches
    assert "cosmological_volume" in mismatches
    assert "Vdet_cosmo_tab_data" in mismatches
    assert "Mtot_source_max_Msun" in mismatches
    assert "Mtot_redshifted_max_Msun" in mismatches


def test_existing_run_configuration_checks_kernel_fingerprint() -> None:
    metadata = {
        "parameters": {
            "n": 1_000_000,
            "n_batches": 20,
            "detection_volume": True,
            "cosmological_volume": True,
            "cloud": True,
            "dL2_tab_data": {"provided": True},
            "Vdet_cosmo_tab_data": {"provided": True},
            "r_max_model": "power_law",
            "r_infl_A": 0.75,
            "r_infl_B": 1.40,
        },
        "detector_configuration": {
            "detector": "aLIGO_O4",
            "Mtot_source_max_Msun": 250.0,
            "Mtot_redshifted_max_Msun": 400.0,
            "kernel_fingerprint_sha256": "old-kernels",
        },
    }

    mismatches = rate_task.existing_run_configuration_mismatches(
        metadata,
        n_samples=1_000_000,
        n_batches=20,
        detector="aLIGO_O4",
        mtot_source_max=250.0,
        dl2_mtot_z_max=400.0,
        kernel_fingerprint="new-kernels",
    )

    assert "kernel_fingerprint_sha256" in mismatches


@pytest.mark.parametrize(("secondary", "requires_new_fallback"), [
    ("none", False), ("aLIGO_O4", False), ("ET_D", True),
])
def test_dual_detector_resume_requires_specific_fallback_version(secondary, requires_new_fallback):
    detector_configuration = {"detector": "aLIGO_O4", "et_detector": secondary}
    configuration = dict(n_samples=8, n_batches=2, detector="aLIGO_O4",
                         mtot_source_max=250., dl2_mtot_z_max=400., et_detector=secondary)
    metadata = {"detector_configuration": detector_configuration}
    mismatches = rate_task.existing_run_configuration_mismatches(metadata, **configuration)
    assert ("detector_fallback_version" in mismatches) == requires_new_fallback
    detector_configuration["detector_fallback_version"] = rate_task.DETECTOR_FALLBACK_VERSION
    assert "detector_fallback_version" not in rate_task.existing_run_configuration_mismatches(
        metadata, **configuration,
    )


def test_existing_run_configuration_checks_gaussian_tuning() -> None:
    metadata = {
        "source_schema_version": rate_task.DETECTION_RUN_SCHEMA_VERSION,
        "rate_fields": list(DetectionRateResult._fields),
        "parameters": {
            "n": 1_000_000,
            "n_batches": 20,
            "detection_volume": True,
            "cosmological_volume": True,
            "cloud": True,
            "spin_distribution": "gaussian",
            "gaussian_spin_mean": 0.7,
            "gaussian_spin_sigma": 0.5,
            "require_p_low": False,
            "probability_threshold": 0.1,
            "r_max_model": "power_law",
            "r_infl_A": 0.75,
            "r_infl_B": 1.40,
            "dL2_tab_data": {"provided": True},
            "Vdet_cosmo_tab_data": {"provided": True},
        },
        "detector_configuration": {
            "detector": "aLIGO_O4",
            "Mtot_source_max_Msun": 250.0,
            "Mtot_redshifted_max_Msun": 400.0,
        },
    }
    mismatches = rate_task.existing_run_configuration_mismatches(
        metadata,
        n_samples=1_000_000,
        n_batches=20,
        detector="aLIGO_O4",
        mtot_source_max=250.0,
        dl2_mtot_z_max=400.0,
        spin_distribution="gaussian",
        gaussian_spin_mean=0.65,
        gaussian_spin_sigma=0.2,
    )
    assert "gaussian_spin_mean" in mismatches
    assert "gaussian_spin_sigma" in mismatches


def test_existing_run_configuration_checks_mass_segregation_p0() -> None:
    parameters = rate_task.bound_rate_parameters(
        {
            "n": 1_000_000,
            "n_batches": 20,
            "detection_volume": True,
            "cosmological_volume": True,
            "cloud": True,
            "dL2_tab_data": (object(),),
            "Vdet_cosmo_tab_data": (object(),),
            "p0": 0.5,
        }
    )
    metadata = {
        "source_schema_version": rate_task.DETECTION_RUN_SCHEMA_VERSION,
        "rate_fields": list(DetectionRateResult._fields),
        "parameters": parameters,
        "detector_configuration": {
            "detector": "aLIGO_O4",
            "Mtot_source_max_Msun": 250.0,
            "Mtot_redshifted_max_Msun": 400.0,
        },
    }

    mismatches = rate_task.existing_run_configuration_mismatches(
        metadata,
        n_samples=1_000_000,
        n_batches=20,
        detector="aLIGO_O4",
        mtot_source_max=250.0,
        dl2_mtot_z_max=400.0,
        p0=0.3,
    )

    assert "p0" in mismatches


def test_existing_run_configuration_checks_bh_age_bounds() -> None:
    parameters = rate_task.bound_rate_parameters(
        {
            "n": 1_000_000,
            "n_batches": 20,
            "detection_volume": True,
            "cosmological_volume": True,
            "cloud": True,
            "dL2_tab_data": (object(),),
            "Vdet_cosmo_tab_data": (object(),),
            "BH_age_distribution": rate_task.BH_AGE_LOG_UNIFORM,
            "BH_age_min_yr": 1e8,
            "BH_age_max_yr": 1e10,
        }
    )
    metadata = {
        "source_schema_version": rate_task.DETECTION_RUN_SCHEMA_VERSION,
        "rate_fields": list(DetectionRateResult._fields),
        "parameters": parameters,
        "detector_configuration": {
            "detector": "aLIGO_O4",
            "Mtot_source_max_Msun": 250.0,
            "Mtot_redshifted_max_Msun": 400.0,
        },
    }

    mismatches = rate_task.existing_run_configuration_mismatches(
        metadata,
        n_samples=1_000_000,
        n_batches=20,
        detector="aLIGO_O4",
        mtot_source_max=250.0,
        dl2_mtot_z_max=400.0,
        bh_age_min_yr=1e7,
        bh_age_max_yr=1e10,
    )

    assert "BH_age_min_yr" in mismatches


def test_existing_schema_three_run_is_not_skipped_without_q_lt05() -> None:
    metadata = {
        "schema_version": 4,
        "source_schema_version": 3,
        "rate_fields": list(DetectionRateResult._fields),
        "parameters": {},
        "detector_configuration": {},
    }

    mismatches = rate_task.existing_run_configuration_mismatches(
        metadata,
        n_samples=1_000_000,
        n_batches=20,
        detector="aLIGO_O4",
        mtot_source_max=250.0,
        dl2_mtot_z_max=400.0,
    )

    assert "schema_version" in mismatches


def test_rate_only_metadata_records_matching_detector_configuration(tmp_path) -> None:
    zero_result = DetectionRateResult(*([0.0] * len(DetectionRateResult._fields)))
    estimate = DetectionRateEstimate(
        mean=zero_result,
        batch_std=zero_result,
        stderr=zero_result,
        n_samples=1_000_000,
        n_batches=20,
        samples_per_batch=50_000,
    )
    parameters = rate_task.bound_rate_parameters(
        {
            "n": 1_000_000,
            "n_batches": 20,
            "detection_volume": True,
            "cosmological_volume": True,
            "cloud": True,
            "require_p_low": False,
            "dL2_tab_data": (object(),),
            "Vdet_cosmo_tab_data": (object(),),
        }
    )
    run_path = tmp_path / "cosmo_run"

    rate_task.save_rate_only_run(
        run_path,
        "cosmo_run",
        estimate,
        parameters,
        overwrite=False,
        detector_configuration={
            "detector": "aLIGO_O4",
            "cosmological_volume": True,
            "dL2_table": tmp_path / "dL2_tabulation_Mtot_8_400.npz",
            "Vdet_cosmo_table": tmp_path / "Vdet_cosmo_tabulation_Msrc_8_250_Mz_400.npz",
            "Mtot_source_min_Msun": 8.0,
            "Mtot_source_max_Msun": 250.0,
            "Mtot_redshifted_max_Msun": 400.0,
        },
    )

    metadata = json.loads((run_path / "metadata.json").read_text())
    assert metadata["detector_configuration"]["detector"] == "aLIGO_O4"
    assert metadata["parameters"]["cosmological_volume"] is True
    assert rate_task.existing_run_configuration_mismatches(
        metadata,
        n_samples=1_000_000,
        n_batches=20,
        detector="aLIGO_O4",
        mtot_source_max=250.0,
        dl2_mtot_z_max=400.0,
    ) == []


def test_rate_identity_and_resume_use_both_mass_minima():
    fs, mus = rate_task.f_scan_grid(), rate_task.mu_scan_grid()
    selection = rate_task.decode_task(0, ((5., 100., 1.),), fs, mus)
    different_mbh = {**selection, "m_bh_min": 20.}
    original = rate_task.selected_run_name(selection, 8.)
    assert original != rate_task.selected_run_name(different_mbh, 8.)
    assert original != rate_task.selected_run_name(selection, 20.)
    metadata = {
        "run_id": original,
        "parameters": {
            "MBH_MIN": 20., "MBH_MAX": 100., "beta": 1.,
            "mu": selection["mu"], "cloud_f_GeV": selection["f_GeV"],
        },
        "detector_configuration": {"Mtot_source_min_Msun": 20.},
    }
    mismatches = rate_task.existing_run_configuration_mismatches(
        metadata, n_samples=1_000_000, n_batches=20, detector="aLIGO_O4",
        mtot_source_min=8., mtot_source_max=250., dl2_mtot_z_max=400., selection=selection,
    )
    assert "MBH_MIN" in mismatches and "Mtot_source_min_Msun" in mismatches
    assert not {"run_id", "MBH_MAX", "beta", "mu", "cloud_f_GeV"} & set(mismatches)


def test_scan_plan_verifies_worker_settings_coordinates_and_hashes(tmp_path, monkeypatch):
    from detection_scan_summary import load_expected_scan_grid, pack_detection_summary

    plan_path, qc_path = tmp_path / "scan_plan.json", tmp_path / "qc.npz"
    np.savez(qc_path, results=[])
    common_args = [
        "run_detection_rate_task.py", "--project-dir", str(tmp_path),
        "--qc-table", str(qc_path), "--et-detector", "none", "--total-tasks", "2",
        "--bh-dists", "20:100:1", "--mtot-source-min", "15",
    ]
    monkeypatch.setattr(rate_task, "validate_omega_kernel_grid", lambda path: "fake-kernels")
    monkeypatch.setattr(sys, "argv", [*common_args, "--write-scan-plan", str(plan_path)])
    rate_task.main()
    plan = json.loads(plan_path.read_text())
    assert plan["bh_dists"] == [[20., 100., 1.]] and plan["total_tasks"] == 2
    tables = [(np.zeros(1),)] * 4
    monkeypatch.setattr(rate_task, "load_rate_detector_tables", lambda *args: tables)
    monkeypatch.setattr(rate_task, "prepare_cloud_choice_tab_data", lambda **kwargs: None)
    monkeypatch.setattr(rate_task, "prepare_cloud_qc_tab_data", lambda path: None)
    monkeypatch.setattr(sys, "argv", [*common_args, "--scan-plan", str(plan_path), "--prepare-inputs"])
    rate_task.main()
    expected_grid = load_expected_scan_grid(plan_path)
    expected_detector = expected_grid["detector_configuration"]
    assert expected_detector["detector_tables_sha256"] == rate_task.detector_tables_fingerprint(tables)
    assert expected_detector["Mtot_source_min_Msun"] == 15.
    assert expected_detector["Mtot_redshifted_max_ET_Msun"] == expected_detector["Mtot_redshifted_max_Msun"]
    assert expected_detector["cloud_qc_table_sha256"] == rate_task.file_sha256(qc_path)
    bound_args = rate_task.parse_args()
    zero = DetectionRateResult(*((0.,) * len(DetectionRateResult._fields)))
    estimate = DetectionRateEstimate(zero, zero, zero, 1_000_000, 20, 50_000)
    runs = tmp_path / "runs"
    for task_id in range(plan["total_tasks"]):
        selection = rate_task.decode_task(task_id, plan["bh_dists"], plan["f_GeV"], plan["mu"])
        run_id = rate_task.selected_run_name(selection, 15.)
        parameters = rate_task.build_cosmological_rate_parameters(
            n_samples=bound_args.n_samples, n_batches=bound_args.n_batches, selection=selection,
            d_l2_tab=(object(),), vdet_cosmo_tab=(object(),), cloud_tab=None, cloud_qc_tab=None,
            detector=bound_args.detector,
        )
        rate_task.save_rate_only_run(runs / run_id, run_id, estimate, parameters,
                                    overwrite=False, detector_configuration=expected_detector)
    pack_detection_summary(runs, tmp_path / "summary.npz", expected_grid=expected_grid, require_joint_fields=True)
    run_args = [*common_args, "--scan-plan", str(plan_path), "--validate-kernels"]
    monkeypatch.setattr(sys, "argv", run_args)
    rate_task.main()
    for changed_args, field in (
        (["--p0", "0.7"], "parameters"),
        (["--mtot-source-min", "20"], "detector_configuration"),
        (["--bh-dists", "5:100:1"], "bh_dists"),
        (["--total-tasks", "3"], "total_tasks"),
    ):
        monkeypatch.setattr(sys, "argv", [*run_args, *changed_args])
        with pytest.raises(ValueError, match=f"Scan plan mismatch .*{field}"):
            rate_task.main()
    cache_path = tmp_path / "detector.npz"
    cache_path.touch()
    monkeypatch.setattr(rate_task, "dL2_tabulation_path", lambda **kwargs: cache_path)
    monkeypatch.setattr(rate_task, "Vdet_cosmo_tabulation_path", lambda **kwargs: cache_path)
    monkeypatch.setattr(sys, "argv", [*common_args, "--scan-plan", str(plan_path), "--task-id", "0"])
    tables[1] = (np.ones(1),)
    with pytest.raises(ValueError, match="Detector table fingerprint differs"):
        rate_task.main()
    np.savez(qc_path, results=[1])
    monkeypatch.setattr(sys, "argv", run_args)
    with pytest.raises(ValueError, match="Scan plan mismatch .*detector_configuration"):
        rate_task.main()
    assert json.loads(plan_path.read_text()) == plan


def test_detector_pin_rejects_changed_values_with_identical_domain(tmp_path):
    plan = tmp_path / "scan_plan.json"
    plan.write_text('{"schema": 1}\n')
    rho = np.array([8., 1e4])
    d_l2 = np.array([8., 400.]), rho, np.ones((2, 2))
    vdet = np.array([8., 250.]), np.array([.05, 1.]), rho, np.ones((2, 2, 2)), np.ones((2, 2, 2))
    checks = dict(detector="aLIGO_O4", mtot_source_min=8., mtot_source_max=250., mtot_redshifted_max=400.)
    rate_task.validate_detector_table_ranges(d_l2, vdet, **checks)
    fingerprint = rate_task.detector_tables_fingerprint((d_l2, vdet, d_l2, vdet))
    rate_task.pin_detector_tables(plan, fingerprint)
    rate_task.pin_detector_tables(plan, fingerprint)
    changed_vdet = (*vdet[:3], vdet[3] * 1.01, vdet[4])
    rate_task.validate_detector_table_ranges(d_l2, changed_vdet, **checks)
    changed = rate_task.detector_tables_fingerprint((d_l2, changed_vdet, d_l2, changed_vdet))
    assert changed != fingerprint
    with pytest.raises(ValueError, match="Detector table fingerprint differs"):
        rate_task.pin_detector_tables(plan, changed)
    assert json.loads(plan.with_suffix(".detectors.json").read_text())["detector_tables_sha256"] == fingerprint
    parameters = dict(n_samples=20, n_batches=2, detector="aLIGO_O4", mtot_source_max=250., dl2_mtot_z_max=400.)
    metadata = {"detector_configuration": {"detector_tables_sha256": fingerprint}}
    assert "detector_tables_sha256" not in rate_task.existing_run_configuration_mismatches(metadata, **parameters)
    assert "detector_tables_sha256" not in rate_task.existing_run_configuration_mismatches(
        metadata, detector_tables_sha256=fingerprint, **parameters,
    )
    assert "detector_tables_sha256" in rate_task.existing_run_configuration_mismatches(
        metadata, detector_tables_sha256=changed, **parameters,
    )


@pytest.mark.parametrize("xi", [3.0, 7.5])
def test_persistent_worker_loads_shared_inputs_once_with_xi(monkeypatch, tmp_path, xi) -> None:
    d_l2_path = tmp_path / "dL2.npz"
    vdet_path = tmp_path / "Vdet.npz"
    d_l2_path.touch()
    vdet_path.touch()
    args = SimpleNamespace(
        project_dir=tmp_path,
        results_dir=tmp_path / "results",
        qc_table=tmp_path / "qc.npz",
        output_dir=tmp_path / "output",
        n_samples=20,
        n_batches=2,
        detector="aLIGO_O4",
        xi=xi,
        bh_dists=None,
        mtot_source_min=8.0,
        mtot_source_max=250.0,
        dl2_mtot_z_max=400.0,
        task_stride=2,
        total_tasks=5,
        overwrite=False,
        dry_run=False,
        prepare_inputs=False,
        task_id=0,
    )
    np.savez(args.qc_table, results=[])
    calls = {
        "dL2": 0,
        "Vdet": 0,
        "cloud": 0,
        "qc": 0,
        "rate": 0,
        "save": 0,
    }
    d_l2_tab = (np.array([1., 2.]),)
    vdet_tab = (np.array([3., 4.]),)
    cloud_tab = object()
    qc_tab = object()
    zero_result = DetectionRateResult(*([0.0] * len(DetectionRateResult._fields)))
    estimate = DetectionRateEstimate(
        mean=zero_result,
        batch_std=zero_result,
        stderr=zero_result,
        n_samples=20,
        n_batches=2,
        samples_per_batch=10,
    )

    monkeypatch.setattr(rate_task, "parse_args", lambda: args)
    monkeypatch.setattr(rate_task, "validate_omega_kernel_grid", lambda path: None)
    monkeypatch.setattr(rate_task, "dL2_tabulation_path", lambda **kwargs: d_l2_path)
    monkeypatch.setattr(rate_task, "Vdet_cosmo_tabulation_path", lambda **kwargs: vdet_path)
    monkeypatch.setattr(rate_task, "existing_rate_only_run", lambda path: None)

    def load_d_l2(**kwargs):
        calls["dL2"] += 1
        assert kwargs["allow_generate"] is False
        return d_l2_tab

    def load_vdet(**kwargs):
        calls["Vdet"] += 1
        assert kwargs["allow_generate"] is False
        return vdet_tab

    def load_cloud(**kwargs):
        calls["cloud"] += 1
        return cloud_tab

    def load_qc(path):
        calls["qc"] += 1
        return qc_tab

    def calculate_rate(**parameters):
        calls["rate"] += 1
        assert parameters["xi"] == xi
        assert parameters["dL2_tab_data"] is d_l2_tab
        assert parameters["Vdet_cosmo_tab_data"] is vdet_tab
        assert parameters["cloud_tab_data"] is cloud_tab
        assert parameters["cloud_qc_tab_data"] is qc_tab
        return estimate

    def build_parameters(**values):
        assert values["xi"] == xi
        return {
            "xi": values["xi"],
            "BH_age_distribution": rate_task.BH_AGE_LOG_UNIFORM,
            "BH_age_yr": 1e9,
            "BH_age_min_yr": 1e8,
            "BH_age_max_yr": 1e10,
            "dL2_tab_data": values["d_l2_tab"],
            "Vdet_cosmo_tab_data": values["vdet_cosmo_tab"],
            "cloud_tab_data": values["cloud_tab"],
            "cloud_qc_tab_data": values["cloud_qc_tab"],
        }

    def save_run(*args, **kwargs):
        calls["save"] += 1
        assert kwargs["detector_configuration"]["variance_correction_xi"] == xi
        assert kwargs["detector_configuration"]["detector_tables_sha256"] == rate_task.detector_tables_fingerprint(
            (d_l2_tab, vdet_tab, d_l2_tab, vdet_tab),
        )

    monkeypatch.setattr(rate_task, "get_dL2_tabulation", load_d_l2)
    monkeypatch.setattr(rate_task, "get_Vdet_cosmo_tabulation", load_vdet)
    monkeypatch.setattr(rate_task, "prepare_cloud_choice_tab_data", load_cloud)
    monkeypatch.setattr(rate_task, "prepare_cloud_qc_tab_data", load_qc)
    monkeypatch.setattr(rate_task, "validate_detector_table_ranges", lambda *args, **kwargs: None)
    monkeypatch.setattr(rate_task, "build_cosmological_rate_parameters", build_parameters)
    monkeypatch.setattr(rate_task, "detection_rate_tot", calculate_rate)
    monkeypatch.setattr(rate_task, "save_rate_only_run", save_run)

    rate_task.main()

    assert calls == {
        "dL2": 2,
        "Vdet": 2,
        "cloud": 1,
        "qc": 1,
        "rate": 3,
        "save": 3,
    }


@pytest.mark.parametrize("model,tag", [("legacy", "qcl2cv2"), ("corrected", "qca5cv2")])
def test_notebook_and_cluster_agree_on_rebuilt_inputs(tmp_path, model, tag):
    from cloud_grid import MODEL_VERSIONS
    version = MODEL_VERSIONS[model]
    assert rate_task.REBUILT_QC_TAGS[model] == tag
    path = tmp_path / rate_task.rebuilt_qc_filename(model)
    assert path.name == f"qc_table_alpha_f_chi_{model}_v{version}.npz"
    manifest = {}
    if model == "corrected":
        from cloud_evolution import DEFAULT_CORRECTED_PHYSICS
        manifest = dict(physics=DEFAULT_CORRECTED_PHYSICS, auger_channels_sha256=rate_task.REBUILT_AUGER_CHANNELS_SHA256)
    np.savez(path, cloud_model=model, cloud_model_version=version, incomplete=True,
             manifest_json=json.dumps(manifest))
    with pytest.raises(ValueError, match="not a complete rebuilt"):
        rate_task.notebook_rate_provenance(path, tmp_path)
