"""Rehearse release assembly using tiny fixtures and no network access."""

import hashlib
import importlib.util
import json
import zipfile

import pytest

from data_io import PROJECT_ROOT, export_input_bundle, manage_inputs


def test_release_notebook_defaults():
    notebook = json.loads((PROJECT_ROOT / "notebooks/rate_analysis.ipynb").read_text())
    settings = next(c for c in notebook["cells"] if c["cell_type"] == "code")
    namespace = {}
    exec("".join(settings["source"]), namespace)
    assert namespace["PAPER_POSTERIOR_LEVEL"] == 0.90
    assert namespace["RUN_SCAN_PLOTS"] and namespace["RUN_POSTERIOR_LIMITS"]
    assert not any(namespace[key] for key in ("HISTORICAL", "RUN_INTRINSIC", "RUN_DIAGNOSTICS"))
    assert namespace["QC_PATH"].name == "qc_table_alpha_f_chi_legacy_v2.npz"


def test_archived_rates_are_opt_in(tmp_path):
    inputs = tmp_path / "data/input"
    inputs.mkdir(parents=True)
    entries = []
    for name in ("detectors/current", "responses/old", "cloud/qc_table_alpha_f_chi.npz"):
        entries.append(dict(path="data/input/" + name, group="rates", size=1,
                            sha256=hashlib.sha256(b"x").hexdigest()))
    (inputs / "manifest.json").write_text(json.dumps(entries))
    for i, entry in enumerate(entries):
        path = tmp_path / entry["path"]
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")
        if i == 0:
            assert manage_inputs("check-inputs", root=tmp_path) == 1
            with pytest.raises(ValueError, match="Missing"):
                manage_inputs("check-inputs", qc="original", root=tmp_path)
    for qc, expected in [("production", [0]), ("original", [0, 1, 2])]:
        path = tmp_path / f"{qc}.zip"
        options = {} if qc == "production" else {"qc": qc}
        assert export_input_bundle(path, root=tmp_path, version="v1", **options) == len(expected)
        with zipfile.ZipFile(path) as z:
            assert z.namelist() == ["bundle.json"] + [entries[i]["path"] for i in expected]


def test_grid_parts_are_checked_before_install(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("grid_parts", PROJECT_ROOT / "tools/grid_parts.py")
    parts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parts)
    monkeypatch.setattr(parts, "PART_BYTES", 8)
    monkeypatch.setattr(parts, "BLOCK", 3)
    archive, restored = tmp_path / "assets", tmp_path / "restored"
    name = "test.npz"
    payload = b"test grid data"
    digest = hashlib.sha256(payload).hexdigest()
    (tmp_path / name).write_bytes(payload)
    parts.transfer("split", tmp_path, archive, name, digest)
    last = archive / (name + ".part02")
    last.unlink()
    with pytest.raises(FileNotFoundError):
        parts.transfer("join", archive, restored, name, digest)
    last.write_bytes(b"wrong!")
    with pytest.raises(ValueError, match="SHA-256"):
        parts.transfer("join", archive, restored, name, digest)
    assert not list(restored.iterdir())
    last.write_bytes(payload[8:])
    for _ in range(2):
        parts.transfer("join", archive, restored, name, digest)
    assert (restored / name).read_bytes() == payload
    assert (restored / (name + ".sha256")).read_text() == f"{digest}  {name}\n"
    (restored / name).write_bytes(b"local")
    (restored / (name + ".sha256")).unlink()
    with pytest.raises(FileExistsError):
        parts.transfer("join", archive, restored, name, digest)
    assert (restored / name).read_bytes() == b"local"
    assert not (restored / (name + ".sha256")).exists()


def test_reference_grid_repack_requires_the_exact_scan(tmp_path, monkeypatch):
    import detection_scan_summary as summary

    monkeypatch.setattr(summary, "__file__", str(tmp_path / "scripts/detection_scan_summary.py"))
    pins = tmp_path / "data/production/rates.sha256"
    pins.parent.mkdir(parents=True)
    archive = tmp_path / "scan.npz"
    archive.write_bytes(b"original")
    pins.write_text(f"{hashlib.sha256(b'original').hexdigest()}  scan.npz\n")
    expected = dict(cloud_qc_table_sha256=summary.RELEASE_GRID_SHA256,
                    cloud_qc_model="legacy", cloud_qc_model_version=2)
    stored = dict(expected, cloud_qc_table_sha256=summary.SCAN_GRID_SHA256)
    match = summary._scan_inputs_for_release
    assert match(archive, expected, stored) == stored
    assert expected["cloud_qc_table_sha256"] == summary.RELEASE_GRID_SHA256
    assert match(archive, expected, dict(stored, cloud_qc_model_version=1)) == expected
    assert match(archive, expected, dict(stored, cloud_qc_table_sha256="0"*64)) == expected
    archive.write_bytes(b"tampered")
    assert match(archive, expected, stored) == expected


def test_rate_example_records_seeds_without_mixing_scan_settings(tmp_path):
    """Exercise the notebook scan loop on a reference and two synthetic rates."""
    from time import perf_counter
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np
    import pandas as pd

    notebook = json.loads((PROJECT_ROOT / "examples/02_rates_and_exclusions.ipynb").read_text())
    loop = next("".join(cell["source"]) for cell in notebook["cells"]
                if cell["cell_type"] == "code" and "for index, (cloud, mu, f)" in "".join(cell["source"]))
    rates = SimpleNamespace(rate=1., q_lt03_rate=0., m1_gt50_rate=0.,
                            m1_gt50_q_lt03_rate=0., eccentric_rate=0., rate_merger=1.)
    catalog = dict(detection_weight=[1.], cloud_state_fallback=[False],
                   cloud_response_q_extrapolated=[False])
    seeds, save = [], Mock()
    settings = {"base_seed": 101, "detector": "aLIGO_O4"}
    env = dict(np=np, pd=pd, perf_counter=perf_counter, OUT=tmp_path,
               SUMMARY=tmp_path / "summary.npz", RUN_SCAN=True, SEED=101,
               MUS=[1e-13, 2e-13], FS_GEV=[1e19], parameters={}, provenance=settings,
               set_num_threads=Mock(), get_num_threads=lambda: 1,
               seed_monte_carlo=seeds.append, save_rate_only_run=save,
               detection_rate_tot=Mock(return_value=(SimpleNamespace(mean=rates, stderr=rates), catalog)),
               bound_rate_parameters=dict, validate_nonnegative_rate_estimate=Mock(),
               pack_detection_summary=Mock(), display=Mock())
    exec(loop, env)
    assert seeds == [101, 102, 103] == pd.read_csv(tmp_path / "diagnostics.csv").seed.tolist()
    assert [call.kwargs["detector_configuration"] for call in save.call_args_list] == [settings] * 3
