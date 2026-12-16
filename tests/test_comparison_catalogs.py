"""Disk-cache regressions without running capture Monte Carlo simulations."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import fast_rates as rates


@pytest.fixture
def cached_run(tmp_path, monkeypatch):
    parameters = dict(n=4, n_batches=2, p0=.5, r_infl_A=.75,
                      r_infl_B=1.601, xi=7.5, population_model="rasskazov")
    calls = []

    def simulate(**kwargs):
        calls.append(kwargs)
        n, batches = kwargs["n"], kwargs["n_batches"]
        catalog = dict(M1=np.full(n, 20.), Mtot=np.full(n, 30.),
                       q=np.full(n, .5), MSMBH=np.full(n, 1e6),
                       r_pc=np.ones(n), merger_weight=np.ones(n),
                       valid=np.ones(n, dtype=bool),
                       batch_id=np.repeat(np.arange(batches), n // batches))
        zero = rates.DetectionRateResult(*np.zeros(len(rates.DetectionRateResult._fields)))
        estimate = rates.DetectionRateEstimate(
            zero._replace(rate_merger=1.), zero, zero, n, batches, n // batches)
        return estimate, catalog

    monkeypatch.setattr(rates, "detection_rate_tot", simulate)
    monkeypatch.setattr(rates, "seed_monte_carlo", lambda seed: None)

    def factory(hashes=None, qc_tab=None):
        return rates.ComparisonCatalogs(parameters, tmp_path, None, qc_tab,
                                        "table.npz", hashes or {"table.npz": "original"})

    return factory, calls, tmp_path


def test_empirical_spin_cache_uses_loaded_bytes_only_for_gwtc5(cached_run, monkeypatch):
    factory, calls, root = cached_run
    path = root / "spin.csv"
    path.write_text("0,1\n0.998,2\n")
    monkeypatch.setattr(rates, "_GWTC5_SPIN_PATH", path)
    digest = rates.load_gwtc5_spin_distribution(path)[-1]
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(rates, "_GWTC5_SPIN_SHA256", digest)
    cache = factory()
    cache(cloud=True, spin_distribution="GWTC-5")
    saved = json.loads(next(root.glob("*/metadata.json")).read_text())
    assert saved["input_sha256"][str(path)] == digest
    factory()(cloud=True, spin_distribution="GWTC-5")
    cache(cloud=True)
    assert len(calls) == 2

    path.write_text("0,2\n0.998,1\n")
    with pytest.raises(ValueError, match="spin table changed"):
        cache(cloud=True, spin_distribution="GWTC-5")
    monkeypatch.setattr(rates, "_GWTC5_SPIN_SHA256", rates.load_gwtc5_spin_distribution(path)[-1])
    factory()(cloud=True)
    assert len(calls) == 2
    factory()(cloud=True, spin_distribution="GWTC-5")
    assert len(calls) == 3


def test_restart_loads_saved_catalog_and_estimate(cached_run, monkeypatch, capsys):
    factory, calls, root = cached_run
    estimate, catalog = factory()(cloud=True)
    before = {p: p.stat().st_mtime_ns for p in root.glob("*/*")}

    def forbidden(**kwargs):
        pytest.fail("Cache hit must not call the Monte Carlo")

    monkeypatch.setattr(rates, "detection_rate_tot", forbidden)
    restarted = factory()
    for _ in range(2):
        loaded, samples = restarted(cloud=True)
        assert loaded == estimate
        for name in catalog:
            np.testing.assert_array_equal(samples[name], catalog[name])
    assert len(calls) == 1
    assert before == {p: p.stat().st_mtime_ns for p in root.glob("*/*")}
    assert "Loaded comparison catalog" in capsys.readouterr().out


@pytest.mark.parametrize("change", [
    {"p0": .7}, {"population_model": "fixed"}, {"population_age_gyr": 10.},
    {"population_k": .003}, {"r_infl_A": .62}, {"r_infl_B": 1.711},
    {"r_max_model": "m_sigma"}, {"xi": 3.}, {"n": 8},
    {"n_batches": 4}, {"cloud": False},
])
def test_different_parameters_get_separate_archives(cached_run, change):
    factory, calls, root = cached_run
    factory()(cloud=True)
    factory()(**({"cloud": True} | change))
    assert len(calls) == 2
    assert len(list(root.glob("*/metadata.json"))) == 2


def test_changed_input_gets_separate_archive(cached_run):
    factory, calls, root = cached_run
    factory()(cloud=True)
    factory({"table.npz": "changed"})(cloud=True)
    assert len(calls) == 2
    assert len(list(root.glob("*/metadata.json"))) == 2


def test_audited_data_io_change_reuses_archive(cached_run):
    factory, calls, _ = cached_run
    old = "ecf21bf3c05f9b5d9fe865a529f626779b50a7d8cfbfc41d19c27c2c9641b50f"
    new = "be05641204f318958b5ca6ffb43a2b784c40f02e3c6a57dbe6a930ffff6a09e6"
    factory({"data_io.py": old})(cloud=True)
    factory({"data_io.py": new})(cloud=True)
    assert len(calls) == 1
    factory({"data_io.py": "unreviewed-change"})(cloud=True)
    assert len(calls) == 2


def test_legacy_raw_hash_directory_is_found(cached_run):
    factory, calls, root = cached_run
    digest = "be05641204f318958b5ca6ffb43a2b784c40f02e3c6a57dbe6a930ffff6a09e6"
    factory({"data_io.py": digest})(cloud=True)
    original = next(root.iterdir())
    metadata = json.loads((original / "metadata.json").read_text())
    raw_key = hashlib.sha256(json.dumps({key: metadata[key] for key in (
        "parameters", "seed", "input_sha256")}, sort_keys=True).encode()).hexdigest()
    raw_path = root / ("cloud_" + raw_key[:16])
    assert raw_path != original
    original.rename(raw_path)
    factory({"data_io.py": digest})(cloud=True)
    assert len(calls) == 1
    assert raw_path.is_dir()
    assert not original.exists()


def test_numerically_updated_fast_rates_have_distinct_cache_identity(tmp_path):
    source = Path(rates.__file__).read_text()
    path = tmp_path / "fast_rates.py"
    path.write_text(source)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    baseline = "94f725b60e37fcd6eb856ff2bd695a61b1f73193d88cedd0d0c884a3649fbe78"
    assert digest != baseline
    assert rates.ComparisonCatalogs._compatible_hashes({str(path): digest})[str(path)] == digest
    path.write_text(source.replace("seed = 12345 if cloud", "seed = 12347 if cloud"))
    changed = hashlib.sha256(path.read_bytes()).hexdigest()
    assert rates.ComparisonCatalogs._compatible_hashes({str(path): changed})[str(path)] == changed


RATE_DEPENDENCIES = ("rate_inputs.py", "rate_results.py", "rate_population.py", "rate_numerics.py")


@pytest.mark.parametrize("dependency", RATE_DEPENDENCIES)
def test_comparison_dependency_changes_invalidate_cache(cached_run, monkeypatch, tmp_path,
                                                        dependency):
    factory, calls, root = cached_run
    scripts = Path(rates.__file__).resolve().parent
    fake_scripts = tmp_path / "scripts"
    fake_scripts.mkdir()
    for name in RATE_DEPENDENCIES:
        (fake_scripts / name).write_bytes((scripts / name).read_bytes())
    monkeypatch.setattr(rates, "__file__", str(fake_scripts / "fast_rates.py"))

    factory()(cloud=True)
    factory()(cloud=True)
    assert len(calls) == 1
    original_archive = next(root.glob("*/metadata.json"))
    metadata = json.loads(original_archive.read_text())
    path = fake_scripts / dependency
    assert metadata["input_sha256"][str(path)] == hashlib.sha256(path.read_bytes()).hexdigest()

    path.write_text(path.read_text() + "\nchanged_numerical_constant = 2\n")
    factory()(cloud=True)
    assert len(calls) == 2
    assert len(list(root.glob("*/metadata.json"))) == 2


def test_explicit_physical_qc_has_distinct_provenance(cached_run):
    factory, calls, root = cached_run
    legacy = factory(qc_tab=(None,) * 11 + (0,))
    physical = factory(qc_tab=(None,) * 11 + (1,))
    legacy(cloud=True)
    physical(cloud=True)
    factory(qc_tab=physical.qc_tab)(cloud=True)
    assert len(calls) == 2
    assert {json.loads(p.read_text())["eps_convention"]
            for p in root.glob("*/metadata.json")} == {"legacy", "physical"}


def test_archive_missing_dependency_fingerprints_cannot_match(cached_run):
    factory, calls, root = cached_run
    factory()(cloud=True)
    path = next(root.glob("*/metadata.json"))
    metadata = json.loads(path.read_text())
    metadata["input_sha256"] = {"table.npz": "original"}
    path.write_text(json.dumps(metadata))
    path.parent.rename(root / "cloud_historical")
    factory()(cloud=True)
    assert len(calls) == 2
    assert (root / "cloud_historical" / "metadata.json").is_file()


def test_audited_equation_doc_revisions_reuse_archive(cached_run):
    factory, calls, _ = cached_run
    # Use the fingerprints of this particular documentation revision. Later
    # scientific edits must be free to create a different cache identity.
    inputs_before = {
        "core.py": "371e0e04aaf9b7aeb365e71c4b8cece08798b4672c5a64544a652fafd1100ee9",
        "cloud_qc.py": "fcce9b0279fd49c4ca0fbbc7918df98e13063592f211d84e564a28257d2dcb8f",
        "data_io.py": "ecf21bf3c05f9b5d9fe865a529f626779b50a7d8cfbfc41d19c27c2c9641b50f",
    }
    inputs_after = {
        "core.py": "9e1602d1c8ca39b6f2e39d0d3491d36e473e1e97f8317f78ef878d6de2206fbe",
        "cloud_qc.py": "460423418749e2a962af5fadd20fabd419a33bc5c20e1c681718eba7b9cfd798",
        "data_io.py": "29891a1392f8eb882a2af38cf159e307a13983454bbeabb81867c30e77bf1731",
    }
    factory(inputs_before)(cloud=True)
    factory(inputs_after)(cloud=True)
    assert len(calls) == 1
    factory(inputs_after | {"core.py": "unreviewed-change"})(cloud=True)
    assert len(calls) == 2


def test_unreviewed_docstring_edits_get_distinct_archives(cached_run):
    factory, calls, root = cached_run
    path = root / "fast_rates.py"
    source = Path(rates.__file__).read_text()
    for label in ("First", "Second"):
        path.write_text(source.replace('"""', f'"""{label} replacement docstring. ', 1))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes = {str(path): digest}
        assert rates.ComparisonCatalogs._compatible_hashes(hashes) == hashes
        factory(hashes)(cloud=True)
    assert len(calls) == 2
    assert len(list(root.glob("*/metadata.json"))) == 2


@pytest.mark.parametrize("damage", ["missing", "metadata", "counts", "weights"])
def test_invalid_archive_fails_without_recomputing(cached_run, damage):
    factory, calls, root = cached_run
    factory()(cloud=True)
    run_dir = next(root.iterdir())
    if damage == "missing":
        (run_dir / "rates.npz").unlink()
    elif damage == "metadata":
        path = run_dir / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["parameters"]["p0"] = .9
        path.write_text(json.dumps(metadata))
    else:
        path = run_dir / ("rates.npz" if damage == "counts" else "catalog.npz")
        with np.load(path) as archive:
            data = dict(archive)
        if damage == "counts":
            data["n_samples"] = 100
        else:
            data["merger_weight"] *= 2
        np.savez(path, **data)
    with pytest.raises((FileNotFoundError, ValueError, AssertionError)):
        factory()(cloud=True)
    assert len(calls) == 1
