"""Exercise rate entry points with no installed scientific data."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from rate_inputs import load_detector_asd, load_gwtc5_spin_distribution


def test_detector_refresh_checks_samples_and_deferred_changes(tmp_path, monkeypatch):
    import fast_rates as rates

    path = tmp_path / "o4.csv"
    path.write_text("10,1e-23\n100,2e-23\n")
    frequency, amplitude = load_detector_asd(path)
    monkeypatch.setattr(rates, "detector_noise_path", lambda detector: path)
    monkeypatch.setattr(rates, "DETECTOR_NAME", "aLIGO_O4")
    monkeypatch.setattr(rates, "Sh_path", path)
    monkeypatch.setattr(rates, "Sh_f", frequency)
    monkeypatch.setattr(rates, "Sh_h", amplitude)
    monkeypatch.setattr(rates, "_detector_recompile_pending", False)
    refreshed = []
    monkeypatch.setattr(rates, "_recompile_detector_dependent_numba",
                        lambda: refreshed.append(rates.Sh_h.copy()))
    rates.set_detector_noise("O4")
    assert refreshed == []
    path.write_text("10,2e-23\n100,3e-23\n")
    rates.set_detector_noise("O4")
    rates.set_detector_noise("O4")
    np.testing.assert_array_equal(refreshed, [[2e-23, 3e-23]])
    path.write_text("10,1e-23\n100,2e-23\n")
    rates.set_detector_noise("O4", recompile=False)
    assert len(refreshed) == 1
    rates.set_detector_noise("O4")
    rates.set_detector_noise("O4")
    assert len(refreshed) == 2
    np.testing.assert_array_equal(refreshed[-1], amplitude)


def test_rates_with_optional_inputs_absent(tmp_path):
    source = Path(__file__).resolve().parents[1] / "scripts"
    scripts = tmp_path / "scripts"
    for path in source.rglob("*.py"):
        target = scripts / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    script = textwrap.dedent("""\
        import numpy as np
        import pytest
        import fast_rates as rates

        assert not rates.detector_noise_path().exists()
        assert rates.normalize_detector_name("o4") == "aLIGO_O4"
        for spin_model in (rates.SPIN_DISTRIBUTION_UNIFORM, rates.SPIN_DISTRIBUTION_GAUSSIAN):
            assert 0.2 <= rates.sample_initial_spin(spin_model, 0.2, 0.4) <= 0.4
        with pytest.raises(FileNotFoundError, match="GWTC-5_spin_BBH_distribution"):
            rates.sample_initial_spin(rates.SPIN_DISTRIBUTION_GWTC5, 0.2, 0.4)

        with pytest.raises(FileNotFoundError, match="S_h_aLIGO_O4.csv"):
            rates.dLmax_squared(30., 30., 20., n_e=33)
        with pytest.raises(FileNotFoundError, match="S_h_aLIGO_O4.csv"):
            rates.precompute_dL2_grid(30., 30., 0.99, np.array([20.]))

        # Use the real Monte Carlo body without recompiling its large outer loop.
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(rates, "_detection_rate_tot_single", rates._detection_rate_tot_single.py_func)
            intrinsic = rates.merger_rate_tot(n=4, n_batches=1, mass_strata=2)
            assert np.isfinite(intrinsic.mean.rate_merger)
            with pytest.raises(FileNotFoundError, match="S_h_aLIGO_O4.csv"):
                rates.detection_rate_tot(n=4, n_batches=1, mass_strata=2)

        frequency = np.array([0.01, 1.e4])
        amplitude = np.full(2, 1.e-23)
        explicit = rates.dLmax_squared(30., 30., 20., n_e=33, detector_asd=(frequency, amplitude))
        assert np.isfinite(explicit) and explicit > 0.
        assert rates.dLmax_squared.nopython_signatures

        asd_path = rates.detector_noise_path()
        asd_path.parent.mkdir(parents=True)
        np.savetxt(asd_path, np.column_stack((frequency, amplitude)), delimiter=",")
        assert rates.set_detector_noise() == "aLIGO_O4"
        assert rates.dLmax_squared(30., 30., 20., n_e=33) == pytest.approx(explicit)
        """)
    env = dict(os.environ, PYTHONPATH=str(scripts), NUMBA_NUM_THREADS="2")
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=90, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_detector_loader_rejects_duplicate_frequencies(tmp_path):
    path = tmp_path / "asd.csv"
    path.write_text("10,1e-23\n100,2e-23\n10,3e-23\n")
    with pytest.raises(ValueError, match="distinct frequencies"):
        load_detector_asd(path)


def test_spin_loader_rejects_nonpositive_normalization(tmp_path):
    path = tmp_path / "spin.csv"
    path.write_text("0,0\n0.998,0\n")
    with pytest.raises(ValueError, match="normalization"):
        load_gwtc5_spin_distribution(path)
