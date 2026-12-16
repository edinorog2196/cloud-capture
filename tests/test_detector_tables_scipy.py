"""Cross-check the accelerated builder against the actual Numba detector."""

import pytest

pytestmark = pytest.mark.requires_data
import numpy as np

import detector_tables_scipy as backend
import fast_rates as rates


@pytest.mark.parametrize("e0,mass,rho,n_e", [
    (.9, 12., 8., 129), (.9, 60., 25., 513),
    (.99, 12., 8., 129), (.99, 60., 25., 513),
    (.999, 12., 8., 65), (.999, 60., 25., 129),
])
def test_scipy_kernel_matches_actual_compiled_detector(e0, mass, rho, n_e):
    expected = rates.dLmax_squared(mass/2, mass/2, rho, e0=e0, n_e=n_e)
    kernel = backend.prepare_radiation_kernel(rho, e0=e0, n_e=n_e)
    actual = backend.evaluate_radiation_kernel(mass, kernel)
    assert actual == pytest.approx(expected, rel=2e-6)


def test_grid_and_independent_eta_snr_scaling():
    masses, rhos = np.array([12., 60.]), np.array([8., 125.])
    grid = backend.build_dL2_grid(masses, rhos, e0=.9, n_e=129)
    q = .2
    for i, mass in enumerate(masses):
        for j, rho in enumerate(rhos):
            direct = rates.dLmax_squared(mass/(1+q), mass*q/(1+q), rho,
                                        e0=.9, SNRLIM=10., n_e=129)
            assert grid[i, j]*4*q/(1+q)**2*(8/10)**2 == pytest.approx(direct, rel=2e-6)


def test_capture_inside_lso_has_zero_reach():
    kernel = backend.prepare_radiation_kernel(3., e0=.999, n_e=65)
    np.testing.assert_array_equal(backend.evaluate_radiation_kernel([12., 60.], kernel), [0., 0.])


def test_reach_when_quadrupole_is_below_band():
    # Use a 1 Hz lower cutoff like ET-D, without requiring its optional file.
    mass, rho = 5250., 1.e5
    ff, hh = np.array([1., 1.e4]), np.array([1.e-23, 1.e-23])
    kernel = backend.prepare_radiation_kernel(rho, n_e=513)
    reference = backend.evaluate_radiation_kernel(
        mass, kernel, asd_frequency=ff, asd_amplitude=hh)
    direct = rates.dLmax_squared(mass/2, mass/2, rho, n_e=513, detector_asd=(ff, hh))
    assert reference > 0.
    np.testing.assert_allclose(direct, reference, rtol=2e-6, atol=0.)


def test_scipy_table_round_trip_with_builder_provenance(tmp_path, monkeypatch):
    path = tmp_path / "reach.npz"
    monkeypatch.setattr(rates, "dL2_tabulation_path", lambda **kwargs: path)
    monkeypatch.setattr(rates, "_DL2_CACHE", {})
    monkeypatch.setattr(rates, "DETECTOR_ECCENTRICITY_NODES", 129)
    rates.generate_dL2_tabulation(n_M=2, n_rho=2, e0=.9, backend="scipy")
    m, rho, grid = rates.get_dL2_tabulation(e0=.9, allow_generate=False)
    with np.load(path, allow_pickle=False) as saved:
        for key, value in backend.backend_provenance().items():
            assert saved[key] == value
        assert saved["detector_eccentricity_nodes"] == 129
    direct = rates.dLmax_squared(m[0]/2, m[0]/2, rho[0], e0=.9, n_e=129)
    np.testing.assert_allclose(grid[0, 0], direct, rtol=2e-6, atol=0.)


def test_invalid_backend_does_not_write_table(tmp_path):
    path = tmp_path / "reach.npz"
    with pytest.raises(ValueError, match="backend"):
        rates.generate_dL2_tabulation(save_path=path, backend="unknown")
    assert not path.exists()


def test_explicit_noise_arrays_and_invalid_parameters():
    kernel = backend.prepare_radiation_kernel(25., e0=.9, n_e=65)
    nominal = backend.evaluate_radiation_kernel(60., kernel)
    doubled = backend.evaluate_radiation_kernel(60., kernel,
        asd_frequency=rates.Sh_f, asd_amplitude=2*rates.Sh_h)
    assert doubled == pytest.approx(nominal/4, rel=1e-14)
    with pytest.raises(ValueError, match="both ASD"):
        backend.evaluate_radiation_kernel(60., kernel, asd_frequency=rates.Sh_f)
    with pytest.raises(ValueError, match="n_e"):
        backend.prepare_radiation_kernel(25., n_e=1)
    with pytest.raises(ValueError, match="e0"):
        backend.prepare_radiation_kernel(25., e0=1.)
