"""Actual compiled direct/cosmological paths must follow an ASD switch."""

import pytest

pytestmark = [pytest.mark.requires_data, pytest.mark.slow]

from pathlib import Path
import sys

import numpy as np
from numba import config, get_num_threads, set_num_threads

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fast_rates as rates


@pytest.mark.skipif(not rates.detector_noise_path("ET_D").exists(), reason="Optional ET ASD is not part of the O4 input bundle")
def test_switching_detector_refreshes_transitive_compiled_callers():
    # Large initial pericenter makes the full 4097-node physical calculation
    # inexpensive. No fake ASD, reduced quadrature, or substituted kernel.
    mass, rho, e0 = 60., 1e4, .99
    empty = np.empty(0)
    empty_grid = np.empty((0, 0))
    saved_detector = rates.DETECTOR_NAME
    saved_workers = get_num_threads()
    set_num_threads(min(2, config.NUMBA_NUM_THREADS))
    results = []
    try:
        for detector in ("aLIGO_O4", "ET_D", "aLIGO_O4"):
            rates.set_detector_noise(detector)
            direct = rates.dLmax_squared(mass / 2, mass / 2, rho)
            expected_at_half = (
                np.sqrt(rates.dLmax_squared(.75 * mass, .75 * mass, rho))
                - rates.luminosity_distance_lcdm_Mpc(.5)
            )
            actual_at_half = rates.detector_minus_cosmology_dL_Mpc(
                mass / 2, mass / 2, 1., rho, e0, 0., .5,
                empty, empty, empty_grid)
            np.testing.assert_allclose(actual_at_half, expected_at_half, rtol=2e-12)

            zmax = rates.zmax_from_detector_reach(
                mass / 2, mass / 2, 1., rho, e0, 0., empty, empty, empty_grid)
            # Check the root against the current direct evaluator, not against
            # another potentially stale member of the cosmological call chain.
            distance = rates.luminosity_distance_lcdm_Mpc(zmax)
            direct_at_root = np.sqrt(rates.dLmax_squared(
                mass / 2 * (1 + zmax), mass / 2 * (1 + zmax), rho))
            np.testing.assert_allclose(direct_at_root, distance, rtol=2e-10)

            volume, boundary = rates.detection_volume_and_dLmax_Mpc(
                mass / 2, mass / 2, 1., rho, e0, 0., True,
                empty, empty, empty_grid)
            np.testing.assert_allclose(boundary, distance, rtol=2e-12)
            np.testing.assert_allclose(
                volume, rates.time_dilated_comoving_volume_lcdm_Mpc3(zmax), rtol=2e-12)
            # A single actual grid cell checks the already-compiled parallel
            # tabulator as well; this does not generate or save a full cache.
            tab_v, tab_dl = rates.precompute_vdet_cosmo_grid(
                np.array([mass]), np.array([1.]), np.array([rho]),
                e0, 0., empty, empty, empty_grid)
            np.testing.assert_allclose(tab_v[0, 0, 0], volume, rtol=2e-12)
            np.testing.assert_allclose(tab_dl[0, 0, 0], boundary, rtol=2e-12)
            results.append((direct, zmax, volume))
    finally:
        rates.set_detector_noise(saved_detector)
        set_num_threads(saved_workers)

    np.testing.assert_allclose(results[2], results[0], rtol=2e-12)
    assert results[1][0] > results[0][0]
    assert results[1][1] > results[0][1]
    assert results[1][2] > results[0][2]
