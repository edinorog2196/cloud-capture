"""Compiled legacy-reader validity checks; no Python substitutes or MC scan."""

import pytest

pytestmark = pytest.mark.requires_data

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cloud_qc as reader
import fast_rates as rates


def legacy_payload():
    mu, age = 1e-13, 1e9
    log_alpha = np.log(np.array([.01, .2]))
    log_f = np.log(np.array([1e18, 1e20]))
    spin = np.array([.1, .9])
    log_tau_center = np.log(mu * 1e-9 * reader.YR_GEV_INV * age)
    log_tau = np.array([log_tau_center - 1., log_tau_center + 1.])
    shape = (2, 2, 2, 2)
    # Constant grids make the true finite interpolant exact and independent
    # of the legacy mode-time warp, which is preserved by this hardening.
    log_qc = np.full(shape, np.log(.01 + 1e-12))
    alpha = np.full(shape, .09)
    chi = np.full(shape, .5)
    return (log_alpha, log_f, spin, log_tau, log_qc, log_tau,
            log_qc.copy(), 1e-12, log_tau, alpha, chi, False)


@pytest.mark.parametrize("field", ["alpha", "spin"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_compiled_state_rejects_nonfinite_saved_fields(field, bad):
    payload = list(legacy_payload())
    payload[9 if field == "alpha" else 10][:] = bad
    state = reader.cloud_state_from_table(
        1e9, 1e-13, .1, 1e19, .8,
        payload[0], payload[1], payload[2], payload[8], payload[9], payload[10])
    assert state == (.1, .8, False)
    assert reader.cloud_state_from_table.nopython_signatures
    # The actual adapter must propagate failure to the population kernels.
    evolved = rates._cloud_evolution_at_age(1e9, 1e-13, .1, 1e19, .8, *payload)
    assert evolved == (0., 0., .1, .8, False)
    assert rates._cloud_evolution_at_age.nopython_signatures


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_compiled_qc_keeps_legacy_zero_for_unavailable_occupation(bad):
    payload = list(legacy_payload())
    payload[4][:] = bad
    value = reader.cloud_qc_from_table(
        1e9, 1e-13, .1, 1e19, .8, 1, *payload[:8])
    # This legacy API deliberately returns zero rather than a validity flag.
    assert value == 0.
    assert reader.cloud_qc_from_table.nopython_signatures


@pytest.mark.parametrize("parameter", range(5))
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_compiled_state_rejects_nonfinite_query_parameters(parameter, bad):
    payload = legacy_payload()
    parameters = [1e9, 1e-13, .1, 1e19, .8]
    parameters[parameter] = bad
    state = reader.cloud_state_from_table(
        *parameters, payload[0], payload[1], payload[2],
        payload[8], payload[9], payload[10])
    assert not state[2]
    assert reader.cloud_qc_from_table(*parameters, 1, *payload[:8]) == 0.


def test_compiled_valid_state_and_occupation_are_preserved():
    payload = legacy_payload()
    state = reader.cloud_state_from_table(
        1e9, 1e-13, .1, 1e19, .8,
        payload[0], payload[1], payload[2], payload[8], payload[9], payload[10])
    np.testing.assert_allclose(state[:2], [.09, .5], rtol=2e-15)
    assert state[2]
    value = reader.cloud_qc_from_table(1e9, 1e-13, .1, 1e19, .8, 1, *payload[:8])
    np.testing.assert_allclose(value, .01, rtol=2e-14)
    evolved = rates._cloud_evolution_at_age(1e9, 1e-13, .1, 1e19, .8, *payload)
    np.testing.assert_allclose(evolved[:4], [.009, .009, .09, .5], rtol=2e-14)
    assert evolved[4]
