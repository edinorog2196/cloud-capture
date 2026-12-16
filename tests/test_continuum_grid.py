from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

import compute_transfer as transfer
from core import compute_total_transfers_b2f
from data_io import load_encounter_bundle, load_enhancement_table
from generate_enhancement import generate_enhancement_table


def combined_config(directory, **options):
    config = transfer.TransferConfig(
        state=(3, 2, 2), observable="all", channel="both", alpha=0.1, q=0.13,
        qc=0.015, inclinations=np.array([0.0, 0.64, 2.1]), n_yps=2,
        yp_min=1.25, yp_max=4.75, results_dir=directory, lomax=3,
        b2b_lomax=2, b2f_lomax=3, threshold=1e-4, nmax_initial=3,
        max_n_limit=3, max_rho_pts=8, ascending=0.43,
        pericenters=np.array([0.21, 1.27]),
    )
    return replace(config, **options)


def rewrite_bundle_metadata(path, **update):
    with np.load(path) as saved:
        payload = {name: saved[name] for name in saved.files}
    metadata = json.loads(payload["metadata_json"].item())
    metadata.update(update)
    payload["metadata_json"] = np.array(json.dumps(metadata))
    np.savez_compressed(path, **payload)


def test_combined_batch_matches_direct_at_inclined_pericenters(tmp_path, monkeypatch):
    """Check the production batch dispatch, angular interference and pole copies."""
    config = combined_config(tmp_path)

    def unexpected_direct_call(**_):
        raise AssertionError("multiple orientations should share the continuum calculation")

    monkeypatch.setattr(
        transfer, "resolve_combined_kernels",
        lambda: (lambda **_: (0.0, 0.0, 0.0), unexpected_direct_call),
    )
    path = transfer.compute_combined_transfer(config)
    bundle = load_encounter_bundle(path)
    batch = np.stack(
        [bundle.probability_b2f, bundle.energy_b2f, bundle.angular_momentum_b2f],
        axis=-1,
    )
    for ii, inclination in enumerate(config.inclinations):
        for jj, pericenter in enumerate(config.pericenters):
            for kk, yp in enumerate(bundle.yp):
                direct = compute_total_transfers_b2f(
                    yp, config.alpha, config.q, config.qc, config.state,
                    incl=inclination, ascending=config.ascending, pericenter=pericenter,
                    lomax=config.b2f_lomax, max_rho_pts=config.max_rho_pts,
                )
                np.testing.assert_allclose(batch[ii, jj, kk], direct, rtol=2e-10, atol=1e-16)

    np.testing.assert_array_equal(bundle.pericenter_evaluated_mask[0], [True, False])
    np.testing.assert_array_equal(batch[0, 0], batch[0, 1])
    assert not np.allclose(batch[1, 0], batch[1, 1], rtol=1e-6, atol=1e-16)


def test_rebuild_reuses_old_bound_cells_and_computes_newly_exposed_cell(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    config = combined_config(
        source, inclinations=np.array([0.7]), pericenters=None,
        n_yps=4, yp_min=0.1, yp_max=10.0,
    )
    old_path = transfer.compute_combined_transfer(
        config,
        b2b_kernel=lambda **_: (0.02, -0.2, 0.5),
        b2f_kernel=lambda **_: (0.01, -0.15, -0.6),
        gw_loss=lambda *_: -1.0,
    )
    rewrite_bundle_metadata(old_path, continuum_version="legacy")
    old = load_encounter_bundle(old_path)
    np.testing.assert_array_equal(old.computed_mask[0, 0], [True, True, True, False])
    np.testing.assert_array_equal(old.perturbative_valid_mask[0, 0], [True, True, False, False])
    original_hash = sha256(old_path.read_bytes()).hexdigest()
    bound_calls = []

    def recompute_bound(*, yp, **_):
        bound_calls.append(yp)
        return 0.03, -0.3, 0.6

    def new_free(**_):
        return 0.04, -1.2, -0.25

    monkeypatch.setattr(transfer, "resolve_combined_kernels", lambda: (recompute_bound, new_free))
    job = replace(config, results_dir=target, reuse_bound_from=source)
    path = transfer.compute_combined_transfer(job, b2f_kernel=new_free, gw_loss=lambda *_: -1.0)
    rebuilt = load_encounter_bundle(path)
    assert bound_calls == [rebuilt.yp[-1]]
    np.testing.assert_array_equal(rebuilt.perturbative_valid_mask[0, 0], True)
    np.testing.assert_array_equal(rebuilt.energy_b2b[0, 0], [-0.2, -0.2, -0.2, -0.3])
    np.testing.assert_array_equal(rebuilt.energy_b2f[0, 0], -1.2)
    assert rebuilt.metadata["continuum_version"] == transfer.CONTINUUM_VERSION
    assert rebuilt.metadata["bound_source_sha256"] == original_hash
    assert sha256(old_path.read_bytes()).hexdigest() == original_hash

    def unexpected_continuum_call(**_):
        raise AssertionError("a current completed bundle must be reusable")

    assert transfer.compute_combined_transfer(
        job, b2f_kernel=unexpected_continuum_call, gw_loss=lambda *_: -1.0,
    ) == path
    rewrite_bundle_metadata(old_path, comment="a different bound-source archive")
    with pytest.raises(ValueError, match="existing bundle does not match"):
        transfer.compute_combined_transfer(job, b2f_kernel=new_free, gw_loss=lambda *_: -1.0)


def test_combined_restart_rejects_checkpoint_from_previous_continuum(tmp_path):
    config = combined_config(tmp_path)

    def stop_continuum(*, yp, **_):
        if np.isclose(yp, config.yp_min):
            raise RuntimeError("interrupted after first pericenter")
        return 0.01, -0.2, 0.1

    with pytest.raises(RuntimeError, match="interrupted"):
        transfer.compute_combined_transfer(
            config, b2b_kernel=lambda **_: (0.01, -0.1, 0.1),
            b2f_kernel=stop_continuum,
        )
    path = transfer.output_path(config)
    partial = load_encounter_bundle(path, allow_incomplete=True)
    assert not partial.is_complete
    assert partial.metadata["completed_points"] == 1
    rewrite_bundle_metadata(path, continuum_version="legacy")
    with pytest.raises(ValueError, match="existing bundle does not match"):
        transfer.compute_combined_transfer(config)


def test_bound_reuse_adopts_archived_knots_only_for_roundoff(tmp_path, monkeypatch):
    source = combined_config(tmp_path / "source", state=(2, 1, 1), n_yps=5,
                             inclinations=np.array([0.7]), pericenters=None)
    kernel = lambda **_: (0.01, -0.1, 0.1)
    path = transfer.compute_combined_transfer(source, b2b_kernel=kernel, b2f_kernel=kernel)
    original = load_encounter_bundle(path).yp
    local = original.copy()
    local[1] = np.nextafter(local[1], np.inf)
    monkeypatch.setattr(transfer, "yp_grid", lambda config: local.copy())
    target = replace(source, results_dir=tmp_path / "rebuilt", reuse_bound_from=source.results_dir)
    calls = []

    def continuum(*, yp, **_):
        calls.append(yp)
        return 0.03, -0.2, 0.3

    rebuilt = transfer.compute_combined_transfer(target, b2f_kernel=continuum)
    np.testing.assert_array_equal(calls, original)
    np.testing.assert_array_equal(load_encounter_bundle(rebuilt).yp, original)
    transfer.compute_combined_transfer(target, b2f_kernel=continuum)
    assert len(calls) == len(original)
    local[1] += 1e-7
    with pytest.raises(ValueError, match="source grid or settings differ"):
        transfer.compute_combined_transfer(target, b2f_kernel=continuum)


def test_enhancement_rebuild_rejects_older_continuum_output(tmp_path):
    config = combined_config(tmp_path)
    path = transfer.compute_combined_transfer(
        config, b2b_kernel=lambda **_: (0.01, -0.1, 0.1),
        b2f_kernel=lambda **_: (0.01, -0.2, 0.1),
    )
    rewrite_bundle_metadata(path, continuum_version="legacy")
    output = generate_enhancement_table(config.state, config.q, results_dir=tmp_path, num_yp=16)
    assert load_enhancement_table(output).metadata["continuum_version"] == "legacy"
    rewrite_bundle_metadata(path, continuum_version=transfer.CONTINUUM_VERSION)
    with pytest.raises(ValueError, match="incompatible"):
        generate_enhancement_table(config.state, config.q, results_dir=tmp_path, num_yp=16)
    generate_enhancement_table(
        config.state, config.q, results_dir=tmp_path, num_yp=16, overwrite=True,
    )
    assert load_enhancement_table(output).metadata["continuum_version"] == transfer.CONTINUUM_VERSION
