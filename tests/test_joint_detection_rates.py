"""Strict joint mass/q category, batch errors, and historical archive safety."""

import pytest

pytestmark = [pytest.mark.requires_data, pytest.mark.usefixtures("python_rate_kernels")]
import json

import numpy as np
from numba import get_num_threads, set_num_threads
from rate_numerics import seed_monte_carlo

import fast_rates as rates
from cloud_evolution import DEFAULT_CORRECTED_PHYSICS
from detection_scan_summary import (
    JOINT_DETECTION_RATE_FIELDS, build_parser, detection_summary_path, detection_summary_xi_rescale,
    inspect_detection_summary, load_expected_scan_grid, pack_detection_summary, unpack_detection_summary,
    validate_detection_summary_inputs,
)
import run_detection_rate_task as runner


@pytest.fixture(autouse=True)
def deterministic_worker():
    previous = get_num_threads()
    set_num_threads(1)
    seed_monte_carlo(12345)
    yield
    set_num_threads(previous)


@pytest.mark.parametrize('m1,q,included', [
    (60., .2, True), (50., .2, False), (60., .3, False),
    (40., .2, False), (60., .4, False),
])
def test_fixed_binary_joint_cut_and_strict_boundaries(m1, q, included):
    estimate = rates.detection_rate_Mtot_q(
        m1 * (1 + q), q, n=64, n_batches=2,
        detection_volume=False, cloud=False, MBH_MAX=100.,
    )
    assert estimate.mean.acceptance > 0
    for result in (estimate.mean, estimate.batch_std, estimate.stderr):
        for joint, total in zip(JOINT_DETECTION_RATE_FIELDS,
                                ('rate', 'rate_merger', 'acceptance', 'rate_et')):
            assert getattr(result, joint) == (getattr(result, total) if included else 0.)


def test_integrated_joint_rate_and_errors_match_zero_padded_catalog(tmp_path):
    run = rates.detection_run(
        output_dir=tmp_path / 'runs', run_id='joint', n=400, n_batches=4,
        detection_volume=False, cloud=False, MBH_MAX=100., beta=1.,
    )
    samples = run.samples
    mask = samples['valid'].astype(bool) & (samples['M1'] > 50.) & (samples['q'] < .3)
    assert np.any(mask) and np.any(samples['valid'].astype(bool) & ~mask)
    for field, weight in zip(JOINT_DETECTION_RATE_FIELDS,
                             ('detection_weight', 'merger_weight', None,
                              'detection_weight_ET_D')):
        values = mask.astype(float) if weight is None else np.where(mask, samples[weight], 0.)
        batch_means = np.array([values[samples['batch_id'] == i].mean() for i in range(4)])
        np.testing.assert_allclose(getattr(run.estimate.mean, field), values.mean(), rtol=1e-12)
        np.testing.assert_allclose(getattr(run.estimate.batch_std, field),
                                   batch_means.std(ddof=1), rtol=1e-12)
        np.testing.assert_allclose(getattr(run.estimate.stderr, field),
                                   batch_means.std(ddof=1)/2., rtol=1e-12)
    for suffix in ('rate', 'rate_merger', 'acceptance', 'rate_et'):
        joint = getattr(run.estimate.mean, 'm1_gt50_q_lt03_' + suffix)
        assert 0 <= joint <= getattr(run.estimate.mean, 'm1_gt50_' + suffix)
        assert joint <= getattr(run.estimate.mean, 'q_lt03_' + suffix)
    summary = tmp_path / 'joint.npz'
    pack_detection_summary(run.path.parent, summary, expected_count=1, require_joint_fields=True)
    unpack_detection_summary(summary, tmp_path / 'unpacked')
    loaded = rates.load_detection_run(tmp_path / 'unpacked/joint', load_samples=False)
    np.testing.assert_array_equal(loaded.estimate.mean, run.estimate.mean)
    np.testing.assert_array_equal(loaded.estimate.stderr, run.estimate.stderr)


def write_rate_archive(path, fields, *, schema, missing_value=None, detectors=None, parameters=None):
    path.mkdir(parents=True)
    (path / 'metadata.json').write_text(json.dumps({
        'schema_version': schema, 'run_id': path.name,
        'rate_fields': list(fields), 'sample_fields': [],
        'parameters': parameters or {}, 'detector_configuration': detectors or {},
    }))
    values = np.arange(len(fields), dtype=float)
    if missing_value is not None:
        values[-1] = missing_value
    np.savez(path / 'rates.npz', fields=np.array(fields), schema_version=schema,
             mean=values, batch_std=values, stderr=values,
             n_samples=8, n_batches=2, samples_per_batch=4)
    return values


def write_packed_test_rows(path, rows, **headers):
    values = np.ones((len(rows), 1))
    np.savez(path, metadata_json=rows, rate_fields=["rate"], mean=values, stderr=values, **headers)


@pytest.mark.parametrize('schema,length', [(2,21), (3,28), (4,32)])
def test_old_archives_keep_positions_and_unavailable_joint_is_nan(tmp_path, schema, length):
    fields = rates.DetectionRateResult._fields[:length]
    values = write_rate_archive(tmp_path / 'old', fields, schema=schema)
    loaded = rates.load_detection_run(tmp_path / 'old', load_samples=False)
    for result in (loaded.estimate.mean, loaded.estimate.batch_std, loaded.estimate.stderr):
        np.testing.assert_array_equal(result[:length], values)
        assert np.all(np.isnan(result[length:]))
        for field in JOINT_DETECTION_RATE_FIELDS:
            assert np.isnan(getattr(result, field))
    mismatches = runner.existing_run_configuration_mismatches(
        loaded.metadata, n_samples=8, n_batches=2, detector='aLIGO_O4',
        mtot_source_max=250., dl2_mtot_z_max=400.,
    )
    assert 'schema_version' in mismatches
    with pytest.raises(ValueError, match='missing joint fields'):
        pack_detection_summary(tmp_path, tmp_path / 'bad.npz', require_joint_fields=True)


def test_schema_five_load_keeps_joint_fields_and_original_version(tmp_path):
    path = tmp_path / "joint"
    values = write_rate_archive(path, rates.DetectionRateResult._fields, schema=5)
    loaded = rates.load_detection_run(path, load_samples=False)
    assert loaded.metadata["source_schema_version"] == 5
    for result in (loaded.estimate.mean, loaded.estimate.batch_std, loaded.estimate.stderr):
        np.testing.assert_array_equal(result, values)
    assert "schema_version" in runner.existing_run_configuration_mismatches(
        loaded.metadata, n_samples=8, n_batches=2, detector="aLIGO_O4",
        mtot_source_max=250., dl2_mtot_z_max=400.,
    )


def test_schema_positions_and_joint_pack_validation(tmp_path):
    assert len(rates.LEGACY_DETECTION_RATE_FIELDS) == 21
    assert len(rates.PRE_Q_LT05_DETECTION_RATE_FIELDS) == 28
    assert len(rates.PRE_JOINT_DETECTION_RATE_FIELDS) == 32
    assert rates.DetectionRateResult._fields[28:32] == (
        'q_lt05_rate', 'q_lt05_rate_merger', 'q_lt05_acceptance', 'q_lt05_rate_et')
    assert rates.DetectionRateResult._fields[32:] == JOINT_DETECTION_RATE_FIELDS
    write_rate_archive(tmp_path / 'bad', rates.DetectionRateResult._fields,
                       schema=5, missing_value=np.nan)
    with pytest.raises(ValueError, match='nonfinite joint fields'):
        pack_detection_summary(tmp_path, tmp_path / 'bad.npz', require_joint_fields=True)
    (tmp_path / 'bad/rates.npz').unlink()
    with pytest.raises(ValueError, match='incomplete'):
        pack_detection_summary(tmp_path, tmp_path / 'bad.npz', require_joint_fields=True)
    args = build_parser().parse_args(['pack', str(tmp_path), '--require-joint-fields'])
    assert args.require_joint_fields


def test_packing_accepts_older_kernel_metadata_but_rejects_historical_capture(tmp_path):
    for name in ("current", "archived"):
        write_rate_archive(tmp_path / name, rates.DetectionRateResult._fields,
                           schema=rates.DETECTION_RUN_SCHEMA_VERSION)
    path = tmp_path / "archived" / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata.setdefault("parameters", {})["legacy_cloud_wbar"] = False
    path.write_text(json.dumps(metadata))
    pack_detection_summary(tmp_path, tmp_path / "combined.npz", expected_count=2)
    metadata["parameters"]["legacy_cloud_wbar"] = True
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Historical S-table"):
        pack_detection_summary(tmp_path, tmp_path / "invalid.npz", expected_count=2)


def test_cannot_pack_mixed_dual_detector_fallback_versions(tmp_path):
    paths = [tmp_path / name for name in ("first", "second")]
    for path in paths:
        write_rate_archive(path, rates.DetectionRateResult._fields,
                           schema=rates.DETECTION_RUN_SCHEMA_VERSION)
    output = tmp_path / "combined.npz"
    for i, path in enumerate(paths):
        metadata_path = path / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["detector_configuration"] = {"detector": "aLIGO_O4", "et_detector": "ET_D"}
        if i:
            metadata["detector_configuration"]["detector_fallback_version"] = (
                runner.DETECTOR_FALLBACK_VERSION
            )
        metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="mixed rate/population/detector models"):
        pack_detection_summary(tmp_path, output, require_joint_fields=True)
    first = paths[0] / "metadata.json"
    metadata = json.loads(first.read_text())
    metadata["detector_configuration"]["detector_fallback_version"] = runner.DETECTOR_FALLBACK_VERSION
    first.write_text(json.dumps(metadata))
    pack_detection_summary(tmp_path, output, expected_count=2, require_joint_fields=True)
    assert output.is_file()


@pytest.mark.parametrize("changed,field", [
    ({"detector": "aLIGO_DESIGN"}, "detector"),
    ({"require_p_low": False}, "require_p_low"),
    ({"probability_threshold": 0.05}, "probability_threshold"),
])
def test_cannot_pack_mixed_primary_detectors_or_probability_cuts(tmp_path, changed, field):
    selection = {"detector": "aLIGO_O4", "require_p_low": True, "probability_threshold": 0.1}
    for name, settings in (("first", selection), ("second", selection | changed)):
        write_rate_archive(tmp_path / name, rates.DetectionRateResult._fields,
                           schema=rates.DETECTION_RUN_SCHEMA_VERSION, detectors=settings)
    with pytest.raises(ValueError, match=rf"mixed detector or probability selection.*{field}"):
        pack_detection_summary(tmp_path, tmp_path / "combined.npz")


def test_disabled_probability_threshold_is_inactive_during_packing(tmp_path):
    output = tmp_path / "combined.npz"
    for name, threshold in (("first", 0.1), ("second", 0.05)):
        write_rate_archive(
            tmp_path / name, rates.DetectionRateResult._fields, schema=rates.DETECTION_RUN_SCHEMA_VERSION,
            detectors={"detector": "aLIGO_O4"},
            parameters={"require_p_low": False, "probability_threshold": threshold},
        )
    pack_detection_summary(tmp_path, output)
    validate_detection_summary_inputs(output, provenance={}, selection={
        "detector": "aLIGO_O4", "require_p_low": False, "probability_threshold": None,
    })
    with pytest.raises(ValueError, match="require_p_low"):
        validate_detection_summary_inputs(output, provenance={}, selection={"require_p_low": True})


def test_cannot_pack_conflicting_probability_cut_metadata(tmp_path):
    write_rate_archive(
        tmp_path / "conflict", rates.DetectionRateResult._fields, schema=rates.DETECTION_RUN_SCHEMA_VERSION,
        detectors={"require_p_low": True, "probability_threshold": 0.2},
        parameters={"require_p_low": True, "probability_threshold": 0.1},
    )
    with pytest.raises(ValueError, match="Conflicting probability_threshold"):
        pack_detection_summary(tmp_path, tmp_path / "combined.npz")


@pytest.mark.parametrize("header", [None, "{}", "[]"])
def test_rebuilt_summary_requires_complete_input_record(tmp_path, header):
    output = tmp_path / "summary.npz"
    row = json.dumps({"detector_configuration": REBUILT_INPUTS})
    headers = {} if header is None else {"input_provenance_json": header}
    write_packed_test_rows(output, [row], **headers)
    with pytest.raises(ValueError, match="input_provenance_json"):
        validate_detection_summary_inputs(output, provenance=REBUILT_INPUTS, selection={})


def test_archived_summary_checks_all_rows_and_accepts_legacy_fingerprint_names(tmp_path):
    output = tmp_path / "legacy.npz"
    provenance = {"cloud_qc_table_sha256": "qc", "kernel_fingerprint_sha256": "kernel"}
    selection = {"detector": "aLIGO_O4", "require_p_low": True, "probability_threshold": 0.1}
    metadata = {
        "detector_configuration": {"detector": "aLIGO_O4", "qc_sha256": "qc", "angular_kernel_sha256": "kernel"},
        "parameters": {"require_p_low": True, "probability_threshold": 0.1},
    }
    write_packed_test_rows(output, [json.dumps(metadata)] * 2)
    assert validate_detection_summary_inputs(output, provenance=provenance, selection=selection) == output
    changed = {**metadata, "parameters": {"require_p_low": True, "probability_threshold": 0.05}}
    write_packed_test_rows(output, [json.dumps(metadata), json.dumps(changed)])
    with pytest.raises(ValueError, match="probability_threshold"):
        validate_detection_summary_inputs(output, provenance=provenance, selection=selection)
    with pytest.raises(ValueError, match="kernel_fingerprint_sha256"):
        validate_detection_summary_inputs(output, provenance={"kernel_fingerprint_sha256": "other"}, selection={})


REBUILT_INPUTS = {
    "cloud_qc_table_sha256": "a" * 64,
    "cloud_qc_reader_version": 5,
    "cloud_qc_model": "legacy",
    "cloud_qc_model_version": 2,
    "kernel_fingerprint_sha256": "b" * 64,
    "kernel_continuum_version": runner.REBUILT_CONTINUUM_VERSION,
}


CORRECTED_INPUTS = {
    "cloud_qc_table_sha256": "a" * 64,
    "cloud_qc_reader_version": 5,
    "cloud_qc_model": "corrected",
    "cloud_qc_model_version": 5,
    "cloud_qc_physics": DEFAULT_CORRECTED_PHYSICS,
    "auger_channels_sha256": runner.REBUILT_AUGER_CHANNELS_SHA256,
    "kernel_fingerprint_sha256": "b" * 64,
    "kernel_continuum_version": runner.REBUILT_CONTINUUM_VERSION,
}


@pytest.mark.parametrize("changed", [
    {"cloud_qc_physics": DEFAULT_CORRECTED_PHYSICS | {"gw_model": "mass_quadrupole"}},
    {"auger_channels_sha256": "e" * 64},
    {"cloud_qc_table_sha256": "c" * 64},
    {"kernel_fingerprint_sha256": "d" * 64},
    {"cloud_qc_model": "other"},
    {"cloud_qc_model_version": 3},
    {"cloud_qc_reader_version": 3},
    {"cloud_qc_model": None, "cloud_qc_model_version": None,
     "kernel_continuum_version": None},
])
def test_cannot_pack_mixed_cloud_inputs(tmp_path, changed):
    for name, inputs in (("first", CORRECTED_INPUTS), ("second", CORRECTED_INPUTS | changed)):
        write_rate_archive(tmp_path / name, rates.DetectionRateResult._fields,
                           schema=rates.DETECTION_RUN_SCHEMA_VERSION, detectors=inputs)
    output = tmp_path / "combined.npz"
    with pytest.raises(ValueError, match=r"mixed cloud-input provenance.*" + next(iter(changed))):
        pack_detection_summary(tmp_path, output, require_joint_fields=True)
    assert not output.exists()


@pytest.mark.parametrize("inputs", [{}, REBUILT_INPUTS, CORRECTED_INPUTS])
def test_packed_cloud_input_metadata_round_trips(tmp_path, capsys, inputs):
    for name in ("first", "second"):
        write_rate_archive(tmp_path / name, rates.DetectionRateResult._fields,
                           schema=rates.DETECTION_RUN_SCHEMA_VERSION, detectors=inputs)
    # Compression should accept a maximum-length destination name.
    output = tmp_path / ("s" * 251 + ".npz")
    pack_detection_summary(tmp_path, output, expected_count=2, require_joint_fields=True)
    with np.load(output, allow_pickle=False) as saved:
        assert json.loads(saved["input_provenance_json"].item()) == inputs
    inspect_detection_summary(output)
    if inputs:
        assert inputs["kernel_fingerprint_sha256"] in capsys.readouterr().out
    unpack_detection_summary(output, tmp_path / "unpacked")
    metadata = json.loads((tmp_path / "unpacked/first/metadata.json").read_text())
    assert metadata["detector_configuration"] == inputs


@pytest.mark.parametrize("field,stale_value", [
    ("cloud_qc_model_version", 3),
    ("cloud_qc_reader_version", 3),
    ("cloud_qc_model", None),
])
def test_rate_notebook_rejects_stale_packed_provenance(tmp_path, field, stale_value):
    output = tmp_path / "summary.npz"
    selection = {"detector": "aLIGO_O4", "require_p_low": True, "probability_threshold": 0.1}
    kwargs = dict(paths={"fiducial": output}, thresholds={"fiducial": 0.1}, provenance=REBUILT_INPUTS)
    metadata = {"detector_configuration": REBUILT_INPUTS | selection}
    write_packed_test_rows(output, [json.dumps(metadata)], input_provenance_json=json.dumps(REBUILT_INPUTS),
                           rate_selection_json=json.dumps(selection))
    assert detection_summary_path("fiducial", **kwargs) == output
    stale = REBUILT_INPUTS | {field: stale_value}
    write_packed_test_rows(output, [json.dumps(metadata)], input_provenance_json=json.dumps(stale),
                           rate_selection_json=json.dumps(selection))
    with pytest.raises(ValueError, match=field):
        detection_summary_path("fiducial", **kwargs)


@pytest.mark.parametrize("section,field,changed", [
    ("parameters", "p0", 0.7), ("parameters", "xi", 5.),
    ("parameters", "BH_age_min_yr", 1e6), ("detector_configuration", "Mtot_source_min_Msun", 20.),
])
def test_rate_summary_rejects_mixed_fixed_settings(tmp_path, section, field, changed):
    archive = tmp_path / "old-summary.npz"
    rows = []
    for index, f_gev in enumerate((1e15, 1e19)):
        params = dict(MBH_MIN=5., MBH_MAX=100., beta=1., mu=1e-13, cloud_f_GeV=f_gev,
                      xi=3., p0=.3, BH_age_min_yr=1e8)
        detectors = dict(Mtot_source_min_Msun=8.)
        if index:
            (params if section == "parameters" else detectors)[field] = changed
        run = tmp_path / f"run{index}"
        write_rate_archive(run, rates.DetectionRateResult._fields, schema=rates.DETECTION_RUN_SCHEMA_VERSION,
                           parameters=params, detectors=detectors)
        rows.append((run / "metadata.json").read_text())
    with pytest.raises(ValueError, match=rf"mixed.*{section}\.{field}"):
        pack_detection_summary(tmp_path, archive, expected_count=2, require_joint_fields=True)
    write_packed_test_rows(archive, rows, input_provenance_json="{}", rate_selection_json="{}")
    with pytest.raises(ValueError, match=rf"mixed.*{section}\.{field}"):
        validate_detection_summary_inputs(archive, provenance={}, selection={})


@pytest.mark.parametrize("second_f,match", [(1e15, "duplicate detection scan coordinate"),
                                           (2e15, "off-axis")])
def test_requested_coordinates_cannot_be_replaced_to_match_count(tmp_path, second_f, match):
    for name, f_gev in (("first", 1e15), ("second", second_f)):
        write_rate_archive(tmp_path / name, rates.DetectionRateResult._fields,
                           schema=rates.DETECTION_RUN_SCHEMA_VERSION,
                           parameters=dict(MBH_MIN=5., MBH_MAX=100., beta=1., mu=1e-13, cloud_f_GeV=f_gev))
    grid = dict(schema=1, bh_dists=[[5., 100., 1.]], f_GeV=[1e15, 1e19], mu=[1e-13])
    with pytest.raises(ValueError, match=match):
        pack_detection_summary(tmp_path, tmp_path / "summary.npz", expected_count=2, expected_grid=grid)


def test_packed_summary_validates_expected_settings_grid_and_xi(tmp_path):
    archive = tmp_path / "summary.npz"
    rows = []
    for f_gev in (1e15, 1e19):
        rows.append(json.dumps(dict(parameters=dict(MBH_MIN=5., MBH_MAX=100., beta=1., mu=1e-13,
                                                   cloud_f_GeV=f_gev, p0=.7, xi=5.))))
    write_packed_test_rows(archive, rows)
    grid = dict(schema=1, bh_dists=[[5., 100., 1.]], f_GeV=[1e15, 1e19], mu=[1e-13],
                parameters={"p0": .7})
    assert validate_detection_summary_inputs(archive, provenance={}, selection={}, expected_grid=grid) == archive
    assert detection_summary_xi_rescale(archive, 7.5) == 1.5
    with pytest.raises(ValueError, match=r"parameters\.p0"):
        validate_detection_summary_inputs(archive, provenance={}, selection={},
                                          expected_grid=grid | {"parameters": {"p0": .3}})
    write_packed_test_rows(archive, rows[:1])
    with pytest.raises(ValueError, match="incomplete"):
        validate_detection_summary_inputs(archive, provenance={}, selection={}, expected_grid=grid)
    write_packed_test_rows(archive, [row.replace('"xi": 5.0', '"xi": 0.0') for row in rows])
    with pytest.raises(ValueError, match="zero saved xi"):
        detection_summary_xi_rescale(archive, 7.5)


def test_partial_scan_manifest_defines_and_preserves_exact_task_prefix(tmp_path):
    grid = dict(schema=1, total_tasks=3, bh_dists=[[5., 100., 1.]],
                f_GeV=[1e19, 1e15], mu=[1e-14, 1e-13], parameters={"xi": 3.})
    directory = tmp_path / "runs"
    for i, (f_gev, mu) in enumerate(((1e19, 1e-14), (1e19, 1e-13), (1e15, 1e-14))):
        write_rate_archive(directory / f"run{i}", rates.DetectionRateResult._fields,
                           schema=rates.DETECTION_RUN_SCHEMA_VERSION,
                           parameters=dict(MBH_MIN=5., MBH_MAX=100., beta=1., mu=mu,
                                           cloud_f_GeV=f_gev, xi=3.))
    summary = tmp_path / "summary.npz"
    pack_detection_summary(directory, summary, expected_count=3, require_joint_fields=True, expected_grid=grid)
    with np.load(summary, allow_pickle=False) as archive:
        assert json.loads(archive["scan_grid_json"].item()) == grid
    assert validate_detection_summary_inputs(summary, provenance={}, selection={}) == summary


def test_detector_pin_is_bound_to_plan_bytes_and_retained_in_packed_summary(tmp_path):
    from hashlib import sha256

    digest = "c" * 64
    grid = dict(schema=1, detector_tables_pin_required=True,
                bh_dists=[[5., 100., 1.]], f_GeV=[1e19], mu=[1e-13])
    plan = tmp_path / "scan_plan.json"
    plan.write_text(json.dumps(grid))
    with pytest.raises(FileNotFoundError, match="missing detector-table pin"):
        load_expected_scan_grid(plan)
    pin = plan.with_suffix(".detectors.json")
    pin_payload = dict(schema=1, scan_plan_sha256=sha256(plan.read_bytes()).hexdigest(),
                       detector_tables_sha256=digest)
    pin.write_text(json.dumps(pin_payload | {"detector_tables_sha256": "invalid"}))
    with pytest.raises(ValueError, match="invalid detector-table pin"):
        load_expected_scan_grid(plan)
    pin.write_text(json.dumps(pin_payload))
    verified = load_expected_scan_grid(plan)
    assert verified["detector_configuration"]["detector_tables_sha256"] == digest
    plan.write_text(plan.read_text() + "\n")
    with pytest.raises(ValueError, match="different scan plan bytes"):
        load_expected_scan_grid(plan)

    directory = tmp_path / "runs"
    write_rate_archive(
        directory / "ok", rates.DetectionRateResult._fields, schema=rates.DETECTION_RUN_SCHEMA_VERSION,
        parameters=dict(MBH_MIN=5., MBH_MAX=100., beta=1., mu=1e-13, cloud_f_GeV=1e19),
        detectors={"detector_tables_sha256": digest},
    )
    output = tmp_path / "summary.npz"
    with pytest.raises(ValueError, match="lacks a verified detector-table digest"):
        pack_detection_summary(directory, output, expected_grid=grid)
    pack_detection_summary(directory, output, expected_grid=verified)
    with np.load(output, allow_pickle=False) as archive:
        assert json.loads(archive["scan_grid_json"].item()) == verified
        assert json.loads(archive["input_provenance_json"].item())["detector_tables_sha256"] == digest
        payload = {name: archive[name] for name in archive.files}
    validate_detection_summary_inputs(output, provenance={"detector_tables_sha256": digest}, selection={})
    np.savez(output, **(payload | {"samples_per_batch": [3]}))
    with pytest.raises(ValueError, match="inconsistent scan sample and batch counts"):
        validate_detection_summary_inputs(output, provenance={}, selection={})

    rates_path = directory / "ok/rates.npz"
    with np.load(rates_path, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    np.savez(rates_path, **(payload | {"n_samples": 8.}))
    with pytest.raises(ValueError, match="invalid scan rate counter n_samples"):
        pack_detection_summary(directory, output, expected_grid=verified)


@pytest.mark.parametrize("source_kind", ["packed", "directory"])
def test_f_scan_preserves_distinct_cases_with_close_betas(tmp_path, source_kind):
    from plot_rates import load_detection_run_f_scan_cases

    betas = (1., 1.000001)
    runs = tmp_path / "runs"
    fields = rates.DetectionRateResult._fields
    for index, beta in enumerate(betas):
        run = runs / f"case-{index}"
        values = write_rate_archive(
            run, fields, schema=rates.DETECTION_RUN_SCHEMA_VERSION,
            parameters=dict(MBH_MIN=5., MBH_MAX=100., beta=beta, mu=1e-13, cloud_f_GeV=1e19),
        )
        path = run / "rates.npz"
        with np.load(path, allow_pickle=False) as saved:
            payload = {name: saved[name] for name in saved.files}
        values[fields.index("q_lt03_rate")] = index + 1
        np.savez(path, **(payload | {"mean": values}))
    archive = tmp_path / "cases.npz"
    grid = dict(schema=1, bh_dists=[[5., 100., beta] for beta in betas], f_GeV=[1e19], mu=[1e-13])
    pack_detection_summary(runs, archive, require_joint_fields=True, expected_grid=grid)
    got = load_detection_run_f_scan_cases(
        archive if source_kind == "packed" else runs,
        fields=("q_lt03_rate",), require_complete=True,
    )
    assert len(got) == 2
    assert "beta=1$" in next(iter(got))
    assert any("beta=1.000001$" in label for label in got)
    assert {case["metadata"]["parameters"]["beta"]: case["q_lt03_rate"].item() for case in got.values()} == {
        1.: 1., 1.000001: 2.,
    }


@pytest.mark.parametrize("corruption,error", [
    ({"mean": [[np.nan]]}, "nonfinite or negative"),
    ({"batch_std": [[-1.]]}, "nonfinite or negative"),
    ({"stderr": [[0., 1.]]}, "invalid stderr shape"),
    ({"rate_fields": ["rate", "rate"]}, "unique names"),
    ({"input_provenance_json": json.dumps({"cloud_qc_table_sha256": "wrong"})}, "cloud_qc_table_sha256"),
    ({"rate_selection_json": json.dumps({"detector": "ET_D"})}, "selected rate inputs or cuts"),
])
def test_notebook_and_plot_reader_both_fail_closed_on_invalid_summary(tmp_path, corruption, error):
    from plot_rates import load_detection_run_f_scan_cases

    path = tmp_path / "archive.npz"
    metadata = dict(
        parameters=dict(MBH_MIN=5., MBH_MAX=100., beta=1., mu=1e-13, cloud_f_GeV=1e19),
        detector_configuration=dict(detector="aLIGO_O4", cloud_qc_table_sha256="right"),
    )
    valid = dict(metadata_json=[json.dumps(metadata)], rate_fields=["rate"], mean=[[1.]], stderr=[[0.]])
    np.savez(path, **(valid | corruption))
    with pytest.raises(ValueError, match=error):
        validate_detection_summary_inputs(path, provenance={}, selection={})
    with pytest.raises(ValueError, match=error):
        load_detection_run_f_scan_cases(path, fields=("rate",))


def test_historical_archive_accepts_only_optional_missing_columns(tmp_path):
    from plot_rates import load_detection_run_f_scan_cases

    path = tmp_path / "archive.npz"
    parameters = dict(MBH_MIN=5., MBH_MAX=100., beta=1., mu=1e-13, cloud_f_GeV=1e19)
    detectors = dict(detector="aLIGO_O4", et_detector="none", et_columns_active=False)
    fields = ("rate", "acceptance", "rate_et")
    values = [[1., np.nan, np.nan]]
    grid = dict(schema=1, bh_dists=[[5., 100., 1.]], f_GeV=[1e19], mu=[1e-13])

    def write(configuration, **extra):
        row = dict(parameters=parameters, detector_configuration=configuration)
        np.savez(path, metadata_json=[json.dumps(row)], rate_fields=fields,
                 mean=values, stderr=values, **extra)

    write(detectors)
    validate_detection_summary_inputs(path, provenance={}, selection={}, expected_grid=grid)
    case, = load_detection_run_f_scan_cases(path, fields=("rate",), require_complete=True).values()
    assert case["rate"].item() == 1.
    with pytest.raises(ValueError, match="inactive"):
        load_detection_run_f_scan_cases(path, fields=("rate_et",))

    write(detectors | dict(et_detector="ET_D", et_columns_active=True))
    with pytest.raises(ValueError, match="nonfinite or negative"):
        validate_detection_summary_inputs(path, provenance={}, selection={})
    write(detectors, scan_grid_json=json.dumps(grid))
    with pytest.raises(ValueError, match="nonfinite or negative"):
        validate_detection_summary_inputs(path, provenance={}, selection={})


@pytest.mark.parametrize("source_kind", ["packed", "directory"])
@pytest.mark.parametrize("settings,detector_params,et_field", [
    ({"detector": "O4", "et_detector": "none", "et_columns_active": False}, {}, None),
    ({"detector": "O4", "et_detector": "ET-D", "et_columns_active": False}, {}, None),
    ({"detector": "O4", "et_detector": "ET-D", "active_detectors": ["O4"]}, {}, None),
    ({"detector": "O4", "et_detector": "ET-D", "et_columns_active": True}, {}, "eccentric_rate_et"),
    ({"detector": "ET-D", "et_detector": "none", "et_columns_active": False}, {}, "eccentric_rate"),
    ({}, {"detector": "O4", "detector_et": "ET-D"}, "eccentric_rate_et"),
    ({}, {"detector": "ET-D"}, "eccentric_rate"),
])
def test_et_rate_requests_use_active_detector_metadata(tmp_path, source_kind, settings, detector_params, et_field):
    from plot_rates import load_detection_run_f_scan_cases

    schema = rates.DETECTION_RUN_SCHEMA_VERSION
    fields = rates.DetectionRateResult._fields
    directory = tmp_path / "runs"
    values = write_rate_archive(directory / "first", fields, schema=schema, detectors=settings,
                                parameters=dict(MBH_MIN=5., MBH_MAX=100., beta=1., mu=1e-13,
                                                cloud_f_GeV=1e19, **detector_params))
    archive = tmp_path / "summary.npz"
    pack_detection_summary(directory, archive, expected_count=1)
    source = archive if source_kind == "packed" else directory
    if settings.get("detector", detector_params.get("detector")) == "O4":
        cases = load_detection_run_f_scan_cases(source, fields=("e_rate",), rate_detector="o4")
        assert next(iter(cases.values()))["e_rate"].item() == values[fields.index("eccentric_rate")]
    for field, detector in (("e_rate", "ET"), ("e_rate_et", "O4")):
        if et_field is None:
            with pytest.raises(ValueError, match="ET_D is inactive"):
                load_detection_run_f_scan_cases(source, fields=(field,), rate_detector=detector)
        else:
            cases = load_detection_run_f_scan_cases(source, fields=(field,), rate_detector=detector)
            assert next(iter(cases.values()))[field].item() == values[fields.index(et_field)]


def test_out_of_mass_range_returns_current_zero_schema():
    estimate = rates.detection_rate_Mtot_q(
        240., .2, n=4, n_batches=2, detection_volume=False,
        cloud=False, MBH_MAX=100.,
    )
    assert len(estimate.mean) == 36
    np.testing.assert_array_equal(estimate.mean, np.zeros(36))
