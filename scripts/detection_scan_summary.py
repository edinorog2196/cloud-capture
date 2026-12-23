#!/usr/bin/env python3
"""Pack and unpack many detection-rate run folders into one summary NPZ.

Cluster runs write one directory per grid point, usually containing
``metadata.json`` and ``rates.npz``.  This utility collects those lightweight
files into one portable archive, without including large ``samples.npz`` event
catalogs.  After unpacking locally, existing plotting code can keep using
``load_detection_run(..., load_samples=False)`` on the reconstructed folders.

Examples:
    On the cluster:

        python detection_scan_summary.py pack detection_run_1M detection_scan_summary_1M.npz

    On the laptop:

        python detection_scan_summary.py unpack detection_scan_summary_1M.npz detection_run_1M
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import re
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from itertools import islice, product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

if __package__:
    from .data_io import SCAN_GRID_SHA256, RELEASE_GRID_SHA256
else:
    from data_io import SCAN_GRID_SHA256, RELEASE_GRID_SHA256


def validate_xi_rescale(xi_rescale: float = 1.0) -> float:
    """Validate a finite, non-negative multiplier applied after calculation."""
    try:
        if np.ndim(xi_rescale) != 0:
            raise ValueError
        factor = float(xi_rescale)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("xi_rescale must be a finite, non-negative scalar") from exc
    if not np.isfinite(factor) or factor < 0.0:
        raise ValueError("xi_rescale must be a finite, non-negative scalar")
    return factor


def is_detection_rate_field(field: str) -> bool:
    """Identify rate fields (including aliases), excluding acceptance fractions."""
    return field in {"rate", "rate_merger", "rate_et"} or field.endswith(
        ("_rate", "_rate_merger", "_rate_et")
    )


def rescale_detection_rate_values(
    fields: tuple[str, ...] | list[str], values: Any, xi_rescale: float = 1.0,
) -> np.ndarray:
    """Copy and scale rate means or standard errors along the last array axis.

    R_new = s R_saved and SE_new = s SE_saved, with nonnegative
    s = xi_new/xi_saved for a change in the scatter enhancement. Both the
    intrinsic and detected rates are linear in xi by Khalaf et al. (arXiv:2609.12052v1),
    Eqs. (S57)-(S59).

    Acceptance fractions, their uncertainties, and missing-value NaNs are
    preserved. This works with current and historical rate-field layouts.
    """
    factor = validate_xi_rescale(xi_rescale)
    result = np.array(values, dtype=float, copy=True)
    if result.ndim == 0 or result.shape[-1] != len(fields):
        raise ValueError("rate values must have one last-axis entry per field")
    if factor != 1.0:
        mask = np.asarray([is_detection_rate_field(str(field)) for field in fields])
        result[..., mask] *= factor
    return result


def rescale_detection_metadata(
    metadata: dict[str, Any], xi_rescale: float = 1.0,
) -> dict[str, Any]:
    """Record an in-memory correction without changing the saved parameters.

    xi_eff = xi_saved product_j s_j for successive rescalings s_j.
    The scatter factor in Khalaf et al. (arXiv:2609.12052v1), Eqs. (S57)-(S58),
    multiplies the host-integrated rate.

    ``xi_rescale`` records the cumulative multiplier; ``xi_effective`` is
    included when the original ``parameters['xi']`` is known. Repeated explicit
    corrections multiply, while the default factor one does nothing.
    """
    factor = validate_xi_rescale(xi_rescale)
    result = deepcopy(metadata)
    if factor == 1.0:
        return result
    cumulative = validate_xi_rescale(result.get("xi_rescale", 1.0)) * factor
    result["xi_rescale"] = validate_xi_rescale(cumulative)
    saved_xi = result.get("parameters", {}).get("xi")
    if saved_xi is not None:
        result["xi_effective"] = float(saved_xi) * cumulative
    return result


JOINT_DETECTION_RATE_FIELDS = (
    "m1_gt50_q_lt03_rate",
    "m1_gt50_q_lt03_rate_merger",
    "m1_gt50_q_lt03_acceptance",
    "m1_gt50_q_lt03_rate_et",
)


RATE_ARRAY_NAMES = (
    "mean",
    "batch_std",
    "stderr",
)
RATE_SCALAR_NAMES = (
    "schema_version",
    "n_samples",
    "n_batches",
    "samples_per_batch",
)
INPUT_PROVENANCE_FIELDS = (
    "cloud_qc_table_sha256",
    "cloud_qc_reader_version",
    "cloud_qc_model",
    "cloud_qc_model_version",
    "cloud_qc_physics",
    "auger_channels_sha256",
    "kernel_fingerprint_sha256",
    "kernel_continuum_version",
    "detector_tables_sha256",
)
LEGACY_PROVENANCE_NAMES = {
    "cloud_qc_table_sha256": "qc_sha256",
    "kernel_fingerprint_sha256": "angular_kernel_sha256",
}

SCAN_COORDINATE_NAMES = {"MBH_MIN", "MBH_MAX", "beta", "mu", "cloud_f_GeV", "f_GeV", "f"}
SCAN_MODEL_FIELDS = (
    "rate_model_version", "population_model_version", "detector_model_version",
    "population_mass_convention", "eccentricity_frequency_convention",
    "cloud_missing_data_policy", "cloud_response_q_policy",
)


def _run_input_provenance(metadata: dict[str, Any]) -> dict[str, Any]:
    detectors = metadata.get("detector_configuration", {})
    provenance = {}
    for name in INPUT_PROVENANCE_FIELDS:
        legacy_name = LEGACY_PROVENANCE_NAMES.get(name)
        legacy_value = detectors.get(legacy_name) if legacy_name else None
        value = detectors.get(name)
        if value is not None and legacy_value is not None and value != legacy_value:
            raise ValueError(f"Conflicting input provenance settings {name} and {legacy_name}")
        if value is None:
            value = legacy_value
        if value is not None:
            provenance[name] = value
    return provenance


def _rate_selection(metadata: dict[str, Any], path: Path) -> dict[str, Any]:
    """Read the detector and active probability cut from one saved rate run."""
    detectors = metadata.get("detector_configuration", {})
    parameters = metadata.get("parameters", {})
    cut = parameters.get("require_p_low", detectors.get("require_p_low"))
    threshold = parameters.get("probability_threshold", detectors.get("probability_threshold"))
    if cut is not None and not isinstance(cut, bool):
        raise ValueError(f"Invalid require_p_low setting: {path}")
    if "require_p_low" in detectors and detectors["require_p_low"] != cut:
        raise ValueError(f"Conflicting require_p_low settings: {path}")
    if cut:
        if "probability_threshold" in detectors and detectors["probability_threshold"] != threshold:
            raise ValueError(f"Conflicting probability_threshold settings: {path}")
        if not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
            raise ValueError(f"Missing or invalid active probability_threshold: {path}")
    return {
        "detector": detectors.get("detector"),
        "et_detector": detectors.get("et_detector"),
        "require_p_low": cut,
        "probability_threshold": threshold if cut else None,
    }


def _fixed_scan_metadata(metadata: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    parameters = {key: value for key, value in metadata.get("parameters", {}).items()
                  if key not in SCAN_COORDINATE_NAMES}
    # Released kernel runs explicitly stored the retired S-table switch as false.
    if parameters.pop("legacy_cloud_wbar", False) is not False:
        raise ValueError("Historical S-table runs cannot be combined with enhancement kernels")
    detectors = dict(metadata.get("detector_configuration", {}))
    for key in (*INPUT_PROVENANCE_FIELDS, *LEGACY_PROVENANCE_NAMES.values(), *selection):
        detectors.pop(key, None)
    for key in ("require_p_low", "probability_threshold"):
        parameters.pop(key, None)
    if selection["et_detector"] in (None, "none", selection["detector"]):
        detectors.pop("detector_fallback_version", None)
    return {
        **{key: metadata.get(key) for key in SCAN_MODEL_FIELDS},
        **{f"parameters.{key}": value for key, value in parameters.items()},
        **{f"detector_configuration.{key}": value for key, value in detectors.items()},
    }


def detection_scan_coordinate(metadata: dict[str, Any]) -> tuple[float | None, float, float, float, float] | None:
    """Read (MBH_MIN, MBH_MAX, beta, f [GeV], mu [eV]) from a scan row."""
    params = metadata.get("parameters", {})
    f_gev = params.get("cloud_f_GeV", params.get("f_GeV", params.get("f")))
    if params.get("mu") is None or f_gev is None or not {"MBH_MAX", "beta"} <= params.keys():
        return None
    coord = (params.get("MBH_MIN"), params["MBH_MAX"], params["beta"], f_gev, params["mu"])
    try:
        mbh_min = None if coord[0] is None else float(coord[0])
        mbh_max, beta, f_gev, mu = map(float, coord[1:])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid scan coordinate {coord}") from exc
    if (not all(np.isfinite(value) for value in (mbh_max, beta, mu))
            or not f_gev > 0 or min(mbh_max, mu) <= 0
            or (mbh_min is not None and (not np.isfinite(mbh_min) or not 0 < mbh_min <= mbh_max))):
        raise ValueError(f"invalid scan coordinate {coord}")
    return mbh_min, mbh_max, beta, f_gev, mu


def _expected_scan_coordinates(grid: dict[str, Any]) -> set[tuple[float, ...]]:
    if grid.get("schema") != 1:
        raise ValueError("expected detection scan grid must have schema 1")
    cases = [tuple(map(float, case)) for case in grid["bh_dists"]]
    fs, mus = [float(f) for f in grid["f_GeV"]], [float(mu) for mu in grid["mu"]]
    count = grid.get("total_tasks", len(cases) * len(fs) * len(mus))
    if not isinstance(count, int) or not 0 < count <= len(cases) * len(fs) * len(mus):
        raise ValueError("invalid expected detection scan task count")
    if (any(len(case) != 3 for case in cases) or len(set(cases)) != len(cases)
            or len(set(fs)) != len(fs) or len(set(mus)) != len(mus)):
        raise ValueError("malformed or duplicate coordinates in expected detection scan grid")
    return {(*case, f, mu) for case, f, mu in islice(product(cases, fs, mus), count)}


def _detector_pin_required(grid: dict[str, Any]) -> bool:
    if not isinstance(grid, dict):
        raise ValueError("expected scan grid must be a JSON object")
    required = grid.get("detector_tables_pin_required", False)
    if not isinstance(required, bool):
        raise ValueError("detector_tables_pin_required must be a boolean")
    return required


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def load_expected_scan_grid(path: Path) -> dict[str, Any]:
    """Load the submission manifest and verify its required detector-table pin."""
    data = path.read_bytes()
    grid = json.loads(data)
    if not _detector_pin_required(grid):
        return grid
    pin_path = path.with_suffix(".detectors.json")
    if not pin_path.is_file():
        raise FileNotFoundError(f"{path}: missing detector-table pin {pin_path}")
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    if not isinstance(pin, dict):
        raise ValueError(f"{pin_path}: invalid detector-table pin")
    digest = pin.get("detector_tables_sha256")
    if type(pin.get("schema")) is not int or pin["schema"] != 1 or not _valid_sha256(digest):
        raise ValueError(f"{pin_path}: invalid detector-table pin")
    if pin.get("scan_plan_sha256") != sha256(data).hexdigest():
        raise ValueError(f"{pin_path}: detector-table pin belongs to different scan plan bytes")
    detector_configuration = grid.setdefault("detector_configuration", {})
    if not isinstance(detector_configuration, dict):
        raise ValueError(f"{path}: detector_configuration must be a JSON object")
    if detector_configuration.get("detector_tables_sha256", digest) != digest:
        raise ValueError(f"{pin_path}: detector-table pin conflicts with the scan plan")
    detector_configuration["detector_tables_sha256"] = digest
    return grid


def _check_coordinate_set(actual, expected, path: Path) -> None:
    if actual == expected:
        return
    # NumPy may round logarithmically spaced coordinates differently across platforms.
    if (len(actual) == len(expected) and all(coord[0] is not None for coord in actual)
            and np.allclose(sorted(actual), sorted(expected), rtol=1e-12, atol=0.0)):
        return
    raise ValueError(
        f"{path}: incomplete or off-axis detection scan grid "
        f"({len(expected - actual)} missing, {len(actual - expected)} unexpected)"
    )


def validate_detection_scan_metadata(
    rows: list[dict[str, Any]], path: Path, *, expected_grid: dict[str, Any] | None = None,
    require_complete: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check common rate settings and the identity and coverage of run coordinates."""
    if not rows:
        raise ValueError(f"{path}: no detection run metadata")
    if expected_grid is not None and _detector_pin_required(expected_grid):
        digest = expected_grid.get("detector_configuration", {}).get("detector_tables_sha256")
        if not _valid_sha256(digest):
            raise ValueError(f"{path}: expected grid lacks a verified detector-table digest")
    selection = _rate_selection(rows[0], path)
    provenance = _run_input_provenance(rows[0])
    fixed = _fixed_scan_metadata(rows[0], selection)
    coords = set()
    run_ids = set()
    missing_coords = 0
    for metadata in rows:
        run_id = metadata.get("run_id")
        label = f"{path} ({run_id})" if run_id is not None else str(path)
        parameters = metadata.get("parameters", {})
        detectors = metadata.get("detector_configuration", {})
        for name, alias in (("p0", "mass_segregation_p0"), ("xi", "variance_correction_xi"),
                            ("r_max_model", "r_max_model"), ("r_infl_A", "r_infl_A"), ("r_infl_B", "r_infl_B"),
                            ("spin_distribution", "spin_distribution"), ("gaussian_spin_mean", "gaussian_spin_mean"),
                            ("gaussian_spin_sigma", "gaussian_spin_sigma"),
                            ("BH_age_min_yr", "BH_age_min_yr"), ("BH_age_max_yr", "BH_age_max_yr"),
                            ("cosmological_volume", "cosmological_volume")):
            if name in parameters and alias in detectors and parameters[name] != detectors[alias]:
                raise ValueError(f"{label}: conflicting parameters.{name} and detector_configuration.{alias}")
        for actual, reference, kind in (
            (_rate_selection(metadata, path), selection, "detector or probability selection"),
            (_run_input_provenance(metadata), provenance, "cloud-input provenance"),
            (_fixed_scan_metadata(metadata, selection), fixed, "rate/population/detector models or settings"),
        ):
            if actual != reference:
                changed = sorted(key for key in actual.keys() | reference.keys()
                                 if key not in actual or key not in reference or actual[key] != reference[key])
                raise ValueError(f"Cannot combine mixed {kind} ({', '.join(changed)}): {label}")
        if expected_grid is not None:
            for section in ("parameters", "detector_configuration", "metadata"):
                actual = metadata if section == "metadata" else metadata.get(section, {})
                for key, value in expected_grid.get(section, {}).items():
                    if key not in actual or actual[key] != value:
                        raise ValueError(
                            f"{label}: {section}.{key} is {actual.get(key)!r}, expected {value!r}"
                        )
        if run_id is not None:
            if run_id in run_ids:
                raise ValueError(f"{path}: duplicate detection run ID {run_id}")
            run_ids.add(run_id)
        coord = detection_scan_coordinate(metadata)
        if coord is None:
            missing_coords += 1
        elif coord in coords:
            raise ValueError(f"{label}: duplicate detection scan coordinate {coord}")
        else:
            coords.add(coord)

    if missing_coords and (coords or expected_grid is not None):
        raise ValueError(f"{path}: {missing_coords} detection scan rows lack coordinates")
    if expected_grid is not None:
        _check_coordinate_set(coords, _expected_scan_coordinates(expected_grid), path)
    elif require_complete and coords:
        cases = {coord[:3] for coord in coords}
        fs = {coord[3] for coord in coords}
        mus = {coord[4] for coord in coords}
        expected = {(*case, f, mu) for case, f, mu in product(cases, fs, mus)}
        _check_coordinate_set(coords, expected, path)
    return provenance, selection


def _checked_rate_fields(values, path: Path) -> tuple[str, ...]:
    names = np.asarray(values, dtype=str)
    if names.ndim != 1 or not names.size or len(set(names)) != names.size:
        raise ValueError(f"{path}: rate fields must be a nonempty vector of unique names")
    return tuple(names)


def _historical_missing_fields(rate_fields, metadata: dict[str, Any]) -> np.ndarray:
    """Identify optional diagnostics and explicitly inactive detector columns."""
    detectors = metadata.get("detector_configuration", {})
    secondary = detectors.get("et_detector")
    inactive_et = (
        detectors.get("et_columns_active") is False
        or ("et_detector" in detectors and str(secondary).strip().lower() == "none")
    )
    return np.array([
        field not in JOINT_DETECTION_RATE_FIELDS
        and ((field == "acceptance" or field.endswith("_acceptance"))
             or (inactive_et and (field == "rate_et" or field.endswith("_rate_et"))))
        for field in rate_fields
    ], dtype=bool)


def _checked_rate_array(
    values, shape: tuple[int, ...], name: str, path: Path, *, allowed_missing=None,
) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if data.shape != shape:
        raise ValueError(f"{path}: invalid {name} shape {data.shape}, expected {shape}")
    invalid = ~np.isfinite(data) | (data < 0)
    if allowed_missing is not None:
        invalid &= ~(np.isnan(data) & allowed_missing)
    if np.any(invalid):
        raise ValueError(f"{path}: {name} contains nonfinite or negative rate values")
    return data


def _validate_planned_rate_counts(counts, rows, rate_fields, path: Path) -> None:
    for name in RATE_SCALAR_NAMES:
        if name not in counts:
            raise ValueError(f"{path}: missing scan rate counter {name}")
        values = np.asarray(counts[name])
        if (values.shape != (len(rows),) or not np.issubdtype(values.dtype, np.integer)
                or np.any(values <= 0)):
            raise ValueError(f"{path}: invalid scan rate counter {name}")
    n_samples = np.asarray(counts["n_samples"])
    n_batches = np.asarray(counts["n_batches"])
    if (np.any(n_samples % n_batches != 0)
            or np.any(n_samples // n_batches != counts["samples_per_batch"])):
        raise ValueError(f"{path}: inconsistent scan sample and batch counts")
    for i, row in enumerate(rows):
        parameters = row.get("parameters", {})
        for name, declared in (("schema_version", row.get("schema_version")),
                               ("n_samples", parameters.get("n")),
                               ("n_batches", parameters.get("n_batches"))):
            if declared is not None and counts[name][i] != declared:
                raise ValueError(f"{path}: {name} disagrees with metadata in row {i}")
        fields = row.get("rate_fields")
        if fields is not None and tuple(fields) != rate_fields:
            raise ValueError(f"{path}: rate fields disagree with metadata in row {i}")


def _scan_inputs_for_release(path, wanted, recorded):
    """Match only pinned reference summaries to the metadata-only grid repack.

    Keep the scan's original provenance intact. New runs and all other archives
    must match the selected grid byte for byte.
    """
    if (wanted.get("cloud_qc_table_sha256") != RELEASE_GRID_SHA256
            or recorded.get("cloud_qc_table_sha256") != SCAN_GRID_SHA256
            or recorded.get("cloud_qc_model") != "legacy"
            or recorded.get("cloud_qc_model_version") != 2):
        return wanted
    pins = Path(__file__).resolve().parents[1] / "data/production/rates.sha256"
    path = Path(path)
    if pins.is_file():
        from hashlib import file_digest
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if f"{digest}  {path.name}" in pins.read_text().splitlines():
            return dict(wanted, cloud_qc_table_sha256=SCAN_GRID_SHA256)
    return wanted


def read_detection_summary(
    path: Path, *, provenance: dict[str, Any] | None = None,
    selection: dict[str, Any] | None = None, expected_grid: dict[str, Any] | None = None,
    require_complete: bool = False,
) -> tuple[list[dict[str, Any]], tuple[str, ...], np.ndarray, np.ndarray]:
    """Read model rates after checking the packed data and per-run metadata."""
    with np.load(path, allow_pickle=False) as archive:
        missing = {"metadata_json", "rate_fields", "mean", "stderr"} - set(archive.files)
        if missing:
            raise ValueError(f"{path}: missing summary arrays {sorted(missing)}")
        metadata_rows = [json.loads(row) for row in archive["metadata_json"]]
        if not metadata_rows:
            raise ValueError(f"{path}: no detection run metadata")
        stored_grid = json.loads(archive["scan_grid_json"].item()) if "scan_grid_json" in archive else None
        row_inputs = _run_input_provenance(metadata_rows[0])
        pinned_plan = any(grid is not None and _detector_pin_required(grid)
                          for grid in (stored_grid, expected_grid))
        # Historical scans can be checked against the hashes in each row.
        # A rebuilt scan must also carry the packer's independent input record.
        rebuilt = any("cloud_qc_model" in inputs or "kernel_continuum_version" in inputs
                      for inputs in (row_inputs, provenance or {}))
        if (rebuilt or pinned_plan) and "input_provenance_json" not in archive:
            raise ValueError(f"{path}: missing input_provenance_json for a rebuilt or planned scan")
        for entry, wanted, actual in (
            ("input_provenance_json", _scan_inputs_for_release(path, provenance or {}, row_inputs), row_inputs),
            ("rate_selection_json", selection or {}, _rate_selection(metadata_rows[0], path)),
        ):
            declared = json.loads(archive[entry].item()) if entry in archive else actual
            if not isinstance(declared, dict):
                raise ValueError(f"{path}: invalid {entry}, expected an object")
            if entry == "input_provenance_json" and (rebuilt or pinned_plan):
                omitted = actual.keys() - declared.keys()
                if omitted:
                    raise ValueError(f"{path}: incomplete {entry}, missing {sorted(omitted)}")
            mismatches = ", ".join(sorted({
                name for name, expected in wanted.items() if name not in actual or actual[name] != expected
            } | {
                name for name, value in declared.items() if name not in actual or actual[name] != value
            }))
            if mismatches:
                raise ValueError(f"{path} does not match the selected rate inputs or cuts ({mismatches})")
        rate_fields = _checked_rate_fields(archive["rate_fields"], path)
        shape = (len(metadata_rows), len(rate_fields))
        allowed_missing = None
        if stored_grid is None and not pinned_plan:
            allowed_missing = np.stack([_historical_missing_fields(rate_fields, row) for row in metadata_rows])
        mean = _checked_rate_array(archive["mean"], shape, "mean", path, allowed_missing=allowed_missing)
        stderr = _checked_rate_array(archive["stderr"], shape, "stderr", path, allowed_missing=allowed_missing)
        if "batch_std" in archive:
            _checked_rate_array(archive["batch_std"], shape, "batch_std", path, allowed_missing=allowed_missing)
        elif pinned_plan:
            raise ValueError(f"{path}: missing batch_std in planned summary")
        if pinned_plan:
            counts = {name: archive[name] for name in RATE_SCALAR_NAMES if name in archive}
            _validate_planned_rate_counts(counts, metadata_rows, rate_fields, path)
    grid = stored_grid if stored_grid is not None else expected_grid
    validate_detection_scan_metadata(metadata_rows, path, expected_grid=grid,
                                     require_complete=require_complete)
    if stored_grid is not None and expected_grid is not None and stored_grid != expected_grid:
        validate_detection_scan_metadata(metadata_rows, path, expected_grid=expected_grid)
    return metadata_rows, rate_fields, mean, stderr


def validate_detection_summary_inputs(
    path: Path, *, provenance: dict[str, Any], selection: dict[str, Any],
    expected_grid: dict[str, Any] | None = None,
) -> Path:
    """Check the packed archive before using the selected scan in a notebook."""
    read_detection_summary(path, provenance=provenance, selection=selection,
                           expected_grid=expected_grid, require_complete=True)
    return path


@lru_cache(maxsize=32)
def _checked_detection_summary_path(path, detector, threshold, provenance_json, grid_json, stat_key):
    return validate_detection_summary_inputs(
        path, provenance=json.loads(provenance_json),
        selection={"detector": detector, "require_p_low": threshold is not None,
                   "probability_threshold": threshold},
        expected_grid=json.loads(grid_json),
    )


def _file_stat_key(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size


def detection_summary_path(
    case: str, *, paths: dict[str, Path], thresholds: dict[str, float | None],
    provenance: dict[str, Any], detector: str = "aLIGO_O4",
    expected_grids: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Resolve a configured scan and verify its archive before plotting."""
    path = Path(paths[case]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Pack the {case} scan for the selected inputs or set SUMMARIES[{case!r}]: {path}")
    return _checked_detection_summary_path(
        path, detector, thresholds[case], json.dumps(provenance, sort_keys=True),
        json.dumps(None if expected_grids is None else expected_grids[case], sort_keys=True),
        _file_stat_key(path),
    )


@lru_cache(maxsize=32)
def _saved_detection_summary_xi(path: Path, stat_key: tuple[int, int, int, int]) -> float:
    with np.load(path, allow_pickle=False) as archive:
        rows = [json.loads(row) for row in archive["metadata_json"]]
    values = set()
    for row in rows:
        param = row.get("parameters", {}).get("xi")
        detector = row.get("detector_configuration", {}).get("variance_correction_xi")
        if param is not None and detector is not None and param != detector:
            raise ValueError(f"{path}: conflicting saved xi settings")
        xi = validate_xi_rescale(param if param is not None else detector)
        if xi <= 0.0:
            raise ValueError(f"{path}: cannot normalize rates with zero saved xi")
        values.add(xi)
    if len(values) != 1:
        raise ValueError(f"{path}: expected one common saved xi, found {sorted(values)}")
    return values.pop()


def detection_summary_xi_rescale(path: Path, target_xi: float) -> float:
    """Return xi_target / xi_saved for a uniformly normalized packed scan."""
    target_xi = validate_xi_rescale(target_xi)
    path = Path(path).resolve()
    return validate_xi_rescale(target_xi / _saved_detection_summary_xi(path, _file_stat_key(path)))


def _run_sort_key(metadata_path: Path) -> tuple[str, str]:
    """Sort runs by run_id when available, otherwise by relative path."""

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return str(metadata.get("run_id", "")), str(metadata_path.parent)
    except json.JSONDecodeError:
        return "", str(metadata_path.parent)


def _load_one_rate_file(path: Path) -> dict[str, np.ndarray]:
    """Load the small arrays saved in one ``rates.npz`` file."""

    with np.load(path, allow_pickle=False) as archive:
        required = {"fields", *RATE_ARRAY_NAMES, *RATE_SCALAR_NAMES}
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"{path} is missing arrays: {missing}")
        return {name: np.asarray(archive[name]) for name in archive.files}


def _portable_metadata(value: Any, project_root: Path) -> Any:
    """Remove machine locations/contact emails from exported metadata.

    Paths inside the project become project-relative; external absolute paths
    retain only their basename. Numerical values and input hashes are unchanged.
    The original run metadata is never modified.
    """
    if isinstance(value, dict):
        return {key: _portable_metadata(item, project_root) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable_metadata(item, project_root) for item in value]
    if isinstance(value, str):
        if Path(value).is_absolute():
            try:
                value = Path(value).relative_to(project_root).as_posix()
            except ValueError:
                value = Path(value).name
        # Paths can also appear inside free-text notes or commands.
        value = value.replace(str(project_root) + "/", "")
        value = re.sub(r"/(?:Users/[^/\s]+|home/(?:data/)?[^/\s]+)/", "<HOME>/", value)
        return re.sub(r"[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}", "redacted@example.invalid", value)
    return value


def pack_detection_summary(
    runs_dir: Path,
    output_file: Path,
    *,
    expected_count: int | None = None,
    compressed: bool = True,
    require_joint_fields: bool = False,
    expected_grid: dict[str, Any] | None = None,
) -> None:
    """Pack rates from one cloud-input configuration with portable metadata.

    Exported paths are relative to the nearest project root (``pyproject.toml``),
    or basenames for external files. Input fingerprints, detectors, and the
    fixed rate settings must agree across runs. When supplied, the expected
    grid defines the exact set of completed tasks and their fixed settings.
    """

    runs_dir = runs_dir.expanduser().resolve()
    output_file = output_file.expanduser().resolve()
    if not runs_dir.is_dir():
        raise FileNotFoundError(runs_dir)
    project_root = next(
        (path for path in (runs_dir, *runs_dir.parents) if (path / "pyproject.toml").is_file()),
        runs_dir.parent,
    )

    metadata_paths = sorted(
        runs_dir.glob("*/metadata.json"),
        key=_run_sort_key,
    )
    if not metadata_paths:
        raise FileNotFoundError(f"no metadata.json files found in {runs_dir}")
    pinned_plan = expected_grid is not None and _detector_pin_required(expected_grid)

    run_relpaths: list[str] = []
    run_ids: list[str] = []
    metadata_json: list[str] = []
    metadata_rows: list[dict[str, Any]] = []
    arrays: dict[str, list[np.ndarray]] = {name: [] for name in RATE_ARRAY_NAMES}
    scalars: dict[str, list[int]] = {name: [] for name in RATE_SCALAR_NAMES}
    rate_fields: np.ndarray | None = None
    skipped_missing_rates = 0

    for metadata_path in metadata_paths:
        run_dir = metadata_path.parent
        rates_path = run_dir / "rates.npz"
        if not rates_path.is_file():
            if require_joint_fields or expected_grid is not None:
                raise ValueError(f"detection scan is incomplete: missing {rates_path}")
            skipped_missing_rates += 1
            continue

        metadata_text = metadata_path.read_text(encoding="utf-8")
        metadata = json.loads(metadata_text)
        rate_data = _load_one_rate_file(rates_path)

        fields = np.asarray(rate_data["fields"])
        names = _checked_rate_fields(fields, rates_path)
        if require_joint_fields:
            missing = set(JOINT_DETECTION_RATE_FIELDS) - set(names)
            if missing:
                raise ValueError(f"{rates_path}: missing joint fields {sorted(missing)}")
            joint_indices = [names.index(field) for field in JOINT_DETECTION_RATE_FIELDS]
            for name in RATE_ARRAY_NAMES:
                values = np.asarray(rate_data[name], dtype=float)
                if values.shape != (len(names),):
                    raise ValueError(f"{rates_path}: invalid {name} shape {values.shape}")
                if not np.all(np.isfinite(values[joint_indices])):
                    raise ValueError(f"{rates_path}: nonfinite joint fields in {name}")
        if rate_fields is None:
            rate_fields = fields
        elif not np.array_equal(rate_fields, fields):
            raise ValueError(f"rate fields in {rates_path} do not match previous runs")

        run_relpaths.append(str(run_dir.relative_to(runs_dir)))
        run_ids.append(str(metadata.get("run_id", run_dir.name)))
        metadata_rows.append(metadata)
        metadata_json.append(json.dumps(_portable_metadata(metadata, project_root), sort_keys=True))
        allowed_missing = None
        if expected_grid is None and not require_joint_fields:
            allowed_missing = _historical_missing_fields(names, metadata)
        for name in RATE_ARRAY_NAMES:
            arrays[name].append(_checked_rate_array(
                rate_data[name], (len(names),), name, rates_path, allowed_missing=allowed_missing,
            ))
        for name in RATE_SCALAR_NAMES:
            value = np.asarray(rate_data[name])
            if pinned_plan and (value.ndim != 0 or not np.issubdtype(value.dtype, np.integer)):
                raise ValueError(f"{rates_path}: invalid scan rate counter {name}")
            scalars[name].append(int(value.item()))

    n_runs = len(run_relpaths)
    if n_runs == 0:
        raise FileNotFoundError(f"no completed rates.npz files found in {runs_dir}")
    if expected_count is not None and n_runs != expected_count:
        raise RuntimeError(f"packed {n_runs} runs, expected {expected_count}")
    if rate_fields is None:
        raise RuntimeError("internal error: no rate fields were loaded")
    if len(set(run_ids)) != n_runs:
        raise ValueError(f"{runs_dir}: duplicate detection run ID")
    input_provenance, rate_selection = validate_detection_scan_metadata(
        metadata_rows, runs_dir, expected_grid=expected_grid, require_complete=require_joint_fields,
    )
    if pinned_plan:
        _validate_planned_rate_counts(scalars, metadata_rows, tuple(rate_fields.astype(str)), runs_dir)

    archive: dict[str, Any] = {
        "summary_schema_version": np.asarray(1, dtype=np.int64),
        "created_utc": np.asarray(datetime.now(timezone.utc).isoformat()),
        "source_runs_dir": np.asarray(_portable_metadata(str(runs_dir), project_root)),
        "run_relpaths": np.asarray(run_relpaths),
        "run_ids": np.asarray(run_ids),
        "metadata_json": np.asarray(metadata_json),
        "input_provenance_json": np.asarray(json.dumps(
            _portable_metadata(input_provenance, project_root), sort_keys=True,
        )),
        "rate_selection_json": np.asarray(json.dumps(rate_selection, sort_keys=True)),
        "rate_fields": rate_fields,
        "skipped_missing_rates": np.asarray(skipped_missing_rates, dtype=np.int64),
    }
    if expected_grid is not None:
        archive["scan_grid_json"] = np.asarray(json.dumps(expected_grid, sort_keys=True))
    for name, values in arrays.items():
        archive[name] = np.vstack(values)
    for name, values in scalars.items():
        archive[name] = np.asarray(values, dtype=np.int64)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    saver = np.savez_compressed if compressed else np.savez
    with TemporaryDirectory(prefix=".rate-summary-", dir=output_file.parent) as directory:
        temporary_file = Path(directory) / "summary.npz"
        saver(temporary_file, **archive)
        temporary_file.replace(output_file)
    print(f"packed {n_runs} runs into {output_file}")
    if skipped_missing_rates:
        print(f"skipped {skipped_missing_rates} folders with metadata.json but no rates.npz")
    print(f"archive size: {output_file.stat().st_size / 1_000_000:.2f} MB")


def unpack_detection_summary(
    summary_file: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> None:
    """Recreate run folders containing ``metadata.json`` and ``rates.npz``."""

    summary_file = summary_file.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not summary_file.is_file():
        raise FileNotFoundError(summary_file)

    with np.load(summary_file, allow_pickle=False) as archive:
        run_relpaths = [str(value) for value in archive["run_relpaths"]]
        metadata_json = [str(value) for value in archive["metadata_json"]]
        rate_fields = np.asarray(archive["rate_fields"])
        rate_arrays = {name: np.asarray(archive[name]) for name in RATE_ARRAY_NAMES}
        rate_scalars = {name: np.asarray(archive[name]) for name in RATE_SCALAR_NAMES}

    output_dir.mkdir(parents=True, exist_ok=True)
    for index, relpath in enumerate(run_relpaths):
        run_dir = output_dir / relpath
        metadata_path = run_dir / "metadata.json"
        rates_path = run_dir / "rates.npz"
        if (metadata_path.exists() or rates_path.exists()) and not overwrite:
            raise FileExistsError(
                f"{run_dir} already contains summary files; pass --overwrite"
            )

        run_dir.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(metadata_json[index], encoding="utf-8")
        np.savez(
            rates_path,
            fields=rate_fields,
            mean=rate_arrays["mean"][index],
            batch_std=rate_arrays["batch_std"][index],
            stderr=rate_arrays["stderr"][index],
            schema_version=np.asarray(rate_scalars["schema_version"][index], dtype=np.int64),
            n_samples=np.asarray(rate_scalars["n_samples"][index], dtype=np.int64),
            n_batches=np.asarray(rate_scalars["n_batches"][index], dtype=np.int64),
            samples_per_batch=np.asarray(
                rate_scalars["samples_per_batch"][index], dtype=np.int64
            ),
        )

    print(f"unpacked {len(run_relpaths)} runs into {output_dir}")
    print("Use load_detection_run(..., load_samples=False) for these summaries.")


def inspect_detection_summary(summary_file: Path) -> None:
    """Print a compact summary of one packed scan archive."""

    summary_file = summary_file.expanduser().resolve()
    with np.load(summary_file, allow_pickle=False) as archive:
        n_runs = len(archive["run_relpaths"])
        fields = [str(value) for value in archive["rate_fields"]]
        skipped = int(np.asarray(archive["skipped_missing_rates"]).item())
        source = str(np.asarray(archive["source_runs_dir"]).item())
        provenance = archive["input_provenance_json"].item() if "input_provenance_json" in archive else None
        selection = archive["rate_selection_json"].item() if "rate_selection_json" in archive else None
    print(f"file: {summary_file}")
    print(f"runs: {n_runs}")
    print(f"source: {source}")
    if provenance and provenance != "{}":
        print(f"rate inputs: {provenance}")
    elif provenance is None:
        print("Historical summary without input_provenance_json. Use for archived comparisons only.")
    else:
        print("Rate input provenance was not recorded.")
    if selection:
        print(f"rate selection: {selection}")
    print(f"rate fields: {', '.join(fields)}")
    if skipped:
        print(f"skipped missing rates: {skipped}")


def build_parser() -> argparse.ArgumentParser:
    r"""Build the pack, unpack, and inspect CLI with integrity-check options."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    pack_parser = subparsers.add_parser("pack", help="pack run folders into one NPZ")
    pack_parser.add_argument("runs_dir", type=Path, help="directory containing run folders")
    pack_parser.add_argument(
        "output_file",
        nargs="?",
        default=Path("detection_scan_summary_1M.npz"),
        type=Path,
        help="output summary NPZ",
    )
    pack_parser.add_argument(
        "--expected-count",
        type=int,
        default=None,
        help="fail unless exactly this many completed runs are packed",
    )
    pack_parser.add_argument(
        "--require-joint-fields",
        action="store_true",
        help="reject missing/incomplete or nonfinite M1>50 and q<0.3 joint results",
    )
    pack_parser.add_argument(
        "--expected-grid-file", type=Path,
        help="scan manifest with the requested task coordinates and fixed settings",
    )
    pack_parser.add_argument(
        "--no-compress",
        action="store_true",
        help="use plain np.savez instead of np.savez_compressed",
    )

    unpack_parser = subparsers.add_parser("unpack", help="unpack one summary NPZ")
    unpack_parser.add_argument("summary_file", type=Path, help="summary NPZ from pack")
    unpack_parser.add_argument(
        "output_dir",
        nargs="?",
        default=Path("detection_run_1M"),
        type=Path,
        help="destination directory for reconstructed run folders",
    )
    unpack_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing metadata.json/rates.npz files",
    )

    inspect_parser = subparsers.add_parser("inspect", help="inspect a summary NPZ")
    inspect_parser.add_argument("summary_file", type=Path, help="summary NPZ from pack")
    return parser


def main() -> None:
    r"""Parse the CLI and pack, unpack, or inspect a detection-summary archive."""
    args = build_parser().parse_args()
    if args.command == "pack":
        expected_grid = (load_expected_scan_grid(args.expected_grid_file)
                         if args.expected_grid_file is not None else None)
        pack_detection_summary(
            args.runs_dir,
            args.output_file,
            expected_count=args.expected_count,
            compressed=not args.no_compress,
            require_joint_fields=args.require_joint_fields,
            expected_grid=expected_grid,
        )
    elif args.command == "unpack":
        unpack_detection_summary(
            args.summary_file,
            args.output_dir,
            overwrite=args.overwrite,
        )
    elif args.command == "inspect":
        inspect_detection_summary(args.summary_file)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
