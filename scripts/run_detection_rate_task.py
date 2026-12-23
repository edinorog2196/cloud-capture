#!/usr/bin/env python3
"""Run one cloud detection-rate grid point for a Slurm array.

This is the cluster-friendly version of the rate-generation loop in
``notebooks/rate_analysis.ipynb``.  One process computes one
``(BH population, f_GeV, mu)`` point and saves only ``rates.npz`` plus
``metadata.json``.  It intentionally does not save ``samples.npz``.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from time import perf_counter
from typing import Any

import numpy as np

if __package__:
    from .data_io import CONTINUUM_VERSION as REBUILT_CONTINUUM_VERSION, RESPONSE_LIBRARY
    from .data_io import discover_enhancement_tables, file_sha256, load_enhancement_table
    from .fast_rates import (
        RATE_MODEL_VERSION,
        DETECTOR_MODEL_VERSION,
        POPULATION_MODEL_VERSION,
        prepare_population,
        POPULATION_MASS_CONVENTION,
        BH_AGE_MAX_YR_DEFAULT,
        BH_AGE_MIN_YR_DEFAULT,
        BH_AGE_LOG_UNIFORM,
        BH_AGE_YR_DEFAULT,
        BH_age_distribution_tag,
        DETECTION_RUN_SCHEMA_VERSION,
        ET_D_DL2_MTOT_Z_MAX_DEFAULT,
        MASS_SEGREGATION_P0_DEFAULT,
        RATE_XI_DEFAULT,
        R_INFL_A_DEFAULT,
        R_INFL_B_DEFAULT,
        R_MAX_MODEL_DEFAULT,
        GAUSSIAN_SPIN_MEAN_DEFAULT,
        GAUSSIAN_SPIN_SIGMA_DEFAULT,
        SPIN_DISTRIBUTION_DEFAULT,
        DetectionRateResult,
        _atomic_save_npz,
        _format_run_parameter,
        _serialize_run_parameter,
        dL2_tabulation_path,
        detection_rate_tot,
        detection_run_id,
        get_dL2_tabulation,
        get_Vdet_cosmo_tabulation,
        load_detection_run,
        normalize_detector_name,
        prepare_cloud_choice_tab_data,
        prepare_cloud_qc_tab_data,
        default_rate_cloud_qc_table_path,
        CLOUD_QC_READER_VERSION,
        Vdet_cosmo_tabulation_path,
    )
else:
    from data_io import CONTINUUM_VERSION as REBUILT_CONTINUUM_VERSION, RESPONSE_LIBRARY
    from data_io import discover_enhancement_tables, file_sha256, load_enhancement_table
    from fast_rates import (
        RATE_MODEL_VERSION,
        DETECTOR_MODEL_VERSION,
        POPULATION_MODEL_VERSION,
        prepare_population,
        POPULATION_MASS_CONVENTION,
        BH_AGE_MAX_YR_DEFAULT,
        BH_AGE_MIN_YR_DEFAULT,
        BH_AGE_LOG_UNIFORM,
        BH_AGE_YR_DEFAULT,
        BH_age_distribution_tag,
        DETECTION_RUN_SCHEMA_VERSION,
        ET_D_DL2_MTOT_Z_MAX_DEFAULT,
        MASS_SEGREGATION_P0_DEFAULT,
        RATE_XI_DEFAULT,
        R_INFL_A_DEFAULT,
        R_INFL_B_DEFAULT,
        R_MAX_MODEL_DEFAULT,
        GAUSSIAN_SPIN_MEAN_DEFAULT,
        GAUSSIAN_SPIN_SIGMA_DEFAULT,
        SPIN_DISTRIBUTION_DEFAULT,
        DetectionRateResult,
        _atomic_save_npz,
        _format_run_parameter,
        _serialize_run_parameter,
        dL2_tabulation_path,
        detection_rate_tot,
        detection_run_id,
        get_dL2_tabulation,
        get_Vdet_cosmo_tabulation,
        load_detection_run,
        normalize_detector_name,
        prepare_cloud_choice_tab_data,
        prepare_cloud_qc_tab_data,
        default_rate_cloud_qc_table_path,
        CLOUD_QC_READER_VERSION,
        Vdet_cosmo_tabulation_path,
    )


DETECTOR_FALLBACK_VERSION = "detector_specific_asd_v1"

DEFAULT_BH_DISTS = (
    (5.0, 100.0, 0.50),
    (5.0, 100.0, 1.00),
    (5.0, 100.0, 1.50),
)
REQUIRED_OMEGA_KERNEL_Q = (0.001, 0.01, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
REQUIRED_OMEGA_GRID = np.arange(8, dtype=float) * np.pi / 4.0
REBUILT_QC_VERSIONS = {"legacy": 2, "corrected": 5}
REBUILT_QC_TAGS = {
    model: f"qc{prefix}{REBUILT_QC_VERSIONS[model]}cv2"
    for model, prefix in (("legacy", "l"), ("corrected", "a"))
}
# Released Auger v8 channel-cache fingerprint from data/input/manifest.json.
REBUILT_AUGER_CHANNELS_SHA256 = "45848770eda2bd0c3bc28a54eaba5f9d1aa21ccd22ce0baa64a92603f903666b"


def _validate_corrected_qc_physics(manifest: dict[str, Any], path: Path) -> dict[str, Any]:
    if __package__:
        from .cloud_evolution import DEFAULT_CORRECTED_PHYSICS
    else:
        from cloud_evolution import DEFAULT_CORRECTED_PHYSICS

    if manifest.get("auger_channels_sha256") != REBUILT_AUGER_CHANNELS_SHA256:
        raise ValueError(f"{path} does not pin the released Auger v8 channel checksum")
    if manifest.get("physics") != DEFAULT_CORRECTED_PHYSICS:
        version = REBUILT_QC_VERSIONS["corrected"]
        raise ValueError(f"{path} does not declare the corrected v{version} production physics")
    return {
        "auger_channels_sha256": manifest["auger_channels_sha256"],
        "cloud_qc_physics": manifest["physics"],
    }


def rebuilt_qc_provenance(path: Path) -> dict[str, Any]:
    """Read versioned QC input metadata for notebook and local rate runs."""
    with np.load(path, allow_pickle=False) as data:
        if "cloud_model" not in data:
            return {}
        model = str(data["cloud_model"])
        if model == "historical":
            return {}
        if model not in REBUILT_QC_VERSIONS:
            raise ValueError(f"Unsupported cloud model {model!r} in {path}")
        version = REBUILT_QC_VERSIONS[model]
        if "cloud_model_version" not in data or int(data["cloud_model_version"]) != version:
            raise ValueError(f"Select a rebuilt {model} v{version} cloud table: {path}")
        provenance = {
            "cloud_qc_model": model,
            "cloud_qc_model_version": version,
            "kernel_continuum_version": REBUILT_CONTINUUM_VERSION,
        }
        if model == "corrected":
            manifest = json.loads(str(data["manifest_json"])) if "manifest_json" in data else {}
            provenance.update(_validate_corrected_qc_physics(manifest, path))
    return provenance


def rebuilt_qc_filename(model: str) -> str:
    """Return the production filename shared by plots and rate scans."""
    if model not in REBUILT_QC_VERSIONS:
        raise ValueError(f"Unsupported rebuilt cloud model {model!r}")
    return f"qc_table_alpha_f_chi_{model}_v{REBUILT_QC_VERSIONS[model]}.npz"


def notebook_rate_provenance(qc: Path, responses: Path, *, historical: bool = False,
                             expected_model: str | None = None) -> dict:
    """Check the notebook's chosen grid and response library against the rate inputs."""
    rebuilt = rebuilt_qc_provenance(qc)
    actual_model = rebuilt.get("cloud_qc_model", "historical")
    if expected_model is not None and actual_model != expected_model:
        raise ValueError(f"Selected {expected_model} but {qc} contains {actual_model} data")
    if historical:
        if rebuilt:
            raise ValueError("A rebuilt grid requires regular-wave responses. Set HISTORICAL=False.")
        digest = file_sha256(qc)
    elif rebuilt:
        digest = validate_rebuilt_qc_table(qc, rebuilt["cloud_qc_model"])
    else:
        raise ValueError("Choose a rebuilt grid or set HISTORICAL=True for archived inputs.")
    return {
        "cloud_qc_table_sha256": digest,
        "kernel_fingerprint_sha256": validate_omega_kernel_grid(
            responses, continuum_version=REBUILT_CONTINUUM_VERSION if rebuilt else None,
        ),
        **rebuilt,
        **({"cloud_qc_reader_version": CLOUD_QC_READER_VERSION} if rebuilt else {}),
    }


def rate_summary_inputs(directory: Path, qc_tag: str, summary_cases: dict) -> tuple[dict, dict, dict]:
    """Return standard suite filenames, probability cuts and expected grids by case."""
    summary_prefix = "det_run_summary_normv2_snr4_poprasskazov_T12_k0p00286_stategw_only_qnearest_1M_O4"
    thresholds = {case: settings.get("threshold", 0.1) for case, settings in summary_cases.items()}
    paths = {}
    grids = {}
    for case, settings in summary_cases.items():
        threshold = thresholds[case]
        probability_tag = "plownone" if threshold is None else f"plow{threshold:g}".replace(".", "p")
        mmax = settings.get("mmax", 100)
        p0 = settings.get("p0", 0.5)
        p0_tag = f"p0{p0:g}".replace(".", "p")
        radius_model = settings.get("radius_model", "power_law")
        radius_A, radius_B = settings.get("radius", (0.75, 1.601))
        radius_tag = (
            f"rinfA{radius_A}B{radius_B}".replace(".", "p") if radius_model == "power_law" else "rinfmsigma"
        )
        spin = settings.get("spin", "uniform")
        spin_tag = f"spin{spin.replace('-', '')}"
        if spin == "gaussian":
            spin_tag += "_mu0p7_sigma0p15"
        age_min = settings.get("age_min", 1e8)
        if age_min == 1e6:
            spin_tag += "_agelog1e6-1e10yr"
        paths[case] = directory / (
            f"{summary_prefix}_Mmax{mmax}_beta0p5-1-1p5_{p0_tag}_xi3_{radius_tag}_{qc_tag}_{spin_tag}_{probability_tag}.npz"
        )
        parameters = dict(
            p0=p0, spin_distribution=spin, gaussian_spin_mean=0.7, gaussian_spin_sigma=0.15,
            BH_age_distribution=BH_AGE_LOG_UNIFORM, BH_age_min_yr=age_min, BH_age_max_yr=1e10,
            r_max_model=radius_model, MSMBH_MIN=1e5, MSMBH_MAX=1e7,
            population_model="rasskazov", population_age_gyr=12., population_k=.00286,
            invalid_cloud_state_policy="gw_only", cloud_response_q_policy="nearest",
            cloud=True, detection_volume=True, cosmological_volume=True,
            n=1_000_000, n_batches=20, velocity_nodes=4, mass_strata=10,
            e0=0.99, e_goal=0.03, f_goal=10.0, Tobs=0.0, qc=0.01, cloud_m=1,
            integrate_spins=True, isotropic_inclinations=True,
            Xi_min=0.0, Xi_max=0.998,
        )
        if radius_model == "power_law":
            parameters.update(r_infl_A=radius_A, r_infl_B=radius_B)
        grids[case] = dict(
            schema=1, bh_dists=[[5.0, mmax, beta] for beta in (0.5, 1.0, 1.5)],
            f_GeV=f_scan_grid().tolist(), mu=mu_scan_grid().tolist(), parameters=parameters,
            detector_configuration=dict(
                detector="aLIGO_O4", et_detector="none", et_columns_active=False,
                Mtot_source_min_Msun=8.0, Mtot_source_max_Msun=250.0,
                Mtot_redshifted_max_Msun=400.0, Mtot_redshifted_max_ET_Msun=400.0,
            ),
            metadata=dict(rate_model_version=RATE_MODEL_VERSION, population_model_version=POPULATION_MODEL_VERSION,
                          detector_model_version=DETECTOR_MODEL_VERSION),
        )
    return paths, thresholds, grids


def validate_omega_kernel_grid(
    results_dir: str | Path, *, continuum_version: str | None = REBUILT_CONTINUUM_VERSION,
) -> str:
    """Validate regular-wave kernels and fingerprint them. Pass None for historical comparisons."""
    directory = Path(results_dir)
    fingerprint = hashlib.sha256(b"cloud-angular-kernel-grid-v2-energy-plus-probability")

    def update_array(name: str, values: Any, dtype: Any) -> None:
        array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
        fingerprint.update(name.encode("utf-8"))
        fingerprint.update(str(array.shape).encode("ascii"))
        fingerprint.update(array.dtype.str.encode("ascii"))
        fingerprint.update(array.tobytes())

    for state in ((2, 1, 1), (3, 2, 2)):
        paths = discover_enhancement_tables(directory, state)
        tables = [load_enhancement_table(path) for path in paths]
        if continuum_version is not None and len(tables) != len(REQUIRED_OMEGA_KERNEL_Q):
            raise ValueError(f"Expected eight response tables for state {state} in {directory}")
        q_values = np.asarray([table.q for table in tables], dtype=float)
        expected_q = np.asarray(REQUIRED_OMEGA_KERNEL_Q, dtype=float)
        selected_tables = []
        for q_expected in expected_q:
            matches = np.flatnonzero(
                np.isclose(q_values, q_expected, rtol=0.0, atol=1e-14)
            )
            if matches.size != 1:
                raise ValueError(
                    f"state {state} in {directory} is missing angular "
                    f"enhancement q={q_expected:g}; found "
                    f"{tuple(float(q) for q in q_values)}"
                )
            selected_tables.append((tables[int(matches[0])], paths[int(matches[0])]))
        if len(selected_tables) != expected_q.size:
            raise ValueError(
                f"state {state} has an incomplete selected angular kernel grid"
            )
        for table, path in selected_tables:
            if continuum_version is not None and table.metadata.get("continuum_version") != continuum_version:
                raise ValueError(
                    f"{path} does not contain continuum_version={continuum_version}"
                )
            if (
                table.pericenters is None
                or table.K.ndim != 3
                or table.P_kernel is None
                or table.P_kernel.shape != table.K.shape
                or bool(table.metadata.get("high_probability_mask_baked_in", False))
                or not np.allclose(
                    table.pericenters,
                    REQUIRED_OMEGA_GRID,
                    rtol=0.0,
                    atol=1e-14,
                )
            ):
                raise ValueError(
                    f"{path} is not an unmasked 8-omega energy+probability "
                    "enhancement table on [0, 2*pi). Check the response v2 library."
                )
            update_array("state", table.state, np.int64)
            update_array(
                "scalars",
                (
                    table.q,
                    table.alpha_ref,
                    table.qc_ref,
                    table.trusted_yp_min,
                    table.trusted_yp_max,
                ),
                np.float64,
            )
            update_array("inclinations", table.inclinations, np.float64)
            update_array("pericenters", table.pericenters, np.float64)
            update_array(
                "pericenter_evaluated_mask",
                table.pericenter_evaluated_mask,
                np.bool_,
            )
            update_array("yp", table.yp, np.float64)
            update_array("K", table.K, np.float64)
            update_array("P_kernel", table.P_kernel, np.float64)
    return fingerprint.hexdigest()


def _check_grid_arrays(path, nrows, nt, shards):
    """Inspect NPZ headers without allocating the multi-GB trajectory tensor."""
    import zipfile
    with np.load(path, allow_pickle=False) as data:
        offsets = data["extra_offsets"]
        hashes = data["shard_sha256"]
        if (offsets.shape != (nrows+1,) or offsets.dtype.kind not in "iu"
                or offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1])
                or hashes.shape != (shards,) or not 1 <= shards <= nrows
                or any(not re.fullmatch("[a-f0-9]{64}", str(h)) for h in hashes)):
            raise ValueError(f"Invalid extra offsets or shard hashes in {path}")
        if (float(data["Mbh_initial_reference"]) != 5.
                or data["result_columns"].tolist() != ["eps211", "eps322", "a_st", "alpha"]):
            raise ValueError(f"Invalid reference mass or result layout in {path}")
    with zipfile.ZipFile(path) as archive:
        for key, expected in (("results", (nrows, nt, 4)), ("extra", (int(offsets[-1]), 5))):
            entry = archive.getinfo(key + ".npy")
            with archive.open(entry) as stream:
                version = np.lib.format.read_magic(stream)
                reader = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                if reader is None:
                    raise ValueError(f"Unexpected {key} header in {path}")
                shape, _, dtype = reader(stream)
                if (shape != expected or dtype.kind != "f" or dtype.itemsize != 8
                        or entry.file_size != stream.tell() + int(np.prod(shape))*dtype.itemsize):
                    raise ValueError(f"Invalid {key} tensor in {path}")


def validate_rebuilt_qc_table(path: Path, model: str) -> str:
    """Require the complete published production grid and verify its digest."""
    if __package__:
        from .cloud_grid import notebook_time_axis, production_axes
        from .cloud_sampling import DEFAULT_QC_MAX_AGE_YR, SAMPLING
    else:
        from cloud_grid import notebook_time_axis, production_axes
        from cloud_sampling import DEFAULT_QC_MAX_AGE_YR, SAMPLING
    if model not in REBUILT_QC_VERSIONS:
        raise ValueError(f"Unsupported cloud model {model!r}")
    version = REBUILT_QC_VERSIONS[model]
    with np.load(path, allow_pickle=False) as data:
        fields = {"cloud_model", "cloud_model_version", "eps_convention", "manifest_json",
                  "incomplete", "valid_cases", "parameter_table", "mu_times",
                  "results", "extra", "extra_offsets", "shard_sha256",
                  "case_tau_max", "result_columns", "Mbh_initial_reference"}
        if (not fields.issubset(data.files)
                or str(data["cloud_model"]) != model
                or int(data["cloud_model_version"]) != version
                or str(data["eps_convention"]) != "N/(G*M_initial^2)"
                or bool(data["incomplete"])):
            raise ValueError(f"{path} is not a complete rebuilt {model} v{version} cloud table")
        manifest = json.loads(str(data["manifest_json"]))
        valid_cases = data["valid_cases"]
        parameters = data["parameter_table"]
        cutoffs = data["case_tau_max"]
        mu_times = data["mu_times"]
        age_range = manifest.get("t_range_yr")
        if (age_range not in ([.01, DEFAULT_QC_MAX_AGE_YR], [.01, 1.e11])
                or ("t_range_yr" in data.files and not np.array_equal(data["t_range_yr"], age_range))):
            raise ValueError(f"{path} has an inconsistent or unrecognized production age range")
    alpha, f_gev, chi = production_axes(model)
    expected_tau, expected_cuts, unit = notebook_time_axis(alpha, t_range_yr=age_range)
    expected_axes = dict(alpha=alpha, f_GeV=f_gev, chi=chi, mass_msun=np.array([5.]))
    axes = manifest.get("axes", {})
    for name, expected in expected_axes.items():
        actual = np.asarray(axes.get(name), dtype=float)
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-12, atol=0.):
            raise ValueError(f"{path} does not have the production {name} grid")
    if (manifest.get("layout") != "notebook_npz"
            or manifest.get("cloud_model") != model
            or manifest.get("cloud_model_version") != version
            or manifest.get("engine_version") != version
            or manifest.get("sampling") != SAMPLING
            or manifest.get("options") != {}
            or manifest.get("Mbh_initial_reference") != 5.
            or manifest.get("notebook_year_GeV") != unit
            or mu_times.shape != expected_tau.shape
            or not np.allclose(mu_times, expected_tau, rtol=1e-12, atol=0.)
            or not np.array_equal(mu_times, manifest.get("mu_times"))
            or not np.all(np.isfinite(mu_times))
            or mu_times[0] <= 0
            or not np.all(np.diff(mu_times) > 0)
            or valid_cases.shape != (len(alpha) * len(f_gev) * len(chi),)
            or valid_cases.dtype.kind != "b"
            or not np.all(valid_cases)
            or cutoffs.shape != valid_cases.shape
            or not np.allclose(cutoffs, np.repeat(expected_cuts, len(f_gev)*len(chi)), rtol=1.e-12, atol=0.)):
        raise ValueError(f"{path} is missing verified production trajectories")
    if parameters.shape != (len(valid_cases), 3):
        raise ValueError(f"{path} has the wrong production coordinate table shape")
    for column, expected in enumerate(np.ix_(alpha, f_gev, chi)):
        actual = parameters[:, column].reshape(len(alpha), len(f_gev), len(chi))
        if not np.allclose(actual, expected, rtol=1e-12, atol=0):
            raise ValueError(f"{path} has incorrect production coordinate rows")
    if model == "corrected":
        _validate_corrected_qc_physics(manifest, path)
    checksum = path.with_suffix(".npz.sha256").read_text().strip().split(maxsplit=1)
    digest = file_sha256(path)
    if checksum != [digest, path.name]:
        raise ValueError(f"Published cloud-table checksum mismatch: {path}")
    _check_grid_arrays(path, len(parameters), len(mu_times), manifest.get("shards", 0))
    return digest


def parse_bh_dists(spec: str | None) -> tuple[tuple[float, float, float], ...]:
    """Parse a BH-population grid specification.

    The accepted format is a comma- or semicolon-separated list of
    ``min:max:beta`` triples, for example
    ``"5:100:0.5;5:100:0.75;5:100:1"``.  Semicolons are preferred when the
    value is passed through Slurm ``--export``, because Slurm itself uses
    commas to separate exported variables.
    """

    if spec is None or not str(spec).strip():
        return DEFAULT_BH_DISTS
    parsed: list[tuple[float, float, float]] = []
    for raw_item in re.split(r"[;,]", str(spec)):
        item = raw_item.strip()
        if not item:
            continue
        parts = item.replace("/", ":").split(":")
        if len(parts) != 3:
            raise ValueError(
                "BH population entries must be min:max:beta triples; "
                f"got {item!r}"
            )
        try:
            m_bh_min, m_bh_max, beta = (float(part) for part in parts)
        except ValueError as exc:
            raise ValueError(f"non-numeric BH population entry: {item!r}") from exc
        if not all(np.isfinite(value) and value > 0.0 for value in (m_bh_min, m_bh_max, beta)):
            raise ValueError(f"BH population values must be positive: {item!r}")
        if m_bh_min >= m_bh_max:
            raise ValueError(f"BH min must be smaller than BH max: {item!r}")
        if (m_bh_min, m_bh_max, beta) in parsed:
            raise ValueError(f"Duplicate BH population case: {item!r}")
        parsed.append((m_bh_min, m_bh_max, beta))
    if not parsed:
        raise ValueError("BH population grid cannot be empty")
    return tuple(parsed)


def log_grid(start: float, stop: float, n_points: int) -> np.ndarray:
    """Return a logarithmically spaced grid.

    Args:
        start (float): First grid value.
        stop (float): Last grid value.
        n_points (int): Number of grid points.

    Returns:
        np.ndarray: Logarithmic grid.
    """
    if start <= 0.0 or stop <= 0.0:
        raise ValueError("log-grid endpoints must be positive")
    if n_points < 2:
        raise ValueError("n_points must be >= 2")
    return np.logspace(np.log10(start), np.log10(stop), n_points)


def f_scan_grid(n_points: int = 64) -> np.ndarray:
    """Return the notebook self-interaction scale grid in GeV.

    f_j/GeV = 10^(19 - 4j/(N-1)), j = 0,...,N-1. These are the
    project's scan points for lambda = (mu/f)^2 as defined in
    Khalaf et al. (arXiv:2609.12052v1), Suppl. Sec. I.2 before Eq. (S4a).

    Args:
        n_points (int): Number of f-grid points.

    Returns:
        np.ndarray: Descending grid from ``1e19`` to ``1e15`` GeV.
    """
    return log_grid(1e19, 1e15, n_points)


def mu_scan_grid(n_points: int = 64) -> np.ndarray:
    """Return the notebook boson-mass grid in eV.

    mu_j/eV = 10^(-14) 300^(j/(N-1)), j = 0,...,N-1. These are
    the project's scan points for the mass entering alpha = G M1 mu
    in Khalaf et al. (arXiv:2609.12052v1), Eq. (1).

    Args:
        n_points (int): Number of mu-grid points.

    Returns:
        np.ndarray: Grid from ``1e-14`` to ``3e-12`` eV.
    """
    return log_grid(1e-14, 3e-12, n_points)


def decode_task(task_id: int, bh_dists: tuple[tuple[float, float, float], ...], fs_gev: np.ndarray, mus: np.ndarray) -> dict[str, Any]:
    """Decode a Slurm array index into one rate-grid point.

    Args:
        task_id (int): Zero-based array index.
        bh_dists (tuple[tuple[float, float, float], ...]): BH population cases.
        fs_gev (np.ndarray): Self-interaction scales.
        mus (np.ndarray): Boson masses.

    Returns:
        dict[str, Any]: Indices and physical parameters for the selected point.
    """
    total = len(bh_dists) * len(fs_gev) * len(mus)
    if task_id < 0 or task_id >= total:
        raise ValueError(f"task_id must be in [0, {total - 1}], got {task_id}")

    i_mu = task_id % len(mus)
    block = task_id // len(mus)
    i_f = block % len(fs_gev)
    i_bh = block // len(fs_gev)
    m_bh_min, m_bh_max, beta = bh_dists[i_bh]
    return {
        "task_id": task_id,
        "total_tasks": total,
        "i_bh": i_bh,
        "i_f": i_f,
        "i_mu": i_mu,
        "m_bh_min": float(m_bh_min),
        "m_bh_max": float(m_bh_max),
        "beta": float(beta),
        "f_GeV": float(fs_gev[i_f]),
        "mu": float(mus[i_mu]),
    }


def detection_run_name(
    mbh_max: float, beta: float, mu: float, f_gev: float,
    *, mbh_min: float, mtot_source_min: float,
) -> str:
    """Return the notebook-compatible run-directory name.

    Args:
        mbh_max (float): Maximum stellar-mass BH mass in solar masses.
        beta (float): Power-law index.
        mu (float): Boson mass in eV.
        f_gev (float): Self-interaction scale in GeV.
        mbh_min (float): Minimum stellar-mass BH mass in solar masses.
        mtot_source_min (float): Minimum detector-table source mass in solar masses.

    Returns:
        str: Filename-safe run ID.
    """
    return (f"{detection_run_id(mbh_max, beta, mu)}_f_{_format_run_parameter(f_gev)}"
            f"_MBHmin_{mbh_min!r}_Msrcmin_{mtot_source_min!r}")


def selected_run_name(selection: dict[str, Any], mtot_source_min: float) -> str:
    """Return the output ID for these coordinates and both mass cuts."""
    return detection_run_name(
        selection["m_bh_max"], selection["beta"], selection["mu"], selection["f_GeV"],
        mbh_min=selection["m_bh_min"], mtot_source_min=mtot_source_min,
    )


def validate_scan_names(bh_dists, fs_gev, mus, total_tasks, mtot_source_min):
    """Reject any pair of requested tasks that would write the same output."""
    names = set()
    for task_id in range(total_tasks):
        selection = decode_task(task_id, bh_dists, fs_gev, mus)
        name = selected_run_name(selection, mtot_source_min)
        if name in names:
            raise ValueError(f"Duplicate rate task output ID {name} at task {task_id}")
        names.add(name)


def scan_plan(args, bh_dists, fs_gev, mus, total_tasks, kernel_fingerprint,
              qc_table_sha256, rebuilt_provenance):
    """Describe the requested coordinate prefix and fixed recorded settings."""
    setting_names = (
        "p0", "xi", "population_model", "population_age_gyr", "population_k",
        "invalid_cloud_state_policy", "cloud_response_q_policy", "require_p_low",
        "probability_threshold", "spin_distribution", "gaussian_spin_mean",
        "gaussian_spin_sigma", "r_max_model", "r_infl_A", "r_infl_B",
        "bh_age_min_yr", "bh_age_max_yr", "detector",
    )
    secondary = None if args.et_detector == "none" else args.et_detector
    bound = build_cosmological_rate_parameters(
        n_samples=args.n_samples, n_batches=args.n_batches, detector_et=secondary,
        selection=decode_task(0, bh_dists, fs_gev, mus),
        d_l2_tab=None, vdet_cosmo_tab=None, cloud_tab=None, cloud_qc_tab=None,
        **{name: getattr(args, name) for name in setting_names},
    )
    per_run = {"MBH_MIN", "MBH_MAX", "beta", "mu", "cloud_f_GeV"}
    tables = {"dL2_tab_data", "Vdet_cosmo_tab_data", "dL2_tab_data_et",
              "Vdet_cosmo_tab_data_et", "cloud_tab_data", "cloud_qc_tab_data"}
    parameters = {name: _serialize_run_parameter(value) for name, value in bound.items()
                  if name not in per_run and name not in tables}
    return {
        "schema": 1,
        "detector_tables_pin_required": True,
        "total_tasks": total_tasks,
        "bh_dists": [list(case) for case in bh_dists],
        "f_GeV": fs_gev.tolist(),
        "mu": mus.tolist(),
        "parameters": parameters,
        "metadata": {
            "schema_version": DETECTION_RUN_SCHEMA_VERSION,
            "rate_model_version": RATE_MODEL_VERSION,
            "population_model_version": POPULATION_MODEL_VERSION,
            "detector_model_version": DETECTOR_MODEL_VERSION,
        },
        "detector_configuration": {
            "detector": args.detector,
            "et_detector": args.et_detector,
            "active_detectors": [args.detector] if secondary is None else [args.detector, secondary],
            "et_columns_active": secondary is not None,
            "Mtot_source_min_Msun": args.mtot_source_min,
            "Mtot_source_max_Msun": args.mtot_source_max,
            "Mtot_redshifted_max_Msun": args.dl2_mtot_z_max,
            "Mtot_redshifted_max_ET_Msun": args.et_dl2_mtot_z_max,
            "kernel_fingerprint_sha256": kernel_fingerprint,
            "cloud_qc_reader_version": CLOUD_QC_READER_VERSION,
            "cloud_qc_table_sha256": qc_table_sha256,
            **rebuilt_provenance,
        },
    }


def verify_scan_plan(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    """Check that the submitted coordinates and inputs match the saved plan."""
    saved = json.loads(path.read_text())
    mismatches = []
    for key in set(saved) | set(expected):
        recorded, requested = saved.get(key), expected.get(key)
        if key in ("f_GeV", "mu"):
            recorded, requested = np.asarray(recorded, dtype=float), np.asarray(requested, dtype=float)
            matches = recorded.shape == requested.shape and np.allclose(
                recorded, requested, rtol=1e-12, atol=0,
            )
        else:
            matches = recorded == requested
        if not matches:
            mismatches.append(key)
    if mismatches:
        raise ValueError(f"Scan plan mismatch ({', '.join(sorted(mismatches))}): {path}")
    return saved


def write_scan_plan(path: Path, plan: dict[str, Any]) -> None:
    """Publish the immutable scan plan atomically or validate the existing one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(plan, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.flush()
            try:
                path.hardlink_to(temporary)
            except FileExistsError:
                verify_scan_plan(path, plan)
        finally:
            temporary.unlink()


def detector_tables_fingerprint(tables) -> str:
    """Hash the primary and secondary distance and volume arrays used by a worker."""
    digest = hashlib.sha256()
    for name, table in zip(("dL2", "Vdet", "dL2_et", "Vdet_et"), tables, strict=True):
        digest.update(name.encode("ascii") + b"\0")
        digest.update(np.asarray([len(table)], dtype="<u8").tobytes())
        for values in table:
            array = np.ascontiguousarray(values, dtype="<f8")
            digest.update(np.asarray([array.ndim, *array.shape], dtype="<u8").tobytes())
            digest.update(array.tobytes())
    return digest.hexdigest()


def pin_detector_tables(plan_path: Path, fingerprint: str) -> None:
    """Bind the prepared detector interpolation arrays to an immutable scan plan."""
    pin_path = plan_path.with_suffix(".detectors.json")
    expected = {"schema": 1, "scan_plan_sha256": file_sha256(plan_path),
                "detector_tables_sha256": fingerprint}
    try:
        write_scan_plan(pin_path, expected)
    except ValueError as exc:
        raise ValueError(f"Detector table fingerprint differs from the prepared scan: {pin_path}") from exc


def _publish_rate_only_directory(staged: Path, run_path: Path, workspace: Path, *, overwrite: bool) -> None:
    """Publish a finished directory and keep any superseded files in the workspace."""
    from fcntl import LOCK_EX, flock

    with (workspace / "publish.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if run_path.is_symlink() or (run_path.exists() and not run_path.is_dir()):
            raise FileExistsError(f"detection run path is not an ordinary directory: {run_path}")
        contents = {path.name for path in run_path.iterdir()} if run_path.exists() else set()
        committed = {"rates.npz", "metadata.json"}
        interrupted_files = committed | {"rates.npz.tmp", "metadata.json.tmp"}
        if contents and not overwrite and (committed <= contents or contents - interrupted_files):
            raise FileExistsError(
                f"detection run already exists: {run_path}; pass --overwrite to replace it"
            )
        if not contents:
            staged.rename(run_path)
            return

        previous = workspace / "previous"
        previous.mkdir(exist_ok=True)
        backup = Path(mkdtemp(prefix="backup-", dir=previous)) / run_path.name
        run_path.rename(backup)
        try:
            staged.rename(run_path)
        except BaseException:
            if not run_path.exists():
                backup.rename(run_path)
            raise
        print(f"Preserved previous detection run files: {backup}", flush=True)


def save_rate_only_run(
    run_path: Path,
    run_id: str,
    estimate,
    parameters: dict[str, Any],
    *,
    overwrite: bool,
    detector_configuration: dict[str, Any] | None = None,
) -> None:
    """Save a run directory without an event-sample catalog.

    Args:
        run_path (Path): Output run directory.
        run_id (str): Run identifier stored in metadata.
        estimate (DetectionRateEstimate): Rate estimate returned by
            ``detection_rate_tot``.
        parameters (dict[str, Any]): Bound ``detection_rate_tot`` parameters.
        overwrite (bool): Replace a completed run when true. Preserve any
            previously saved files in the publication workspace.
        detector_configuration (dict[str, Any] | None): Compact detector and
            interpolation-cache provenance stored in ``metadata.json``.

    Returns:
        None: Writes ``rates.npz`` and ``metadata.json``.
    """
    rate_arrays = {
        "schema_version": np.asarray(DETECTION_RUN_SCHEMA_VERSION, dtype=np.int64),
        "fields": np.asarray(DetectionRateResult._fields),
        "mean": np.asarray(estimate.mean, dtype=float),
        "batch_std": np.asarray(estimate.batch_std, dtype=float),
        "stderr": np.asarray(estimate.stderr, dtype=float),
        "n_samples": np.asarray(estimate.n_samples, dtype=np.int64),
        "n_batches": np.asarray(estimate.n_batches, dtype=np.int64),
        "samples_per_batch": np.asarray(estimate.samples_per_batch, dtype=np.int64),
    }
    metadata = {
        "schema_version": DETECTION_RUN_SCHEMA_VERSION,
        "rate_model_version": RATE_MODEL_VERSION,
        "population_model_version": POPULATION_MODEL_VERSION,
        "detector_model_version": DETECTOR_MODEL_VERSION,
        "population_mass_convention": POPULATION_MASS_CONVENTION,
        "eccentricity_frequency_convention": "Wen peak; observer-frame detection cut; stop at LSO",
        "cloud_missing_data_policy": parameters.get("invalid_cloud_state_policy", "gw_only"),
        "cloud_response_q_policy": parameters.get("cloud_response_q_policy", "nearest"),
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            name: _serialize_run_parameter(value)
            for name, value in parameters.items()
        },
        "rate_fields": list(DetectionRateResult._fields),
        "sample_fields": [],
        "sample_count": 0,
        "sample_storage": "not_saved",
        "notes": "Rate-only run; samples.npz intentionally omitted.",
    }
    if detector_configuration is not None:
        metadata["detector_configuration"] = {
            name: _serialize_run_parameter(value)
            for name, value in detector_configuration.items()
        }
    workspace = run_path.parent / ".rate_publication"
    workspace.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="stage-", dir=workspace) as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        _atomic_save_npz(staged / "rates.npz", False, rate_arrays)
        (staged / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )
        _publish_rate_only_directory(staged, run_path, workspace, overwrite=overwrite)


def validate_nonnegative_rate_estimate(estimate: object) -> None:
    """Reject non-finite or negative production rate outputs."""

    for component in ("mean", "batch_std", "stderr"):
        values = np.asarray(getattr(estimate, component), dtype=float)
        invalid = ~np.isfinite(values) | (values < 0.0)
        if np.any(invalid):
            fields = np.asarray(DetectionRateResult._fields)[invalid]
            details = ", ".join(
                f"{field}={value!r}" for field, value in zip(fields, values[invalid])
            )
            raise ValueError(
                f"Invalid {component} rate outputs: {details}"
            )


def bound_rate_parameters(raw_parameters: dict[str, Any]) -> dict[str, Any]:
    """Apply ``detection_rate_tot`` defaults for stable metadata.

    Args:
        raw_parameters (dict[str, Any]): Explicit call parameters.

    Returns:
        dict[str, Any]: Parameters including defaulted values.
    """
    signature = inspect.signature(detection_rate_tot)
    bound = signature.bind_partial(**raw_parameters)
    bound.apply_defaults()
    parameters = dict(bound.arguments)
    parameters.pop("return_samples", None)
    return parameters


def build_cosmological_rate_parameters(
    *,
    n_samples: int,
    n_batches: int,
    selection: dict[str, Any],
    d_l2_tab: object,
    vdet_cosmo_tab: object,
    cloud_tab: object,
    cloud_qc_tab: object,
    d_l2_tab_et: object = None,
    vdet_cosmo_tab_et: object = None,
    r_max_model: str = R_MAX_MODEL_DEFAULT,
    r_infl_A: float | None = R_INFL_A_DEFAULT,
    r_infl_B: float | None = R_INFL_B_DEFAULT,
    p0: float = MASS_SEGREGATION_P0_DEFAULT,
    xi: float = RATE_XI_DEFAULT,
    population_model: str = "rasskazov",
    population_age_gyr: float = 12.0,
    population_k: float = .00286,
    invalid_cloud_state_policy: str = "gw_only",
    cloud_response_q_policy: str = "nearest",
    require_p_low: bool = False,
    probability_threshold: float = 0.1,
    spin_distribution: str = SPIN_DISTRIBUTION_DEFAULT,
    gaussian_spin_mean: float = GAUSSIAN_SPIN_MEAN_DEFAULT,
    gaussian_spin_sigma: float = GAUSSIAN_SPIN_SIGMA_DEFAULT,
    bh_age_min_yr: float = BH_AGE_MIN_YR_DEFAULT,
    bh_age_max_yr: float = BH_AGE_MAX_YR_DEFAULT,
    detector: str | None = None,
    detector_et: str | None = None,
) -> dict[str, Any]:
    """Build one production cloud-rate call with cosmology enabled explicitly."""

    use_primary_tables = detector_et is None and d_l2_tab_et is None and vdet_cosmo_tab_et is None
    return bound_rate_parameters(
        {
            "n": n_samples,
            "n_batches": n_batches,
            "detection_volume": True,
            "cosmological_volume": True,
            "cloud": True,
            "dL2_tab_data": d_l2_tab,
            "Vdet_cosmo_tab_data": vdet_cosmo_tab,
            "dL2_tab_data_et": d_l2_tab if use_primary_tables else d_l2_tab_et,
            "Vdet_cosmo_tab_data_et": vdet_cosmo_tab if use_primary_tables else vdet_cosmo_tab_et,
            "detector": detector,
            "detector_et": detector_et,
            "cloud_tab_data": cloud_tab,
            "cloud_qc_tab_data": cloud_qc_tab,
            "cloud_f_GeV": selection["f_GeV"],
            "beta": selection["beta"],
            "MBH_MIN": selection["m_bh_min"],
            "MBH_MAX": selection["m_bh_max"],
            "e_goal": 0.03,
            "BH_age_yr": BH_AGE_YR_DEFAULT,
            "BH_age_distribution": BH_AGE_LOG_UNIFORM,
            "BH_age_min_yr": bh_age_min_yr,
            "BH_age_max_yr": bh_age_max_yr,
            "integrate_spins": True,
            "spin_distribution": spin_distribution,
            "gaussian_spin_mean": gaussian_spin_mean,
            "gaussian_spin_sigma": gaussian_spin_sigma,
            "isotropic_inclinations": True,
            "mu": selection["mu"],
            "r_max_model": r_max_model,
            "r_infl_A": r_infl_A,
            "r_infl_B": r_infl_B,
            "p0": p0,
            "xi": xi,
            "population_model": population_model,
            "population_age_gyr": population_age_gyr,
            "population_k": population_k,
            "invalid_cloud_state_policy": invalid_cloud_state_policy,
            "cloud_response_q_policy": cloud_response_q_policy,
            "require_p_low": require_p_low,
            "probability_threshold": probability_threshold,
            "return_samples": False,
        }
    )


def validate_detector_table_ranges(
    d_l2_tab: object,
    vdet_tab: object,
    *,
    detector: str,
    mtot_source_min: float,
    mtot_source_max: float,
    mtot_redshifted_max: float,
) -> None:
    """Reject detector tables that do not cover the production MC domain."""

    m_z, rho_z, d_l2 = (np.asarray(value) for value in d_l2_tab)
    m_source, q_grid, rho_source, volume, distance = (
        np.asarray(value) for value in vdet_tab
    )
    problems = []
    if m_z[0] > mtot_source_min or m_z[-1] < mtot_redshifted_max:
        problems.append(
            f"redshifted mass {m_z[0]:g}:{m_z[-1]:g} Msun"
        )
    if rho_z[0] > 8.0 or rho_z[-1] < 1.0e4:
        problems.append(f"dL2 rho {rho_z[0]:g}:{rho_z[-1]:g}")
    if m_source[0] > mtot_source_min or m_source[-1] < mtot_source_max:
        problems.append(
            f"source mass {m_source[0]:g}:{m_source[-1]:g} Msun"
        )
    if q_grid[0] > 0.05 or q_grid[-1] < 1.0:
        problems.append(f"mass ratio {q_grid[0]:g}:{q_grid[-1]:g}")
    if rho_source[0] > 8.0 or rho_source[-1] < 1.0e4:
        problems.append(f"Vdet rho {rho_source[0]:g}:{rho_source[-1]:g}")
    for name, values in (
        ("dL2", d_l2),
        ("Vdet", volume),
        ("dLmax", distance),
    ):
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            problems.append(f"{name} contains invalid values")
    if problems:
        raise ValueError(
            f"{detector} detector tables do not cover the production domain: "
            + "; ".join(problems)
        )
    print(
        f"validated_detector_tables={detector} "
        f"Msource={m_source[0]:g}:{m_source[-1]:g} "
        f"Mredshifted={m_z[0]:g}:{m_z[-1]:g} "
        f"q={q_grid[0]:g}:{q_grid[-1]:g} "
        f"rho={rho_source[0]:g}:{rho_source[-1]:g}"
    )


def load_rate_detector_tables(args, secondary_detector: str):
    """Load validated tables for both detector slots and reuse any mirrored table."""
    tables = {}
    for detector, redshifted_max in ((args.detector, args.dl2_mtot_z_max),
                                     (secondary_detector, args.et_dl2_mtot_z_max)):
        key = detector, redshifted_max
        if key in tables:
            continue
        # Vdet generation also prepares an extended dL2 cache when needed.
        vdet = get_Vdet_cosmo_tabulation(
            Tobs=0.0, detector=detector, Mtot_source_min=args.mtot_source_min,
            Mtot_source_max=args.mtot_source_max, dL2_Mtot_z_max=redshifted_max,
            allow_generate=args.prepare_inputs,
        )
        d_l2 = get_dL2_tabulation(
            Tobs=0.0, detector=detector, Mtot_min=args.mtot_source_min,
            Mtot_max=redshifted_max, allow_generate=args.prepare_inputs,
        )
        validate_detector_table_ranges(
            d_l2, vdet, detector=detector, mtot_source_min=args.mtot_source_min,
            mtot_source_max=args.mtot_source_max, mtot_redshifted_max=redshifted_max,
        )
        tables[key] = d_l2, vdet
    return (*tables[args.detector, args.dl2_mtot_z_max], *tables[secondary_detector, args.et_dl2_mtot_z_max])


def existing_rate_only_run(run_path: Path):
    """Load an existing rate-only run if possible.

    Args:
        run_path (Path): Run directory.

    Returns:
        DetectionRun | None: Existing run, or ``None`` when incomplete/missing.
    """
    if not (run_path / "rates.npz").is_file() or not (run_path / "metadata.json").is_file():
        return None
    existing = load_detection_run(run_path, load_samples=False, nearest_if_missing=False)
    metadata = existing.metadata
    schema = metadata.get("source_schema_version", metadata.get("schema_version"))
    if schema == DETECTION_RUN_SCHEMA_VERSION:
        validate_nonnegative_rate_estimate(existing.estimate)
        estimate = existing.estimate
        parameters = metadata.get("parameters", {})
        if (estimate.n_samples != parameters.get("n") or estimate.n_batches != parameters.get("n_batches")
                or estimate.n_batches <= 0 or estimate.samples_per_batch <= 0
                or estimate.n_samples != estimate.n_batches * estimate.samples_per_batch):
            raise ValueError(f"Inconsistent rate sample and batch counts: {run_path}")
    return existing


def existing_run_configuration_mismatches(
    metadata: dict[str, Any],
    *,
    n_samples: int,
    n_batches: int,
    detector: str,
    mtot_source_min: float = 8.0,
    mtot_source_max: float,
    dl2_mtot_z_max: float,
    selection: dict[str, Any] | None = None,
    et_detector: str | None = None,
    et_dl2_mtot_z_max: float | None = None,
    r_max_model: str = R_MAX_MODEL_DEFAULT,
    r_infl_A: float | None = R_INFL_A_DEFAULT,
    r_infl_B: float | None = R_INFL_B_DEFAULT,
    p0: float = MASS_SEGREGATION_P0_DEFAULT,
    xi: float = RATE_XI_DEFAULT,
    population_model: str = "rasskazov",
    population_age_gyr: float = 12.0,
    population_k: float = .00286,
    invalid_cloud_state_policy: str = "gw_only",
    cloud_response_q_policy: str = "nearest",
    kernel_fingerprint: str | None = None,
    cloud_qc_reader_version: int | None = None,
    cloud_qc_table_sha256: str | None = None,
    detector_tables_sha256: str | None = None,
    rebuilt_provenance: dict[str, Any] | None = None,
    require_p_low: bool = False,
    probability_threshold: float = 0.1,
    spin_distribution: str = SPIN_DISTRIBUTION_DEFAULT,
    gaussian_spin_mean: float = GAUSSIAN_SPIN_MEAN_DEFAULT,
    gaussian_spin_sigma: float = GAUSSIAN_SPIN_SIGMA_DEFAULT,
    bh_age_min_yr: float = BH_AGE_MIN_YR_DEFAULT,
    bh_age_max_yr: float = BH_AGE_MAX_YR_DEFAULT,
) -> list[str]:
    """Return production settings that do not match an existing run."""

    parameters = metadata.get("parameters", {})
    detector_configuration = metadata.get("detector_configuration", {})
    mismatches = []
    for key, expected in (("rate_model_version", RATE_MODEL_VERSION),
                          ("population_model_version", POPULATION_MODEL_VERSION),
                          ("detector_model_version", DETECTOR_MODEL_VERSION)):
        if metadata.get(key) != expected:
            mismatches.append(key)
    source_schema_version = metadata.get(
        "source_schema_version", metadata.get("schema_version")
    )
    if source_schema_version != DETECTION_RUN_SCHEMA_VERSION:
        mismatches.append("schema_version")
    if metadata.get("rate_fields") != list(DetectionRateResult._fields):
        mismatches.append("rate_fields")
    expected_parameters = {
        "n": n_samples,
        "n_batches": n_batches,
        "velocity_nodes": 4,
        "mass_strata": 10,
        "detection_volume": True,
        "cosmological_volume": True,
        "cloud": True,
        "p0": p0,
        "xi": xi,
        "population_model": population_model,
        "population_age_gyr": population_age_gyr,
        "population_k": population_k,
        "invalid_cloud_state_policy": invalid_cloud_state_policy,
        "cloud_response_q_policy": cloud_response_q_policy,
        "require_p_low": require_p_low,
        "probability_threshold": probability_threshold,
        "spin_distribution": spin_distribution,
        "gaussian_spin_mean": gaussian_spin_mean,
        "gaussian_spin_sigma": gaussian_spin_sigma,
        "BH_age_distribution": BH_AGE_LOG_UNIFORM,
        "BH_age_min_yr": bh_age_min_yr,
        "BH_age_max_yr": bh_age_max_yr,
    }
    if selection is not None:
        expected_parameters.update(
            MBH_MIN=selection["m_bh_min"], MBH_MAX=selection["m_bh_max"],
            beta=selection["beta"], mu=selection["mu"], cloud_f_GeV=selection["f_GeV"],
        )
        if metadata.get("run_id") != selected_run_name(selection, mtot_source_min):
            mismatches.append("run_id")
    for name, expected in expected_parameters.items():
        if parameters.get(name) != expected:
            mismatches.append(name)
    if parameters.get("legacy_cloud_wbar", False) is not False:
        mismatches.append("legacy_cloud_wbar")
    # Schema <=3 runs predate this option and therefore used 1/sigma**2.
    stored_r_max_model = parameters.get("r_max_model", "m_sigma")
    if stored_r_max_model != r_max_model:
        mismatches.append("r_max_model")
    if r_max_model == "power_law":
        for name, expected in (("r_infl_A", r_infl_A), ("r_infl_B", r_infl_B)):
            stored = parameters.get(name)
            if stored is None or expected is None or not np.isclose(float(stored), expected):
                mismatches.append(name)
    table_names = ["dL2_tab_data", "Vdet_cosmo_tab_data"]
    if et_detector is not None:
        table_names.extend(("dL2_tab_data_et", "Vdet_cosmo_tab_data_et"))
    for name in table_names:
        stored = parameters.get(name)
        if not isinstance(stored, dict) or not stored.get("provided", False):
            mismatches.append(name)

    if detector_configuration.get("detector") != detector:
        mismatches.append("detector")
    if et_detector is not None and detector_configuration.get("et_detector") != et_detector:
        mismatches.append("et_detector")
    if (et_detector not in (None, "none")
            and normalize_detector_name(et_detector) != normalize_detector_name(detector)
            and detector_configuration.get("detector_fallback_version") != DETECTOR_FALLBACK_VERSION):
        mismatches.append("detector_fallback_version")
    expected_mass_limits = {
        "Mtot_source_min_Msun": mtot_source_min,
        "Mtot_source_max_Msun": mtot_source_max,
        "Mtot_redshifted_max_Msun": dl2_mtot_z_max,
    }
    if et_dl2_mtot_z_max is not None:
        expected_mass_limits["Mtot_redshifted_max_ET_Msun"] = et_dl2_mtot_z_max
    for name, expected in expected_mass_limits.items():
        stored = detector_configuration.get(name)
        if stored != expected:
            mismatches.append(name)
    if (
        kernel_fingerprint is not None
        and detector_configuration.get("kernel_fingerprint_sha256")
        != kernel_fingerprint
    ):
        mismatches.append("kernel_fingerprint_sha256")
    if (cloud_qc_reader_version is not None and
            detector_configuration.get('cloud_qc_reader_version')!=cloud_qc_reader_version):
        mismatches.append('cloud_qc_reader_version')
    if (cloud_qc_table_sha256 is not None and
            detector_configuration.get('cloud_qc_table_sha256')!=cloud_qc_table_sha256):
        mismatches.append('cloud_qc_table_sha256')
    if detector_tables_sha256 is not None and detector_configuration.get("detector_tables_sha256") != detector_tables_sha256:
        mismatches.append("detector_tables_sha256")
    for name, expected in (rebuilt_provenance or {}).items():
        if detector_configuration.get(name) != expected:
            mismatches.append(name)
    return mismatches


def strided_task_ids(start: int, stride: int, total_tasks: int) -> tuple[int, ...]:
    """Return the global task IDs handled by one persistent worker process."""

    if total_tasks <= 0:
        raise ValueError("total_tasks must be positive")
    if start < 0 or start >= total_tasks:
        raise ValueError(f"start must be in [0, {total_tasks - 1}], got {start}")
    if stride < 0:
        raise ValueError("stride must be non-negative")
    if stride == 0:
        return (start,)
    return tuple(range(start, total_tasks, stride))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-id",
        type=int,
        default=None,
        help="Zero-based grid index. Defaults to SLURM_ARRAY_TASK_ID.",
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project directory containing fast_rates.py.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing enhancement_211_*.npz and "
            "enhancement_322_*.npz energy/probability kernels."
        ),
    )
    parser.add_argument(
        "--qc-table",
        type=Path,
        default=None,
        help="Cloud-growth NPZ. Use --qc-rebuild-model to validate a production table.",
    )
    parser.add_argument(
        "--qc-rebuild-model",
        choices=tuple(REBUILT_QC_VERSIONS),
        help="Require the chosen rebuilt cloud grid and current continuum responses for both states.",
    )
    scan_mode = parser.add_mutually_exclusive_group()
    scan_mode.add_argument("--write-scan-plan", type=Path,
                           help="Validate inputs and write the immutable scan plan before submission.")
    scan_mode.add_argument("--scan-plan", type=Path,
                           help="Verify the submitted scan plan before computing or preparing its inputs.")
    parser.add_argument("--validate-scan-grid", action="store_true",
                        help="Check for invalid or colliding task output IDs without reading rate inputs.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Parent directory for rate-only run folders.",
    )
    parser.add_argument("--n-samples", type=int, default=1_000_000)
    parser.add_argument("--n-batches", type=int, default=20)
    parser.add_argument("--population-model", choices=("fixed", "rasskazov"), default="rasskazov")
    parser.add_argument("--population-age-gyr", type=float, default=12.)
    parser.add_argument("--population-k", type=float, default=.00286)
    parser.add_argument("--invalid-cloud-state-policy", choices=("error", "gw_only"), default="gw_only")
    parser.add_argument("--cloud-response-q-policy", choices=("error", "nearest"), default="nearest")
    parser.add_argument(
        "--p0",
        type=float,
        default=MASS_SEGREGATION_P0_DEFAULT,
        help=(
            "Mass-segregation strength in p_i=p0*M_i/MBH_MAX; "
            "unrelated to the transition-probability cutoff."
        ),
    )
    parser.add_argument(
        "--xi",
        type=float,
        default=RATE_XI_DEFAULT,
        help="Non-negative multiplicative variance correction; not spin Xi or capture-response xi.",
    )
    parser.add_argument(
        "--require-p-low",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use cloud kernels only where the reconstructed total transition "
            "probability is below --probability-threshold."
        ),
    )
    parser.add_argument("--probability-threshold", type=float, default=0.1)
    parser.add_argument(
        "--spin-distribution",
        choices=("uniform", "GWTC-5", "gaussian"),
        default=SPIN_DISTRIBUTION_DEFAULT,
        help=(
            "Initial BH-spin model: uniform, the normalized GWTC-5 table, "
            "or a truncated Gaussian."
        ),
    )
    parser.add_argument(
        "--gaussian-spin-mean",
        type=float,
        default=GAUSSIAN_SPIN_MEAN_DEFAULT,
        help="Mean of the Gaussian initial-spin model before truncation.",
    )
    parser.add_argument(
        "--gaussian-spin-sigma",
        type=float,
        default=GAUSSIAN_SPIN_SIGMA_DEFAULT,
        help="Positive dispersion of the Gaussian model before truncation.",
    )
    parser.add_argument(
        "--bh-age-min-yr",
        type=float,
        default=BH_AGE_MIN_YR_DEFAULT,
        help="Lower endpoint of the log-uniform primary-BH age distribution in years.",
    )
    parser.add_argument(
        "--bh-age-max-yr",
        type=float,
        default=BH_AGE_MAX_YR_DEFAULT,
        help="Upper endpoint of the log-uniform primary-BH age distribution in years.",
    )
    parser.add_argument("--detector", default="aLIGO_O4")
    parser.add_argument("--et-detector", choices=("none", "ET_D", "aLIGO_O4"), default="none")
    parser.add_argument(
        "--r-max-model",
        choices=("m_sigma", "power_law"),
        default=R_MAX_MODEL_DEFAULT,
        help=(
            "SMBH influence-radius prescription. 'm_sigma' preserves "
            "rmax/rG=1/sigma^2; 'power_law' uses --r-infl-A/B."
        ),
    )
    parser.add_argument(
        "--r-infl-A",
        type=float,
        default=R_INFL_A_DEFAULT,
        help="A in log10(r_infl/pc)=A log10(M_SMBH/1e8 Msun)+B.",
    )
    parser.add_argument(
        "--r-infl-B",
        type=float,
        default=R_INFL_B_DEFAULT,
        help="B in log10(r_infl/pc)=A log10(M_SMBH/1e8 Msun)+B.",
    )
    parser.add_argument(
        "--bh-dists",
        default=os.environ.get("BH_DISTS"),
        help=(
            "Comma-separated BH population triples min:max:beta. "
            "Example: '5:100:0.5;5:100:0.75;5:100:1;5:100:1.1;5:100:1.2'. "
            "Defaults to the built-in production grid."
        ),
    )
    parser.add_argument("--mtot-source-min", type=float, default=8.0)
    parser.add_argument("--mtot-source-max", type=float, default=250.0)
    parser.add_argument("--dl2-mtot-z-max", type=float, default=400.0)
    parser.add_argument(
        "--et-dl2-mtot-z-max",
        type=float,
        default=ET_D_DL2_MTOT_Z_MAX_DEFAULT,
        help=(
            "Maximum redshifted total mass in the ET distance table. The "
            "default 5250 Msun covers Msource<=250 Msun through z=20."
        ),
    )
    parser.add_argument(
        "--task-stride",
        type=int,
        default=0,
        help="Process task-id + k*stride in this same Python process; 0 runs one point.",
    )
    parser.add_argument(
        "--total-tasks",
        type=int,
        default=None,
        help="Upper bound for strided task IDs; defaults to the complete scan size.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--validate-kernels",
        action="store_true",
        help="Validate the selected angular enhancement grid, then exit.",
    )
    parser.add_argument(
        "--prepare-inputs",
        action="store_true",
        help="Generate/load shared inputs once, then exit without running a grid point.",
    )
    return parser.parse_args()


def main() -> None:
    """Run one or more strided detection-rate grid points in one process.

    Returns:
        None: Writes one rate-only run directory per selected grid point.
    """
    args = parse_args()
    # Defaults also keep programmatic callers that construct a small
    # argparse-like namespace compatible with the dual-detector runner.
    if not hasattr(args, "et_detector"):
        args.et_detector = "ET_D"
    if not hasattr(args, "et_dl2_mtot_z_max"):
        args.et_dl2_mtot_z_max = ET_D_DL2_MTOT_Z_MAX_DEFAULT
    if not hasattr(args, "r_max_model"):
        args.r_max_model = R_MAX_MODEL_DEFAULT
    if not hasattr(args, "r_infl_A"):
        args.r_infl_A = R_INFL_A_DEFAULT
    if not hasattr(args, "r_infl_B"):
        args.r_infl_B = R_INFL_B_DEFAULT
    for key, default in (("population_model", "rasskazov"), ("population_age_gyr", 12.),
                         ("population_k", .00286), ("invalid_cloud_state_policy", "gw_only"),
                         ("cloud_response_q_policy", "nearest")):
        if not hasattr(args, key):
            setattr(args, key, default)
    prepare_population(args.population_model, args.population_age_gyr, args.population_k)
    if not hasattr(args, "p0"):
        args.p0 = MASS_SEGREGATION_P0_DEFAULT
    if not hasattr(args, "xi"):
        args.xi = RATE_XI_DEFAULT
    if not hasattr(args, "require_p_low"):
        args.require_p_low = False
    if not hasattr(args, "probability_threshold"):
        args.probability_threshold = 0.1
    if not hasattr(args, "spin_distribution"):
        args.spin_distribution = SPIN_DISTRIBUTION_DEFAULT
    if not hasattr(args, "gaussian_spin_mean"):
        args.gaussian_spin_mean = GAUSSIAN_SPIN_MEAN_DEFAULT
    if not hasattr(args, "gaussian_spin_sigma"):
        args.gaussian_spin_sigma = GAUSSIAN_SPIN_SIGMA_DEFAULT
    if not hasattr(args, "bh_age_min_yr"):
        args.bh_age_min_yr = BH_AGE_MIN_YR_DEFAULT
    if not hasattr(args, "bh_age_max_yr"):
        args.bh_age_max_yr = BH_AGE_MAX_YR_DEFAULT
    project_dir = args.project_dir.resolve()
    rebuild_model = getattr(args, "qc_rebuild_model", None)
    # An explicit corrected archive must carry the same provenance and
    # regular-wave responses as a model selected through the launcher.
    if not rebuild_model and args.qc_table is not None and not getattr(args, "validate_scan_grid", False):
        metadata = rebuilt_qc_provenance(args.qc_table)
        if metadata.get("cloud_qc_model") == "corrected":
            rebuild_model = "corrected"
    historical = not rebuild_model and os.environ.get("CLOUD_CAPTURE_HISTORICAL") == "1"
    library = "data/input/responses" if historical else RESPONSE_LIBRARY
    results_dir = (args.results_dir or project_dir / library).resolve()
    qc_table = args.qc_table
    if qc_table is None and rebuild_model:
        grid = Path(os.environ.get("GRID_ROOT") or "data/output/qc_rebuild_v5_15gyr")
        qc_table = project_dir / grid / "download" / rebuilt_qc_filename(rebuild_model)
    if qc_table is None and historical:
        qc_table = default_rate_cloud_qc_table_path(project_dir)
    if qc_table is not None:
        qc_table = qc_table.resolve()
    output_dir = (
        args.output_dir
        or project_dir / "data" / "output" / "rates"
        / "detection_run"
    ).resolve()

    if args.n_samples <= 0 or args.n_batches <= 0:
        raise ValueError("--n-samples and --n-batches must be positive")
    if not np.isfinite(args.p0) or args.p0 < 0.0:
        raise ValueError("--p0 must be finite and non-negative")
    if not np.isfinite(args.xi) or args.xi < 0.0:
        raise ValueError("--xi must be finite and non-negative")
    if not 0.0 < args.probability_threshold <= 1.0:
        raise ValueError("--probability-threshold must lie in (0, 1]")
    if (
        not np.isfinite(args.bh_age_min_yr)
        or not np.isfinite(args.bh_age_max_yr)
        or args.bh_age_min_yr <= 0.0
        or args.bh_age_min_yr >= args.bh_age_max_yr
    ):
        raise ValueError(
            "--bh-age-min-yr and --bh-age-max-yr must be finite, positive, "
            "and satisfy min < max for a log-uniform distribution"
        )
    if args.n_samples % args.n_batches != 0:
        raise ValueError("--n-samples must be divisible by --n-batches")
    mass_limits = (args.mtot_source_min, args.mtot_source_max,
                   args.dl2_mtot_z_max, args.et_dl2_mtot_z_max)
    if not all(np.isfinite(value) and value > 0.0 for value in mass_limits):
        raise ValueError("cosmological table mass limits must be finite and positive")
    if args.mtot_source_min >= args.mtot_source_max:
        raise ValueError("--mtot-source-min must be smaller than --mtot-source-max")
    if args.dl2_mtot_z_max < args.mtot_source_max:
        raise ValueError("--dl2-mtot-z-max must be >= --mtot-source-max")
    if args.r_max_model == "power_law" and (
        args.r_infl_A is None
        or args.r_infl_B is None
        or not np.isfinite(args.r_infl_A)
        or not np.isfinite(args.r_infl_B)
    ):
        raise ValueError(
            "--r-infl-A and --r-infl-B must be finite when "
            "--r-max-model=power_law"
        )
    secondary_detector = args.detector if args.et_detector == "none" else args.et_detector
    if args.et_detector == "none":
        args.et_dl2_mtot_z_max = args.dl2_mtot_z_max
    minimum_et_redshifted_mass = args.mtot_source_max * 21.0
    if args.et_detector != "none" and args.et_dl2_mtot_z_max < minimum_et_redshifted_mass:
        raise ValueError(
            "--et-dl2-mtot-z-max must cover Mtot_source_max*(1+zmax)="
            f"{minimum_et_redshifted_mass:g} Msun"
        )
    bh_dists = parse_bh_dists(args.bh_dists)
    mus = mu_scan_grid()
    fs_gev = f_scan_grid()
    grid_total_tasks = len(bh_dists) * len(fs_gev) * len(mus)
    total_tasks = grid_total_tasks if args.total_tasks is None else args.total_tasks
    if not 1 <= total_tasks <= grid_total_tasks:
        raise ValueError(f"--total-tasks must be in [1, {grid_total_tasks}], got {total_tasks}")
    writing_plan, saved_plan = getattr(args, "write_scan_plan", None), getattr(args, "scan_plan", None)
    if not saved_plan:
        validate_scan_names(bh_dists, fs_gev, mus, total_tasks, args.mtot_source_min)
    if getattr(args, "validate_scan_grid", False):
        return
    if qc_table is None and (writing_plan or saved_plan or not getattr(args, "validate_kernels", False)):
        raise ValueError("Select --qc-rebuild-model legacy or corrected, or supply an explicit --qc-table")
    qc_table_sha256 = None
    rebuilt_provenance = {}
    if rebuild_model:
        kernel_fingerprint = validate_omega_kernel_grid(
            results_dir, continuum_version=REBUILT_CONTINUUM_VERSION,
        )
        qc_table_sha256 = validate_rebuilt_qc_table(qc_table, rebuild_model)
        rebuilt_provenance = rebuilt_qc_provenance(qc_table)
        print(f"Validated rebuilt cloud table: {qc_table} model={rebuild_model} sha256={qc_table_sha256}")
    elif historical:
        kernel_fingerprint = validate_omega_kernel_grid(results_dir, continuum_version=None)
    else:
        kernel_fingerprint = validate_omega_kernel_grid(results_dir)
    if writing_plan or saved_plan:
        if qc_table_sha256 is None:
            qc_table_sha256 = file_sha256(qc_table)
        requested_plan = scan_plan(args, bh_dists, fs_gev, mus, total_tasks,
                                   kernel_fingerprint, qc_table_sha256, rebuilt_provenance)
        if writing_plan:
            write_scan_plan(writing_plan, requested_plan)
            print(f"Validated scan plan: {writing_plan}")
            return
        requested_plan = verify_scan_plan(saved_plan, requested_plan)
        # Use the submission's own grid floats on every worker.
        fs_gev, mus = np.asarray(requested_plan["f_GeV"]), np.asarray(requested_plan["mu"])
    if getattr(args, "validate_kernels", False):
        print(
            "Validated angular kernels: "
            f"states=211,322 q={REQUIRED_OMEGA_KERNEL_Q} "
            f"n_omega={REQUIRED_OMEGA_GRID.size} directory={results_dir} "
            f"sha256={kernel_fingerprint}"
        )
        return

    d_l2_path = dL2_tabulation_path(
        Tobs=0.0,
        detector=args.detector,
        Mtot_min=args.mtot_source_min,
        Mtot_max=args.dl2_mtot_z_max,
    )
    vdet_path = Vdet_cosmo_tabulation_path(
        Tobs=0.0,
        detector=args.detector,
        Mtot_source_min=args.mtot_source_min,
        Mtot_source_max=args.mtot_source_max,
        dL2_Mtot_z_max=args.dl2_mtot_z_max,
    )
    d_l2_et_path = dL2_tabulation_path(
        Tobs=0.0,
        detector=secondary_detector,
        Mtot_min=args.mtot_source_min,
        Mtot_max=args.et_dl2_mtot_z_max,
    )
    vdet_et_path = Vdet_cosmo_tabulation_path(
        Tobs=0.0,
        detector=secondary_detector,
        Mtot_source_min=args.mtot_source_min,
        Mtot_source_max=args.mtot_source_max,
        dL2_Mtot_z_max=args.et_dl2_mtot_z_max,
    )
    if not args.prepare_inputs:
        missing_cache_paths = [
            path for path in (d_l2_path, vdet_path, d_l2_et_path, vdet_et_path) if not path.exists()
        ]
        if missing_cache_paths:
            missing_text = "\n".join(f"  {path}" for path in missing_cache_paths)
            raise FileNotFoundError(
                f"Required detector cache files are missing:\n{missing_text}\n"
                "Run this once before sbatch:\n"
                f"  {Path(__file__).name} --prepare-inputs"
            )

    detector_tables_sha256 = None
    if args.prepare_inputs or not args.dry_run:
        start = perf_counter()
        tables = load_rate_detector_tables(args, secondary_detector)
        d_l2_tab, vdet_cosmo_tab, d_l2_tab_et, vdet_cosmo_tab_et = tables
        detector_tables_sha256 = detector_tables_fingerprint(tables)
        if saved_plan is not None:
            pin_detector_tables(saved_plan, detector_tables_sha256)
        print(f"detector_tables_sha256={detector_tables_sha256} detector_load_seconds={perf_counter() - start:.1f}")
    if args.prepare_inputs:
        prepare_cloud_choice_tab_data(
            results_dir=results_dir,
            required_q_values=REQUIRED_OMEGA_KERNEL_Q,
            selected_q_values=REQUIRED_OMEGA_KERNEL_Q,
            require_probability_kernel=args.require_p_low,
        )
        prepare_cloud_qc_tab_data(qc_table)
        print(
            "Shared inputs are ready: "
            f"O4[dL2={d_l2_path} Vdet={vdet_path}] "
            f"ET[dL2={d_l2_et_path} Vdet={vdet_et_path}]"
        )
        return

    task_id = args.task_id
    if task_id is None:
        task_id_text = os.environ.get("SLURM_ARRAY_TASK_ID")
        if task_id_text is None:
            raise ValueError("pass --task-id or submit as a Slurm array")
        task_id = int(task_id_text)

    task_ids = strided_task_ids(task_id, args.task_stride, total_tasks)

    print(f"results_dir={results_dir}")
    print(f"output_dir={output_dir}")
    print(f"qc_table={qc_table}")
    if qc_table_sha256 is None and qc_table.is_file():
        qc_table_sha256 = file_sha256(qc_table)
    print(f"detector={args.detector}")
    print(f"et_detector={args.et_detector}")
    print(f"variance_correction_xi={args.xi:g}")
    print(f"population={args.population_model} T_Gyr={args.population_age_gyr:g} k={args.population_k:g}")
    print(f"cloud_policies={args.invalid_cloud_state_policy},{args.cloud_response_q_policy}")
    print(
        f"r_max_model={args.r_max_model} "
        f"r_infl_A={args.r_infl_A} r_infl_B={args.r_infl_B}"
    )
    print(
        f"mass_segregation_p0={args.p0:g} "
        "definition=p_i=p0*M_i/MBH_MAX"
    )
    print(
        f"require_p_low={args.require_p_low} "
        f"probability_threshold={args.probability_threshold:g} "
        f"spin_distribution={args.spin_distribution} "
        f"gaussian_spin_mean={args.gaussian_spin_mean:g} "
        f"gaussian_spin_sigma={args.gaussian_spin_sigma:g}"
    )
    print(f"dL2_table={d_l2_path}")
    print(f"Vdet_cosmo_table={vdet_path}")
    print(f"dL2_table_et={d_l2_et_path}")
    print(f"Vdet_cosmo_table_et={vdet_et_path}")
    print(
        "bh_dists="
        + ",".join(
            f"{m_bh_min:g}:{m_bh_max:g}:{beta:g}"
            for m_bh_min, m_bh_max, beta in bh_dists
        )
    )
    print(f"grid_total_tasks={grid_total_tasks}")
    print(f"worker_task_ids={' '.join(str(value) for value in task_ids)}")

    pending_runs = []
    for selected_task_id in task_ids:
        selection = decode_task(selected_task_id, bh_dists, fs_gev, mus)
        run_id = selected_run_name(selection, args.mtot_source_min)
        run_path = output_dir / run_id
        print(
            "task={task_id}/{last} i_bh={i_bh} i_f={i_f} i_mu={i_mu} "
            "MBH=[{m_bh_min:g},{m_bh_max:g}] beta={beta:g} "
            "f_GeV={f_GeV:.8e} mu={mu:.8e} run_id={run_id}".format(
                **selection,
                last=grid_total_tasks - 1,
                run_id=run_id,
            )
        )
        existing = None if args.overwrite else existing_rate_only_run(run_path)
        if existing is not None:
            mismatches = existing_run_configuration_mismatches(
                existing.metadata,
                n_samples=args.n_samples,
                n_batches=args.n_batches,
                detector=args.detector,
                et_detector=args.et_detector,
                mtot_source_min=args.mtot_source_min,
                mtot_source_max=args.mtot_source_max,
                dl2_mtot_z_max=args.dl2_mtot_z_max,
                selection=selection,
                et_dl2_mtot_z_max=args.et_dl2_mtot_z_max,
                r_max_model=args.r_max_model,
                r_infl_A=args.r_infl_A,
                r_infl_B=args.r_infl_B,
                p0=args.p0,
                xi=args.xi,
                population_model=args.population_model,
                population_age_gyr=args.population_age_gyr,
                population_k=args.population_k,
                invalid_cloud_state_policy=args.invalid_cloud_state_policy,
                cloud_response_q_policy=args.cloud_response_q_policy,
                kernel_fingerprint=kernel_fingerprint,
                cloud_qc_reader_version=CLOUD_QC_READER_VERSION,
                cloud_qc_table_sha256=qc_table_sha256,
                detector_tables_sha256=(detector_tables_sha256 if saved_plan is not None
                                        or "detector_tables_sha256" in existing.metadata.get("detector_configuration", {})
                                        else None),
                rebuilt_provenance=rebuilt_provenance,
                require_p_low=args.require_p_low,
                probability_threshold=args.probability_threshold,
                spin_distribution=args.spin_distribution,
                gaussian_spin_mean=args.gaussian_spin_mean,
                gaussian_spin_sigma=args.gaussian_spin_sigma,
                bh_age_min_yr=args.bh_age_min_yr,
                bh_age_max_yr=args.bh_age_max_yr,
            )
            if mismatches:
                mismatch_text = ", ".join(mismatches)
                raise ValueError(
                    f"Existing run has incompatible production settings ({mismatch_text}): "
                    f"{run_path}. Use a different OUTPUT_DIR or set OVERWRITE_RUNS=1."
                )
            print(
                f"Existing rate-only run found; skipping. "
                f"rate={existing.estimate.mean.rate:.6e} "
                f"stderr={existing.estimate.stderr.rate:.3e}"
            )
            continue
        pending_runs.append((selection, run_id, run_path))

    if args.dry_run or not pending_runs:
        if args.dry_run:
            print("Dry run only; no files written.")
        else:
            print("All worker task IDs already have compatible outputs.")
        return

    shared_start = perf_counter()
    cloud_tab = prepare_cloud_choice_tab_data(
        results_dir=results_dir,
        required_q_values=REQUIRED_OMEGA_KERNEL_Q,
        selected_q_values=REQUIRED_OMEGA_KERNEL_Q,
        require_probability_kernel=args.require_p_low,
    )
    cloud_qc_tab = prepare_cloud_qc_tab_data(qc_table)
    print(f"shared_input_load_seconds={perf_counter() - shared_start:.1f}")

    for index, (selection, run_id, run_path) in enumerate(pending_runs, start=1):
        start = perf_counter()
        print(
            f"worker_point={index}/{len(pending_runs)} "
            f"global_task_id={selection['task_id']}"
        )
        parameters = build_cosmological_rate_parameters(
            n_samples=args.n_samples,
            n_batches=args.n_batches,
            selection=selection,
            d_l2_tab=d_l2_tab,
            vdet_cosmo_tab=vdet_cosmo_tab,
            d_l2_tab_et=d_l2_tab_et,
            vdet_cosmo_tab_et=vdet_cosmo_tab_et,
            detector=args.detector,
            detector_et=None if args.et_detector == "none" else secondary_detector,
            cloud_tab=cloud_tab,
            cloud_qc_tab=cloud_qc_tab,
            r_max_model=args.r_max_model,
            r_infl_A=args.r_infl_A,
            r_infl_B=args.r_infl_B,
            p0=args.p0,
            xi=args.xi,
            population_model=args.population_model,
            population_age_gyr=args.population_age_gyr,
            population_k=args.population_k,
            invalid_cloud_state_policy=args.invalid_cloud_state_policy,
            cloud_response_q_policy=args.cloud_response_q_policy,
            require_p_low=args.require_p_low,
            probability_threshold=args.probability_threshold,
            spin_distribution=args.spin_distribution,
            gaussian_spin_mean=args.gaussian_spin_mean,
            gaussian_spin_sigma=args.gaussian_spin_sigma,
            bh_age_min_yr=args.bh_age_min_yr,
            bh_age_max_yr=args.bh_age_max_yr,
        )
        estimate = detection_rate_tot(**parameters)
        validate_nonnegative_rate_estimate(estimate)
        save_rate_only_run(
            run_path,
            run_id,
            estimate,
            parameters,
            overwrite=args.overwrite,
            detector_configuration={
                "detector": args.detector,
                "et_detector": args.et_detector,
                "active_detectors": [args.detector] if args.et_detector == "none" else [args.detector, args.et_detector],
                "et_columns_active": args.et_detector != "none",
                "detector_tables_sha256": detector_tables_sha256,
                "detector_fallback_version": (
                    DETECTOR_FALLBACK_VERSION
                    if normalize_detector_name(secondary_detector) != normalize_detector_name(args.detector)
                    else None
                ),
                "cosmological_volume": True,
                "dL2_table": d_l2_path,
                "Vdet_cosmo_table": vdet_path,
                "dL2_table_et": d_l2_et_path,
                "Vdet_cosmo_table_et": vdet_et_path,
                "Mtot_source_min_Msun": args.mtot_source_min,
                "Mtot_source_max_Msun": args.mtot_source_max,
                "Mtot_redshifted_max_Msun": args.dl2_mtot_z_max,
                "Mtot_redshifted_max_ET_Msun": args.et_dl2_mtot_z_max,
                "r_max_model": args.r_max_model,
                "r_infl_A": args.r_infl_A,
                "r_infl_B": args.r_infl_B,
                "mass_segregation_p0": args.p0,
                "variance_correction_xi": args.xi,
                "kernel_results_dir": results_dir,
                "kernel_required_q": REQUIRED_OMEGA_KERNEL_Q,
                "kernel_n_omega": REQUIRED_OMEGA_GRID.size,
                "kernel_fingerprint_sha256": kernel_fingerprint,
                "cloud_qc_reader_version": CLOUD_QC_READER_VERSION,
                "cloud_qc_table": qc_table,
                "cloud_qc_table_sha256": qc_table_sha256,
                **rebuilt_provenance,
                "require_p_low": args.require_p_low,
                "probability_threshold": args.probability_threshold,
                "spin_distribution": args.spin_distribution,
                "gaussian_spin_mean": args.gaussian_spin_mean,
                "gaussian_spin_sigma": args.gaussian_spin_sigma,
                "BH_age_distribution": "log_uniform",
                "BH_age_min_yr": args.bh_age_min_yr,
                "BH_age_max_yr": args.bh_age_max_yr,
            },
        )
        elapsed = perf_counter() - start
        age_tag = BH_age_distribution_tag(
            parameters["BH_age_distribution"],
            parameters["BH_age_yr"],
            parameters["BH_age_min_yr"],
            parameters["BH_age_max_yr"],
        )
        print(
            f"Saved {run_path}\n"
            f"rate={estimate.mean.rate:.6e} +/- {estimate.stderr.rate:.3e} yr^-1 "
            f"rate_et={estimate.mean.rate_et:.6e} +/- {estimate.stderr.rate_et:.3e} yr^-1 "
            f"merger={estimate.mean.rate_merger:.6e} Mpc^-3 yr^-1 "
            f"elapsed_seconds={elapsed:.1f} age={age_tag}"
        )


if __name__ == "__main__":
    main()
