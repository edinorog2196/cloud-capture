"""Versioned I/O for encounter transfers, probabilities, and response tables."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "input"
CLOUD_INPUT_DIR = INPUT_DIR / "cloud"
DETECTOR_INPUT_DIR = INPUT_DIR / "detectors"
OBSERVATION_DIR = INPUT_DIR / "observations"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output"
FIGURES_DIR = PROJECT_ROOT / "figures"

# The release grid omits one unused source-file checksum from manifest_json.
# All other NPZ members match the original scan input byte for byte.
SCAN_GRID_SHA256 = "d1e299d44f4b8b67942736a8f499a7d778a9ee1dc6395d5ce9ce7d403ee44cc0"
RELEASE_GRID_SHA256 = "3b0cf7f4f5e455d9eb1501941d8e3bc8c2b0a0e01f6fc265dbeebbf8532d35a0"

# The v2 library applies the same regular-wave algorithm to both states.
CONTINUUM_VERSION = "regular-coulomb-v1"
RESPONSE_LIBRARY = Path("data/output/responses_coulomb_v2")

TABLE_SCHEMA_VERSION = 1
ENCOUNTER_TABLE_SCHEMA_VERSION = 2
ENCOUNTER_BUNDLE_SCHEMA_VERSION = 1
ENHANCEMENT_TABLE_SCHEMA_VERSION = 3
ENCOUNTER_TABLE_TYPE = "encounter_table"
ENCOUNTER_BUNDLE_TYPE = "encounter_bundle"
S_TABLE_TYPE = "capture_response_table"
ENHANCEMENT_TABLE_TYPE = "capture_enhancement_table"
RESPONSE_COORDINATE_NAME = "xi"
RESPONSE_COORDINATE_FORMULA = "v^2/(2*q*qc_ref*alpha_ref^2*(1+q))"


def state_label(state: Sequence[int]) -> str:
    """Return the compact ``nlm`` label for a hydrogenic cloud state.

    Args:
        state (Sequence[int]): Three integers specifying ``(n, l, m)``.

    Returns:
        str: Concatenated state label, for example ``"211"``.
    """
    state_tuple = tuple(int(value) for value in state)
    if len(state_tuple) != 3:
        raise ValueError("state must contain exactly (n, l, m)")
    return "".join(str(value) for value in state_tuple)


def format_parameter(value: float) -> str:
    """Format a floating-point parameter for a stable table filename.

    Args:
        value (float): Numeric parameter to encode.

    Returns:
        str: Positional representation without unnecessary trailing zeros.
    """
    return np.format_float_positional(float(value), trim="-")


def encounter_table_path(
    results_dir: str | Path,
    state: Sequence[int],
    channel: str,
    alpha: float,
    q: float,
    observable: str = "energy",
) -> Path:
    """Build the encounter-table path for one channel and observable.

    Args:
        results_dir (str | Path): Directory containing generated tables.
        state (Sequence[int]): Initial cloud state ``(n, l, m)``.
        channel (str): Transition channel, ``"b2b"`` or ``"b2f"``.
        alpha (float): Reference gravitational fine-structure constant.
        q (float): Binary mass ratio ``M2/M1``.
        observable (str): ``"energy"``, ``"angular_momentum"``, or
            ``"transition_probability"``.

    Returns:
        Path: Deterministic path for the requested encounter table.
    """
    if channel not in {"b2b", "b2f"}:
        raise ValueError("channel must be 'b2b' or 'b2f'")
    suffix_by_observable = {
        "energy": "dEs",
        "angular_momentum": "dLzs",
        "transition_probability": "dPs",
    }
    try:
        suffix = suffix_by_observable[observable]
    except KeyError as exc:
        raise ValueError(f"unsupported observable: {observable}") from exc
    filename = (
        f"{state_label(state)}_{channel}_flyby_{suffix}_"
        f"alpha_{format_parameter(alpha)}_q_{format_parameter(q)}.npz"
    )
    return Path(results_dir) / filename


def encounter_bundle_path(
    results_dir: str | Path,
    state: Sequence[int],
    alpha: float,
    q: float,
) -> Path:
    """Build the path for one shared-amplitude encounter bundle."""
    return Path(results_dir) / (
        f"{state_label(state)}_encounter_bundle_"
        f"alpha_{format_parameter(alpha)}_q_{format_parameter(q)}.npz"
    )


def s_table_path(
    results_dir: str | Path,
    state: Sequence[int],
    q: float,
) -> Path:
    """Build the capture-response path for a cloud state and mass ratio.

    Args:
        results_dir (str | Path): Directory containing generated tables.
        state (Sequence[int]): Initial cloud state ``(n, l, m)``.
        q (float): Binary mass ratio ``M2/M1``.

    Returns:
        Path: Path of the state-specific response archive.
    """
    return Path(results_dir) / (
        f"S_{state_label(state)}_q_{format_parameter(q)}.npz"
    )


def enhancement_table_path(
    results_dir: str | Path,
    state: Sequence[int],
    q: float,
) -> Path:
    """Build the path for a pericenter-space cloud enhancement table.

    Args:
        results_dir (str | Path): Directory containing generated tables.
        state (Sequence[int]): Initial hydrogenic cloud state.
        q (float): Binary mass ratio ``M2/M1``.

    Returns:
        Path: Deterministic enhancement-table path.
    """
    return Path(results_dir) / (
        f"enhancement_{state_label(state)}_q_{format_parameter(q)}.npz"
    )


@dataclass(frozen=True)
class EncounterTable:
    """One encounter observable tabulated for an initial cloud state.

    At y = r_p/r_B, each channel stores one of P = sum_j P_sj,
    Delta E/M1 = -q_c sum_j (Delta E_js/mu) P_sj, or
    Delta L_z/(G M1^2) = -(q_c/alpha) sum_j (m_j-m_s) P_sj.
    The continuum sum includes integral d(k r_B)/(2 pi) with a
    dimensionless continuum probability density. See Khalaf et al.
    (arXiv:2609.12052v1), Eqs. (S20), (S24)-(S25), (S28), (S33).
    The code uses the same 1/alpha angular-momentum weight for bound and
    continuum states. In Eq. (S34) the printed continuum prefactor lacks
    this 1/alpha relative to the probability normalization of Eq. (S20)."""
    state: tuple[int, int, int]
    channel: str
    observable: str
    alpha: float
    q: float
    qc: float
    inclinations: np.ndarray
    yp: np.ndarray
    values: np.ndarray
    ascending: float
    pericenter: float
    metadata: dict[str, Any]
    pericenters: np.ndarray | None = None
    pericenter_evaluated_mask: np.ndarray | None = None

    @property
    def has_pericenter_grid(self) -> bool:
        """Whether this table stores an explicit argument-of-pericenter axis."""
        return self.pericenters is not None


@dataclass(frozen=True)
class EncounterBundle:
    """Shared-grid b2b/b2f probability, energy, and angular-momentum data.

    At y = r_p/r_B, each channel stores one of P = sum_j P_sj,
    Delta E/M1 = -q_c sum_j (Delta E_js/mu) P_sj, or
    Delta L_z/(G M1^2) = -(q_c/alpha) sum_j (m_j-m_s) P_sj.
    The continuum sum includes integral d(k r_B)/(2 pi) with a
    dimensionless continuum probability density. See Khalaf et al.
    (arXiv:2609.12052v1), Eqs. (S20), (S24)-(S25), (S28), (S33).
    The code uses the same 1/alpha angular-momentum weight for bound and
    continuum states. In Eq. (S34) the printed continuum prefactor lacks
    this 1/alpha relative to the probability normalization of Eq. (S20).

    All six observable arrays and both sample masks have shape
    ``(n_inclinations, n_pericenters, n_yp)``. ``cutoff_yp`` and
    ``pericenter_evaluated_mask`` have shape
    ``(n_inclinations, n_pericenters)``.
    """

    state: tuple[int, int, int]
    alpha: float
    q: float
    qc: float
    inclinations: np.ndarray
    pericenters: np.ndarray
    yp: np.ndarray
    probability_b2b: np.ndarray
    energy_b2b: np.ndarray
    angular_momentum_b2b: np.ndarray
    probability_b2f: np.ndarray
    energy_b2f: np.ndarray
    angular_momentum_b2f: np.ndarray
    pericenter_evaluated_mask: np.ndarray
    computed_mask: np.ndarray
    perturbative_valid_mask: np.ndarray
    cutoff_yp: np.ndarray
    ascending: float
    metadata: dict[str, Any]

    @property
    def is_complete(self) -> bool:
        """Whether every track reaches its grid end or perturbative cutoff."""
        return _encounter_bundle_complete(
            self.yp,
            self.computed_mask,
            self.cutoff_yp,
        )


@dataclass(frozen=True)
class CaptureResponseTable:
    """Dimensionless capture response and its two reference cross sections.

    The response coordinate is xi = w^2/[2 q q_c alpha^2(1+q)]. The
    tabulated S(xi) equals (sigma_cap/sigma_GW) alpha^(10/7)
    (1+q)^(1/7)/q_c^(2/7). These are the project's scaled variables for
    the focusing cross section of Khalaf et al. (arXiv:2609.12052v1),
    Eq. (4), and generalize Tomaselli et al. (arXiv:2305.15460v4),
    Eq. (3.13), with the finite-q normalization shown above."""
    state: tuple[int, int, int]
    q: float
    alpha_ref: float
    qc_ref: float
    inclinations: np.ndarray
    velocity: np.ndarray
    # Historical archive key.  Physically this grid is the response coordinate
    # xi = v^2 / (2 q qc alpha^2 (1 + q)).
    chi: np.ndarray
    response: np.ndarray
    sigma_capture: np.ndarray
    sigma_gw: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class EnhancementTable:
    """Signed energy and transition-probability kernels in pericenter space.

    K = (Delta E_cloud/M1)/(q_c q^2 alpha^2) = -calE, and
    P_kernel = (P_b2b+P_b2f)/q^2. The archived signs refer to the orbit.
    These definitions use Khalaf et al. (arXiv:2609.12052v1), Eqs. (S20), (S24),
    (S31)-(S32).
    """

    state: tuple[int, int, int]
    q: float
    alpha_ref: float
    qc_ref: float
    inclinations: np.ndarray
    yp: np.ndarray
    K: np.ndarray
    P_kernel: np.ndarray | None
    wmax_sq_enhancement: np.ndarray | None
    trusted_yp_min: float
    trusted_yp_max: float
    metadata: dict[str, Any]
    pericenters: np.ndarray | None = None
    pericenter_evaluated_mask: np.ndarray | None = None

    @property
    def enhancement_ref(self) -> np.ndarray | None:
        """Backward-compatible alias for ``wmax_sq_enhancement``.

        At fixed pericenter the stored ratio is E_w = w_max,tot^2 / w_max,GW^2.
        The producer floors E_w at one. This is its diagnostic built from
        Khalaf et al. (arXiv:2609.12052v1), Eqs. (S36)-(S37).
        """
        return self.wmax_sq_enhancement


def _atomic_savez(path: Path, compressed: bool, **arrays: Any) -> None:
    """Write an NPZ archive through a temporary file and atomically replace it.

    Args:
        path (Path): Destination archive path.
        compressed (bool): Whether to use NumPy compression.
        **arrays (Any): Named arrays or scalar values stored in the archive.

    Returns:
        None: The function writes the archive in place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    save = np.savez_compressed if compressed else np.savez
    with temporary.open("wb") as handle:
        save(handle, **arrays)
    temporary.replace(path)


def _metadata_json(metadata: Mapping[str, Any] | None) -> np.ndarray:
    """Serialize optional metadata as a deterministic scalar JSON array.

    Args:
        metadata (Mapping[str, Any] | None): JSON-serializable metadata.

    Returns:
        np.ndarray: Zero-dimensional Unicode array containing JSON text.
    """
    return np.asarray(json.dumps(dict(metadata or {}), sort_keys=True))


def _validate_state(state: Sequence[int]) -> tuple[int, int, int]:
    """Validate and normalize a hydrogenic ``(n, l, m)`` state tuple.

    Args:
        state (Sequence[int]): Candidate state quantum numbers.

    Returns:
        tuple[int, int, int]: Validated ``(n, l, m)`` tuple.
    """
    values = tuple(int(value) for value in state)
    if len(values) != 3:
        raise ValueError("state must contain exactly (n, l, m)")
    n, l, m = values
    if n <= 0 or l < 0 or abs(m) > l or l >= n:
        raise ValueError(f"invalid hydrogenic state: {values}")
    return values


def _validate_grid(name: str, values: Any, *, positive: bool = False) -> np.ndarray:
    """Return a finite one-dimensional grid, optionally requiring positivity.

    Args:
        name (str): Grid name used in validation errors.
        values (Any): Array-like grid values.
        positive (bool): Require every entry to be strictly positive.

    Returns:
        np.ndarray: Validated floating-point grid.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    if positive and np.any(array <= 0.0):
        raise ValueError(f"{name} must be strictly positive")
    return array


def _validate_inclinations(values: Any) -> np.ndarray:
    """Validate a strictly increasing inclination grid in ``[0, pi]``.

    Args:
        values (Any): Array-like inclination values in radians.

    Returns:
        np.ndarray: Validated floating-point inclination grid.
    """
    array = _validate_grid("inclinations", values)
    if np.any(array < 0.0) or np.any(array > np.pi):
        raise ValueError("inclinations must lie in [0, pi]")
    if np.any(np.diff(array) <= 0.0):
        raise ValueError("inclinations must be strictly increasing")
    return array


def _validate_pericenters(values: Any) -> np.ndarray:
    """Validate a strictly increasing argument-of-pericenter grid."""
    array = _validate_grid("pericenters", values)
    if np.any(array < 0.0) or np.any(array >= 2.0 * np.pi):
        raise ValueError("pericenters must lie in [0, 2*pi)")
    if np.any(np.diff(array) <= 0.0):
        raise ValueError("pericenters must be strictly increasing")
    return array


def save_encounter_table(
    path: str | Path,
    *,
    state: Sequence[int],
    channel: str,
    observable: str,
    alpha: float,
    q: float,
    qc: float,
    inclinations: Any,
    yp: Any,
    values: Any,
    ascending: float = 0.0,
    pericenter: float = 0.0,
    pericenters: Any | None = None,
    pericenter_evaluated_mask: Any | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Validate and save one bound-bound or bound-free encounter table.

    Args:
        path (str | Path): Output archive path.
        state (Sequence[int]): Initial cloud state ``(n, l, m)``.
        channel (str): ``"b2b"`` or ``"b2f"``.
        observable (str): ``"energy"``, ``"angular_momentum"``, or
            ``"transition_probability"``.
        alpha (float): Gravitational fine-structure constant.
        q (float): Binary mass ratio ``M2/M1``.
        qc (float): Cloud-to-primary mass ratio.
        inclinations (Any): One-dimensional inclination grid in radians.
        yp (Any): One-dimensional dimensionless pericenter grid.
        values (Any): Legacy array shaped ``(n_inclinations, n_yp)``, or
            ``(n_inclinations, n_pericenters, n_yp)`` with an omega grid.
        ascending (float): Longitude of ascending node in radians.
        pericenter (float): Single argument of pericenter in radians.
        pericenters (Any | None): Optional one-dimensional argument-of-
            pericenter grid. When supplied, ``values`` must have shape
            ``(n_inclinations, n_pericenters, n_yp)``.
        pericenter_evaluated_mask (Any | None): Boolean array shaped
            ``(n_inclinations, n_pericenters)``. False entries identify values
            copied by an exact angular symmetry rather than independently
            evaluated.
        metadata (Mapping[str, Any] | None): Optional run metadata.

    Returns:
        Path: Path of the saved archive.
    """
    state_tuple = _validate_state(state)
    inclinations_array = _validate_inclinations(inclinations)
    yp_array = _validate_grid("yp", yp, positive=True)
    values_array = np.asarray(values, dtype=float)
    pericenters_array = None
    evaluated_mask_array = None
    if pericenters is None:
        if pericenter_evaluated_mask is not None:
            raise ValueError(
                "pericenter_evaluated_mask requires an explicit pericenters grid"
            )
        expected_shape = (inclinations_array.size, yp_array.size)
    else:
        pericenters_array = _validate_pericenters(pericenters)
        expected_shape = (
            inclinations_array.size,
            pericenters_array.size,
            yp_array.size,
        )
        if pericenter_evaluated_mask is None:
            evaluated_mask_array = np.ones(expected_shape[:2], dtype=bool)
        else:
            evaluated_mask_array = np.asarray(
                pericenter_evaluated_mask, dtype=bool
            )
            if evaluated_mask_array.shape != expected_shape[:2]:
                raise ValueError(
                    "pericenter_evaluated_mask has shape "
                    f"{evaluated_mask_array.shape}; expected {expected_shape[:2]}"
                )
        if not np.all(np.any(evaluated_mask_array, axis=1)):
            raise ValueError(
                "every inclination must have at least one evaluated pericenter"
            )
    if values_array.shape != expected_shape:
        raise ValueError(
            f"values has shape {values_array.shape}; expected {expected_shape}"
        )
    if not np.all(np.isfinite(values_array)):
        raise ValueError("values contains non-finite entries")
    if channel not in {"b2b", "b2f"}:
        raise ValueError("channel must be 'b2b' or 'b2f'")
    if observable not in {
        "energy",
        "angular_momentum",
        "transition_probability",
    }:
        raise ValueError(f"unsupported observable: {observable}")

    output_path = Path(path)
    arrays = {
        "schema_version": np.asarray(
            ENCOUNTER_TABLE_SCHEMA_VERSION, dtype=np.int64
        ),
        "table_type": np.asarray(ENCOUNTER_TABLE_TYPE),
        "state": np.asarray(state_tuple, dtype=np.int64),
        "channel": np.asarray(channel),
        "observable": np.asarray(observable),
        "alpha": np.asarray(alpha, dtype=float),
        "q": np.asarray(q, dtype=float),
        "qc": np.asarray(qc, dtype=float),
        "inclinations": inclinations_array,
        "yp": yp_array,
        "values": values_array,
        "ascending": np.asarray(ascending, dtype=float),
        "pericenter": np.asarray(pericenter, dtype=float),
        "metadata_json": _metadata_json(metadata),
    }
    if pericenters_array is not None:
        arrays.update({
            "pericenters": pericenters_array,
            "pericenter_evaluated_mask": evaluated_mask_array,
        })
    _atomic_savez(output_path, compressed=False, **arrays)
    return output_path


def _read_scalar(data: np.lib.npyio.NpzFile, key: str) -> Any:
    """Read a required zero-dimensional value from an open NPZ archive.

    Args:
        data (np.lib.npyio.NpzFile): Open archive.
        key (str): Scalar field name.

    Returns:
        Any: Native scalar value stored under ``key``.
    """
    array = np.asarray(data[key])
    if array.shape != ():
        raise ValueError(f"{key} must be a scalar")
    return array.item()


def _require_keys(data: np.lib.npyio.NpzFile, keys: set[str], path: Path) -> None:
    """Raise an error when an NPZ archive lacks required schema fields.

    Args:
        data (np.lib.npyio.NpzFile): Open archive.
        keys (set[str]): Required field names.
        path (Path): Archive path used in error messages.

    Returns:
        None: Validation succeeds silently.
    """
    missing = sorted(keys.difference(data.files))
    if missing:
        raise ValueError(f"{path} is missing required fields: {missing}")


def _load_header(
    data: np.lib.npyio.NpzFile,
    path: Path,
    expected_type: str,
    required_keys: set[str],
) -> dict[str, Any]:
    """Validate common schema fields and decode state and metadata values.

    Args:
        data (np.lib.npyio.NpzFile): Open archive.
        path (Path): Archive path used in errors.
        expected_type (str): Required table-type identifier.
        required_keys (set[str]): Additional schema fields to require.

    Returns:
        dict[str, Any]: Validated state and decoded metadata.
    """
    _require_keys(
        data,
        {"schema_version", "table_type", "state", "metadata_json"} | required_keys,
        path,
    )
    version = int(_read_scalar(data, "schema_version"))
    supported_versions = (
        {1, ENCOUNTER_TABLE_SCHEMA_VERSION}
        if expected_type == ENCOUNTER_TABLE_TYPE
        else {TABLE_SCHEMA_VERSION}
    )
    if expected_type == ENHANCEMENT_TABLE_TYPE:
        supported_versions = {1, 2, ENHANCEMENT_TABLE_SCHEMA_VERSION}
    if version not in supported_versions:
        raise ValueError(
            f"unsupported schema version {version} in {path}; "
            f"expected one of {sorted(supported_versions)}"
        )
    table_type = str(_read_scalar(data, "table_type"))
    if table_type != expected_type:
        raise ValueError(
            f"{path} contains table_type={table_type!r}; expected {expected_type!r}"
        )
    try:
        metadata = json.loads(str(_read_scalar(data, "metadata_json")))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid metadata_json in {path}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"metadata_json in {path} must encode an object")
    return {
        "state": _validate_state(data["state"]),
        "metadata": metadata,
    }


def load_encounter_table(
    path: str | Path,
    *,
    allow_incomplete: bool = False,
) -> EncounterTable:
    """Load and validate a versioned encounter table from disk.

    Args:
        path (str | Path): Encounter archive path.
        allow_incomplete (bool): Permit checkpoint tables with missing columns.

    Returns:
        EncounterTable: Validated table data and metadata.
    """
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"encounter table not found: {input_path}")
    with np.load(input_path, allow_pickle=False) as data:
        header = _load_header(
            data,
            input_path,
            ENCOUNTER_TABLE_TYPE,
            {
                "channel", "observable", "alpha", "q", "qc", "inclinations",
                "yp", "values", "ascending", "pericenter",
            },
        )
        inclinations = _validate_inclinations(data["inclinations"])
        yp = _validate_grid("yp", data["yp"], positive=True)
        values = np.asarray(data["values"], dtype=float)
        pericenters = None
        pericenter_evaluated_mask = None
        if "pericenters" in data:
            pericenters = _validate_pericenters(data["pericenters"])
            if "pericenter_evaluated_mask" not in data:
                raise ValueError(
                    f"{input_path} has pericenters but no "
                    "pericenter_evaluated_mask"
                )
            pericenter_evaluated_mask = np.asarray(
                data["pericenter_evaluated_mask"], dtype=bool
            )
            expected_mask_shape = (inclinations.size, pericenters.size)
            if pericenter_evaluated_mask.shape != expected_mask_shape:
                raise ValueError(
                    "pericenter_evaluated_mask in "
                    f"{input_path} has shape {pericenter_evaluated_mask.shape}; "
                    f"expected {expected_mask_shape}"
                )
            if not np.all(np.any(pericenter_evaluated_mask, axis=1)):
                raise ValueError(
                    f"{input_path} has an inclination with no evaluated pericenter"
                )
            expected_shape = (*expected_mask_shape, yp.size)
        else:
            expected_shape = (inclinations.size, yp.size)
        if values.shape != expected_shape:
            raise ValueError(
                f"values in {input_path} has shape {values.shape}; "
                f"expected {expected_shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"values in {input_path} contains non-finite entries")
        completed_points = header["metadata"].get("completed_points", yp.size)
        if not allow_incomplete and int(completed_points) < yp.size:
            raise ValueError(
                f"encounter table is incomplete: {input_path} "
                f"({completed_points}/{yp.size} points)"
            )
        return EncounterTable(
            state=header["state"],
            channel=str(_read_scalar(data, "channel")),
            observable=str(_read_scalar(data, "observable")),
            alpha=float(_read_scalar(data, "alpha")),
            q=float(_read_scalar(data, "q")),
            qc=float(_read_scalar(data, "qc")),
            inclinations=inclinations,
            yp=yp,
            values=values,
            ascending=float(_read_scalar(data, "ascending")),
            pericenter=float(_read_scalar(data, "pericenter")),
            metadata=header["metadata"],
            pericenters=pericenters,
            pericenter_evaluated_mask=pericenter_evaluated_mask,
        )


def encounter_table_complete(
    path: str | Path,
    expected_points: int,
    expected_inclinations: Sequence[float],
) -> bool:
    """Check whether a checkpoint covers the requested grid and inclinations.

    Args:
        path (str | Path): Encounter-table path.
        expected_points (int): Required number of completed pericenter points.
        expected_inclinations (Sequence[float]): Required inclination grid in radians.

    Returns:
        bool: True only when both the point count and inclination grid match.
    """
    input_path = Path(path)
    if not input_path.is_file():
        return False
    table = load_encounter_table(input_path, allow_incomplete=True)
    requested = np.asarray(expected_inclinations, dtype=float)
    return (
        int(table.metadata.get("completed_points", 0)) == expected_points
        and np.array_equal(table.inclinations, requested)
    )


def validate_encounter_pair(
    b2b: EncounterTable,
    b2f: EncounterTable,
    *,
    observable: str,
) -> None:
    """Require compatible bound-bound and bound-free tables for interpolation.

    Args:
        b2b (EncounterTable): Bound-bound table.
        b2f (EncounterTable): Bound-free table.
        observable (str): Observable both tables must contain.

    Returns:
        None: Compatible tables pass validation silently.
    """
    if b2b.channel != "b2b" or b2f.channel != "b2f":
        raise ValueError("encounter pair must contain b2b and b2f tables")
    if b2b.observable != observable or b2f.observable != observable:
        raise ValueError(f"encounter tables must contain {observable}")
    if b2b.state != b2f.state:
        raise ValueError("b2b and b2f tables use different cloud states")
    for name in ("alpha", "q", "qc", "ascending", "pericenter"):
        if not np.isclose(getattr(b2b, name), getattr(b2f, name), rtol=0.0, atol=1e-14):
            raise ValueError(f"b2b and b2f tables have different {name}")
    if not np.array_equal(b2b.inclinations, b2f.inclinations):
        raise ValueError("b2b and b2f tables have different inclination grids")
    if (b2b.pericenters is None) != (b2f.pericenters is None):
        raise ValueError("b2b and b2f tables use different pericenter layouts")
    if b2b.pericenters is not None:
        if not np.array_equal(b2b.pericenters, b2f.pericenters):
            raise ValueError("b2b and b2f tables use different pericenter grids")
        if not np.array_equal(
            b2b.pericenter_evaluated_mask,
            b2f.pericenter_evaluated_mask,
        ):
            raise ValueError(
                "b2b and b2f tables use different evaluated-pericenter masks"
            )


_BUNDLE_VALUE_NAMES = (
    "probability_b2b",
    "energy_b2b",
    "angular_momentum_b2b",
    "probability_b2f",
    "energy_b2f",
    "angular_momentum_b2f",
)


def _validate_bundle_mask(name: str, values: Any, shape: tuple[int, ...]) -> np.ndarray:
    """Validate one boolean encounter-bundle mask."""
    array = np.asarray(values, dtype=bool)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}; expected {shape}")
    return array


def _encounter_bundle_complete(
    yp: np.ndarray,
    computed_mask: np.ndarray,
    cutoff_yp: np.ndarray,
) -> bool:
    """Return whether all tracks finish normally or at a sampled cutoff.

    A track without a cutoff is complete only after every ``yp`` sample has
    been evaluated. A terminated track is complete after the cutoff sample and
    every larger-pericenter sample have been evaluated; smaller pericenters are
    intentionally outside the perturbative domain.
    """
    for angle_index in np.ndindex(cutoff_yp.shape):
        cutoff = cutoff_yp[angle_index]
        required = np.ones(yp.shape, dtype=bool)
        if np.isfinite(cutoff):
            required = yp >= cutoff
        if not np.all(computed_mask[angle_index][required]):
            return False
    return True


def _validate_encounter_bundle_payload(
    *,
    inclinations: Any,
    pericenters: Any,
    yp: Any,
    probability_b2b: Any,
    energy_b2b: Any,
    angular_momentum_b2b: Any,
    probability_b2f: Any,
    energy_b2f: Any,
    angular_momentum_b2f: Any,
    pericenter_evaluated_mask: Any,
    computed_mask: Any,
    perturbative_valid_mask: Any,
    cutoff_yp: Any,
) -> dict[str, np.ndarray]:
    """Validate and normalize the array portion of an encounter bundle."""
    inclinations_array = _validate_inclinations(inclinations)
    pericenters_array = _validate_pericenters(pericenters)
    yp_array = _validate_grid("yp", yp, positive=True)
    if yp_array.size > 1:
        differences = np.diff(yp_array)
        if not (np.all(differences > 0.0) or np.all(differences < 0.0)):
            raise ValueError("yp must be strictly monotonic")

    angle_shape = (inclinations_array.size, pericenters_array.size)
    sample_shape = (*angle_shape, yp_array.size)
    evaluated = _validate_bundle_mask(
        "pericenter_evaluated_mask",
        pericenter_evaluated_mask,
        angle_shape,
    )
    if not np.all(np.any(evaluated, axis=1)):
        raise ValueError(
            "every inclination must have at least one evaluated pericenter"
        )
    computed = _validate_bundle_mask("computed_mask", computed_mask, sample_shape)
    valid = _validate_bundle_mask(
        "perturbative_valid_mask",
        perturbative_valid_mask,
        sample_shape,
    )
    if np.any(valid & ~computed):
        raise ValueError(
            "perturbative_valid_mask cannot be true where computed_mask is false"
        )

    arrays: dict[str, np.ndarray] = {
        "inclinations": inclinations_array,
        "pericenters": pericenters_array,
        "yp": yp_array,
        "pericenter_evaluated_mask": evaluated,
        "computed_mask": computed,
        "perturbative_valid_mask": valid,
    }
    raw_values = {
        "probability_b2b": probability_b2b,
        "energy_b2b": energy_b2b,
        "angular_momentum_b2b": angular_momentum_b2b,
        "probability_b2f": probability_b2f,
        "energy_b2f": energy_b2f,
        "angular_momentum_b2f": angular_momentum_b2f,
    }
    for name, values in raw_values.items():
        array = np.asarray(values, dtype=float)
        if array.shape != sample_shape:
            raise ValueError(
                f"{name} has shape {array.shape}; expected {sample_shape}"
            )
        if np.any(np.isinf(array)):
            raise ValueError(f"{name} contains infinite entries")
        if np.any(np.isnan(array) & computed):
            raise ValueError(
                f"{name} contains NaN where computed_mask is true"
            )
        if name.startswith("probability_") and np.any(array[computed] < 0.0):
            raise ValueError(f"{name} contains negative computed probabilities")
        arrays[name] = array

    cutoff = np.asarray(cutoff_yp, dtype=float)
    if cutoff.shape != angle_shape:
        raise ValueError(
            f"cutoff_yp has shape {cutoff.shape}; expected {angle_shape}"
        )
    if np.any(np.isinf(cutoff)) or np.any(np.isfinite(cutoff) & (cutoff <= 0.0)):
        raise ValueError("cutoff_yp entries must be positive or NaN")

    for angle_index in np.ndindex(angle_shape):
        angle_cutoff = cutoff[angle_index]
        computed_track = computed[angle_index]
        valid_track = valid[angle_index]
        computed_invalid = computed_track & ~valid_track
        if not np.isfinite(angle_cutoff):
            if np.any(computed_invalid):
                raise ValueError(
                    "a track with computed perturbatively invalid values "
                    "must define cutoff_yp"
                )
            continue

        matches = np.flatnonzero(
            np.isclose(yp_array, angle_cutoff, rtol=1e-12, atol=0.0)
        )
        if matches.size != 1:
            raise ValueError("each finite cutoff_yp must match one yp grid value")
        cutoff_index = int(matches[0])
        if not computed_track[cutoff_index] or valid_track[cutoff_index]:
            raise ValueError(
                "the cutoff_yp sample must be computed and perturbatively invalid"
            )
        if np.any(valid_track[yp_array <= angle_cutoff]):
            raise ValueError("samples at or below cutoff_yp cannot be valid")
        if np.any(computed_track[yp_array > angle_cutoff] & ~valid_track[yp_array > angle_cutoff]):
            raise ValueError("computed samples above cutoff_yp must be valid")

    arrays["cutoff_yp"] = cutoff
    return arrays


def save_encounter_bundle(
    path: str | Path,
    *,
    state: Sequence[int],
    alpha: float,
    q: float,
    qc: float,
    inclinations: Any,
    pericenters: Any,
    yp: Any,
    probability_b2b: Any,
    energy_b2b: Any,
    angular_momentum_b2b: Any,
    probability_b2f: Any,
    energy_b2f: Any,
    angular_momentum_b2f: Any,
    pericenter_evaluated_mask: Any,
    computed_mask: Any,
    perturbative_valid_mask: Any,
    cutoff_yp: Any,
    ascending: float = 0.0,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save one shared-grid encounter bundle.

    NaNs are permitted only at samples where ``computed_mask`` is false. The
    first sample crossing the perturbative cutoff is retained as a finite,
    computed sample with ``perturbative_valid_mask`` false.
    """
    state_tuple = _validate_state(state)
    scalar_values = {"alpha": alpha, "q": q, "qc": qc}
    for name, value in scalar_values.items():
        if not np.isfinite(value) or float(value) <= 0.0:
            raise ValueError(f"{name} must be finite and strictly positive")
    if not np.isfinite(ascending):
        raise ValueError("ascending must be finite")
    arrays = _validate_encounter_bundle_payload(
        inclinations=inclinations,
        pericenters=pericenters,
        yp=yp,
        probability_b2b=probability_b2b,
        energy_b2b=energy_b2b,
        angular_momentum_b2b=angular_momentum_b2b,
        probability_b2f=probability_b2f,
        energy_b2f=energy_b2f,
        angular_momentum_b2f=angular_momentum_b2f,
        pericenter_evaluated_mask=pericenter_evaluated_mask,
        computed_mask=computed_mask,
        perturbative_valid_mask=perturbative_valid_mask,
        cutoff_yp=cutoff_yp,
    )
    output_path = Path(path)
    _atomic_savez(
        output_path,
        compressed=False,
        schema_version=np.asarray(ENCOUNTER_BUNDLE_SCHEMA_VERSION, dtype=np.int64),
        table_type=np.asarray(ENCOUNTER_BUNDLE_TYPE),
        state=np.asarray(state_tuple, dtype=np.int64),
        alpha=np.asarray(alpha, dtype=float),
        q=np.asarray(q, dtype=float),
        qc=np.asarray(qc, dtype=float),
        ascending=np.asarray(ascending, dtype=float),
        metadata_json=_metadata_json(metadata),
        **arrays,
    )
    return output_path


def load_encounter_bundle(
    path: str | Path,
    *,
    allow_incomplete: bool = False,
) -> EncounterBundle:
    """Load and strictly validate a versioned encounter bundle."""
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"encounter bundle not found: {input_path}")
    required = {
        "alpha", "q", "qc", "ascending", "inclinations", "pericenters", "yp",
        "pericenter_evaluated_mask", "computed_mask",
        "perturbative_valid_mask", "cutoff_yp", *_BUNDLE_VALUE_NAMES,
    }
    with np.load(input_path, allow_pickle=False) as data:
        header = _load_header(data, input_path, ENCOUNTER_BUNDLE_TYPE, required)
        version = int(_read_scalar(data, "schema_version"))
        if version != ENCOUNTER_BUNDLE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported encounter-bundle schema version {version} in "
                f"{input_path}; expected {ENCOUNTER_BUNDLE_SCHEMA_VERSION}"
            )
        alpha = float(_read_scalar(data, "alpha"))
        q = float(_read_scalar(data, "q"))
        qc = float(_read_scalar(data, "qc"))
        ascending = float(_read_scalar(data, "ascending"))
        for name, value in (("alpha", alpha), ("q", q), ("qc", qc)):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} in {input_path} must be positive and finite")
        if not np.isfinite(ascending):
            raise ValueError(f"ascending in {input_path} must be finite")
        arrays = _validate_encounter_bundle_payload(
            **{name: data[name] for name in required if name not in {"alpha", "q", "qc", "ascending"}}
        )
        if not allow_incomplete and not _encounter_bundle_complete(
            arrays["yp"], arrays["computed_mask"], arrays["cutoff_yp"]
        ):
            raise ValueError(f"encounter bundle is incomplete: {input_path}")
        return EncounterBundle(
            state=header["state"],
            alpha=alpha,
            q=q,
            qc=qc,
            ascending=ascending,
            metadata=header["metadata"],
            **arrays,
        )


def encounter_bundle_component(
    bundle: EncounterBundle,
    channel: str,
    observable: str,
) -> EncounterTable:
    """Expose one bundle component through the legacy in-memory table API.

    Perturbatively invalid and unevaluated samples are represented by NaN in
    the returned view. This helper never writes a legacy archive.
    """
    if channel not in {"b2b", "b2f"}:
        raise ValueError("channel must be 'b2b' or 'b2f'")
    attribute_by_observable = {
        "transition_probability": "probability",
        "energy": "energy",
        "angular_momentum": "angular_momentum",
    }
    try:
        prefix = attribute_by_observable[observable]
    except KeyError as exc:
        raise ValueError(f"unsupported observable: {observable}") from exc
    values = np.array(getattr(bundle, f"{prefix}_{channel}"), copy=True)
    values[~bundle.perturbative_valid_mask] = np.nan
    metadata = dict(bundle.metadata)
    metadata.update({
        "derived_from": ENCOUNTER_BUNDLE_TYPE,
        "perturbative_invalid_masked": True,
    })
    return EncounterTable(
        state=bundle.state,
        channel=channel,
        observable=observable,
        alpha=bundle.alpha,
        q=bundle.q,
        qc=bundle.qc,
        inclinations=bundle.inclinations,
        yp=bundle.yp,
        values=values,
        ascending=bundle.ascending,
        pericenter=0.0,
        metadata=metadata,
        pericenters=bundle.pericenters,
        pericenter_evaluated_mask=bundle.pericenter_evaluated_mask,
    )


def load_encounter_component(
    results_dir: str | Path,
    state: Sequence[int],
    channel: str,
    alpha: float,
    q: float,
    *,
    observable: str = "energy",
) -> EncounterTable:
    """Load one observable/channel from either new or legacy storage.

    A combined encounter bundle is authoritative when present.  Otherwise the
    legacy one-observable archive is loaded, so existing notebooks and tables
    remain usable during the migration.
    """
    bundle_path = encounter_bundle_path(results_dir, state, alpha, q)
    if bundle_path.is_file():
        return encounter_bundle_component(
            load_encounter_bundle(bundle_path), channel, observable
        )
    return load_encounter_table(
        encounter_table_path(
            results_dir,
            state,
            channel,
            alpha,
            q,
            observable=observable,
        )
    )


def save_s_table(
    path: str | Path,
    *,
    state: Sequence[int],
    q: float,
    alpha_ref: float,
    qc_ref: float,
    inclinations: Any,
    velocity: Any,
    chi: Any,
    response: Any,
    sigma_capture: Any,
    sigma_gw: Any,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Validate and save a state-specific capture-response table.

    Args:
        path (str | Path): Output archive path.
        state (Sequence[int]): Initial cloud state ``(n, l, m)``.
        q (float): Binary mass ratio ``M2/M1``.
        alpha_ref (float): Reference gravitational coupling.
        qc_ref (float): Reference cloud mass fraction.
        inclinations (Any): Inclination grid in radians.
        velocity (Any): Relative-velocity grid.
        chi (Any): Dimensionless response-coordinate grid.  The saved key is
            historical; physically this is ``xi``.
        response (Any): Scaled response for every inclination.
        sigma_capture (Any): Capture cross sections for every inclination.
        sigma_gw (Any): GW-only cross section on the velocity grid.
        metadata (Mapping[str, Any] | None): Optional provenance metadata.

    Returns:
        Path: Path of the saved archive.
    """
    state_tuple = _validate_state(state)
    inclinations_array = _validate_inclinations(inclinations)
    velocity_array = _validate_grid("velocity", velocity, positive=True)
    chi_array = _validate_grid("chi", chi, positive=True)
    if velocity_array.shape != chi_array.shape:
        raise ValueError("velocity and chi must have the same shape")
    if np.any(np.diff(velocity_array) <= 0.0) or np.any(np.diff(chi_array) <= 0.0):
        raise ValueError("velocity and chi must be strictly increasing")
    response_array = np.asarray(response, dtype=float)
    sigma_capture_array = np.asarray(sigma_capture, dtype=float)
    sigma_gw_array = np.asarray(sigma_gw, dtype=float)
    expected_shape = (inclinations_array.size, velocity_array.size)
    if response_array.shape != expected_shape:
        raise ValueError(
            f"response has shape {response_array.shape}; expected {expected_shape}"
        )
    if sigma_capture_array.shape != expected_shape:
        raise ValueError(
            "sigma_capture has shape "
            f"{sigma_capture_array.shape}; expected {expected_shape}"
        )
    if sigma_gw_array.shape != velocity_array.shape:
        raise ValueError("sigma_gw must have the same shape as velocity")
    for name, array in (
        ("response", response_array),
        ("sigma_capture", sigma_capture_array),
        ("sigma_gw", sigma_gw_array),
    ):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains non-finite entries")
    if np.any(response_array < 0.0) or np.any(sigma_capture_array < 0.0):
        raise ValueError("response and sigma_capture must be non-negative")
    if np.any(sigma_gw_array <= 0.0):
        raise ValueError("sigma_gw must be strictly positive")

    output_path = Path(path)
    _atomic_savez(
        output_path,
        compressed=True,
        schema_version=np.asarray(TABLE_SCHEMA_VERSION, dtype=np.int64),
        table_type=np.asarray(S_TABLE_TYPE),
        state=np.asarray(state_tuple, dtype=np.int64),
        q=np.asarray(q, dtype=float),
        alpha_ref=np.asarray(alpha_ref, dtype=float),
        qc_ref=np.asarray(qc_ref, dtype=float),
        inclinations=inclinations_array,
        velocity=velocity_array,
        chi=chi_array,
        response=response_array,
        sigma_capture=sigma_capture_array,
        sigma_gw=sigma_gw_array,
        metadata_json=_metadata_json(metadata),
    )
    return output_path


def load_s_table(path: str | Path) -> CaptureResponseTable:
    """Load and validate a versioned capture-response table from disk.

    Args:
        path (str | Path): Response archive path.

    Returns:
        CaptureResponseTable: Validated response grids and metadata.
    """
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"capture-response table not found: {input_path}")
    with np.load(input_path, allow_pickle=False) as data:
        header = _load_header(
            data,
            input_path,
            S_TABLE_TYPE,
            {
                "q", "alpha_ref", "qc_ref", "inclinations", "velocity", "chi",
                "response", "sigma_capture", "sigma_gw",
            },
        )
        inclinations = _validate_inclinations(data["inclinations"])
        velocity = _validate_grid("velocity", data["velocity"], positive=True)
        chi = _validate_grid("chi", data["chi"], positive=True)
        response = np.asarray(data["response"], dtype=float)
        sigma_capture = np.asarray(data["sigma_capture"], dtype=float)
        sigma_gw = np.asarray(data["sigma_gw"], dtype=float)
        expected_shape = (inclinations.size, velocity.size)
        if response.shape != expected_shape or sigma_capture.shape != expected_shape:
            raise ValueError(f"invalid response shape in {input_path}")
        if sigma_gw.shape != velocity.shape or chi.shape != velocity.shape:
            raise ValueError(f"invalid one-dimensional grid shape in {input_path}")
        if np.any(np.diff(velocity) <= 0.0) or np.any(np.diff(chi) <= 0.0):
            raise ValueError(f"velocity and chi in {input_path} must be increasing")
        for name, array in (
            ("response", response),
            ("sigma_capture", sigma_capture),
            ("sigma_gw", sigma_gw),
        ):
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} in {input_path} contains non-finite entries")
        if np.any(response < 0.0) or np.any(sigma_capture < 0.0):
            raise ValueError(f"negative response or sigma_capture in {input_path}")
        if np.any(sigma_gw <= 0.0):
            raise ValueError(f"non-positive sigma_gw in {input_path}")
        return CaptureResponseTable(
            state=header["state"],
            q=float(_read_scalar(data, "q")),
            alpha_ref=float(_read_scalar(data, "alpha_ref")),
            qc_ref=float(_read_scalar(data, "qc_ref")),
            inclinations=inclinations,
            velocity=velocity,
            chi=chi,
            response=response,
            sigma_capture=sigma_capture,
            sigma_gw=sigma_gw,
            metadata=header["metadata"],
        )


def discover_s_tables(
    results_dir: str | Path,
    state: Sequence[int],
) -> list[Path]:
    """Discover valid response tables for a state and sort them by mass ratio.

    Args:
        results_dir (str | Path): Directory containing response archives.
        state (Sequence[int]): Cloud state ``(n, l, m)`` to discover.

    Returns:
        list[Path]: Valid response-table paths ordered by increasing ``q``.
    """
    directory = Path(results_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"cloud-data directory not found: {directory}")
    paths = list(directory.glob(f"S_{state_label(state)}_q_*.npz"))
    if not paths:
        raise FileNotFoundError(
            f"no S tables for state {state_label(state)} found in {directory}; "
            "run generate_S.py after computing the encounter tables"
        )
    tables_and_paths = [(load_s_table(path), path) for path in paths]
    tables_and_paths.sort(key=lambda item: item[0].q)
    return [path for _, path in tables_and_paths]


def save_enhancement_table(
    path: str | Path,
    *,
    state: Sequence[int],
    q: float,
    alpha_ref: float,
    qc_ref: float,
    inclinations: Any,
    pericenters: Any | None = None,
    pericenter_evaluated_mask: Any | None = None,
    yp: Any,
    K: Any,
    trusted_yp_bounds: Sequence[float],
    P_kernel: Any | None = None,
    wmax_sq_enhancement: Any | None = None,
    enhancement_ref: Any | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Validate and save energy and probability pericenter kernels.

    ``K`` is defined by
    ``dE_cloud/M1 = qc_ref*q**2*alpha_ref**2*K``.  Dissipation therefore has
    ``K < 0``; keeping the sign allows energy-injecting configurations too.
    When supplied, ``P_kernel`` is defined by
    ``P_total = q**2*P_kernel`` and is non-negative.

    Args:
        path (str | Path): Destination archive path.
        state (Sequence[int]): Initial hydrogenic cloud state.
        q (float): Reference binary mass ratio.
        alpha_ref (float): Reference gravitational coupling.
        qc_ref (float): Reference cloud mass fraction.
        inclinations (Any): Inclination grid in radians.
        yp (Any): Pericenter grid ``rp/rB`` including sentinels.
        K (Any): Signed kernel array by inclination and pericenter.
        P_kernel (Any | None): Non-negative normalized total transition
            probability on the same grid.
        wmax_sq_enhancement (Any | None): Fixed-pericenter cutoff ratio
            ``wmax_cloud**2/wmax_GW**2`` used directly by the rate.
        enhancement_ref (Any | None): Deprecated alias for
            ``wmax_sq_enhancement``.
        trusted_yp_bounds (Sequence[float]): Trusted interpolation window.
        metadata (Mapping[str, Any] | None): Optional provenance metadata.

    Returns:
        Path: Saved archive path.
    """
    state_tuple = _validate_state(state)
    inclinations_array = _validate_inclinations(inclinations)
    yp_array = _validate_grid("yp", yp, positive=True)
    if np.any(np.diff(yp_array) <= 0.0):
        raise ValueError("yp must be strictly increasing")
    if q <= 0.0 or alpha_ref <= 0.0 or qc_ref <= 0.0:
        raise ValueError("q, alpha_ref, and qc_ref must be strictly positive")

    K_array = np.asarray(K, dtype=float)
    pericenters_array = None
    evaluated_mask_array = None
    if pericenters is None:
        expected_shape = (inclinations_array.size, yp_array.size)
    else:
        pericenters_array = _validate_pericenters(pericenters)
        expected_shape = (
            inclinations_array.size,
            pericenters_array.size,
            yp_array.size,
        )
        evaluated_mask_array = np.asarray(
            pericenter_evaluated_mask
            if pericenter_evaluated_mask is not None
            else np.ones(expected_shape[:2], dtype=bool),
            dtype=bool,
        )
        if evaluated_mask_array.shape != expected_shape[:2]:
            raise ValueError(
                "pericenter_evaluated_mask has shape "
                f"{evaluated_mask_array.shape}; expected {expected_shape[:2]}"
            )
    if K_array.shape != expected_shape:
        raise ValueError(f"K has shape {K_array.shape}; expected {expected_shape}")
    if not np.all(np.isfinite(K_array)):
        raise ValueError("K contains non-finite entries")
    if not np.allclose(K_array[..., (0, -1)], 0.0, rtol=0.0, atol=1e-14):
        raise ValueError("K endpoint sentinels must be zero")

    bounds = np.asarray(trusted_yp_bounds, dtype=float)
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)):
        raise ValueError("trusted_yp_bounds must contain two finite values")
    trusted_min, trusted_max = float(bounds[0]), float(bounds[1])
    if trusted_min <= 0.0 or trusted_min >= trusted_max:
        raise ValueError("trusted_yp_bounds must satisfy 0 < min < max")
    if yp_array[0] >= trusted_min or yp_array[-1] <= trusted_max:
        raise ValueError("yp must include zero-kernel sentinels outside trusted bounds")
    outside_trusted = (yp_array < trusted_min) | (yp_array > trusted_max)
    if not np.allclose(
        K_array[..., outside_trusted], 0.0, rtol=0.0, atol=1e-14
    ):
        raise ValueError("K must be zero everywhere outside the trusted yp bounds")

    probability_array: np.ndarray | None = None
    if P_kernel is not None:
        probability_array = np.asarray(P_kernel, dtype=float)
        if probability_array.shape != expected_shape:
            raise ValueError(
                f"P_kernel has shape {probability_array.shape}; expected {expected_shape}"
            )
        if not np.all(np.isfinite(probability_array)) or np.any(
            probability_array < -1.0e-14
        ):
            raise ValueError("P_kernel must be finite and non-negative")
        probability_array = np.maximum(probability_array, 0.0)
        if not np.allclose(
            probability_array[..., (0, -1)], 0.0, rtol=0.0, atol=1e-14
        ):
            raise ValueError("P_kernel endpoint sentinels must be zero")
        if not np.allclose(
            probability_array[..., outside_trusted], 0.0, rtol=0.0, atol=1e-14
        ):
            raise ValueError("P_kernel must be zero outside the trusted yp bounds")

    if wmax_sq_enhancement is not None and enhancement_ref is not None:
        raise ValueError(
            "pass wmax_sq_enhancement, not both it and enhancement_ref"
        )
    enhancement_input = (
        wmax_sq_enhancement
        if wmax_sq_enhancement is not None
        else enhancement_ref
    )
    enhancement_array: np.ndarray | None = None
    if enhancement_input is not None:
        enhancement_array = np.asarray(enhancement_input, dtype=float)
        if enhancement_array.shape != expected_shape:
            raise ValueError(
                "wmax_sq_enhancement has shape "
                f"{enhancement_array.shape}; expected {expected_shape}"
            )
        if not np.all(np.isfinite(enhancement_array)) or np.any(
            enhancement_array < 1.0 - 1e-14
        ):
            raise ValueError("wmax_sq_enhancement must be finite and at least one")
        if not np.allclose(
            enhancement_array[..., (0, -1)], 1.0, rtol=0.0, atol=1e-14
        ):
            raise ValueError("enhancement endpoint sentinels must equal one")
        if not np.allclose(
            enhancement_array[..., outside_trusted], 1.0, rtol=0.0, atol=1e-14
        ):
            raise ValueError(
                "enhancement must equal one outside trusted yp bounds"
            )

    arrays: dict[str, Any] = {
        "schema_version": np.asarray(
            ENHANCEMENT_TABLE_SCHEMA_VERSION, dtype=np.int64
        ),
        "table_type": np.asarray(ENHANCEMENT_TABLE_TYPE),
        "state": np.asarray(state_tuple, dtype=np.int64),
        "q": np.asarray(q, dtype=float),
        "alpha_ref": np.asarray(alpha_ref, dtype=float),
        "qc_ref": np.asarray(qc_ref, dtype=float),
        "inclinations": inclinations_array,
        "yp": yp_array,
        "K": K_array,
        "trusted_yp_min": np.asarray(trusted_min, dtype=float),
        "trusted_yp_max": np.asarray(trusted_max, dtype=float),
        "metadata_json": _metadata_json(metadata),
    }
    if enhancement_array is not None:
        arrays["wmax_sq_enhancement"] = enhancement_array
    if probability_array is not None:
        arrays["P_kernel"] = probability_array
    if pericenters_array is not None:
        arrays["pericenters"] = pericenters_array
        arrays["pericenter_evaluated_mask"] = evaluated_mask_array

    output_path = Path(path)
    _atomic_savez(output_path, compressed=True, **arrays)
    return output_path


def load_enhancement_table(path: str | Path) -> EnhancementTable:
    """Load and validate a versioned pericenter-space enhancement table.

    Args:
        path (str | Path): Enhancement archive path.

    Returns:
        EnhancementTable: Validated enhancement-table contents.
    """
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"enhancement table not found: {input_path}")
    with np.load(input_path, allow_pickle=False) as data:
        header = _load_header(
            data,
            input_path,
            ENHANCEMENT_TABLE_TYPE,
            {
                "q", "alpha_ref", "qc_ref", "inclinations", "yp", "K",
                "trusted_yp_min", "trusted_yp_max",
            },
        )
        inclinations = _validate_inclinations(data["inclinations"])
        yp = _validate_grid("yp", data["yp"], positive=True)
        K = np.asarray(data["K"], dtype=float)
        pericenters = None
        pericenter_evaluated_mask = None
        if "pericenters" in data:
            pericenters = _validate_pericenters(data["pericenters"])
            if "pericenter_evaluated_mask" not in data:
                raise ValueError(
                    f"{input_path} has pericenters without an evaluated mask"
                )
            pericenter_evaluated_mask = np.asarray(
                data["pericenter_evaluated_mask"], dtype=bool
            )
            expected_mask_shape = (inclinations.size, pericenters.size)
            if pericenter_evaluated_mask.shape != expected_mask_shape:
                raise ValueError(
                    f"invalid evaluated-pericenter mask in {input_path}"
                )
            expected_shape = (*expected_mask_shape, yp.size)
        else:
            expected_shape = (inclinations.size, yp.size)
        if K.shape != expected_shape or not np.all(np.isfinite(K)):
            raise ValueError(f"invalid K array in {input_path}")
        if np.any(np.diff(yp) <= 0.0):
            raise ValueError(f"yp in {input_path} must be strictly increasing")
        if not np.allclose(K[..., (0, -1)], 0.0, rtol=0.0, atol=1e-14):
            raise ValueError(f"K endpoint sentinels in {input_path} must be zero")
        q = float(_read_scalar(data, "q"))
        alpha_ref = float(_read_scalar(data, "alpha_ref"))
        qc_ref = float(_read_scalar(data, "qc_ref"))
        if not np.all(np.isfinite([q, alpha_ref, qc_ref])) or min(
            q, alpha_ref, qc_ref
        ) <= 0.0:
            raise ValueError(
                f"q, alpha_ref, and qc_ref in {input_path} must be finite and positive"
            )
        trusted_min = float(_read_scalar(data, "trusted_yp_min"))
        trusted_max = float(_read_scalar(data, "trusted_yp_max"))
        if trusted_min <= 0.0 or trusted_min >= trusted_max:
            raise ValueError(f"invalid trusted yp bounds in {input_path}")
        if yp[0] >= trusted_min or yp[-1] <= trusted_max:
            raise ValueError(f"{input_path} lacks sentinels outside trusted bounds")
        outside_trusted = (yp < trusted_min) | (yp > trusted_max)
        if not np.allclose(
            K[..., outside_trusted], 0.0, rtol=0.0, atol=1e-14
        ):
            raise ValueError(f"K outside trusted yp bounds is nonzero in {input_path}")
        probability_kernel = None
        if "P_kernel" in data.files:
            probability_kernel = np.asarray(data["P_kernel"], dtype=float)
            if (
                probability_kernel.shape != expected_shape
                or not np.all(np.isfinite(probability_kernel))
                or np.any(probability_kernel < -1.0e-14)
                or not np.allclose(
                    probability_kernel[..., (0, -1)],
                    0.0,
                    rtol=0.0,
                    atol=1e-14,
                )
                or not np.allclose(
                    probability_kernel[..., outside_trusted],
                    0.0,
                    rtol=0.0,
                    atol=1e-14,
                )
            ):
                raise ValueError(f"invalid P_kernel array in {input_path}")
            probability_kernel = np.maximum(probability_kernel, 0.0)
        wmax_sq_enhancement = None
        if "wmax_sq_enhancement" in data.files:
            wmax_sq_enhancement = np.asarray(
                data["wmax_sq_enhancement"], dtype=float
            )
            if (
                wmax_sq_enhancement.shape != expected_shape
                or not np.all(np.isfinite(wmax_sq_enhancement))
                or np.any(wmax_sq_enhancement < 1.0 - 1e-14)
                or not np.allclose(
                    wmax_sq_enhancement[..., (0, -1)],
                    1.0,
                    rtol=0.0,
                    atol=1e-14,
                )
                or not np.allclose(
                    wmax_sq_enhancement[..., outside_trusted],
                    1.0,
                    rtol=0.0,
                    atol=1e-14,
                )
            ):
                raise ValueError(
                    f"invalid wmax_sq_enhancement array in {input_path}"
                )
        return EnhancementTable(
            state=header["state"],
            q=q,
            alpha_ref=alpha_ref,
            qc_ref=qc_ref,
            inclinations=inclinations,
            yp=yp,
            K=K,
            P_kernel=probability_kernel,
            wmax_sq_enhancement=wmax_sq_enhancement,
            trusted_yp_min=trusted_min,
            trusted_yp_max=trusted_max,
            metadata=header["metadata"],
            pericenters=pericenters,
            pericenter_evaluated_mask=pericenter_evaluated_mask,
        )


def discover_enhancement_tables(
    results_dir: str | Path,
    state: Sequence[int],
) -> list[Path]:
    """Discover valid enhancement tables and sort them by mass ratio.

    Args:
        results_dir (str | Path): Directory containing enhancement archives.
        state (Sequence[int]): Initial hydrogenic cloud state.

    Returns:
        list[Path]: Valid table paths ordered by increasing mass ratio.
    """
    directory = Path(results_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"cloud-data directory not found: {directory}")
    paths = list(directory.glob(f"enhancement_{state_label(state)}_q_*.npz"))
    if not paths:
        raise FileNotFoundError(
            f"no enhancement tables for state {state_label(state)} found in "
            f"{directory}; run generate_enhancement.py"
        )
    tables_and_paths = [(load_enhancement_table(path), path) for path in paths]
    tables_and_paths.sort(key=lambda item: item[0].q)
    return [path for _, path in tables_and_paths]


def file_digest(path, algorithm="sha256"):
    """Hash a file in bounded memory for input provenance."""
    import hashlib
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def file_sha256(path):
    """SHA-256 of a file, used by the input manifests."""
    return file_digest(path)


def response_library_fingerprint(directory, *, historical=False):
    """Identify the transfer plots' input set and reject mixed wave revisions by default."""
    import hashlib
    paths = sorted(Path(directory).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No encounter response archives in {directory}")
    digest = hashlib.sha256()
    for path in paths:
        if not historical:
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata_json"])) if "metadata_json" in archive else {}
                if metadata.get("continuum_version") != CONTINUUM_VERSION:
                    raise ValueError(f"{path} does not contain continuum_version={CONTINUUM_VERSION}")
        digest.update(f"{path.name} {file_sha256(path)}\n".encode())
    return digest.hexdigest()


def _selected_inputs(root, group, qc):
    """Select base files. Archived cloud and response tables require an explicit opt-in."""
    if qc not in {"production", "original"}:
        raise ValueError(f"Unknown input selection: {qc}")
    entries = json.loads((root / "data/input/manifest.json").read_text())
    # The optional v8 cache is separate from the published base input bundle.
    selected = [e for e in entries if e["group"] == group
                or (group == "all" and e["group"] != "evolution")]
    if qc == "original":
        return selected
    return [e for e in selected if e["path"] != "data/input/cloud/qc_table_alpha_f_chi.npz"
            and not e["path"].startswith("data/input/responses/")]


def manage_inputs(action, *, source=None, group="rates", qc="production", root=PROJECT_ROOT):
    """Verify or copy the manifest's selected inputs without replacing user files."""
    import shutil
    root = Path(root).resolve()
    selected = _selected_inputs(root, group, qc)
    failures = []
    for entry in selected:
        target = root / entry["path"]
        if action == "install-inputs" and not target.exists():
            original = Path(source) / entry["source_path"]
            if not original.is_file() or file_sha256(original) != entry["sha256"]:
                failures.append(f"Missing or mismatched source: {entry['source_path']}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation preserves any concurrently restored file.
            with original.open("rb") as incoming, target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
        if not target.is_file() or target.stat().st_size != entry["size"] or file_sha256(target) != entry["sha256"]:
            failures.append(f"Missing or mismatched input: {entry['path']}")
    if failures:
        raise ValueError("\n".join(failures))
    return len(selected)


def export_input_bundle(output, *, version, group="all", qc="production", root=PROJECT_ROOT):
    """Build a versioned ZIP of verified inputs, plus its SHA-256 sidecar.

    Uses the checkout manifest, preserves provenance/source_path fields and
    never publishes or overwrites an archive. NPZ/HDF5 inputs are stored without
    another compression pass. Production grids and responses ship separately.
    """
    import zipfile
    import tempfile
    import shutil
    root, output = Path(root).resolve(), Path(output).resolve()
    if not version or output.suffix != ".zip":
        raise ValueError("Provide a nonempty version and a .zip output path")
    sidecar = output.with_suffix(output.suffix + ".sha256")
    if output.exists() or sidecar.exists():
        raise FileExistsError(f"Bundle or checksum already exists: {output}")
    manage_inputs("check-inputs", group=group, qc=qc, root=root)
    manifest = root / "data/input/manifest.json"
    entries = _selected_inputs(root, group, qc)
    if not entries:
        raise ValueError("No inputs selected")
    metadata = dict(schema_version=1, version=version, group=group, qc=qc,
                    source_manifest_sha256=file_sha256(manifest), entries=entries)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "bundle.zip"
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_STORED) as bundle:
            bundle.writestr(zipfile.ZipInfo("bundle.json"), json.dumps(metadata, indent=2) + "\n")
            for entry in entries:
                path = _bundle_input_path(root, entry["path"])
                member = zipfile.ZipInfo(entry["path"])
                member.external_attr = 0o100644 << 16
                # Fixed ZIP metadata makes the archive independent of local
                # file timestamps, paths and permissions.
                with path.open("rb") as incoming, bundle.open(member, "w", force_zip64=True) as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
        digest = file_sha256(staged)
        output.hardlink_to(staged)
    with sidecar.open("x") as stream:
        stream.write(f"{digest}  {output.name}\n")
    return len(entries)


def _bundle_input_path(root, name):
    """Accept only regular input paths contained in this checkout."""
    from pathlib import PurePosixPath
    relative = PurePosixPath(name)
    if (relative.is_absolute() or ".." in relative.parts or "\\" in name
            or relative.parts[:2] != ("data", "input") or len(relative.parts) < 3
            or relative.name == "manifest.json"):
        raise ValueError(f"Unsafe bundle path: {name}")
    target = root.joinpath(*relative.parts)
    if not target.resolve().is_relative_to((root / "data/input").resolve()):
        raise ValueError(f"Bundle path escapes input directory: {name}")
    return target


def install_input_bundle(source, *, sha256, root=PROJECT_ROOT):
    """Install a local/HTTPS bundle checked against its hash and this manifest.

    Verify every selected member before writing any inputs; existing different
    files are never overwritten. Remote downloads are temporary. This does not
    deserialize any scientific data or pickle caches.
    """
    import hashlib
    import shutil
    import tempfile
    import zipfile
    from urllib.parse import urlparse
    from urllib.request import urlopen
    root = Path(root).resolve()
    if len(sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in sha256):
        raise ValueError("Require the published 64-character SHA-256")
    expected = {e["path"]: e for e in json.loads((root / "data/input/manifest.json").read_text())}
    with tempfile.TemporaryDirectory() as temporary:
        source = str(source)
        if "://" in source:
            if urlparse(source).scheme != "https":
                raise ValueError("Remote bundles require HTTPS")
            local = Path(temporary) / "download.zip"
            with urlopen(source, timeout=60) as incoming, local.open("xb") as outgoing:
                if urlparse(incoming.geturl()).scheme != "https":
                    raise ValueError("Bundle download redirected away from HTTPS")
                shutil.copyfileobj(incoming, outgoing)
        else:
            local = Path(source)
        if file_sha256(local) != sha256.lower():
            raise ValueError("Bundle SHA-256 mismatch")
        with zipfile.ZipFile(local) as bundle:
            metadata = json.loads(bundle.read("bundle.json"))
            entries = metadata["entries"]
            members = bundle.namelist()
            names = [e["path"] for e in entries]
            if (metadata.get("schema_version") != 1 or not entries
                    or len(set(names)) != len(names) or len(set(members)) != len(members)
                    or set(members) != set(names) | {"bundle.json"}):
                raise ValueError("Invalid bundle manifest or member list")
            for entry in entries:
                name = entry["path"]
                target = _bundle_input_path(root, name)
                known = expected.get(name)
                if known is None or any(entry[k] != known[k] for k in ("size", "sha256")):
                    raise ValueError(f"Bundle does not match this checkout's manifest: {name}")
                if bundle.getinfo(name).file_size != known["size"]:
                    raise ValueError(f"Bundle member size mismatch: {name}")
                with bundle.open(name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != known["sha256"]:
                        raise ValueError(f"Bundle member checksum mismatch: {name}")
                if target.exists() and (not target.is_file() or file_sha256(target) != known["sha256"]):
                    raise ValueError(f"Refusing to overwrite different input: {name}")
            for entry in entries:
                target = _bundle_input_path(root, entry["path"])
                if target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as outgoing:
                    try:
                        with bundle.open(entry["path"]) as incoming:
                            shutil.copyfileobj(incoming, outgoing)
                    except Exception:
                        target.unlink(missing_ok=True)
                        raise
    return len(entries)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Install, bundle or verify checksum-pinned inputs.")
    parser.add_argument("action", choices=("check-inputs", "install-inputs", "export-bundle", "install-bundle"))
    parser.add_argument("--source", help="Historical checkout, local bundle or HTTPS bundle URL")
    parser.add_argument("--output", type=Path, help="New ZIP path for export-bundle")
    parser.add_argument("--version", help="Version identifier for export-bundle")
    parser.add_argument("--sha256", help="Published bundle checksum for install-bundle")
    parser.add_argument("--group", choices=("rates", "posterior", "comparison", "evolution", "all"), default="rates")
    parser.add_argument("--qc", choices=("production", "original"),
                        default="production", help="Use original only for archived inputs")
    options = parser.parse_args()
    if options.action == "install-inputs" and options.source is None:
        parser.error("install-inputs requires --source")
    if options.action == "export-bundle" and (not options.output or not options.version):
        parser.error("export-bundle requires --output and --version")
    if options.action == "install-bundle" and (not options.source or not options.sha256):
        parser.error("install-bundle requires --source and --sha256")
    try:
        if options.action == "export-bundle":
            count = export_input_bundle(options.output, version=options.version, group=options.group, qc=options.qc)
        elif options.action == "install-bundle":
            count = install_input_bundle(options.source, sha256=options.sha256)
        else:
            count = manage_inputs(options.action, source=options.source, group=options.group, qc=options.qc)
    except ValueError as error:
        parser.exit(1, str(error) + "\n")
    if options.action == "install-bundle":
        print(f"Verified {count} inputs from the supplied bundle.")
    else:
        print(f"Verified {count} inputs ({options.group}, qc={options.qc}).")
