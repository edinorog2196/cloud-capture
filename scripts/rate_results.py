"""Rate result types, saved-run schemas, serialization and notebook readers."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

DETECTION_RUN_SCHEMA_VERSION = 6


class DetectionRateResult(NamedTuple):
    """One set of weighted rates, with acceptance diagnostics for each cut.

    For category C, ``R_C=sum_i W_i A_C(i)/N``. Here W_i is the intrinsic
    rate weight including the inverse proposal density, N counts all
    attempted draws, and A_C applies the cut and, for a detector channel,
    the available volume. At fixed (Mtot0,q0), W_i also includes the
    initial-mass Jacobian ``Mtot0/(1+q0)^2``. An ordinary detector cut
    uses ``A_C=1_C V_eff``.
    The cosmological eccentric channel uses the volume restricted by
    the observed-frequency cut, ``A_ecc=V_eff(min(z_max,z_f))`` when
    ``z_f=f_peak,source/f_goal-1 >= 0``, and zero otherwise.

    Mass-integrated intrinsic rates, including detector-named channels
    when ``detection_volume=False``, are in Mpc^-3 yr^-1. Volume-weighted
    rates are in yr^-1. At fixed initial (Mtot,q), both units carry an
    additional M_sun^-1 because q is dimensionless. Acceptance is the
    fraction of proposals passing the numerical and category criteria.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S58), (S59), and (S67).
    """

    rate: float
    rate_merger: float
    acceptance: float
    eccentric_rate: float
    eccentric_rate_merger: float
    eccentric_acceptance: float
    near_rate: float
    near_rate_merger: float
    near_acceptance: float
    m1_gt20_rate: float
    m1_gt20_rate_merger: float
    m1_gt20_acceptance: float
    m1_gt50_rate: float
    m1_gt50_rate_merger: float
    m1_gt50_acceptance: float
    q_lt03_rate: float
    q_lt03_rate_merger: float
    q_lt03_acceptance: float
    q_lt01_rate: float
    q_lt01_rate_merger: float
    q_lt01_acceptance: float
    # ET-D detector rates are appended so every historical O4 field keeps its
    # name and tuple position. Merger rates and acceptance fractions are
    # detector-independent and therefore are not duplicated.
    rate_et: float
    eccentric_rate_et: float
    near_rate_et: float
    m1_gt20_rate_et: float
    m1_gt50_rate_et: float
    q_lt03_rate_et: float
    q_lt01_rate_et: float
    # Appended in schema 4 to preserve every pre-existing tuple position.
    q_lt05_rate: float
    q_lt05_rate_merger: float
    q_lt05_acceptance: float
    q_lt05_rate_et: float
    # Appended in schema 5: strict joint cut on the same sampled binary.
    m1_gt50_q_lt03_rate: float
    m1_gt50_q_lt03_rate_merger: float
    m1_gt50_q_lt03_acceptance: float
    m1_gt50_q_lt03_rate_et: float


LEGACY_DETECTION_RATE_FIELDS = DetectionRateResult._fields[:21]
PRE_Q_LT05_DETECTION_RATE_FIELDS = DetectionRateResult._fields[:28]
PRE_JOINT_DETECTION_RATE_FIELDS = DetectionRateResult._fields[:32]


def _upgrade_detection_rate_values(
    fields: tuple[str, ...], values: object
) -> DetectionRateResult:
    """Retain historical field positions and mark unavailable categories as NaN."""

    array = np.asarray(values, dtype=float)
    if fields == DetectionRateResult._fields:
        return DetectionRateResult(*array)
    if fields in {
        LEGACY_DETECTION_RATE_FIELDS,
        PRE_Q_LT05_DETECTION_RATE_FIELDS,
        PRE_JOINT_DETECTION_RATE_FIELDS,
    }:
        padding = np.full(
            len(DetectionRateResult._fields) - len(fields),
            np.nan,
        )
        return DetectionRateResult(*np.concatenate((array, padding)))
    raise ValueError(f"unexpected detection-rate fields: {fields}")


@dataclass(frozen=True)
class DetectionRateEstimate:
    """Monte Carlo means and their between-batch uncertainties.

    For B equal-size batch rates R_b, ``R_bar=sum_b R_b/B``,
    ``s_R^2=sum_b (R_b-R_bar)^2/(B-1)``, and
    ``SE(R_bar)=s_R/sqrt(B)``. Means and errors carry the units of
    the corresponding integrated or differential rate component.
    These are sampling errors on the integrals in Khalaf et al.
    (arXiv:2609.12052v1), Eqs. (S58)
    and (S65), as illustrated by the batch estimates in Fig. S9.
    """

    mean: DetectionRateResult
    batch_std: DetectionRateResult
    stderr: DetectionRateResult
    n_samples: int
    n_batches: int
    samples_per_batch: int

    def __getattr__(self, name: str) -> float:
        """Forward legacy result attributes to the Monte Carlo mean container.

        Args:
            name (str): Mean-result field name.

        Returns:
            float: Requested mean rate, rate density, or acceptance value.
        """
        # Keep the previous result.rate-style API for all mean values.
        return getattr(self.mean, name)

    def __iter__(self):
        """Iterate over the 21 historical O4 quantities.

        Returns:
            Iterator[float]: Iterator over fields in ``mean``.
        """
        # Several notebooks unpack exactly 21 values. ET-D values are exposed
        # by named attributes such as ``rate_et`` and in ``estimate.mean``.
        return iter(self.mean[: len(LEGACY_DETECTION_RATE_FIELDS)])

    def __len__(self) -> int:
        """Return the number of quantities in the mean rate container.

        Returns:
            int: Number of fields in ``mean``.
        """
        return len(LEGACY_DETECTION_RATE_FIELDS)

    def __getitem__(self, item):
        """Index the mean rate container using its tuple-style interface.

        Args:
            item (int | slice): Field index or slice.

        Returns:
            float | tuple[float, ...]: Selected mean result value(s).
        """
        return self.mean[: len(LEGACY_DETECTION_RATE_FIELDS)][item]

    def __array__(self, dtype=None):
        """Convert the mean rate quantities to a NumPy array.

        Args:
            dtype (np.dtype | str | None): Optional output data type.

        Returns:
            np.ndarray: Array containing all mean result fields.
        """
        return np.asarray(
            self.mean[: len(LEGACY_DETECTION_RATE_FIELDS)], dtype=dtype
        )


@dataclass(frozen=True)
class DetectionRun:
    """Standardized saved detection-rate run and optional event catalog."""

    run_id: str
    path: Path
    estimate: DetectionRateEstimate
    metadata: dict[str, Any]
    samples: dict[str, np.ndarray] | None = None


def _format_run_parameter(value: float) -> str:
    """Format a numerical run parameter as a stable filename component.

    Args:
        value (float): Numerical parameter included in a run identifier.

    Returns:
        str: Compact representation without a positive-exponent plus sign.
    """
    return f"{float(value):.8g}".replace("+", "")


def detection_run_id(
    MBH_MAX: float,
    beta: float,
    mu: float,
    *,
    available_dir: str | Path | None = None,
) -> str:
    """Build an exact run ID or find the nearest available plotting run.

    Args:
        MBH_MAX (float): Maximum stellar-mass BH mass in solar masses.
        beta (float): Power-law index of the stellar-mass BH distribution.
        mu (float): Boson mass in electronvolts.
        available_dir (str | Path | None): Run directory searched for the
            nearest matching saved boson mass. ``None`` returns the exact ID.

    Returns:
        str: Exact or nearest available identifier with matching mass model.
    """
    exact_id = (
        f"MBHmax_{_format_run_parameter(MBH_MAX)}"
        f"_beta_{_format_run_parameter(beta)}"
        f"_mu_{_format_run_parameter(mu)}"
    )
    if available_dir is None:
        return exact_id
    if mu <= 0.0:
        raise ValueError("mu must be positive for nearest-run lookup")

    directory = Path(available_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"detection-run directory not found: {directory}")
    candidates = []
    for metadata_path in directory.glob("*/metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            parameters = metadata["parameters"]
            candidate_mbh_max = float(parameters["MBH_MAX"])
            candidate_beta = float(parameters["beta"])
            candidate_mu = float(parameters["mu"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if candidate_mu <= 0.0:
            continue
        if not np.isclose(candidate_mbh_max, MBH_MAX, rtol=1e-12, atol=1e-12):
            continue
        if not np.isclose(candidate_beta, beta, rtol=1e-12, atol=1e-12):
            continue
        log_distance = abs(np.log(candidate_mu / mu))
        candidates.append((log_distance, candidate_mu, str(metadata["run_id"])))
    if not candidates:
        raise FileNotFoundError(
            f"no detection runs match MBH_MAX={MBH_MAX:g}, beta={beta:g} "
            f"in {directory}"
        )
    return min(candidates)[2]


def _atomic_save_npz(path: Path, compressed: bool, arrays: dict[str, Any]) -> None:
    """Atomically save named arrays to an NPZ archive.

    Args:
        path (Path): Destination archive path.
        compressed (bool): Use ZIP compression when true.
        arrays (dict[str, Any]): Named arrays and scalar values to save.

    Returns:
        None: Writes the archive to disk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    saver = np.savez_compressed if compressed else np.savez
    with temporary.open("wb") as handle:
        saver(handle, **arrays)
    temporary.replace(path)


def _serialize_run_parameter(value: Any) -> Any:
    """Convert a run parameter into a compact JSON-compatible value.

    Args:
        value (Any): Bound argument supplied to ``detection_rate_tot``.

    Returns:
        Any: JSON-compatible scalar, sequence, or data-summary dictionary.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (tuple, list)) and all(
        item is None or isinstance(item, (str, bool, int, float, np.generic))
        for item in value
    ):
        return [_serialize_run_parameter(item) for item in value]
    if isinstance(value, np.ndarray):
        return {
            "provided": True,
            "type": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    return {"provided": True, "type": type(value).__name__}


def load_detection_run(
    run_path: str | Path,
    *,
    load_samples: bool = True,
    nearest_if_missing: bool = True,
    xi_rescale: float = 1.0,
) -> DetectionRun:
    """Load a standardized detection run from disk.

    The stored estimates are means of Monte Carlo weights,
    ``R_C = sum_i W_i A_C(i)/N``. For ordinary categories ``A_C`` is the
    cut indicator times unit weight (intrinsic) or the effective detector
    volume. The cosmological eccentric detector volume is restricted
    to ``f_peak,source/(1+z) >= f_goal``.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S58), (S59), and (S67).

    Args:
        run_path (str | Path): Directory containing run metadata and NPZ files.
        load_samples (bool): Load the event catalog when true.
        nearest_if_missing (bool): Resolve a missing standard run ID to the
            nearest saved ``mu`` with matching ``MBH_MAX`` and ``beta``.
        xi_rescale (float): In-memory rate multiplier, typically xi_new/xi_saved.
            Scales detection/merger rates, their standard errors and batch
            standard deviations, and optional sample weights. Acceptance
            fractions, saved parameters, and disk files remain unchanged.

    Returns:
        DetectionRun: Validated saved estimate and optional event catalog.
    """
    if __package__:
        from .detection_scan_summary import (
            validate_xi_rescale, rescale_detection_rate_values, rescale_detection_metadata,
        )
    else:
        from detection_scan_summary import (
            validate_xi_rescale, rescale_detection_rate_values, rescale_detection_metadata,
        )
    factor = validate_xi_rescale(xi_rescale)
    path = Path(run_path)
    if not path.exists() and nearest_if_missing:
        parts = path.name.split("_")
        if len(parts) == 6 and parts[0] == "MBHmax" and parts[2] == "beta" and parts[4] == "mu":
            try:
                nearest_id = detection_run_id(
                    float(parts[1]),
                    float(parts[3]),
                    float(parts[5]),
                    available_dir=path.parent,
                )
            except (ValueError, FileNotFoundError):
                pass
            else:
                path = path.parent / nearest_id
    metadata_path = path / "metadata.json"
    rates_path = path / "rates.npz"
    samples_path = path / "samples.npz"
    for required_path in (metadata_path, rates_path):
        if not required_path.is_file():
            raise FileNotFoundError(f"detection-run file not found: {required_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_schema_version = int(metadata.get("schema_version", -1))
    if source_schema_version not in {1, 2, 3, 4, 5, DETECTION_RUN_SCHEMA_VERSION}:
        raise ValueError(f"unsupported detection-run schema in {metadata_path}")

    with np.load(rates_path, allow_pickle=False) as rates:
        fields = tuple(str(value) for value in rates["fields"])
        estimate = DetectionRateEstimate(
            mean=_upgrade_detection_rate_values(
                fields, rescale_detection_rate_values(fields, rates["mean"], factor)
            ),
            batch_std=_upgrade_detection_rate_values(
                fields, rescale_detection_rate_values(fields, rates["batch_std"], factor)
            ),
            stderr=_upgrade_detection_rate_values(
                fields, rescale_detection_rate_values(fields, rates["stderr"], factor)
            ),
            n_samples=int(rates["n_samples"]),
            n_batches=int(rates["n_batches"]),
            samples_per_batch=int(rates["samples_per_batch"]),
        )

    samples = None
    if load_samples:
        if not samples_path.is_file():
            raise FileNotFoundError(f"detection-run file not found: {samples_path}")
        with np.load(samples_path, allow_pickle=False) as archive:
            samples = {name: np.asarray(archive[name]) for name in archive.files}
        expected_fields = set(metadata.get("sample_fields", ()))
        if set(samples) != expected_fields:
            raise ValueError(f"sample fields do not match metadata in {samples_path}")
        if source_schema_version == 1:
            legacy_names = {
                "density_alpha1": "alpha_bh_density_1",
                "density_alpha2": "alpha_bh_density_2",
            }
            samples = {
                legacy_names.get(name, name): values
                for name, values in samples.items()
            }

    if source_schema_version < DETECTION_RUN_SCHEMA_VERSION:
        metadata = dict(metadata)
        metadata["source_schema_version"] = source_schema_version
        metadata["schema_version"] = DETECTION_RUN_SCHEMA_VERSION
        metadata["rate_fields"] = list(DetectionRateResult._fields)
    if source_schema_version == 1:
        legacy_names = {
            "density_alpha1": "alpha_bh_density_1",
            "density_alpha2": "alpha_bh_density_2",
        }
        metadata["sample_fields"] = [
            legacy_names.get(name, name)
            for name in metadata.get("sample_fields", ())
        ]

    metadata = rescale_detection_metadata(metadata, factor)
    if samples is not None and factor != 1.0:
        for field in ("merger_weight", "detection_weight", "detection_weight_ET_D",
                      "eccentric_detection_weight", "eccentric_detection_weight_ET_D"):
            if field in samples:
                samples[field] = np.asarray(samples[field], dtype=float) * factor

    return DetectionRun(
        run_id=str(metadata["run_id"]),
        path=path,
        estimate=estimate,
        metadata=metadata,
        samples=samples,
    )


class SavedRateRuns:
    """Notebook run readers with an explicit root; preserve rate/error units."""
    def __init__(self, output_dir):
        self.RUN_OUTPUT_DIR = Path(output_dir)
    SERIES_FIELD_NAMES = {'rate': 'rate', 'rate_merger': 'rate_merger', 'eccentric_rate': 'e_rate', 'eccentric_rate_merger': 'e_rate_merger', 'eccentric_acceptance': 'e_acceptance', 'near_rate': 'near_rate', 'near_rate_merger': 'near_rate_merger', 'near_acceptance': 'near_acceptance', 'm1_gt20_rate': 'm1_gt20_rate', 'm1_gt20_rate_merger': 'm1_gt20_rate_merger', 'm1_gt20_acceptance': 'm1_gt20_acceptance', 'm1_gt50_rate': 'm1_gt50_rate', 'm1_gt50_rate_merger': 'm1_gt50_rate_merger', 'm1_gt50_acceptance': 'm1_gt50_acceptance', 'q_lt03_rate': 'q_lt03_rate', 'q_lt03_rate_merger': 'q_lt03_rate_merger', 'q_lt03_acceptance': 'q_lt03_acceptance', 'q_lt01_rate': 'q_lt01_rate', 'q_lt01_rate_merger': 'q_lt01_rate_merger', 'q_lt01_acceptance': 'q_lt01_acceptance'}
    GRID_FIELD_NAMES = {'detection_rate': 'rate', 'merger_rate': 'rate_merger', 'eccentric_detection_rate': 'eccentric_rate', 'eccentric_merger_rate': 'eccentric_rate_merger', 'near_detection_rate': 'near_rate', 'near_merger_rate': 'near_rate_merger', 'm1_gt20_detection_rate': 'm1_gt20_rate', 'm1_gt20_merger_rate': 'm1_gt20_rate_merger', 'm1_gt20_acceptance': 'm1_gt20_acceptance', 'm1_gt50_detection_rate': 'm1_gt50_rate', 'm1_gt50_merger_rate': 'm1_gt50_rate_merger', 'm1_gt50_acceptance': 'm1_gt50_acceptance', 'q_lt03_detection_rate': 'q_lt03_rate', 'q_lt03_merger_rate': 'q_lt03_rate_merger', 'q_lt03_acceptance': 'q_lt03_acceptance', 'q_lt01_detection_rate': 'q_lt01_rate', 'q_lt01_merger_rate': 'q_lt01_rate_merger', 'q_lt01_acceptance': 'q_lt01_acceptance'}

    def _format_notebook_run_parameter(self, value):
        """Filename-safe numeric tag matching the style used by fast_rates."""
        return f'{float(value):.8g}'.replace('+', '')

    def detection_run_name(self, mbh_max, beta, mu, f_GeV=None):
        """Run id including f, so different self-interaction scales do not collide."""
        run_id = detection_run_id(mbh_max, beta, mu)
        if f_GeV is not None:
            run_id = f'{run_id}_f_{self._format_notebook_run_parameter(f_GeV)}'
        return run_id

    def detection_run_path(self, mbh_max, beta, mu, f_GeV=None):
        r"""Return the configured run directory for Mmax, beta, mu [eV], and f [GeV]."""
        return self.RUN_OUTPUT_DIR / self.detection_run_name(mbh_max, beta, mu, f_GeV)

    def load_detection_series(self, mbh_max, beta, mus, f_GeV=None):
        """Load estimates and batch errors along a mu scan for one mass distribution.

        The target integral is ``R_C = integral_{m20<=m10} dm10 dm20
        d rho_p0 [d^3R_merg/(dm10 dm20 d rho_p0)] A_C``, where the host
        integration includes ``xi dn_gal/dM_SMBH``. Here ``A_C=1_C`` for
        intrinsic rates and ``A_C=1_C V_eff`` for ordinary detector cuts.
        In the cosmological model ``V_eff=integral_0^{z_max}(dV_C/dz) dz/(1+z)``.
        The eccentric detector channel restricts that integral to
        ``f_peak,source/(1+z) >= f_goal``.
        Khalaf et al. (arXiv:2609.12052v1), Eqs. (S56), (S58), (S59),
        (S65), and (S67).

        Masses are in Msun, mus in eV, and optional f_GeV in GeV. Returned arrays
        retain the stored rate units; unavailable fixed-f runs are not substituted.
        """
        runs = [load_detection_run(self.detection_run_path(mbh_max, beta, mu, f_GeV), load_samples=False, nearest_if_missing=f_GeV is None) for mu in mus]
        data = {'mus': np.asarray(mus)}
        if f_GeV is not None:
            data['f_GeV'] = float(f_GeV)
        for field, output_name in self.SERIES_FIELD_NAMES.items():
            data[output_name] = np.asarray([getattr(run.estimate.mean, field) for run in runs])
            data[f'{output_name}_batch_std'] = np.asarray([getattr(run.estimate.batch_std, field) for run in runs])
            data[f'{output_name}_stderr'] = np.asarray([getattr(run.estimate.stderr, field) for run in runs])
        return data

    def load_detection_f_scan(self, mbh_max, beta, mus, fs_GeV):
        """Load one BH-population case as arrays shaped (n_f, n_mu).

        The target integral is ``R_C = integral_{m20<=m10} dm10 dm20
        d rho_p0 [d^3R_merg/(dm10 dm20 d rho_p0)] A_C``, where the host
        integration includes ``xi dn_gal/dM_SMBH``. Here ``A_C=1_C`` for
        intrinsic rates and ``A_C=1_C V_eff`` for ordinary detector cuts.
        In the cosmological model ``V_eff=integral_0^{z_max}(dV_C/dz) dz/(1+z)``.
        The eccentric detector channel restricts that integral to
        ``f_peak,source/(1+z) >= f_goal``.
        Khalaf et al. (arXiv:2609.12052v1), Eqs. (S56), (S58), (S59),
        (S65), and (S67).
        """
        rows = [self.load_detection_series(mbh_max, beta, mus, f_GeV=f) for f in fs_GeV]
        data = {'mus': np.asarray(mus), 'fs_GeV': np.asarray(fs_GeV)}
        for field_name in rows[0]:
            if field_name in {'mus', 'f_GeV'}:
                continue
            data[field_name] = np.asarray([row[field_name] for row in rows])
        return data

    def load_detection_grid(self, mbh_max, betas, mus, f_GeV=None):
        """Load a beta-by-mu grid and its stored batch uncertainty arrays.

        The target integral is ``R_C = integral_{m20<=m10} dm10 dm20
        d rho_p0 [d^3R_merg/(dm10 dm20 d rho_p0)] A_C``, where the host
        integration includes ``xi dn_gal/dM_SMBH``. Here ``A_C=1_C`` for
        intrinsic rates and ``A_C=1_C V_eff`` for ordinary detector cuts.
        In the cosmological model ``V_eff=integral_0^{z_max}(dV_C/dz) dz/(1+z)``.
        The eccentric detector channel restricts that integral to
        ``f_peak,source/(1+z) >= f_goal``.
        Khalaf et al. (arXiv:2609.12052v1), Eqs. (S56), (S58), (S59),
        (S65), and (S67).

        Inputs use Msun, eV, and GeV. Intrinsic merger channels are converted to
        Gpc^-3 yr^-1 here; detector channels remain yr^-1. Missing runs follow
        the same fixed-f versus nearest-run policy as load_detection_series.
        """
        loaded = [[load_detection_run(self.detection_run_path(mbh_max, beta, mu, f_GeV), load_samples=False, nearest_if_missing=f_GeV is None) for mu in mus] for beta in betas]
        data = {'betas': np.asarray(betas), 'mus': np.asarray(mus)}
        if f_GeV is not None:
            data['f_GeV'] = float(f_GeV)
        for output_name, field in self.GRID_FIELD_NAMES.items():
            scale = 1000000000.0 if field.endswith('rate_merger') else 1.0
            data[output_name] = scale * np.asarray([[getattr(run.estimate.mean, field) for run in row] for row in loaded])
        for field in DetectionRateResult._fields:
            scale = 1000000000.0 if field.endswith('rate_merger') else 1.0
            data[f'{field}_batch_std'] = scale * np.asarray([[getattr(run.estimate.batch_std, field) for run in row] for row in loaded])
            data[f'{field}_stderr'] = scale * np.asarray([[getattr(run.estimate.stderr, field) for run in row] for row in loaded])
        return data
