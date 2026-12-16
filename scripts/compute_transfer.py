"""Compute one cloud-transfer table for a single parameter combination.

Each invocation owns one ``(state, observable, channel, alpha, q)`` table.
This granularity is intended for Slurm job arrays while remaining convenient
for local smoke tests.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
import time
from typing import Callable, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if __package__:
    from .data_io import (
        CONTINUUM_VERSION,
        EncounterTable,
        encounter_bundle_path,
        encounter_table_path,
        load_encounter_bundle,
        load_encounter_table,
        save_encounter_bundle,
        save_encounter_table,
    )
else:
    from data_io import (
        CONTINUUM_VERSION,
        EncounterTable,
        encounter_bundle_path,
        encounter_table_path,
        load_encounter_bundle,
        load_encounter_table,
        save_encounter_bundle,
        save_encounter_table,
    )


Kernel = Callable[..., float]
CombinedKernel = Callable[..., Sequence[float]]
GwLoss = Callable[[float, float, float], float]

GW_TERMINATION_FRACTION = 0.1
GW_TERMINATION_MAX_YP = 1.0
COMBINED_GW_ENERGY_MAX_YP = 1.0

# Matches the combined production scan in cluster/launch_capture_transfers.slurm.
# Examples import this preset; angular and pericenter sampling remain explicit.
PRODUCTION_TRANSFER_NUMERICS = dict(
    b2b_lomax=6, b2f_lomax=10, threshold=1e-4,
    nmax_initial=6, max_n_limit=35, max_rho_pts=1000,
)


@dataclass(frozen=True)
class TransferConfig:
    """Numerical and physical settings for one transfer table."""

    state: tuple[int, int, int]
    observable: str
    channel: str
    alpha: float
    q: float
    qc: float
    inclinations: np.ndarray
    n_yps: int
    yp_min: float
    yp_max: float
    results_dir: Path
    lomax: int
    threshold: float
    b2b_lomax: int = 6
    b2f_lomax: int = 10
    probability_threshold: float = 0.1
    nmax_initial: int = 20
    max_n_limit: int = 70
    max_rho_pts: int = 1000
    ascending: float = 0.0
    pericenter: float = 0.0
    pericenters: np.ndarray | None = None
    overwrite: bool = False
    verbose_kernel: bool = False
    reuse_bound_from: Path | None = None


def parse_state(text: str) -> tuple[int, int, int]:
    """Parse and validate a compact hydrogenic cloud state.

    Args:
        text (str): State written as ``211`` or ``2,1,1``.

    Returns:
        tuple[int, int, int]: Validated ``(n, ell, m)`` state.
    """
    compact = text.replace(",", "").replace(" ", "")
    if len(compact) != 3 or not compact.isdigit():
        raise argparse.ArgumentTypeError("state must look like 211 or 3,2,2")
    state = tuple(int(value) for value in compact)
    n, ell, m = state
    if n <= 0 or ell < 0 or ell >= n or abs(m) > ell:
        raise argparse.ArgumentTypeError(f"invalid hydrogenic state: {state}")
    return state


def parse_observable(text: str) -> str:
    """Normalize convenient transfer-observable aliases.

    Args:
        text (str): Observable name or supported alias.

    Returns:
        str: Canonical observable name.
    """
    aliases = {
        "energy": "energy",
        "de": "energy",
        "angular_momentum": "angular_momentum",
        "angular-momentum": "angular_momentum",
        "dlz": "angular_momentum",
        "transition_probability": "transition_probability",
        "transition-probability": "transition_probability",
        "probability": "transition_probability",
        "dp": "transition_probability",
        "all": "all",
        "combined": "all",
    }
    try:
        return aliases[text.lower()]
    except KeyError as exc:
        raise argparse.ArgumentTypeError(
            "observable must be energy/dE, angular_momentum/dLz, or "
            "transition_probability/dP, or all/combined"
        ) from exc


def default_inclinations(state: tuple[int, int, int]) -> np.ndarray:
    """Return the inclination grid used by state-specific jobs.

    Args:
        state (tuple[int, int, int]): Initial hydrogenic cloud state.

    Returns:
        np.ndarray: Strictly increasing inclination grid in radians.
    """
    if state == (2, 1, 1):
        return np.asarray(
            [
                0.0,
                np.pi / 6,
                np.pi / 4,
                np.pi / 3,
                np.pi / 2,
                2 * np.pi / 3,
                3 * np.pi / 4,
                5 * np.pi / 6,
                np.pi,
            ]
        )
    if state == (3, 2, 2):
        return np.asarray(
            [
                0.0,
                np.pi / 6,
                np.pi / 4,
                np.pi / 3,
                np.pi / 2,
                2 * np.pi / 3,
                3 * np.pi / 4,
                5 * np.pi / 6,
                np.pi,
            ]
        )
    raise ValueError(
        "no default inclination grid for this state; pass --inclinations"
    )


def yp_grid(config: TransferConfig) -> np.ndarray:
    r"""Construct the descending logarithmic pericenter grid.

    For N>1, y_{p,i}=y_{p,\max}
    (y_{p,\min}/y_{p,\max})^{i/(N-1)}, i=0,\dots,N-1.
    The physical coordinate y_p=r_p/r_B appears in Eq. (S22)
    of arXiv:2609.12052v1.

    Args:
        config (TransferConfig): Resolved transfer-job configuration.

    Returns:
        np.ndarray: Descending dimensionless pericenter values.
    """
    return np.logspace(
        np.log10(config.yp_min), np.log10(config.yp_max), config.n_yps
    )[::-1]


def output_path(config: TransferConfig) -> Path:
    """Return the deterministic NPZ path owned by this invocation.

    Args:
        config (TransferConfig): Resolved transfer-job configuration.

    Returns:
        Path: Output archive path.
    """
    if config.observable == "all" and config.channel == "both":
        return encounter_bundle_path(
            config.results_dir,
            config.state,
            config.alpha,
            config.q,
        )
    return encounter_table_path(
        config.results_dir,
        config.state,
        config.channel,
        config.alpha,
        config.q,
        observable=config.observable,
    )


def resolve_kernel(observable: str, channel: str) -> Kernel:
    r"""Load only the numerical kernel required by the requested job.

    For each requested channel, tabulate
    X(y_p,\iota,\omega)=(P,\delta E/M_1,\delta L^z/(GM_1^2)),
    using arXiv:2609.12052v1, Eqs. (S24), (S25), (S28),
    (S33) and (S34). The single-observable mode selects one component.

    Args:
        observable (str): Canonical transfer observable.
        channel (str): Transition channel, ``b2b`` or ``b2f``.

    Returns:
        Kernel: Matching numerical transfer function.
    """
    if __package__:
        from . import core
    else:
        import core
    if observable == "energy":
        return core.compute_total_dE_b2b if channel == "b2b" else core.compute_total_dE_b2f

    if observable == "transition_probability":
        return core.compute_total_dP_b2b if channel == "b2b" else core.compute_total_dP_b2f

    return core.compute_total_dLz_b2b if channel == "b2b" else core.compute_total_dLz_b2f


def resolve_gw_loss(observable: str) -> GwLoss | None:
    r"""Return the matching gravitational-wave reference loss.

    Return the reference for either
    \delta E_{\rm GW}/M_1=-[85\pi/(12\sqrt2)]
    q^2\sqrt{1+q}\alpha^7 y_p^{-7/2}
    or \delta L_{\rm GW}/(GM_1^2)=-6\pi q^2\alpha^4y_p^{-2}.
    See arXiv:1711.09989, Eq. (19), and the parabolic limit of
    arXiv:2305.15460v4, Eq. (2.14).

    Args:
        observable (str): Canonical transfer observable.

    Returns:
        GwLoss | None: Matching GW loss, or ``None`` for transition probability.
    """
    if observable == "transition_probability":
        return None
    if __package__:
        from . import core
    else:
        import core
    return core.dE_GW if observable == "energy" else core.dL_GW


def _checkpoint_matches(
    config: TransferConfig, table: EncounterTable, yps: np.ndarray
) -> bool:
    """Check that a checkpoint belongs to the exact requested job.

    Args:
        config (TransferConfig): Resolved transfer-job configuration.
        table (EncounterTable): Previously saved checkpoint.
        yps (np.ndarray): Expected dimensionless pericenter grid.

    Returns:
        bool: Whether every physical and numerical setting matches.
    """
    scalar_matches = (
        table.state == config.state
        and table.observable == config.observable
        and table.channel == config.channel
        and (config.channel != "b2f" or table.metadata.get("continuum_version") == CONTINUUM_VERSION)
        and np.isclose(table.alpha, config.alpha, rtol=0.0, atol=1e-14)
        and np.isclose(table.q, config.q, rtol=0.0, atol=1e-14)
        and np.isclose(table.qc, config.qc, rtol=0.0, atol=1e-14)
        and np.isclose(table.ascending, config.ascending, rtol=0.0, atol=1e-14)
        and (
            config.pericenters is not None
            or np.isclose(
                table.pericenter,
                config.pericenter,
                rtol=0.0,
                atol=1e-14,
            )
        )
    )
    if config.pericenters is None:
        pericenter_grid_matches = table.pericenters is None
    else:
        pericenter_grid_matches = (
            table.pericenters is not None
            and np.array_equal(table.pericenters, config.pericenters)
            and np.array_equal(
                table.pericenter_evaluated_mask,
                pericenter_evaluated_mask(config),
            )
        )
    expected_settings: dict[str, int | float | bool] = {
        "lomax": config.lomax,
        "threshold": config.threshold,
    }
    if config.observable == "transition_probability":
        expected_settings["gw_termination_enabled"] = False
    else:
        expected_settings.update(
            gw_termination_fraction=GW_TERMINATION_FRACTION,
            gw_termination_max_yp=GW_TERMINATION_MAX_YP,
        )
    if config.channel == "b2b":
        expected_settings.update(
            nmax_initial=config.nmax_initial,
            max_n_limit=config.max_n_limit,
        )
    else:
        expected_settings.update(max_rho_pts=config.max_rho_pts)

    settings_match = True
    for name, expected in expected_settings.items():
        actual = table.metadata.get(name)
        if actual is None or not np.isclose(
            float(actual), float(expected), rtol=0.0, atol=1e-14
        ):
            settings_match = False
            break

    return bool(
        scalar_matches
        and pericenter_grid_matches
        and settings_match
        and np.array_equal(table.inclinations, config.inclinations)
        and np.array_equal(table.yp, yps)
    )


def _kernel_kwargs(config: TransferConfig) -> dict[str, object]:
    """Build channel-specific arguments for a transfer function.

    Args:
        config (TransferConfig): Resolved transfer-job configuration.

    Returns:
        dict[str, object]: Keyword arguments accepted by the selected kernel.
    """
    common: dict[str, object] = {
        "alpha": config.alpha,
        "q": config.q,
        "st1": config.state,
        "ascending": config.ascending,
        "pericenter": config.pericenter,
        "lomax": config.lomax,
        "threshold": config.threshold,
        "verbose": config.verbose_kernel,
    }
    # The total single-particle transition probability is independent of the
    # cloud occupation/mass fraction. Energy and angular momentum retain qc.
    if config.observable != "transition_probability":
        common["qc"] = config.qc
    if config.channel == "b2b":
        common.update(
            nmax_initial=config.nmax_initial,
            max_n_limit=config.max_n_limit,
        )
    else:
        common.update(max_rho_pts=config.max_rho_pts)
    return common


def pericenter_evaluated_mask(config: TransferConfig) -> np.ndarray | None:
    r"""Return which ``(inclination, omega)`` combinations require evaluation.

    At \iota=0,\pi the matrix d^\ell_{m m'}(\iota)
    enforces m'=\pm m, so changing \omega multiplies each
    final-state amplitude by an overall phase and leaves |\mathcal A|^2
    unchanged. See arXiv:2609.12052v1, Eqs. (S18), (S20), (S21).
    Only the first stored \omega index needs evaluation at either pole.

    At ``iota=0`` and ``iota=pi`` the argument of pericenter is a coordinate
    degeneracy for total transfer from a pure ``|nlm>`` state. Only omega=0 is
    evaluated there; its value is copied across the stored omega axis.
    """
    if config.pericenters is None:
        return None
    mask = np.ones(
        (config.inclinations.size, config.pericenters.size), dtype=bool
    )
    pole_rows = np.isclose(config.inclinations, 0.0, rtol=0.0, atol=1e-14) | (
        np.isclose(config.inclinations, np.pi, rtol=0.0, atol=1e-14)
    )
    mask[pole_rows, 1:] = False
    return mask


def _gw_termination_settings(config: TransferConfig) -> dict[str, float | bool]:
    r"""Return observable-specific checkpoint metadata for small-radius stopping.

    When the reference is active, the small-radius scan stops
    at y_p<Y_{\rm max} and |X_{\rm cloud}|<f_{\rm GW}|X_{\rm GW}|,
    where Y_{\rm max}=GW_TERMINATION_MAX_YP and
    f_{\rm GW}=GW_TERMINATION_FRACTION. The reference channels
    use Eq. (19) of arXiv:1711.09989 for energy and the parabolic
    limit of Eq. (2.14) of arXiv:2305.15460v4 for angular momentum.

    Args:
        config (TransferConfig): Resolved transfer-job configuration.

    Returns:
        dict[str, float | bool]: GW cutoff settings or an explicit disabled flag.
    """
    if config.observable == "transition_probability":
        return {"gw_termination_enabled": False}
    return {
        "gw_termination_fraction": GW_TERMINATION_FRACTION,
        "gw_termination_max_yp": GW_TERMINATION_MAX_YP,
    }


def resolve_combined_kernels() -> tuple[CombinedKernel, CombinedKernel]:
    r"""Return the shared-amplitude bound and continuum transfer kernels.

    For each requested channel, tabulate
    X(y_p,\iota,\omega)=(P,\delta E/M_1,\delta L^z/(GM_1^2)),
    using arXiv:2609.12052v1, Eqs. (S24), (S25), (S28),
    (S33) and (S34). The single-observable mode selects one component.

    Returns:
        tuple[CombinedKernel, CombinedKernel]: Bound-bound and bound-free
        kernels, each returning probability, energy, and angular momentum.
    """
    if __package__:
        from . import core
    else:
        import core
    return core.compute_total_transfers_b2b, core.compute_total_transfers_b2f


def _combined_values(result: Sequence[float], label: str) -> tuple[float, float, float]:
    r"""Extract and validate the physical triplet returned by a joint kernel.

    Return (\max(P,0),\delta E/M_1,\delta L^z/(GM_1^2))
    for a finite triplet, rejecting probability below -10^{-12}.
    The raw observables are defined by arXiv:2609.12052v1, Eqs. (S24),
    (S25), (S28), (S33) and (S34).

    Args:
        result (Sequence[float]): Kernel result whose first entries are
            probability, energy, and angular momentum.
        label (str): Channel label used in error messages.

    Returns:
        tuple[float, float, float]: Validated ``(dP, dE, dLz)`` values.
    """
    if len(result) < 3:
        raise ValueError(f"{label} combined kernel returned fewer than 3 values")
    probability, energy, angular_momentum = (
        float(result[0]),
        float(result[1]),
        float(result[2]),
    )
    if not np.all(np.isfinite([probability, energy, angular_momentum])):
        raise FloatingPointError(f"{label} combined kernel returned non-finite values")
    if probability < -1.0e-12:
        raise FloatingPointError(
            f"{label} combined kernel returned negative probability {probability}"
        )
    return max(0.0, probability), energy, angular_momentum


def _combined_termination_flags(
    *,
    yp: float,
    total_probability: float,
    total_energy: float,
    probability_threshold: float,
    gw_energy: float | None,
) -> tuple[bool, bool]:
    r"""Return diagnostic probability and signed-energy stopping decisions.

    For a descending pericenter grid, stop a track at the
    first sample with y_p<1 and |\delta E_{\rm b}+\delta E_{\rm u}|
    <|\delta E_{\rm GW}|. The two terms entering this comparison
    come from Eq. (S36) of arXiv:2609.12052v1. This data-window rule
    is separate from the perturbative probability criterion in Eq. (S23).

    Probability is retained only as a diagnostic and never stops the scan.
    The energy criterion applies only at ``yp < 1`` and compares loss
    magnitudes because both cloud and GW orbital-energy losses are stored as
    negative numbers.  The saved probability can later be used as an optional
    validity cut by the rate calculation.
    """
    del total_probability, probability_threshold
    probability_exceeded = False
    energy_exceeded = bool(
        yp < COMBINED_GW_ENERGY_MAX_YP
        and gw_energy is not None
        and abs(total_energy) < abs(gw_energy)
    )
    return probability_exceeded, energy_exceeded


def _retrofit_combined_termination(
    *,
    config: TransferConfig,
    yps: np.ndarray,
    completed_points: int,
    arrays: dict[str, np.ndarray],
    computed_mask: np.ndarray,
    valid_mask: np.ndarray,
    cutoff_yp: np.ndarray,
    angle_evaluated_mask: np.ndarray,
    gw_loss: GwLoss,
) -> tuple[int, int, int]:
    r"""Apply the current energy-only stopping rule to an older checkpoint.

    For a descending pericenter grid, stop a track at the
    first sample with y_p<1 and |\delta E_{\rm b}+\delta E_{\rm u}|
    <|\delta E_{\rm GW}|. The two terms entering this comparison
    come from Eq. (S36) of arXiv:2609.12052v1. This data-window rule
    is separate from the perturbative probability criterion in Eq. (S23).

    Returns the numbers of evaluated angular tracks whose first boundary is
    due to probability, energy, or both.  The probability counts are retained
    in the return contract for log compatibility and are always zero. Samples
    below the energy boundary are cleared back to masked NaNs.
    """
    probability_boundaries = 0
    energy_boundaries = 0
    both_boundaries = 0
    gw_by_index: dict[int, float] = {}
    for index in range(completed_points):
        yp = float(yps[index])
        if yp < COMBINED_GW_ENERGY_MAX_YP:
            value = float(gw_loss(yp, config.alpha, config.q))
            if not np.isfinite(value):
                raise FloatingPointError("dE_GW returned a non-finite value")
            gw_by_index[index] = value

    for inclination_index in range(config.inclinations.size):
        for pericenter_index in range(angle_evaluated_mask.shape[1]):
            if not angle_evaluated_mask[inclination_index, pericenter_index]:
                continue
            cutoff_yp[inclination_index, pericenter_index] = np.nan
            valid_mask[inclination_index, pericenter_index, :] = False
            boundary_index = None
            boundary_flags = (False, False)
            for index in range(completed_points):
                if not computed_mask[inclination_index, pericenter_index, index]:
                    continue
                total_probability = (
                    arrays["probability_b2b"][inclination_index, pericenter_index, index]
                    + arrays["probability_b2f"][inclination_index, pericenter_index, index]
                )
                total_energy = (
                    arrays["energy_b2b"][inclination_index, pericenter_index, index]
                    + arrays["energy_b2f"][inclination_index, pericenter_index, index]
                )
                boundary_flags = _combined_termination_flags(
                    yp=float(yps[index]),
                    total_probability=float(total_probability),
                    total_energy=float(total_energy),
                    probability_threshold=config.probability_threshold,
                    gw_energy=gw_by_index.get(index),
                )
                if any(boundary_flags):
                    boundary_index = index
                    break
                valid_mask[inclination_index, pericenter_index, index] = True

            if boundary_index is None:
                continue
            probability_bad, energy_bad = boundary_flags
            probability_boundaries += int(probability_bad)
            energy_boundaries += int(energy_bad)
            both_boundaries += int(probability_bad and energy_bad)
            cutoff_yp[inclination_index, pericenter_index] = yps[boundary_index]
            for array in arrays.values():
                array[
                    inclination_index,
                    pericenter_index,
                    boundary_index + 1 :,
                ] = np.nan
            computed_mask[
                inclination_index,
                pericenter_index,
                boundary_index + 1 :,
            ] = False
            valid_mask[
                inclination_index,
                pericenter_index,
                boundary_index:,
            ] = False

        if not np.all(angle_evaluated_mask[inclination_index]):
            for array in arrays.values():
                array[inclination_index, :, :] = array[inclination_index, 0, :]
            computed_mask[inclination_index, :, :] = computed_mask[
                inclination_index, 0, :
            ]
            valid_mask[inclination_index, :, :] = valid_mask[
                inclination_index, 0, :
            ]
            cutoff_yp[inclination_index, :] = cutoff_yp[inclination_index, 0]

    return probability_boundaries, energy_boundaries, both_boundaries


def _infer_combined_completed_points(
    *,
    yps: np.ndarray,
    computed_mask: np.ndarray,
    cutoff_yp: np.ndarray,
    angle_evaluated_mask: np.ndarray,
) -> int:
    """Infer the completed global yp prefix from physical checkpoint arrays.

    A trajectory satisfies a later global yp index either when that sample was
    computed or when the trajectory already crossed its boundary at a larger
    yp. This makes recovery robust to stale ``metadata.completed_points``.
    """
    finite_cutoff = np.isfinite(cutoff_yp)
    completed_points = 0
    for index, yp in enumerate(yps):
        stopped_before_index = finite_cutoff & (float(yp) < cutoff_yp)
        satisfied = computed_mask[..., index] | stopped_before_index
        if not np.all(satisfied[angle_evaluated_mask]):
            break
        completed_points = index + 1
    return completed_points


def _bundle_checkpoint_matches(
    config: TransferConfig, bundle: object, yps: np.ndarray, *, bound_source: bool = False,
) -> bool:
    """Check a combined checkpoint or archived bound source against a job.

    Args:
        config (TransferConfig): Requested combined transfer configuration.
        bundle (object): Loaded encounter bundle.
        yps (np.ndarray): Requested pericenter knots.
        bound_source (bool): Allow logspace roundoff only when adopting
            the archived knots for both channels. Resumes must match exactly.

    Returns:
        bool: True only when all physical grids and numerical settings match.
    """
    pericenters = (
        np.asarray([config.pericenter], dtype=float)
        if config.pericenters is None
        else config.pericenters
    )
    expected_mask = pericenter_evaluated_mask(config)
    if expected_mask is None:
        expected_mask = np.ones((config.inclinations.size, 1), dtype=bool)
    expected_metadata = {
        "b2b_lomax": config.b2b_lomax,
        "b2f_lomax": config.b2f_lomax,
        "threshold": config.threshold,
        "nmax_initial": config.nmax_initial,
        "max_n_limit": config.max_n_limit,
        "max_rho_pts": config.max_rho_pts,
        "probability_threshold": config.probability_threshold,
        "termination_policy_version": 2,
    }
    settings_match = all(
        name in bundle.metadata
        and np.isclose(
            float(bundle.metadata[name]),
            float(expected),
            rtol=0.0,
            atol=1.0e-14,
        )
        for name, expected in expected_metadata.items()
    )
    same_grid = (
        bundle.yp.shape == yps.shape
        and np.all(np.abs(bundle.yp - yps) <= 4 * np.spacing(yps))
    ) if bound_source else np.array_equal(bundle.yp, yps)
    return bool(
        bundle.state == config.state
        and np.isclose(bundle.alpha, config.alpha, rtol=0.0, atol=1.0e-14)
        and np.isclose(bundle.q, config.q, rtol=0.0, atol=1.0e-14)
        and np.isclose(bundle.qc, config.qc, rtol=0.0, atol=1.0e-14)
        and np.isclose(
            bundle.ascending, config.ascending, rtol=0.0, atol=1.0e-14
        )
        and np.array_equal(bundle.inclinations, config.inclinations)
        and np.array_equal(bundle.pericenters, pericenters)
        and np.array_equal(bundle.pericenter_evaluated_mask, expected_mask)
        and same_grid
        and settings_match
    )


def compute_combined_transfer(
    config: TransferConfig,
    *,
    b2b_kernel: CombinedKernel | None = None,
    b2f_kernel: CombinedKernel | None = None,
    gw_loss: GwLoss | None = None,
) -> Path:
    r"""Compute all observables and both channels from shared amplitudes.

    For each requested channel, tabulate
    X(y_p,\iota,\omega)=(P,\delta E/M_1,\delta L^z/(GM_1^2)),
    using arXiv:2609.12052v1, Eqs. (S24), (S25), (S28),
    (S33) and (S34). The single-observable mode selects one component.

    For a descending pericenter grid, stop a track at the
    first sample with y_p<1 and |\delta E_{\rm b}+\delta E_{\rm u}|
    <|\delta E_{\rm GW}|. The two terms entering this comparison
    come from Eq. (S36) of arXiv:2609.12052v1. This data-window rule
    is separate from the perturbative probability criterion in Eq. (S23).

    Each angular trajectory is followed from large to small pericenter. The
    first point where the cloud-loss magnitude is smaller than the GW-loss
    magnitude at ``yp < 1`` is stored as an invalid boundary point. Smaller
    pericenters remain unevaluated and are represented by masked NaNs. Total
    transition probability is always saved and never terminates this scan.

    Args:
        config (TransferConfig): Combined job configuration. It must use
            ``observable='all'`` and ``channel='both'``.
        b2b_kernel (CombinedKernel | None): Optional bound-state test override.
        b2f_kernel (CombinedKernel | None): Optional continuum test override.
        gw_loss (GwLoss | None): Optional signed GW-energy-loss test override.

    Returns:
        Path: Complete or checkpointed encounter-bundle path.
    """
    if config.observable != "all" or config.channel != "both":
        raise ValueError("combined computation requires observable=all, channel=both")

    yps = yp_grid(config)
    path = output_path(config)
    pericenters = (
        np.asarray([config.pericenter], dtype=float)
        if config.pericenters is None
        else np.asarray(config.pericenters, dtype=float)
    )
    if config.pericenters is None:
        angle_evaluated_mask = np.ones(
            (config.inclinations.size, 1), dtype=bool
        )
    else:
        mask = pericenter_evaluated_mask(config)
        if mask is None:  # pragma: no cover - guarded by explicit pericenters
            raise RuntimeError("missing pericenter evaluation mask")
        angle_evaluated_mask = mask

    shape = (config.inclinations.size, pericenters.size, config.n_yps)
    arrays = {
        name: np.full(shape, np.nan, dtype=float)
        for name in (
            "probability_b2b",
            "energy_b2b",
            "angular_momentum_b2b",
            "probability_b2f",
            "energy_b2f",
            "angular_momentum_b2f",
        )
    }
    computed_mask = np.zeros(shape, dtype=bool)
    valid_mask = np.zeros(shape, dtype=bool)
    cutoff_yp = np.full(shape[:2], np.nan, dtype=float)
    start = 0
    bound_source = None
    bound_hash = None
    if config.reuse_bound_from is not None:
        if b2b_kernel is not None:
            raise ValueError("Choose either a bound kernel or a saved bound channel")
        source_path = encounter_bundle_path(
            config.reuse_bound_from, config.state, config.alpha, config.q
        )
        if source_path.resolve() == path.resolve():
            raise ValueError("Choose a separate output directory for the continuum rebuild")
        bound_source = load_encounter_bundle(source_path)
        # logspace can differ by a few ulps across platforms. Use the saved
        # knots for both channels and still require an exact match on resume.
        if not _bundle_checkpoint_matches(config, bound_source, yps, bound_source=True):
            raise ValueError(f"Bound-channel source grid or settings differ: {source_path}")
        yps = bound_source.yp.copy()
        bound_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    checkpoint_loaded = False

    if path.exists() and not config.overwrite:
        checkpoint_loaded = True
        checkpoint = load_encounter_bundle(path, allow_incomplete=True)
        if (not _bundle_checkpoint_matches(config, checkpoint, yps)
                or checkpoint.metadata.get("continuum_version") != CONTINUUM_VERSION
                or checkpoint.metadata.get("bound_source_sha256") != bound_hash):
            raise ValueError(
                f"existing bundle does not match this job: {path}; use "
                "--overwrite or choose another --results-dir"
            )
        metadata_start = int(checkpoint.metadata.get("completed_points", 0))
        if not 0 <= metadata_start <= config.n_yps:
            raise ValueError(f"invalid completed_points={metadata_start} in {path}")
        for name in arrays:
            arrays[name][...] = getattr(checkpoint, name)
        computed_mask[...] = checkpoint.computed_mask
        valid_mask[...] = checkpoint.perturbative_valid_mask
        cutoff_yp[...] = checkpoint.cutoff_yp
        start = _infer_combined_completed_points(
            yps=yps,
            computed_mask=computed_mask,
            cutoff_yp=cutoff_yp,
            angle_evaluated_mask=angle_evaluated_mask,
        )
        if start != metadata_start:
            print(
                "WARNING: corrected stale completed_points metadata: "
                f"stored={metadata_start} inferred={start}",
                flush=True,
            )
        print(f"Resuming {path} at yp index {start}/{config.n_yps}", flush=True)

    selected_b2b, selected_b2f = (
        resolve_combined_kernels()
        if b2b_kernel is None or b2f_kernel is None
        else (b2b_kernel, b2f_kernel)
    )
    if b2b_kernel is not None:
        selected_b2b = b2b_kernel
    if b2f_kernel is not None:
        selected_b2f = b2f_kernel
    selected_gw_loss = gw_loss or resolve_gw_loss("energy")
    if selected_gw_loss is None:  # pragma: no cover - energy always resolves
        raise RuntimeError("combined computation requires dE_GW")

    def metadata(completed_points: int) -> dict[str, object]:
        return {
            "completed_points": completed_points,
            "generator": "compute_transfer.py",
            "continuum_version": CONTINUUM_VERSION if config.channel != "b2b" else None,
            "bound_source_sha256": bound_hash,
            "observable_mode": "all",
            "channel_mode": "both",
            "b2b_lomax": config.b2b_lomax,
            "b2f_lomax": config.b2f_lomax,
            "threshold": config.threshold,
            "nmax_initial": config.nmax_initial,
            "max_n_limit": config.max_n_limit,
            "max_rho_pts": config.max_rho_pts,
            "probability_threshold": config.probability_threshold,
            "probability_termination_enabled": False,
            "termination_policy_version": 2,
            "gw_energy_termination_enabled": True,
            "gw_energy_termination_max_yp": COMBINED_GW_ENERGY_MAX_YP,
            "gw_energy_termination_factor": 1.0,
            "termination_conditions": (
                "yp < 1 and abs(dE_cloud) < abs(dE_GW); "
                "P_total is saved but does not terminate"
            ),
            "energy_sign_convention": (
                "signed losses are stored negative; termination compares magnitudes"
            ),
            "scan_direction": "descending_yp",
            "pericenter_grid_period": float(2.0 * np.pi),
            "pericenter_grid_endpoint": False,
            "pericenter_pole_fill": "copy_omega0",
        }

    def save(completed_points: int) -> None:
        save_encounter_bundle(
            path,
            state=config.state,
            alpha=config.alpha,
            q=config.q,
            qc=config.qc,
            inclinations=config.inclinations,
            pericenters=pericenters,
            yp=yps,
            probability_b2b=arrays["probability_b2b"],
            energy_b2b=arrays["energy_b2b"],
            angular_momentum_b2b=arrays["angular_momentum_b2b"],
            probability_b2f=arrays["probability_b2f"],
            energy_b2f=arrays["energy_b2f"],
            angular_momentum_b2f=arrays["angular_momentum_b2f"],
            pericenter_evaluated_mask=angle_evaluated_mask,
            computed_mask=computed_mask,
            perturbative_valid_mask=valid_mask,
            cutoff_yp=cutoff_yp,
            ascending=config.ascending,
            metadata=metadata(completed_points),
        )

    if checkpoint_loaded:
        probability_boundaries, energy_boundaries, both_boundaries = (
            _retrofit_combined_termination(
                config=config,
                yps=yps,
                completed_points=start,
                arrays=arrays,
                computed_mask=computed_mask,
                valid_mask=valid_mask,
                cutoff_yp=cutoff_yp,
                angle_evaluated_mask=angle_evaluated_mask,
                gw_loss=selected_gw_loss,
            )
        )
        print(
            "Retrofitted checkpoint stopping rules: "
            f"probability_boundaries={probability_boundaries} "
            f"energy_boundaries={energy_boundaries} "
            f"both_boundaries={both_boundaries}",
            flush=True,
        )
        if start == config.n_yps or not np.any(
            angle_evaluated_mask & ~np.isfinite(cutoff_yp)
        ):
            save(config.n_yps)
            print(f"Complete combined bundle already exists: {path}", flush=True)
            return path
        save(start)

    continuum = None
    if b2f_kernel is None and np.count_nonzero(angle_evaluated_mask) > 1:
        if __package__:
            from .continuum_grid import continuum_grid
        else:
            from continuum_grid import continuum_grid

        continuum = continuum_grid(config, pericenters, angle_evaluated_mask)

    for index in range(start, config.n_yps):
        actual_active = angle_evaluated_mask & ~np.isfinite(cutoff_yp)
        if not np.any(actual_active):
            save(config.n_yps)
            print("All angular trajectories reached a stopping boundary.", flush=True)
            return path

        yp = float(yps[index])
        yp_started = time.perf_counter()
        continuum_values = continuum(yp) if continuum is not None else None
        evaluated_now = 0
        terminated_now = 0
        probability_terminated_now = 0
        energy_terminated_now = 0
        both_terminated_now = 0
        maximum_probability = 0.0
        minimum_total_energy = np.inf
        minimum_energy_to_gw_ratio = np.inf
        gw_energy = None
        if yp < COMBINED_GW_ENERGY_MAX_YP:
            gw_energy = float(selected_gw_loss(yp, config.alpha, config.q))
            if not np.isfinite(gw_energy):
                raise FloatingPointError("dE_GW returned a non-finite value")

        for inclination_index, inclination in enumerate(config.inclinations):
            for pericenter_index, pericenter in enumerate(pericenters):
                if not angle_evaluated_mask[inclination_index, pericenter_index]:
                    continue
                if np.isfinite(cutoff_yp[inclination_index, pericenter_index]):
                    continue

                common = {
                    "yp": yp,
                    "alpha": config.alpha,
                    "q": config.q,
                    "qc": config.qc,
                    "st1": config.state,
                    "incl": float(inclination),
                    "ascending": config.ascending,
                    "pericenter": float(pericenter),
                    "threshold": config.threshold,
                    "verbose": config.verbose_kernel,
                }
                cell = (inclination_index, pericenter_index, index)
                if bound_source is not None and bound_source.computed_mask[cell]:
                    bound = (bound_source.probability_b2b[cell],
                             bound_source.energy_b2b[cell],
                             bound_source.angular_momentum_b2b[cell])
                else:
                    # A changed energy cutoff can expose a previously masked point.
                    bound = selected_b2b(
                        **common, nmax_initial=config.nmax_initial,
                        lomax=config.b2b_lomax, max_n_limit=config.max_n_limit,
                    )
                b2b = _combined_values(bound, "b2b")
                if continuum_values is None:
                    free = selected_b2f(
                        **common, lomax=config.b2f_lomax, max_rho_pts=config.max_rho_pts,
                    )
                else:
                    free = continuum_values[inclination_index, pericenter_index]
                b2f = _combined_values(free, "b2f")

                for name, value in zip(
                    (
                        "probability_b2b",
                        "energy_b2b",
                        "angular_momentum_b2b",
                    ),
                    b2b,
                ):
                    arrays[name][inclination_index, pericenter_index, index] = value
                for name, value in zip(
                    (
                        "probability_b2f",
                        "energy_b2f",
                        "angular_momentum_b2f",
                    ),
                    b2f,
                ):
                    arrays[name][inclination_index, pericenter_index, index] = value

                total_probability = b2b[0] + b2f[0]
                total_energy = b2b[1] + b2f[1]
                computed_mask[inclination_index, pericenter_index, index] = True
                probability_bad, energy_bad = _combined_termination_flags(
                    yp=yp,
                    total_probability=total_probability,
                    total_energy=total_energy,
                    probability_threshold=config.probability_threshold,
                    gw_energy=gw_energy,
                )
                valid = not energy_bad
                valid_mask[inclination_index, pericenter_index, index] = valid
                maximum_probability = max(maximum_probability, total_probability)
                minimum_total_energy = min(minimum_total_energy, total_energy)
                if gw_energy is not None and gw_energy != 0.0:
                    minimum_energy_to_gw_ratio = min(
                        minimum_energy_to_gw_ratio,
                        abs(total_energy) / abs(gw_energy),
                    )
                evaluated_now += 1
                if energy_bad:
                    cutoff_yp[inclination_index, pericenter_index] = yp
                    terminated_now += 1
                    probability_terminated_now += int(probability_bad)
                    energy_terminated_now += int(energy_bad)
                    both_terminated_now += int(probability_bad and energy_bad)

            if not np.all(angle_evaluated_mask[inclination_index]):
                for name in arrays:
                    arrays[name][inclination_index, :, index] = arrays[name][
                        inclination_index, 0, index
                    ]
                computed_mask[inclination_index, :, index] = computed_mask[
                    inclination_index, 0, index
                ]
                valid_mask[inclination_index, :, index] = valid_mask[
                    inclination_index, 0, index
                ]
                cutoff_yp[inclination_index, :] = cutoff_yp[inclination_index, 0]

        save(index + 1)
        elapsed = time.perf_counter() - yp_started
        print(
            f"[{index + 1}/{config.n_yps}] yp={yp:.6g} "
            f"yp_seconds={elapsed:.3f} evaluated_angles={evaluated_now} "
            f"terminated_now={terminated_now} "
            f"probability_terminated_now={probability_terminated_now} "
            f"energy_terminated_now={energy_terminated_now} "
            f"both_terminated_now={both_terminated_now} "
            f"max_total_probability={maximum_probability:.6g} "
            f"min_total_energy={minimum_total_energy:.6g} "
            f"dE_GW={gw_energy if gw_energy is not None else 'not_applied'} "
            "min_abs_dE_cloud_over_abs_dE_GW="
            f"{minimum_energy_to_gw_ratio if gw_energy is not None else 'not_applied'} "
            f"saved {path.name}",
            flush=True,
        )

    return path


def _compute_transfer_pericenter_grid(
    config: TransferConfig,
    kernel: Kernel | None,
    gw_loss: GwLoss | None,
) -> Path:
    r"""Compute or resume a table with explicit inclination and omega axes.

    For each requested channel, tabulate
    X(y_p,\iota,\omega)=(P,\delta E/M_1,\delta L^z/(GM_1^2)),
    using arXiv:2609.12052v1, Eqs. (S24), (S25), (S28),
    (S33) and (S34). The single-observable mode selects one component.

    When the reference is active, the small-radius scan stops
    at y_p<Y_{\rm max} and |X_{\rm cloud}|<f_{\rm GW}|X_{\rm GW}|,
    where Y_{\rm max}=GW_TERMINATION_MAX_YP and
    f_{\rm GW}=GW_TERMINATION_FRACTION. The reference channels
    use Eq. (19) of arXiv:1711.09989 for energy and the parabolic
    limit of Eq. (2.14) of arXiv:2305.15460v4 for angular momentum.
    """
    if config.pericenters is None:
        raise ValueError("pericenter-grid computation requires pericenters")

    yps = yp_grid(config)
    path = output_path(config)
    evaluated_mask = pericenter_evaluated_mask(config)
    if evaluated_mask is None:  # pragma: no cover - guarded above
        raise RuntimeError("missing evaluated-pericenter mask")
    values = np.zeros(
        (
            config.inclinations.size,
            config.pericenters.size,
            config.n_yps,
        ),
        dtype=float,
    )
    termination_yps: list[list[float | None]] = [
        [None] * config.pericenters.size
        for _ in range(config.inclinations.size)
    ]
    start = 0

    if path.exists() and not config.overwrite:
        checkpoint = load_encounter_table(path, allow_incomplete=True)
        if not _checkpoint_matches(config, checkpoint, yps):
            raise ValueError(
                f"existing checkpoint does not match this angular job: {path}; "
                "use --overwrite or choose another --results-dir"
            )
        start = int(checkpoint.metadata.get("completed_points", 0))
        if not 0 <= start <= config.n_yps:
            raise ValueError(f"invalid completed_points={start} in {path}")
        if checkpoint.values.shape != values.shape:
            raise ValueError(
                f"checkpoint values have shape {checkpoint.values.shape}; "
                f"expected {values.shape}"
            )
        values[:, :, :start] = checkpoint.values[:, :, :start]
        saved = checkpoint.metadata.get(
            "termination_yp_by_inclination_and_pericenter"
        )
        valid_saved = (
            isinstance(saved, list)
            and len(saved) == config.inclinations.size
            and all(
                isinstance(row, list)
                and len(row) == config.pericenters.size
                and all(
                    value is None
                    or (
                        isinstance(value, (int, float))
                        and np.isfinite(value)
                    )
                    for value in row
                )
                for row in saved
            )
        )
        if not valid_saved:
            raise ValueError(f"invalid angular termination metadata in {path}")
        termination_yps = [
            [None if value is None else float(value) for value in row]
            for row in saved
        ]
        if start == config.n_yps:
            print(f"Complete angular table already exists; skipping: {path}", flush=True)
            return path
        print(f"Resuming {path} at yp index {start}/{config.n_yps}", flush=True)

    selected_kernel = kernel or resolve_kernel(config.observable, config.channel)
    selected_gw_loss = (
        None
        if config.observable == "transition_probability"
        else (gw_loss or resolve_gw_loss(config.observable))
    )
    kwargs = _kernel_kwargs(config)
    kwargs.pop("pericenter")

    for index in range(start, config.n_yps):
        yp = float(yps[index])
        yp_started = time.perf_counter()
        gw_threshold = None
        active_evaluations = any(
            evaluated_mask[i, j] and termination_yps[i][j] is None
            for i in range(config.inclinations.size)
            for j in range(config.pericenters.size)
        )
        if (
            selected_gw_loss is not None
            and yp < GW_TERMINATION_MAX_YP
            and active_evaluations
        ):
            reference_loss = float(selected_gw_loss(yp, config.alpha, config.q))
            if not np.isfinite(reference_loss):
                raise FloatingPointError(f"non-finite GW loss at yp={yp}")
            gw_threshold = GW_TERMINATION_FRACTION * abs(reference_loss)

        skipped_terminated = 0
        terminated_now = 0
        evaluated_now = 0
        for inclination_index, inclination in enumerate(config.inclinations):
            for pericenter_index, pericenter in enumerate(config.pericenters):
                if not evaluated_mask[inclination_index, pericenter_index]:
                    continue
                if termination_yps[inclination_index][pericenter_index] is not None:
                    values[inclination_index, pericenter_index, index] = 0.0
                    skipped_terminated += 1
                    continue

                result = selected_kernel(
                    yp=yp,
                    incl=float(inclination),
                    pericenter=float(pericenter),
                    **kwargs,
                )
                if not np.isfinite(result):
                    raise FloatingPointError(
                        "non-finite result at "
                        f"yp={yp}, inclination={inclination}, omega={pericenter}"
                    )
                values[inclination_index, pericenter_index, index] = float(result)
                evaluated_now += 1
                if gw_threshold is not None and abs(result) < gw_threshold:
                    termination_yps[inclination_index][pericenter_index] = yp
                    terminated_now += 1

            # Symmetry-fill pole rows from the one actually evaluated omega.
            if not np.all(evaluated_mask[inclination_index]):
                values[inclination_index, :, index] = values[
                    inclination_index, 0, index
                ]
                termination_yps[inclination_index] = [
                    termination_yps[inclination_index][0]
                ] * config.pericenters.size

        yp_seconds = time.perf_counter() - yp_started
        metadata = {
            "completed_points": index + 1,
            "generator": "compute_transfer.py",
            "continuum_version": CONTINUUM_VERSION if config.channel != "b2b" else None,
            "lomax": config.lomax,
            "threshold": config.threshold,
            "pericenter_grid_period": float(2.0 * np.pi),
            "pericenter_grid_endpoint": False,
            "pericenter_pole_fill": "copy_omega0",
            "termination_yp_by_inclination_and_pericenter": termination_yps,
        }
        metadata.update(_gw_termination_settings(config))
        if config.observable == "transition_probability":
            metadata["qc_role"] = "stored_for_schema_compatibility_not_used"
        if config.channel == "b2b":
            metadata.update(
                nmax_initial=config.nmax_initial,
                max_n_limit=config.max_n_limit,
            )
        else:
            metadata.update(max_rho_pts=config.max_rho_pts)

        save_encounter_table(
            path,
            state=config.state,
            channel=config.channel,
            observable=config.observable,
            alpha=config.alpha,
            q=config.q,
            qc=config.qc,
            inclinations=config.inclinations,
            yp=yps,
            values=values,
            ascending=config.ascending,
            pericenter=float(config.pericenters[0]),
            pericenters=config.pericenters,
            pericenter_evaluated_mask=evaluated_mask,
            metadata=metadata,
        )
        print(
            f"[{index + 1}/{config.n_yps}] yp={yp:.6g} "
            f"yp_seconds={yp_seconds:.3f} evaluated_angles={evaluated_now} "
            f"skipped_terminated={skipped_terminated} "
            f"terminated_now={terminated_now} saved {path.name}",
            flush=True,
        )

    return path


def compute_transfer(
    config: TransferConfig,
    kernel: Kernel | None = None,
    gw_loss: GwLoss | None = None,
) -> Path:
    r"""Compute or resume one transfer/probability table.

    For each requested channel, tabulate
    X(y_p,\iota,\omega)=(P,\delta E/M_1,\delta L^z/(GM_1^2)),
    using arXiv:2609.12052v1, Eqs. (S24), (S25), (S28),
    (S33) and (S34). The single-observable mode selects one component.

    When the reference is active, the small-radius scan stops
    at y_p<Y_{\rm max} and |X_{\rm cloud}|<f_{\rm GW}|X_{\rm GW}|,
    where Y_{\rm max}=GW_TERMINATION_MAX_YP and
    f_{\rm GW}=GW_TERMINATION_FRACTION. The reference channels
    use Eq. (19) of arXiv:1711.09989 for energy and the parabolic
    limit of Eq. (2.14) of arXiv:2305.15460v4 for angular momentum.

    Energy and angular momentum use the small-radius GW cutoff. Transition
    probability is evaluated over the complete requested pericenter grid.

    Args:
        config (TransferConfig): Resolved transfer-job configuration.
        kernel (Kernel | None): Optional transfer kernel override for testing.
        gw_loss (GwLoss | None): Optional GW reference-loss override for testing.

    Returns:
        Path: Path of the complete NPZ transfer table.
    """
    if config.pericenters is not None:
        return _compute_transfer_pericenter_grid(config, kernel, gw_loss)

    yps = yp_grid(config)
    path = output_path(config)
    values = np.zeros((config.inclinations.size, config.n_yps), dtype=float)
    termination_yps: list[float | None] = [None] * config.inclinations.size
    start = 0

    if path.exists() and not config.overwrite:
        checkpoint = load_encounter_table(path, allow_incomplete=True)
        if not _checkpoint_matches(config, checkpoint, yps):
            raise ValueError(
                f"existing checkpoint does not match this job: {path}; "
                "use --overwrite or choose another --results-dir"
            )
        start = int(checkpoint.metadata.get("completed_points", 0))
        if not 0 <= start <= config.n_yps:
            raise ValueError(f"invalid completed_points={start} in {path}")
        values[:, :start] = checkpoint.values[:, :start]
        saved_termination_yps = checkpoint.metadata.get("termination_yp_by_inclination")
        if (
            not isinstance(saved_termination_yps, list)
            or len(saved_termination_yps) != config.inclinations.size
            or any(
                value is not None
                and (not isinstance(value, (int, float)) or not np.isfinite(value))
                for value in saved_termination_yps
            )
        ):
            raise ValueError(f"invalid termination metadata in {path}")
        termination_yps = [
            None if value is None else float(value) for value in saved_termination_yps
        ]
        if start == config.n_yps:
            print(f"Complete table already exists; skipping: {path}", flush=True)
            return path
        print(f"Resuming {path} at yp index {start}/{config.n_yps}", flush=True)

    selected_kernel = kernel or resolve_kernel(config.observable, config.channel)
    selected_gw_loss = (
        None
        if config.observable == "transition_probability"
        else (gw_loss or resolve_gw_loss(config.observable))
    )
    kwargs = _kernel_kwargs(config)

    for index in range(start, config.n_yps):
        yp = float(yps[index])
        yp_started = time.perf_counter()
        gw_threshold = None
        if (
            selected_gw_loss is not None
            and yp < GW_TERMINATION_MAX_YP
            and any(value is None for value in termination_yps)
        ):
            reference_loss = float(selected_gw_loss(yp, config.alpha, config.q))
            if not np.isfinite(reference_loss):
                raise FloatingPointError(f"non-finite GW loss at yp={yp}")
            gw_threshold = GW_TERMINATION_FRACTION * abs(reference_loss)

        skipped_inclinations = 0
        terminated_now = 0
        for inclination_index, inclination in enumerate(config.inclinations):
            if termination_yps[inclination_index] is not None:
                values[inclination_index, index] = 0.0
                skipped_inclinations += 1
                continue

            result = selected_kernel(
                yp=yp,
                incl=float(inclination),
                **kwargs,
            )
            if not np.isfinite(result):
                raise FloatingPointError(
                    f"non-finite result at yp={yp}, inclination={inclination}"
                )
            values[inclination_index, index] = float(result)
            if gw_threshold is not None and abs(result) < gw_threshold:
                termination_yps[inclination_index] = yp
                terminated_now += 1
        yp_seconds = time.perf_counter() - yp_started

        metadata = {
            "completed_points": index + 1,
            "generator": "compute_transfer.py",
            "continuum_version": CONTINUUM_VERSION if config.channel != "b2b" else None,
            "lomax": config.lomax,
            "threshold": config.threshold,
            "termination_yp_by_inclination": termination_yps,
        }
        metadata.update(_gw_termination_settings(config))
        if config.observable == "transition_probability":
            metadata["qc_role"] = "stored_for_schema_compatibility_not_used"
        if config.channel == "b2b":
            metadata.update(
                nmax_initial=config.nmax_initial,
                max_n_limit=config.max_n_limit,
            )
        else:
            metadata.update(max_rho_pts=config.max_rho_pts)

        save_encounter_table(
            path,
            state=config.state,
            channel=config.channel,
            observable=config.observable,
            alpha=config.alpha,
            q=config.q,
            qc=config.qc,
            inclinations=config.inclinations,
            yp=yps,
            values=values,
            ascending=config.ascending,
            pericenter=config.pericenter,
            metadata=metadata,
        )
        print(
            f"[{index + 1}/{config.n_yps}] yp={yp:.6g} "
            f"yp_seconds={yp_seconds:.3f} "
            f"skipped_inclinations={skipped_inclinations} "
            f"terminated_now={terminated_now} saved {path.name}",
            flush=True,
        )

    return path


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser.

    Returns:
        argparse.ArgumentParser: Configured transfer-job parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=parse_state)
    parser.add_argument("--observable", required=True, type=parse_observable)
    parser.add_argument(
        "--channel", required=True, choices=("b2b", "b2f", "both")
    )
    parser.add_argument("--alpha", required=True, type=float)
    parser.add_argument("--q", required=True, type=float)
    parser.add_argument("--qc", type=float, default=0.01)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--inclinations", nargs="+", type=float)
    parser.add_argument("--n-yps", type=int, default=100)
    parser.add_argument("--yp-min", type=float)
    parser.add_argument("--yp-max", type=float)
    parser.add_argument("--lomax", type=int)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--b2b-lomax", type=int, default=6)
    parser.add_argument("--b2f-lomax", type=int, default=10)
    parser.add_argument("--probability-threshold", type=float, default=0.1)
    parser.add_argument("--nmax-initial", type=int, default=20)
    parser.add_argument("--max-n-limit", type=int, default=70)
    parser.add_argument("--max-rho-pts", type=int, default=1000)
    parser.add_argument("--ascending", type=float, default=0.0)
    parser.add_argument("--pericenter", type=float, default=0.0)
    parser.add_argument(
        "--pericenters",
        nargs="+",
        type=float,
        help=(
            "explicit argument-of-pericenter grid in radians; values are stored "
            "as an additional table axis"
        ),
    )
    parser.add_argument(
        "--reuse-bound-from", type=Path,
        help="For a combined rebuild, reuse matching bound transitions from this directory.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose-kernel", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="use one yp, one inclination, reduced cutoffs, and a separate output directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved job without importing the numerical kernels",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> TransferConfig:
    """Validate arguments and resolve channel-dependent defaults.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.

    Returns:
        TransferConfig: Validated immutable job configuration.
    """
    for name in (
        "alpha",
        "q",
        "qc",
        "threshold",
        "probability_threshold",
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.probability_threshold > 1.0:
        raise ValueError("--probability-threshold must not exceed 1")
    for name in ("n_yps", "nmax_initial", "max_n_limit", "max_rho_pts"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.max_n_limit < args.nmax_initial:
        raise ValueError("--max-n-limit must be at least --nmax-initial")
    pericenters = (
        None
        if args.pericenters is None
        else np.asarray(args.pericenters, dtype=float)
    )
    if pericenters is not None:
        if (
            pericenters.ndim != 1
            or pericenters.size == 0
            or np.any(~np.isfinite(pericenters))
            or np.any(pericenters < 0.0)
            or np.any(pericenters >= 2.0 * np.pi)
            or np.any(np.diff(pericenters) <= 0.0)
        ):
            raise ValueError(
                "--pericenters must be strictly increasing radians in [0, 2*pi)"
            )
        if not np.isclose(args.pericenter, 0.0, rtol=0.0, atol=1e-14):
            raise ValueError("use either --pericenter or --pericenters, not both")

    inclinations = (
        np.asarray(args.inclinations, dtype=float)
        if args.inclinations is not None
        else default_inclinations(args.state)
    )
    if (
        inclinations.ndim != 1
        or inclinations.size == 0
        or np.any(inclinations < 0.0)
        or np.any(inclinations > np.pi)
        or np.any(np.diff(inclinations) <= 0.0)
    ):
        raise ValueError("--inclinations must be strictly increasing values in [0, pi]")

    yp_min = args.yp_min if args.yp_min is not None else max(2 * args.alpha**2, 0.1)
    if args.observable == "all" and args.channel != "both":
        raise ValueError("--observable all requires --channel both")
    if args.channel == "both" and args.observable != "all":
        raise ValueError("--channel both requires --observable all")

    if args.state == (3, 2, 2):
        default_yp_max = 200.0 if args.channel in {"b2b", "both"} else 40.0
    else:
        default_yp_max = 100.0 if args.channel in {"b2b", "both"} else 20.0
    yp_max = args.yp_max if args.yp_max is not None else default_yp_max
    if yp_min <= 0.0 or yp_max <= yp_min:
        raise ValueError("yp limits must satisfy 0 < yp_min < yp_max")

    results_dir = args.results_dir or PROJECT_ROOT / "data" / "output" / "transfers"
    lomax = (
        args.lomax
        if args.lomax is not None
        else (6 if args.channel in {"b2b", "both"} else 10)
    )
    if lomax < 0 or args.b2b_lomax < 0 or args.b2f_lomax < 0:
        raise ValueError("multipole cutoffs must be non-negative")

    if args.reuse_bound_from is not None and args.channel != "both":
        raise ValueError("--reuse-bound-from requires a combined transfer")
    config = TransferConfig(
        reuse_bound_from=args.reuse_bound_from,
        state=args.state,
        observable=args.observable,
        channel=args.channel,
        alpha=args.alpha,
        q=args.q,
        qc=args.qc,
        inclinations=inclinations,
        n_yps=args.n_yps,
        yp_min=yp_min,
        yp_max=yp_max,
        results_dir=results_dir,
        lomax=lomax,
        threshold=args.threshold,
        b2b_lomax=args.b2b_lomax,
        b2f_lomax=args.b2f_lomax,
        probability_threshold=args.probability_threshold,
        nmax_initial=args.nmax_initial,
        max_n_limit=args.max_n_limit,
        max_rho_pts=args.max_rho_pts,
        ascending=args.ascending,
        pericenter=args.pericenter,
        pericenters=pericenters,
        overwrite=args.overwrite,
        verbose_kernel=args.verbose_kernel,
    )
    if args.smoke_test:
        smoke_dir = args.results_dir or PROJECT_ROOT / "data" / "output" / "transfers" / "smoke"
        config = replace(
            config,
            inclinations=np.asarray([0.0]),
            n_yps=1,
            results_dir=smoke_dir,
            lomax=min(config.lomax, 2),
            b2b_lomax=min(config.b2b_lomax, 2),
            b2f_lomax=min(config.b2f_lomax, 2),
            nmax_initial=min(config.nmax_initial, 3),
            max_n_limit=min(config.max_n_limit, 3),
            max_rho_pts=min(config.max_rho_pts, 50),
        )
    return config


def describe(config: TransferConfig) -> str:
    """Return a concise, log-friendly job description.

    Args:
        config (TransferConfig): Resolved transfer-job configuration.

    Returns:
        str: One-line job description.
    """
    return (
        f"state={''.join(map(str, config.state))} "
        f"observable={config.observable} channel={config.channel} "
        f"alpha={config.alpha:g} q={config.q:g} qc={config.qc:g} "
        f"n_yps={config.n_yps} n_inclinations={config.inclinations.size} "
        f"n_pericenters={1 if config.pericenters is None else config.pericenters.size} "
        f"probability_threshold={config.probability_threshold:g} "
        f"yp_min={config.yp_min:g} yp_max={config.yp_max:g} "
        f"output={output_path(config)}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one requested transfer-table calculation.

    Args:
        argv (Sequence[str] | None): Optional command-line argument sequence.

    Returns:
        int: Process exit status.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    print(describe(config), flush=True)
    if args.dry_run:
        return 0
    path = (
        compute_combined_transfer(config)
        if config.observable == "all"
        else compute_transfer(config)
    )
    print(f"Finished: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
