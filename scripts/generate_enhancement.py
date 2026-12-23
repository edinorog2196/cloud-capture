"""Generate cloud-energy and transition-probability kernels in pericenter space."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

if __package__:
    from .encounter_analysis import read_and_interpolate_cloud, read_and_interpolate_probability
    from .data_io import (
        OUTPUT_DIR,
        encounter_bundle_path,
        encounter_table_path,
        file_sha256,
        load_encounter_component,
        enhancement_table_path,
        load_enhancement_table,
        save_enhancement_table,
        validate_encounter_pair,
    )
else:
    from encounter_analysis import read_and_interpolate_cloud, read_and_interpolate_probability
    from data_io import (
        OUTPUT_DIR,
        encounter_bundle_path,
        encounter_table_path,
        file_sha256,
        load_encounter_component,
        enhancement_table_path,
        load_enhancement_table,
        save_enhancement_table,
        validate_encounter_pair,
    )


N_GW = 85.0 * np.pi / (12.0 * np.sqrt(2.0))
DEFAULT_STATES = ((2, 1, 1), (3, 2, 2))
DEFAULT_Q_VALUES = (0.001, 0.01, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
DEFAULT_ALPHA_REFS = {(2, 1, 1): 0.05, (3, 2, 2): 0.1}
TRUSTED_YP_WINDOWS = {(2, 1, 1): (0.1, 30.0), (3, 2, 2): (0.1, 50.0)}
ASYMPTOTIC_YP_BOUNDS = (1e-3, 1e4)
KERNEL_FORMULA = "K=((dE_b2b+dE_b2f)/M1)/(qc_ref*q^2*alpha_ref^2)"
PROBABILITY_KERNEL_FORMULA = "P_kernel=(P_b2b+P_b2f)/q_ref^2"
ENERGY_SIGN_CONVENTION = (
    "signed dE/M1; orbital energy loss is negative; no sign flip"
)


def cloud_energy_kernel(
    cloud_energy: np.ndarray,
    *,
    q: float,
    alpha_ref: float,
    qc_ref: float,
) -> np.ndarray:
    r"""Return signed ``K`` from ``dE_cloud/M1`` at reference parameters.

    K(y_p)=[(\delta E_{\rm b}+\delta E_{\rm u})/M_1]/
    (q_{c,{\rm ref}}q^2\alpha_{\rm ref}^2)=-\mathcal E(y_p).
    Here the signed convention follows Eq. (S31) of arXiv:2609.12052v1.

    Args:
        cloud_energy (np.ndarray): Dimensionless cloud energy transfer.
        q (float): Reference binary mass ratio.
        alpha_ref (float): Reference gravitational coupling.
        qc_ref (float): Reference cloud mass fraction.

    Returns:
        np.ndarray: Signed dimensionless energy kernel.
    """
    if q <= 0.0 or alpha_ref <= 0.0 or qc_ref <= 0.0:
        raise ValueError("q, alpha_ref, and qc_ref must be strictly positive")
    return np.asarray(cloud_energy, dtype=float) / (
        qc_ref * q**2 * alpha_ref**2
    )


def transition_probability_kernel(
    total_probability: np.ndarray,
    *,
    q: float,
) -> np.ndarray:
    r"""Return the leading-order normalized total transition probability.

    P_{\rm kernel}=\max(P_{\rm b2b}+P_{\rm b2f},0)/q^2.
    The component sum is Eq. (S24) of arXiv:2609.12052v1.
    The normalization removes the explicit leading q^2 factor of Eq. (S20).
    """
    if q <= 0.0:
        raise ValueError("q must be strictly positive")
    probabilities = np.asarray(total_probability, dtype=float)
    if np.any(~np.isfinite(probabilities)) or np.any(probabilities < -1.0e-12):
        raise ValueError("total transition probability must be finite and non-negative")
    return np.maximum(probabilities, 0.0) / q**2


def reference_wmax_sq_enhancement(
    yp: np.ndarray,
    K: np.ndarray,
    *,
    q: float,
    alpha_ref: float,
    qc_ref: float,
) -> np.ndarray:
    r"""Return the fixed-pericenter squared-cutoff enhancement.

    Let N_{\rm GW}=85\pi/(12\sqrt2). The squared-cutoff factor is
    E_w(y_p)=\max\{1,1-q_{c,{\rm ref}}\alpha_{\rm ref}^{-5}
    y_p^{7/2}K(y_p)/[N_{\rm GW}\sqrt{1+q}]\}.
    The additive term follows by combining cloud and GW losses as
    in arXiv:2609.12052v1, Eq. (S36). The code floors the enhancement
    at the GW-only value, and Eq. (S37) gives the cloud-only ratio.

    The archived quantity is
    ``wmax_sq_enhancement=wmax_cloud**2/wmax_GW**2``.  It is a fixed-pericenter velocity factor.

    Args:
        yp (np.ndarray): Pericenter grid ``rp/rB``.
        K (np.ndarray): Signed cloud-energy kernel.
        q (float): Reference binary mass ratio.
        alpha_ref (float): Reference gravitational coupling.
        qc_ref (float): Reference cloud mass fraction.

    Returns:
        np.ndarray: Reference squared-cutoff enhancement.
    """
    yp = np.asarray(yp, dtype=float)
    K = np.asarray(K, dtype=float)
    enhancement_raw = 1.0 - (
        qc_ref
        / (N_GW * np.sqrt(1.0 + q))
        * alpha_ref**-5
        * yp[np.newaxis, :] ** 3.5
        * K
    )
    return np.maximum(1.0, enhancement_raw)


def pericenter_cross_section_enhancement_curve(
    yp_cloud: np.ndarray,
    wmax_sq_enhancement: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Construct the fixed-velocity pericenter enhancement parametrically.

    At fixed critical speed, y_{p,{\rm GW}}=y_{p,c}E_w^{-2/7}
    and \sigma_c/\sigma_{\rm GW}\simeq y_{p,c}/y_{p,{\rm GW}}=E_w^{2/7}
    for a single disk boundary. This follows from the focusing limit of
    arXiv:2609.12052v1, Eq. (2), and the parabolic GW energy loss in
    arXiv:1711.09989, Eq. (19).

    At a cloud capture boundary labelled by ``yp_cloud``, let
    ``E_w=wmax_cloud**2/wmax_GW**2``.  Since the GW cutoff obeys
    ``wmax_GW**2 proportional to yp**(-7/2)``, the GW pericenter at the same
    velocity and the focusing-limit cross-section ratio are

    ``yp_GW = yp_cloud * E_w**(-2/7)`` and
    ``rpmax_cloud/rpmax_GW = E_w**(2/7)``.

    The returned curve is parameterized by ``yp_cloud``.  No numerical
    inversion or branch selection is performed; consequently ``yp_GW`` may
    be non-monotonic when the cloud capture boundary is multivalued.

    Args:
        yp_cloud (np.ndarray): Cloud-boundary pericenter coordinate.
        wmax_sq_enhancement (np.ndarray): Squared-cutoff enhancement on that
            boundary.  The final axis must match ``yp_cloud``.

    Returns:
        tuple[np.ndarray, np.ndarray]: Parametric ``yp_GW`` coordinate and
        ``rpmax_cloud/rpmax_GW`` enhancement.
    """
    yp_cloud = np.asarray(yp_cloud, dtype=float)
    enhancement = np.asarray(wmax_sq_enhancement, dtype=float)
    if yp_cloud.ndim != 1 or np.any(~np.isfinite(yp_cloud)) or np.any(yp_cloud <= 0):
        raise ValueError("yp_cloud must be a finite, positive one-dimensional grid")
    if enhancement.shape[-1:] != yp_cloud.shape:
        raise ValueError("the final enhancement axis must match yp_cloud")
    if np.any(~np.isfinite(enhancement)) or np.any(enhancement <= 0):
        raise ValueError("wmax_sq_enhancement must be finite and positive")
    rp_ratio = enhancement ** (2.0 / 7.0)
    return yp_cloud * rp_ratio**-1, rp_ratio


def _kernel_grid(trusted_yp_bounds, num_yp, sentinel_fraction=1e-6,
                 asymptotic_yp_bounds=ASYMPTOTIC_YP_BOUNDS):
    """Return the trusted logarithmic grid and both pairs of zero-kernel endpoints."""
    yp_min, yp_max = trusted_yp_bounds
    if num_yp < 2:
        raise ValueError("num_yp must be at least 2")
    if not 0.0 < sentinel_fraction < 1.0:
        raise ValueError("sentinel_fraction must lie in (0, 1)")
    asymptotic_min, asymptotic_max = asymptotic_yp_bounds
    near_min = yp_min * (1.0 - sentinel_fraction)
    near_max = yp_max * (1.0 + sentinel_fraction)
    if not 0.0 < asymptotic_min < near_min or asymptotic_max <= near_max:
        raise ValueError(
            "asymptotic_yp_bounds must extend beyond both trusted-window sentinels"
        )
    trusted_yp = np.geomspace(yp_min, yp_max, num_yp)
    return np.concatenate(
        ([asymptotic_min, near_min], trusted_yp, [near_max, asymptotic_max])
    )


def tabulate_kernel(
    interpolators: Sequence[Callable[[np.ndarray], np.ndarray]],
    *,
    q: float,
    alpha_ref: float,
    qc_ref: float,
    trusted_yp_bounds: tuple[float, float],
    num_yp: int,
    valid_yp_bounds: np.ndarray | None = None,
    sentinel_fraction: float = 1e-6,
    asymptotic_yp_bounds: tuple[float, float] = ASYMPTOTIC_YP_BOUNDS,
    kernel_kind: str = "energy",
) -> tuple[np.ndarray, np.ndarray]:
    r"""Sample the trusted window and add exact zero-kernel plateaus.

    For each orientation a, return K_a(y_p) or P_{{\rm kernel},a}(y_p)
    at the sample nodes inside its trusted interval, and zero elsewhere.
    K and P_{\rm kernel} follow Eqs. (S31) and (S24), respectively, of
    arXiv:2609.12052v1 with the archive normalization.

    Args:
        interpolators (Sequence[Callable]): Cloud-energy interpolators.
        q (float): Reference binary mass ratio.
        alpha_ref (float): Reference gravitational coupling.
        qc_ref (float): Reference cloud mass fraction.
        trusted_yp_bounds (tuple[float, float]): Trusted pericenter window.
        num_yp (int): Number of samples inside the trusted window.
        valid_yp_bounds (np.ndarray | None): Optional per-orientation
            ``(minimum, maximum)`` range supported by perturbatively valid
            encounter samples. The kernel is zero outside this range.
        sentinel_fraction (float): Relative sentinel offset from each bound.
        asymptotic_yp_bounds (tuple[float, float]): Extended table bounds on
            which the response is fixed to ``K=0`` and the enhancement is one.
        kernel_kind (str): ``"energy"`` for ``K`` or ``"probability"`` for
            ``P_kernel``.

    Returns:
        tuple[np.ndarray, np.ndarray]: Pericenter grid and signed kernel rows.
    """
    yp_min, yp_max = trusted_yp_bounds
    if kernel_kind not in {"energy", "probability"}:
        raise ValueError("kernel_kind must be 'energy' or 'probability'")
    yp = _kernel_grid(trusted_yp_bounds, num_yp, sentinel_fraction, asymptotic_yp_bounds)
    trusted_yp = yp[2:-2]
    angular_grid = bool(interpolators) and isinstance(
        interpolators[0], (list, tuple)
    )
    orientation_shape = (
        (len(interpolators), len(interpolators[0]))
        if angular_grid
        else (len(interpolators),)
    )
    if valid_yp_bounds is None:
        bounds = np.empty((*orientation_shape, 2), dtype=float)
        bounds[..., 0] = yp_min
        bounds[..., 1] = yp_max
    else:
        bounds = np.asarray(valid_yp_bounds, dtype=float)
        if bounds.shape != (*orientation_shape, 2):
            raise ValueError(
                f"valid_yp_bounds has shape {bounds.shape}; expected "
                f"{(*orientation_shape, 2)}"
            )
        if (
            np.any(~np.isfinite(bounds))
            or np.any(bounds[..., 0] <= 0.0)
            or np.any(bounds[..., 0] >= bounds[..., 1])
        ):
            raise ValueError("valid_yp_bounds must contain finite positive ranges")

    def tabulate(interpolation, orientation_bounds):
        r"""Evaluate one orientation on the trusted grid.

        For each orientation a, return K_a(y_p) or P_{{\rm kernel},a}(y_p)
        at the sample nodes inside its trusted interval, and zero elsewhere.
        K and P_{\rm kernel} follow Eqs. (S31) and (S24), respectively, of
        arXiv:2609.12052v1 with the archive normalization.
        """
        valid = (
            (trusted_yp >= orientation_bounds[0])
            & (trusted_yp <= orientation_bounds[1])
        )
        values = np.zeros(trusted_yp.size, dtype=float)
        if np.any(valid):
            sampled = interpolation(trusted_yp[valid])
            if kernel_kind == "energy":
                values[valid] = cloud_energy_kernel(
                    sampled,
                    q=q,
                    alpha_ref=alpha_ref,
                    qc_ref=qc_ref,
                )
            else:
                values[valid] = transition_probability_kernel(sampled, q=q)
        return values

    if angular_grid:
        n_pericenters = len(interpolators[0])
        if any(len(row) != n_pericenters for row in interpolators):
            raise ValueError("pericenter interpolator rows must be rectangular")
        K = np.zeros(
            (len(interpolators), n_pericenters, yp.size), dtype=float
        )
        for i_inclination, row in enumerate(interpolators):
            for i_pericenter, interpolation in enumerate(row):
                K[i_inclination, i_pericenter, 2:-2] = tabulate(
                    interpolation,
                    bounds[i_inclination, i_pericenter],
                )
    else:
        K = np.zeros((len(interpolators), yp.size), dtype=float)
        for index, interpolation in enumerate(interpolators):
            K[index, 2:-2] = tabulate(interpolation, bounds[index])
    return yp, K


def perturbative_valid_yp_bounds(
    b2b,
    b2f,
    trusted_yp_bounds: tuple[float, float],
) -> np.ndarray:
    r"""Return each orientation's finite, perturbatively valid yp interval.

    For each orientation take [\min A,\max A], where
    A=\{y_p\in[y_{\rm lo},y_{\rm hi}]:\delta E_{\rm b},\delta E_{\rm u}
    \text{ are both finite}\}. This selects supported energy samples
    for Eq. (S31) of arXiv:2609.12052v1.
    """
    if b2b.values.shape != b2f.values.shape:
        raise ValueError("b2b and b2f energy arrays must have identical shapes")
    window = (
        (b2b.yp >= trusted_yp_bounds[0])
        & (b2b.yp <= trusted_yp_bounds[1])
    )
    finite = np.isfinite(b2b.values) & np.isfinite(b2f.values)
    bounds = np.empty((*b2b.values.shape[:-1], 2), dtype=float)
    for index in np.ndindex(b2b.values.shape[:-1]):
        selected = b2b.yp[window & finite[index]]
        if selected.size < 2:
            raise ValueError(
                "fewer than two perturbatively valid energy samples for "
                f"orientation index {index} inside {trusted_yp_bounds}"
            )
        bounds[index] = (np.min(selected), np.max(selected))
    return bounds


def generate_enhancement_table(
    state: Sequence[int],
    q: float,
    *,
    results_dir: str | Path = OUTPUT_DIR / "transfers",
    alpha_ref: float | None = None,
    num_yp: int = 400,
    overwrite: bool = False,
    save_reference_enhancement: bool = True,
    probability_threshold: float = 0.1,
    mask_high_probability: bool = False,
) -> Path:
    r"""Generate one state- and mass-ratio-specific enhancement table.

    K(y_p)=[(\delta E_{\rm b}+\delta E_{\rm u})/M_1]/
    (q_{c,{\rm ref}}q^2\alpha_{\rm ref}^2)=-\mathcal E(y_p).
    Here the signed convention follows Eq. (S31) of arXiv:2609.12052v1.

    P_{\rm kernel}=\max(P_{\rm b2b}+P_{\rm b2f},0)/q^2.
    The component sum is Eq. (S24) of arXiv:2609.12052v1.
    The normalization removes the explicit leading q^2 factor of Eq. (S20).

    Let N_{\rm GW}=85\pi/(12\sqrt2). The squared-cutoff factor is
    E_w(y_p)=\max\{1,1-q_{c,{\rm ref}}\alpha_{\rm ref}^{-5}
    y_p^{7/2}K(y_p)/[N_{\rm GW}\sqrt{1+q}]\}.
    The additive term follows by combining cloud and GW losses as
    in arXiv:2609.12052v1, Eq. (S36). The code floors the enhancement
    at the GW-only value, and Eq. (S37) gives the cloud-only ratio.

    Args:
        state (Sequence[int]): Initial hydrogenic cloud state.
        q (float): Binary mass ratio ``M2/M1``.
        results_dir (str | Path): Encounter-table and output directory.
        alpha_ref (float | None): State reference coupling or default.
        num_yp (int): Number of trusted-window samples.
        overwrite (bool): Replace an existing compatible archive.
        save_reference_enhancement (bool): Store the squared-cutoff enhancement.
        probability_threshold (float): Reference ``P_total`` threshold stored
            with the probability kernel.
        mask_high_probability (bool): Permanently zero the energy kernel above
            the reference probability threshold. Leave false when the same
            archive will be compared with and without the runtime cut.

    Returns:
        Path: Generated enhancement-table path.
    """
    state_tuple = tuple(int(value) for value in state)
    try:
        trusted_bounds = TRUSTED_YP_WINDOWS[state_tuple]
        default_alpha = DEFAULT_ALPHA_REFS[state_tuple]
    except KeyError as exc:
        raise ValueError(f"unsupported cloud state {state_tuple}") from exc
    alpha_ref = default_alpha if alpha_ref is None else float(alpha_ref)
    if not 0.0 < probability_threshold <= 1.0:
        raise ValueError("probability_threshold must lie in (0, 1]")
    directory = Path(results_dir).resolve()
    output_path = enhancement_table_path(directory, state_tuple, q)

    b2b = load_encounter_component(
        directory, state_tuple, "b2b", alpha_ref, q
    )
    b2f = load_encounter_component(
        directory, state_tuple, "b2f", alpha_ref, q
    )
    validate_encounter_pair(b2b, b2f, observable="energy")
    probability_b2b = load_encounter_component(
        directory,
        state_tuple,
        "b2b",
        alpha_ref,
        q,
        observable="transition_probability",
    )
    probability_b2f = load_encounter_component(
        directory,
        state_tuple,
        "b2f",
        alpha_ref,
        q,
        observable="transition_probability",
    )
    validate_encounter_pair(
        probability_b2b,
        probability_b2f,
        observable="transition_probability",
    )
    if b2b.state != state_tuple or not np.isclose(b2b.q, q, rtol=0.0, atol=1e-14):
        raise ValueError("encounter-table state or q does not match the request")
    if not np.isclose(b2b.alpha, alpha_ref, rtol=0.0, atol=1e-14):
        raise ValueError("encounter-table alpha does not match alpha_ref")
    if b2f.metadata.get("continuum_version") != probability_b2f.metadata.get("continuum_version"):
        raise ValueError("Continuum energy and probability use different Coulomb wave versions")
    bundle_path = encounter_bundle_path(directory, state_tuple, alpha_ref, q)
    if bundle_path.is_file():
        sources = [bundle_path]
    else:
        sources = [
            encounter_table_path(directory, state_tuple, channel, alpha_ref, q, observable=observable)
            for channel in ("b2b", "b2f")
            for observable in ("energy", "transition_probability")
        ]
    source_hashes = {path.name: file_sha256(path) for path in sources}

    if output_path.exists() and not overwrite:
        existing = load_enhancement_table(output_path)
        compatible = (
            existing.state == state_tuple
            and np.array_equal(existing.yp, _kernel_grid(trusted_bounds, num_yp))
            and (existing.wmax_sq_enhancement is not None) == save_reference_enhancement
            and existing.metadata.get("probability_threshold_ref") == probability_threshold
            and np.isclose(existing.q, q, rtol=0.0, atol=1e-14)
            and np.isclose(existing.alpha_ref, alpha_ref, rtol=0.0, atol=1e-14)
            and np.isclose(existing.qc_ref, b2b.qc, rtol=0.0, atol=1e-14)
            and np.array_equal(existing.inclinations, b2b.inclinations)
            and (
                (existing.pericenters is None and b2b.pericenters is None)
                or (
                    existing.pericenters is not None
                    and b2b.pericenters is not None
                    and np.array_equal(existing.pericenters, b2b.pericenters)
                    and np.array_equal(
                        existing.pericenter_evaluated_mask,
                        b2b.pericenter_evaluated_mask,
                    )
                )
            )
            and np.allclose(
                [existing.trusted_yp_min, existing.trusted_yp_max],
                trusted_bounds,
                rtol=0.0,
                atol=1e-14,
            )
            and existing.metadata.get("continuum_version") == b2f.metadata.get("continuum_version")
            and existing.metadata.get("encounter_sha256") == source_hashes
            and existing.metadata.get("bound_source_sha256") == b2b.metadata.get("bound_source_sha256")
            and existing.metadata.get("kernel_formula") == KERNEL_FORMULA
            and existing.P_kernel is not None
            and existing.metadata.get("probability_kernel_formula")
            == PROBABILITY_KERNEL_FORMULA
            and bool(existing.metadata.get("high_probability_mask_baked_in", False))
            == bool(mask_high_probability)
            and existing.metadata.get("energy_sign_convention")
            == ENERGY_SIGN_CONVENTION
            and existing.metadata.get("outside_orientation_valid_window")
            == "K=0; raw encounter data remain NaN/masked"
        )
        if not compatible:
            raise ValueError(f"{output_path} is incompatible; use --overwrite")
        print(f"Exists, skipping: {output_path}")
        return output_path

    valid_yp_bounds = perturbative_valid_yp_bounds(
        b2b, b2f, trusted_bounds
    )
    interpolators = read_and_interpolate_cloud(
        q,
        alpha_ref,
        cloud_state=state_tuple,
        yp_window=trusted_bounds,
        results_dir_name=str(directory),
    )
    yp, K = tabulate_kernel(
        interpolators,
        q=q,
        alpha_ref=alpha_ref,
        qc_ref=b2b.qc,
        trusted_yp_bounds=trusted_bounds,
        num_yp=num_yp,
        valid_yp_bounds=valid_yp_bounds,
    )
    probability_interpolators = read_and_interpolate_probability(
        q,
        alpha_ref,
        cloud_state=state_tuple,
        yp_window=trusted_bounds,
        results_dir_name=str(directory),
    )
    probability_yp, P_kernel = tabulate_kernel(
        probability_interpolators,
        q=q,
        alpha_ref=alpha_ref,
        qc_ref=b2b.qc,
        trusted_yp_bounds=trusted_bounds,
        num_yp=num_yp,
        valid_yp_bounds=valid_yp_bounds,
        kernel_kind="probability",
    )
    if not np.array_equal(probability_yp, yp):
        raise RuntimeError("energy and probability kernel grids differ")
    if mask_high_probability:
        K = np.where(q**2 * P_kernel <= probability_threshold, K, 0.0)
    wmax_sq_enhancement = None
    if save_reference_enhancement:
        wmax_sq_enhancement = reference_wmax_sq_enhancement(
            yp, K, q=q, alpha_ref=alpha_ref, qc_ref=b2b.qc
        )
    save_enhancement_table(
        output_path,
        state=state_tuple,
        q=q,
        alpha_ref=alpha_ref,
        qc_ref=b2b.qc,
        inclinations=b2b.inclinations,
        pericenters=b2b.pericenters,
        pericenter_evaluated_mask=b2b.pericenter_evaluated_mask,
        yp=yp,
        K=K,
        P_kernel=P_kernel,
        wmax_sq_enhancement=wmax_sq_enhancement,
        trusted_yp_bounds=trusted_bounds,
        metadata={
            "generator": "generate_enhancement.py",
            "continuum_version": b2f.metadata.get("continuum_version"),
            "encounter_sha256": source_hashes,
            "bound_source_sha256": b2b.metadata.get("bound_source_sha256"),
            "kernel_formula": KERNEL_FORMULA,
            "probability_kernel_formula": PROBABILITY_KERNEL_FORMULA,
            "probability_threshold_ref": float(probability_threshold),
            "high_probability_mask_baked_in": bool(mask_high_probability),
            "energy_sign_convention": ENERGY_SIGN_CONVENTION,
            "perturbative_valid_yp_bounds": valid_yp_bounds.tolist(),
            "outside_orientation_valid_window": (
                "K=0; raw encounter data remain NaN/masked"
            ),
            "runtime_yp_formula": "yp=alpha^2*(1+q)*rho_p_total_mass",
            "reference_quantity": (
                "wmax_sq_enhancement=wmaxcloud^2/wmaxGW^2"
            ),
            "runtime_enhancement_formula": (
                "wmax_sq_enhancement=max(1,1-qc/(nGW*sqrt(1+q))"
                "*alpha^-5*yp^(7/2)*K)"
            ),
            "runtime_wmax_formula": (
                "wmaxcloud=wmaxGW*sqrt(wmax_sq_enhancement)"
            ),
            "outside_trusted_window": "K=0 (wmax_sq_enhancement=1)",
            "tabulated_yp_bounds": [float(yp[0]), float(yp[-1])],
            "nGW": float(N_GW),
        },
    )
    print(f"Saved: {output_path}")
    return output_path


def _parse_state(text: str) -> tuple[int, int, int]:
    """Parse a compact or comma-separated cloud state.

    Args:
        text (str): State label such as ``211`` or ``2,1,1``.

    Returns:
        tuple[int, int, int]: Parsed hydrogenic state.
    """
    compact = text.replace(",", "").replace(" ", "")
    if len(compact) != 3 or not compact.isdigit():
        raise argparse.ArgumentTypeError("state must look like 211 or 3,2,2")
    return tuple(int(value) for value in compact)


def main() -> None:
    """Generate enhancement tables selected by command-line arguments.

    Returns:
        None: Requested tables are written to disk.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=OUTPUT_DIR / "transfers")
    parser.add_argument("--states", nargs="+", type=_parse_state, default=DEFAULT_STATES)
    parser.add_argument("--q", nargs="+", type=float, default=DEFAULT_Q_VALUES)
    parser.add_argument(
        "--alpha-ref-211",
        type=float,
        default=DEFAULT_ALPHA_REFS[(2, 1, 1)],
    )
    parser.add_argument(
        "--alpha-ref-322",
        type=float,
        default=DEFAULT_ALPHA_REFS[(3, 2, 2)],
    )
    parser.add_argument("--num-yp", type=int, default=400)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-reference-enhancement", action="store_true")
    parser.add_argument("--probability-threshold", type=float, default=0.1)
    parser.add_argument(
        "--mask-high-probability",
        action="store_true",
        help=(
            "Permanently zero K where P_total exceeds the threshold. Do not "
            "use this when rates will be compared with and without the cut."
        ),
    )
    args = parser.parse_args()
    alpha_refs = {
        (2, 1, 1): args.alpha_ref_211,
        (3, 2, 2): args.alpha_ref_322,
    }
    for state in args.states:
        for q in args.q:
            generate_enhancement_table(
                state,
                q,
                results_dir=args.results_dir,
                alpha_ref=alpha_refs.get(state),
                num_yp=args.num_yp,
                overwrite=args.overwrite,
                save_reference_enhancement=not args.no_reference_enhancement,
                probability_threshold=args.probability_threshold,
                mask_high_probability=args.mask_high_probability,
            )


if __name__ == "__main__":
    main()
