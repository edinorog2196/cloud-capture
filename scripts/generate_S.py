"""Generate versioned 211 and 322 capture-response tables.

The response follows the model used to create the historical ``S_q_*.npy``
tables in ``notebooks/dE_plot.ipynb``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
from tqdm import tqdm

if __package__:
    from .cross_section import find_sigma_capture_over_rg2, sigma_GW_over_rg2
    from .data_io import (
        OUTPUT_DIR,
        RESPONSE_COORDINATE_FORMULA,
        RESPONSE_COORDINATE_NAME,
        load_encounter_component,
        load_s_table,
        s_table_path,
        save_s_table,
        state_label,
        validate_encounter_pair,
    )
else:
    from cross_section import find_sigma_capture_over_rg2, sigma_GW_over_rg2
    from data_io import (
        OUTPUT_DIR,
        RESPONSE_COORDINATE_FORMULA,
        RESPONSE_COORDINATE_NAME,
        load_encounter_component,
        load_s_table,
        s_table_path,
        save_s_table,
        state_label,
        validate_encounter_pair,
    )


DEFAULT_STATES = ((2, 1, 1), (3, 2, 2))
DEFAULT_Q_VALUES = (0.001, 0.1, 0.5, 1.0, 2.0)
CAPTURE_AREA_METHOD = "focusing_interval_sum"


def capture_response_xi(
    velocity: np.ndarray,
    *,
    q: float,
    qc: float,
    alpha: float,
) -> np.ndarray:
    r"""Return the dimensionless response coordinate ``xi``.

    \xi=v^2/[2q q_{c,{\rm ref}}\alpha_{\rm ref}^2(1+q)].
    This archive coordinate is a finite-q rescaling inspired by
    arXiv:2305.15460v4, Eq. (3.13).

    Args:
        velocity (np.ndarray): Relative-velocity grid in units of the speed of light.
        q (float): Binary mass ratio ``M2/M1``.
        qc (float): Cloud-to-BH mass ratio.
        alpha (float): Gravitational fine-structure constant.

    Returns:
        np.ndarray: ``xi = v^2 / (2 q qc alpha^2 (1 + q))``.
    """
    return np.asarray(velocity, dtype=float) ** 2 / (
        2.0 * q * qc * alpha**2 * (1.0 + q)
    )


def build_capture_response(
    velocity: np.ndarray,
    sigma_capture: np.ndarray,
    sigma_gw: np.ndarray,
    *,
    q: float,
    qc_ref: float,
    alpha_ref: float,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return ``xi`` and ``S(xi)`` using the capture-scaling model.

    S(\xi)=(\sigma_{\rm capt}/\sigma_{\rm GW})/
    [q_{c,{\rm ref}}^{2/7}\alpha_{\rm ref}^{-10/7}(1+q)^{-1/7}],
    where \xi=v^2/[2q q_{c,{\rm ref}}\alpha_{\rm ref}^2(1+q)].
    The rescaling follows the cloud-dominated prescription of
    arXiv:2305.15460v4, Eq. (3.13), with the finite-q archive normalization.
    For an angular bundle, the input capture area per inclination is
    already averaged over stored pericenter angles.

    Args:
        velocity (np.ndarray): Relative-velocity grid in units of the speed of light.
        sigma_capture (np.ndarray): Cloud-modified capture cross sections for all inclinations.
        sigma_gw (np.ndarray): GW-only capture cross section on the velocity grid.
        q (float): Binary mass ratio ``M2/M1``.
        qc_ref (float): Reference cloud-to-BH mass ratio used to construct the response table.
        alpha_ref (float): Reference gravitational fine-structure constant of the response table.

    Returns:
        tuple[np.ndarray, np.ndarray]: Dimensionless response coordinate and scaled response matrix.
    """
    velocity = np.asarray(velocity, dtype=float)
    sigma_capture = np.asarray(sigma_capture, dtype=float)
    sigma_gw = np.asarray(sigma_gw, dtype=float)
    if velocity.ndim != 1 or sigma_gw.shape != velocity.shape:
        raise ValueError("velocity and sigma_gw must be matching 1D arrays")
    if sigma_capture.ndim != 2 or sigma_capture.shape[1] != velocity.size:
        raise ValueError("sigma_capture must have shape (n_inclinations, n_velocity)")
    if np.any(velocity <= 0.0) or np.any(sigma_gw <= 0.0):
        raise ValueError("velocity and sigma_gw must be strictly positive")
    if q <= 0.0 or qc_ref <= 0.0 or alpha_ref <= 0.0:
        raise ValueError("q, qc_ref, and alpha_ref must be strictly positive")

    xi = capture_response_xi(velocity, q=q, qc=qc_ref, alpha=alpha_ref)
    scale = (
        qc_ref ** (2.0 / 7.0)
        / alpha_ref ** (10.0 / 7.0)
        / (1.0 + q) ** (1.0 / 7.0)
    )
    response = (sigma_capture / sigma_gw[np.newaxis, :]) / scale
    return xi, response


def generate_s_table(
    state: Sequence[int],
    q: float,
    *,
    results_dir: str | Path = OUTPUT_DIR / "transfers",
    alpha_ref: float = 0.1,
    qc_ref: float = 0.01,
    velocity_min: float = 1e-8,
    velocity_max: float = 1e-1,
    num_velocity: int = 300,
    overwrite: bool = False,
) -> Path:
    r"""Generate one state- and mass-ratio-specific response table.

    S(\xi)=(\sigma_{\rm capt}/\sigma_{\rm GW})/
    [q_{c,{\rm ref}}^{2/7}\alpha_{\rm ref}^{-10/7}(1+q)^{-1/7}],
    where \xi=v^2/[2q q_{c,{\rm ref}}\alpha_{\rm ref}^2(1+q)].
    The rescaling follows the cloud-dominated prescription of
    arXiv:2305.15460v4, Eq. (3.13), with the finite-q archive normalization.
    The area includes all resolved capture bands. For angular input bundles,
    average the areas over stored pericenter angles at each inclination.

    Args:
        state (Sequence[int]): Hydrogenic cloud state ``(n, l, m)``.
        q (float): Binary mass ratio ``M2/M1``.
        results_dir (str | Path): Optional directory containing encounter tables.
        alpha_ref (float): Reference gravitational fine-structure constant of the response table.
        qc_ref (float): Reference cloud-to-BH mass ratio used to construct the response table.
        velocity_min (float): Minimum relative velocity used to generate the response table.
        velocity_max (float): Maximum relative velocity used to generate the response table.
        num_velocity (int): Number of velocity samples in the generated response table.
        overwrite (bool): Replace an existing response archive when true.

    Returns:
        Path: Path of the generated capture-response archive.
    """
    directory = Path(results_dir).resolve()
    output_path = s_table_path(directory, state, q)
    b2b = load_encounter_component(directory, state, "b2b", alpha_ref, q)
    b2f = load_encounter_component(directory, state, "b2f", alpha_ref, q)
    validate_encounter_pair(b2b, b2f, observable="energy")
    if b2b.state != tuple(int(value) for value in state):
        raise ValueError(f"encounter tables do not contain state {state_label(state)}")
    if not np.isclose(b2b.q, q, rtol=0.0, atol=1e-14):
        raise ValueError("encounter-table q does not match requested q")
    if not np.isclose(b2b.alpha, alpha_ref, rtol=0.0, atol=1e-14):
        raise ValueError("encounter-table alpha does not match alpha_ref")
    if not np.isclose(b2b.qc, qc_ref, rtol=0.0, atol=1e-14):
        raise ValueError("encounter-table qc does not match qc_ref")

    pericenter_averaging = (
        "equal_weight_stored_angles" if b2b.pericenters is not None else "single_stored_angle"
    )
    if output_path.exists() and not overwrite:
        existing = load_s_table(output_path)
        requested_state = tuple(int(value) for value in state)
        if existing.state != requested_state:
            raise ValueError(
                f"{output_path} contains state {existing.state}, expected {requested_state}"
            )
        if not np.isclose(existing.q, q, rtol=0.0, atol=1e-14):
            raise ValueError(f"{output_path} contains q={existing.q:g}, expected {q:g}")
        if not np.isclose(existing.alpha_ref, alpha_ref, rtol=0.0, atol=1e-14):
            raise ValueError(
                f"{output_path} contains alpha_ref={existing.alpha_ref:g}, "
                f"expected {alpha_ref:g}; use --overwrite to regenerate it"
            )
        if not np.isclose(existing.qc_ref, qc_ref, rtol=0.0, atol=1e-14):
            raise ValueError(
                f"{output_path} contains qc_ref={existing.qc_ref:g}, "
                f"expected {qc_ref:g}; use --overwrite to regenerate it"
            )
        if not np.array_equal(existing.inclinations, b2b.inclinations):
            raise ValueError(
                f"{output_path} uses a stale inclination grid; "
                "use --overwrite to regenerate it"
            )
        if (
            existing.metadata.get("response_coordinate") != RESPONSE_COORDINATE_NAME
            or existing.metadata.get("xi_formula") != RESPONSE_COORDINATE_FORMULA
        ):
            raise ValueError(
                f"{output_path} uses a stale response-coordinate normalization; "
                "use --overwrite to regenerate it"
            )
        if (
            existing.metadata.get("capture_area_method") != CAPTURE_AREA_METHOD
            or existing.metadata.get("pericenter_averaging") != pericenter_averaging
        ):
            raise ValueError(
                f"{output_path} uses a stale capture-area prescription; "
                "use --overwrite to regenerate it"
            )
        print(f"Exists, skipping: {output_path}")
        return output_path

    velocity = np.logspace(
        np.log10(velocity_min), np.log10(velocity_max), num_velocity
    )
    sigma_capture = np.zeros((b2b.inclinations.size, velocity.size))
    sigma_gw = np.zeros(velocity.size)
    description = f"S_{state_label(state)}, q={q:g}"
    for index, speed in enumerate(tqdm(velocity, desc=description)):
        sigmas = find_sigma_capture_over_rg2(
            q,
            alpha_ref,
            speed,
            results_dir_name=str(directory),
            cloud_state=tuple(int(value) for value in state),
        )
        if len(sigmas) != b2b.inclinations.size:
            raise ValueError(
                f"cross-section calculation returned {len(sigmas)} inclinations; "
                f"expected {b2b.inclinations.size}"
            )
        sigma_capture[:, index] = sigmas
        sigma_gw[index] = sigma_GW_over_rg2(alpha_ref, q, speed)

    xi, response = build_capture_response(
        velocity,
        sigma_capture,
        sigma_gw,
        q=q,
        qc_ref=qc_ref,
        alpha_ref=alpha_ref,
    )
    save_s_table(
        output_path,
        state=state,
        q=q,
        alpha_ref=alpha_ref,
        qc_ref=qc_ref,
        inclinations=b2b.inclinations,
        velocity=velocity,
        chi=xi,
        response=response,
        sigma_capture=sigma_capture,
        sigma_gw=sigma_gw,
        metadata={
            "generator": "generate_S.py",
            "model": "capture_xi_scaling",
            "response_coordinate": RESPONSE_COORDINATE_NAME,
            "archive_coordinate_key": "chi",
            "xi_formula": RESPONSE_COORDINATE_FORMULA,
            "response_formula": "(sigma_capture/sigma_gw)/scale_ref",
            "capture_area_method": CAPTURE_AREA_METHOD,
            "pericenter_averaging": pericenter_averaging,
        },
    )
    print(f"Saved: {output_path}")
    return output_path


def _parse_state(text: str) -> tuple[int, int, int]:
    """Parse a command-line cloud-state label such as ``211`` or ``2,1,1``.

    Args:
        text (str): Compact or comma-separated state label.

    Returns:
        tuple[int, int, int]: Parsed ``(n, l, m)`` state.
    """
    compact = text.replace(",", "").replace(" ", "")
    if len(compact) != 3 or not compact.isdigit():
        raise argparse.ArgumentTypeError("state must look like 211 or 3,2,2")
    return tuple(int(value) for value in compact)


def main() -> None:
    """Generate response tables from command-line arguments.

    Returns:
        None: Requested tables are written to the selected results directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=OUTPUT_DIR / "transfers")
    parser.add_argument("--states", nargs="+", type=_parse_state, default=DEFAULT_STATES)
    parser.add_argument("--q", nargs="+", type=float, default=DEFAULT_Q_VALUES)
    parser.add_argument("--alpha-ref", type=float, default=0.1)
    parser.add_argument("--qc-ref", type=float, default=0.01)
    parser.add_argument("--velocity-min", type=float, default=1e-8)
    parser.add_argument("--velocity-max", type=float, default=1e-1)
    parser.add_argument("--num-velocity", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for state in args.states:
        for q in args.q:
            generate_s_table(
                state,
                q,
                results_dir=args.results_dir,
                alpha_ref=args.alpha_ref,
                qc_ref=args.qc_ref,
                velocity_min=args.velocity_min,
                velocity_max=args.velocity_max,
                num_velocity=args.num_velocity,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
