"""Cached readers for ODE-evolved cloud mass tables.

This module turns the notebook table ``qc_table_alpha_f_chi.npz`` into a
Numba-friendly interpolation payload.  The notebook can keep using SciPy's
``RegularGridInterpolator`` for diagnostics, but the Monte-Carlo kernels in
``fast_rates.py`` need raw arrays plus small ``@njit`` interpolation routines.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from functools import lru_cache
from pathlib import Path
if __package__:
    from .cloud_sampling import ONSET_Q, PHASE_HEADER_WIDTH, SAMPLING, physical_payload, growth_branch, legacy_secondary_growth
    from .core import mu_f
    from .data_io import PROJECT_ROOT, INPUT_DIR, OUTPUT_DIR, FIGURES_DIR, CLOUD_INPUT_DIR
else:
    from cloud_sampling import ONSET_Q, PHASE_HEADER_WIDTH, SAMPLING, physical_payload, growth_branch, legacy_secondary_growth
    from core import mu_f
    from data_io import PROJECT_ROOT, INPUT_DIR, OUTPUT_DIR, FIGURES_DIR, CLOUD_INPUT_DIR

import warnings

import numpy as np
from numba import njit


# Same conversion used in the self-interactions notebook:
# tau = mu[eV] * 1e-9 * year[GeV^-1] * t[yr].
YR_GEV_INV = 4.79428e31


def _chi_saturated_py(alpha: float, m: int) -> float:
    r"""Evaluate the leading-hydrogenic saturation spin for $m=1$ or $2$.

    $\chi_{\rm sat}=4(\alpha/m)/[1+4(\alpha/m)^2]$ follows from
    $m\chi=2\alpha(1+\sqrt{1-\chi^2})$ using $\omega\simeq\mu$
    on the branch $0\le\alpha/m\le1/2$. This is the zero of the
    superradiant rate of Khalaf et al. (arXiv:2609.12052), Eq. (S3).
    """

    return alpha / m / (alpha**2 / m**2 + 0.25)


@njit(fastmath=True)
def _chi_saturated_numba(alpha: float, m: int) -> float:
    r"""Evaluate the leading-hydrogenic saturation spin for $m=1$ or $2$.

    $\chi_{\rm sat}=4(\alpha/m)/[1+4(\alpha/m)^2]$ follows from
    $m\chi=2\alpha(1+\sqrt{1-\chi^2})$ using $\omega\simeq\mu$
    on the branch $0\le\alpha/m\le1/2$. This is the zero of the
    superradiant rate of Khalaf et al. (arXiv:2609.12052), Eq. (S3).
    """

    return alpha / m / (alpha**2 / m**2 + 0.25)


@dataclass(frozen=True)
class CloudQCTable:
    r"""Legacy interpolation payload for $q_{c,s}^{\rm legacy}=\alpha_i\varepsilon_s$.

    The cloud knots use $\ln(\mu t)+\Delta_m$, with $\Delta_m$ from the
    leading rate in Khalaf et al. (arXiv:2609.12052), Eq. (S3).
    The cloud fraction uses the fixed-mass approximation to Eq. (S5).
    The black-hole state variables are stored on the unwarped $\ln(\mu t)$ grid.
    """

    log_alpha_axis: np.ndarray
    log_f_axis: np.ndarray
    chi_axis: np.ndarray
    time_axis_211: np.ndarray
    log_qc_grid_211: np.ndarray
    time_axis_322: np.ndarray
    log_qc_grid_322: np.ndarray
    log_tau_axis: np.ndarray
    alpha_grid: np.ndarray
    chi_grid: np.ndarray
    qc_floor: float
    failed_rows_filled: int
    source_path: Path

    def as_numba_tuple(self):
        r"""Return raw interpolation arrays for the compiled legacy reader.

        These store $q_{c,s}^{\rm legacy}=\alpha_i\varepsilon_s$ in log
        space and $(\alpha,\chi)$ on the unwarped grid. The cloud fraction
        uses the fixed-mass limit of Khalaf et al. (arXiv:2609.12052), Eq. (S5).
        """

        return (
            self.log_alpha_axis,
            self.log_f_axis,
            self.chi_axis,
            self.time_axis_211,
            self.log_qc_grid_211,
            self.time_axis_322,
            self.log_qc_grid_322,
            float(self.qc_floor),
            self.log_tau_axis,
            self.alpha_grid,
            self.chi_grid,
        )


def default_cloud_qc_table_path() -> Path:
    """Return the package-local cloud table path used by cluster jobs.

    Documentation notes:
    Returns:
        Path: Result produced by ``default_cloud_qc_table_path``.
    """

    return CLOUD_INPUT_DIR / "qc_table_alpha_f_chi.npz"


def _superradiant_time_shift(alpha_initial: float, chi_initial: float, m: int) -> float:
    r"""Return the local log-time shift that aligns leading-order growth curves.

    $\Delta_m=p_m\ln\alpha_i+\ln[\chi_i-(2/m)\alpha_i\tilde r_+]$,
    with $\tilde r_+=1+\sqrt{1-\chi_i^2}$ and $p_1=8$, $p_2=12$;
    a nonpositive bracket gives NaN. This numerical reparameterization
    uses the leading scaling of Khalaf et al. (arXiv:2609.12052), Eq. (S3).
    """

    r_plus = 1.0 + np.sqrt(max(0.0, 1.0 - chi_initial**2))
    harmonic_factor = 2.0 / m  # 2 for 211 and 1 for 322
    spin_excess = chi_initial - harmonic_factor * alpha_initial * r_plus
    if spin_excess <= 0.0:
        return np.nan
    alpha_power = 8 if m == 1 else 12
    return alpha_power * np.log(alpha_initial) + np.log(spin_excess)


def _fill_failed_rows(parameters: np.ndarray, results: np.ndarray, valid: np.ndarray) -> int:
    r"""Replace a failed row by its nearest valid neighbor in the same SR regime.

    The local interpolation repair minimizes $\sum_d[(x_d-x'_d)/s_d]^2$
    on $x=(\ln\alpha_i,\ln f,\chi_i)$ with $s_d=\max(\operatorname{span}(x_d),10^{-12})$.
    The same initial signs of $m\Omega_H-\mu$ for $m=1,2$ define a regime,
    using the leading approximation to Khalaf et al. (arXiv:2609.12052), Eq. (S3).
    """

    failed = np.flatnonzero(~valid)
    if not len(failed):
        return 0

    coords = np.column_stack((
        np.log(parameters[:, 0]),
        np.log(parameters[:, 1]),
        parameters[:, 2],
    ))
    scales = np.maximum(np.ptp(coords, axis=0), 1e-12)
    regimes = np.column_stack((
        np.array([_chi_saturated_py(a, 1) < c for a, _, c in parameters]),
        np.array([_chi_saturated_py(a, 2) < c for a, _, c in parameters]),
    ))
    for bad in failed:
        candidates = np.flatnonzero(valid & np.all(regimes == regimes[bad], axis=1))
        if not len(candidates):
            raise RuntimeError("No valid trajectory exists in a required SR regime.")
        distance = np.sum(((coords[candidates] - coords[bad]) / scales)**2, axis=1)
        results[bad] = results[candidates[np.argmin(distance)]]

    warnings.warn(
        f"Filled {len(failed)} failed cloud-qc rows from nearest same-regime neighbors.",
        RuntimeWarning,
    )
    return int(len(failed))


def _build_warped_mode_grid(
    result_grid: np.ndarray,
    columns: list[str],
    alpha_axis: np.ndarray,
    f_axis: np.ndarray,
    chi_axis: np.ndarray,
    log_tau_axis: np.ndarray,
    mode_name: str,
    m: int,
    qc_floor: float,
    effective_time_points: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Tabulate the legacy cloud fraction on a uniform warped log-time axis.

    Use $q_{c,s}^{\rm legacy}=\alpha_i\varepsilon_s$ and
    $u_s=\ln(\mu t)+\Delta_m$, where $\Delta_m$ comes from
    `_superradiant_time_shift`. Store $\ln\max(q_{c,s}^{\rm legacy},q_{\rm floor})$.
    The legacy fraction uses $\alpha(t)=\alpha_i$ in Khalaf et al.
    (arXiv:2609.12052), Eq. (S5), and the warp uses the growth rate in Eq. (S3).
    Inactive chi rows copy the nearest active row during interpolation setup.
    Outside a source curve's finite time range, the end value is used.
    """

    mode_column = columns.index(mode_name)
    qc_grid = alpha_axis[:, None, None, None] * result_grid[..., mode_column]
    shift_grid = np.full((len(alpha_axis), len(chi_axis)), np.nan)

    # Copy the nearest active chi row into inactive rows.  The query function
    # still gates inactive target points exactly to zero; this only prevents
    # linear interpolation from seeing NaN/zero cliffs at the SR boundary.
    for alpha_index, alpha_value in enumerate(alpha_axis):
        active_chi = chi_axis > _chi_saturated_py(alpha_value, m)
        active_indices = np.flatnonzero(active_chi)
        if not len(active_indices):
            raise RuntimeError(f"No active chi samples for mode {mode_name}.")
        for chi_index in active_indices:
            shift_grid[alpha_index, chi_index] = _superradiant_time_shift(
                float(alpha_value), float(chi_axis[chi_index]), m
            )
        for chi_index in np.flatnonzero(~active_chi):
            nearest = active_indices[
                np.argmin(np.abs(chi_axis[active_indices] - chi_axis[chi_index]))
            ]
            qc_grid[alpha_index, :, chi_index, :] = qc_grid[alpha_index, :, nearest, :]
            shift_grid[alpha_index, chi_index] = shift_grid[alpha_index, nearest]

    log_qc_grid = np.log(np.maximum(qc_grid, qc_floor))
    n_effective_time = int(effective_time_points or len(log_tau_axis))
    n_effective_time = max(n_effective_time, 2)

    time_offset_grid = np.broadcast_to(
        shift_grid[:, None, :],
        (len(alpha_axis), len(f_axis), len(chi_axis)),
    )
    effective_time_axis = np.linspace(
        log_tau_axis[0] + np.nanmin(time_offset_grid),
        log_tau_axis[-1] + np.nanmax(time_offset_grid),
        n_effective_time,
    )
    warped_grid = np.empty(
        (len(alpha_axis), len(f_axis), len(chi_axis), n_effective_time),
        dtype=np.float32,
    )

    for alpha_index in range(len(alpha_axis)):
        for f_index in range(len(f_axis)):
            for chi_index in range(len(chi_axis)):
                source_time = (
                    log_tau_axis + time_offset_grid[alpha_index, f_index, chi_index]
                )
                curve = log_qc_grid[alpha_index, f_index, chi_index]
                finite = np.isfinite(curve)
                if not np.any(finite):
                    warped_grid[alpha_index, f_index, chi_index] = np.log(qc_floor)
                    continue
                warped_grid[alpha_index, f_index, chi_index] = np.interp(
                    effective_time_axis,
                    source_time[finite],
                    curve[finite],
                    left=curve[finite][0],
                    right=curve[finite][-1],
                )
    return effective_time_axis.astype(np.float64), warped_grid


def _build_state_grid(
    result_grid: np.ndarray,
    columns: list[str],
    column_name: str,
) -> np.ndarray:
    r"""Prepare the saved $\alpha(t)$ or $\chi(t)$ knots for linear interpolation
    in $\ln(\mu t)$. Replace missing values by the median of finite knots.
    This local table operation uses trajectories associated with Khalaf et al.
    (arXiv:2609.12052), Eqs. (S4c,d).
    """

    column = columns.index(column_name)
    grid = np.asarray(result_grid[..., column], dtype=np.float64)
    finite = np.isfinite(grid)
    if not np.any(finite):
        raise RuntimeError(f"No finite values found for result column {column_name!r}.")
    fallback = np.nanmedian(grid[finite])
    grid = np.where(finite, grid, fallback)
    return grid.astype(np.float32)


@lru_cache(maxsize=4)
def load_cloud_qc_table(
    filename: str | Path | None = None,
    *,
    effective_time_points: int | None = None,
    qc_floor: float = 1e-12,
) -> CloudQCTable:
    r"""Load the legacy table and tabulate $\ln\max(\alpha_i\varepsilon_s,q_{\rm floor})$
    at $u_s=\ln(\mu t)+\Delta_m$ for the compiled reader.

    The legacy fraction uses $\alpha(t)=\alpha_i$ in Khalaf et al.
    (arXiv:2609.12052), Eq. (S5), and the time warp uses Eq. (S3).
    The saved $\alpha(t),\chi(t)$ use the original, unwarped log-time knots.

    Args:
        filename: Path to the saved cloud table. The default uses the package input.
        effective_time_points: Warped-time knots per mode. The default matches
            the saved time-grid length. Use 2048 for the notebook diagnostic cache.
        qc_floor: Positive floor for the logarithmic interpolation.
    """

    path = Path(filename) if filename is not None else default_cloud_qc_table_path()
    path = path.expanduser().resolve()
    with np.load(path) as data:
        model = str(data['cloud_model']) if 'cloud_model' in data.files else None
        if model not in (None, 'legacy', 'corrected', 'historical'):
            raise ValueError('Unsupported cloud model')
        if model in ('legacy', 'corrected'):
            raise ValueError(f'Use load_physical_cloud_qc_table for the conservative {model} model')
        if 'incomplete' in data.files and bool(data['incomplete']):
            raise ValueError('Incomplete cloud grid; finish and pack all shards before interpolation')
        parameters = data["parameter_table"].astype(np.float64, copy=True)
        tau_axis = data["mu_times"].astype(np.float64, copy=True)
        results = data["results"].astype(np.float64, copy=True)
        columns = data["result_columns"].tolist()
        if "valid_cases" in data.files:
            valid = data["valid_cases"].astype(bool)
        else:
            valid = np.any(np.isfinite(results), axis=(1, 2))

    failed_rows_filled = _fill_failed_rows(parameters, results, valid)

    alpha_axis = np.unique(parameters[:, 0]).astype(np.float64)
    f_axis = np.unique(parameters[:, 1]).astype(np.float64)
    chi_axis = np.unique(parameters[:, 2]).astype(np.float64)
    expected = len(alpha_axis) * len(f_axis) * len(chi_axis)
    if expected != len(parameters):
        raise ValueError("Cloud-qc interpolation requires a complete Cartesian table.")

    result_grid = np.full(
        (len(alpha_axis), len(f_axis), len(chi_axis), len(tau_axis), results.shape[-1]),
        np.nan,
        dtype=np.float64,
    )
    occupied = np.zeros(result_grid.shape[:3], dtype=bool)
    for row, (alpha_value, f_value, chi_value) in enumerate(parameters):
        index = (
            np.searchsorted(alpha_axis, alpha_value),
            np.searchsorted(f_axis, f_value),
            np.searchsorted(chi_axis, chi_value),
        )
        if occupied[index]:
            raise ValueError("Duplicate parameter row in saved cloud-qc table.")
        result_grid[index] = results[row]
        occupied[index] = True
    if not np.all(occupied):
        raise ValueError("Saved cloud-qc parameter grid has missing rows.")

    log_tau_axis = np.log(tau_axis)
    time_axis_211, log_qc_grid_211 = _build_warped_mode_grid(
        result_grid, columns, alpha_axis, f_axis, chi_axis, log_tau_axis,
        "eps211", 1, qc_floor, effective_time_points,
    )
    time_axis_322, log_qc_grid_322 = _build_warped_mode_grid(
        result_grid, columns, alpha_axis, f_axis, chi_axis, log_tau_axis,
        "eps322", 2, qc_floor, effective_time_points,
    )
    alpha_grid = _build_state_grid(result_grid, columns, "alpha")
    chi_grid = _build_state_grid(result_grid, columns, "a_st")

    return CloudQCTable(
        log_alpha_axis=np.log(alpha_axis).astype(np.float64),
        log_f_axis=np.log(f_axis).astype(np.float64),
        chi_axis=chi_axis,
        time_axis_211=time_axis_211,
        log_qc_grid_211=log_qc_grid_211,
        time_axis_322=time_axis_322,
        log_qc_grid_322=log_qc_grid_322,
        log_tau_axis=log_tau_axis.astype(np.float64),
        alpha_grid=alpha_grid,
        chi_grid=chi_grid,
        qc_floor=float(qc_floor),
        failed_rows_filled=failed_rows_filled,
        source_path=path,
    )


def load_cloud_qc_numba_table(filename: str | Path | None = None, **kwargs):
    r"""Return the warped $\ln\max(\alpha_i\varepsilon_s,q_{\rm floor})$ arrays
    prepared by `load_cloud_qc_table`, using the leading growth warp
    and legacy mass fraction from Khalaf et al. (arXiv:2609.12052), Eqs. (S3) and (S5).
    """

    return load_cloud_qc_table(filename, **kwargs).as_numba_tuple()


# NaN/inf are missing-state sentinels. Keep IEEE checks in the interpolation
# path; fastmath can turn a missing spin into a seemingly valid clipped zero.
@njit(fastmath=False)
def _axis_interval(axis: np.ndarray, x: float) -> tuple[int, float, bool]:
    r"""Return the tabulated cell index and $u=(x-x_i)/(x_{i+1}-x_i)$.

    This is a numerical axis search for the cloud table. An invalid,
    unordered-cell or out-of-domain coordinate returns a false flag.
    """

    n = len(axis)
    if (n < 2 or not np.isfinite(x) or not np.isfinite(axis[0])
            or not np.isfinite(axis[n - 1]) or x < axis[0] or x > axis[n - 1]):
        return 0, 0.0, False
    if x == axis[n - 1]:
        return n - 2, 1.0, True
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if axis[mid] <= x:
            lo = mid
        else:
            hi = mid
    denom = axis[lo + 1] - axis[lo]
    if not np.isfinite(denom) or denom <= 0.0:
        return 0, 0.0, False
    return lo, (x - axis[lo]) / denom, True


@njit(fastmath=False)
def _interp4_log_grid(
    grid: np.ndarray,
    axis0: np.ndarray,
    axis1: np.ndarray,
    axis2: np.ndarray,
    axis3: np.ndarray,
    x0: float,
    x1: float,
    x2: float,
    x3: float,
) -> tuple[float, bool]:
    r"""Return $\sum_{d\in\{0,1\}^4}w_dV_{i+d}$ and the validity flag.

    $w_d=\prod_k[u_k d_k+(1-u_k)(1-d_k)]$ for fractional coordinates $u_k$.
    A query outside an axis or with a nonfinite corner is invalid.
    This is the local interpolation rule for the saved cloud solution.
    """

    i0, f0, ok0 = _axis_interval(axis0, x0)
    i1, f1, ok1 = _axis_interval(axis1, x1)
    i2, f2, ok2 = _axis_interval(axis2, x2)
    i3, f3, ok3 = _axis_interval(axis3, x3)
    if not (ok0 and ok1 and ok2 and ok3):
        return 0.0, False

    out = 0.0
    for d0 in range(2):
        w0 = f0 if d0 == 1 else 1.0 - f0
        for d1 in range(2):
            w1 = f1 if d1 == 1 else 1.0 - f1
            for d2 in range(2):
                w2 = f2 if d2 == 1 else 1.0 - f2
                for d3 in range(2):
                    w3 = f3 if d3 == 1 else 1.0 - f3
                    value = grid[i0 + d0, i1 + d1, i2 + d2, i3 + d3]
                    if not np.isfinite(value):
                        return 0.0, False
                    out += w0 * w1 * w2 * w3 * value
    return out, True


@njit(fastmath=True)
def _superradiant_time_shift_numba(alpha_initial: float, chi_initial: float, m: int) -> float:
    r"""Return the local log-time shift that aligns leading-order growth curves.

    $\Delta_m=p_m\ln\alpha_i+\ln[\chi_i-(2/m)\alpha_i\tilde r_+]$,
    with $\tilde r_+=1+\sqrt{1-\chi_i^2}$ and $p_1=8$, $p_2=12$;
    a nonpositive bracket gives NaN. This numerical reparameterization
    uses the leading scaling of Khalaf et al. (arXiv:2609.12052), Eq. (S3).
    """
    r_plus = 1.0 + np.sqrt(max(0.0, 1.0 - chi_initial**2))
    spin_excess = chi_initial - (2.0 / m) * alpha_initial * r_plus
    if spin_excess <= 0.0:
        return np.nan
    alpha_power = 8.0 if m == 1 else 12.0
    return alpha_power * np.log(alpha_initial) + np.log(spin_excess)


@njit(fastmath=False)
def cloud_qc_from_table(
    t_yr: float,
    mu_eV: float,
    alpha_initial: float,
    f_GeV: float,
    chi_initial: float,
    cloud_m: int,
    log_alpha_axis: np.ndarray,
    log_f_axis: np.ndarray,
    chi_axis: np.ndarray,
    time_axis_211: np.ndarray,
    log_qc_grid_211: np.ndarray,
    time_axis_322: np.ndarray,
    log_qc_grid_322: np.ndarray,
    qc_floor: float,
) -> float:
    r"""Interpolate one legacy cloud fraction for a Monte Carlo event.

    For $\chi_i>\chi_{\rm sat}$ and $m=1,2$, interpolate
    $L=\ln\max(\alpha_i\varepsilon_s,q_{\rm floor})$ at
    $(\ln\alpha_i,\ln f,\chi_i,\ln(\mu t)+\Delta_m)$ with the warped-time
    coordinate clamped to the saved axis. Return $q_c=\exp L-q_{\rm floor}$
    only when the query is valid and $0<q_c\le0.1$; otherwise return zero.
    $\mu t=10^{-9}\mu_{\rm[eV]}t_{\rm[yr]}\,Y$ for
    $Y=4.79428\times10^{31}\,\mathrm{GeV}^{-1}\,\mathrm{yr}^{-1}$.
    The legacy proxy uses $\alpha(t)=\alpha_i$ in Khalaf et al.
    (arXiv:2609.12052), Eq. (S5). The initial mode gate and warp use Eq. (S3).
    """

    if (
        not np.isfinite(t_yr)
        or not np.isfinite(mu_eV)
        or not np.isfinite(alpha_initial)
        or not np.isfinite(f_GeV)
        or not np.isfinite(chi_initial)
        or t_yr <= 0.0
        or mu_eV <= 0.0
        or alpha_initial <= 0.0
        or f_GeV <= 0.0
        or chi_initial <= 0.0
        or chi_initial >= 1.0
    ):
        return 0.0
    if cloud_m != 1 and cloud_m != 2:
        return 0.0
    if _chi_saturated_numba(alpha_initial, cloud_m) >= chi_initial:
        return 0.0

    time_shift = _superradiant_time_shift_numba(alpha_initial, chi_initial, cloud_m)
    if not np.isfinite(time_shift):
        return 0.0
    log_tau = np.log(mu_eV * 1e-9 * YR_GEV_INV * t_yr) + time_shift
    log_alpha = np.log(alpha_initial)
    log_f = np.log(f_GeV)

    if cloud_m == 1:
        # Clip only the auxiliary warped-time coordinate, matching the notebook
        # reader.  Alpha/f/chi remain hard table bounds.
        log_tau = min(max(log_tau, time_axis_211[0]), time_axis_211[-1])
        log_qc, ok = _interp4_log_grid(
            log_qc_grid_211, log_alpha_axis, log_f_axis, chi_axis, time_axis_211,
            log_alpha, log_f, chi_initial, log_tau,
        )
    else:
        log_tau = min(max(log_tau, time_axis_322[0]), time_axis_322[-1])
        log_qc, ok = _interp4_log_grid(
            log_qc_grid_322, log_alpha_axis, log_f_axis, chi_axis, time_axis_322,
            log_alpha, log_f, chi_initial, log_tau,
        )

    if not ok:
        return 0.0
    qc = np.exp(log_qc) - qc_floor
    if not np.isfinite(qc) or qc <= 0.0 or qc > 0.1:
        return 0.0
    return qc


@njit(fastmath=False)
def cloud_state_from_table(
    t_yr: float,
    mu_eV: float,
    alpha_initial: float,
    f_GeV: float,
    chi_initial: float,
    log_alpha_axis: np.ndarray,
    log_f_axis: np.ndarray,
    chi_axis: np.ndarray,
    log_tau_axis: np.ndarray,
    alpha_grid: np.ndarray,
    chi_grid: np.ndarray,
) -> tuple[float, float, bool]:
    r"""Interpolate the legacy saved $\alpha(t)$ and $\chi(t)$ in
    $(\ln\alpha_i,\ln f,\chi_i,\ln(\mu t))$ without a growth-rate time shift.

    Time is clamped to saved knots and the interpolated spin ranges from
    0 to 0.999999. An invalid query returns $(\alpha_i,\chi_i,\mathrm{False})$.
    The state variables follow Khalaf et al. (arXiv:2609.12052),
    Eqs. (S4c,d), with the legacy trajectory implementation.
    """

    if (
        not np.isfinite(t_yr)
        or not np.isfinite(mu_eV)
        or not np.isfinite(alpha_initial)
        or not np.isfinite(f_GeV)
        or not np.isfinite(chi_initial)
        or t_yr <= 0.0
        or mu_eV <= 0.0
        or alpha_initial <= 0.0
        or f_GeV <= 0.0
        or chi_initial <= 0.0
        or chi_initial >= 1.0
        or len(log_tau_axis) < 2
    ):
        return alpha_initial, chi_initial, False

    log_tau = np.log(mu_eV * 1e-9 * YR_GEV_INV * t_yr)
    log_tau = min(max(log_tau, log_tau_axis[0]), log_tau_axis[-1])
    log_alpha = np.log(alpha_initial)
    log_f = np.log(f_GeV)

    alpha_current, ok_alpha = _interp4_log_grid(
        alpha_grid, log_alpha_axis, log_f_axis, chi_axis, log_tau_axis,
        log_alpha, log_f, chi_initial, log_tau,
    )
    chi_current, ok_chi = _interp4_log_grid(
        chi_grid, log_alpha_axis, log_f_axis, chi_axis, log_tau_axis,
        log_alpha, log_f, chi_initial, log_tau,
    )
    if not (ok_alpha and ok_chi):
        return alpha_initial, chi_initial, False
    if (
        not np.isfinite(alpha_current)
        or not np.isfinite(chi_current)
        or alpha_current <= 0.0
    ):
        return alpha_initial, chi_initial, False

    chi_current = min(max(chi_current, 0.0), 0.999999)
    return alpha_current, chi_current, True


@dataclass(frozen=True)
class PhysicalCloudQCTable:
    r"""Physical cloud fractions and BH state on the saved $\ln(\mu t)$ grid.

    The stored values are $\ln\max(q_{c,s},q_{\rm floor})$ with
    $q_{c,s}=\mu N_s/M=\alpha_i^2\varepsilon_s/\alpha(t)$ for
    $\varepsilon_s=N_s/(GM_i^2)$ as in Khalaf et al. (arXiv:2609.12052),
    Eq. (S5). The state stores $M/M_i=\alpha(t)/\alpha_i$ and $\chi(t)$.
    A mode can be populated by scattering even when it is initially
    nonsuperradiant. Unknown and stopped tails remain NaN.
    """
    log_alpha_axis: np.ndarray
    log_f_axis: np.ndarray
    chi_axis: np.ndarray
    log_tau_axis: np.ndarray
    log_qc211: np.ndarray
    log_qc322: np.ndarray
    reference_mass_msun: float
    qc_floor: float
    eps_convention: str
    failed_rows_filled: int
    source_path: Path
    mass_ratio_grid: np.ndarray
    chi_grid: np.ndarray

    def as_numba_tuple(self):
        r"""Return the axes, log cloud fractions and floor for compiled interpolation.

        The knots store $\ln\max(q_{c,s},q_{\rm floor})$ with
        $q_{c,s}=\mu N_s/M(t)$ as in Khalaf et al. (arXiv:2609.12052), Eq. (S5).
        """
        return (self.log_alpha_axis,self.log_f_axis,self.chi_axis,self.log_tau_axis,
                self.log_qc211,self.log_qc322,self.qc_floor)

    def as_fast_rates_tuple(self):
        r"""Return the tagged physical payload for the compiled rate kernels.

        The log cloud grids store $q_{c,s}=\mu N_s/M(t)$ and the state grids
        hold $M(t)/M_i=\alpha(t)/\alpha_i$ and $\chi(t)$.
        This is the normalization in Khalaf et al. (arXiv:2609.12052), Eq. (S5).
        """
        return (self.log_alpha_axis,self.log_f_axis,self.chi_axis,self.log_tau_axis,
            self.log_qc211,self.log_tau_axis,self.log_qc322,self.qc_floor,
            self.log_tau_axis,self.mass_ratio_grid,self.chi_grid,1)


def load_physical_cloud_qc_table(filename=None, *, eps_convention='auto',qc_floor=1e-30,
                                 fill_failed=True):
    r"""Prepare grids of $\ln\max(q_{c,s},q_{\rm floor})$ from a saved ODE table.

    $q_{c,s}=\mu N_s/M=\alpha_i^2\varepsilon_s/\alpha(t)$ for
    $\varepsilon_s=N_s/(GM_i^2)$, as in Khalaf et al. (arXiv:2609.12052),
    Eq. (S5). If the file uses $\varepsilon_s=N_s/(GM(t)^2)$ then
    $q_{c,s}=\alpha(t)\varepsilon_s$. The function requires recognized
    normalization metadata or an explicit convention. The state grid stores
    $M/M_i=\alpha(t)/\alpha_i$ and $\chi(t)$. Stopped tails remain NaN.
    """
    path=(Path(filename) if filename is not None else
        default_cloud_qc_table_path()).expanduser().resolve()
    stat = path.stat()
    generation = (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    return _load_physical_table(path,generation,eps_convention,qc_floor,fill_failed)


@lru_cache(maxsize=1)
def _load_physical_table(path, generation, eps_convention, qc_floor, fill_failed):
    # Refuse to return a cached multi-GB payload after replacing its file.
    if not 0<qc_floor<1:raise ValueError('qc_floor must lie between zero and one')
    with np.load(path,allow_pickle=False) as data:
        model=str(data['cloud_model']) if 'cloud_model' in data.files else None
        if model not in (None, 'legacy', 'corrected', 'historical'):
            raise ValueError('Unsupported cloud model')
        if 'incomplete' in data.files and bool(data['incomplete']):
            raise ValueError('Incomplete cloud grid; finish and pack all shards before interpolation')
        parameters=data['parameter_table'].astype(float,copy=False)
        tau=data['mu_times'].astype(float,copy=False)
        results=data['results'].astype(float,copy=False)
        columns=data['result_columns'].tolist()
        valid=(data['valid_cases'].astype(bool) if 'valid_cases' in data.files
            else np.any(np.isfinite(results),axis=(1,2)))
        mass=float(data['Mbh_initial_reference'])
        declared=str(data['eps_convention']) if 'eps_convention' in data.files else None
        cutoffs=data['case_tau_max'] if 'case_tau_max' in data.files else None
        manifest=json.loads(str(data['manifest_json'])) if 'manifest_json' in data.files else {}
        sampling = manifest.get('sampling')
        extra = data['extra'] if 'extra' in data.files else None
        offsets = data['extra_offsets'] if 'extra_offsets' in data.files else None
        if ((extra is not None or sampling is not None)
                and (sampling != SAMPLING or extra is None or not np.all(valid))):
            raise ValueError('Refined tables require a complete, supported sampling payload')
    if model in ('legacy', 'corrected') and (declared not in ('initial_mass', 'N/(G*M_initial^2)')
                              or not np.all(valid)):
        raise ValueError(f'The conservative {model} table requires initial-mass occupations and verified rows')
    aliases={'initial_mass':'initial_mass','N/(G*M_initial^2)':'initial_mass',
             'current_mass':'current_mass','N/(G*M(t)^2)':'current_mass'}
    if eps_convention=='auto':
        if declared not in aliases:
            raise ValueError('No recognized eps normalization metadata; specify initial_mass or current_mass explicitly')
        convention=aliases[declared]
    else:
        if eps_convention not in aliases:raise ValueError('Unknown eps convention')
        convention=aliases[eps_convention]
        if declared in aliases and aliases[declared]!=convention:
            raise ValueError('Requested eps convention conflicts with saved metadata')
    if parameters.ndim!=2 or parameters.shape[1]!=3 or not len(parameters):
        raise ValueError('Expected a nonempty three-column parameter table')
    if results.shape!=(len(parameters),len(tau),len(columns)):
        raise ValueError('Inconsistent results tensor')
    if np.any(~np.isfinite(parameters)) or np.any(parameters<=0) or np.any(parameters[:,2]>=1):
        raise ValueError('Invalid parameters')
    if len(tau)<2 or np.any(~np.isfinite(tau)) or np.any(tau<=0) or np.any(np.diff(tau)<=0):
        raise ValueError('Invalid time axis')
    if not 0<mass<np.inf:raise ValueError('Invalid reference mass')
    filled=_fill_failed_rows(parameters,results,valid) if fill_failed else 0
    axes=[np.unique(parameters[:,i]) for i in range(3)]
    if any(len(axis)<2 for axis in axes):raise ValueError('Interpolation requires at least two points per parameter axis')
    shape=tuple(map(len,axes))+(len(tau),)
    flat=np.ravel_multi_index(tuple(np.searchsorted(axis,parameters[:,i]) for i,axis in enumerate(axes)),shape[:3])
    if np.prod(shape[:3])!=len(parameters) or len(np.unique(flat))!=len(parameters):
        raise ValueError('Expected a complete Cartesian grid without duplicates')
    order=np.argsort(flat)
    if extra is not None:
        if convention != 'initial_mass' or columns != ['eps211','eps322','a_st','alpha']:
            raise ValueError('Unexpected normalization or column order for refined grid')
        clock, grids = physical_payload(tau,parameters,results,extra,offsets,order,cutoffs,qc_floor,model,mass)
        return PhysicalCloudQCTable(np.log(axes[0]),np.log(axes[1]),axes[2],clock,
            grids[0],grids[1],mass,float(qc_floor),convention,filled,path,grids[2],grids[3])
    alpha0=parameters[:,0,None]
    ratio=results[:,:,columns.index('alpha')]/alpha0
    factor=alpha0/np.where(ratio>0,ratio,np.nan) if convention=='initial_mass' else alpha0*ratio
    grids=[]
    for name in ('eps211','eps322'):
        values=factor*results[:,:,columns.index(name)]
        if cutoffs is not None:values=np.where(tau[None,:]<=cutoffs[:,None],values,np.nan)
        if not fill_failed:values[~valid]=np.nan
        values=np.where((values>=0)&(values<=.1*(1+1e-7)),values,np.nan)
        grids.append(np.log(np.maximum(values[order],qc_floor)).reshape(shape).astype(np.float32))
    mass_ratio_state=ratio[order].reshape(shape).astype(np.float32)
    del factor,ratio,values
    chi_state=results[:,:,columns.index('a_st')][order].reshape(shape).astype(np.float32)
    if cutoffs is not None:
        tails=(tau[None,:]>cutoffs[:,None])[order].reshape(shape)
        mass_ratio_state[tails]=np.nan;chi_state[tails]=np.nan
    if not fill_failed:
        bad=(~valid)[order].reshape(shape[:3])
        mass_ratio_state[bad]=np.nan;chi_state[bad]=np.nan
    return PhysicalCloudQCTable(np.log(axes[0]),np.log(axes[1]),axes[2],np.log(tau),
        grids[0],grids[1],mass,float(qc_floor),convention,filled,path,mass_ratio_state,chi_state)


@njit(cache=not __package__)
def _physical_axis_interval(axis,value):
    # Logs computed by NumPy and libm can differ at an exact saved node.
    r"""Find the cell and $u=(x-x_i)/(x_{i+1}-x_i)$ with endpoint tolerance
    $10^{-12}\max(1,|x_{\min}|,|x_{\max}|)$ and fractions snapped within
    $10^{-12}$ of either end. This handles roundoff at saved knots.
    """
    tolerance=1e-12*max(1.,abs(axis[0]),abs(axis[-1]))
    if value<axis[0]-tolerance or value>axis[-1]+tolerance:return 0,0.,False
    index,fraction,ok=_axis_interval(axis,min(max(value,axis[0]),axis[-1]))
    if fraction<1e-12:fraction=0.
    elif fraction>1-1e-12:fraction=1.
    return index,fraction,ok


@njit(cache=not __package__)
def _phase_time(log_tau, left, right, lo, hi):
    # Unit slope beside a marker. Fade either shift to zero in long
    # intervals, with a continuous change of support width.
    pad = min(.24, .2*(right-left), .2*(hi-lo))
    span = right-left-2.*pad
    dl, dr = lo-left, hi-right
    u = min(1.,max(0.,(log_tau-left-pad)/span))
    offset = (1.-u)*dl + u*dr
    width = 2.+abs(dl)+abs(dr)
    if span > width:
        compact = (dl*max(0.,1.-u*span/(1.+abs(dl)))
                   + dr*max(0.,1.-(1.-u)*span/(1.+abs(dr))))
        offset += min(1.,span-width)*(compact-offset)
    return log_tau + offset


@njit(cache=not __package__)
def _seed_shift(alpha,mu_eV,reference_mass):
    r"""Return $\ln[1+2\ln(M/M_{ref})/C]$ for the one-particle seed.

    $C=\ln[(1+q_*GM_{ref}^2/\alpha_i)/2]$ from Foster and Rodd
    (arXiv:2611.18833), Eq. (S52). At stellar masses the additive one
    is below floating-point precision. Masses enter in GeV.
    """
    mass = mu_f(alpha,1.)/mu_eV
    efolds = np.log(.5*ONSET_Q*6.70861e-39*(reference_mass*1.11543e57)**2/alpha)
    return np.log(max(1.e-12,1.+2.*np.log(mass/reference_mass)/efolds))


@njit(cache=not __package__)
def _transfer_clock(i0,i1,i2,f0,f1,f2,clock,nf,nc,alpha,spin,excess,mu_eV):
    r"""Interpolate the 322 rise when only one spin corner has a 211 burst.

    The stimulated $211+211\to322+X$ term in Foster and Rodd
    (arXiv:2611.18833), Eq. (S51), gives a per-particle growth rate
    proportional to $N_{211}^2$. Use the measured delay $D=t_2-t_1$
    between the two first crossings as an inverse-rate proxy. Let $s$
    be the fraction of the emitting corner's available 211 spin, $T_0$
    the isolated 322 rise time, and $T_r$ the measured regrowth time.
    Interpolate in time with weights proportional to $(1-s^2)/T_0$
    and $s^2/D$, respectively. This local estimate is used only when the
    neighboring trajectories resolve all three stages. The interpolation
    rule itself is not an equation in the paper.
    """
    active = quiet = norm = recovery = delay = rise = 0.
    for k in range(8):
        a,b,c = k//4, (k//2)%2, k%2
        w = (f0 if a else 1.-f0)*(f1 if b else 1.-f1)*(f2 if c else 1.-f2)
        if w == 0.:
            continue
        start = (((i0+a)*nf+i1+b)*nc+i2+c)*PHASE_HEADER_WIDTH
        m1,m2 = clock[start+2],clock[start+3]
        if clock[start+9] == 1 and m1 < m2 < clock[start+5]:
            active += w
            norm += w*clock[start+11]
            recovery += w*clock[start+5]
            delay += w*(m1+np.log(np.expm1(m2-m1)))
        elif clock[start+9] == 2 and np.isfinite(m2):
            quiet += w
            rise += w*(m2+clock[start+10])
    if active <= 0. or quiet <= 0. or norm <= 0.:
        return np.nan
    r = min(1.,excess*active/norm)
    _,gamma,_ = growth_branch(alpha, spin, 2, True)
    isolated = rise/quiet-gamma
    isolated += _seed_shift(alpha,mu_eV,clock[7])
    early = recovery/active
    if isolated <= early:
        return np.nan
    stimulated = r*r*np.exp(isolated-delay/active)
    return early+np.log1p((1.-r*r)*np.expm1(isolated-early)/(1.-r*r+stimulated))


@njit(cache=not __package__)
def _phase_value(log_tau, i0, i1, i2, f0, f1, f2, clock, grid, nf, nc, header_width=5,
                 alpha=0., spin=0., mu_eV=0., field=0):
    r"""Match the SR branch while preserving both evolved occupations.

    For $\Delta\chi=\chi_i-\chi_{*,211}>0$ near the 211 threshold, the
    available spin gives $q_{211}\simeq\alpha_i\Delta\chi/(1-2\alpha_i\chi_{*,211})$
    at fixed threshold to first order in extraction. This follows from
    Foster and Rodd (arXiv:2611.18833), Eq. (S54). When this scale falls
    below the measured onset marker, blend 322 and the black-hole state
    toward the neighboring 322-only trajectory with a cubic smoothstep
    in $q_{211}/q_*$. Retain the larger of the spin-limited 211 estimate
    and the residual 211 on the adjacent branch. This is a local
    interpolation prescription. Measured nodes retain their own histories.
    """
    family = int(clock[6]) if header_width == PHASE_HEADER_WIDTH else 0
    if family not in (0, 1, 2):
        return 0., False
    channel = growth_branch(alpha, spin, 1, family == 2) if family else (0,0.,0.)
    transfer = np.nan
    if family == 2 and channel[0] == 1:
        transfer = _transfer_clock(i0,i1,i2,f0,f1,f2,clock,nf,nc,alpha,spin,channel[2],mu_eV)
    value, ok = _phase_on_branch(log_tau,i0,i1,i2,f0,f1,f2,clock,grid,nf,nc,
                                 header_width,alpha,spin,mu_eV,field,channel,transfer)
    if not ok or channel[0] != 1:
        return value, ok
    excess = channel[2]
    budget = alpha*excess/(1.-2.*alpha*(spin-excess))
    if budget >= ONSET_Q:
        return value, ok
    # No extrapolation if there is no adjacent 322-only trajectory.
    second = growth_branch(alpha, spin, 2, family == 2)
    other, available = _phase_on_branch(log_tau,i0,i1,i2,f0,f1,f2,clock,grid,nf,nc,
                                         header_width,alpha,spin,mu_eV,field,second,transfer,True)
    if not available:
        return value, ok
    u = budget/ONSET_Q
    w = u*u*(3.-2.*u)
    if field == 1:
        # The spin budget already limits 211. Weighting it a second time
        # would erase real 211 clouds between the rate and onset cutoffs.
        return max(value, np.log(max(1.e-300,(1.-w)*np.exp(other)))), True
    if field == 2:
        return np.log(max(1.e-300,w*np.exp(value)+(1.-w)*np.exp(other))), True
    return w*value+(1.-w)*other, True


@njit(cache=not __package__)
def _phase_on_branch(log_tau,i0,i1,i2,f0,f1,f2,clock,grid,nf,nc,header_width,
                     alpha,spin,mu_eV,field,channel,transfer,secondary=False):
    r"""Evaluate all state fields at the same interpolated growth phase.

    Let $u=\ln(\mu t)$ and $b_{sk}$ be the first log time that corner $k$
    reaches $q_s=10^{-5}$, with $q_s$ as in Khalaf et al. (arXiv:2609.12052),
    Eq. (S5). Align the measured fronts at $b_s=\sum_k w_k b_{sk}$.
    Each query uses $u_k=u+b_{sk}-b_s$ near a front. Fade the offset to
    zero away from growth, respecting the order of both markers and the
    individual time horizons. The same clock then aligns a measured 322
    recovery after depletion. Missing fronts are never fabricated.
    In a cell crossing a superradiance boundary, normalize weights on the
    initial growth branch of the query. Keep both evolved modes on that
    branch, including any later scattering into a nonsuperradiant level.
    Correct the first growth time using $b=\ln(C/\Gamma)$ where the
    required e-folds are $C=\ln[(1+q_*GM_i^2/\alpha_i)/2]$ for the
    one-boson seed, from Foster and Rodd (arXiv:2611.18833), Eq. (S52).
    For 322-only growth close to saturation the available angular momentum
    gives $q_{322}\simeq\alpha_i(\chi_i-\chi_*)/(2-2\alpha_i\chi_*)$
    to first order in mass extraction, from Eq. (S54). This local bound
    and the phase alignment are interpolation approximations.

    In a cell clipped by the 211 boundary let $s=\Delta\chi/
    \langle\Delta\chi\rangle$ on its active corners. Limit the first
    wave to $\min(q_1,\max(s q_1,q_{\rm spin}))$, where $q_{\rm spin}$
    is the first-order extraction estimate above. This preserves measured
    knots and is continuous through the onset marker. If an early 322
    burst precedes measured regrowth, taper the same spin scaling to
    unity in log time between the burst and the recovery. The burst
    amplitude is an interpolation estimate, not a separately solved rate.
    """
    nt = grid.shape[3]
    first = clock[len(clock)-nt]
    end = marker1 = marker2 = delay = regrowth = 0.
    w1 = w2 = wd = wr = 0.
    family = int(clock[6]) if header_width == PHASE_HEADER_WIDTH else 0
    branch, log_rate, excess = channel
    support = mean_rate = mean_excess = mean_spin = secondary_rate = 0.
    # Define every marker on the subset of corners where it exists.
    # A corner with vanishing weight must not switch off the entire warp.
    for k in range(8):
        a, b, c = k//4, (k//2)%2, k%2
        w = (f0 if a else 1-f0)*(f1 if b else 1-f1)*(f2 if c else 1-f2)
        if w == 0.:
            continue
        start = (((i0+a)*nf+i1+b)*nc+i2+c)*header_width
        horizon = clock[start+1]
        end += w*horizon
        # A phase warp or a branch restriction cannot bypass a physical
        # stop of any geometrically contributing trajectory.
        n, pos = int(clock[start]), int(clock[start+4])
        if n < 1:
            return 0., False
        last = clock[len(clock)-nt+pos+n-1]
        if last < horizon-1.e-10 and log_tau > last+1.e-11:
            return 0., False
        if family:
            if clock[start+9] != branch:
                continue
            mean_rate += w*clock[start+10]
            mean_excess += w*clock[start+11]
            mean_spin += w*clock[start+8]
        support += w
        m1, m2 = clock[start+2], clock[start+3]
        if first < m1 < horizon:
            marker1 += w*m1
            w1 += w
            if m1+.35 < m2 < horizon:
                delay += w*(m2-m1)
                wd += w
                if family == 1:
                    secondary_rate += w*clock[start+12]
        elif first < m2 < horizon:
            marker2 += w*m2
            w2 += w
        if header_width >= 6:
            recovery = clock[start+5]
            if first < recovery < horizon:
                regrowth += w*recovery
                wr += w
    if log_tau < first-1.e-11 or log_tau > end+1.e-11:
        return 0., False
    if support <= 0.:
        # The smallest-alpha cells may span *both* SR boundaries.
        # At these couplings the omitted constant in the 322 growth
        # factor is below unity for either model, and all higher waves
        # are slower. Require even this upper bound to be < one e-fold.
        if (not secondary and branch == 2 and alpha <= .01
                and log_rate+log_tau < 0. and field in (1,2,3,4)):
            return (-745. if field <= 2 else (1. if field == 3 else spin)), True
        return 0., False
    mixed = family != 0 and support < 1.-1.e-12
    if w1 > 0.:
        marker1 /= w1
    if w2 > 0.:
        marker2 /= w2
    if wd > 0.:
        delay /= wd
        if family == 1 and branch == 1:
            # Correct the bias in log alpha incurred by dropping a corner.
            # Fade the estimate out for simultaneous or overlapping fronts.
            separation = min(1., max(0., (delay-.35)/2.))
            delay += separation*(secondary_rate/wd-legacy_secondary_growth(alpha,spin,excess))
    if wr > 0.:
        regrowth /= wr
    front = marker1 if branch == 1 else marker2
    if family and branch > 0 and first < front < end:
        shift = mean_rate/support-log_rate
        if family == 2:
            shift += _seed_shift(alpha,mu_eV,clock[7])
        if secondary and first < transfer < end:
            shift = transfer-front
        target = min(end-1.e-9, max(first+1.e-9, front+shift))
        if branch == 1 and wr > 0. and front < regrowth <= transfer < end and target < transfer:
            if log_tau >= transfer:
                log_tau = _phase_time(log_tau,transfer,end,regrowth,end)
            elif log_tau >= target:
                log_tau = _phase_time(log_tau,target,transfer,front,regrowth)
            else:
                log_tau = _phase_time(log_tau,first,target,first,front)
        elif abs(shift) > 1.e-12:
            if log_tau < target:
                log_tau = _phase_time(log_tau,first,target,first,front)
            else:
                log_tau = _phase_time(log_tau,target,end,front,end)
    result = 0.
    for k in range(8):
        a, b, c = k//4, (k//2)%2, k%2
        w = (f0 if a else 1-f0)*(f1 if b else 1-f1)*(f2 if c else 1-f2)
        if w == 0.:
            continue
        start = (((i0+a)*nf+i1+b)*nc+i2+c)*header_width
        if family and clock[start+9] != branch:
            continue
        w /= support
        left, right = first, end
        horizon = clock[start+1]
        lo, hi = first, horizon
        m1, m2 = clock[start+2], clock[start+3]
        if w == 1. and abs(horizon-end) < 1.e-11:
            when = log_tau
        else:
            # Keep late, separated 322 growth ordered relative to 211.
            # Nearly simultaneous modes share the 211 clock. A 322-only
            # corner instead uses the measured 322 first crossing.
            primary = first < m1 < hi
            for j in range(2):
                if j == 0 and primary:
                    marker, local = marker1,m1
                elif j == 1 and primary and m1+.35 < m2 < horizon:
                    marker, local = marker1+delay,m2
                elif j == 1 and not primary and first < m2 < horizon:
                    marker, local = marker2,m2
                else:
                    continue
                if marker >= end-1.e-11 or marker <= first+1.e-11:
                    continue
                if log_tau >= marker:
                    left, lo = marker, local
                else:
                    right, hi = marker, local
                    break
            if hi <= lo or right <= left:
                return 0., False
            when = _phase_time(log_tau,left,right,lo,hi)
            if header_width >= 6 and right == end and left < regrowth < end:
                recovery = clock[start+5]
                if lo < recovery < horizon:
                    source = _phase_time(regrowth,left,end,lo,horizon)
                    # If a weighted marker approaches an interval boundary,
                    # fade the new shift continuously to keep earlier fronts
                    # and the physical horizon fixed.
                    active = min(1., (source-lo)/.35, (horizon-source)/.35)
                    target = source + active*(recovery-source)
                    if when < source:
                        when = _phase_time(when,lo,source,lo,target)
                    else:
                        when = _phase_time(when,source,horizon,target,horizon)
        n = int(clock[start])
        pos = int(clock[start+4])
        base = len(clock)-nt+pos
        times = clock[base:base+n]
        if n == 1:
            if abs(when-times[0]) > 1.e-11:
                return 0., False
            value = grid[0,0,0,pos]
        else:
            i,u,ok = _physical_axis_interval(times,when)
            if not ok:
                return 0., False
            value = (1.-u)*grid[0,0,0,pos+i] + u*grid[0,0,0,pos+i+1]
        if not np.isfinite(value):
            return 0., False
        result += w*value
    if mixed:
        # Interpolate changes from the initial state on a clipped cell.
        # Reconstruct the available extraction for the 322-only branch.
        scale = 1.
        if branch == 2 and mean_excess > 0.:
            scale = excess*support/mean_excess
            if field == 2:
                if family == 1:
                    result += np.log(scale)
                else:
                    cap = alpha*excess/(2.-2.*alpha*(spin-excess))
                    result = min(result, np.log(cap))
        if branch == 1 and mean_excess > 0.:
            # Scale only the extraction up to the first saturation spin.
            # Subsequent 322 extraction is not limited by the 211 budget.
            spin_loss = mean_excess/support
            mass_loss = alpha*spin_loss/(1.-2.*alpha*(spin-excess))
            scale = excess/spin_loss
            if field == 1:
                result = min(result,max(result+np.log(scale),np.log(mass_loss*scale)))
            elif (field == 2 and scale < 1. and wr > 0. and wd > 0.
                  and marker1+delay < regrowth and log_tau < regrowth):
                early = min(1.,(regrowth-log_tau)/(regrowth-marker1-delay))
                result += early*np.log(scale)
            elif field == 3:
                result += (1.-scale)*min(mass_loss, max(0.,1.-result))
            elif field == 4:
                loss = mean_spin/support-result
                result = spin-loss+(1.-scale)*min(spin_loss,max(0.,loss))
        elif field == 3:
            result = 1.+scale*(result-1.)
        elif field == 4:
            result = spin+scale*(result-mean_spin/support)
    return result, True


@njit(cache=not __package__)
def _physical_value_from_grid(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,
        log_alpha_axis,log_f_axis,chi_axis,log_tau_axis,grid,field=0):
    r"""Return the four-axis interpolation $\sum_d w_d V_{i+d}$ at
    $(\ln\alpha_i,\ln f,\chi_i,\ln(\mu t))$ and a validity flag.

    The local interpolation uses only nonzero-weight corners.
    The grids hold the cloud fraction or evolved state of Khalaf et al.
    (arXiv:2609.12052), Eqs. (S4c,d) and (S5), or corrected Auger trajectories.
    """
    if (not np.isfinite(t_yr+mu_eV+alpha_initial+f_GeV+chi_initial)
            or min(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial)<=0 or chi_initial>=1):
        return 0.,False
    i0,f0,ok0=_physical_axis_interval(log_alpha_axis,np.log(alpha_initial))
    i1,f1,ok1=_physical_axis_interval(log_f_axis,np.log(f_GeV))
    i2,f2,ok2=_physical_axis_interval(chi_axis,chi_initial)
    log_tau=np.log(mu_eV*1e-9*YR_GEV_INV*t_yr)
    if not (ok0 and ok1 and ok2 and np.isfinite(log_tau)):
        return 0.,False
    if len(log_tau_axis) != grid.shape[3]:
        nrows = len(log_alpha_axis)*len(log_f_axis)*len(chi_axis)
        header_width, remainder = divmod(len(log_tau_axis)-grid.shape[3], nrows)
        if remainder or header_width not in (5, 6, PHASE_HEADER_WIDTH):
            return 0.,False
        return _phase_value(log_tau,i0,i1,i2,f0,f1,f2,log_tau_axis,grid,len(log_f_axis),len(chi_axis),header_width,
                            alpha_initial,chi_initial,mu_eV,field)
    i3,f3,ok3=_physical_axis_interval(log_tau_axis,log_tau)
    if not(ok0 and ok1 and ok2 and ok3):return 0.,False
    result=0.
    for d0 in range(2):
        for d1 in range(2):
            for d2 in range(2):
                for d3 in range(2):
                    weight=((f0 if d0 else 1-f0)*(f1 if d1 else 1-f1)
                            *(f2 if d2 else 1-f2)*(f3 if d3 else 1-f3))
                    if weight==0:continue
                    value=grid[i0+d0,i1+d1,i2+d2,i3+d3]
                    if not np.isfinite(value):return 0.,False
                    result+=weight*value
    return result,True


@njit(cache=not __package__)
def cloud_qc_physical_from_table(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,mode,
        log_alpha_axis,log_f_axis,chi_axis,log_tau_axis,log_qc211,log_qc322,qc_floor):
    r"""Return one physical cloud fraction $q_c=\mu N_s/M=\exp L$, where
    $L$ interpolates $\ln\max(q_c,q_{\rm floor})$ on the saved clock, including measured growth fronts when available.

    Report the floor as zero whenever $L\le\ln q_{\rm floor}+10^{-5}$.
    Initially inactive modes can be populated by scattering. The mass-ratio
    convention is Khalaf et al. (arXiv:2609.12052), Eq. (S5).
    """
    if mode not in (1,2,211,322):return 0.,False
    grid=log_qc211 if mode in (1,211) else log_qc322
    log_q,ok=_physical_value_from_grid(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,
        log_alpha_axis,log_f_axis,chi_axis,log_tau_axis,grid,1 if mode in (1,211) else 2)
    if not ok:return 0.,False
    if log_q<=np.log(qc_floor)+1e-5:return 0.,True
    return np.exp(log_q),True


@njit(cache=not __package__)
def cloud_state_physical_from_table(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,
        log_alpha_axis,log_f_axis,chi_axis,log_tau_axis,mass_ratio_grid,chi_grid):
    r"""Read $\alpha(t)=\alpha_i[M(t)/M_i]_{\rm interp}$ and
    $\chi(t)=[\chi]_{\rm interp}$ on the same clock used for the cloud fractions.

    A successful result requires $\alpha(t)>0$ and $0\le\chi(t)<1$.
    The black-hole trajectories can use Foster and Rodd (arXiv:2611.18833),
    Eq. (S54), or the legacy adaptation of Khalaf et al. (arXiv:2609.12052),
    Eqs. (S4c,d), as supplied by the file.
    """
    mass_ratio,ok_a=_physical_value_from_grid(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,
        log_alpha_axis,log_f_axis,chi_axis,log_tau_axis,mass_ratio_grid,3)
    alpha_now=alpha_initial*mass_ratio
    chi_now,ok_chi=_physical_value_from_grid(t_yr,mu_eV,alpha_initial,f_GeV,chi_initial,
        log_alpha_axis,log_f_axis,chi_axis,log_tau_axis,chi_grid,4)
    if not(ok_a and ok_chi) or alpha_now<=0 or not 0<=chi_now<1:
        return alpha_initial,chi_initial,False
    return alpha_now,chi_now,True


def qc(t,chi,alpha,f,*,mode=211,filename=None,mu_eV=None,Mbh=None,eps_convention='auto',
       fill_failed=True,bounds_error=True):
    r"""Interpolate the physical fraction $q_{c,s}=\mu N_s/M(t)$, with
    the initial-mass convention $q_{c,s}=\alpha_i^2\varepsilon_s/\alpha(t)$
    from Khalaf et al. (arXiv:2609.12052), Eq. (S5).

    Inputs broadcast and `mode='both'` returns the 211 and 322 values separately.
    Time is mapped to $\tau=\mu t$. If no explicit $\mu$ is supplied,
    $\mu=\alpha_i/(GM_i)$ for the specified or saved reference BH mass.
    Changing mass rescales time. Refined corrected tables also shift
    first growth for the target one-boson seed. Other phases retain the
    reference trajectories. Out-of-bounds and stopped rows raise by default.
    Set `bounds_error=False` to obtain NaN at those queries.
    """
    if __package__:
        from .core import mu_f
    else:
        from core import mu_f
    if mode not in (1,2,211,322,'both'):raise ValueError('mode must be 211, 322 or both')
    table=load_physical_cloud_qc_table(filename,eps_convention=eps_convention,fill_failed=fill_failed)
    base=[np.asarray(x,dtype=float) for x in (t,chi,alpha,f)]
    if Mbh is not None:
        if mu_eV is not None:raise ValueError('Specify Mbh or mu_eV, not both')
        mass=np.asarray(Mbh,float)
        if np.any(~np.isfinite(mass)) or np.any(mass<=0):raise ValueError('Mbh must be positive in solar masses')
        t_arr,chi_arr,alpha_arr,f_arr,mass_arr=np.broadcast_arrays(*base,mass)
        mu_arr=alpha_arr*mu_f(1.,1.)/mass_arr
    elif mu_eV is None:
        t_arr,chi_arr,alpha_arr,f_arr=np.broadcast_arrays(*base)
        mu_arr=alpha_arr*mu_f(1.,table.reference_mass_msun)
    else:
        t_arr,chi_arr,alpha_arr,f_arr,mu_arr=np.broadcast_arrays(*base,np.asarray(mu_eV,float))
    modes=(211,322) if mode=='both' else (mode,)
    output=[];payload=table.as_numba_tuple()
    for selected in modes:
        values=np.empty(t_arr.size)
        for i,(time,spin,a,ff,mu) in enumerate(zip(t_arr.flat,chi_arr.flat,alpha_arr.flat,f_arr.flat,mu_arr.flat)):
            value,ok=cloud_qc_physical_from_table(time,mu,a,ff,spin,selected,*payload)
            if not ok and bounds_error:
                raise ValueError('Query outside table bounds or touches an unavailable/stopped trajectory')
            values[i]=value if ok else np.nan
        values=values.reshape(t_arr.shape)
        output.append(float(values) if values.ndim==0 else values)
    return tuple(output) if mode=='both' else output[0]
