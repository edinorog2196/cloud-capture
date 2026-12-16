"""Analyze saved encounter tables and draw the paper transfer figures.

Provides energy-loss interpolation, capture boundaries, inclination panels,
and the shared EncounterPlots notebook interface; it does not launch scans."""

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
import os
if __package__:
    from .plot_fonts import use_roman_fonts
    from .core import dE_GW, dE_b2b, dL_GW
    from .data_io import (
        enhancement_table_path, load_enhancement_table, load_encounter_component,
        validate_encounter_pair,
    )
else:
    from plot_fonts import use_roman_fonts
    from core import dE_GW, dE_b2b, dL_GW
    from data_io import (
        enhancement_table_path, load_enhancement_table, load_encounter_component,
        validate_encounter_pair,
    )

# Analysis configuration:
# For every value of v, (q, alpha) we find the dimensionless pericenters yp where
# the total energy is negative (bound state formed). 
# Condition: Delta E_cloud(yp) + Delta E_GW(yp) + 1/2 * mu * v^2 < 0 

# State-dependent interpolation windows.  The lower cutoff is common, while
# the upper cutoff avoids unstable large-yp tails in the precomputed tables.
DEFAULT_YP_WINDOW = (1e-2, 50.0)
STATE_YP_WINDOWS = {
    (2, 1, 1): (1e-2, 30.0),
    (3, 2, 2): (1e-2, 50.0),
}
DEFAULT_INTERP_KINDS = ("linear", "linear")

def _get_results_path(folder_name="results"):
    """Dynamically locate the results directory relative to this source file.
    Works for execution from both the project root and subdirectories (e.g., notebooks/).

    Args:
        folder_name (str): Results folder name relative to this module.

    Returns:
        str: Absolute path to the requested results folder.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, folder_name)
    return results_dir

def _prepare_curves(table, yp_min, yp_max, *, take_log=False):
    r"""Select, order, and optionally log-transform each inclination curve.

    Map the finite sample nodes y_p in the requested interval to
    x=\ln y_p, sorting by increasing y_p. For log-loss curves use
    z=\ln(-X) for X<0 and z=\ln(10^{-280}) at X=0.

    Args:
        table (EncounterTable): Loaded encounter table.
        yp_min (float): Minimum dimensionless pericenter to retain.
        yp_max (float): Maximum dimensionless pericenter to retain.
        take_log (bool): Transform negative values to ``log(-value)``.

    Returns:
        list[tuple[np.ndarray, np.ndarray]]: Log-pericenter and value arrays for
        every inclination.
    """
    window_mask = (table.yp >= yp_min) & (table.yp <= yp_max)
    if not np.any(window_mask):
        raise ValueError("No samples lie inside the requested yp_window.")

    def prepare_row(row):
        r"""Prepare one energy, probability, or angular-momentum row.

        Map the finite sample nodes y_p in the requested interval to
        x=\ln y_p, sorting by increasing y_p. For log-loss curves use
        z=\ln(-X) for X<0 and z=\ln(10^{-280}) at X=0.
        """
        mask = window_mask & np.isfinite(row)
        if np.count_nonzero(mask) < 2:
            raise ValueError(
                "Fewer than two perturbatively valid samples lie inside "
                "the requested yp_window for one angular trajectory."
            )
        order = np.argsort(table.yp[mask])
        yp_selected = table.yp[mask][order]
        row_selected = row[mask][order]
        if take_log:
            if np.any(row_selected > 0.0):
                raise ValueError("bound-free energy tables must be non-positive")
            row_selected = np.where(row_selected != 0.0, row_selected, -1e-280)
            return np.log(yp_selected), np.log(-row_selected)
        return np.log(yp_selected), row_selected

    if table.values.ndim == 2:
        return [prepare_row(row) for row in table.values]
    if table.values.ndim == 3:
        return [
            [prepare_row(row) for row in inclination_rows]
            for inclination_rows in table.values
        ]
    raise ValueError(
        f"encounter values must be 2D or 3D, got shape {table.values.shape}"
    )


def _resolve_yp_window(yp_window, cloud_state):
    """Resolve the interpolation window, using state-specific defaults.

    Args:
        yp_window (tuple[float, float] | None): Explicit window override.  If
            ``None``, a default is selected from ``cloud_state``.
        cloud_state (tuple[int, int, int]): Initial hydrogenic cloud state.

    Returns:
        tuple[float, float]: Validated ``(yp_min, yp_max)`` interpolation window.
    """
    if yp_window is None:
        state = tuple(cloud_state)
        yp_window = STATE_YP_WINDOWS.get(state, DEFAULT_YP_WINDOW)

    yp_min, yp_max = yp_window
    if yp_min <= 0 or yp_min >= yp_max:
        raise ValueError("yp_window must satisfy 0 < yp_min < yp_max.")
    return yp_min, yp_max


def _load_encounter_pair(q, alpha, state, results_dir, observable):
    """Load a compatible bound-bound and bound-free table pair.

    Args:
        q (float): Binary mass ratio ``M2/M1``.
        alpha (float): Gravitational fine-structure constant.
        state (tuple[int, int, int]): Initial cloud state.
        results_dir (str | os.PathLike): Directory containing encounter tables.
        observable (str): ``"energy"`` or ``"angular_momentum"``.

    Returns:
        tuple[EncounterTable, EncounterTable]: Compatible b2b and b2f tables.
    """
    b2b_table = load_encounter_component(
        results_dir, state, "b2b", alpha, q, observable=observable
    )
    b2f_table = load_encounter_component(
        results_dir, state, "b2f", alpha, q, observable=observable
    )
    validate_encounter_pair(b2b_table, b2f_table, observable=observable)
    return b2b_table, b2f_table


def read_and_interpolate_cloud(
    q,
    alpha,
    *,
    cloud_state=(2, 1, 1),
    yp_window=None,
    interp_kinds=DEFAULT_INTERP_KINDS,
    results_dir_name=None,
):
    r"""Interpolates pre-computed cloud energy loss data across stored orientations.

    With x=\ln y_p, return
    \delta E_c/M_1=I_{\rm b}(x)-\exp[I_{\rm u}(x)],
    where I_b interpolates signed bound changes and I_u interpolates
    the log of the magnitude of the nonpositive continuum changes.
    They are combined as in arXiv:2609.12052v1, Eq. (S31).

    The inclination grid is read from the versioned encounter tables.

    Parameters:
    q (float): Binary mass ratio.
    alpha (float): Gravitational fine structure constant (GMbh * mu).
    cloud_state (tuple[int, int, int]): Initial hydrogenic cloud state.
    yp_window (tuple | None, optional): Minimum and maximum dimensionless pericenter. If
        omitted, use the state-specific default window.
    interp_kinds (tuple, optional): (B2B_kind, B2F_kind) interpolation strategies.
    results_dir_name (str | None): Optional results directory name or path.

    Returns:
        list: For legacy tables, one interpolator per inclination. For angular
        tables, a nested ``[inclination][omega]`` list. Omega is preserved and
        is never averaged here.
    """
    yp_min, yp_max = _resolve_yp_window(yp_window, cloud_state)
    kind_b2b, kind_b2f = interp_kinds
    
    if results_dir_name is not None:
        results_dir = _get_results_path(results_dir_name)
    else:
        results_dir = _get_results_path("results")
    b2b_table, b2f_table = _load_encounter_pair(
        q, alpha, cloud_state, results_dir, "energy"
    )
    b2b_curves = _prepare_curves(b2b_table, yp_min, yp_max, take_log=False)
    b2f_curves = _prepare_curves(b2f_table, yp_min, yp_max, take_log=True)

    def make_interpolator(curve_b2b, curve_b2f):
        r"""Combine the two energy interpolants for one orientation.

        With x=\ln y_p, return
        \delta E_c/M_1=I_{\rm b}(x)-\exp[I_{\rm u}(x)],
        where I_b interpolates signed bound changes and I_u interpolates
        the log of the magnitude of the nonpositive continuum changes.
        They are combined as in arXiv:2609.12052v1, Eq. (S31).
        """
        lyps_b2b, dEs_b2b = curve_b2b
        lyps_b2f, ldEs_b2f = curve_b2f
        interp_b2b = interp1d(lyps_b2b, dEs_b2b, kind=kind_b2b, 
                              fill_value=(dEs_b2b[np.argmin(lyps_b2b)], 1e-280), bounds_error=False)
        interp_b2f = interp1d(lyps_b2f, ldEs_b2f, kind=kind_b2f, 
                              fill_value=(ldEs_b2f[np.argmin(lyps_b2f)], -280), bounds_error=False)
        return lambda yp: -np.exp(interp_b2f(np.log(yp))) + interp_b2b(
            np.log(yp)
        )

    if b2b_table.values.ndim == 2:
        return [
            make_interpolator(curve_b2b, curve_b2f)
            for curve_b2b, curve_b2f in zip(b2b_curves, b2f_curves)
        ]
    return [
        [
            make_interpolator(curve_b2b, curve_b2f)
            for curve_b2b, curve_b2f in zip(b2b_row, b2f_row)
        ]
        for b2b_row, b2f_row in zip(b2b_curves, b2f_curves)
    ]


def read_and_interpolate_probability(
    q,
    alpha,
    *,
    cloud_state=(2, 1, 1),
    yp_window=None,
    interp_kinds=DEFAULT_INTERP_KINDS,
    results_dir_name=None,
):
    r"""Interpolate total ``P_b2b + P_b2f`` without angular averaging.

    Return P(y_p)=\max[0,I_{\rm b}(\ln y_p)+I_{\rm u}(\ln y_p)],
    with separate interpolants of the discrete and continuum probabilities
    of arXiv:2609.12052v1, Eq. (S24).

    The returned layout matches :func:`read_and_interpolate_cloud`: legacy
    tables give one callable per inclination, while combined angular bundles
    give a nested ``[inclination][omega]`` list.

    Args:
        q (float): Reference binary mass ratio.
        alpha (float): Reference gravitational coupling.
        cloud_state (tuple[int, int, int]): Initial cloud state.
        yp_window (tuple[float, float] | None): Interpolation window.
        interp_kinds (tuple[str, str]): Bound-bound and bound-free methods.
        results_dir_name (str | os.PathLike | None): Encounter-table directory.

    Returns:
        list: Probability interpolators preserving the stored angular layout.
    """
    yp_min, yp_max = _resolve_yp_window(yp_window, cloud_state)
    kind_b2b, kind_b2f = interp_kinds
    results_dir = _get_results_path(
        results_dir_name if results_dir_name is not None else "results"
    )
    b2b_table, b2f_table = _load_encounter_pair(
        q, alpha, cloud_state, results_dir, "transition_probability"
    )
    b2b_curves = _prepare_curves(b2b_table, yp_min, yp_max, take_log=False)
    b2f_curves = _prepare_curves(b2f_table, yp_min, yp_max, take_log=False)

    def make_interpolator(curve_b2b, curve_b2f):
        r"""Combine one bound-bound and bound-free probability curve.

        Return P(y_p)=\max[0,I_{\rm b}(\ln y_p)+I_{\rm u}(\ln y_p)],
        with separate interpolants of the discrete and continuum probabilities
        of arXiv:2609.12052v1, Eq. (S24).

        Args:
            curve_b2b (tuple[np.ndarray, np.ndarray]): Bound-state samples.
            curve_b2f (tuple[np.ndarray, np.ndarray]): Continuum samples.

        Returns:
            Callable[[np.ndarray], np.ndarray]: Total-probability interpolator.
        """
        lyps_b2b, probabilities_b2b = curve_b2b
        lyps_b2f, probabilities_b2f = curve_b2f
        interp_b2b = interp1d(
            lyps_b2b,
            probabilities_b2b,
            kind=kind_b2b,
            fill_value=(probabilities_b2b[np.argmin(lyps_b2b)], 0.0),
            bounds_error=False,
        )
        interp_b2f = interp1d(
            lyps_b2f,
            probabilities_b2f,
            kind=kind_b2f,
            fill_value=(probabilities_b2f[np.argmin(lyps_b2f)], 0.0),
            bounds_error=False,
        )
        return lambda yp: np.maximum(
            0.0, interp_b2b(np.log(yp)) + interp_b2f(np.log(yp))
        )

    if b2b_table.values.ndim == 2:
        return [
            make_interpolator(curve_b2b, curve_b2f)
            for curve_b2b, curve_b2f in zip(b2b_curves, b2f_curves)
        ]
    return [
        [
            make_interpolator(curve_b2b, curve_b2f)
            for curve_b2b, curve_b2f in zip(b2b_row, b2f_row)
        ]
        for b2b_row, b2f_row in zip(b2b_curves, b2f_curves)
    ]


def read_and_interpolate_cloud_dL(
    q,
    alpha,
    *,
    cloud_state=(2, 1, 1),
    yp_window=None,
    interp_kinds=DEFAULT_INTERP_KINDS,
    results_dir_name=None,
):
    r"""Interpolates pre-computed cloud angular momentum loss data across multiple inclinations.

    Return \delta L_c^z/(GM_1^2)=I_{\rm b}(\ln y_p)+I_{\rm u}(\ln y_p),
    using the signed orbital changes of arXiv:2609.12052v1,
    Eqs. (S33) and (S34).

    This function reads versioned bound-bound and bound-free ``.npz`` tables.
    Their stored inclination grids must agree.

    Parameters:
    q (float): Binary mass ratio.
    alpha (float): Gravitational fine structure constant (GMbh * mu).
    cloud_state (tuple[int, int, int]): Initial hydrogenic cloud state.
    yp_window (tuple | None, optional): Minimum and maximum dimensionless pericenter. If
        omitted, use the state-specific default window.
    interp_kinds (tuple, optional): (B2B_kind, B2F_kind) interpolation strategies.
    results_dir_name (str | None): Optional results directory name or path.

    Returns:
        list[Callable[[float | np.ndarray], float | np.ndarray]]:
        Cloud-angular-momentum interpolators ordered like the inclination grid.
    """
    yp_min, yp_max = _resolve_yp_window(yp_window, cloud_state)
    kind_b2b, kind_b2f = interp_kinds
    
    if results_dir_name is not None:
        results_dir = _get_results_path(results_dir_name)
    else:
        results_dir = _get_results_path("results")
    b2b_table, b2f_table = _load_encounter_pair(
        q, alpha, cloud_state, results_dir, "angular_momentum"
    )
    b2b_curves = _prepare_curves(b2b_table, yp_min, yp_max, take_log=False)
    b2f_curves = _prepare_curves(b2f_table, yp_min, yp_max, take_log=False)

    def make_interpolator(curve_b2b, curve_b2f):
        r"""Combine the two angular-momentum interpolants for one orientation.

        Return \delta L_c^z/(GM_1^2)=I_{\rm b}(\ln y_p)+I_{\rm u}(\ln y_p),
        using the signed orbital changes of arXiv:2609.12052v1,
        Eqs. (S33) and (S34).
        """
        lyps_b2b, dEs_b2b = curve_b2b
        lyps_b2f, dEs_b2f = curve_b2f
        interp_b2b = interp1d(lyps_b2b, dEs_b2b, kind=kind_b2b, 
                              fill_value=(dEs_b2b[np.argmin(lyps_b2b)], 1e-280), bounds_error=False)
        interp_b2f = interp1d(lyps_b2f, dEs_b2f, kind=kind_b2f, 
                              fill_value=(dEs_b2f[np.argmin(lyps_b2f)], 1e-280), bounds_error=False)
        return lambda yp: interp_b2f(np.log(yp)) + interp_b2b(np.log(yp))

    if b2b_table.values.ndim == 2:
        return [
            make_interpolator(curve_b2b, curve_b2f)
            for curve_b2b, curve_b2f in zip(b2b_curves, b2f_curves)
        ]
    return [
        [
            make_interpolator(curve_b2b, curve_b2f)
            for curve_b2b, curve_b2f in zip(b2b_row, b2f_row)
        ]
        for b2b_row, b2f_row in zip(b2b_curves, b2f_curves)
    ]

def read_and_interpolate_total(
    q,
    alpha,
    *,
    cloud_state=(2, 1, 1),
    yp_window=None,
    interp_kinds=DEFAULT_INTERP_KINDS,
    results_dir_name=None,
    pericenter_index=0,
):
    r"""Interpolates total energy loss (cloud + GW) across multiple inclinations.

    Return \delta E_{\rm tot}(y_p)/M_1 =
    [\delta E_c(y_p)+\delta E_{\rm GW}(y_p)]/M_1,
    as in arXiv:2609.12052v1, Eq. (S36).

    Args:
        q (float | np.ndarray): Binary mass ratio ``M2/M1``.
        alpha (float): Gravitational fine-structure constant.
        cloud_state (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
        yp_window (tuple[float, float] | None): Minimum and maximum
            dimensionless pericenter searched.  If omitted, use the
            state-specific default window.
        interp_kinds (Any): Interpolation kinds for the bound-bound and bound-free curves.
        results_dir_name (str | None): Optional directory containing encounter tables.
        pericenter_index (int): Stored argument-of-pericenter index for the
            root and interval diagnostics. The default selects the first angle.

    Returns:
        list[Callable[[float | np.ndarray], float | np.ndarray]]: Total-energy
        interpolators ordered like the stored inclination grid.
    """
    cloud_funcs = read_and_interpolate_cloud(
        q,
        alpha,
        cloud_state=cloud_state,
        yp_window=yp_window,
        interp_kinds=interp_kinds,
        results_dir_name=results_dir_name,
    )
    
    total_funcs = []
    for cl_func in cloud_funcs:
        def make_tot(cl):
            r"""Add gravitational-wave loss to one cloud-energy interpolant.

            Return \delta E_{\rm tot}(y_p)/M_1 =
            [\delta E_c(y_p)+\delta E_{\rm GW}(y_p)]/M_1,
            as in arXiv:2609.12052v1, Eq. (S36).

            Args:
                cl (Callable): Cloud energy-transfer interpolator.

            Returns:
                Callable[[float | np.ndarray], float | np.ndarray]: Combined
                cloud-plus-GW energy interpolator.
            """
            return lambda yp: cl(yp) + dE_GW(yp, alpha, q)
        if isinstance(cl_func, (list, tuple)):
            cl_func = cl_func[pericenter_index]
        elif pericenter_index != 0:
            raise IndexError("This encounter table contains only a single pericenter angle")
        total_funcs.append(make_tot(cl_func))
    return total_funcs

def _capture_energy_data(
    q,
    alpha,
    v,
    yp_bounds,
    num_samples,
    cloud_state=(2, 1, 1),
    interp_kwargs=None,
):
    r"""Evaluates the energy-balance function across all inclinations.

    F(y_p)=E_0/M_1=qv^2/[2(1+q)]
    +[\delta E_c(y_p)+\delta E_{\rm GW}(y_p)]/M_1.
    Capture requires F<0. See arXiv:2305.15460v4, Eq. (3.10),
    or the equivalent velocity criterion of arXiv:2609.12052v1,
    Eq. (4).

    Args:
        q (float | np.ndarray): Binary mass ratio ``M2/M1``.
        alpha (float): Gravitational fine-structure constant.
        v (float): Relative velocity in units of the speed of light.
        yp_bounds (tuple[float, float]): Minimum and maximum pericenter sampled.
        num_samples (int): Number of logarithmically spaced pericenter samples.
        cloud_state (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
        interp_kwargs (dict[str, Any] | None): Optional interpolation settings.

    Returns:
        tuple[np.ndarray, list[np.ndarray], list[Callable]]: Pericenter grid,
        energy-balance values, and callable balance functions for every
        inclination.
    """
    if yp_bounds[0] <= 0 or yp_bounds[0] >= yp_bounds[1]:
        raise ValueError("yp_bounds must satisfy 0 < min < max.")
    interp_kwargs = interp_kwargs or {}
    total_funcs = read_and_interpolate_total(
        q, alpha, cloud_state=cloud_state, **interp_kwargs
    )
    
    log_min, log_max = np.log10(yp_bounds[0]), np.log10(yp_bounds[1])
    grid = np.logspace(log_min, log_max, num_samples)
    kinetic = 0.5 * q / (1 + q) * v**2
    
    list_values = []
    list_funcs = []
    for f_tot in total_funcs:
        def f_cap(yp, ft=f_tot):
            r"""Evaluate dissipated plus asymptotic kinetic energy.

            F(y_p)=E_0/M_1=qv^2/[2(1+q)]
            +[\delta E_c(y_p)+\delta E_{\rm GW}(y_p)]/M_1.
            Capture requires F<0. See arXiv:2305.15460v4, Eq. (3.10),
            or the equivalent velocity criterion of arXiv:2609.12052v1,
            Eq. (4).

            Args:
                yp (float | np.ndarray): Dimensionless pericenter value(s).
                ft (Callable): Total dissipated-energy interpolator.

            Returns:
                float | np.ndarray: Capture energy-balance value(s).
            """
            return ft(yp) + kinetic
        list_values.append(f_cap(grid))
        list_funcs.append(f_cap)
    return grid, list_values, list_funcs

def _intervals_from_mask(mask, grid):
    r"""Identifies ranges of pericenter coordinates (yp) where a boolean condition is met.

    Return [y_i,y_j] for each maximal contiguous cluster with
    mask[k]=True for i\le k\le j. The capture mask uses F(y_k)<0.

    Args:
        mask (Any): Boolean mask selecting grid points.
        grid (Any): Numerical sampling grid.

    Returns:
        list[tuple[float, float]]: Contiguous grid intervals for which the mask is true.
    """
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0] + 1
    clusters = np.split(idx, breaks)
    return [(grid[c[0]], grid[c[-1]]) for c in clusters]

def _sign_change_brackets(values, grid):
    r"""Finds intervals on the grid where the sign of the energy condition flips (potential roots).

    Return finite ascending pairs [y_i,y_{i+1}] with differing
    sign bits for F(y_i) and F(y_{i+1}).

    Args:
        values (np.ndarray | Sequence[float]): Tabulated function or observable values.
        grid (Any): Numerical sampling grid.

    Returns:
        list[tuple[float, float]]: Grid intervals bracketing finite sign changes.
    """
    sign_bits = np.signbit(values)
    transitions = np.where(np.diff(sign_bits.astype(int)) != 0)[0]
    brackets = []
    for idx in transitions:
        lo, hi = grid[idx], grid[idx + 1]
        if np.isfinite(values[idx]) and np.isfinite(values[idx + 1]) and hi > lo:
            brackets.append((lo, hi))
    return brackets

def find_capture_intervals(
    q,
    alpha,
    v,
    yp_bounds=(1e-2, 1e2),
    num_samples=5000,
    cloud_state=(2, 1, 1),
    interp_kwargs=None,
    results_dir_name=None,
):
    r"""Returns lists of capture intervals for all available inclinations.

    Report the contiguous sampled sets with F(y_p)<0 for the
    post-encounter energy F(y_p)=qv^2/[2(1+q)]+\delta E_{\rm tot}(y_p)/M_1.
    These sets define the support of the cross section in Eq. (4)
    of arXiv:2609.12052v1.

    Args:
        q (float | np.ndarray): Binary mass ratio ``M2/M1``.
        alpha (float): Gravitational fine-structure constant.
        v (float): Relative velocity in units of the speed of light.
        yp_bounds (tuple[float, float]): Minimum and maximum dimensionless pericenter searched.
        num_samples (int): Number of pericenter samples used for root or interval searches.
        cloud_state (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
        interp_kwargs (Any | None): Optional keyword arguments passed to the interpolation routine.
        results_dir_name (str | None): Optional directory containing encounter tables.

    Returns:
        dict[str, Any]: Grid values and capture intervals for every inclination.
    """
    if results_dir_name:
        interp_kwargs = interp_kwargs or {}
        interp_kwargs["results_dir_name"] = results_dir_name

    grid, list_values, _ = _capture_energy_data(
        q, alpha, v, yp_bounds, num_samples, cloud_state, interp_kwargs
    )
    
    all_intervals = []
    for values in list_values:
        all_intervals.append(_intervals_from_mask(values < 0, grid))
        
    return {
        "grid": grid,
        "values": list_values,
        "intervals": all_intervals
    }

def find_capture_roots(
    q,
    alpha,
    v,
    yp_bounds=(1e-3, 1e3),
    num_samples=1000,
    maxiter=200,
    cloud_state=(2, 1, 1),
    interp_kwargs=None,
    results_dir_name=None,
):
    r"""Calculates precise capture roots for all inclinations.

    Refine bracketed roots of
    F(y_p)=qv^2/[2(1+q)]+\delta E_{\rm tot}(y_p)/M_1=0
    using Brent's method. Roots are appended in increasing y_p.
    This is the boundary of Eq. (4) of arXiv:2609.12052v1.

    Args:
        q (float | np.ndarray): Binary mass ratio ``M2/M1``.
        alpha (float): Gravitational fine-structure constant.
        v (float): Relative velocity in units of the speed of light.
        yp_bounds (tuple[float, float]): Minimum and maximum dimensionless pericenter searched.
        num_samples (int): Number of pericenter samples used for root or interval searches.
        maxiter (int): Maximum number of solver iterations.
        cloud_state (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
        interp_kwargs (Any | None): Optional keyword arguments passed to the interpolation routine.
        results_dir_name (str | None): Optional directory containing encounter tables.

    Returns:
        dict[str, Any]: Energy grids, brackets, and refined roots for every inclination.
    """
    if results_dir_name:
        interp_kwargs = interp_kwargs or {}
        interp_kwargs["results_dir_name"] = results_dir_name

    grid, list_values, list_funcs = _capture_energy_data(
        q, alpha, v, yp_bounds, num_samples, cloud_state, interp_kwargs
    )
    
    all_roots = []
    for values, f_cap in zip(list_values, list_funcs):
        roots = []
        for lo, hi in _sign_change_brackets(values, grid):
            try:
                roots.append(brentq(f_cap, lo, hi, maxiter=maxiter))
            except ValueError:
                continue
        all_roots.append(roots)
        
    return {
        "grid": grid,
        "values": list_values,
        "roots": all_roots,
    }

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


class EncounterPlots:
    """Original transfer-notebook panels with explicit inputs, no notebook globals.

    Uses the versioned bundle/legacy-channel loader and retains the original
    energy interpolation, line styles, and panel arrangement.
    """
    ENERGY_MODES = ("total", "b2b", "b2f")

    def __init__(self, results_dir, states, alphas_by_state, qs, yp, pericenter_index=0):
        self.pericenter_index = pericenter_index
        self.results_dir = results_dir
        self.states = states
        self.alphas_by_state = alphas_by_state
        self.qs = qs
        self.yp = np.asarray(yp)
    def _interpolate_energy_table(self, table, yp_grid, logarithmic=False):
        r"""Use the shared interpolation convention at an explicit stored omega.

        For one stored orientation, use linear I(\ln y_p) on the signed
        values, or -\exp[I(\ln y_p)] with I applied to the log loss
        magnitude when logarithmic=True. This is a tabulation convention
        for the components of Eq. (S31) of arXiv:2609.12052v1.
        """
        yp_grid = np.asarray(yp_grid, dtype=float)
        rows = _prepare_curves(table, yp_grid.min(), yp_grid.max(), take_log=logarithmic)
        if table.values.ndim == 3:
            rows = [row[self.pericenter_index] for row in rows]
        curves = []
        for log_yp, values in rows:
            interpolation = interp1d(log_yp, values, kind="linear", bounds_error=False,
                fill_value=(values[0], -280.0 if logarithmic else 1e-280))
            result = interpolation(np.log(yp_grid))
            curves.append(-np.exp(result) if logarithmic else result)
        return np.asarray(curves)

    def energy_loss_curves(self, state, alpha, q, yp_grid, energy_mode='total'):
        r"""Return loss for total, b2b+GW, or b2f+GW.

        Return e_{\rm loss}=-(\delta E_{\rm sel}+\delta E_{\rm GW})/M_1,
        the signed loss entering Eq. (S36) of arXiv:2609.12052v1.
        Let \delta E_{\rm sel}=\delta E_{\rm b}+\delta E_{\rm u} for
        mode total, and the designated single component otherwise.
        The cloud sum is defined by Eq. (S31) of arXiv:2609.12052v1.
        """
        energy_mode = str(energy_mode).lower()
        if energy_mode not in self.ENERGY_MODES:
            raise ValueError(f'energy_mode must be one of {self.ENERGY_MODES}; got {energy_mode!r}')
        b2b = load_encounter_component(self.results_dir, state, 'b2b', alpha, q)
        b2f = load_encounter_component(self.results_dir, state, 'b2f', alpha, q)
        validate_encounter_pair(b2b, b2f, observable='energy')
        dE_b2b = self._interpolate_energy_table(b2b, yp_grid, logarithmic=False)
        dE_b2f = self._interpolate_energy_table(b2f, yp_grid, logarithmic=True)
        dE_gw = np.asarray(dE_GW(yp_grid, alpha, q), dtype=float)[np.newaxis, :]
        selected_cloud = {'total': dE_b2b + dE_b2f, 'b2b': dE_b2b, 'b2f': dE_b2f}[energy_mode]
        return -(selected_cloud + dE_gw)

    def energy_loss_curves_no_GW(self, state, alpha, q, yp_grid, energy_mode='total'):
        r"""Return cloud energy loss for the requested transition channels.

        Return e_{\rm loss}=-\delta E_{\rm sel}/M_1.
        Let \delta E_{\rm sel}=\delta E_{\rm b}+\delta E_{\rm u} for
        mode total, and the designated single component otherwise.
        The cloud sum is defined by Eq. (S31) of arXiv:2609.12052v1.
        """
        energy_mode = str(energy_mode).lower()
        if energy_mode not in self.ENERGY_MODES:
            raise ValueError(f'energy_mode must be one of {self.ENERGY_MODES}; got {energy_mode!r}')
        b2b = load_encounter_component(self.results_dir, state, 'b2b', alpha, q)
        b2f = load_encounter_component(self.results_dir, state, 'b2f', alpha, q)
        validate_encounter_pair(b2b, b2f, observable='energy')
        dE_b2b = self._interpolate_energy_table(b2b, yp_grid, logarithmic=False)
        dE_b2f = self._interpolate_energy_table(b2f, yp_grid, logarithmic=True)
        selected_cloud = {'total': dE_b2b + dE_b2f, 'b2b': dE_b2b, 'b2f': dE_b2f}[energy_mode]
        return -selected_cloud

    def total_energy_loss_curves(self, state, alpha, q, yp_grid):
        r"""Backward-compatible total-loss helper.

        Return e_{\rm loss}=-(\delta E_{\rm b}+\delta E_{\rm u}
        +\delta E_{\rm GW})/M_1 from arXiv:2609.12052v1, Eq. (S36).
        """
        return self.energy_loss_curves(state, alpha, q, yp_grid, energy_mode='total')

    def vmax_from_loss(self, delta_E_tot, q):
        r"""Compute v_max in c=1 units, treating delta_E_tot as energy loss per M.

        For e_{\rm loss} denoting the energy lost by the orbit per M_1,
        v_{\rm max}=\sqrt{2(1+q)\max(e_{\rm loss},0)/q}.
        This specializes Eq. (S36) of arXiv:2609.12052v1 to the supplied
        loss channel(s) and uses v_{\rm max}=0 for a net energy gain.
        """
        delta_E_tot = np.asarray(delta_E_tot, dtype=float)
        return np.sqrt(2.0 * (q + 1.0) / q * np.clip(delta_E_tot, 0.0, None))

    def vmax_sq_from_loss(self, delta_E_tot, q):
        r"""Compute v_max_squared in c=1 units, treating delta_E_tot as energy loss per M.

        Return the signed 2(1+q)e_{\rm loss}/q, equal to
        v_{\rm max}^2 for a nonnegative energy loss per M_1.
        This uses the energy balance in arXiv:2609.12052v1, Eq. (S36).
        """
        delta_E_tot = np.asarray(delta_E_tot, dtype=float)
        return 2.0 * (q + 1.0) / q * delta_E_tot

    def inclinations_for(self, state, alpha, q):
        r"""Load available bound-bound inclination angles in degrees.

        Inputs are the (n,l,m) state, dimensionless alpha, and perturber/host q;
        angles come from the selected response table, not an assumed common grid."""
        return np.degrees(load_encounter_component(self.results_dir, state, "b2b", alpha, q).inclinations)

    def plot_vmax_state(self, state_label, energy_mode='total'):
        r"""Plot capture-speed curves for one configured state across q and alpha.

        For e_{\rm loss} denoting the energy lost by the orbit per M_1,
        v_{\rm max}=\sqrt{2(1+q)\max(e_{\rm loss},0)/q}.
        This specializes Eq. (S36) of arXiv:2609.12052v1 to the supplied
        loss channel(s) and uses v_{\rm max}=0 for a net energy gain.

        state_label selects the configured state; energy_mode selects the cloud
        energy channels. Returns (figure, axes), retaining table inclinations.
        A single inclination uses distinct channel colors; multiple inclinations
        keep inclination colors and distinguish channels by solid/dashed lines.
        """
        energy_mode = str(energy_mode).lower()
        if energy_mode not in self.ENERGY_MODES:
            raise ValueError(f'energy_mode must be one of {self.ENERGY_MODES}; got {energy_mode!r}')
        state = self.states[state_label]
        alphas = self.alphas_by_state[state_label]
        reference_inclinations = self.inclinations_for(state, alphas[0], self.qs[0])
        cmap = plt.cm.managua_r if state_label == '322' else plt.cm.berlin
        colors = cmap(np.linspace(0.0, 1.0, len(reference_inclinations)))
        use_roman_fonts()
        fig, axes = plt.subplots(len(self.qs), len(alphas), figsize=(12, 21), sharex=True, sharey=True, squeeze=False)
        for alpha_col, alpha in enumerate(alphas):
            for q_row, q in enumerate(self.qs):
                ax = axes[q_row, alpha_col]
                inclinations = self.inclinations_for(state, alpha, q)
                losses_b2b = self.energy_loss_curves_no_GW(state, alpha, q, self.yp, energy_mode='b2b')
                losses_b2f = self.energy_loss_curves_no_GW(state, alpha, q, self.yp, energy_mode='b2f')
                panel_colors = cmap(np.linspace(0.0, 1.0, len(inclinations)))
                for inclination, loss, color in zip(inclinations, losses_b2b, panel_colors):
                    ax.loglog(self.yp, self.vmax_from_loss(loss, q), color='C0' if len(inclinations) == 1 else color, lw=2.2, ls='-', alpha=1.0)
                for inclination, loss, color in zip(inclinations, losses_b2f, panel_colors):
                    ax.loglog(self.yp, self.vmax_from_loss(loss, q), color='C1' if len(inclinations) == 1 else color, lw=2.2, ls='--', alpha=1.0)
                gw_loss = -dE_GW(self.yp, alpha, q)
                ax.loglog(self.yp, self.vmax_from_loss(gw_loss, q), color='0.3', ls=':', lw=2.0)
                ax.grid(which='both', alpha=0.18)
                if q_row == 0:
                    ax.set_title(f'$\\alpha={alpha:g}$', fontsize=19)
                if alpha_col == 0:
                    ax.set_ylabel(f'$q={q:g}\\quad v_{{\\rm max}}$', fontsize=18)
                if q_row == len(self.qs) - 1:
                    ax.set_xlabel('$r_p/r_B$', fontsize=18)
                ax.tick_params(axis='both', which='major', labelsize=14)
                ax.set_ylim(1e-09, 0.1)
        single_inclination = len(reference_inclinations) == 1
        legend_handles = [] if single_inclination else [
            Line2D([0], [0], color=color, lw=2.2, label=f'$\\iota={inclination:g}^\\circ$')
            for inclination, color in zip(reference_inclinations, colors)
        ]
        legend_handles.extend([
            Line2D([0], [0], color='C0' if single_inclination else 'k', ls='-', lw=2.2, label=r'${\rm b2b}$'),
            Line2D([0], [0], color='C1' if single_inclination else 'k', ls='--', lw=2.2, label=r'${\rm b2f}$'),
            Line2D([0], [0], color='0.3', ls=':', lw=2.0, label=r'${\rm GW\ only}$'),
        ])
        fig.legend(handles=legend_handles, loc='center left', bbox_to_anchor=(0.9, 0.5), frameon=False, fontsize=14)
        mode_math = {'total': '\\rm b2b+b2f+GW', 'b2b': '\\rm b2b+GW', 'b2f': '\\rm b2f+GW'}[energy_mode]
        fig.suptitle(f'State ${state_label}$: $v_{{\\rm max}}=\\sqrt{{2(q+1)\\,\\delta E_{{{mode_math}}}/(qM)}}$', fontsize=21)
        fig.tight_layout(rect=(0.0, 0.0, 0.88, 0.98))
        return (fig, axes)

    def plot_vmax_sq_state(self, state_label, energy_mode='total'):
        r"""Plot squared capture-speed diagnostics across q and alpha.

        Return the signed 2(1+q)e_{\rm loss}/q, equal to
        v_{\rm max}^2 for a nonnegative energy loss per M_1.
        This uses the energy balance in arXiv:2609.12052v1, Eq. (S36).

        state_label and energy_mode follow plot_vmax_state. Returns (figure, axes)
        with the existing pericenter comparison and inclination-dependent curves.
        """
        energy_mode = str(energy_mode).lower()
        if energy_mode not in self.ENERGY_MODES:
            raise ValueError(f'energy_mode must be one of {self.ENERGY_MODES}; got {energy_mode!r}')
        state = self.states[state_label]
        alphas = self.alphas_by_state[state_label]
        reference_inclinations = self.inclinations_for(state, alphas[0], self.qs[0])
        cmap = plt.cm.managua_r if state_label == '322' else plt.cm.berlin
        colors = cmap(np.linspace(0.0, 1.0, len(reference_inclinations)))
        use_roman_fonts()
        fig, axes = plt.subplots(len(self.qs), len(alphas), figsize=(12, 21), squeeze=False)
        for alpha_col, alpha in enumerate(alphas):
            for q_row, q in enumerate(self.qs):
                max_vsq = 0.0
                ax = axes[q_row, alpha_col]
                inclinations = self.inclinations_for(state, alpha, q)
                losses_b2b = self.energy_loss_curves_no_GW(state, alpha, q, self.yp, energy_mode='b2b')
                losses_b2f = self.energy_loss_curves_no_GW(state, alpha, q, self.yp, energy_mode='b2f')
                panel_colors = cmap(np.linspace(0.0, 1.0, len(inclinations)))
                gw_loss = -dE_GW(self.yp, alpha, q)
                rp_over_rg = self.yp / alpha ** 2
                ax.fill_between(rp_over_rg, 0, self.vmax_sq_from_loss(gw_loss, q), color='gray', alpha=0.6)
                for inclination, loss, color in zip(inclinations, losses_b2b, panel_colors):
                    more_than_gw_mask = self.vmax_sq_from_loss(loss, q) > self.vmax_sq_from_loss(gw_loss, q)
                    ax.plot(rp_over_rg[more_than_gw_mask], self.vmax_sq_from_loss(loss, q)[more_than_gw_mask], color=color, lw=1.8, ls='--', alpha=0.5)
                    max_vsq = self.vmax_sq_from_loss(loss, q).max()
                    r_over_rg_max = rp_over_rg[np.argmin((self.vmax_sq_from_loss(loss, q) - max_vsq / 100) ** 2)]
                for inclination, loss, color in zip(inclinations, losses_b2f, panel_colors):
                    more_than_gw_mask = self.vmax_sq_from_loss(loss, q) > self.vmax_sq_from_loss(gw_loss, q)
                    ax.plot(rp_over_rg[more_than_gw_mask], self.vmax_sq_from_loss(loss, q)[more_than_gw_mask], color=color, lw=1.8, ls='-', alpha=1)
                    max_vsq2 = self.vmax_sq_from_loss(loss, q).max()
                    r_over_rg_max2 = rp_over_rg[np.argmin((self.vmax_sq_from_loss(loss, q) - max_vsq2 / 100) ** 2)]
                    if max_vsq2 > max_vsq:
                        max_vsq = max_vsq2
                ax.grid(which='both', alpha=0.18)
                if q_row == 0:
                    ax.set_title(f'$\\alpha={alpha:g}$', fontsize=20)
                if alpha_col == 0:
                    ax.set_ylabel(f'$q={q:g}$', fontsize=20)
                if q_row == len(self.qs) - 1:
                    ax.set_xlabel('$r_p/r_g$', fontsize=20)
                ax.tick_params(axis='both', which='major', labelsize=14)
                ax.set_xlim(0, 1.3 * max(r_over_rg_max2, r_over_rg_max))
                ax.set_ylim(0, 1.1 * max_vsq)
        legend_handles = [Line2D([0], [0], color=color, lw=1.5, label=f'$\\iota={inclination:g}^\\circ$') for inclination, color in zip(reference_inclinations, colors)]
        legend_handles.append(Line2D([0], [0], color='gray', ls='-', lw=4, label='GW only', alpha=0.6))
        legend_handles.append(Line2D([0], [0], color='k', lw=1.8, ls='--', alpha=0.5, label='b2b'))
        legend_handles.append(Line2D([0], [0], color='k', lw=1.8, ls='-', alpha=1, label='b2f'))
        fig.legend(handles=legend_handles, loc='center left', bbox_to_anchor=(0.9, 0.5), frameon=False, fontsize=14)
        mode_math = {'total': '\\rm b2b+b2f+GW', 'b2b': '\\rm b2b+GW', 'b2f': '\\rm b2f+GW'}[energy_mode]
        fig.suptitle(f'State ${state_label}$: $v_{{\\rm max}}^2={{2(q+1)\\,\\delta E_{{{mode_math}}}/(qM)}}$', fontsize=21)
        fig.tight_layout(rect=(0.0, 0.0, 0.88, 0.98))
        return (fig, axes)


# Paper transfer panels restored from cloud_capture/notebooks/plot_transfer.ipynb.
# Keep computation here: notebooks only configure inputs and call these functions.
from pathlib import Path
from matplotlib.colors import Normalize
import matplotlib as mpl


def _plot_probability_styled(ax, x, y, probability, *, threshold=0.1,
                             valid_mask=None, dashed_alpha=0.4, **kwargs):
    """Break lines at invalid samples and distinguish the probability cut."""
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(probability)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)
    alpha = kwargs.pop("alpha", 1.0)
    for mask, style, opacity in (
        (valid & (probability < threshold), "-", alpha),
        (valid & (probability >= threshold), "--", alpha * dashed_alpha),
    ):
        ax.plot(x, np.where(mask, y, np.nan), ls=style, alpha=opacity, **kwargs)


def _orbital_angular_momentum(yp, q, alpha):
    r"""Parabolic kinetic angular momentum in units of G M1 squared.

    The parabolic magnitude is
    L_k/(GM_1^2)=(q/\alpha)\sqrt{2y_p/(1+q)},
    from L_k=\mu_{\rm red}\sqrt{2GM_{\rm tot}r_p} and
    \mu_{\rm red}=M_1q/(1+q). This is the Keplerian angular momentum
    in Sec. II.4 of arXiv:2609.12052v1, entering Eq. (S35).
    """
    return np.sqrt(2 * yp / (1 + q)) * q / alpha


def _initial_eccentricity(energy, angular_momentum, q):
    r"""Keep nonphysical negative radicands undefined, as in the source plot.

    e_0=[1+2(E_0/M_1)(L_0/(GM_1^2))^2(1+q)/q^3]^{1/2}.
    The inputs are the signed post-encounter energy and the orbital
    angular momentum in primary-mass units. See arXiv:2609.12052v1,
    Eq. (S35).
    """
    with np.errstate(invalid="ignore"):
        return np.sqrt(1 + 2 * energy * angular_momentum**2 * (1 + q) / q**3)


def _save_transfer_figure(fig, output_path):
    if output_path is not None:
        output_path = Path(output_path)
        if output_path.suffix != ".pdf":
            raise ValueError("Paper figures must be saved as PDF")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")


def _paper_interpolate_energy_component(
    table,
    yp_target,
    *,
    omega_index=0,
    logarithmic_loss=False,
):
    r"""Interpolate one bundle energy component without crossing cutoffs.

    Use I(\ln y_p) for signed X, where I is the linear interpolant.
    For negative losses use -\exp[I(\ln y_p)] with input
    \ln[\max(-X,10^{-280})]. The SciPy-free interpolation is confined
    to the span of the finite input nodes and tabulates components
    of Eq. (S31) of arXiv:2609.12052v1.
    """
    yp_target = np.asarray(yp_target, dtype=float)

    if table.values.ndim == 3:
        rows = table.values[:, omega_index, :]
    elif table.values.ndim == 2:
        rows = table.values
    else:
        raise ValueError(f"Unexpected energy-table shape: {table.values.shape}")

    log_target = np.log(yp_target)
    curves = np.full((rows.shape[0], yp_target.size), np.nan)

    for i, row in enumerate(rows):
        valid = np.isfinite(row)
        if np.count_nonzero(valid) < 2:
            continue

        log_yp = np.log(table.yp[valid])
        values = row[valid]

        order = np.argsort(log_yp)
        log_yp = log_yp[order]
        values = values[order]

        # Do not extrapolate beyond the perturbatively valid interval.
        inside = (
            (log_target >= log_yp[0])
            & (log_target <= log_yp[-1])
        )

        if logarithmic_loss:
            if np.any(values > 0.0):
                raise ValueError(
                    "The bound-free energy component should be non-positive."
                )
            log_magnitude = np.log(np.maximum(-values, 1e-280))
            curves[i, inside] = -np.exp(
                np.interp(log_target[inside], log_yp, log_magnitude)
            )
        else:
            curves[i, inside] = np.interp(
                log_target[inside], log_yp, values
            )

    return curves


def _paper_vmax_from_loss(energy_loss, q):
    r"""Maximum velocity for a positive energy loss in units of M1.

    For e_{\rm loss} denoting the energy lost by the orbit per M_1,
    v_{\rm max}=\sqrt{2(1+q)\max(e_{\rm loss},0)/q}.
    This specializes Eq. (S36) of arXiv:2609.12052v1 to the supplied
    loss channel(s) and uses v_{\rm max}=0 for a net energy gain.
    """
    energy_loss = np.asarray(energy_loss, dtype=float)
    return np.sqrt(
        2.0 * (1.0 + q) / q * np.clip(energy_loss, 0.0, None)
    )


def _paper_probability_kernel_rows(table, *, omega_index=0):
    r"""Return P_kernel rows for one omega, one row per inclination.

    The selected row is P_{\rm kernel}(\iota,\omega,y_p)
    =P_{\rm tot}(\iota,\omega,y_p)/q^2 in the archive convention,
    where arXiv:2609.12052v1, Eq. (S24), defines P_{\rm tot}.
    """
    if table.P_kernel is None:
        raise ValueError(
            "Enhancement archive does not contain P_kernel; "
            "regenerate it with the current generate_enhancement.py."
        )
    if table.P_kernel.ndim == 3:
        return table.P_kernel[:, omega_index, :]
    if table.P_kernel.ndim == 2:
        return table.P_kernel
    raise ValueError(f"Unexpected P_kernel shape: {table.P_kernel.shape}")


def _paper_generate_kernel_from_bundle(state, alpha, q, results_dir, num_yp=400):
    r"""Generate K in memory from the selected-alpha combined bundle.

    The signed kernel is K=(\delta E_c/M_1)/(q_cq^2\alpha^2)
    =-\mathcal E, and P_{\rm kernel}=P_{\rm tot}/q^2, using
    arXiv:2609.12052v1, Eqs. (S24), (S31) and (S32).
    """
    if __package__:
        from .generate_enhancement import (TRUSTED_YP_WINDOWS, perturbative_valid_yp_bounds, tabulate_kernel)
    else:
        from generate_enhancement import (TRUSTED_YP_WINDOWS, perturbative_valid_yp_bounds, tabulate_kernel)

    trusted_bounds = TRUSTED_YP_WINDOWS[state]

    b2b = load_encounter_component(
        results_dir,
        state,
        "b2b",
        alpha,
        q,
        observable="energy",
    )
    b2f = load_encounter_component(
        results_dir,
        state,
        "b2f",
        alpha,
        q,
        observable="energy",
    )
    validate_encounter_pair(b2b, b2f, observable="energy")

    valid_bounds = perturbative_valid_yp_bounds(
        b2b,
        b2f,
        trusted_bounds,
    )

    interpolators = read_and_interpolate_cloud(
        q,
        alpha,
        cloud_state=state,
        yp_window=trusted_bounds,
        results_dir_name=str(results_dir),
    )

    yp_kernel, kernel = tabulate_kernel(
        interpolators,
        q=q,
        alpha_ref=alpha,
        qc_ref=b2b.qc,
        trusted_yp_bounds=trusted_bounds,
        num_yp=num_yp,
        valid_yp_bounds=valid_bounds,
    )

    probability_interpolators = read_and_interpolate_probability(
        q,
        alpha,
        cloud_state=state,
        yp_window=trusted_bounds,
        results_dir_name=str(results_dir),
    )
    probability_yp, probability_kernel = tabulate_kernel(
        probability_interpolators,
        q=q,
        alpha_ref=alpha,
        qc_ref=b2b.qc,
        trusted_yp_bounds=trusted_bounds,
        num_yp=num_yp,
        valid_yp_bounds=valid_bounds,
        kernel_kind="probability",
    )
    if not np.array_equal(probability_yp, yp_kernel):
        raise RuntimeError("energy and probability kernel grids differ")

    return yp_kernel, kernel, probability_kernel, valid_bounds, b2b


def _paper_plot_probability_markers(
    ax, x, y, probability, *, valid_mask, color, markersize=5, zorder=-1, threshold=0.1
):
    r"""Use crosses below the P threshold and open circles above.

    The data use P_{\rm tot}=P_{\rm b2b}+P_{\rm b2f}; the
    display threshold corresponds to arXiv:2609.12052v1, Eqs. (S23), (S24).
    """
    valid = (
        np.asarray(valid_mask, dtype=bool)
        & np.isfinite(y)
        & np.isfinite(probability)
    )
    marker_specs = (
        (valid & (probability < threshold), "x", None, 1.0),
        (valid & (probability >= threshold), "o", "none", 0.4),
    )
    for mask, marker, markerfacecolor, alpha in marker_specs:
        n_points = np.count_nonzero(mask)
        if n_points == 0:
            continue
        ax.plot(
            x[mask], y[mask], color=color, marker=marker,
            markerfacecolor=markerfacecolor, markersize=markersize,
            markevery=max(1, n_points // 20), lw=0, zorder=zorder, alpha=alpha
        )


def plot_wmax_enhancement(results_dir, output_path=None, *, probability_threshold=0.1):
    r"""Capture velocity and enhancement; original two-state 2x2 paper layout.

    The speed panels use v_{\rm max}=\sqrt{2(1+q)\max(e_{\rm loss},0)/q}
    with the cloud and GW losses evaluated individually. The ratio panels
    use \sqrt{\max[1,1+\delta E_c/\delta E_{\rm GW}]} from the
    stored enhancement. See arXiv:2609.12052v1, Eqs. (S36), (S37).

    Restored from plot_transfer.ipynb cell 3; omega=0, qc=0.01.
    Returns (figure, axes); output_path optionally writes one PDF.
    """
    if __package__:
        from .style import set_xlinticks, set_ylogticks
    else:
        from style import set_xlinticks, set_ylogticks

    fig, axes = plt.subplots(2, 2, figsize=(7, 6), squeeze=False, constrained_layout=False, gridspec_kw={'hspace': 0.15, 'wspace': 0.25})
    cmap = plt.cm.managua
    states = ((2, 1, 1), (3, 2, 2))
    alpha_vals = (0.05, 0.1)
    q_val = 0.3
    yp = np.logspace(-1, 2.0, 100)
    for row, (state, alpha_val) in enumerate(zip(states, alpha_vals)):
        state_name = ''.join((str(value) for value in state))
        ax_wmax, ax_sigma = axes.T[row]
        enhancement_table = load_enhancement_table(enhancement_table_path(results_dir, state, q_val))
        if not np.isclose(enhancement_table.q, q_val):
            raise ValueError(f'{state_name}: requested q={q_val:g}, but the table has q={enhancement_table.q:g}')
        P_kernel_rows = _paper_probability_kernel_rows(enhancement_table, omega_index=0)
        probability_on_table = q_val ** 2 * P_kernel_rows
        probability_on_yp = q_val ** 2 * np.asarray([np.interp(yp, enhancement_table.yp, probability_kernel) for probability_kernel in P_kernel_rows])
        b2b_table = load_encounter_component(results_dir, state, 'b2b', alpha_val, q_val, observable='energy')
        b2f_table = load_encounter_component(results_dir, state, 'b2f', alpha_val, q_val, observable='energy')
        validate_encounter_pair(b2b_table, b2f_table, observable='energy')
        inclinations = b2b_table.inclinations
        np.testing.assert_allclose(inclinations, enhancement_table.inclinations)
        inclination_degrees = np.degrees(inclinations)
        inclination_norm = Normalize(vmin=float(inclination_degrees.min()), vmax=float(inclination_degrees.max()))
        colors = cmap(inclination_norm(inclination_degrees))
        dE_b2b = _paper_interpolate_energy_component(b2b_table, yp, omega_index=0, logarithmic_loss=False)
        dE_b2f = _paper_interpolate_energy_component(b2f_table, yp, omega_index=0, logarithmic_loss=True)
        cloud_energy_loss = -(dE_b2b + dE_b2f)
        gw_energy_loss = -dE_GW(yp, alpha_val, q_val)
        gw_vmax = _paper_vmax_from_loss(gw_energy_loss, q_val)
        cloud_vmax = _paper_vmax_from_loss(cloud_energy_loss, q_val)
        radial = yp
        max_v = float(np.nanmax(cloud_vmax))
        ax_wmax.fill_between(radial, 0.0, gw_vmax, color='gray', alpha=0.4)
        for curve, probability, color in zip(cloud_vmax, probability_on_yp, colors):
            _plot_probability_styled(ax_wmax, radial, curve, probability, color=color, valid_mask=curve > gw_vmax, lw=1.8, threshold=probability_threshold, dashed_alpha=1.0)
        ax_wmax.set_xscale('log')
        if enhancement_table.wmax_sq_enhancement is None:
            raise ValueError(f'{state_name}: enhancement archive does not contain wmax_sq_enhancement')
        for enhancement, probability, color in zip(enhancement_table.wmax_sq_enhancement[:, 0, :], probability_on_table, colors):
            wmax_ratio = np.sqrt(enhancement)
            _plot_probability_styled(ax_sigma, enhancement_table.yp, wmax_ratio, probability, color=color, lw=1.8, alpha=0.8, threshold=probability_threshold, dashed_alpha=1.0)
        ax_sigma.set_xlim(0.01, 100.0)
        handles2 = [Line2D([0], [0], color='black', lw=1.8, ls='-', label=f'$P_{{\\rm tot}}<{probability_threshold:g}$'), Line2D([0], [0], color='black', lw=1.8, ls='--', label=f'$P_{{\\rm tot}}\\geq {probability_threshold:g}$')]
        ax_wmax.legend(handles=handles2, loc='lower left', frameon=False, fontsize=8)
        handles = [Line2D([0], [0], color=color, lw=1.8, label=rf"$\iota={angle:.0f}^\circ$") for angle, color in zip(inclination_degrees, colors)]
        ax_sigma.legend(handles=handles, loc='upper left', frameon=False, fontsize=6.5, ncols=3)
        ax_wmax.set_xscale('linear')
        set_xlinticks(ax_wmax, 5, 1) if state == (2, 1, 1) else set_xlinticks(ax_wmax, 10, 2)
        ax_wmax.set_yscale('log')
        ax_sigma.set_xscale('linear')
        set_xlinticks(ax_sigma, 5, 1) if state == (2, 1, 1) else set_xlinticks(ax_sigma, 10, 2)
        set_ylogticks(ax_sigma, 0, 4, 1)
        ax_wmax.set(xlim=(0.1, 46) if state == (3, 2, 2) else (0.1, 28), ylim=(0.0001, 0.01))
        ax_sigma.set(xlim=(0.1, 46) if state == (3, 2, 2) else (0.1, 28), ylim=(1, 10000.0))
        xmin, xmax = ax_wmax.get_xlim()
        ymin, ymax = ax_wmax.get_ylim()
        max_v = ymax
        scaler = 1.5
        ax_wmax.text(xmax * 0.7, max_v / scaler, f'$|{state_name}\\rangle$', fontsize=12)
        ax_wmax.text(xmax * 0.7, max_v / scaler ** 2, f'$q={q_val:g}$', fontsize=12)
        ax_wmax.text(xmax * 0.7, max_v / scaler ** 3, f'$\\alpha={alpha_val:g}$', fontsize=12)
        ax_wmax.text(xmax * 0.7, max_v / scaler ** 4, '$q_c=0.01$', fontsize=12)
        ax_wmax.text(xmin * 20, 3 * ymin, '$w_{\\rm max}^{\\rm GW}$', fontsize=16, color='gray')
        if row == 0:
            ax_wmax.set_ylabel('$w_{\\rm max}=\\sqrt{2(1+q)|\\delta E|/qM_1}$', fontsize=15)
            ax_sigma.set_ylabel('${\\cal W}=\\max(1,w_{\\max}^{\\rm c}/w_{\\max}^{\\rm GW})$', fontsize=15)
        ax_wmax.set_xticklabels([])
        ax_sigma.set_xlabel('$r_{\\rm p}/r_{\\rm B}$', fontsize=18, labelpad=1)
    _save_transfer_figure(fig, output_path)
    return fig, axes


def plot_energy_kernel_comparison(results_dir, output_path=None, *, probability_threshold=0.1):
    r"""Direct versus reference-alpha energy kernels; original 3x2 layout.

    The signed kernel is K=(\delta E_c/M_1)/(q_cq^2\alpha^2)
    =-\mathcal E, and P_{\rm kernel}=P_{\rm tot}/q^2, using
    arXiv:2609.12052v1, Eqs. (S24), (S31) and (S32).

    Restored from plot_transfer.ipynb cell 6; omega=0, qc=0.01.
    Returns (figure, axes); output_path optionally writes one PDF.
    """
    if __package__:
        from .style import set_xlinticks, set_ylogticks
    else:
        from style import set_xlinticks, set_ylogticks

    cmap = plt.cm.managua
    states = ((2, 1, 1), (3, 2, 2))
    alpha_refs = (0.05, 0.1)
    alpha_vals = (0.1, 0.2)
    xmax_vals = (20.0, 45.0)
    qc_val = 0.01
    q_vals = (0.1, 0.3, 1.0)
    fig, axes = plt.subplots(len(q_vals), len(states), figsize=(7, 10), squeeze=False, constrained_layout=False, gridspec_kw={'hspace': 0.3, 'wspace': 0.3})
    for col, (state, alpha_val, alpha_ref, xmax) in enumerate(zip(states, alpha_vals, alpha_refs, xmax_vals)):
        state_name = ''.join((str(value) for value in state))
        for row, q_val in enumerate(q_vals):
            ax_dE = axes[row, col]
            ref_table = load_enhancement_table(enhancement_table_path(results_dir, state, q_val))
            if not np.isclose(ref_table.alpha_ref, alpha_ref):
                raise ValueError(f'{state_name}, q={q_val:g}: expected alpha_ref={alpha_ref:g}, found {ref_table.alpha_ref:g}')
            yp_ref = ref_table.yp
            K_ref = ref_table.K
            if ref_table.P_kernel is None:
                raise ValueError(f'{state_name}, q={q_val:g}: missing P_kernel')
            P_kernel_ref = ref_table.P_kernel
            bounds_ref = np.asarray(ref_table.metadata['perturbative_valid_yp_bounds'], dtype=float)
            yp_direct, K_direct, P_kernel_direct, bounds_direct, direct_bundle = _paper_generate_kernel_from_bundle(state, alpha_val, q_val, results_dir)
            if not np.isclose(direct_bundle.qc, qc_val):
                raise ValueError(f'Expected qc={qc_val:g}, found {direct_bundle.qc:g}')
            np.testing.assert_allclose(direct_bundle.inclinations, ref_table.inclinations)
            inclinations = ref_table.inclinations
            colors = cmap(np.linspace(0.0, 1.0, inclinations.size))
            if K_ref.ndim == 3:
                calE_ref = -K_ref[:, 0, :]
                probability_ref = q_val ** 2 * P_kernel_ref[:, 0, :]
                bounds_ref = bounds_ref[:, 0, :]
            else:
                calE_ref = -K_ref
                probability_ref = q_val ** 2 * P_kernel_ref
            if K_direct.ndim == 3:
                calE_direct = -K_direct[:, 0, :]
                probability_direct = q_val ** 2 * P_kernel_direct[:, 0, :]
                bounds_direct = bounds_direct[:, 0, :]
            else:
                calE_direct = -K_direct
                probability_direct = q_val ** 2 * P_kernel_direct
            yp_gw = np.geomspace(0.1, xmax, 800)
            EGW_direct = -dE_GW(yp_gw, alpha_val, q_val) / (qc_val * q_val ** 2 * alpha_val ** 2)
            EGW_ref = -dE_GW(yp_gw, alpha_ref, q_val) / (qc_val * q_val ** 2 * alpha_ref ** 2)
            panel_errors = []
            maxE = 0.1
            for i, (curve_direct, curve_ref, p_direct, p_ref, color) in enumerate(zip(calE_direct, calE_ref, probability_direct, probability_ref, colors)):
                valid_direct = (yp_direct >= bounds_direct[i, 0]) & (yp_direct <= bounds_direct[i, 1]) & (yp_direct <= xmax) & (curve_direct > 0.0)
                valid_ref = (yp_ref >= bounds_ref[i, 0]) & (yp_ref <= bounds_ref[i, 1]) & (yp_ref <= xmax) & (curve_ref > 0.0)
                _plot_probability_styled(ax_dE, yp_direct, curve_direct, p_direct, valid_mask=valid_direct, color=color, lw=1.8, zorder=-1, threshold=probability_threshold)
                _paper_plot_probability_markers(ax_dE, yp_ref, curve_ref, p_ref, valid_mask=valid_ref, color=color, markersize=5, zorder=-1, threshold=probability_threshold)
                if np.any(valid_direct):
                    maxE = max(maxE, float(np.max(curve_direct[valid_direct])))
                if np.any(valid_ref):
                    maxE = max(maxE, float(np.max(curve_ref[valid_ref])))
                if not np.any(valid_direct) or not np.any(valid_ref):
                    continue
                overlap_min = max(float(np.min(yp_direct[valid_direct])), float(np.min(yp_ref[valid_ref])))
                overlap_max = min(float(np.max(yp_direct[valid_direct])), float(np.max(yp_ref[valid_ref])))
                if overlap_min >= overlap_max:
                    continue
                yp_measure = np.geomspace(overlap_min, overlap_max, 1000)
                direct_interp = np.interp(yp_measure, yp_direct[valid_direct], curve_direct[valid_direct])
                ref_interp = np.interp(yp_measure, yp_ref[valid_ref], curve_ref[valid_ref])
                scale = max(float(np.max(np.abs(direct_interp))), float(np.max(np.abs(ref_interp))))
                informative = (np.abs(direct_interp) > 1e-08 * scale) & (np.abs(ref_interp) > 1e-08 * scale)
                if np.any(informative):
                    error = np.abs(1.0 - ref_interp[informative] / direct_interp[informative])
                    panel_errors.extend(error.tolist())
            if panel_errors:
                panel_errors = np.asarray(panel_errors)
                median_error = float(np.median(panel_errors))
                p90_error = float(np.quantile(panel_errors, 0.9))
                max_error = float(np.max(panel_errors))
            else:
                median_error = np.nan
                p90_error = np.nan
                max_error = np.nan
            print(f'State {state_name}, q={q_val:g}: median ymin direct={np.median(bounds_direct[:, 0]):.4g}, reference={np.median(bounds_ref[:, 0]):.4g}; median error={median_error:.3g}, p90 error={p90_error:.3g}, max error={max_error:.3g}')
            ax_dE.plot(yp_gw, EGW_direct, color='#aaaaaa', lw=1.2)
            ax_dE.plot(yp_gw, EGW_ref, color='#000000', lw=1.2)
            ax_dE.set_yscale('log')
            ax_dE.set_xlim(0.1, xmax)
            ax_dE.set_ylim(0.0001, 1.1 * maxE)
            set_ylogticks(ax_dE, -4.0, 0.2, 1)
            if state == (3, 2, 2):
                set_xlinticks(ax_dE, 10, 2)
            else:
                set_xlinticks(ax_dE, 5, 1)
            if np.isfinite(median_error):
                ax_dE.text(0.15, 0.1, f'$\\epsilon_{{\\rm med}}={median_error:.1g}$', transform=ax_dE.transAxes, fontsize=12, bbox={'boxstyle': 'round,pad=0.5', 'facecolor': 'w', 'edgecolor': 'black', 'linewidth': 1.5})
            ax_dE.set_title(f'$|{state_name}\\rangle$, $q={q_val:g}$, $q_c={qc_val:g}$', fontsize=16)
            if row < len(q_vals) - 1:
                ax_dE.tick_params(axis='x', which='both', labelbottom=False)
            else:
                ax_dE.set_xlabel('$r_{\\rm p}/r_{\\rm B}$', fontsize=20)
            if col == 0:
                ax_dE.set_ylabel('${\\cal E}$', fontsize=20)
            alpha_handles = [Line2D([0], [0], lw=0, marker='x', markersize=5, color='k', label=f'$\\rm reference\\ $ $\\alpha={alpha_ref:g}$'), Line2D([0], [0], lw=2, color='k', label=f'$\\rm direct\\ $ $\\alpha={alpha_val:g}$')]
            ax_dE.legend(handles=alpha_handles, loc='upper right', frameon=False, fontsize=9)
    inclination_handles = [Line2D([0], [0], color=color, lw=2, label=f'$\\iota={np.degrees(inclination):.0f}^\\circ$') for inclination, color in zip(inclinations, colors)]
    gw_handles = [Line2D([0], [0], color='#aaaaaa', lw=1.5, label='$-E_{\\rm GW}/(q_cq^2\\alpha^2)$'), Line2D([0], [0], color='#000000', lw=1.5, label='$-E_{\\rm GW}/(q_cq^2\\alpha_{\\rm ref}^2)$'), Line2D([0], [0], lw=1.8, ls='--', color='k', label=f'$P_{{\\rm tot}}\\geq {probability_threshold:g}$'), Line2D([0], [0], lw=0, marker='o', markerfacecolor='none', markersize=5, color='k', label=f'$P_{{\\rm tot}}\\geq {probability_threshold:g}$')]
    fig.legend(handles=inclination_handles + gw_handles, bbox_to_anchor=(1.3, 0.65), frameon=False, fontsize=14)
    _save_transfer_figure(fig, output_path)
    return fig, axes


def plot_angular_momentum_transfer(results_dir, output_path=None, *, probability_threshold=0.1):
    r"""Cloud, GW and kinetic angular momentum; original 3x2 layout.

    Plot -(\delta L_{\rm b}^z+\delta L_{\rm u}^z)/(GM_1^2),
    with the Keplerian magnitude and the GW loss as reference curves.
    See arXiv:2609.12052v1, Eqs. (S33), (S34) and Fig. S4.

    Restored from plot_transfer.ipynb cell 13; omega=0, qc=0.01.
    Returns (figure, axes); output_path optionally writes one PDF.
    """
    if __package__:
        from .style import set_xlogticks, set_ysymlogticks
    else:
        from style import set_xlogticks, set_ysymlogticks

    yp = np.logspace(-1, 2.0, 650)
    cmap = plt.cm.managua
    states = ('211', '322')
    state_tuples = {'211': (2, 1, 1), '322': (3, 2, 2)}
    alpha_vals = (0.1, 0.2)
    alpha_val = 0.1
    q_vals = (0.1, 0.3, 1.0)
    q_val = 1
    fig, axes = plt.subplots(len(q_vals), len(states), figsize=(7, 10), squeeze=False, constrained_layout=False, gridspec_kw={'hspace': 0.3, 'wspace': 0.3})
    for col, (state, alpha_val) in enumerate(zip(states, alpha_vals)):
        state_tuple = state_tuples[state]
        for row, q_val in enumerate(q_vals):
            ax_dL = axes[row, col]
            table = load_encounter_component(results_dir, state_tuple, 'b2b', alpha_val, q_val, observable='angular_momentum')
            inclinations = table.inclinations
            colors = cmap(np.linspace(0.0, 1.0, inclinations.size))
            interpols_dL = read_and_interpolate_cloud_dL(q_val, alpha_val, cloud_state=state_tuple, results_dir_name=results_dir)
            interpols_probability = read_and_interpolate_probability(q_val, alpha_val, cloud_state=state_tuple, results_dir_name=results_dir)
            losses_total = -np.asarray([omega_curves[0](yp) for omega_curves in interpols_dL])
            probabilities_total = np.asarray([omega_curves[0](yp) for omega_curves in interpols_probability])
            if losses_total.shape[0] != inclinations.size:
                raise ValueError(f'{state}: {losses_total.shape[0]} L curves for {inclinations.size} tabulated inclinations')
            dL_loss = np.asarray([loss for loss in losses_total])
            LGW = -dL_GW(yp, alpha_val, q_val)
            LK = _orbital_angular_momentum(yp, q_val, alpha_val)
            radial = yp
            for curve, probability, color in zip(dL_loss, probabilities_total, colors):
                mask = (np.abs(curve) < np.abs(LGW)) * (LGW * curve > 0)
                _plot_probability_styled(ax_dL, radial, curve, probability, valid_mask=~mask, color=color, lw=1.8, zorder=-1, threshold=probability_threshold)
            max_dL = float(np.max(abs(dL_loss)))
            ax_dL.set_xscale('log')
            ax_dL.fill_between(radial, 0.0, LGW, color='#aaaaaa', alpha=0.4)
            ax_dL.plot(radial, LK, color='black', lw=1.8, ls='--', alpha=1)
            ax_dL.plot(radial, -LK, color='black', lw=1.8, ls=':', alpha=1)
            maxLK = max(LK)
            set_xlogticks(ax_dL, -1, 2, 1, rot=0)
            ax_dL.set_ylim(-maxLK, maxLK)
            set_ysymlogticks(ax_dL, np.log10(min(max_dL / 100, 0.1)), np.log10(maxLK), 2)
            ax_dL.set_title(f'$|{state}\\rangle$, $\\alpha={alpha_val:g}$, $q={q_val:g}$', fontsize=16)
            if row < len(q_vals) - 1:
                ax_dL.tick_params(axis='x', which='both', labelbottom=False)
            else:
                ax_dL.set_xlabel('$r_{\\rm p}/r_{\\rm B}$', fontsize=20)
            if col == 0:
                ax_dL.set_ylabel('$-\\delta L_{\\rm c}^z / GM^2$', fontsize=20)
    for inclination, color in zip(inclinations, colors):
        plt.plot([np.nan], [np.nan], color=color, lw=2, label=f'$\\iota={np.degrees(inclination):.0f}^\\circ$')
    plt.fill_between([np.nan], [np.nan, np.nan], color='#aaaaaa', alpha=0.4, label='$ -\\delta L_{\\rm GW}/GM^2$')
    plt.plot([np.nan], [np.nan], color='black', alpha=1, ls='--', label='$ L_{\\rm k}/GM^2$')
    plt.plot([np.nan], [np.nan], color='black', alpha=1, ls=':', label='$ -L_{\\rm k}/GM^2$')
    fig.legend(bbox_to_anchor=(1.25, 0.65), frameon=False, fontsize=16)
    _save_transfer_figure(fig, output_path)
    return fig, axes


def plot_capture_eccentricity(results_dir, output_path=None, *, probability_threshold=0.1):
    r"""Post-encounter eccentricity; original 2x2 panels and boundary insets.

    Use E_0/M_1=qv^2/[2(1+q)]+\delta E_{\rm GW}/M_1+
    \delta E_c/M_1 and L_0/(GM_1^2)=(L_k+\delta L_{\rm GW}+\delta L_c^z)/(GM_1^2)
    for the equatorial orbit. The GW-only curve sets both cloud terms
    to zero. The eccentricity is Eq. (S35) of arXiv:2609.12052v1.

    Restored from plot_transfer.ipynb cell 15; omega=0, qc=0.01.
    Returns (figure, axes); output_path optionally writes one PDF.
    """
    if __package__:
        from .style import set_xlogticks, set_ylinticks
    else:
        from style import set_xlogticks, set_ylinticks

    states = [(2, 1, 1), (3, 2, 2)]
    alpha = 0.1
    qs = [0.1, 1]
    fig, axes = plt.subplots(len(qs), len(states), figsize=(13, 7), gridspec_kw={'hspace': 0.2, 'wspace': 0.3}, squeeze=False, constrained_layout=False)
    states = [(2, 1, 1), (3, 2, 2)]
    state_labs = ['211', '322']
    for state, state_lab in zip(states, state_labs):
        for q in qs:
            interpols_dL_over_GM2 = read_and_interpolate_cloud_dL(q, alpha, cloud_state=state, results_dir_name=results_dir)
            interpols_dE_over_M = read_and_interpolate_cloud(q, alpha, cloud_state=state, results_dir_name=results_dir)
            interpols_probability = read_and_interpolate_probability(q, alpha, cloud_state=state, results_dir_name=results_dir)
            dE_equatorial = interpols_dE_over_M[0][0]
            dL_equatorial = interpols_dL_over_GM2[0][0]
            probability_equatorial = interpols_probability[0][0]
            ws = np.logspace(-5, -1, 9)
            yp_hres = np.logspace(np.log10(2 * alpha ** 2), 10, 1000)
            rp0_over_Mtot = yp_hres / alpha ** 2 / (1 + q)
            probability_total = probability_equatorial(yp_hres)
            ax = axes[qs.index(q), states.index(state)]
            axins = ax.inset_axes([0.68, 0.12, 0.3, 0.25])
            if q == qs[0] and state == states[0]:
                ax.plot(np.nan, np.nan, color='k', ls='-', lw=1.8, label='${\\rm SC\\mathrm{-}enhanced}$')
                ax.plot(np.nan, np.nan, color='k', ls='--', lw=1.8, label='${\\rm SC},\\ P_{\\rm tot}>0.1$')
                ax.plot(np.nan, np.nan, color='k', ls=':', lw=1.8, label='${\\rm GW\\mathrm{-}capture}$')
            cmap = plt.cm.magma
            colors = cmap(np.linspace(0.0, 1.0, ws.size))
            lwws = [2, 2, 2]
            for axis in (ax, axins):
                axis.axhline(1, color='gray', ls='-', lw=1, zorder=0)
                axis.set_xscale('log')
            for i, w in enumerate(ws):
                lww = lwws[i % len(lwws)]
                color_i = colors[i]
                e_cloud = _initial_eccentricity(dE_equatorial(yp_hres) + dE_GW(yp_hres, alpha, q) + q * w**2 / (2 * (1 + q)), dL_equatorial(yp_hres) + dL_GW(yp_hres, alpha, q) + _orbital_angular_momentum(yp_hres, q, alpha), q)
                e_gw = _initial_eccentricity(dE_GW(yp_hres, alpha, q) + q * w**2 / (2 * (1 + q)), dL_GW(yp_hres, alpha, q) + _orbital_angular_momentum(yp_hres, q, alpha), q)
                _plot_probability_styled(ax, rp0_over_Mtot, e_cloud, probability_total, color=color_i, alpha=1, lw=lww, threshold=probability_threshold, dashed_alpha=1.0)
                ax.plot(rp0_over_Mtot, e_gw, color=color_i, ls=':', alpha=1, lw=lww)
                inset_lw = max(1, 0.65 * lww)
                _plot_probability_styled(axins, rp0_over_Mtot, e_cloud, probability_total, color=color_i, lw=inset_lw, threshold=probability_threshold, dashed_alpha=1.0)
                axins.plot(rp0_over_Mtot, e_gw, color=color_i, ls=':', lw=inset_lw)
            ax.set_ylim(0.92 if q == 1 else 0.98, 1.02)
            ax.set_ylabel('$e_0$', fontsize=24)
            ax.set_title(f'$|{state_lab}\\rangle$, $q={q:g}$, $\\alpha={alpha:g}$', fontsize=20)
            set_ylinticks(ax, 0.02, 0.005)
            set_xlogticks(ax, np.log10(8), 5, 1, rot=30)
            ax.set_xlim(8, 100000.0)
            if qs.index(q) == len(qs) - 1:
                ax.set_xlabel('$r_{\\rm p}/(GM_{\\rm tot})$', fontsize=24)
            else:
                ax.set_xticklabels([])
            axins.set_xlim(8, 4000.0)
            axins.set_ylim(0.9999, 1.0001)
            axins.tick_params(labelsize=11)
            ticks = [0.9999, 1.0, 1.0001]
            axins.set_yticks(ticks)
            axins.set_yticklabels(['$%g$' % t for t in ticks])
            if q == qs[0] and state == states[0]:
                ax.legend(loc='lower left', fontsize=12, frameon=False)
            indicator = ax.indicate_inset_zoom(axins, edgecolor='0.35', alpha=0.3)
            for connector in indicator.connectors:
                connector.set_visible(False)
            indicator.connectors[1].set_visible(True)
            indicator.connectors[3].set_visible(True)
            indicator.connectors[0].set_visible(True)
            indicator.connectors[2].set_visible(True)
    norm = mpl.colors.BoundaryNorm(np.arange(len(ws) + 1) - 0.5, cmap.N)
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=list(axes.flat), location='right', ticks=np.arange(len(ws)), pad=0.02, aspect=30)
    cbar.ax.set_yticklabels([f'$10^{{{np.log10(w):g}}}$' for w in ws])
    cbar.set_label('$w$', fontsize=24)
    _save_transfer_figure(fig, output_path)
    return fig, axes
