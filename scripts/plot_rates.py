"""Plot detection runs and exclusion regions, with the historical plotting API."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogFormatterSciNotation, LogLocator
from scipy.ndimage import gaussian_filter, gaussian_filter1d

# Preserve the plotting API used by the paper notebooks and external callers.
if __package__:
    from .data_io import PROJECT_ROOT, INPUT_DIR, OUTPUT_DIR, FIGURES_DIR, OBSERVATION_DIR
    from .detection_scan_summary import (
        detection_scan_coordinate, detection_summary_xi_rescale, is_detection_rate_field,
        read_detection_summary, rescale_detection_metadata, validate_detection_scan_metadata,
        validate_xi_rescale,
    )
    from .lvk_rates import (
        GWTC5_CATALOG_PATH, GWTC5_LVK_RATE_PATH, GWTC5_OBSERVATION_DAYS,
        GWTC5_OBSERVATION_YEARS, GWTC5_H_ACTIVE_FRACTION, GWTC5_L_ACTIVE_FRACTION,
        GWTC5_HL_ACTIVE_FRACTION, GWTC5_H_ACTIVE_DAYS, GWTC5_L_ACTIVE_DAYS,
        GWTC5_HL_ACTIVE_DAYS, GWTC5_H_ACTIVE_YEARS, GWTC5_L_ACTIVE_YEARS,
        GWTC5_HL_ACTIVE_YEARS, GWTC5_DETECTOR_ACTIVE_FRACTIONS,
        GWTC5_DETECTOR_ACTIVE_YEARS, GWTC5_DETECTOR_SNR_PIPELINES,
        GWTC5_DETECTOR_SNR_LABELS, GWTC5_CATALOG_INTERVAL_LEVEL,
        GWTC5_CONTAINMENT_INTERVAL_LEVEL, GWTC5_POISSON_CONFIDENCE_LEVEL,
        GWTC5_ADDITIONAL_POISSON_CONFIDENCE_LEVELS, GWTC5_RATE_COLUMNS,
        extract_lvk_detection_rates, load_lvk_detection_rates, _confidence_result_key,
        _normalize_lvk_detector_selection, _normalize_poisson_interval_kind,
        _poisson_confidence_levels, _poisson_limits_from_row, _poisson_rate_limits,
    )
    from .sample_plots import (
        SAMPLE_LABELS, LOG_SAMPLE_FIELDS, DEFAULT_SAMPLE_QUANTITIES,
        plot_quantity_distribution, plot_sample_distributions,
        plot_intrinsic_rate_distributions, _distribution_values, _pi_fraction_label,
    )
    from .style import line_background
else:
    from data_io import PROJECT_ROOT, INPUT_DIR, OUTPUT_DIR, FIGURES_DIR, OBSERVATION_DIR
    from detection_scan_summary import (
        detection_scan_coordinate, detection_summary_xi_rescale, is_detection_rate_field,
        read_detection_summary, rescale_detection_metadata, validate_detection_scan_metadata,
        validate_xi_rescale,
    )
    from lvk_rates import (
        GWTC5_CATALOG_PATH, GWTC5_LVK_RATE_PATH, GWTC5_OBSERVATION_DAYS,
        GWTC5_OBSERVATION_YEARS, GWTC5_H_ACTIVE_FRACTION, GWTC5_L_ACTIVE_FRACTION,
        GWTC5_HL_ACTIVE_FRACTION, GWTC5_H_ACTIVE_DAYS, GWTC5_L_ACTIVE_DAYS,
        GWTC5_HL_ACTIVE_DAYS, GWTC5_H_ACTIVE_YEARS, GWTC5_L_ACTIVE_YEARS,
        GWTC5_HL_ACTIVE_YEARS, GWTC5_DETECTOR_ACTIVE_FRACTIONS,
        GWTC5_DETECTOR_ACTIVE_YEARS, GWTC5_DETECTOR_SNR_PIPELINES,
        GWTC5_DETECTOR_SNR_LABELS, GWTC5_CATALOG_INTERVAL_LEVEL,
        GWTC5_CONTAINMENT_INTERVAL_LEVEL, GWTC5_POISSON_CONFIDENCE_LEVEL,
        GWTC5_ADDITIONAL_POISSON_CONFIDENCE_LEVELS, GWTC5_RATE_COLUMNS,
        extract_lvk_detection_rates, load_lvk_detection_rates, _confidence_result_key,
        _normalize_lvk_detector_selection, _normalize_poisson_interval_kind,
        _poisson_confidence_levels, _poisson_limits_from_row, _poisson_rate_limits,
    )
    from sample_plots import (
        SAMPLE_LABELS, LOG_SAMPLE_FIELDS, DEFAULT_SAMPLE_QUANTITIES,
        plot_quantity_distribution, plot_sample_distributions,
        plot_intrinsic_rate_distributions, _distribution_values, _pi_fraction_label,
    )
    from style import line_background


def annotate_lvk_exclusion(
    ax: Axes, field_label: str, probability: float | None = None, *,
    posterior_limits: Mapping[str, Mapping[str, Any]] | None = None, color: str = "C3",
    x: float = 1.1e-14, y: float = 5e-17, field_x: float | None = None, field_y: float | None = None,
    fontsize: float = 16,
) -> tuple:
    r"""Add the LLO annotation, channel title and comparison-bound labels.

    Args:
        ax (Axes): Existing axes in boson mass [eV] and inverse f [GeV^-1].
        field_label (str): LaTeX channel label, including its math delimiters.
        probability (float | None): One-sided posterior level used to draw this panel,
            e.g. 0.68 or 0.90. The existing figure abbreviation ``CL`` is kept;
            this helper neither computes limits nor assigns frequentist coverage.
        posterior_limits (Mapping | None): The same limits passed to the contour
            plot. Their common confidence level supplies the annotation, avoiding
            a separate notebook setting. An explicit probability must agree.
        color (str): Shared color for the four annotation lines.
        x (float): Left annotation coordinate in eV.
        y (float): Coordinate of the ``(this work)`` line in GeV^-1.
        field_x, field_y (float | None): Retained for call compatibility;
            the channel label is now the axes title, so these are unused.
        fontsize (float): Matplotlib font size in points.

    Returns:
        tuple: Seven Text artists: heading, probability, attribution, channel
            title, GW231123, X-rays and QCD axion. The first four share color;
            the comparison labels retain their own colors.
    """
    if posterior_limits is not None:
        levels = np.asarray([row["confidence_level"] for row in posterior_limits.values()], dtype=float)
        if not levels.size or not np.allclose(levels, levels[0], rtol=0, atol=1e-12):
            raise ValueError("posterior_limits must share one confidence level")
        if probability is not None and not np.isclose(probability, levels[0], rtol=0, atol=1e-12):
            raise ValueError("probability does not match posterior_limits confidence level")
        probability = float(levels[0])
    if probability is None or not np.isfinite(probability) or not 0 < probability < 1:
        raise ValueError("probability must be finite and between zero and one")
    common = dict(fontsize=fontsize, color=color)
    return (
        ax.text(x, 25*y, r"${\rm \bf LLO\ rate}$", rotation=18, **common),
        ax.text(x, 5*y, r"${\rm \bf %g\%%\ CL}$" % (100*probability),
                rotation=18, **common),
        ax.text(x, y, r"${\rm \bf (this\ work)}$", rotation=18, **common),
        # ax.text(1.5*x if field_x is None else field_x, y/5 if field_y is None else field_y, field_label,
        #         rotation=15, **common),
        ax.set_title( field_label,fontsize=1.2*fontsize,color=color),
        ax.text(1e-13/2, 1.1e-14, r"$\rm GW231123$", fontsize=20, color="C0", rotation=18),
        ax.text(1e-12/2, 5e-13, r"$\rm X\ rays$", fontsize=20, color="k", rotation=18),
        ax.text(1e-12/5, 2e-19*2/5, r"$\rm \bf QCD\ axion$", fontsize=20, color="gold", rotation=10.5,path_effects=line_background(2,"C1")),
        
    )


def _rescale_rate_cases(
    series_by_case: Mapping[Any, Mapping[str, Any]], xi_rescale: float = 1.0,
) -> dict[Any, dict[str, Any]]:
    """Copy model cases and apply one additional rate/uncertainty multiplier.

    R_new = s R_saved and SE_new = s SE_saved, with nonnegative
    s = xi_new/xi_saved for a change in the scatter enhancement. Both the
    intrinsic and detected rates are linear in xi by Khalaf et al. (arXiv:2609.12052v1),
    Eqs. (S57)-(S59).

    Coordinates, acceptances, and observational limits are never rescaled.
    Previously loaded cases receive no additional correction unless explicitly
    requested; their metadata keeps track of cumulative rescaling.
    """
    factor = validate_xi_rescale(xi_rescale)
    result = {}
    for label, data in series_by_case.items():
        copied = dict(data)
        if factor != 1.0:
            for field, values in data.items():
                base_field = field
                for suffix in ("_stderr", "_batch_std", "_std"):
                    if base_field.endswith(suffix):
                        base_field = base_field[:-len(suffix)]
                        break
                if is_detection_rate_field(base_field):
                    copied[field] = np.asarray(values, dtype=float) * factor
            copied["metadata"] = rescale_detection_metadata(
                dict(data.get("metadata") or {}), factor
            )
        result[label] = copied
    return result


CBOLD = "\33[1m"
CEND = "\33[0m"
CGREEN = CBOLD + "\33[32m"
CYELLOW = CBOLD + "\33[33m"
MARKER_COLLECTION = ["o", "x", "*", "D", "h", "s"]
EV_PER_GEV = 1.0e9
LAMBDA70_NORMALIZATION = 1.0e-70
DEFAULT_RATE_SERIES = (
    ("rate", r"${\rm total}$", "C0", "-"),
    ("e_rate", r"$e(10\,{\rm Hz})>0.03$", "C2", "--"),
    ("m1_gt20_rate", r"$M_1>20\,M_\odot$", "C1", "-."),
    ("m1_gt50_rate", r"$M_1>50\,M_\odot$", "C4", "-."),
    ("q_lt05_rate", r"$q<0.5$", "C5", ":"),
    ("q_lt03_rate", r"$q<0.3$", "C3", ":"),
    ("q_lt01_rate", r"$q<0.1$", "C6", ":"),
)
DEFAULT_RATE_LABELS = {
    field: label for field, label, _, _ in DEFAULT_RATE_SERIES
}
DEFAULT_RATE_LINESTYLES = {
    field: linestyle for field, _, _, linestyle in DEFAULT_RATE_SERIES
}
RATE_FIELD_ALIASES = {
    # Short notebook-facing names -> saved DetectionRateResult field names.
    "e_rate": "eccentric_rate",
    "e_rate_et": "eccentric_rate_et",
    "e_rate_merger": "eccentric_rate_merger",
    "e_acceptance": "eccentric_acceptance",
}
MODEL_RATE_DETECTOR_ALIASES = {
    "o4": "aLIGO_O4",
    "aligo": "aLIGO_O4",
    "aligo_o4": "aLIGO_O4",
    "et": "ET_D",
    "et_d": "ET_D",
    "et-d": "ET_D",
    "einstein_telescope_d": "ET_D",
}


def _normalize_model_rate_detector(detector: str | None) -> str:
    """Normalize the detector selecting a model detection-rate field."""

    if detector is None:
        return "aLIGO_O4"
    normalized = MODEL_RATE_DETECTOR_ALIASES.get(
        str(detector).strip().lower(), str(detector).strip()
    )
    if normalized not in {"aLIGO_O4", "ET_D"}:
        raise ValueError("rate_detector must be 'aLIGO_O4'/'O4' or 'ET_D'/'ET'")
    return normalized


def detection_summary_plot_style(
    style: Mapping[str, Any], summary_path: Path, *, target_xi: float,
) -> dict[str, Any]:
    """Copy plot options and normalize model rates to the target scatter factor."""
    return dict(style, xi_rescale=detection_summary_xi_rescale(summary_path, target_xi))


DEFAULT_EXCLUSION_PLANE_FIELDS = (
    ("m1_gt50_rate", r"$M_1>50\,M_\odot$", "C4", "-."),
    ("q_lt05_rate", r"$q<0.5$", "C5", "--"),
    ("q_lt03_rate", r"$q<0.3$", "C3", ":"),
    ("m1_gt50_q_lt03_rate", r"$q<0.3\ \&\ M_1>50\,M_\odot$", "C3", "-"),
)

DETECTION_RUN_DIR = OUTPUT_DIR / "rates" / "detection_run"
DETECTION_SUMMARY_PATH = OUTPUT_DIR / "rates" / "detection_scan_summary.npz"
CAPUTO_CONSTRAINT_PATTERN = "Caputo_*.csv"
XRAY_CONSTRAINT_PATTERN = "X_ray_*.csv"
QCD_AXION_LINE_PATH = OBSERVATION_DIR.joinpath("QCD_axion_line.csv")


def _resolve_detection_source(path: str | Path) -> Path:
    """Resolve a run directory or summary archive from notebooks and scripts."""

    candidate = Path(path).expanduser()
    if candidate.exists():
        return candidate
    if not candidate.is_absolute():
        module_candidate = INPUT_DIR / candidate
        if module_candidate.exists():
            return module_candidate
    return candidate


def _constraint_paths(
    paths: str | Path | Sequence[str | Path] | None,
    pattern: str,
) -> list[Path]:
    """Resolve optional external-constraint CSV paths.

    When ``paths`` is omitted, files are discovered next to this module using
    ``pattern``.  A string/path is treated as one file, not as a sequence of
    characters.
    """

    module_dir = OBSERVATION_DIR
    if paths is None:
        return sorted(module_dir.glob(pattern))
    if isinstance(paths, (str, Path)):
        candidate_paths = [paths]
    else:
        candidate_paths = list(paths)

    resolved: list[Path] = []
    for path in candidate_paths:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute() and not candidate.exists():
            module_candidate = module_dir / candidate
            if module_candidate.exists():
                candidate = module_candidate
        resolved.append(candidate)
    return resolved


def _load_constraint_curve(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a two-column ``(mu, 1/f)`` external-constraint CSV curve."""

    data = np.loadtxt(path, delimiter=",", comments="#")
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"{path} must contain at least two numeric columns")
    x = data[:, 0]
    y = data[:, 1]
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if np.count_nonzero(mask) < 2:
        raise ValueError(f"{path} does not contain at least two positive finite points")
    return x[mask], y[mask]


def _lambda70_from_mu_inv_f(
    mu_eV: np.ndarray | float,
    inv_f_GeV: np.ndarray | float,
) -> np.ndarray:
    r"""Dimensionless ``lambda70 = (mu/f)^2 / 1e-70``.

    lambda_70 = 10^70 (mu/f)^2 with mu and f in the same energy units.
    The plotting scale 10^70 is local; Khalaf et al. (arXiv:2609.12052v1)
    defines lambda in the unnumbered text of Suppl. Sec. I.2 before Eq. (S4a).

    ``mu`` is supplied in eV and ``f`` in GeV, so the ratio uses
    ``mu_eV / (f_GeV * 1e9)``.
    """

    return (
        (np.asarray(mu_eV, dtype=float) * np.asarray(inv_f_GeV, dtype=float) / EV_PER_GEV)
        ** 2
        / LAMBDA70_NORMALIZATION
    )


def _inv_f_from_lambda70(
    mu_reference_eV: float,
    lambda70: np.ndarray | float,
) -> np.ndarray:
    """Reference conversion from ``lambda70`` back to ``1/f`` in GeV^-1.

    1/f [GeV^-1] = 10^9 sqrt(10^-70 lambda_70) / mu[eV].
    This inverts the coupling defined in Khalaf et al. (arXiv:2609.12052v1),
    Suppl. Sec. I.2 before Eq. (S4a); 10^70 is the plotting convention.
    """

    if mu_reference_eV <= 0.0:
        raise ValueError("mu_reference_eV must be positive")
    return (
        EV_PER_GEV
        * np.sqrt(np.asarray(lambda70, dtype=float) * LAMBDA70_NORMALIZATION)
        / float(mu_reference_eV)
    )


def _lambda70_grid(mu_eV: np.ndarray, inv_f_GeV: np.ndarray) -> np.ndarray:
    """Return the 2D lambda70 coordinate for a ``mu`` by ``1/f`` grid.

    lambda_70 = 10^70 (mu/f)^2 with mu and f in the same energy units.
    The plotting scale 10^70 is local; Khalaf et al. (arXiv:2609.12052v1)
    defines lambda in the unnumbered text of Suppl. Sec. I.2 before Eq. (S4a).
    """

    return _lambda70_from_mu_inv_f(mu_eV[None, :], inv_f_GeV[:, None])


def _lambda70_limits_from_inv_f_limits(
    mu_eV: np.ndarray,
    inv_f_limits: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Convert an old ``1/f`` display range into a lambda70 envelope.

    lambda_70 = 10^70 (mu/f)^2 with mu and f in the same energy units.
    The plotting scale 10^70 is local; Khalaf et al. (arXiv:2609.12052v1)
    defines lambda in the unnumbered text of Suppl. Sec. I.2 before Eq. (S4a).
    """

    if inv_f_limits is None:
        return None
    mu = np.asarray(mu_eV, dtype=float)
    mu = mu[np.isfinite(mu) & (mu > 0.0)]
    if mu.size == 0:
        return None
    inv_f_low, inv_f_high = sorted(float(value) for value in inv_f_limits)
    return (
        float(_lambda70_from_mu_inv_f(np.min(mu), inv_f_low)),
        float(_lambda70_from_mu_inv_f(np.max(mu), inv_f_high)),
    )


def _validate_coupling_y_axis(y_axis: str) -> str:
    """Normalize the coupling-plane y-axis choice."""

    aliases = {
        "inv_f": "inv_f",
        "1/f": "inv_f",
        "one_over_f": "inv_f",
        "lambda70": "lambda70",
        "lambda_70": "lambda70",
    }
    normalized = aliases.get(str(y_axis))
    if normalized is None:
        raise ValueError("y_axis must be 'inv_f' or 'lambda70'")
    return normalized


def _coupling_y_label(y_axis: str) -> str:
    """Default y-axis label for a coupling-plane plot."""

    if _validate_coupling_y_axis(y_axis) == "lambda70":
        return r"$\lambda_{70}=(\mu/f)^2/10^{-70}$"
    return r"$1/f\ [{\rm GeV}^{-1}]$"


def _coupling_y_grid(
    mu_eV: np.ndarray,
    inv_f_GeV: np.ndarray,
    y_axis: str,
) -> np.ndarray:
    """Return 2D y coordinates for the requested coupling-plane y-axis.

    lambda_70 = 10^70 (mu/f)^2 with mu and f in the same energy units.
    The plotting scale 10^70 is local; Khalaf et al. (arXiv:2609.12052v1)
    defines lambda in the unnumbered text of Suppl. Sec. I.2 before Eq. (S4a).
    """

    if _validate_coupling_y_axis(y_axis) == "lambda70":
        return _lambda70_grid(mu_eV, inv_f_GeV)
    return np.broadcast_to(inv_f_GeV[:, None], (inv_f_GeV.size, mu_eV.size))


def _coupling_y_curve(
    mu_eV: np.ndarray,
    inv_f_GeV: np.ndarray,
    y_axis: str,
) -> np.ndarray:
    """Return curve y coordinates for CSV overlays.

    lambda_70 = 10^70 (mu/f)^2 with mu and f in the same energy units.
    The plotting scale 10^70 is local; Khalaf et al. (arXiv:2609.12052v1)
    defines lambda in the unnumbered text of Suppl. Sec. I.2 before Eq. (S4a).
    """

    if _validate_coupling_y_axis(y_axis) == "lambda70":
        return _lambda70_from_mu_inv_f(mu_eV, inv_f_GeV)
    return inv_f_GeV


def _coupling_axis_limits(
    mu_eV: np.ndarray,
    *,
    y_axis: str,
    inv_f_limits: tuple[float, float] | None = None,
    lambda70_limits: tuple[float, float] | None = None,
) -> tuple[float, float] | None:
    """Return y-axis limits for ``1/f`` or ``lambda70`` coupling plots."""

    if _validate_coupling_y_axis(y_axis) == "lambda70":
        if lambda70_limits is not None:
            return tuple(sorted((float(lambda70_limits[0]), float(lambda70_limits[1]))))
        return _lambda70_limits_from_inv_f_limits(mu_eV, inv_f_limits)
    if inv_f_limits is None:
        return None
    return tuple(sorted((float(inv_f_limits[0]), float(inv_f_limits[1]))))


def _log_tick_label(value: float) -> str:
    """Compact math-text label for positive logarithmic ticks."""

    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        return ""
    exponent = np.log10(value)
    rounded = int(np.round(exponent))
    if np.isclose(exponent, rounded, atol=1e-8):
        return rf"$10^{{{rounded}}}$"
    return f"{value:.1e}"


def _add_inv_f_secondary_axis(
    ax: Axes,
    *,
    mu_reference_eV: float | None = None,
    label: str = r"$1/f\ [{\rm GeV}^{-1}]$",
    label_kwargs: Mapping[str, Any] | None = None,
    tick_params_kwargs: Mapping[str, Any] | None = None,
) -> Axes | None:
    """Add a right-hand reference ``1/f`` axis to a lambda70 plot."""

    x_min, x_max = sorted(float(value) for value in ax.get_xlim())
    if mu_reference_eV is None:
        if x_min <= 0.0 or x_max <= 0.0:
            return None
        mu_reference_eV = float(np.sqrt(x_min * x_max))
    if mu_reference_eV <= 0.0:
        return None

    y_min, y_max = sorted(float(value) for value in ax.get_ylim())
    if y_min <= 0.0 or y_max <= 0.0:
        return None
    inv_f_min, inv_f_max = sorted(
        _inv_f_from_lambda70(mu_reference_eV, np.array([y_min, y_max]))
    )
    if not np.isfinite(inv_f_min) or not np.isfinite(inv_f_max) or inv_f_min <= 0.0:
        return None

    exp_min = int(np.ceil(np.log10(inv_f_min)))
    exp_max = int(np.floor(np.log10(inv_f_max)))
    if exp_max < exp_min:
        exponents = np.array([int(np.round(0.5 * (np.log10(inv_f_min) + np.log10(inv_f_max))))])
    else:
        exponents = np.arange(exp_min, exp_max + 1)
    if exponents.size > 8:
        stride = int(np.ceil(exponents.size / 8))
        exponents = exponents[::stride]
    inv_f_ticks = 10.0**exponents
    lambda_ticks = _lambda70_from_mu_inv_f(mu_reference_eV, inv_f_ticks)

    secondary = ax.twinx()
    secondary.set_yscale("log")
    secondary.set_ylim(ax.get_ylim())
    secondary.set_yticks(lambda_ticks)
    secondary.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: _log_tick_label(_inv_f_from_lambda70(mu_reference_eV, value)))
    )
    secondary.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    secondary.set_ylabel(label, **_merge_kwargs({"fontsize": 18}, label_kwargs))
    secondary.tick_params(
        axis="y",
        which="both",
        **_merge_kwargs({"direction": "in"}, tick_params_kwargs),
    )
    return secondary


def _extend_curve_to_lower_y(
    x: np.ndarray,
    y: np.ndarray,
    lower_y: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Add vertical end caps down to ``lower_y`` for filled exclusion bounds."""

    if lower_y is None or lower_y <= 0.0 or y.size < 2:
        return x, y
    if y[0] <= lower_y and y[-1] <= lower_y:
        return x, y
    return (
        np.r_[x[0], x, x[-1]],
        np.r_[lower_y, y, lower_y],
    )


def _extend_loglog_curve_to_xlim(
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrapolate a positive curve linearly in log-log space to ``xlim``."""

    if xlim is None or x.size < 2:
        return x, y
    x_min, x_max = sorted(float(value) for value in xlim)
    if x_min <= 0.0 or x_max <= 0.0:
        return x, y

    order = np.argsort(x)
    x_sorted = np.asarray(x[order], dtype=float)
    y_sorted = np.asarray(y[order], dtype=float)
    if np.any(x_sorted <= 0.0) or np.any(y_sorted <= 0.0):
        return x, y

    prepend_x: list[float] = []
    prepend_y: list[float] = []
    append_x: list[float] = []
    append_y: list[float] = []
    if x_min < x_sorted[0]:
        left_slope = np.log(y_sorted[1] / y_sorted[0]) / np.log(
            x_sorted[1] / x_sorted[0]
        )
        prepend_x.append(x_min)
        prepend_y.append(y_sorted[0] * (x_min / x_sorted[0]) ** left_slope)
    if x_max > x_sorted[-1]:
        right_slope = np.log(y_sorted[-1] / y_sorted[-2]) / np.log(
            x_sorted[-1] / x_sorted[-2]
        )
        append_x.append(x_max)
        append_y.append(y_sorted[-1] * (x_max / x_sorted[-1]) ** right_slope)
    return (
        np.r_[prepend_x, x_sorted, append_x],
        np.r_[prepend_y, y_sorted, append_y],
    )


def _artist_kwargs(
    defaults: Mapping[str, Any],
    updates: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Merge Matplotlib artist defaults with optional user overrides."""

    merged = _merge_kwargs(defaults, updates)
    merged.setdefault("label", "_nolegend_")
    return merged


def _merge_kwargs(
    defaults: Mapping[str, Any],
    updates: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Merge default keyword arguments with optional user overrides."""

    merged = dict(defaults)
    if updates is not None:
        merged.update(dict(updates))
    return merged


def _pop_show_flag(
    kwargs: Mapping[str, Any],
    default: bool,
) -> tuple[bool, dict[str, Any]]:
    """Return a plotting on/off flag from kwargs without passing it onward."""

    cleaned = dict(kwargs)
    show = bool(cleaned.pop("show", default))
    return show, cleaned


def _field_plot_style(
    field: str,
    default_color: Any,
    *,
    field_colors: Mapping[str, Any] | None = None,
    field_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve per-rate-field plotting style overrides."""

    style: dict[str, Any] = {"color": default_color}
    if field_colors is not None and field in field_colors:
        style["color"] = field_colors[field]
    if field_kwargs is not None and field in field_kwargs:
        style.update(dict(field_kwargs[field]))
    return style


def _draw_constraint_curves(
    ax: Axes,
    paths: Sequence[str | Path],
    *,
    line_kwargs: Mapping[str, Any] | None = None,
    fill_kwargs: Mapping[str, Any] | None = None,
    fill: bool = True,
    extend_to_lower_y: float | None = None,
    extend_to_lower_plot_y: float | None = None,
    extend_loglog_to_xlim: tuple[float, float] | None = None,
    y_transform: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> None:
    """Draw unlabeled external-constraint curves on an existing axis."""

    line_style = _artist_kwargs({}, line_kwargs)
    fill_style = _artist_kwargs({"linewidth": 0.0}, fill_kwargs)
    for path in paths:
        x, y = _load_constraint_curve(path)
        x, y = _extend_loglog_curve_to_xlim(x, y, extend_loglog_to_xlim)
        x, y = _extend_curve_to_lower_y(x, y, extend_to_lower_y)
        y_plot = y if y_transform is None else y_transform(x, y)
        x, y_plot = _extend_curve_to_lower_y(x, y_plot, extend_to_lower_plot_y)
        if fill and fill_kwargs is not None and x.size >= 3:
            ax.fill(x, y_plot, **fill_style)
        ax.plot(x, y_plot, **line_style)


@dataclass(frozen=True)
class RatePlotResult:
    """Container returned by rate-comparison plots.

    Iterating over this object yields ``(figure, axes)`` for compatibility with
    older ``fig, axes = plot_...`` call sites.  The LVK count-statistics table is
    available as ``lvk_limits``.
    """

    figure: Figure
    axes: np.ndarray
    lvk_limits: dict[str, dict[str, Any]]
    exclusions: dict[str, dict[str, Any]]

    def __iter__(self):
        """Yield ``(figure, axes)`` for backward-compatible unpacking.

        Documentation notes:
        Returns:
            Iterator[Any]: Result produced by ``__iter__``.
        """

        yield self.figure
        yield self.axes


@dataclass(frozen=True)
class ExclusionPlanePlotResult:
    """Container returned by LVK exclusion-plane plots."""

    figure: Figure
    axes: np.ndarray
    lvk_limits: dict[str, dict[str, Any]]
    exclusions: dict[str, dict[str, Any]]
    series_by_case: dict[str, dict[str, Any]]

    def __iter__(self):
        """Yield ``(figure, axes)`` for convenient unpacking.

        Documentation notes:
        Returns:
            Iterator[Any]: Result produced by ``__iter__``.
        """

        yield self.figure
        yield self.axes


def _lvk_detector_selection_list(
    detector_selection: str | Sequence[str] | None,
) -> list[str | None]:
    """Normalize one or more LVK detector selections for plotting."""

    if detector_selection is None or isinstance(detector_selection, str):
        return [_normalize_lvk_detector_selection(detector_selection)]
    selections = [_normalize_lvk_detector_selection(item) for item in detector_selection]
    if not selections:
        return [None]
    unique: list[str | None] = []
    for selection in selections:
        if selection not in unique:
            unique.append(selection)
    return unique


def _case_beta_value(data: Mapping[str, Any]) -> float | None:
    """Return the numeric beta value stored in case metadata, when available."""

    beta = _first_setup_value(data, ("beta", "BH_beta", "mass_beta"))
    try:
        return float(beta)
    except (TypeError, ValueError):
        return None


def _beta_linewidth_map(
    cases: Sequence[tuple[str, Mapping[str, Any]]],
    base_linewidth: float,
    overrides: Mapping[float | int | str | None, float] | None = None,
) -> dict[float | None, float]:
    """Map beta values to line widths while keeping one width per beta."""

    betas: list[float | None] = []
    for _, data in cases:
        beta = _case_beta_value(data)
        if beta not in betas:
            betas.append(beta)
    finite_betas = sorted(beta for beta in betas if beta is not None)
    ordered_betas = finite_betas + ([None] if None in betas else [])
    if len(ordered_betas) <= 1:
        widths = {ordered_betas[0] if ordered_betas else None: base_linewidth}
    else:
        widths = {
            beta: base_linewidth * (0.75 + 0.5 * index / (len(ordered_betas) - 1))
            for index, beta in enumerate(ordered_betas)
        }
    if overrides:
        normalized_overrides: dict[float | None, float] = {}
        for beta, width in overrides.items():
            normalized_beta = None if beta is None else float(beta)
            normalized_width = float(width)
            if normalized_width <= 0.0:
                raise ValueError("beta_linewidths entries must be positive")
            normalized_overrides[normalized_beta] = normalized_width
        widths.update(
            {
                beta: normalized_overrides[beta]
                for beta in widths
                if beta in normalized_overrides
            }
        )
    return widths


def _lvk_detector_result_key(field: str, detector_selection: str | None, *, multi: bool) -> str:
    """Return a stable result key for a field/detector LVK overlay."""

    if not multi:
        return field
    return f"{field}_{detector_selection or 'all'}"


def _lvk_reference_linestyle(
    base_linestyle: Any,
    detector_selection: str | None,
    index: int,
    *,
    multi: bool,
) -> Any:
    """Choose an LVK reference linestyle, distinguishing detector selections."""

    if not multi:
        return base_linestyle
    detector_styles = {
        "H": "--",
        "L": "-",
        "HL": ":",
        None: "-",
    }
    fallback_styles = ("-", "--", "-.", ":")
    return detector_styles.get(detector_selection, fallback_styles[index % len(fallback_styles)])


def _detector_linestyle_map(
    detectors: Sequence[str | None],
    styles: Mapping[str | None, Any] | Sequence[Any] | None,
) -> dict[str | None, Any]:
    """Return explicit detector-to-linestyle overrides."""

    if styles is None:
        return {}
    if isinstance(styles, Mapping):
        return {
            _normalize_lvk_detector_selection(detector): linestyle
            for detector, linestyle in styles.items()
        }
    if not styles:
        raise ValueError("detector_linestyles cannot be empty")
    return {
        detector: styles[index % len(styles)]
        for index, detector in enumerate(detectors)
    }


def _beta_linestyle_map(
    cases: Sequence[tuple[str, Mapping[str, Any]]],
    styles: Mapping[float | int | str | None, Any] | Sequence[Any] | None,
) -> dict[float | None, Any]:
    """Return explicit beta-to-linestyle overrides."""

    if styles is None:
        return {}
    betas: list[float | None] = []
    for _, data in cases:
        beta = _case_beta_value(data)
        if beta not in betas:
            betas.append(beta)
    finite_betas = sorted(beta for beta in betas if beta is not None)
    ordered_betas = finite_betas + ([None] if None in betas else [])
    if isinstance(styles, Mapping):
        normalized_styles = {
            None if beta is None else float(beta): linestyle
            for beta, linestyle in styles.items()
        }
        return {
            beta: normalized_styles[beta]
            for beta in ordered_betas
            if beta in normalized_styles
        }
    if not styles:
        raise ValueError("beta_linestyles cannot be empty")
    return {
        beta: styles[index % len(styles)]
        for index, beta in enumerate(ordered_betas)
    }


def _lvk_detector_display_label(detector_selection: Any) -> str | None:
    """Return a plot-label detector name for LVK active-time selections."""

    detector = _normalize_lvk_detector_selection(detector_selection)
    if detector == "H":
        return r"{\rm LHO}"
    if detector == "L":
        return r"{\rm LLO}"
    if detector == "HL":
        return r"{\rm LHO}+{\rm LLO}"
    return None


def _lvk_label(label: str, rate_row: Mapping[str, Any] | None = None) -> str:
    """Prefix a rate label with the LVK count-selection criterion.

    Documentation notes:
    Parameters:
        label (str): Label used by this routine.
        rate_row (Mapping[str, Any] | None): Rate row used by this routine.
    Returns:
        str: Result produced by ``_lvk_label``.
    """

    label_text = str(label)
    if label_text.startswith("$") and label_text.endswith("$"):
        label_text = label_text[1:-1]
    detector = None
    if rate_row is not None:
        detector = _lvk_detector_display_label(rate_row.get("detector_selection"))
    if rate_row is not None and rate_row.get("_limit_method") == "poisson_count":
        detector_label = detector or r"{\rm LVK}"
        return rf"${detector_label}\;{{\rm Poisson}}\;{label_text}$"
    if detector:
        return rf"${detector}\;{label_text}$"
    if rate_row is not None and rate_row.get("_limit_method") == "posterior_count_mixture":
        return rf"${{\rm LLO\ posterior\ median}}\;{label_text}$"
    return rf"${{\rm LLO}}\;{label_text}$"


def _lvk_upper_limit_label(
    label: str, rate_row: Mapping[str, Any] | None = None
) -> str:
    """Label a one-sided LVK count upper limit.

    Documentation notes:
    Parameters:
        label (str): Label used by this routine.
        rate_row (Mapping[str, Any] | None): Rate row used by this routine.
    Returns:
        str: Result produced by ``_lvk_upper_limit_label``.
    """

    if rate_row is None:
        return f"$\\rm LVK$ {label} upper limit"
    confidence_level = float(
        rate_row.get("confidence_level", rate_row.get("poisson_confidence_level", GWTC5_POISSON_CONFIDENCE_LEVEL))
    )
    base = _lvk_label(label, rate_row).replace(r"\ median", "")
    return base + rf" $({100 * confidence_level:g}\%\ {{\rm UL}})$"

def _metadata_parameters(data: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the most likely parameter metadata dictionary for a rate case.

    Documentation notes:
    Parameters:
        data (Mapping[str, Any]): Data used by this routine.
    Returns:
        Mapping[str, Any]: Result produced by ``_metadata_parameters``.
    """

    metadata = data.get("metadata", {}) if isinstance(data, Mapping) else {}
    if isinstance(metadata, Mapping):
        parameters = metadata.get("parameters", metadata)
        if isinstance(parameters, Mapping):
            return parameters
    parameters = data.get("parameters", {}) if isinstance(data, Mapping) else {}
    return parameters if isinstance(parameters, Mapping) else {}


def _first_setup_value(
    data: Mapping[str, Any],
    names: Sequence[str],
    default: Any = None,
) -> Any:
    """Find a setup value in case data or nested metadata parameters.

    Documentation notes:
    Parameters:
        data (Mapping[str, Any]): Data used by this routine.
        names (Sequence[str]): Names used by this routine.
        default (Any): Default used by this routine.
    Returns:
        Any: Result produced by ``_first_setup_value``.
    """

    for source in (data, _metadata_parameters(data)):
        for name in names:
            if isinstance(source, Mapping) and name in source:
                return source[name]
    return default


def _format_setup_value(value: Any) -> str:
    """Format scalar or small-array setup metadata compactly.

    Documentation notes:
    Parameters:
        value (Any): Value used by this routine.
    Returns:
        str: Result produced by ``_format_setup_value``.
    """

    if value is None:
        return "?"
    array = np.asarray(value)
    if array.ndim == 0:
        item = array.item()
        if isinstance(item, float):
            return f"{item:g}"
        return str(item)
    if array.size <= 4:
        return "[" + ", ".join(_format_setup_value(item) for item in array.flat) + "]"
    return f"array(shape={array.shape})"


def _compact_age_label(value: Any) -> str:
    """Format BH-age metadata for concise terminal output.

    Documentation notes:
    Parameters:
        value (Any): Value used by this routine.
    Returns:
        str: Result produced by ``_compact_age_label``.
    """

    text = _format_setup_value(value)
    if text == "?":
        return text
    return text.replace("loguniform", "log_uniform")


def _setup_description(
    case_label: str,
    data: Mapping[str, Any],
    *,
    f_value: float | None = None,
) -> str:
    """Describe the population setup for an exclusion print line.

    Documentation notes:
    Parameters:
        case_label (str): Case label used by this routine.
        data (Mapping[str, Any]): Data used by this routine.
        f_value (float | None): F value used by this routine.
    Returns:
        str: Result produced by ``_setup_description``.
    """

    mbh_min = _first_setup_value(data, ("MBH_MIN", "mbh_min", "M_BH_min"))
    mbh_max = _first_setup_value(data, ("MBH_MAX", "mbh_max", "M_BH_max"))
    beta = _first_setup_value(data, ("beta", "BH_beta", "mass_beta"))
    age = _first_setup_value(
        data,
        (
            "BH_age_distribution_tag",
            "BH_age_distribution",
            "bh_age_distribution",
            "BH_age_model",
            "tBH",
            "t_BH",
            "tBH_distribution",
        ),
    )
    xi_min = _first_setup_value(data, ("Xi_min", "xi_min", "chi_min"))
    xi_max = _first_setup_value(data, ("Xi_max", "xi_max", "chi_max"))
    chi = _first_setup_value(
        data,
        ("chi_distribution", "Xi_distribution", "spin_distribution"),
    )
    if chi is None and xi_min is not None and xi_max is not None:
        chi = f"Xi=[{_format_setup_value(xi_min)}, {_format_setup_value(xi_max)}]"
    elif chi is None:
        chi = _first_setup_value(data, ("integrate_spins", "chi_initial", "Xi"))

    parts = []
    if mbh_max is not None:
        parts.append(f"mbhmax={_format_setup_value(mbh_max)}")
    elif mbh_min is not None:
        parts.append(f"mbhmin={_format_setup_value(mbh_min)}")
    if beta is not None:
        parts.append(f"beta={_format_setup_value(beta)}")
    if f_value is not None:
        parts.append(rf"f={f_value:.3g} GeV")
    else:
        f_meta = _first_setup_value(data, ("f_GeV", "f", "self_interaction_f_GeV"))
        if f_meta is not None:
            parts.append(f"f={_format_setup_value(f_meta)} GeV")
    if age is not None:
        parts.append(f"tBH={_compact_age_label(age)}")
    if chi is not None:
        parts.append(f"chi={_format_setup_value(chi)}")
    if parts:
        return ", ".join(parts)
    return f"case={case_label}"


def _mu_exclusion_intervals(mus: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Group contiguous true grid points into mu intervals.

    Documentation notes:
    Parameters:
        mus (np.ndarray): Mus used by this routine.
        mask (np.ndarray): Mask used by this routine.
    Returns:
        list[tuple[float, float]]: Result produced by ``_mu_exclusion_intervals``.
    """

    mus = np.asarray(mus, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if mus.ndim != 1:
        raise ValueError("mus must be one-dimensional for interval formatting")
    if mask.shape != mus.shape:
        raise ValueError(f"mask has shape {mask.shape}; expected {mus.shape}")
    true_indices = np.flatnonzero(mask)
    if true_indices.size == 0:
        return []
    split_points = np.where(np.diff(true_indices) > 1)[0] + 1
    intervals = []
    for group in np.split(true_indices, split_points):
        intervals.append((float(mus[group[0]]), float(mus[group[-1]])))
    return intervals


def _format_mu_intervals(intervals: Sequence[tuple[float, float]]) -> str:
    """Format mu intervals for terminal output.

    Documentation notes:
    Parameters:
        intervals (Sequence[tuple[float, float]]): Intervals used by this routine.
    Returns:
        str: Result produced by ``_format_mu_intervals``.
    """

    if not intervals:
        return "none"
    formatted = []
    for lo, hi in intervals:
        if np.isclose(lo, hi, rtol=1e-12, atol=0.0):
            formatted.append(f"{lo:.3g}")
        else:
            formatted.append(f"[{lo:.3g}, {hi:.3g}]")
    return ", ".join(formatted)


def _print_interval_line(text: str, *, has_interval: bool) -> None:
    """Print an exclusion interval line, coloring only actual exclusions.

    Documentation notes:
    Parameters:
        text (str): Text used by this routine.
        has_interval (bool): Has interval used by this routine.
    Returns:
        None: The routine is executed for its side effects.
    """

    if has_interval:
        print(CGREEN + text + CEND)
    else:
        print(text)


def _print_excluded_mu_intervals(
    case_label: str,
    field: str,
    summary: Mapping[str, Any],
    data: Mapping[str, Any],
) -> None:
    """Print excluded mu intervals in green for one case/field.

    Documentation notes:
    Parameters:
        case_label (str): Case label used by this routine.
        field (str): Field used by this routine.
        summary (Mapping[str, Any]): Summary used by this routine.
        data (Mapping[str, Any]): Data used by this routine.
    Returns:
        None: The routine is executed for its side effects.
    """

    mus = np.asarray(summary["mus"], dtype=float)
    excluded = np.asarray(summary["excluded"], dtype=bool)
    conservative = np.asarray(summary["excluded_conservative"], dtype=bool)
    fs = summary.get("fs_GeV")

    if fs is None or excluded.ndim == 1:
        setup = _setup_description(case_label, data)
        raw_intervals = _format_mu_intervals(_mu_exclusion_intervals(mus, excluded))
        cons_intervals = _format_mu_intervals(
            _mu_exclusion_intervals(mus, conservative)
        )
        _print_interval_line(
            f"    excluded mu intervals | {field} | {setup} | "
            f"raw={raw_intervals}; conservative={cons_intervals}",
            has_interval=raw_intervals != "none" or cons_intervals != "none",
        )
        return

    fs = np.asarray(fs, dtype=float)
    if excluded.shape != (fs.size, mus.size):
        return
    for index, f_value in enumerate(fs):
        raw_intervals = _format_mu_intervals(
            _mu_exclusion_intervals(mus, excluded[index])
        )
        cons_intervals = _format_mu_intervals(
            _mu_exclusion_intervals(mus, conservative[index])
        )
        if raw_intervals == "none" and cons_intervals == "none":
            continue
        setup = _setup_description(case_label, data, f_value=float(f_value))
        _print_interval_line(
            f"    excluded mu intervals | {field} | {setup} | "
            f"raw={raw_intervals}; conservative={cons_intervals}",
            has_interval=True,
        )


def _print_lvk_exclusion_limits(
    lvk_limits: Mapping[str, Mapping[str, Any]],
    exclusions: Mapping[str, Mapping[str, Any]],
    case_data: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    poisson_confidence_level: float | Sequence[float] | None = None,
) -> None:
    """Print the LVK count-statistics limits used by the plot.

    Documentation notes:
    Parameters:
        lvk_limits (Mapping[str, Mapping[str, Any]]): Lvk limits used by this routine.
        exclusions (Mapping[str, Mapping[str, Any]]): Exclusions used by this routine.
        case_data (Mapping[str, Mapping[str, Any]] | None): Case data used by this routine.
    Returns:
        None: The routine is executed for its side effects.
    """

    if not lvk_limits:
        return
    first = next(iter(lvk_limits.values()))
    posterior_rows = {field: row for field, row in lvk_limits.items()
                      if row.get("_limit_method") == "posterior_count_mixture"}
    count_rows = {field: row for field, row in lvk_limits.items()
                  if field not in posterior_rows}
    if posterior_rows and count_rows:
        # Each method has different count and interval metadata.
        _print_lvk_exclusion_limits(posterior_rows, {},
                                   poisson_confidence_level=poisson_confidence_level)
        _print_lvk_exclusion_limits(count_rows, {},
                                   poisson_confidence_level=poisson_confidence_level)
    elif posterior_rows:
        print("Posterior count-mixture rate limits (supplied by the notebook):")
        for field, row in lvk_limits.items():
            for level in _poisson_confidence_levels(poisson_confidence_level):
                limits = _poisson_limits_from_row(row, level)
                confidence = limits["poisson_confidence_level"]
                print(
                    f"  {field}: E[N]={row['expected_count']:.6g}, "
                    f"SD[N]={row['count_sd']:.6g}, "
                    f"T={row['tobs_yr']:.6g} yr, median R={row['rate_yr']:.6g}/yr, "
                    f"central {100.0 * confidence:g}%=[{row['rate_lower_yr']:.6g}, "
                    f"{row['rate_upper_yr']:.6g}]/yr, "
                    f"one-sided upper={row['upper_limit_yr']:.6g}/yr"
                )
    else:
        first = next(iter(lvk_limits.values()))
        snr_threshold = float(first.get("snr_threshold", 8.0))
        containment_level = float(
            first.get("containment_interval_level", GWTC5_CONTAINMENT_INTERVAL_LEVEL)
        )
        requested_levels = _poisson_confidence_levels(poisson_confidence_level)
        confidence_levels = tuple(
            _poisson_limits_from_row(first, level)["poisson_confidence_level"]
            for level in requested_levels
        )
        confidence_text = ", ".join(f"{100.0 * level:g}%" for level in confidence_levels)
        if first.get("_limit_method") == "poisson_count":
            print(f"Exact Poisson limits from supplied counts (CL={confidence_text}):")
        else:
            print(
                "LVK exclusion limits "
                f"(SNR >= {snr_threshold:g}, {100.0 * containment_level:g}% CI contained, "
                f"Poisson CL={confidence_text}):"
            )
        print(
            "  central = two-sided exact Poisson interval; "
            "upper = one-sided Poisson upper limit used for exclusions."
        )
        for field, row in lvk_limits.items():
            category = row.get("category", field)
            for requested_level in requested_levels:
                limits = _poisson_limits_from_row(row, requested_level)
                confidence_level = limits["poisson_confidence_level"]
                print(
                    f"  {field} [{category}]: N={int(row['count'])}, "
                    f"R={float(row['rate_yr']):.3g}/yr, "
                    f"central {100.0 * confidence_level:g}%=["
                    f"{limits['poisson_rate_lower_yr']:.3g}, "
                    f"{limits['poisson_rate_upper_yr']:.3g}]/yr, "
                    f"upper={limits['poisson_rate_upper_limit_yr']:.3g}/yr"
                )

    for case_label, case_exclusions in exclusions.items():
        if not case_exclusions:
            continue
        print(CYELLOW + f"  Excluded grid points for {case_label}:" + CEND)
        for field, summary in case_exclusions.items():
            excluded = np.asarray(summary["excluded"], dtype=bool)
            conservative = np.asarray(summary["excluded_conservative"], dtype=bool)
            total = excluded.size
            print(
                f"    {field}: {int(np.count_nonzero(excluded))}/{total} "
                f"raw, {int(np.count_nonzero(conservative))}/{total} conservative"
            )
            data = case_data.get(case_label, {}) if case_data is not None else {}
            _print_excluded_mu_intervals(case_label, field, summary, data)


def _add_lvk_rate_reference(
    ax: Axes,
    lvk_row: Mapping[str, Any],
    label: str,
    color: Any,
    linestyle: str = "-",
    *,
    add_to_legend: Callable[[Any, str], None] | None = None,
    poisson_confidence_level: float | None = None,
    poisson_interval_kind: str = "central",
    band_alpha: float = 0.01,
    band_edge_linestyle: Any | None = None,
    draw_rate_line: bool = True,
    label_interval: bool = False,
    boundary_linewidth: float = 0.8,
) -> None:
    """Draw the LVK observed rate and selected exact Poisson region.

    ``central`` shades the two-sided exact interval. ``upper_limit`` shades
    the visible part of the allowed rate region below the one-sided upper
    limit; its lower edge is merely the current positive plot floor and is
    therefore not outlined.

    Documentation notes:
    Parameters:
        ax (Axes): Ax used by this routine.
        lvk_row (Mapping[str, Any]): Lvk row used by this routine.
        label (str): Label used by this routine.
        color (Any): Color used by this routine.
        linestyle (str): Linestyle used by this routine.
        add_to_legend (Callable[[Any, str], None] | None): Add to legend used by this routine.
    Returns:
        None: Result produced by ``_add_lvk_rate_reference``.
    """

    lvk_rate = float(lvk_row["rate_yr"])
    limits = _poisson_limits_from_row(lvk_row, poisson_confidence_level)
    interval_kind = _normalize_poisson_interval_kind(poisson_interval_kind)
    upper_limit = limits["poisson_rate_upper_limit_yr"]
    tiny = np.finfo(float).tiny
    if interval_kind == "central":
        lower = limits["poisson_rate_lower_yr"]
        upper = limits["poisson_rate_upper_yr"]
        draw_lower_edge = True
    else:
        lower = float(ax.get_ylim()[0])
        if lower <= 0.0:
            line_y = [
                np.asarray(line.get_ydata(), dtype=float).ravel()
                for line in ax.lines
                if np.asarray(line.get_ydata()).size
            ]
            positive_y = np.concatenate(line_y) if line_y else np.empty(0)
            positive_y = positive_y[np.isfinite(positive_y) & (positive_y > 0.0)]
            lower = (
                0.8 * float(np.min(positive_y))
                if positive_y.size
                else 0.01 * upper_limit
            )
        upper = upper_limit
        if lower >= upper:
            # Ensure an upper limit below every model point still has a visible
            # allowed region.  Freezing this new positive lower limit also
            # makes the shaded region reach the final log-axis display floor.
            lower = max(0.5 * upper, tiny)
            current_upper = float(ax.get_ylim()[1])
            if current_upper > lower:
                ax.set_ylim(bottom=lower, top=current_upper)
        draw_lower_edge = False
    if upper > 0.0:
        band_lower = min(max(lower, tiny), upper)
        ax.axhspan(
            band_lower,
            upper,
            color=color,
            alpha=band_alpha,
            linewidth=0.0,
        )
        edges = (band_lower, upper) if draw_lower_edge else (upper,)
        for edge in edges:
            border = ax.axhline(
                edge,
                color=color,
                linestyle=(
                    linestyle
                    if band_edge_linestyle is None
                    else band_edge_linestyle
                ),
                linewidth=boundary_linewidth,
                alpha=0.55,
                label="_nolegend_",
            )
            if label_interval and edge == upper:
                row_label = dict(lvk_row, confidence_level=limits["poisson_confidence_level"])
                interval_label = _lvk_upper_limit_label(label, row_label)
                if interval_kind == "central":
                    interval_label = interval_label.replace(r"UL", r"CI")
                border.set_label(interval_label)
                if add_to_legend is not None:
                    add_to_legend(border, interval_label)
    if draw_rate_line and lvk_rate > 0.0:
        line = ax.axhline(
            lvk_rate,
            color=color,
            linestyle=linestyle,
            linewidth=2.5,
            alpha=1,
            label=_lvk_label(label, lvk_row),
        )
        if add_to_legend is not None:
            add_to_legend(line, _lvk_label(label, lvk_row))
    elif draw_rate_line and upper_limit > 0.0:
        line = ax.axhline(
            upper_limit,
            color=color,
            linestyle=linestyle,
            linewidth=2.5,
            alpha=1,
            label=_lvk_upper_limit_label(label, lvk_row),
        )
        if add_to_legend is not None:
            add_to_legend(line, _lvk_upper_limit_label(label, lvk_row))


def _exclusion_summary(
    coordinates: Mapping[str, np.ndarray],
    model_rate: np.ndarray,
    model_stderr: np.ndarray | None,
    lvk_row: Mapping[str, Any],
    *,
    poisson_confidence_level: float | None = None,
) -> dict[str, Any]:
    """Return model-vs-LVK exclusion masks for one plotted rate field.

    At each grid point, excluded = (R_model > R_upper). With a Monte Carlo
    standard error, the conservative flag tests R_model - Phi^(-1)(p) SE >
    R_upper. This is the project's crossing diagnostic for the cut rate in
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S67); Eq. (S68) supplies the fixed-count
    upper bound. Posterior-mixture limits can also be supplied.
    """

    limits = _poisson_limits_from_row(lvk_row, poisson_confidence_level)
    confidence_level = limits["poisson_confidence_level"]
    upper_limit = limits["poisson_rate_upper_limit_yr"]
    excluded = np.asarray(model_rate, dtype=float) > upper_limit
    conservative_excluded = excluded
    if model_stderr is not None:
        one_sided_z = NormalDist().inv_cdf(confidence_level)
        conservative_excluded = (
            np.asarray(model_rate, dtype=float)
            - one_sided_z * np.asarray(model_stderr, dtype=float)
            > upper_limit
        )

    return {
        **{key: np.asarray(value, dtype=float).copy() for key, value in coordinates.items()},
        "model_rate_yr": np.asarray(model_rate, dtype=float).copy(),
        "model_stderr_yr": (
            None if model_stderr is None else np.asarray(model_stderr, dtype=float).copy()
        ),
        "lvk_count": (
            None if lvk_row.get("_limit_method") == "posterior_count_mixture"
            else int(lvk_row["count"])
        ),
        **({
            "lvk_expected_count": float(lvk_row["expected_count"]),
            "lvk_count_sd": float(lvk_row["count_sd"]),
            "lvk_limit_method": "posterior_count_mixture",
        } if lvk_row.get("_limit_method") == "posterior_count_mixture" else {}),
        "lvk_rate_yr": float(lvk_row["rate_yr"]),
        "lvk_rate_lower_yr": limits["poisson_rate_lower_yr"],
        "lvk_rate_upper_yr": limits["poisson_rate_upper_yr"],
        "lvk_rate_upper_limit_yr": upper_limit,
        "confidence_level": confidence_level,
        "excluded": excluded,
        "excluded_conservative": conservative_excluded,
    }


def _matches_numeric_filter(value: Any, allowed: Sequence[float] | None) -> bool:
    """Return whether a numeric metadata value passes an optional filter.

    Documentation notes:
    Parameters:
        value (Any): Value used by this routine.
        allowed (Sequence[float] | None): Allowed used by this routine.
    Returns:
        bool: Result produced by ``_matches_numeric_filter``.
    """

    if allowed is None:
        return True
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return any(np.isclose(numeric, float(candidate), rtol=1e-10, atol=0.0) for candidate in allowed)


def _bh_age_distribution_tag(parameters: Mapping[str, Any]) -> str | None:
    """Return a compact BH-age distribution tag from run metadata.

    Documentation notes:
    Parameters:
        parameters (Mapping[str, Any]): Parameters used by this routine.
    Returns:
        str | None: Result produced by ``_bh_age_distribution_tag``.
    """

    existing = parameters.get("BH_age_distribution_tag")
    if existing is not None:
        return str(existing)
    distribution = parameters.get("BH_age_distribution")
    if distribution is None:
        return None
    fixed_age = float(parameters.get("BH_age_yr", 1e9))
    min_age = float(parameters.get("BH_age_min_yr", 1e8))
    max_age = float(parameters.get("BH_age_max_yr", 1e10))
    if int(distribution) == 0:
        tag = f"fixed_{fixed_age:.0e}yr"
    elif int(distribution) == 2:
        tag = f"loguniform_{min_age:.0e}_{max_age:.0e}yr"
    else:
        tag = f"uniform_{min_age:.0e}_{max_age:.0e}yr"
    return tag.replace("+", "")


def _scan_label_value(value: float) -> str:
    """Use a round-trippable float label, with no decimal point on integers."""
    return repr(float(value)).removesuffix(".0")


def _case_label_from_parameters(parameters: Mapping[str, Any]) -> str:
    """Build a stable panel label for a BH-population configuration.

    Documentation notes:
    Parameters:
        parameters (Mapping[str, Any]): Parameters used by this routine.
    Returns:
        str: Result produced by ``_case_label_from_parameters``.
    """

    mbh_max = _scan_label_value(parameters["MBH_MAX"])
    beta = _scan_label_value(parameters["beta"])
    return rf"$M_{{\rm max}}={mbh_max}\,M_\odot,\ \beta={beta}$"


def _field_spec_triples(
    fields: Sequence[tuple[str, str, str] | tuple[str, str, str, str]],
) -> tuple[tuple[str, str, str], ...]:
    """Normalize rate field specs to ``(field, label, color)`` triples.

    Documentation notes:
    Parameters:
        fields (Sequence[tuple[str, str, str] | tuple[str, str, str, str]]): Fields used by this routine.
    Returns:
        tuple[tuple[str, str, str], ...]: Result produced by ``_field_spec_triples``.
    """

    # Accept both the documented form
    #     fields=(("m1_gt50_rate", label, color, linestyle),)
    # and the common shorthand
    #     fields=("m1_gt50_rate", label, color, linestyle)
    # which happens when one writes ``fields=(DEFAULT_EXCLUSION_PLANE_FIELDS[0])``
    # instead of the one-element tuple ``fields=(DEFAULT_EXCLUSION_PLANE_FIELDS[0],)``.
    if fields and isinstance(fields[0], str):
        fields = (fields,)  # type: ignore[assignment]

    triples = []
    for spec in fields:
        if len(spec) < 3:
            raise ValueError("field specs must contain at least field, label, and color")
        triples.append((spec[0], spec[1], spec[2]))
    return tuple(triples)


def _rate_field_indices(
    rate_fields: Sequence[str],
    requested_fields: Sequence[str],
    metadata: Mapping[str, Any],
    source: Path,
    rate_detector: str | None = "aLIGO_O4",
) -> dict[str, int]:
    """Map detections to an active primary or secondary detector column."""

    def stored_name(name):
        if name is None or str(name).strip().lower() == "none":
            return None
        key = str(name).strip()
        return MODEL_RATE_DETECTOR_ALIASES.get(key.lower(), key)

    indices: dict[str, int] = {}
    detector = _normalize_model_rate_detector(rate_detector)
    detector_configuration = metadata.get("detector_configuration", {})
    parameters = metadata.get("parameters", {})
    params_primary = stored_name(parameters.get("detector"))
    params_secondary = stored_name(parameters.get("detector_et"))
    primary = stored_name(detector_configuration.get("detector")) or params_primary or "aLIGO_O4"
    secondary = stored_name(detector_configuration.get("et_detector", params_secondary))
    if (params_primary is not None and params_primary != primary
            or params_secondary is not None and params_secondary != secondary):
        raise ValueError(f"{source}: conflicting model detector settings")
    active = detector_configuration.get("active_detectors")
    active = {stored_name(name) for name in active} if active is not None else None
    for field in requested_fields:
        canonical = RATE_FIELD_ALIASES.get(field, field)
        explicit_et = canonical == "rate_et" or canonical.endswith("_rate_et")
        base_field = canonical.removesuffix("_et") if explicit_et else canonical
        if base_field == "rate" or base_field.endswith("_rate"):
            selected = "ET_D" if explicit_et else detector
            if selected == primary and (active is None or primary in active):
                canonical = base_field
            elif (selected == secondary and detector_configuration.get("et_columns_active") in (None, True)
                  and (active is None or secondary in active)):
                canonical = f"{base_field}_et"
            else:
                raise ValueError(f"{source}: requested model detector {selected} is inactive for {field}")
        if canonical in rate_fields:
            indices[field] = rate_fields.index(canonical)
    return indices


def _detection_summary_records(
    summary_path: Path,
    requested_fields: Sequence[str],
    rate_detector: str | None = "aLIGO_O4",
) -> list[dict[str, Any]]:
    """Read rate records from a packed ``detection_scan_summary.npz`` archive."""

    records: list[dict[str, Any]] = []
    metadata_rows, rate_fields, mean, stderr = read_detection_summary(summary_path)
    field_indices = _rate_field_indices(
        rate_fields, requested_fields, metadata_rows[0], summary_path, rate_detector=rate_detector,
    )
    if not field_indices:
        raise ValueError(
            f"none of the requested fields {tuple(requested_fields)} are in {summary_path}"
        )

    for i_run, metadata in enumerate(metadata_rows):
        coordinate = detection_scan_coordinate(metadata)
        if coordinate is None:
            raise ValueError(f"{summary_path}: detection run lacks scan coordinates in row {i_run}")
        _, _, _, f_gev, mu = coordinate
        records.append(
            {
                "mu": mu,
                "f_GeV": f_gev,
                "metadata": metadata,
                "parameters": metadata["parameters"],
                "mean": {
                    field: float(mean[i_run, index])
                    for field, index in field_indices.items()
                },
                "stderr": {
                    field: float(stderr[i_run, index])
                    for field, index in field_indices.items()
                },
            }
        )
    return records


def _detection_directory_records(
    directory: Path,
    requested_fields: Sequence[str],
    rate_detector: str | None = "aLIGO_O4",
) -> list[dict[str, Any]]:
    """Read rate records from unpacked detection-run folders."""

    records: list[dict[str, Any]] = []
    for metadata_path in sorted(directory.glob("*/metadata.json")):
        rates_path = metadata_path.with_name("rates.npz")
        if not rates_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        coordinate = detection_scan_coordinate(metadata)
        if coordinate is None:
            raise ValueError(f"{metadata_path}: detection run lacks scan coordinates")
        _, _, _, f_gev, mu = coordinate
        with np.load(rates_path, allow_pickle=False) as rates:
            rate_fields = [str(value) for value in rates["fields"]]
            field_indices = _rate_field_indices(
                rate_fields, requested_fields, metadata, rates_path, rate_detector=rate_detector,
            )
            mean = np.asarray(rates["mean"], dtype=float)
            stderr = np.asarray(rates["stderr"], dtype=float)
        if mean.shape != (len(rate_fields),) or stderr.shape != (len(rate_fields),):
            raise ValueError(f"{rates_path}: malformed detection-rate array shapes")
        records.append(
            {
                "mu": mu,
                "f_GeV": f_gev,
                "metadata": metadata,
                "parameters": metadata["parameters"],
                "mean": {field: mean[index] for field, index in field_indices.items()},
                "stderr": {
                    field: stderr[index] for field, index in field_indices.items()
                },
            }
        )
    if records:
        validate_detection_scan_metadata([record["metadata"] for record in records], directory)
    return records


def load_detection_run_f_scan_cases(
    run_dir: str | Path = DETECTION_RUN_DIR,
    *,
    fields: Sequence[str] = ("m1_gt50_rate", "q_lt05_rate", "q_lt03_rate"),
    mbh_max_values: Sequence[float] | None = None,
    beta_values: Sequence[float] | None = None,
    f_values_GeV: Sequence[float] | None = None,
    mu_values: Sequence[float] | None = None,
    require_complete: bool = False,
    rate_detector: str | None = "aLIGO_O4",
    xi_rescale: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """Load saved detection runs into f-scan grids grouped by MBH max and beta.

    Args:
        run_dir (str | Path): Directory containing standardized run folders, or
            a packed ``detection_scan_summary.npz`` archive.
        fields (Sequence[str]): Rate fields to assemble.
        xi_rescale (float): In-memory multiplier xi_new/xi_saved, applied to
            model rates and standard errors, not acceptance fractions. Saved
            files/parameters are unchanged; metadata records the correction.
        mbh_max_values (Sequence[float] | None): Optional MBH-max filter.
        beta_values (Sequence[float] | None): Optional beta filter.
        f_values_GeV (Sequence[float] | None): Optional self-interaction scale
            filter.
        mu_values (Sequence[float] | None): Optional boson-mass filter.
        require_complete (bool): Raise if any requested grid point is missing.
        rate_detector (str | None): Model detector whose rate fields are loaded.
            The default ``"aLIGO_O4"`` preserves existing notebooks; pass
            ``"ET"`` or ``"ET_D"`` for Einstein Telescope predictions.

    Returns:
        dict[str, dict[str, Any]]: Case dictionaries compatible with the f-scan
        plotting helpers.  Each requested field has shape ``(n_f, n_mu)``.
    """

    xi_rescale = validate_xi_rescale(xi_rescale)
    source = _resolve_detection_source(run_dir)
    if source.is_file():
        records = _detection_summary_records(
            source, tuple(fields), rate_detector=rate_detector
        )
    elif source.is_dir():
        records = _detection_directory_records(
            source, tuple(fields), rate_detector=rate_detector
        )
    else:
        raise FileNotFoundError(f"detection-run source not found: {source}")
    requested_fields = tuple(fields)
    grouped: dict[tuple[float, float], list[dict[str, Any]]] = {}

    for record in records:
        parameters = record["parameters"]
        try:
            mbh_max = float(parameters["MBH_MAX"])
            beta = float(parameters["beta"])
        except (KeyError, TypeError, ValueError):
            continue
        if not _matches_numeric_filter(mbh_max, mbh_max_values):
            continue
        if not _matches_numeric_filter(beta, beta_values):
            continue
        if not _matches_numeric_filter(record["f_GeV"], f_values_GeV):
            continue
        if not _matches_numeric_filter(record["mu"], mu_values):
            continue
        grouped.setdefault((mbh_max, beta), []).append(record)

    if require_complete:
        max_grid = mbh_max_values if mbh_max_values is not None else sorted({key[0] for key in grouped})
        beta_grid = beta_values if beta_values is not None else sorted({key[1] for key in grouped})
        if mbh_max_values is not None or beta_values is not None:
            for mbh_max, beta in product(max_grid, beta_grid):
                if not any(_matches_numeric_filter(mass, [mbh_max]) and _matches_numeric_filter(slope, [beta])
                           for mass, slope in grouped):
                    raise ValueError(f"incomplete f-scan grid: missing MBH_MAX={mbh_max}, beta={beta}")
        observed_mus = {record["mu"] for points in grouped.values() for record in points}
        observed_fs = {record["f_GeV"] for points in grouped.values() for record in points}
        required_mus = mu_values if mu_values is not None else sorted(observed_mus)
        required_fs = f_values_GeV if f_values_GeV is not None else sorted(observed_fs)

    cases: dict[str, dict[str, Any]] = {}
    for key in sorted(grouped):
        records = grouped[key]
        mus = np.asarray(sorted({float(record["mu"]) for record in records}), dtype=float)
        fs = np.asarray(sorted({float(record["f_GeV"]) for record in records}), dtype=float)
        if mus.size == 0 or fs.size == 0:
            continue
        template_parameters = dict(records[0]["parameters"])
        if any(record["parameters"].get("MBH_MIN") != template_parameters.get("MBH_MIN")
               for record in records):
            raise ValueError(f"{source}: mixed MBH_MIN settings for MBH_MAX={key[0]}, beta={key[1]}")
        age_tag = _bh_age_distribution_tag(template_parameters)
        if age_tag is not None:
            template_parameters["BH_age_distribution_tag"] = age_tag
        template_parameters.setdefault("f_GeV", fs)
        label = _case_label_from_parameters(template_parameters)
        data: dict[str, Any] = {
            "mus": mus,
            "fs_GeV": fs,
            "metadata": {"parameters": template_parameters},
        }
        for field in requested_fields:
            data[field] = np.full((fs.size, mus.size), np.nan, dtype=float)
            data[f"{field}_stderr"] = np.full((fs.size, mus.size), np.nan, dtype=float)

        mu_lookup = {float(value): index for index, value in enumerate(mus)}
        f_lookup = {float(value): index for index, value in enumerate(fs)}
        for record in records:
            i_mu = mu_lookup[float(record["mu"])]
            i_f = f_lookup[float(record["f_GeV"])]
            for field, value in record["mean"].items():
                data[field][i_f, i_mu] = float(value)
                data[f"{field}_stderr"][i_f, i_mu] = float(record["stderr"][field])

        if require_complete:
            if (any(not _matches_numeric_filter(value, mus) for value in required_mus)
                    or any(not _matches_numeric_filter(value, fs) for value in required_fs)):
                raise ValueError(f"incomplete f-scan grid for {label}: missing requested coordinates")
            missing = {
                field: int(np.count_nonzero(~np.isfinite(data[field]) | ~np.isfinite(data[f"{field}_stderr"])))
                for field in requested_fields
            }
            missing = {field: count for field, count in missing.items() if count}
            if missing:
                raise ValueError(f"incomplete f-scan grid for {label}: {missing}")
        cases[label] = data
    if not cases:
        raise ValueError(f"no detection-run f-scan cases found in {source}")
    return _rescale_rate_cases(cases, xi_rescale)


def detection_run_intrinsic_peak(
    run_dir: str | Path, *, mbh_max: float, beta: float, f_GeV: float,
) -> tuple[float, float, float]:
    """Return mu [eV], saved merger rate and its standard error at a grid peak.

    The supplied population and coupling coordinates select one complete slice.
    Both rates are intrinsic, in Mpc^-3 yr^-1, and retain the saved normalization.
    """
    cases = load_detection_run_f_scan_cases(
        run_dir, fields=("rate_merger",), mbh_max_values=[mbh_max], beta_values=[beta],
        f_values_GeV=[f_GeV], require_complete=True,
    )
    case, = cases.values()
    rates = case["rate_merger"][0]
    i_mu = np.argmax(rates)
    return float(case["mus"][i_mu]), float(rates[i_mu]), float(case["rate_merger_stderr"][0, i_mu])


def plot_lvk_exclusion_plane(
    series_by_case: Mapping[str, Mapping[str, Any]] | str | Path | None = None,
    *,
    run_dir: str | Path = DETECTION_RUN_DIR,
    fields: Sequence[tuple[str, str, str] | tuple[str, str, str, str]] = DEFAULT_EXCLUSION_PLANE_FIELDS,
    lvk_rate_path: str | Path = GWTC5_LVK_RATE_PATH,
    lvk_detector: str | Sequence[str] | None = None,
    rate_detector: str | None = "aLIGO_O4",
    xi_rescale: float = 1.0,
    exclusion_kind: str = "both",
    mbh_max_values: Sequence[float] | None = None,
    beta_values: Sequence[float] | None = None,
    f_values_GeV: Sequence[float] | None = None,
    mu_values: Sequence[float] | None = None,
    ncols: int = 2,
    fill_alpha: float = 0.28,
    conservative_alpha: float | None = None,
    smooth_sigma: float = 0.0,
    display: str = "contours",
    show_pixel_borders: bool = False,
    y_axis: str = "inv_f",
    lvk_poisson_confidence_level: float | None = None,
    print_LVK_limits: bool = False,
) -> ExclusionPlanePlotResult:
    """Plot LVK-excluded regions in the ``(mu, 1/f)`` or ``(mu, lambda70)`` plane.

    Each panel is one BH-population configuration, grouped by ``MBH_MAX`` and
    ``beta`` when loading from saved runs.  Colored overlays show which LVK
    category excludes each grid point.

    Args:
        series_by_case (Mapping[str, Mapping[str, Any]] | str | Path | None):
            Optional preassembled f-scan case dictionaries.  A string/path is
            treated as ``run_dir``, so ``plot_lvk_exclusion_plane("summary.npz")``
            works directly.
        run_dir (str | Path): Saved detection-run directory used when
            ``series_by_case`` is omitted.
        fields (Sequence[tuple]): Field specs, typically ``m1_gt50_rate``,
            ``q_lt05_rate``, and ``q_lt03_rate``.
        lvk_rate_path (str | Path): LVK count-rate CSV.
        xi_rescale (float): Additional multiplier for model rates and errors,
            from either a saved source or preloaded cases. LVK limits are unchanged.
        exclusion_kind (str): ``"raw"`` for model rate above the one-sided LVK
            upper limit, ``"conservative"`` for rate minus model error, or
            ``"both"`` to overlay both masks with different alpha values.
        mbh_max_values, beta_values, f_values_GeV, mu_values: Optional filters
            applied only when loading from ``run_dir``.
        ncols (int): Number of subplot columns.
        fill_alpha (float): Alpha used for raw excluded regions.
        conservative_alpha (float | None): Alpha used for conservative excluded
            regions when ``exclusion_kind="both"``.  Defaults to a darker
            version of ``fill_alpha``.
        smooth_sigma (float): Gaussian smoothing width in grid cells for the
            plotted exclusion boundaries.  The returned exclusion masks are not
            smoothed.
        display (str): ``"contours"`` for filled contours or ``"pixels"`` for
            a cell-by-cell pcolormesh view.
        show_pixel_borders (bool): Draw thin borders around pcolormesh cells.
            This has no effect when ``display="contours"``.
        y_axis (str): ``"inv_f"`` for ``1/f`` on the primary y-axis
            (default), or ``"lambda70"`` for
            ``lambda70=(mu/f)^2/1e-70``.
        lvk_poisson_confidence_level (float | None): Poisson confidence level
            used for the one-sided exclusion contours. ``None`` uses the
            primary CSV interval (90%); pass ``0.68`` for the 68% interval.
        print_LVK_limits (bool): Print the LVK limits and excluded intervals.

    Returns:
        ExclusionPlanePlotResult: Figure, axes, LVK limits, masks, and grids.

    Documentation notes:
    Parameters:
        mbh_max_values (Sequence[float] | None): Mbh max values used by this routine.
        beta_values (Sequence[float] | None): Beta values used by this routine.
        f_values_GeV (Sequence[float] | None): F values gev used by this routine.
        mu_values (Sequence[float] | None): Mu values used by this routine.
    """

    if isinstance(series_by_case, (str, Path)):
        run_dir = series_by_case
        series_by_case = None

    field_specs = _field_spec_triples(fields)
    field_names = tuple(field for field, _, _ in field_specs)
    y_axis = _validate_coupling_y_axis(y_axis)
    if smooth_sigma < 0.0:
        raise ValueError("smooth_sigma must be non-negative")
    if exclusion_kind not in {"raw", "conservative", "both"}:
        raise ValueError("exclusion_kind must be 'raw', 'conservative', or 'both'")
    if display not in {"contours", "pixels"}:
        raise ValueError("display must be 'contours' or 'pixels'")
    conservative_fill_alpha = (
        min(1.0, fill_alpha + 0.25)
        if conservative_alpha is None
        else conservative_alpha
    )
    if exclusion_kind == "both":
        plot_layers = (
            ("raw", "excluded", fill_alpha),
            ("conservative", "excluded_conservative", conservative_fill_alpha),
        )
    elif exclusion_kind == "raw":
        plot_layers = (("raw", "excluded", fill_alpha),)
    else:
        plot_layers = (("conservative", "excluded_conservative", fill_alpha),)
    if series_by_case is None:
        loaded_cases = load_detection_run_f_scan_cases(
            run_dir,
            fields=field_names,
            mbh_max_values=mbh_max_values,
            beta_values=beta_values,
            f_values_GeV=f_values_GeV,
            mu_values=mu_values,
            rate_detector=rate_detector,
        )
    else:
        loaded_cases = {label: dict(data) for label, data in series_by_case.items()}
    loaded_cases = _rescale_rate_cases(loaded_cases, xi_rescale)
    cases = list(loaded_cases.items())
    if not cases:
        raise ValueError("series_by_case cannot be empty")

    all_lvk_rates = load_lvk_detection_rates(
        lvk_rate_path, detector_selection=lvk_detector
    )
    lvk_rates = {
        field: all_lvk_rates[field]
        for field in field_names
        if field in all_lvk_rates
    }
    if not lvk_rates:
        raise ValueError("no LVK rate rows match the requested exclusion fields")

    nrows = int(np.ceil(len(cases) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.0 * ncols, 4.8 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    exclusions: dict[str, dict[str, Any]] = {}
    legend_handles = [
        Patch(
            facecolor=color,
            edgecolor=color,
            alpha=alpha,
            label=label if exclusion_kind != "both" else f"{label} {layer_label}",
        )
        for field, label, color in field_specs
        if field in lvk_rates
        for layer_label, _, alpha in plot_layers
    ]

    for ax, (case_label, data) in zip(axes.flat, cases):
        case_mus = np.asarray(data["mus"], dtype=float)
        case_fs = np.asarray(data["fs_GeV"], dtype=float)
        if case_mus.ndim != 1 or case_fs.ndim != 1:
            raise ValueError(f"mus and fs_GeV must be one-dimensional for {case_label!r}")
        if np.any(case_mus <= 0.0) or np.any(case_fs <= 0.0):
            raise ValueError(f"mu and f grids must be positive for {case_label!r}")
        inv_fs = 1.0 / case_fs
        y_order = np.argsort(inv_fs)
        y_values = inv_fs[y_order]
        y_grid = _coupling_y_grid(case_mus, y_values, y_axis)
        x_values_grid = np.broadcast_to(case_mus[None, :], y_grid.shape)
        case_exclusions: dict[str, Any] = {}
        for field, label, color in field_specs:
            lvk_row = lvk_rates.get(field)
            if lvk_row is None or field not in data:
                continue
            values = np.asarray(data[field], dtype=float)
            if values.shape != (case_fs.size, case_mus.size):
                raise ValueError(
                    f"{field} for {case_label!r} has shape {values.shape}; "
                    f"expected {(case_fs.size, case_mus.size)}"
                )
            stderr = None
            stderr_name = f"{field}_stderr"
            if stderr_name in data:
                stderr = np.asarray(data[stderr_name], dtype=float)
                if stderr.shape != values.shape:
                    stderr = None
            summary = _exclusion_summary(
                {"mus": case_mus, "fs_GeV": case_fs},
                values,
                stderr,
                lvk_row,
                poisson_confidence_level=lvk_poisson_confidence_level,
            )
            case_exclusions[field] = summary
            for _, mask_name, alpha in plot_layers:
                mask = np.asarray(summary[mask_name], dtype=bool)
                finite_mask = mask & np.isfinite(values)
                if not np.any(finite_mask):
                    continue
                plotted = finite_mask[y_order].astype(float)
                if smooth_sigma > 0.0 and case_mus.size > 1 and y_values.size > 1:
                    plotted = gaussian_filter(
                        plotted,
                        sigma=smooth_sigma,
                        mode="nearest",
                    )
                if case_mus.size < 2 or y_values.size < 2:
                    y_index, x_index = np.nonzero(plotted >= 0.5)
                    ax.scatter(
                        case_mus[x_index],
                        (
                            _lambda70_from_mu_inv_f(case_mus[x_index], y_values[y_index])
                            if y_axis == "lambda70"
                            else y_values[y_index]
                        ),
                        color=color,
                        alpha=min(1.0, alpha + 0.35),
                        s=34,
                    )
                else:
                    if display == "pixels":
                        pixel_values = np.ma.masked_less(plotted, 0.5)
                        x_log = np.log(case_mus)
                        y_log = np.log(y_values)
                        x_edges = np.exp(
                            np.r_[
                                1.5 * x_log[0] - 0.5 * x_log[1],
                                0.5 * (x_log[:-1] + x_log[1:]),
                                1.5 * x_log[-1] - 0.5 * x_log[-2],
                            ]
                        )
                        y_edges = np.exp(
                            np.r_[
                                1.5 * y_log[0] - 0.5 * y_log[1],
                                0.5 * (y_log[:-1] + y_log[1:]),
                                1.5 * y_log[-1] - 0.5 * y_log[-2],
                            ]
                        )
                        y_edge_grid = (
                            _lambda70_from_mu_inv_f(x_edges[None, :], y_edges[:, None])
                            if y_axis == "lambda70"
                            else np.broadcast_to(
                                y_edges[:, None],
                                (y_edges.size, x_edges.size),
                            )
                        )
                        ax.pcolormesh(
                            np.broadcast_to(
                                x_edges[None, :],
                                (y_edges.size, x_edges.size),
                            ),
                            y_edge_grid,
                            pixel_values,
                            shading="flat",
                            cmap=ListedColormap([color]),
                            vmin=0.5,
                            vmax=1.5,
                            alpha=alpha,
                            edgecolors="gray" if show_pixel_borders else "none",
                            linewidth=0.05 if show_pixel_borders else 0.0,
                        )
                        if np.any(~finite_mask):
                            ax.contour(
                                x_values_grid,
                                y_grid,
                                plotted,
                                levels=[0.5],
                                colors=[color],
                                linewidths=1.2,
                            )
                    else:
                        ax.contourf(
                            x_values_grid,
                            y_grid,
                            plotted,
                            levels=[0.5, 1.5],
                            colors=[color],
                            alpha=alpha,
                        )
                        if np.any(~finite_mask):
                            ax.contour(
                                x_values_grid,
                                y_grid,
                                plotted,
                                levels=[0.5],
                                colors=[color],
                                linewidths=1.2,
                            )
        exclusions[case_label] = case_exclusions
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(case_label)
        ax.set_xlabel(r"$\mu\ [{\rm eV}]$", fontsize=18)
        ax.grid(alpha=0.25)

    for ax in axes.flat[len(cases):]:
        ax.set_visible(False)
    for row_index in range(nrows):
        ax = axes[row_index, 0]
        if ax.get_visible():
            ax.set_ylabel(_coupling_y_label(y_axis), fontsize=18)
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="center left",
            bbox_to_anchor=(0.84, 0.5),
            frameon=False,
            title=f"LVK exclusion ({exclusion_kind})",
        )
    fig.tight_layout(rect=(0.0, 0.0, 0.82, 1.0))
    if print_LVK_limits:
        _print_lvk_exclusion_limits(
            lvk_rates,
            exclusions,
            loaded_cases,
            poisson_confidence_level=lvk_poisson_confidence_level,
        )
    return ExclusionPlanePlotResult(fig, axes, lvk_rates, exclusions, loaded_cases)


def plot_lvk_exclusion_plane_summary(
    series_by_case: Mapping[str, Mapping[str, Any]] | str | Path | None = None,
    *,
    run_dir: str | Path = DETECTION_SUMMARY_PATH,
    fields: Sequence[tuple[str, str, str] | tuple[str, str, str, str]] = DEFAULT_EXCLUSION_PLANE_FIELDS,
    lvk_rate_path: str | Path = GWTC5_LVK_RATE_PATH,
    lvk_detector: str | Sequence[str] | None = None,
    rate_detector: str | None = "aLIGO_O4",
    xi_rescale: float = 1.0,
    exclusion_kind: str = "conservative",
    mbh_max_values: Sequence[float] | None = None,
    beta_values: Sequence[float] | None = None,
    f_values_GeV: Sequence[float] | None = None,
    mu_values: Sequence[float] | None = None,
    smooth_sigma: float = 0.0,
    linewidth: float = 2.0,
    beta_linewidths: Mapping[float | int | str | None, float] | None = None,
    linestyles: Sequence[Any] = ("-", "--", ":", "-.", (0, (5, 1)), (0, (3, 1, 1, 1))),
    detector_linestyles: Mapping[str | None, Any] | Sequence[Any] | None = None,
    beta_linestyles: Mapping[float | int | str | None, Any] | Sequence[Any] | None = None,
    fill_contours: bool = True,
    fill_alphas: Sequence[float] = (0.08, 0.13, 0.18, 0.23, 0.28, 0.33),
    field_colors: Mapping[str, Any] | None = None,
    field_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    show_field_legend: bool = True,
    show_case_legend: bool = True,
    show_caputo_constraints: bool = False,
    caputo_paths: str | Path | Sequence[str | Path] | None = None,
    show_xray_constraints: bool = False,
    xray_paths: str | Path | Sequence[str | Path] | None = None,
    show_qcd_axion_line: bool = False,
    qcd_axion_path: str | Path | None = None,
    external_constraint_linewidth: float = 1.8,
    caputo_fill_alpha: float = 0.18,
    xray_fill_alpha: float = 0.16,
    caputo_kwargs: Mapping[str, Any] | None = None,
    caputo_fill_kwargs: Mapping[str, Any] | None = None,
    xray_kwargs: Mapping[str, Any] | None = None,
    xray_fill_kwargs: Mapping[str, Any] | None = None,
    qcd_axion_kwargs: Mapping[str, Any] | None = None,
    y_axis: str = "inv_f",
    lvk_poisson_confidence_level: float | Sequence[float] | None = None,
    lvk_poisson_confidence_colors: Sequence[Any] | None = None,
    lambda70_limits: tuple[float, float] | None = None,
    inv_f_limits: tuple[float, float] | None = (1e-21, 3e-12),
    extend_to_lower_inv_f: bool = True,
    extend_qcd_axion_line: bool = True,
    extend_qcd_axion_to_lower: bool = False,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    label_fontsize: float = 18,
    title_fontsize: float | None = None,
    tick_labelsize: float | None = None,
    label_kwargs: Mapping[str, Any] | None = None,
    xlabel_kwargs: Mapping[str, Any] | None = None,
    ylabel_kwargs: Mapping[str, Any] | None = None,
    title_kwargs: Mapping[str, Any] | None = None,
    tick_params_kwargs: Mapping[str, Any] | None = None,
    fig_kwargs: Mapping[str, Any] | None = None,
    ax: Axes | None = None,
    axis_kwargs: Mapping[str, Any] | None = None,
    legend_kwargs: Mapping[str, Any] | None = None,
    field_legend_kwargs: Mapping[str, Any] | None = None,
    case_legend_kwargs: Mapping[str, Any] | None = None,
    tight_layout_kwargs: Mapping[str, Any] | None = None,
    print_LVK_limits: bool = False,
    _lvk_rate_rows: Mapping[str, Mapping[str, Any]] | None = None,
) -> ExclusionPlanePlotResult:
    """Overlay LVK exclusion contours for several BH-population cases.

    This is the compact, single-panel version of
    :func:`plot_lvk_exclusion_plane`.  The primary y-axis is ``1/f`` by
    default; pass ``y_axis="lambda70"`` to plot
    ``lambda70 = (mu/f)^2 / 1e-70`` with ``mu`` in eV and ``f`` in GeV.
    Colors identify the LVK category requested in ``fields`` for one confidence
    level, or the Poisson confidence level when multiple levels are requested;
    line styles identify the LVK detector selection when more than one detector
    is requested, and line widths identify the population ``beta`` value.
    Translucent filled regions are drawn by
    default, with different alpha values for different population cases; the
    contour lines remain the authoritative boundaries.

    Args:
        series_by_case (Mapping[str, Mapping[str, Any]] | str | Path | None):
            Optional preassembled f-scan case dictionaries.  A string/path is
            treated as ``run_dir``, so
            ``plot_lvk_exclusion_plane_summary("detection_scan_summary.npz")``
            works directly from a notebook.
        run_dir (str | Path): Saved detection-run directory or packed
            ``detection_scan_summary.npz`` used when ``series_by_case`` is
            omitted.
        fields (Sequence[tuple]): LVK category fields to contour.
        xi_rescale (float): Additional multiplier for model rates and errors,
            from either a saved source or preloaded cases. LVK limits are unchanged.
        lvk_rate_path (str | Path): LVK count-rate CSV.
        lvk_detector (str | Sequence[str] | None): Detector selection(s) to
            use from the LVK rate CSV.  Pass e.g. ``("HL", "L")`` to draw
            two detector selections with distinct line styles.
        exclusion_kind (str): ``"raw"`` for model rate above the LVK one-sided
            upper limit, ``"conservative"`` for rate minus model error, or
            ``"both"`` to draw raw contours faintly below conservative contours.
        mbh_max_values, beta_values, f_values_GeV, mu_values: Optional filters
            applied only when loading from ``run_dir``.
        smooth_sigma (float): Gaussian smoothing width in grid cells for the
            displayed contour boundaries.  Returned masks are not smoothed.
        linewidth (float): Base contour line width used for the beta-width
            scale.
        beta_linewidths (Mapping[float | int | str | None, float] | None):
            Optional explicit line widths for beta values, e.g.
            ``{1.01: 1.8, 2.35: 3.2}``.  Missing beta values keep the automatic
            width assigned from ``linewidth``.
        linestyles (Sequence[Any]): Fallback line-style cycle.  When multiple
            LVK detectors are requested, detector-specific line styles are used
            instead.
        detector_linestyles (Mapping[str | None, Any] | Sequence[Any] | None):
            Explicit detector line styles.  A sequence is assigned in
            ``lvk_detector`` order, e.g.
            ``((0, (2, 1)), (0, (5, 1)), "-")``.  A mapping may use keys like
            ``{"H": (0, (2, 1)), "L": (0, (5, 1)), "HL": "-"}``.
        beta_linestyles (Mapping[float | int | str | None, Any] | Sequence[Any] | None):
            Explicit beta line styles.  Use this instead of
            ``detector_linestyles`` if you want beta, rather than detector, to
            control the contour linestyle.  Beta linewidths still apply.
        fill_contours (bool): Draw translucent filled excluded regions below
            the contour lines.
        fill_alphas (Sequence[float]): Repeated alpha cycle used for population
            cases when ``fill_contours=True``.
        field_colors (Mapping[str, Any] | None): Convenience map from rate
            field name to contour/fill color, e.g.
            ``{"m1_gt50_rate": "red", "q_lt03_rate": "black"}``.
        field_kwargs (Mapping[str, Mapping[str, Any]] | None): Per-field style
            overrides.  Useful keys are ``color``, ``fill_color``,
            ``linestyle``, ``linewidth``, ``alpha``, ``fill_alpha``,
            ``legend_linestyle``, and ``legend_linewidth``.  The plotted
            contour linestyles come from the LVK detector selection when more
            than one detector is shown.  Set ``override_case_linestyle=True``
            only if you really want a field style to override that linestyle.
        show_field_legend (bool): Show/hide the LVK-category color legend.
        show_case_legend (bool): Show/hide the beta line-width legend.
        show_caputo_constraints (bool): Overlay ``Caputo_*.csv`` curves with
            dark-blue contours and blue filling.
        caputo_paths (str | Path | Sequence[str | Path] | None): Optional
            Caputo CSV path override.  Defaults to all ``Caputo_*.csv`` files
            next to this module.
        show_xray_constraints (bool): Overlay ``X_ray_*.csv`` curves with black
            contours and gray filling.
        xray_paths (str | Path | Sequence[str | Path] | None): Optional X-ray
            CSV path override.  Defaults to all ``X_ray_*.csv`` files next to
            this module.
        show_qcd_axion_line (bool): Overlay the QCD axion line in gold.
        qcd_axion_path (str | Path | None): Optional QCD axion CSV path
            override.  Defaults to ``QCD_axion_line.csv`` next to this module.
        external_constraint_linewidth (float): Line width for external
            constraints.
        caputo_fill_alpha, xray_fill_alpha (float): Fill opacities for the
            external constraint regions.
        caputo_kwargs, xray_kwargs (Mapping[str, Any] | None): Matplotlib
            keyword overrides for the Caputo and X-ray contour lines.  Useful
            keys include ``color``, ``linestyle``, ``alpha``, ``linewidth``,
            and ``zorder``.
        caputo_fill_kwargs, xray_fill_kwargs (Mapping[str, Any] | None):
            Matplotlib keyword overrides for the corresponding filled regions.
        qcd_axion_kwargs (Mapping[str, Any] | None): Matplotlib keyword
            overrides for the QCD axion line.
        y_axis (str): ``"inv_f"`` for ``1/f`` on the primary y-axis
            (default), or ``"lambda70"`` for
            ``lambda70=(mu/f)^2/1e-70``.
        lvk_poisson_confidence_level (float | Sequence[float] | None): Poisson
            confidence level(s) used for the one-sided exclusion contours.
            ``None`` uses the primary CSV interval (90%).  For example,
            ``(0.68, 0.90)`` draws both contours.
        lvk_poisson_confidence_colors (Sequence[Any] | None): Colors assigned
            in confidence-level order, e.g. ``("C0", "C3")`` for
            ``(0.68, 0.90)``.  Its length must match the number of confidence
            levels. Multiple levels otherwise use Matplotlib's color cycle.
        lambda70_limits (tuple[float, float] | None): Explicit primary y-axis
            limits used only when ``y_axis="lambda70"``.  If omitted,
            ``inv_f_limits`` is converted into a ``lambda70`` envelope over the
            plotted ``mu`` range.
        inv_f_limits (tuple[float, float] | None): Shared y-axis range for
            the default ``1/f`` view.  When ``y_axis="lambda70"``, this is
            converted to a primary ``lambda70`` envelope unless
            ``lambda70_limits`` is supplied.
        extend_to_lower_inv_f (bool): Extend filled exclusion bounds down to
            the lower ``1/f`` axis limit by adding same-``x`` lower endpoints.
        extend_qcd_axion_line (bool): Extrapolate the QCD axion line in log-log
            space across the current x-axis range.
        extend_qcd_axion_to_lower (bool): Also connect the QCD axion line down
            to the lower primary y-axis bound.  Defaults to ``False`` because a
            thick line can otherwise leave a clipped gold cap at the plot edge.
        xlabel, ylabel, title (str | None): Optional text overrides for the
            main x/y labels and title.
        label_fontsize, title_fontsize, tick_labelsize (float | None): Common
            fontsize controls for axis labels, title, and ticks.
        label_kwargs (Mapping[str, Any] | None): Shared Matplotlib keyword
            overrides for both primary x/y labels.
        xlabel_kwargs, ylabel_kwargs, title_kwargs (Mapping[str, Any] | None):
            Specific Matplotlib keyword overrides for primary labels/title.
        tick_params_kwargs (Mapping[str, Any] | None): Keyword overrides passed
            to ``ax.tick_params``.
        fig_kwargs (Mapping[str, Any] | None): Keyword overrides passed to
            ``plt.subplots``; defaults to ``{"figsize": (7.4, 5.6)}``.
        ax (Axes | None): Existing Matplotlib axis on which to add contours.
            When omitted, a new figure and axis are created. This makes it
            possible to overlay contours from multiple detection summaries.
        axis_kwargs (Mapping[str, Any] | None): Keyword overrides passed to
            ``ax.set`` after the default labels/scales/limits are applied.
        legend_kwargs (Mapping[str, Any] | None): Shared keyword overrides for
            both legends.
        field_legend_kwargs, case_legend_kwargs (Mapping[str, Any] | None):
            Specific keyword overrides for the LVK-category and
            beta/detector legends.  These are the easiest way to move a
            legend, e.g. ``{"loc": "center left", "bbox_to_anchor": (1.02, 0.5)}``.
            You can also set ``"show": False`` inside either dictionary.
        tight_layout_kwargs (Mapping[str, Any] | None): Keyword overrides for
            ``fig.tight_layout``.
        print_LVK_limits (bool): Print LVK limits and excluded intervals.

    Returns:
        ExclusionPlanePlotResult: Figure, one-axis array, LVK limits, masks,
        and loaded f-scan grids.
    """

    if isinstance(series_by_case, (str, Path)):
        run_dir = series_by_case
        series_by_case = None

    field_specs = _field_spec_triples(fields)
    field_names = tuple(field for field, _, _ in field_specs)
    requested_confidence_levels = _poisson_confidence_levels(
        lvk_poisson_confidence_level
    )
    multi_confidence = len(requested_confidence_levels) > 1
    if lvk_poisson_confidence_colors is not None:
        confidence_colors = tuple(lvk_poisson_confidence_colors)
        if len(confidence_colors) != len(requested_confidence_levels):
            raise ValueError(
                "lvk_poisson_confidence_colors must have the same length as "
                "lvk_poisson_confidence_level"
            )
    elif multi_confidence:
        default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        confidence_colors = tuple(
            default_colors[index % len(default_colors)]
            for index in range(len(requested_confidence_levels))
        )
    else:
        confidence_colors = (None,)
    y_axis = _validate_coupling_y_axis(y_axis)
    if smooth_sigma < 0.0:
        raise ValueError("smooth_sigma must be non-negative")
    if linewidth <= 0.0:
        raise ValueError("linewidth must be positive")
    if exclusion_kind not in {"raw", "conservative", "both"}:
        raise ValueError("exclusion_kind must be 'raw', 'conservative', or 'both'")
    if not linestyles:
        raise ValueError("linestyles cannot be empty")
    if detector_linestyles is not None and beta_linestyles is not None:
        raise ValueError(
            "use either detector_linestyles or beta_linestyles, not both"
        )
    if fill_contours:
        if not fill_alphas:
            raise ValueError("fill_alphas cannot be empty when fill_contours=True")
        if any(alpha < 0.0 or alpha > 1.0 for alpha in fill_alphas):
            raise ValueError("fill_alphas entries must be between 0 and 1")
    if external_constraint_linewidth <= 0.0:
        raise ValueError("external_constraint_linewidth must be positive")
    if not 0.0 <= caputo_fill_alpha <= 1.0:
        raise ValueError("caputo_fill_alpha must be between 0 and 1")
    if not 0.0 <= xray_fill_alpha <= 1.0:
        raise ValueError("xray_fill_alpha must be between 0 and 1")
    if inv_f_limits is not None:
        if len(inv_f_limits) != 2:
            raise ValueError("inv_f_limits must contain exactly two entries")
        if inv_f_limits[0] <= 0.0 or inv_f_limits[1] <= 0.0:
            raise ValueError("inv_f_limits entries must be positive")
    if lambda70_limits is not None:
        if len(lambda70_limits) != 2:
            raise ValueError("lambda70_limits must contain exactly two entries")
        if lambda70_limits[0] <= 0.0 or lambda70_limits[1] <= 0.0:
            raise ValueError("lambda70_limits entries must be positive")

    if exclusion_kind == "both":
        # Keep case identity encoded only in the line style.  Raw contours are
        # drawn faintly; conservative contours are drawn opaque and slightly
        # thicker.
        plot_layers = (
            ("raw", "excluded", 0.48, 0.75),
            ("conservative", "excluded_conservative", 1.0, 1.0),
        )
    elif exclusion_kind == "raw":
        plot_layers = (("raw", "excluded", 1.0, 1.0),)
    else:
        plot_layers = (("conservative", "excluded_conservative", 1.0, 1.0),)

    if series_by_case is None:
        loaded_cases = load_detection_run_f_scan_cases(
            run_dir,
            fields=field_names,
            mbh_max_values=mbh_max_values,
            beta_values=beta_values,
            f_values_GeV=f_values_GeV,
            mu_values=mu_values,
            rate_detector=rate_detector,
        )
    else:
        loaded_cases = {label: dict(data) for label, data in series_by_case.items()}
    loaded_cases = _rescale_rate_cases(loaded_cases, xi_rescale)
    cases = list(loaded_cases.items())
    if not cases:
        raise ValueError("series_by_case cannot be empty")

    if _lvk_rate_rows is not None:
        _require_posterior_model_fields(cases, _lvk_rate_rows)
    lvk_rate_sets: list[tuple[str | None, dict[str, dict[str, Any]]]] = []
    for detector in _lvk_detector_selection_list(lvk_detector):
        detector_rates_all = (
            load_lvk_detection_rates(lvk_rate_path, detector_selection=detector)
            if _lvk_rate_rows is None else _lvk_rate_rows
        )
        detector_rates = {
            field: detector_rates_all[field]
            for field in field_names
            if field in detector_rates_all
        }
        if detector_rates:
            lvk_rate_sets.append((detector, detector_rates))
    if not lvk_rate_sets:
        raise ValueError("no LVK rate rows match the requested exclusion fields")
    first_lvk_row = next(iter(lvk_rate_sets[0][1].values()))
    confidence_levels = tuple(
        _poisson_limits_from_row(first_lvk_row, level)["poisson_confidence_level"]
        for level in requested_confidence_levels
    )
    multi_lvk_detector = len(lvk_rate_sets) > 1
    lvk_rates = {
        _lvk_detector_result_key(field, detector, multi=multi_lvk_detector): row
        for detector, detector_rates in lvk_rate_sets
        for field, row in detector_rates.items()
    }

    if ax is None:
        fig, ax = plt.subplots(
            **_merge_kwargs({"figsize": (7.4, 5.6)}, fig_kwargs)
        )
    else:
        fig = ax.figure
    exclusions: dict[str, dict[str, Any]] = {}
    lower_inv_f = (
        min(float(inv_f_limits[0]), float(inv_f_limits[1]))
        if inv_f_limits is not None
        else None
    )
    all_case_mus = np.concatenate(
        [np.asarray(data["mus"], dtype=float) for _, data in cases]
    )
    y_axis_limits = _coupling_axis_limits(
        all_case_mus,
        y_axis=y_axis,
        inv_f_limits=inv_f_limits,
        lambda70_limits=lambda70_limits,
    )

    beta_linewidth_map = _beta_linewidth_map(
        cases,
        linewidth,
        overrides=beta_linewidths,
    )
    detector_linestyle_map = _detector_linestyle_map(
        [detector for detector, _ in lvk_rate_sets],
        detector_linestyles,
    )
    beta_linestyle_map = _beta_linestyle_map(cases, beta_linestyles)

    for case_index, (case_label, data) in enumerate(cases):
        case_linestyle = linestyles[case_index % len(linestyles)]
        case_beta = _case_beta_value(data)
        case_linewidth = beta_linewidth_map.get(case_beta, linewidth)
        case_beta_linestyle = beta_linestyle_map.get(case_beta, case_linestyle)
        case_fill_alpha = fill_alphas[case_index % len(fill_alphas)]
        case_mus = np.asarray(data["mus"], dtype=float)
        case_fs = np.asarray(data["fs_GeV"], dtype=float)
        if case_mus.ndim != 1 or case_fs.ndim != 1:
            raise ValueError(f"mus and fs_GeV must be one-dimensional for {case_label!r}")
        if np.any(case_mus <= 0.0) or np.any(case_fs <= 0.0):
            raise ValueError(f"mu and f grids must be positive for {case_label!r}")

        # Plot y = 1/f increasing upward.  The saved grid is usually ordered in
        # f, so reorder only for drawing; the stored exclusion summary remains
        # in the original table order.
        inv_fs = 1.0 / case_fs
        y_order = np.argsort(inv_fs)
        y_values = inv_fs[y_order]
        case_exclusions: dict[str, Any] = {}

        for field, _, color in field_specs:
            field_style = _field_plot_style(
                field,
                color,
                field_colors=field_colors,
                field_kwargs=field_kwargs,
            )
            field_color = field_style.get("color", color)
            field_fill_color = field_style.get("fill_color", field_color)
            field_alpha_scale = float(field_style.get("alpha", 1.0))
            field_fill_alpha_scale = float(
                field_style.get("fill_alpha", field_alpha_scale)
            )
            if field not in data:
                continue
            values = np.asarray(data[field], dtype=float)
            if values.shape != (case_fs.size, case_mus.size):
                raise ValueError(
                    f"{field} for {case_label!r} has shape {values.shape}; "
                    f"expected {(case_fs.size, case_mus.size)}"
                )
            stderr = None
            stderr_name = f"{field}_stderr"
            if stderr_name in data:
                candidate_stderr = np.asarray(data[stderr_name], dtype=float)
                if candidate_stderr.shape == values.shape:
                    stderr = candidate_stderr

            for detector_index, (detector, detector_rates) in enumerate(lvk_rate_sets):
                lvk_row = detector_rates.get(field)
                if lvk_row is None:
                    continue
                result_key = _lvk_detector_result_key(
                    field,
                    detector,
                    multi=multi_lvk_detector,
                )
                detector_linestyle = _lvk_reference_linestyle(
                    case_linestyle,
                    detector,
                    detector_index,
                    multi=multi_lvk_detector,
                )
                contour_linestyle = detector_linestyle_map.get(
                    detector,
                    detector_linestyle,
                )
                if beta_linestyle_map:
                    contour_linestyle = case_beta_linestyle

                for confidence_index, requested_level in enumerate(
                    requested_confidence_levels
                ):
                    summary = _exclusion_summary(
                        {"mus": case_mus, "fs_GeV": case_fs},
                        values,
                        stderr,
                        lvk_row,
                        poisson_confidence_level=requested_level,
                    )
                    case_exclusions[
                        _confidence_result_key(
                            result_key,
                            summary["confidence_level"],
                            multi=multi_confidence,
                        )
                    ] = summary
                    confidence_color = confidence_colors[confidence_index]
                    contour_color = (
                        field_color if confidence_color is None else confidence_color
                    )
                    fill_color = (
                        field_fill_color
                        if confidence_color is None
                        else confidence_color
                    )

                    for _, mask_name, alpha, layer_linewidth_scale in plot_layers:
                        mask = np.asarray(summary[mask_name], dtype=bool)
                        finite_mask = mask & np.isfinite(values)
                        if not np.any(finite_mask):
                            continue
                        plotted = finite_mask[y_order].astype(float)
                        if (
                            smooth_sigma > 0.0
                            and case_mus.size > 1
                            and y_values.size > 1
                        ):
                            plotted = gaussian_filter(
                                plotted,
                                sigma=smooth_sigma,
                                mode="nearest",
                            )

                        if case_mus.size < 2 or y_values.size < 2:
                            y_index, x_index = np.nonzero(plotted >= 0.5)
                            ax.scatter(
                                case_mus[x_index],
                                (
                                    _lambda70_from_mu_inv_f(
                                        case_mus[x_index],
                                        y_values[y_index],
                                    )
                                    if y_axis == "lambda70"
                                    else y_values[y_index]
                                ),
                                color=contour_color,
                                alpha=alpha * field_alpha_scale,
                                s=34,
                            )
                            continue

                        finite_plotted = plotted[np.isfinite(plotted)]
                        if (
                            finite_plotted.size == 0
                            or np.nanmax(finite_plotted) <= 0.5
                        ):
                            continue
                        y_draw = y_values
                        plotted_draw = plotted
                        extend_to_axis_floor = (
                            extend_to_lower_inv_f
                            and y_axis_limits is not None
                            and y_axis_limits[0] > 0.0
                        )
                        if (
                            extend_to_lower_inv_f
                            and lower_inv_f is not None
                            and lower_inv_f > 0.0
                            and lower_inv_f < y_values[0]
                            and not extend_to_axis_floor
                        ):
                            y_draw = np.r_[lower_inv_f, y_values]
                            plotted_draw = np.vstack([plotted[:1, :], plotted])
                        y_draw_plot = _coupling_y_grid(case_mus, y_draw, y_axis)
                        x_draw = np.broadcast_to(case_mus[None, :], y_draw_plot.shape)
                        if (
                            extend_to_axis_floor
                            and y_axis_limits[0] < np.nanmin(y_draw_plot)
                        ):
                            y_draw_plot = np.vstack(
                                [np.full_like(case_mus, y_axis_limits[0]), y_draw_plot]
                            )
                            x_draw = np.vstack([case_mus, x_draw])
                            plotted_draw = np.vstack(
                                [plotted_draw[:1, :], plotted_draw]
                            )
                        if fill_contours:
                            ax.contourf(
                                x_draw,
                                y_draw_plot,
                                plotted_draw,
                                levels=[0.5, 1.5],
                                colors=[fill_color],
                                alpha=(
                                    alpha
                                    * case_fill_alpha
                                    * field_fill_alpha_scale
                                ),
                            )
                        finite_plotted_draw = plotted_draw[np.isfinite(plotted_draw)]
                        if (
                            finite_plotted_draw.size
                            and np.nanmin(finite_plotted_draw) < 0.5
                            and np.nanmax(finite_plotted_draw) > 0.5
                        ):
                            ax.contour(
                                x_draw,
                                y_draw_plot,
                                plotted_draw,
                                levels=[0.5],
                                colors=[contour_color],
                                linestyles=[
                                    field_style.get("linestyle", contour_linestyle)
                                    if field_style.get(
                                        "override_case_linestyle", False
                                    )
                                    else contour_linestyle
                                ],
                                linewidths=field_style.get(
                                    "linewidth",
                                    layer_linewidth_scale * case_linewidth,
                                ),
                                alpha=alpha * field_alpha_scale,
                            )

        exclusions[case_label] = case_exclusions

    default_xlabel = r"$\mu\ [{\rm eV}]$"
    default_ylabel = _coupling_y_label(y_axis)
    default_title = rf"$\rm LVK\ exclusion\ contours\ ({exclusion_kind})$"
    base_label_kwargs = _merge_kwargs({"fontsize": label_fontsize}, label_kwargs)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(
        default_xlabel if xlabel is None else xlabel,
        **_merge_kwargs(base_label_kwargs, xlabel_kwargs),
    )
    ax.set_ylabel(
        default_ylabel if ylabel is None else ylabel,
        **_merge_kwargs(base_label_kwargs, ylabel_kwargs),
    )
    ax.grid(alpha=0.25)
    ax.set_title(
        default_title if title is None else title,
        **_merge_kwargs(
            {} if title_fontsize is None else {"fontsize": title_fontsize},
            title_kwargs,
        ),
    )
    primary_tick_kwargs = _merge_kwargs({}, tick_params_kwargs)
    if tick_labelsize is not None:
        primary_tick_kwargs.setdefault("labelsize", tick_labelsize)
    if primary_tick_kwargs:
        ax.tick_params(**primary_tick_kwargs)
    if axis_kwargs is not None:
        ax.set(**dict(axis_kwargs))
    lower_plot_y = (
        y_axis_limits[0]
        if extend_to_lower_inv_f and y_axis_limits is not None
        else None
    )
    lower_external_inv_f = (
        None
        if lower_plot_y is not None and y_axis == "lambda70"
        else lower_inv_f if extend_to_lower_inv_f else None
    )
    overlay_y_transform = (
        _lambda70_from_mu_inv_f if y_axis == "lambda70" else None
    )

    # Optional external constraints.  These are deliberately unlabeled so the
    # notebook can place annotations manually where they look best.
    if show_caputo_constraints:
        _draw_constraint_curves(
            ax,
            _constraint_paths(caputo_paths, CAPUTO_CONSTRAINT_PATTERN),
            line_kwargs={
                "color": "navy",
                "linestyle": "-",
                "linewidth": external_constraint_linewidth,
                "alpha": 1.0,
                "zorder": 4.5,
                **({} if caputo_kwargs is None else dict(caputo_kwargs)),
            },
            fill_kwargs={
                "color": "royalblue",
                "alpha": caputo_fill_alpha,
                "linewidth": 0.0,
                "zorder": 3.5,
                **({} if caputo_fill_kwargs is None else dict(caputo_fill_kwargs)),
            },
            fill=True,
            extend_to_lower_y=lower_external_inv_f,
            extend_to_lower_plot_y=lower_plot_y,
            y_transform=overlay_y_transform,
        )
    if show_xray_constraints:
        _draw_constraint_curves(
            ax,
            _constraint_paths(xray_paths, XRAY_CONSTRAINT_PATTERN),
            line_kwargs={
                "color": "black",
                "linestyle": "-",
                "linewidth": external_constraint_linewidth,
                "alpha": 1.0,
                "zorder": 4.6,
                **({} if xray_kwargs is None else dict(xray_kwargs)),
            },
            fill_kwargs={
                "color": "0.65",
                "alpha": xray_fill_alpha,
                "linewidth": 0.0,
                "zorder": 3.6,
                **({} if xray_fill_kwargs is None else dict(xray_fill_kwargs)),
            },
            fill=True,
            extend_to_lower_y=lower_external_inv_f,
            extend_to_lower_plot_y=lower_plot_y,
            y_transform=overlay_y_transform,
        )
    if show_qcd_axion_line:
        _draw_constraint_curves(
            ax,
            [QCD_AXION_LINE_PATH if qcd_axion_path is None else qcd_axion_path],
            line_kwargs={
                "color": "gold",
                "linestyle": "-",
                "linewidth": external_constraint_linewidth,
                "alpha": 1.0,
                "zorder": 4.7,
                **({} if qcd_axion_kwargs is None else dict(qcd_axion_kwargs)),
            },
            fill=False,
            extend_to_lower_plot_y=lower_plot_y if extend_qcd_axion_to_lower else None,
            extend_loglog_to_xlim=ax.get_xlim() if extend_qcd_axion_line else None,
            y_transform=overlay_y_transform,
        )
    if y_axis_limits is not None:
        ax.set_ylim(*y_axis_limits)
    if axis_kwargs is not None:
        ax.set(**dict(axis_kwargs))
    confidence_color_mode = multi_confidence or (
        lvk_poisson_confidence_colors is not None
    )
    field_handles = []
    if confidence_color_mode:
        field_handles = [
            Line2D(
                [0],
                [0],
                color=confidence_colors[index],
                linestyle="-",
                linewidth=linewidth,
                label=rf"${100.0 * level:g}\%$",
            )
            for index, level in enumerate(confidence_levels)
        ]
    else:
        for field, label, color in field_specs:
            if not any(field in detector_rates for _, detector_rates in lvk_rate_sets):
                continue
            field_style = _field_plot_style(
                field,
                color,
                field_colors=field_colors,
                field_kwargs=field_kwargs,
            )
            field_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=field_style.get("color", color),
                    linestyle=field_style.get(
                        "legend_linestyle",
                        field_style.get("linestyle", "-"),
                    ),
                    linewidth=field_style.get(
                        "legend_linewidth",
                        field_style.get("linewidth", linewidth),
                    ),
                    alpha=float(field_style.get("alpha", 1.0)),
                    label=label,
                )
            )
    detector_handles = []
    use_detector_style_legend = not beta_linestyle_map and (
        multi_lvk_detector or bool(detector_linestyle_map)
    )
    if use_detector_style_legend:
        detector_handles = [
            Line2D(
                [0],
                [0],
                color="0.15",
                linestyle=detector_linestyle_map.get(
                    detector,
                    _lvk_reference_linestyle(
                        "-",
                        detector,
                        index,
                        multi=multi_lvk_detector,
                    ),
                ),
                linewidth=linewidth,
                label=(
                    rf"${_lvk_detector_display_label(detector)}$"
                    if _lvk_detector_display_label(detector) is not None
                    else r"$\rm all$"
                ),
            )
            for index, (detector, _) in enumerate(lvk_rate_sets)
        ]
    beta_handles = [
        Line2D(
            [0],
            [0],
            color="0.15",
            linestyle=beta_linestyle_map.get(beta, "-"),
            linewidth=width,
            label=(
                rf"$\beta={_scan_label_value(beta)}$"
                if beta is not None
                else r"$\beta\ {\rm unknown}$"
            ),
        )
        for beta, width in beta_linewidth_map.items()
    ]
    field_legend_options = _merge_kwargs(
        _merge_kwargs(
            {
                "loc": "lower right",
                "frameon": False,
                "title": (
                    r"$\rm Poisson\ CL$"
                    if confidence_color_mode
                    else r"$\rm LVK\ category$"
                ),
            },
            legend_kwargs,
        ),
        field_legend_kwargs,
    )
    field_legend_visible, field_legend_options = _pop_show_flag(
        field_legend_options, show_field_legend
    )
    case_legend_options = _merge_kwargs(
        _merge_kwargs(
            {
                "loc": "upper right",
                "frameon": False,
                "title": r"$\beta$",
            },
            legend_kwargs,
        ),
        case_legend_kwargs,
    )
    case_legend_visible, case_legend_options = _pop_show_flag(
        case_legend_options, show_case_legend
    )
    detector_legend_options = {
        "loc": "center right",
        "frameon": False,
        "title": r"$\rm detector$",
    }
    draw_case_legend = bool(beta_handles and case_legend_visible)
    draw_detector_legend = bool(detector_handles and case_legend_visible)
    if field_handles and field_legend_visible:
        field_legend = ax.legend(
            handles=field_handles,
            **field_legend_options,
        )
        # Only re-add the first legend when a second legend will replace
        # ``ax.legend_`` below.  If no case legend is drawn, re-adding here can
        # render the same LVK-category legend twice on top of itself.
        if draw_case_legend:
            ax.add_artist(field_legend)
        elif draw_detector_legend:
            ax.add_artist(field_legend)
    if draw_detector_legend:
        detector_legend = ax.legend(
            handles=detector_handles,
            **detector_legend_options,
        )
        if draw_case_legend:
            ax.add_artist(detector_legend)
    if draw_case_legend:
        ax.legend(
            handles=beta_handles,
            **case_legend_options,
        )

    fig.tight_layout(**_merge_kwargs({}, tight_layout_kwargs))
    axes = np.asarray([[ax]])
    if print_LVK_limits:
        _print_lvk_exclusion_limits(
            lvk_rates,
            exclusions,
            loaded_cases,
            poisson_confidence_level=lvk_poisson_confidence_level,
        )
    return ExclusionPlanePlotResult(fig, axes, lvk_rates, exclusions, loaded_cases)


def _validated_posterior_rate_rows(
    posterior_limits: Mapping[str, Mapping[str, Any]],
    fields: Sequence[tuple[str, ...]],
    lvk_detector: str,
    confidence_level: float | Sequence[float] | None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Validate only the requested channels, without inferring count statistics."""
    detectors = _lvk_detector_selection_list(lvk_detector)
    if len(detectors) != 1 or detectors[0] is None:
        raise ValueError("posterior limits require one explicit LVK detector")
    detector = detectors[0]
    required_fields = tuple(field for field, _, _ in _field_spec_triples(fields))
    missing = set(required_fields) - set(posterior_limits)
    if missing:
        raise ValueError(f"missing posterior limits for requested fields: {sorted(missing)}")
    if not required_fields:
        raise ValueError("at least one exclusion field is required")
    numeric_keys = (
        "confidence_level", "upper_limit_yr", "rate_yr", "rate_lower_yr",
        "rate_upper_yr", "expected_count", "count_sd", "tobs_yr",
    )
    rows = {}
    supplied_level = None
    for field in required_fields:
        original = posterior_limits[field]
        absent = set(numeric_keys) - set(original)
        if absent:
            raise ValueError(f"{field}: missing posterior values {sorted(absent)}")
        row = {key: float(original[key]) for key in numeric_keys}
        if not all(np.isfinite(value) for value in row.values()):
            raise ValueError(f"{field}: posterior values must be finite")
        if not 0.0 < row["confidence_level"] < 1.0 or row["tobs_yr"] <= 0:
            raise ValueError(f"{field}: invalid confidence level or exposure")
        if any(row[key] < 0 for key in numeric_keys if key != "confidence_level"):
            raise ValueError(f"{field}: rates and count moments must be nonnegative")
        if not row["rate_lower_yr"] <= row["rate_yr"] <= row["rate_upper_yr"]:
            raise ValueError(f"{field}: posterior median must lie in its central interval")
        if _normalize_lvk_detector_selection(original.get("detector", "L")) != detector:
            raise ValueError(f"{field}: posterior detector does not match lvk_detector")
        if supplied_level is not None and not np.isclose(
            row["confidence_level"], supplied_level, rtol=0.0, atol=1e-12
        ):
            raise ValueError("all posterior fields must use the same confidence level")
        supplied_level = row["confidence_level"]
        row.update(_limit_method="posterior_count_mixture", detector=detector)
        for level in _poisson_confidence_levels(confidence_level):
            _poisson_limits_from_row(row, level)
        rows[field] = row
    return detector, rows


def _require_posterior_model_fields(
    cases: Sequence[tuple[str, Mapping[str, Any]]],
    rows: Mapping[str, Mapping[str, Any]],
) -> None:
    """Reject unavailable model channels instead of drawing empty exclusions."""
    for case_label, data in cases:
        for field in rows:
            if field not in data or not np.any(np.isfinite(np.asarray(data[field], dtype=float))):
                raise ValueError(
                    f"{case_label}: model field {field!r} is missing or entirely nonfinite; "
                    "use a regenerated scan containing the requested channel"
                )


def plot_lvk_exclusion_plane_summary_posterior(
    series_by_case: Mapping[str, Mapping[str, Any]] | str | Path | None = None,
    *,
    posterior_limits: Mapping[str, Mapping[str, Any]],
    lvk_detector: str = "L",
    **plot_kwargs: Any,
) -> ExclusionPlanePlotResult:
    """Render the original exclusion plane using notebook-supplied posterior limits.

    Each rate-field row must supply ``confidence_level``, ``upper_limit_yr``
    (one-sided rate quantile), ``rate_yr`` (posterior median), ``rate_lower_yr``
    and ``rate_upper_yr`` (central interval), ``expected_count``, ``count_sd``,
    and ``tobs_yr``. ``detector`` defaults to ``"L"`` and must match the single
    requested detector. All rows must use the same confidence level.

    All original plotting keywords are forwarded unchanged, including
    ``lvk_poisson_confidence_level`` for compatibility; requested levels must
    match the supplied posterior level. No LVK CSV is read and no posterior
    or integer-Poisson statistics are recomputed here. The original contours,
    styles and conservative model-error subtraction are shared exactly.
    """
    if "_lvk_rate_rows" in plot_kwargs:
        raise ValueError("_lvk_rate_rows is reserved for the posterior adapter")
    detector, rows = _validated_posterior_rate_rows(
        posterior_limits, plot_kwargs.get("fields", DEFAULT_EXCLUSION_PLANE_FIELDS),
        lvk_detector, plot_kwargs.get("lvk_poisson_confidence_level"),
    )
    confidence_color_mode = (
        len(_poisson_confidence_levels(plot_kwargs.get("lvk_poisson_confidence_level"))) > 1
        or plot_kwargs.get("lvk_poisson_confidence_colors") is not None
    )
    field_legend = dict(plot_kwargs.get("field_legend_kwargs") or {})
    shared_legend = plot_kwargs.get("legend_kwargs") or {}
    if confidence_color_mode and "title" not in field_legend and "title" not in shared_legend:
        field_legend["title"] = "Posterior quantile"
        plot_kwargs["field_legend_kwargs"] = field_legend
    return plot_lvk_exclusion_plane_summary(
        series_by_case, lvk_detector=detector, _lvk_rate_rows=rows, **plot_kwargs
    )


def _comparison_cases_from_f_scan_source(
    source: str | Path,
    fields: Sequence[tuple[str, str, str, str]],
    f_GeV: float | Sequence[float] | None,
    mbh_max_values: Sequence[float] | None = None,
    beta_values: Sequence[float] | None = None,
    rate_detector: str | None = "aLIGO_O4",
) -> tuple[np.ndarray, dict[str, dict[str, Any]], float]:
    """Load a summary/directory f-scan and select f slices for separate line-plot panels."""

    requested_fs = None if f_GeV is None else np.atleast_1d(np.asarray(f_GeV, dtype=float))
    if requested_fs is not None and (
        requested_fs.ndim != 1 or not requested_fs.size
        or not np.all(np.isfinite(requested_fs) & (requested_fs > 0))
    ):
        raise ValueError("f_GeV must be a positive finite value or a nonempty list of them")
    multiple_fs = requested_fs is not None and requested_fs.size > 1
    requested_fields = tuple(field for field, _, _, _ in fields)
    f_scan_cases = load_detection_run_f_scan_cases(
        source,
        fields=requested_fields,
        mbh_max_values=mbh_max_values,
        beta_values=beta_values,
        rate_detector=rate_detector,
    )
    comparison_cases: dict[str, dict[str, Any]] = {}
    selected_f_value = np.nan

    for label, data in f_scan_cases.items():
        fs = np.asarray(data["fs_GeV"], dtype=float)
        mus = np.asarray(data["mus"], dtype=float)
        if fs.size == 0:
            continue
        if requested_fs is None:
            indices = [int(np.nanargmax(fs))]
        else:
            indices = [int(np.nanargmin(np.abs(np.log(fs / value)))) for value in requested_fs]
        if len(set(indices)) != len(indices):
            raise ValueError("requested f_GeV values select the same saved f grid point")
        for i_f in indices:
            selected_f_value = float(fs[i_f])

            sliced: dict[str, Any] = {
                "mus": mus,
                "f_GeV": selected_f_value,
                "metadata": data.get("metadata", {}),
            }
            for field in requested_fields:
                if field not in data:
                    continue
                values = np.asarray(data[field], dtype=float)
                if values.ndim != 2:
                    continue
                sliced[field] = values[i_f]
                stderr_name = f"{field}_stderr"
                if stderr_name in data:
                    stderr = np.asarray(data[stderr_name], dtype=float)
                    if stderr.shape == values.shape:
                        sliced[stderr_name] = stderr[i_f]
            case_key = f"{label} [f={selected_f_value:.17g} GeV]" if multiple_fs else label
            sliced["population_label"] = label
            comparison_cases[case_key] = sliced

    if not comparison_cases:
        raise ValueError(f"no comparison cases found in {source}")
    first_mus = np.asarray(next(iter(comparison_cases.values()))["mus"], dtype=float)
    return first_mus, comparison_cases, selected_f_value


def _case_matches_setup_filter(
    data: Mapping[str, Any],
    *,
    mbh_max_values: Sequence[float] | None = None,
    beta_values: Sequence[float] | None = None,
) -> bool:
    """Return whether an already-loaded case passes MBH-max/beta filters."""

    mbh_max = _first_setup_value(data, ("MBH_MAX", "mbh_max", "M_BH_max"))
    beta = _first_setup_value(data, ("beta", "BH_beta", "mass_beta"))
    return _matches_numeric_filter(mbh_max, mbh_max_values) and _matches_numeric_filter(
        beta, beta_values
    )


def plot_detection_rate_comparison(
    mus: np.ndarray | str | Path,
    series_by_case: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    *,
    fields: Sequence[tuple[str, str, str, str]] = DEFAULT_RATE_SERIES,
    f_GeV: float | Sequence[float] | None = None,
    mbh_max_values: Sequence[float] | None = None,
    beta_values: Sequence[float] | None = None,
    smooth_sigma: float = 1.5,
    ncols: int = 2,
    figsize: tuple[float, float] | None = None,
    panel_size: tuple[float, float] = (6.2, 4.6),
    legend_width: float = 1.5,
    model_legend_inside: bool = False,
    lvk_label_on_lines: bool = False,
    lvk_line_label_x: float = 0.98,
    lvk_line_label_kwargs: Mapping[str, Any] | None = None,
    legend_kwargs: Mapping[str, Any] | None = None,
    tight_layout_kwargs: Mapping[str, Any] | None = None,
    font_scale: float = 1.0,
    ylim: tuple[float, float] | None = None,
    show_stderr: bool = True,
    show_LVK_rate: bool = False,
    lvk_show_rate_line: bool = True,
    lvk_limit_linewidth: float = 2.0,
    lvk_rate_path: str | Path = GWTC5_LVK_RATE_PATH,
    lvk_detector: str | Sequence[str] | None = None,
    rate_detector: str | None = "aLIGO_O4",
    xi_rescale: float = 1.0,
    lvk_poisson_confidence_level: float | Sequence[float] | None = None,
    lvk_poisson_interval_kind: str = "upper_limit",
    lvk_poisson_band_alphas: Sequence[float] = (0.16, 0.08),
    lvk_poisson_border_linestyles: Sequence[Any] = ("--", ":"),
    print_LVK_limits: bool = True,
    every : int = 1,
    _lvk_rate_rows: Mapping[str, Mapping[str, Any]] | None = None,
) -> RatePlotResult:
    """Plot detection-rate series and standard-error bands for several cases.

    Args:
        mus (np.ndarray | str | Path): Boson-mass grid in electronvolts, or a
            detection-run directory / ``detection_scan_summary.npz`` archive.
        series_by_case (Mapping[str, Mapping[str, np.ndarray]] | None): Case
            labels mapped to rate-series dictionaries.  Not needed when ``mus``
            is a summary/archive path.
        fields (Sequence[tuple[str, str, str, str]]): Field, label, color, and
        linestyle specifications.
        f_GeV (float | Sequence[float] | None): Self-interaction scales in GeV
            to select from an f-scan summary. Each requested value selects the
            nearest saved log-grid point, with one panel per population and f.
            Titles show the actual saved value. None selects the largest f.
        mbh_max_values (Sequence[float] | None): Optional MBH-max values to
            keep, e.g. ``[100]`` for one population panel.
        beta_values (Sequence[float] | None): Optional beta values to keep,
            e.g. ``[1.01, 1.75]`` for a few population panels.
        smooth_sigma (float): Gaussian smoothing width in grid cells.
        ncols (int): Number of subplot columns.
        figsize (tuple[float, float] | None): Explicit figure size.  If not
            supplied, the size is computed from the selected number of panels.
        panel_size (tuple[float, float]): Width and height per visible panel
            for the automatic figure-size calculation.
        legend_width (float): Extra automatic figure width reserved for the
            shared legend.
        model_legend_inside (bool): Put the model-marker legend at the bottom
            center of each panel. ``legend_kwargs`` customizes these legends.
        lvk_label_on_lines (bool): Label upper bounds directly with the field
            and confidence percentage instead of observation legend entries.
        lvk_line_label_x (float): Horizontal label position in axes coordinates.
        lvk_line_label_kwargs (Mapping[str, Any] | None): Annotation overrides,
            e.g. ``fontsize``, ``ha`` or ``xytext`` (offset in points).
        legend_kwargs (Mapping[str, Any] | None): Extra keyword arguments
            passed to ``fig.legend``.
        tight_layout_kwargs (Mapping[str, Any] | None): Extra keyword
            arguments passed to ``fig.tight_layout``.
        font_scale (float): Multiplicative factor applied to panel titles,
            axis labels, tick labels, and the default legend font size.
        ylim (tuple[float, float] | None): Optional shared y-axis limits.
        show_stderr (bool): Draw Monte Carlo standard-error bands when available.
        xi_rescale (float): Additional multiplier for model rates and errors,
            from either a saved source or preloaded cases. LVK limits are unchanged.
        show_LVK_rate (bool): Overlay horizontal observed-count rates from
            GWTC-5 categories matching ``fields``.
        lvk_show_rate_line (bool): Draw the posterior median or count/exposure
            line. False retains only the selected interval boundaries and shading.
        lvk_limit_linewidth (float): Width in points of observational interval boundaries.
        lvk_rate_path (str | Path): CSV produced by
            :func:`extract_lvk_detection_rates`.
        lvk_detector (str | Sequence[str] | None): Detector-active-time
            selection(s) to overlay from ``lvk_rate_path``. Examples:
            ``"HL"``, ``"L"``, or ``("HL", "L")``. ``None`` uses rows
            without a detector selection.
        rate_detector (str | None): Detector used for the model prediction;
            pass ``"ET"`` to read the appended Einstein Telescope fields.
        lvk_poisson_confidence_level (float | Sequence[float] | None): Poisson
            confidence level(s) used for LVK regions and one-sided exclusion
            limits. ``None`` uses the primary CSV interval (90%). For nested
            regions use, for example, ``(0.68, 0.90)``; they share one legend
            entry for the observed rate.
        lvk_poisson_interval_kind (str): ``"central"`` draws two-sided exact
            Poisson intervals. ``"upper_limit"`` draws the allowed region up
            to the one-sided upper limit at each requested confidence level.
            Exclusion masks always use the one-sided upper limit.
        lvk_poisson_band_alphas (Sequence[float]): Fill-alpha cycle for
            multiple LVK confidence bands.
        lvk_poisson_border_linestyles (Sequence[Any]): Border-linestyle cycle
            for multiple LVK confidence bands.
        print_LVK_limits (bool): Print the LVK Poisson limits and exclusion
            counts when LVK rates are shown.

    Returns:
        tuple[Figure, np.ndarray]: Figure and two-dimensional axes array.
    """
    model_detector = _normalize_model_rate_detector(rate_detector)
    if series_by_case is None:
        if not isinstance(mus, (str, Path)):
            raise ValueError(
                "series_by_case is required unless mus is a detection summary path"
            )
        mus, series_by_case, selected_f_GeV = _comparison_cases_from_f_scan_source(
            mus,
            fields,
            f_GeV,
            mbh_max_values=mbh_max_values,
            beta_values=beta_values,
            rate_detector=rate_detector,
        )
        if f_GeV is None:
            print(f"plot_detection_rate_comparison: using f_GeV={selected_f_GeV:.6g}")
    series_by_case = _rescale_rate_cases(series_by_case, xi_rescale)
    requested_confidence_levels = _poisson_confidence_levels(
        lvk_poisson_confidence_level
    )
    poisson_interval_kind = _normalize_poisson_interval_kind(
        lvk_poisson_interval_kind
    )
    multi_confidence = len(requested_confidence_levels) > 1
    if not lvk_poisson_band_alphas:
        raise ValueError("lvk_poisson_band_alphas cannot be empty")
    if any(alpha < 0.0 or alpha > 1.0 for alpha in lvk_poisson_band_alphas):
        raise ValueError("lvk_poisson_band_alphas entries must be between 0 and 1")
    if not lvk_poisson_border_linestyles:
        raise ValueError("lvk_poisson_border_linestyles cannot be empty")
    cases = [
        (case_label, data)
        for case_label, data in series_by_case.items()
        if _case_matches_setup_filter(
            data, mbh_max_values=mbh_max_values, beta_values=beta_values
        )
    ]
    if not cases:
        if mbh_max_values is not None or beta_values is not None:
            raise ValueError(
                "no cases match the requested mbh_max_values/beta_values filters"
            )
        raise ValueError("series_by_case cannot be empty")
    if _lvk_rate_rows is not None:
        _require_posterior_model_fields(cases, _lvk_rate_rows)
    lvk_rate_sets: list[tuple[str | None, dict[str, dict[str, Any]]]] = []
    if show_LVK_rate:
        for detector in _lvk_detector_selection_list(lvk_detector):
            lvk_rate_sets.append(
                (
                    detector,
                    (load_lvk_detection_rates(lvk_rate_path, detector_selection=detector)
                     if _lvk_rate_rows is None else _lvk_rate_rows),
                )
            )
    multi_lvk_detector = len(lvk_rate_sets) > 1
    lvk_rates: dict[str, dict[str, Any]] = {}
    for detector, detector_rates in lvk_rate_sets:
        for field, row in detector_rates.items():
            lvk_rates[
                _lvk_detector_result_key(field, detector, multi=multi_lvk_detector)
            ] = row
    exclusions: dict[str, dict[str, Any]] = {}
    title_fontsize = 16.0 * font_scale
    label_fontsize = 20.0 * font_scale
    tick_labelsize = 15.0 * font_scale
    legend_fontsize = 12.0 * font_scale
    plot_ncols = min(max(int(ncols), 1), len(cases))
    nrows = int(np.ceil(len(cases) / plot_ncols))
    reserve_legend_space = not model_legend_inside or (show_LVK_rate and not lvk_label_on_lines)
    if figsize is None:
        figsize = (
            panel_size[0] * plot_ncols + (legend_width if reserve_legend_space else 0.0),
            panel_size[1] * nrows,
        )
    fig, axes = plt.subplots(
        nrows,
        plot_ncols,
        figsize=figsize,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax, (case_label, data) in zip(axes.flat, cases):
        case_mus = np.asarray(data.get("mus", mus), dtype=float)
        case_exclusions: dict[str, Any] = {}
        for field_index, (field, label, color, linestyle) in enumerate(fields):
            if field not in data:
                continue
            values = np.asarray(data[field], dtype=float)
            plotted = (
                gaussian_filter1d(values, smooth_sigma)
                if smooth_sigma > 0.0
                else values
            )

            stderr_name = f"{field}_stderr"
            if stderr_name in data:
                stderr = np.asarray(data[stderr_name], dtype=float)
                if show_stderr:
                    # lower = np.maximum(values - stderr, np.finfo(float).tiny)
                    # ax.fill_between(
                    #     case_mus, lower, values + stderr, color=color, alpha=0.18
                    # )
                    ax.errorbar(
                        case_mus,
                        plotted,
                        yerr=stderr,
                        color=color,
                        linestyle="none",
                        marker=MARKER_COLLECTION[field_index % len(MARKER_COLLECTION)],
                        markerfacecolor=("none", color)[field_index % 2],
                        label=label,
                        # capsize=3,
                        markersize=5,
                        markevery=every,
                        errorevery=every
                    )

                    # Set both axes back to logarithmic scale
                    ax.set_xscale('log')
                    ax.set_yscale('log')
                else:
                    # ax.loglog(
                    #     case_mus,
                    #     plotted,
                    #     color=color,
                    #     linestyle=linestyle,
                    #     label=label,
                    # )
                    ax.plot(
                        case_mus,
                        plotted,
                        color=color,
                        linestyle="none",
                        marker=MARKER_COLLECTION[field_index % len(MARKER_COLLECTION)],
                        markerfacecolor=("none", color)[field_index % 2],
                        label=label,
                        # capsize=3,
                        markersize=5,
                        markevery=every,
                    )
            else:
                stderr = None
            for detector, detector_rates in lvk_rate_sets:
                lvk_row = detector_rates.get(field)
                if lvk_row is None:
                    continue
                result_key = _lvk_detector_result_key(
                    field, detector, multi=multi_lvk_detector
                )
                for requested_level in requested_confidence_levels:
                    summary = _exclusion_summary(
                        {"mus": case_mus},
                        values,
                        stderr,
                        lvk_row,
                        poisson_confidence_level=requested_level,
                    )
                    case_exclusions[
                        _confidence_result_key(
                            result_key,
                            summary["confidence_level"],
                            multi=multi_confidence,
                        )
                    ] = summary
        if ylim is not None:
            # Establish the requested visible floor before drawing an
            # upper-limit region, whose lower edge is a display boundary rather
            # than a statistical confidence bound.
            ax.set_ylim(*ylim)
        for field, label, color, linestyle in fields:
            for index, (detector, detector_rates) in enumerate(lvk_rate_sets):
                lvk_row = detector_rates.get(field)
                if lvk_row is None:
                    continue
                reference_linestyle = _lvk_reference_linestyle(
                    linestyle, detector, index, multi=multi_lvk_detector
                )
                for confidence_index, requested_level in enumerate(
                    requested_confidence_levels
                ):
                    _add_lvk_rate_reference(
                        ax,
                        lvk_row,
                        label,
                        color,
                        linestyle=reference_linestyle,
                        poisson_confidence_level=requested_level,
                        poisson_interval_kind=poisson_interval_kind,
                        band_alpha=(
                            lvk_poisson_band_alphas[
                                confidence_index % len(lvk_poisson_band_alphas)
                            ]
                            if multi_confidence
                            else 0.01
                        ),
                        band_edge_linestyle=(
                            lvk_poisson_border_linestyles[
                                confidence_index
                                % len(lvk_poisson_border_linestyles)
                            ]
                            if multi_confidence
                            else None
                        ),
                        draw_rate_line=lvk_show_rate_line and confidence_index == 0,
                        label_interval=not lvk_show_rate_line,
                        boundary_linewidth=lvk_limit_linewidth,
                    )
                    if lvk_label_on_lines:
                        bound = _poisson_limits_from_row(lvk_row, requested_level)
                        field_text = label.strip("$")
                        level_text = 100 * bound["poisson_confidence_level"]
                        ax.annotate(
                            rf"${field_text},\ {level_text:g}\%\ {{\rm CL}}$",
                            xy=(lvk_line_label_x, bound["poisson_rate_upper_limit_yr"]),
                            xycoords=ax.get_yaxis_transform(), textcoords="offset points",
                            **_merge_kwargs(dict(xytext=(0, 1), ha="right", va="bottom",
                                                 fontsize=9 * font_scale, color=color),
                                            lvk_line_label_kwargs),
                        )
        exclusions[case_label] = case_exclusions
        panel_title = data.get("population_label", case_label)
        panel_f = data.get("f_GeV", f_GeV)
        if panel_f is not None and np.ndim(panel_f) == 0:
            f_label = LogFormatterSciNotation()(float(panel_f)).strip("$")
            panel_title += rf", $f={f_label}\,{{\rm GeV}}$"
        ax.set_title(panel_title, fontsize=title_fontsize)
        ax.set_xlabel(r"$\mu\ [{\rm eV}]$", fontsize=label_fontsize)
        ax.tick_params(axis="x", labelbottom=True, labelsize=tick_labelsize)
        ax.tick_params(axis="y", labelsize=tick_labelsize)
        ax.grid(alpha=0.25)
        if ylim is not None:
            ax.set_ylim(*ylim)
    for ax in axes.flat[len(cases):]:
        ax.set_visible(False)
    for row_index in range(nrows):
        ax = axes[row_index, 0]
        if ax.get_visible():
            ax.set_ylabel(
                rf"${{\cal R}}_{{\rm det}}^{{\rm {'ET-D' if model_detector == 'ET_D' else ''}}}\ [{{\rm yr}}^{{-1}}]$",
                fontsize=label_fontsize,
            )
    # Reserve room once for shared log axes; explicit user limits take priority.
    if ylim is None and axes[0, 0].get_yscale() == "log":
        lower, upper = axes[0, 0].get_ylim()
        log_span = np.log10(upper / lower)
        if model_legend_inside:
            lower /= 10 ** (0.25 * log_span)
        if lvk_label_on_lines:
            upper *= 10 ** (0.06 * log_span)
        axes[0, 0].set_ylim(lower, upper)
    model_labels = {label for _, label, _, _ in fields}
    legend_entries = {}
    for ax in axes.flat[:len(cases)]:
        handles, labels = ax.get_legend_handles_labels()
        model_entries = {}
        for handle, label in zip(handles, labels):
            if label in model_labels and model_legend_inside:
                model_entries.setdefault(label, handle)
            elif label in model_labels or not lvk_label_on_lines:
                legend_entries.setdefault(label, handle)
        if model_entries:
            ax.legend(
                model_entries.values(), model_entries.keys(),
                **_merge_kwargs(dict(loc="lower center", frameon=False,
                                     fontsize=legend_fontsize, ncols=2), legend_kwargs),
            )
    default_legend_kwargs = {
        "loc": "center left",
        "bbox_to_anchor": (0.78, 0.5),
        "frameon": False,
        "fontsize": legend_fontsize,
    }
    default_tight_layout_kwargs = {"rect": (0.0, 0.0, 0.78 if reserve_legend_space else 1.0, 1.0)}
    if legend_entries:
        fig.legend(
            legend_entries.values(), legend_entries.keys(),
            **_merge_kwargs(default_legend_kwargs, None if model_legend_inside else legend_kwargs),
        )
    fig.tight_layout(**_merge_kwargs(default_tight_layout_kwargs, tight_layout_kwargs))
    if show_LVK_rate and print_LVK_limits:
        _print_lvk_exclusion_limits(
            lvk_rates,
            exclusions,
            dict(cases),
            poisson_confidence_level=lvk_poisson_confidence_level,
        )
    return RatePlotResult(fig, axes, lvk_rates, exclusions)


def plot_detection_rate_comparison_posterior(
    mus: np.ndarray | str | Path,
    series_by_case: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    *,
    posterior_limits: Mapping[str, Mapping[str, Any]],
    lvk_detector: str = "L",
    model_only_fields: Sequence[str] = (),
    poisson_counts: Mapping[str, int] | None = None,
    **plot_kwargs: Any,
) -> RatePlotResult:
    """Plot mu versus rate with supplied single-event-posterior count-mixture limits.

    ``mus`` may be a schema-5 joint detection-summary NPZ or a mass grid with
    explicit cases. Select channels through the original ``fields`` keyword,
    e.g. ``(("m1_gt50_q_lt03_rate", r"$M_1>50, q<0.3$", "C2", "-"),)``.
    The matching ``_stderr`` channel is loaded automatically.

    ``posterior_limits`` uses exactly the row schema accepted by
    :func:`plot_lvk_exclusion_plane_summary_posterior`. Supply the notebook's
    90% or 68% row and a matching ``lvk_poisson_confidence_level`` (or omit it
    to use the supplied level). The legacy keyword name is retained, but no
    integer-Poisson calculation or CSV loading occurs unless ``poisson_counts``
    is supplied. ``rate_yr`` is the
    posterior median, and ``lvk_poisson_interval_kind="central"`` selects the
    supplied central interval; the default displays the one-sided upper region.
    Exclusions always use the supplied one-sided upper quantile. All plotting
    styles and conservative model-error subtraction come from the original
    renderer; the observation overlay defaults to enabled in this adapter.

    Explicit ``model_only_fields`` retain reference curves (for example total
    and eccentric rates) without assigning them observational bounds. Every
    other plotted field must have a matching posterior limit or an explicit
    ``poisson_counts`` entry. For example, ``poisson_counts={"rate": 45}``
    adds an exact Poisson total-rate limit at the same confidence level,
    detector and exposure as the supplied posterior rows. Counts must refer
    to that same event selection. No missing category is assumed to have zero
    events; an eccentric count must be explicitly justified by the caller.
    At least one posterior-bounded field is required in this mixed plot.
    """
    if "_lvk_rate_rows" in plot_kwargs:
        raise ValueError("_lvk_rate_rows is reserved for the posterior adapter")
    fields = plot_kwargs.get("fields", DEFAULT_RATE_SERIES)
    poisson_counts = dict(poisson_counts or {})
    model_only = set(model_only_fields)
    unknown = model_only - {field[0] for field in fields}
    if unknown:
        raise ValueError(f"model_only_fields are absent from plotted fields: {sorted(unknown)}")
    if set(poisson_counts) - {field[0] for field in fields}:
        raise ValueError("poisson_counts contains fields absent from plotted fields")
    if set(poisson_counts) & (model_only | set(posterior_limits)):
        raise ValueError("poisson_counts overlaps posterior or model-only fields")
    bounded_fields = tuple(field for field in fields
                           if field[0] not in model_only and field[0] not in poisson_counts)
    detector, rows = _validated_posterior_rate_rows(
        posterior_limits, bounded_fields,
        lvk_detector, plot_kwargs.get("lvk_poisson_confidence_level"),
    )
    if poisson_counts:
        reference = next(iter(rows.values()))
        exposure, level = reference["tobs_yr"], reference["confidence_level"]
        if any(not np.isclose(row["tobs_yr"], exposure, rtol=1e-12, atol=0)
               for row in rows.values()):
            raise ValueError("mixed count limits require a common posterior exposure")
        for field, count in poisson_counts.items():
            if (isinstance(count, (bool, np.bool_)) or not np.isscalar(count)
                    or not np.isfinite(count) or count < 0 or int(count) != count):
                raise ValueError(f"{field}: Poisson count must be a nonnegative integer")
            rows[field] = dict(
                _limit_method="poisson_count", count=int(count), tobs_yr=exposure,
                rate_yr=count / exposure, detector_selection=detector,
                **_poisson_rate_limits(int(count), exposure, level),
            )
    plot_kwargs.setdefault("show_LVK_rate", True)
    return plot_detection_rate_comparison(
        mus, series_by_case, lvk_detector=detector, _lvk_rate_rows=rows, **plot_kwargs
    )


def plot_detection_rate_f_scan(
    mus: np.ndarray | str | Path,
    fs_GeV: np.ndarray | None = None,
    series_by_case: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    *,
    field: str = "rate",
    field_label: str | None = None,
    field_linestyle: str | None = None,
    smooth_sigma: float = 0.0,
    ncols: int = 2,
    ylim: tuple[float, float] | None = None,
    cmap: str = "viridis",
    show_stderr: bool = True,
    show_LVK_rate: bool = False,
    lvk_rate_path: str | Path = GWTC5_LVK_RATE_PATH,
    lvk_detector: str | None = None,
    rate_detector: str | None = "aLIGO_O4",
    xi_rescale: float = 1.0,
    lvk_poisson_confidence_level: float | None = None,
    print_LVK_limits: bool = True,
) -> RatePlotResult:
    """Plot a detection-rate scan in ``mu`` for several self-interaction scales.

    Each panel is one BH-population model.  Within that panel, each colored
    curve is one value of ``f_GeV``.  The expected input is the output of a
    notebook/helper loader with arrays shaped ``(n_f, n_mu)`` for ``field`` and
    optionally ``f"{field}_stderr"``.

    Args:
        mus (np.ndarray | str | Path): Boson-mass grid in electronvolts, or a
            ``detection_scan_summary.npz`` path.  When a summary path is passed,
            ``fs_GeV`` and ``series_by_case`` are inferred from the archive.
        fs_GeV (np.ndarray | None): Self-interaction scales in GeV.
        series_by_case (Mapping[str, Mapping[str, np.ndarray]] | None): Case
            labels mapped to dictionaries containing at least ``field``.
        field (str): Rate field to plot, e.g. ``"rate"`` or ``"e_rate"``.
        field_label (str | None): Optional y-axis label.
        field_linestyle (str | None): Linestyle for the LVK reference. If
            omitted, use the style associated with ``field`` in
            ``DEFAULT_RATE_SERIES``.
        smooth_sigma (float): Gaussian smoothing width in grid cells.
        ncols (int): Number of subplot columns.
        ylim (tuple[float, float] | None): Optional shared y-axis limits.
        cmap (str): Matplotlib colormap used to color the f values.
        show_stderr (bool): Draw standard-error bands when available.
        xi_rescale (float): Additional multiplier for model rates and errors,
            from either a saved source or preloaded cases. LVK limits are unchanged.
        show_LVK_rate (bool): Overlay the GWTC-5 observed-count rate matching
            ``field`` as a horizontal line.
        lvk_rate_path (str | Path): CSV produced by
            :func:`extract_lvk_detection_rates`.
        rate_detector (str | None): Detector used for the model prediction;
            defaults to O4 and accepts ``"ET"``/``"ET_D"``.
        lvk_poisson_confidence_level (float | None): Poisson confidence level
            used for LVK bands and one-sided exclusion limits. ``None`` uses
            the primary CSV interval (90%); pass ``0.68`` for the 68% interval.
        print_LVK_limits (bool): Print the LVK Poisson limits and exclusion
            counts when LVK rates are shown.

    Returns:
        tuple[Figure, np.ndarray]: Figure and two-dimensional axes array.
    """
    model_detector = _normalize_model_rate_detector(rate_detector)
    if series_by_case is None:
        if isinstance(mus, (str, Path)):
            series_by_case = load_detection_run_f_scan_cases(
                mus, fields=(field,), rate_detector=rate_detector
            )
            first_case = next(iter(series_by_case.values()))
            fs_GeV = np.asarray(first_case["fs_GeV"], dtype=float)
            mus = np.asarray(first_case["mus"], dtype=float)
        else:
            raise ValueError(
                "series_by_case is required unless mus is a detection summary path"
            )
    series_by_case = _rescale_rate_cases(series_by_case, xi_rescale)
    if fs_GeV is None:
        first_case = next(iter(series_by_case.values()))
        fs_GeV = np.asarray(first_case["fs_GeV"], dtype=float)
    cases = list(series_by_case.items())
    if not cases:
        raise ValueError("series_by_case cannot be empty")
    fs = np.asarray(fs_GeV, dtype=float)
    if fs.ndim != 1 or fs.size == 0:
        raise ValueError("fs_GeV must be a non-empty one-dimensional array")
    lvk_rates = (
        load_lvk_detection_rates(lvk_rate_path, detector_selection=lvk_detector)
        if show_LVK_rate
        else {}
    )
    lvk_row = lvk_rates.get(field)
    lvk_linestyle = field_linestyle or DEFAULT_RATE_LINESTYLES.get(field, "-")
    lvk_label = _lvk_label(
        field_label or DEFAULT_RATE_LABELS.get(field, field), lvk_row
    )
    exclusions: dict[str, dict[str, Any]] = {}

    nrows = int(np.ceil(len(cases) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.2 * ncols + 2.2, 4.6 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    colors = plt.get_cmap(cmap)(np.linspace(0.08, 0.92, fs.size))
    legend_handles = []
    legend_labels = []

    for ax, (case_label, data) in zip(axes.flat, cases):
        case_mus = np.asarray(data.get("mus", mus), dtype=float)
        case_fs = np.asarray(data.get("fs_GeV", fs), dtype=float)
        values = np.asarray(data[field], dtype=float)
        if values.shape != (case_fs.size, case_mus.size):
            raise ValueError(
                f"{field} for {case_label!r} has shape {values.shape}; "
                f"expected {(case_fs.size, case_mus.size)}"
            )
        stderr = None
        stderr_name = f"{field}_stderr"
        if show_stderr and stderr_name in data:
            stderr = np.asarray(data[stderr_name], dtype=float)
            if stderr.shape != values.shape:
                stderr = None
        if lvk_row is not None:
            exclusions[case_label] = {
                field: _exclusion_summary(
                    {"mus": case_mus, "fs_GeV": case_fs},
                    values,
                    stderr,
                    lvk_row,
                    poisson_confidence_level=lvk_poisson_confidence_level,
                )
            }

        for i_f, f_value in enumerate(case_fs):
            y = values[i_f]
            plotted = (
                gaussian_filter1d(y, smooth_sigma)
                if smooth_sigma > 0.0
                else y
            )
            line, = ax.loglog(
                case_mus,
                plotted,
                color=colors[i_f],
                lw=1.8,
                label=r"$f=10^{%g}\,{\rm GeV}$" % np.log10(f_value),
            )
            if len(legend_handles) < fs.size:
                legend_handles.append(line)
                legend_labels.append(
                    r"$f=10^{%g}\,{\rm GeV}$" % np.log10(f_value)
                )
            if stderr is not None:
                lower = np.maximum(y - stderr[i_f], np.finfo(float).tiny)
                upper = np.maximum(y + stderr[i_f], np.finfo(float).tiny)
                ax.fill_between(case_mus, lower, upper, color=colors[i_f], alpha=0.14)

        if lvk_row is not None:
            _add_lvk_rate_reference(
                ax,
                lvk_row,
                field_label or DEFAULT_RATE_LABELS.get(field, field),
                "0.15",
                linestyle=lvk_linestyle,
                add_to_legend=lambda handle, label: (
                    legend_handles.append(handle),
                    legend_labels.append(label),
                )
                if label not in legend_labels
                else None,
                poisson_confidence_level=lvk_poisson_confidence_level,
            )

        ax.set_title(case_label)
        ax.set_xlabel(r"$\mu\ [{\rm eV}]$", fontsize=20)
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(alpha=0.25)
        if ylim is not None:
            ax.set_ylim(*ylim)

    for ax in axes.flat[len(cases):]:
        ax.set_visible(False)
    ylabel = field_label or rf"${{\cal R}}_{{\rm det}}^{{\rm {'ET-D' if model_detector == 'ET_D' else ''}}}\ [{{\rm yr}}^{{-1}}]$"
    for row_index in range(nrows):
        ax = axes[row_index, 0]
        if ax.get_visible():
            ax.set_ylabel(ylabel, fontsize=20)
    fig.legend(
        legend_handles,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(0.83, 0.5),
        frameon=False,
        title=r"$f$ scan",
    )
    fig.tight_layout(rect=(0.0, 0.0, 0.82, 1.0))
    if show_LVK_rate and print_LVK_limits:
        _print_lvk_exclusion_limits(
            lvk_rates,
            exclusions,
            dict(cases),
            poisson_confidence_level=lvk_poisson_confidence_level,
        )
    return RatePlotResult(fig, axes, lvk_rates, exclusions)


def plot_rate_grid_panels(
    rate_results: Mapping[float, Mapping[str, np.ndarray]],
    field: str,
    *,
    display: str = "pixels",
    cmap: str = "viridis",
    levels: int | Sequence[float] = 21,
    log10: bool = True,
    contour_levels: Sequence[float] | None = None,
    interesting_results: Mapping[str, np.ndarray] | None = None,
    fraction_fields: Sequence[str] = (),
    fraction_levels: Sequence[float] = (0.01, 0.1, 0.5),
    colorbar_label: str | None = None,
    xi_rescale: float = 1.0,
) -> tuple[Figure, np.ndarray]:
    """Plot boson-mass versus beta rate grids with optional fraction contours.

    Args:
        rate_results (Mapping[float, Mapping[str, np.ndarray]]): Results keyed
        by maximum stellar-mass BH mass.
        field (str): Two-dimensional rate field to display.
        display (str): ``"pixels"`` for pcolormesh or ``"contours"``.
        cmap (str): Matplotlib colormap name.
        levels (int | Sequence[float]): Filled-contour levels.
        log10 (bool): Display the base-10 logarithm of the rate when true.
        contour_levels (Sequence[float] | None): Optional black rate contours.
        interesting_results (Mapping[str, np.ndarray] | None): Optional cloud
        viability grids.
        fraction_fields (Sequence[str]): Fraction-grid names to overlay.
        fraction_levels (Sequence[float]): Fraction contour levels.
        colorbar_label (str | None): Optional colorbar label.
        xi_rescale (float): Additional rate multiplier; fraction overlays are unchanged.

    Returns:
        tuple[Figure, np.ndarray]: Figure and one-dimensional axes array.
    """
    cases = list(_rescale_rate_cases(rate_results, xi_rescale).items())
    if not cases:
        raise ValueError("rate_results cannot be empty")
    fig, axes = plt.subplots(
        1,
        len(cases),
        figsize=(6.2 * len(cases), 5.2),
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )
    axes_row = axes[0]
    artist = None
    line_styles = ("-", "--", ":", "-.")
    for ax, (mbh_max, data) in zip(axes_row, cases):
        mus = np.asarray(data["mus"], dtype=float)
        betas = np.asarray(data["betas"], dtype=float)
        values = np.asarray(data[field], dtype=float)
        plotted = np.log10(np.maximum(values, np.finfo(float).tiny)) if log10 else values
        if display == "pixels":
            artist = ax.pcolormesh(mus, betas, plotted, shading="auto", cmap=cmap)
        elif display == "contours":
            artist = ax.contourf(mus, betas, plotted, levels=levels, cmap=cmap)
        else:
            raise ValueError("display must be 'pixels' or 'contours'")

        if contour_levels is not None:
            contours = ax.contour(
                mus, betas, plotted, levels=contour_levels, colors="k", linewidths=1.0
            )
            labels = ax.clabel(contours, fontsize=9, inline=True)
            for label in labels:
                label.set_rotation(0)

        if interesting_results is not None:
            for index, fraction_field in enumerate(fraction_fields):
                key = f"{fraction_field}_MBHMAX_{mbh_max:g}"
                if key not in interesting_results:
                    continue
                fraction_contours = ax.contour(
                    np.asarray(interesting_results["mus"]),
                    np.asarray(interesting_results["betas"]),
                    np.asarray(interesting_results[key]),
                    levels=fraction_levels,
                    colors="k",
                    linestyles=line_styles[index % len(line_styles)],
                    linewidths=1.1,
                    alpha=0.55,
                )
                labels = ax.clabel(
                    fraction_contours,
                    fmt=lambda value: f"{100 * value:g}%",
                    fontsize=8,
                    inline=True,
                )
                for label in labels:
                    label.set_rotation(0)

        ax.set_xscale("log")
        ax.set_xlabel(r"$\mu\ [{\rm eV}]$")
        ax.set_title(rf"$M_{{\rm BH,max}}={mbh_max:g}\,M_\odot$")
    axes_row[0].set_ylabel(r"$\beta$")
    if artist is not None:
        colorbar = fig.colorbar(artist, ax=axes_row)
        colorbar.set_label(
            colorbar_label or (rf"$\log_{{10}}({field})$" if log10 else field)
        )
    return fig, axes_row
