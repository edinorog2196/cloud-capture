"""Select GWTC-5 events and evaluate observing times and Poisson rate limits."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.stats import chi2

if __package__:
    from .data_io import OBSERVATION_DIR
else:
    from data_io import OBSERVATION_DIR


GWTC5_CATALOG_PATH = OBSERVATION_DIR.joinpath("GWTC-5.csv")
GWTC5_LVK_RATE_PATH = OBSERVATION_DIR.joinpath("GWTC-5_rates.csv")
# O4b duration quoted in the GWTC-5.0 introduction figure.
GWTC5_OBSERVATION_DAYS = 293.1
GWTC5_OBSERVATION_YEARS = GWTC5_OBSERVATION_DAYS / 365.25
# Detector active-time fractions quoted in the same O4b figure.
GWTC5_H_ACTIVE_FRACTION = 0.49
GWTC5_L_ACTIVE_FRACTION = 0.68
GWTC5_HL_ACTIVE_FRACTION = 0.38
GWTC5_H_ACTIVE_DAYS = GWTC5_OBSERVATION_DAYS * GWTC5_H_ACTIVE_FRACTION
GWTC5_L_ACTIVE_DAYS = GWTC5_OBSERVATION_DAYS * GWTC5_L_ACTIVE_FRACTION
GWTC5_HL_ACTIVE_DAYS = GWTC5_OBSERVATION_DAYS * GWTC5_HL_ACTIVE_FRACTION
GWTC5_H_ACTIVE_YEARS = GWTC5_H_ACTIVE_DAYS / 365.25
GWTC5_L_ACTIVE_YEARS = GWTC5_L_ACTIVE_DAYS / 365.25
GWTC5_HL_ACTIVE_YEARS = GWTC5_HL_ACTIVE_DAYS / 365.25
GWTC5_DETECTOR_ACTIVE_FRACTIONS = {
    "H": GWTC5_H_ACTIVE_FRACTION,
    "L": GWTC5_L_ACTIVE_FRACTION,
    "HL": GWTC5_HL_ACTIVE_FRACTION,
}
GWTC5_DETECTOR_ACTIVE_YEARS = {
    "H": GWTC5_H_ACTIVE_YEARS,
    "L": GWTC5_L_ACTIVE_YEARS,
    "HL": GWTC5_HL_ACTIVE_YEARS,
}
GWTC5_DETECTOR_SNR_PIPELINES = ("cWB", "GstLAL", "MBTA", "PyCBC")
GWTC5_DETECTOR_SNR_LABELS = {"H": "H", "L": "L", "V": "V"}
GWTC5_CATALOG_INTERVAL_LEVEL = 0.90
GWTC5_CONTAINMENT_INTERVAL_LEVEL = 0.90
GWTC5_POISSON_CONFIDENCE_LEVEL = 0.90
GWTC5_ADDITIONAL_POISSON_CONFIDENCE_LEVELS = (0.68,)
GWTC5_RATE_COLUMNS = (
    "rate_field",
    "category",
    "constraint",
    "count",
    "total_catalog_events",
    "selected_catalog_events",
    "detector_selection",
    "detector_active_fraction",
    "detector_snr_policy",
    "detector_snr_threshold",
    "snr_threshold",
    "containment_interval_level",
    "containment_interval_scale",
    "tobs_days",
    "tobs_yr",
    "rate_yr",
    "poisson_stderr_yr",
    "poisson_confidence_level",
    "poisson_count_lower",
    "poisson_count_upper",
    "poisson_count_upper_limit",
    "poisson_rate_lower_yr",
    "poisson_rate_upper_yr",
    "poisson_rate_upper_limit_yr",
    "poisson_68_confidence_level",
    "poisson_68_count_lower",
    "poisson_68_count_upper",
    "poisson_68_count_upper_limit",
    "poisson_68_rate_lower_yr",
    "poisson_68_rate_upper_yr",
    "poisson_68_rate_upper_limit_yr",
    "selection_method",
    "notes",
)


def _float_column(rows: Sequence[Mapping[str, str]], name: str) -> np.ndarray:
    """Read a numeric CSV column into a finite float array.

    Documentation notes:
    Parameters:
        rows (Sequence[Mapping[str, str]]): Rows used by this routine.
        name (str): Name used by this routine.
    Returns:
        np.ndarray: Result produced by ``_float_column``.
    """

    values = np.asarray([float(row[name]) for row in rows], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"non-finite value found in {name}")
    return values


def _central_interval_scale(source_level: float, target_level: float) -> float:
    """Scale Gaussian central-interval errors from one level to another.

    The multiplier is Phi^(-1)((1+p_target)/2) / Phi^(-1)((1+p_source)/2).
    This Gaussian conversion of reported marginal errors is a catalog
    approximation used before the count limit in Khalaf et al.
    (arXiv:2609.12052v1), Eq. (S68).
    """

    if not 0.0 < source_level < 1.0:
        raise ValueError("source_level must be between 0 and 1")
    if not 0.0 < target_level < 1.0:
        raise ValueError("target_level must be between 0 and 1")
    normal = NormalDist()
    source_z = normal.inv_cdf(0.5 + 0.5 * source_level)
    target_z = normal.inv_cdf(0.5 + 0.5 * target_level)
    return target_z / source_z


def _poisson_rate_limits(
    count: int,
    tobs_yr: float,
    confidence_level: float = GWTC5_POISSON_CONFIDENCE_LEVEL,
) -> dict[str, float]:
    """Exact Poisson count intervals and one-sided upper limit as rates.

    For count N and exposure T, the one-sided bound at level p is
    R_p = chi2_quantile(p,2N+2)/(2T). The central bounds use
    chi2_quantile((1-p)/2,2N)/(2T) and chi2_quantile((1+p)/2,2N+2)/(2T),
    with lower bound zero at N=0. Khalaf et al. (arXiv:2609.12052v1), Eq. (S68),
    gives the one-sided expression.
    """

    if count < 0:
        raise ValueError("count must be non-negative")
    if tobs_yr <= 0.0:
        raise ValueError("tobs_yr must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")

    alpha = 1.0 - confidence_level
    count_lower = 0.0 if count == 0 else 0.5 * chi2.ppf(alpha / 2.0, 2 * count)
    count_upper = 0.5 * chi2.ppf(1.0 - alpha / 2.0, 2 * (count + 1))
    count_upper_limit = 0.5 * chi2.ppf(confidence_level, 2 * (count + 1))
    return {
        "poisson_confidence_level": confidence_level,
        "poisson_count_lower": count_lower,
        "poisson_count_upper": count_upper,
        "poisson_count_upper_limit": count_upper_limit,
        "poisson_rate_lower_yr": count_lower / tobs_yr,
        "poisson_rate_upper_yr": count_upper / tobs_yr,
        "poisson_rate_upper_limit_yr": count_upper_limit / tobs_yr,
    }


def _prefixed_poisson_limits(
    limits: Mapping[str, float],
    prefix: str,
) -> dict[str, float]:
    """Rename ``poisson_*`` limit fields to a confidence-level-specific prefix."""

    return {
        f"{prefix}_{key.removeprefix('poisson_')}": float(value)
        for key, value in limits.items()
    }


def _row_float(row: Mapping[str, Any], key: str, default: float) -> float:
    """Read a float from a CSV row, treating missing/blank values as default."""

    value = row.get(key)
    if value is None or value == "":
        return float(default)
    return float(value)


def _poisson_limits_from_row(
    row: Mapping[str, Any],
    confidence_level: float | None = None,
) -> dict[str, float]:
    """Select Poisson limits from a loaded LVK-rate row.

    ``None`` keeps the row's primary interval, currently the historical 90%
    central interval.  Passing ``0.68`` uses the CSV's ``poisson_68_*`` columns
    when present, and otherwise computes them from ``count`` and ``tobs_yr``.
    Other levels are computed on the fly from the same count and exposure.
    """

    if row.get("_limit_method") == "posterior_count_mixture":
        level = float(row["confidence_level"])
        if confidence_level is not None and not np.isclose(
            float(confidence_level), level, rtol=0.0, atol=1e-12
        ):
            raise ValueError("requested confidence level differs from the supplied posterior limit")
        # Compatibility keys for the common renderer; no Poisson count calculation.
        return {
            "poisson_confidence_level": level,
            "poisson_rate_lower_yr": float(row["rate_lower_yr"]),
            "poisson_rate_upper_yr": float(row["rate_upper_yr"]),
            "poisson_rate_upper_limit_yr": float(row["upper_limit_yr"]),
        }

    row_level = _row_float(
        row,
        "poisson_confidence_level",
        GWTC5_POISSON_CONFIDENCE_LEVEL,
    )
    requested_level = row_level if confidence_level is None else float(confidence_level)
    if not 0.0 < requested_level < 1.0:
        raise ValueError("lvk_poisson_confidence_level must be between 0 and 1")

    if np.isclose(requested_level, row_level, rtol=0.0, atol=1e-12):
        fallback = _poisson_rate_limits(int(row["count"]), float(row["tobs_yr"]), row_level)
        return {
            "poisson_confidence_level": _row_float(
                row, "poisson_confidence_level", fallback["poisson_confidence_level"]
            ),
            "poisson_count_lower": _row_float(
                row, "poisson_count_lower", fallback["poisson_count_lower"]
            ),
            "poisson_count_upper": _row_float(
                row, "poisson_count_upper", fallback["poisson_count_upper"]
            ),
            "poisson_count_upper_limit": _row_float(
                row, "poisson_count_upper_limit", fallback["poisson_count_upper_limit"]
            ),
            "poisson_rate_lower_yr": _row_float(
                row, "poisson_rate_lower_yr", fallback["poisson_rate_lower_yr"]
            ),
            "poisson_rate_upper_yr": _row_float(
                row, "poisson_rate_upper_yr", fallback["poisson_rate_upper_yr"]
            ),
            "poisson_rate_upper_limit_yr": _row_float(
                row,
                "poisson_rate_upper_limit_yr",
                fallback["poisson_rate_upper_limit_yr"],
            ),
        }

    if np.isclose(requested_level, 0.68, rtol=0.0, atol=1e-12):
        fallback = _poisson_rate_limits(int(row["count"]), float(row["tobs_yr"]), 0.68)
        return {
            "poisson_confidence_level": _row_float(
                row, "poisson_68_confidence_level", fallback["poisson_confidence_level"]
            ),
            "poisson_count_lower": _row_float(
                row, "poisson_68_count_lower", fallback["poisson_count_lower"]
            ),
            "poisson_count_upper": _row_float(
                row, "poisson_68_count_upper", fallback["poisson_count_upper"]
            ),
            "poisson_count_upper_limit": _row_float(
                row,
                "poisson_68_count_upper_limit",
                fallback["poisson_count_upper_limit"],
            ),
            "poisson_rate_lower_yr": _row_float(
                row, "poisson_68_rate_lower_yr", fallback["poisson_rate_lower_yr"]
            ),
            "poisson_rate_upper_yr": _row_float(
                row, "poisson_68_rate_upper_yr", fallback["poisson_rate_upper_yr"]
            ),
            "poisson_rate_upper_limit_yr": _row_float(
                row,
                "poisson_68_rate_upper_limit_yr",
                fallback["poisson_rate_upper_limit_yr"],
            ),
        }

    return _poisson_rate_limits(
        int(row["count"]),
        float(row["tobs_yr"]),
        requested_level,
    )


def _poisson_confidence_levels(
    confidence_level: float | Sequence[float] | None,
) -> tuple[float | None, ...]:
    """Normalize a scalar or sequence of requested Poisson confidence levels."""

    if confidence_level is None or np.isscalar(confidence_level):
        levels = (confidence_level,)
    else:
        levels = tuple(confidence_level)
        if not levels:
            raise ValueError("lvk_poisson_confidence_level cannot be empty")
        if len(levels) > 1 and any(level is None for level in levels):
            raise ValueError(
                "None can only be used as a scalar lvk_poisson_confidence_level"
            )
    normalized: list[float | None] = []
    for level in levels:
        if level is None:
            normalized.append(None)
            continue
        value = float(level)
        if not 0.0 < value < 1.0:
            raise ValueError("lvk_poisson_confidence_level must be between 0 and 1")
        if any(
            previous is not None
            and np.isclose(value, previous, rtol=0.0, atol=1e-12)
            for previous in normalized
        ):
            raise ValueError("lvk_poisson_confidence_level entries must be unique")
        normalized.append(value)
    return tuple(normalized)


def _normalize_poisson_interval_kind(interval_kind: str) -> str:
    """Normalize how an LVK Poisson uncertainty region is displayed."""

    normalized = str(interval_kind).strip().lower()
    if normalized not in {"central", "upper_limit"}:
        raise ValueError(
            "lvk_poisson_interval_kind must be 'central' or 'upper_limit'"
        )
    return normalized


def _confidence_result_key(
    base_key: str,
    confidence_level: float,
    *,
    multi: bool,
) -> str:
    """Add an unambiguous confidence-level suffix only for multi-CL results."""

    if not multi:
        return base_key
    return f"{base_key}__cl{100.0 * confidence_level:g}"


def _normalize_lvk_detector_selection(detector_selection: str | None) -> str | None:
    """Normalize the optional LVK detector-active-time selector."""

    if detector_selection is None:
        return None
    detector = str(detector_selection).strip().upper()
    if detector in {"", "ALL", "O4B", "FULL"}:
        return None
    if detector not in GWTC5_DETECTOR_ACTIVE_FRACTIONS:
        allowed = ", ".join(sorted(GWTC5_DETECTOR_ACTIVE_FRACTIONS))
        raise ValueError(
            f"unknown detector_selection={detector_selection!r}; "
            f"use one of {allowed}, or None for the full O4b duration"
        )
    return detector


def _lvk_detector_mask(
    rows: Sequence[Mapping[str, str]],
    detector_selection: str | None,
) -> np.ndarray:
    """Return the event mask for a detector-active-time selection."""

    detector = _normalize_lvk_detector_selection(detector_selection)
    if detector is None:
        return np.ones(len(rows), dtype=bool)
    if rows and "Inst" not in rows[0]:
        raise ValueError(
            "GWTC catalog is missing the Inst column required for detector selection"
        )
    instruments = np.asarray([str(row.get("Inst", "")).strip().upper() for row in rows])
    if detector == "H":
        return np.char.find(instruments, "H") >= 0
    if detector == "L":
        return np.char.find(instruments, "L") >= 0
    if detector == "HL":
        return (np.char.find(instruments, "H") >= 0) & (
            np.char.find(instruments, "L") >= 0
        )
    raise RuntimeError(f"unhandled detector selection: {detector}")


def _normalize_detector_snr_policy(policy: str | None) -> str:
    """Normalize the detector-SNR selection policy."""

    normalized = (
        "all_reported_pipelines" if policy is None else str(policy).strip().lower()
    )
    aliases = {
        "inst": "online",
        "active": "online",
        "active_time": "online",
        "any": "any_pipeline",
        "any_reported": "any_pipeline",
        "any_reported_pipeline": "any_pipeline",
        "all": "all_reported_pipelines",
        "all_reported": "all_reported_pipelines",
        "all_reported_pipeline": "all_reported_pipelines",
    }
    normalized = aliases.get(normalized, normalized)
    allowed = {"online", "any_pipeline", "all_reported_pipelines"}
    if normalized not in allowed:
        raise ValueError(
            "detector_snr_policy must be one of 'online', 'any_pipeline', "
            "or 'all_reported_pipelines'"
        )
    return normalized


def _row_float_or_nan(row: Mapping[str, str], name: str) -> float:
    """Read a CSV value as float, returning NaN for missing/blanks."""

    value = row.get(name, "")
    if value is None or str(value).strip() == "":
        return np.nan
    try:
        return float(value)
    except ValueError:
        return np.nan


def _detector_snr_values(row: Mapping[str, str], detector: str) -> list[float]:
    """Return reported per-pipeline SNRs for one detector label."""

    detector_label = GWTC5_DETECTOR_SNR_LABELS[detector]
    values = [
        _row_float_or_nan(row, f"{pipeline}_SNR_{detector_label}")
        for pipeline in GWTC5_DETECTOR_SNR_PIPELINES
    ]
    return [value for value in values if np.isfinite(value)]


def _lvk_detector_snr_mask(
    rows: Sequence[Mapping[str, str]],
    detector_selection: str | None,
    *,
    threshold: float,
    policy: str | None,
) -> np.ndarray:
    """Return event mask from per-detector SNR columns."""

    detector = _normalize_lvk_detector_selection(detector_selection)
    normalized_policy = _normalize_detector_snr_policy(policy)
    if normalized_policy == "online" or detector is None:
        return _lvk_detector_mask(rows, detector)
    if threshold <= 0.0:
        raise ValueError("detector_snr_threshold must be positive")
    detector_labels = ("H", "L") if detector == "HL" else (detector,)
    missing_columns = [
        f"{pipeline}_SNR_{label}"
        for pipeline in GWTC5_DETECTOR_SNR_PIPELINES
        for label in detector_labels
        if rows and f"{pipeline}_SNR_{label}" not in rows[0]
    ]
    if missing_columns:
        missing = ", ".join(missing_columns[:4])
        suffix = "..." if len(missing_columns) > 4 else ""
        raise ValueError(
            "GWTC catalog is missing per-detector SNR columns required for "
            f"detector_snr_policy={normalized_policy!r}: {missing}{suffix}"
        )

    selected = np.zeros(len(rows), dtype=bool)
    online_mask = _lvk_detector_mask(rows, detector)
    for index, row in enumerate(rows):
        if not online_mask[index]:
            continue
        detector_passes = []
        for label in detector_labels:
            values = _detector_snr_values(row, label)
            if normalized_policy == "any_pipeline":
                detector_passes.append(any(value >= threshold for value in values))
            else:
                detector_passes.append(
                    bool(values) and all(value >= threshold for value in values)
                )
        selected[index] = all(detector_passes)
    return selected


def extract_lvk_detection_rates(
    catalog_path: str | Path = GWTC5_CATALOG_PATH,
    output_path: str | Path | None = GWTC5_LVK_RATE_PATH,
    *,
    snr_threshold: float = 8.0,
    containment_interval_level: float = GWTC5_CONTAINMENT_INTERVAL_LEVEL,
    poisson_confidence_level: float = GWTC5_POISSON_CONFIDENCE_LEVEL,
    tobs_yr: float | None = None,
    detector_selection: str | None = None,
    detector_snr_policy: str | None = "all_reported_pipelines",
    detector_snr_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Count GWTC-5 events in model categories and optionally write a CSV.

    For each selection C, R_C = N_C/T; T is the selected detector exposure
    in years. The catalog approximation bounds q from the rescaled component
    intervals, with q_hi = m2_hi/m1_lo. For an integer count the one-sided
    limit is chi2_quantile(p,2N_C+2)/(2T), Khalaf et al. (arXiv:2609.12052v1),
    Eq. (S68).

    Source-property rows are selected with ``SNR_Val >= snr_threshold``.  For
    threshold categories, an event is counted when the requested interval is
    fully contained in the category.  The table quotes 90% source-property errors, so
    other interval levels are estimated by Gaussian z-score rescaling.  The
    catalog does not provide a direct mass-ratio interval, so the q interval is
    estimated conservatively from the component-mass intervals.

    Args:
        catalog_path (str | Path): GWTC-5 source-property CSV path.
        output_path (str | Path | None): Destination for the extracted summary,
            or ``None`` to return rows without writing.
        snr_threshold (float): Inclusive network-SNR threshold.
        containment_interval_level (float): Interval level used for category
            containment tests.
        poisson_confidence_level (float): Confidence level for exact Poisson
            count intervals and one-sided upper limits.
        tobs_yr (float | None): Observation duration in years used for
            ``N / T``. When omitted, this is the full O4b duration for no
            detector selection, or the active time for ``detector_selection``.
        detector_selection (str | None): Optional detector-active-time
            selection. ``"H"`` counts events with H online, ``"L"`` counts
            events with L online, and ``"HL"`` counts events with both H and L
            online.
        detector_snr_policy (str | None): Detector-level SNR rule used when a
            detector is selected. Defaults to
            ``"all_reported_pipelines"``, which requires every reported
            per-pipeline SNR for that detector to exceed the threshold.
            ``"online"`` keeps the historical active-detector/``Inst``
            selection, and ``"any_pipeline"`` requires at least one reported
            per-pipeline SNR for the selected detector to exceed
            ``detector_snr_threshold``.  For ``"HL"``, both H and L must pass.
        detector_snr_threshold (float | None): Threshold for the selected
            detector's individual SNR.  Defaults to ``snr_threshold``.

    Returns:
        list[dict[str, Any]]: One row per LVK comparison category.
    """
    with Path(catalog_path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("GWTC catalog is empty")
    detector = _normalize_lvk_detector_selection(detector_selection)
    detector_snr_policy = _normalize_detector_snr_policy(detector_snr_policy)
    detector_snr_threshold = (
        snr_threshold if detector_snr_threshold is None else float(detector_snr_threshold)
    )
    detector_mask = _lvk_detector_snr_mask(
        rows,
        detector,
        threshold=detector_snr_threshold,
        policy=detector_snr_policy,
    )
    detector_active_fraction = (
        1.0 if detector is None else GWTC5_DETECTOR_ACTIVE_FRACTIONS[detector]
    )
    if tobs_yr is None:
        tobs_yr = (
            GWTC5_OBSERVATION_YEARS
            if detector is None
            else GWTC5_DETECTOR_ACTIVE_YEARS[detector]
        )
    if tobs_yr <= 0.0:
        raise ValueError("tobs_yr must be positive")
    interval_scale = _central_interval_scale(
        GWTC5_CATALOG_INTERVAL_LEVEL, containment_interval_level
    )

    snr = _float_column(rows, "SNR_Val")
    m1 = _float_column(rows, "M1_Val")
    m1_up = _float_column(rows, "M1_Up")
    m1_low = _float_column(rows, "M1_Low")
    m2 = _float_column(rows, "M2_Val")
    m2_up = _float_column(rows, "M2_Up")
    m2_low = _float_column(rows, "M2_Low")

    detected = (snr >= snr_threshold) & detector_mask
    m1_interval_high = m1 + interval_scale * m1_up
    m1_interval_low = np.maximum(
        m1 + interval_scale * m1_low, np.finfo(float).tiny
    )
    m2_interval_high = m2 + interval_scale * m2_up
    m2_interval_low = np.maximum(
        m2 + interval_scale * m2_low, np.finfo(float).tiny
    )
    q_interval_low = m2_interval_low / m1_interval_high
    q_interval_high = m2_interval_high / m1_interval_low
    q_interval_max = np.maximum(q_interval_low, q_interval_high)

    interval_percent = f"{100.0 * containment_interval_level:g}%"
    if detector is None:
        detector_constraint = ""
    elif detector_snr_policy == "online":
        detector_constraint = f" and Inst contains {detector} during active {detector} time"
    elif detector_snr_policy == "any_pipeline":
        detector_constraint = (
            f" and any reported {detector} detector SNR >= "
            f"{detector_snr_threshold:g}"
        )
    else:
        detector_constraint = (
            f" and all reported {detector} detector SNRs >= "
            f"{detector_snr_threshold:g}"
        )
    categories = (
        (
            "rate",
            "total",
            f"SNR_Val >= {snr_threshold:g}{detector_constraint}",
            detected,
            "All source-property events at or above the SNR threshold.",
        ),
        (
            "m1_gt20_rate",
            "M1 > 20 Msun",
            f"SNR_Val >= {snr_threshold:g}{detector_constraint} and {interval_percent} CI is inside M1 > 20 Msun",
            detected & (m1_interval_low > 20.0),
            "Uses Gaussian-rescaled source-property errors for interval containment.",
        ),
        (
            "m1_gt50_rate",
            "M1 > 50 Msun",
            f"SNR_Val >= {snr_threshold:g}{detector_constraint} and {interval_percent} CI is inside M1 > 50 Msun",
            detected & (m1_interval_low > 50.0),
            "Uses Gaussian-rescaled source-property errors for interval containment.",
        ),
        (
            "q_lt05_rate",
            "q < 0.5",
            f"SNR_Val >= {snr_threshold:g}{detector_constraint} and estimated {interval_percent} CI is inside q < 0.5",
            detected & (q_interval_max < 0.5),
            "q interval estimated from Gaussian-rescaled component-mass intervals.",
        ),
        (
            "q_lt03_rate",
            "q < 0.3",
            f"SNR_Val >= {snr_threshold:g}{detector_constraint} and estimated {interval_percent} CI is inside q < 0.3",
            detected & (q_interval_max < 0.3),
            "q interval estimated from Gaussian-rescaled component-mass intervals.",
        ),
        (
            "q_lt01_rate",
            "q < 0.1",
            f"SNR_Val >= {snr_threshold:g}{detector_constraint} and estimated {interval_percent} CI is inside q < 0.1",
            detected & (q_interval_max < 0.1),
            "q interval estimated from Gaussian-rescaled component-mass intervals.",
        ),
    )

    summary_rows: list[dict[str, Any]] = []
    tobs_days = tobs_yr * 365.25
    for rate_field, category, constraint, mask, notes in categories:
        count = int(np.count_nonzero(mask))
        poisson_limits = _poisson_rate_limits(
            count, tobs_yr, poisson_confidence_level
        )
        additional_poisson_limits: dict[str, float] = {}
        for level in GWTC5_ADDITIONAL_POISSON_CONFIDENCE_LEVELS:
            additional_poisson_limits.update(
                _prefixed_poisson_limits(
                    _poisson_rate_limits(count, tobs_yr, level),
                    f"poisson_{int(round(100.0 * level))}",
                )
            )
        summary_rows.append(
            {
                "rate_field": rate_field,
                "category": category,
                "constraint": constraint,
                "count": count,
                "total_catalog_events": len(rows),
                "selected_catalog_events": int(np.count_nonzero(detector_mask)),
                "detector_selection": "" if detector is None else detector,
                "detector_active_fraction": detector_active_fraction,
                "detector_snr_policy": detector_snr_policy,
                "detector_snr_threshold": detector_snr_threshold,
                "snr_threshold": snr_threshold,
                "containment_interval_level": containment_interval_level,
                "containment_interval_scale": interval_scale,
                "tobs_days": tobs_days,
                "tobs_yr": tobs_yr,
                "rate_yr": count / tobs_yr,
                "poisson_stderr_yr": np.sqrt(count) / tobs_yr,
                **poisson_limits,
                **additional_poisson_limits,
                "selection_method": (
                    f"network_snr_ge_threshold_and_{detector_snr_policy}"
                    f"_detector_snr_and_{interval_percent}_ci_containment"
                ),
                "notes": notes,
            }
        )

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=GWTC5_RATE_COLUMNS)
            writer.writeheader()
            writer.writerows(summary_rows)
    return summary_rows


def load_lvk_detection_rates(
    rate_path: str | Path = GWTC5_LVK_RATE_PATH,
    *,
    detector_selection: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load LVK horizontal-line rates keyed by model rate field.

    Documentation notes:
    Parameters:
        rate_path (str | Path): Rate path used by this routine.
    Returns:
        dict[str, dict[str, Any]]: Result produced by ``load_lvk_detection_rates``.
    """

    detector = _normalize_lvk_detector_selection(detector_selection)
    with Path(rate_path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    loaded: dict[str, dict[str, Any]] = {}
    for row in rows:
        row_detector = _normalize_lvk_detector_selection(
            row.get("detector_selection") or None
        )
        if detector is not None and row_detector != detector:
            continue
        field = row["rate_field"]
        count = int(row["count"])
        tobs_yr = float(row["tobs_yr"])
        fallback_limits = _poisson_rate_limits(count, tobs_yr)
        fallback_68_limits = _poisson_rate_limits(count, tobs_yr, 0.68)
        loaded[field] = {
            **row,
            "count": count,
            "total_catalog_events": int(row["total_catalog_events"]),
            "selected_catalog_events": int(
                row.get("selected_catalog_events") or row["total_catalog_events"]
            ),
            "detector_selection": row_detector,
            "detector_active_fraction": float(
                row.get("detector_active_fraction") or 1.0
            ),
            "detector_snr_policy": _normalize_detector_snr_policy(
                row.get("detector_snr_policy") or "online"
            ),
            "detector_snr_threshold": float(
                row.get("detector_snr_threshold") or row["snr_threshold"]
            ),
            "snr_threshold": float(row["snr_threshold"]),
            "containment_interval_level": float(
                row.get("containment_interval_level", GWTC5_CATALOG_INTERVAL_LEVEL)
            ),
            "containment_interval_scale": float(
                row.get("containment_interval_scale", 1.0)
            ),
            "tobs_days": float(row["tobs_days"]),
            "tobs_yr": tobs_yr,
            "rate_yr": float(row["rate_yr"]),
            "poisson_stderr_yr": float(row["poisson_stderr_yr"]),
            "poisson_confidence_level": _row_float(
                row,
                "poisson_confidence_level",
                fallback_limits["poisson_confidence_level"],
            ),
            "poisson_count_lower": _row_float(
                row, "poisson_count_lower", fallback_limits["poisson_count_lower"]
            ),
            "poisson_count_upper": _row_float(
                row, "poisson_count_upper", fallback_limits["poisson_count_upper"]
            ),
            "poisson_count_upper_limit": _row_float(
                row,
                "poisson_count_upper_limit",
                fallback_limits["poisson_count_upper_limit"],
            ),
            "poisson_rate_lower_yr": _row_float(
                row, "poisson_rate_lower_yr", fallback_limits["poisson_rate_lower_yr"]
            ),
            "poisson_rate_upper_yr": _row_float(
                row, "poisson_rate_upper_yr", fallback_limits["poisson_rate_upper_yr"]
            ),
            "poisson_rate_upper_limit_yr": _row_float(
                row,
                "poisson_rate_upper_limit_yr",
                fallback_limits["poisson_rate_upper_limit_yr"],
            ),
            "poisson_68_confidence_level": _row_float(
                row,
                "poisson_68_confidence_level",
                fallback_68_limits["poisson_confidence_level"],
            ),
            "poisson_68_count_lower": _row_float(
                row, "poisson_68_count_lower", fallback_68_limits["poisson_count_lower"]
            ),
            "poisson_68_count_upper": _row_float(
                row, "poisson_68_count_upper", fallback_68_limits["poisson_count_upper"]
            ),
            "poisson_68_count_upper_limit": _row_float(
                row,
                "poisson_68_count_upper_limit",
                fallback_68_limits["poisson_count_upper_limit"],
            ),
            "poisson_68_rate_lower_yr": _row_float(
                row,
                "poisson_68_rate_lower_yr",
                fallback_68_limits["poisson_rate_lower_yr"],
            ),
            "poisson_68_rate_upper_yr": _row_float(
                row,
                "poisson_68_rate_upper_yr",
                fallback_68_limits["poisson_rate_upper_yr"],
            ),
            "poisson_68_rate_upper_limit_yr": _row_float(
                row,
                "poisson_68_rate_upper_limit_yr",
                fallback_68_limits["poisson_rate_upper_limit_yr"],
            ),
        }
    if detector is not None and not loaded:
        raise ValueError(
            f"{rate_path} does not contain LVK rates for detector_selection={detector!r}"
        )
    return loaded
