"""Distributions of individual capture samples and intrinsic merger rates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numba import njit
from matplotlib.ticker import (
    LogFormatterMathtext, LogFormatterSciNotation, LogLocator, MaxNLocator,
    NullFormatter, ScalarFormatter,
)

if __package__:
    from .style import PowerTen, format_value_error
else:
    from style import PowerTen, format_value_error


@njit
def seed_spin_histograms(seed):
    """Seed the calling thread for serial draws from sample_initial_spin.

    Numba's parallel rate workers can have different random states from the
    thread that draws the spin samples for Fig. S16.
    """
    np.random.seed(seed)


SAMPLE_LABELS = {
    "M1": r"$M_1\ [M_\odot]$",
    "M1_initial": r"$M_{1,{\rm initial}}\ [M_\odot]$",
    "M2": r"$M_2\ [M_\odot]$",
    "Mtot": r"$M_{\rm tot}\ [M_\odot]$",
    "q": r"$q=M_2/M_1$",
    "MSMBH": r"$M_{\rm SMBH}\ [M_\odot]$",
    "r_pc": r"$r\ [{\rm pc}]$",
    "r_over_rG": r"$r/r_{g,{\rm SMBH}}$",
    "rho_p0": r"$\rho_{p,0}$",
    "wbar": r"$\bar w$",
    "Xi_1": r"$\chi_{1,{\rm initial}}$",
    "BH_age_1_yr": r"$t_{\rm BH,1}\ [{\rm yr}]$",
    "cloud_alpha1": r"$\alpha_{1,{\rm initial}}$",
    "cloud_alpha1_current": r"$\alpha_1(t)$",
    "cloud_chi1_current": r"$\chi_1(t)$",
    "alpha_bh_density_1": r"$\alpha_{{\rm BH},1}$",
    "alpha_bh_density_2": r"$\alpha_{{\rm BH},2}$",
    "qc1": r"$q_{c,1}$",
    "qc211_1": r"$q_{c,211,1}$",
    "qc322_1": r"$q_{c,322,1}$",
    "cloud_mode_1": r"${\rm dominant\ cloud\ mode}$",
    "inclination": r"$\cos\iota$",
    "dL_max_Mpc": r"$d_{L,{\rm max}}\ [{\rm Mpc}]$",
}

LOG_SAMPLE_FIELDS = {
    "M1",
    "M1_initial",
    "M2",
    "Mtot",
    "MSMBH",
    "r_pc",
    "r_over_rG",
    "rho_p0",
    "wbar",
    "BH_age_1_yr",
    "cloud_alpha1",
    "cloud_alpha1_current",
    "qc1",
    "qc211_1",
    "qc322_1",
    "dL_max_Mpc",
}

DEFAULT_SAMPLE_QUANTITIES = (
    "M1",
    "M1_initial",
    "M2",
    "Mtot",
    "q",
    "MSMBH",
    "r_pc",
    "r_over_rG",
    "rho_p0",
    "wbar",
    "Xi_1",
    "BH_age_1_yr",
    "cloud_alpha1",
    "cloud_alpha1_current",
    "cloud_chi1_current",
    "alpha_bh_density_1",
    "alpha_bh_density_2",
    "qc1",
    "qc211_1",
    "qc322_1",
    "cloud_mode_1",
    "inclination",
    "dL_max_Mpc",
)


def _pi_fraction_label(angle: float) -> str:
    r"""Format a radian angle as a rational multiple of pi.

    Args:
        angle (float): Angle in radians.

    Returns:
        str: Matplotlib math-text label such as ``$\frac{\pi}{3}$``.
    """
    fraction = Fraction(float(angle) / np.pi).limit_denominator(24)
    numerator = fraction.numerator
    denominator = fraction.denominator
    if numerator == 0:
        return "$0$"
    coefficient = (
        "" if numerator == 1 else "-" if numerator == -1 else str(numerator)
    )
    if denominator == 1:
        return rf"${coefficient}\pi$"
    numerator_text = rf"{coefficient}\pi"
    return rf"$\frac{{{numerator_text}}}{{{denominator}}}$"


def _cos_tick_label(value: float) -> str:
    """Format a cos(iota) tick compactly."""

    rounded = 0.0 if abs(value) < 5.0e-13 else float(value)
    if np.isclose(rounded, -1.0) or np.isclose(rounded, 0.0) or np.isclose(rounded, 1.0):
        return f"${rounded:.0f}$"
    label = f"{rounded:.3f}".rstrip("0").rstrip(".")
    return f"${label}$"


def _set_inclination_cos_ticks(ax: Axes, values: np.ndarray | None = None) -> None:
    """Use five readable cosine ticks, independently of the inclination grid."""

    ax.set_xlim(-1.0, 1.0)
    centers = np.asarray([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xticks(centers)
    ax.set_xticklabels([_cos_tick_label(center) for center in centers])
    ax.tick_params(axis="x", labelrotation=0)


def _inclination_cos_values(angles: np.ndarray) -> np.ndarray:
    """Convert stored inclination angles to the sampled variable cos(iota).

    u = cos(iota), in [-1,1], for iota in radians. The isotropic angle
    average of Khalaf et al. (arXiv:2609.12052v1), Eq. (S54), has measure du/2.
    """

    return np.clip(np.cos(np.asarray(angles, dtype=float)), -1.0, 1.0)


def _inclination_cos_bins(values: np.ndarray) -> np.ndarray:
    """Voronoi bins for tabulated inclinations in cos(iota).

    For ordered centers u_i = cos(iota_i), the interior edges are
    (u_i+u_(i+1))/2 and the outer edges are +/-1. This is a histogram
    convention for the isotropic angle measure of Khalaf et al. (arXiv:2609.12052v1),
    Eq. (S54).

    The MC stores the nearest tabulated inclination angle, not the original
    continuous random cos(iota).  Binning each row by its Voronoi cell in
    cos(iota) shows the underlying isotropic draw as a flat density.
    """

    centers = np.unique(np.asarray(values, dtype=float))
    centers = centers[np.isfinite(centers)]
    if centers.size <= 1:
        return np.asarray([-1.0, 1.0])
    centers = np.sort(np.clip(centers, -1.0, 1.0))
    midpoints = 0.5 * (centers[:-1] + centers[1:])
    edges = np.concatenate(([-1.0], midpoints, [1.0]))
    return np.unique(edges)


def _set_cloud_mode_ticks(ax: Axes) -> None:
    """Show the categorical cloud-mode diagnostic with readable labels.

    Documentation notes:
    Parameters:
        ax (Axes): Ax used by this routine.
    Returns:
        None: Result produced by ``_set_cloud_mode_ticks``.
    """

    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["$\\rm no\\ cloud$", "$211$", "$322$"], rotation=0)


def _distribution_values(
    samples: Mapping[str, np.ndarray],
    quantity: str,
    weight_field: str | None,
    valid_only: bool,
    selection_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Select finite values and optional weights for one sample quantity.

    Args:
        samples (Mapping[str, np.ndarray]): Column-oriented event catalog.
        quantity (str): Sample field to plot.
        weight_field (str | None): Weight column, or ``None`` for raw counts.
        valid_only (bool): Exclude rejected Monte Carlo draws when true.
        selection_mask (np.ndarray | None): Additional Boolean event selection.

    Returns:
        tuple[np.ndarray, np.ndarray | None]: Filtered values and optional
        positive finite weights.
    """
    if quantity not in samples:
        raise KeyError(f"sample quantity not found: {quantity}")
    values = np.asarray(samples[quantity], dtype=float)
    mask = np.isfinite(values)
    if valid_only:
        if "valid" not in samples:
            raise KeyError("sample catalog has no 'valid' field")
        mask &= np.asarray(samples["valid"], dtype=bool)
    if selection_mask is not None:
        selected = np.asarray(selection_mask, dtype=bool)
        if selected.shape != values.shape:
            raise ValueError(
                f"selection_mask has shape {selected.shape}; expected {values.shape}"
            )
        mask &= selected

    weights = None
    if weight_field is not None:
        if weight_field not in samples:
            raise KeyError(f"sample weight not found: {weight_field}")
        all_weights = np.asarray(samples[weight_field], dtype=float)
        mask &= np.isfinite(all_weights) & (all_weights > 0.0)
        weights = all_weights[mask]
    return values[mask], weights


def plot_quantity_distribution(
    samples: Mapping[str, np.ndarray],
    quantity: str,
    *,
    ax: Axes | None = None,
    weight_field: str | None = "detection_weight",
    valid_only: bool = True,
    bins: int | Sequence[float] = 40,
    log_x: bool | None = None,
    log_y: bool = False,
    color: str = "C0",
    alpha: float = 0.65,
    label: str | None = None,
    fill: bool | None = None,
    selection_mask: np.ndarray | None = None,
    qc_min: float = 1e-5,
) -> tuple[Axes, np.ndarray, np.ndarray]:
    """Plot the one-dimensional distribution ``p(Q)`` of a sample quantity.

    Within the histogram edges, the density is p_j = W_j/(Delta Q_j sum_k W_k),
    where W_j is the sum of sample weights in bin j (or its sample count).
    For rate-weighted samples this normalizes a histogram of
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S58), (S65).

    Args:
        samples (Mapping[str, np.ndarray]): Column-oriented event catalog.
        quantity (str): Sample field ``Q`` to plot.
        ax (Axes | None): Existing axis, or ``None`` to create one.
        weight_field (str | None): Detection or merger weight, or ``None``.
        valid_only (bool): Exclude rejected samples when true.
        bins (int | Sequence[float]): Histogram bin count or explicit edges.
        log_x (bool | None): Use logarithmic bins and x scale when true.
        log_y (bool): Use a logarithmic probability-density axis when true.
        color (str): Matplotlib histogram color.
        alpha (float): Histogram fill opacity.
        label (str | None): Optional legend label.
        fill (bool | None): Fill histogram steps, or choose from ``log_y``.
        selection_mask (np.ndarray | None): Additional Boolean event selection.
        qc_min (float): Minimum cloud fraction retained in ``qc1``, ``qc211_1``
            and ``qc322_1`` panels; other quantities are unaffected.

    Returns:
        tuple[Axes, np.ndarray, np.ndarray]: Axis, normalized probability
        density, and bin edges. The density integrates to one with respect to
        ``Q``, conditional on the panel's finite/logarithmic and cloud-fraction
        cuts. Cloud modes instead show weighted category probabilities.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.0, 3.8))
    values, weights = _distribution_values(
        samples, quantity, weight_field, valid_only, selection_mask
    )
    if quantity == "inclination":
        values = _inclination_cos_values(values)
    is_qc = quantity in {"qc1", "qc211_1", "qc322_1"}
    if not np.isfinite(qc_min) or qc_min < 0:
        raise ValueError("qc_min must be finite and nonnegative")
    field_label = SAMPLE_LABELS.get(quantity, quantity)
    if is_qc:
        qc_cut_label = LogFormatterSciNotation()(qc_min).strip("$")
        keep = values >= qc_min
        values = values[keep]
        if weights is not None:
            weights = weights[keep]
    use_log = quantity in LOG_SAMPLE_FIELDS if log_x is None else log_x
    if use_log:
        positive = values > 0.0
        values = values[positive]
        if weights is not None:
            weights = weights[positive]
    if values.size == 0:
        # An empty overlay must not hide an already populated baseline.
        if not ax.patches and not ax.texts:
            if is_qc:
                message = rf"${{\rm No\ samples\ with}}\ q_c\geq {qc_cut_label}$"
            elif quantity == "wbar" and np.all(~np.isfinite(samples[quantity])):
                message = (r"${\rm Speed\ integrated\ out}$" "\n"
                           r"${\rm (no\ sampled\ values)}$")
            else:
                message = r"${\rm No\ samples\ in\ plotted\ range}$"
            ax.set_title(field_label, fontsize=14)
            ax.text(0.5, 0.5, message, transform=ax.transAxes,
                    ha="center", va="center", fontsize=12)
            ax.set_axis_off()
        return ax, np.asarray([]), np.asarray([])

    histogram_bins: int | Sequence[float] = bins
    if quantity == "cloud_mode_1":
        # This is not a continuous physical variable.  It is a diagnostic flag
        # written by the MC: 0 = no cloud above threshold, 211 = 211 wins,
        # 322 = 322 wins.  Fixed bins keep the three categories visible and
        # stable across total/selected overlays.
        if not np.all(np.isin(values, [0, 211, 322])):
            raise ValueError("cloud_mode_1 must contain only 0, 211 or 322")
        values = np.searchsorted([0, 211, 322], values)
        histogram_bins = np.asarray([-0.5, 0.5, 1.5, 2.5])
        use_log = False
    elif quantity == "inclination" and isinstance(bins, int):
        histogram_bins = _inclination_cos_bins(values)
    if use_log and isinstance(bins, int):
        lower, upper = np.min(values), np.max(values)
        if upper == lower:
            lower, upper = lower / 1.1, upper * 1.1
        histogram_bins = np.geomspace(lower, upper, bins + 1)

    weighted_counts, edges = np.histogram(
        values,
        bins=histogram_bins,
        weights=weights,
    )
    widths = np.diff(edges)
    normalization = np.sum(weighted_counts)
    if normalization <= 0.0 or np.any(widths <= 0.0):
        raise ValueError("histogram bins and sample weights must have positive mass")
    hist = weighted_counts / (normalization * widths)
    ax.stairs(
        hist,
        edges,
        fill=not log_y if fill is None else fill,
        color=color,
        alpha=alpha,
        label=label,
    )
    if use_log:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    if log_y:
        ax.set_yscale("log", nonpositive="clip")
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        formatter = ScalarFormatter(useMathText=True, useOffset=False)
        formatter.set_powerlimits((-3, 4))
        ax.yaxis.set_major_formatter(formatter)
    if quantity == "inclination":
        _set_inclination_cos_ticks(ax, values)
    elif quantity == "cloud_mode_1":
        _set_cloud_mode_ticks(ax)

    if is_qc:
        field_label += f"\n($q_c\\geq {qc_cut_label}$)"
    ax.set_xlabel(field_label, fontsize=14)
    ax.set_ylabel(r"${\rm Probability}$" if quantity == "cloud_mode_1" else r"$p(Q)$",
                  fontsize=14)
    ax.tick_params(axis="both", labelsize=11)
    ax.yaxis.get_offset_text().set_fontsize(11)
    ax.grid(alpha=0.2)
    if label:
        ax.legend(frameon=False, fontsize=11)
    return ax, hist, edges


def plot_sample_distributions(
    samples: Mapping[str, np.ndarray],
    output_path: str | Path,
    *,
    quantities: Sequence[str] = DEFAULT_SAMPLE_QUANTITIES,
    weight_field: str | None = None,
    valid_only: bool = True,
    include_total: bool = True,
    selection_mask: np.ndarray | None = None,
    selection_label: str = "Selected samples",
    bins: int = 40,
    log_y: bool = False,
    ncols: int = 4,
    title: str | None = None,
    qc_min: float = 1e-5,
) -> tuple[Figure, np.ndarray]:
    """Save a multi-panel PDF of event-sample distributions.

    Args:
        samples (Mapping[str, np.ndarray]): Column-oriented event catalog.
        output_path (str | Path): Destination PDF path.
        quantities (Sequence[str]): Sample fields shown in separate panels.
        weight_field (str | None): Detection or merger weight, or ``None``.
        valid_only (bool): Exclude rejected samples when true.
        include_total (bool): Plot both all attempted and valid samples. When
            false, ``valid_only`` selects the single population to plot.
        selection_mask (np.ndarray | None): Boolean cut defining the selected
            population. It is intersected with ``valid`` when ``valid_only``
            is true.
        selection_label (str): Legend label for the selected population.
        bins (int): Histogram bins per panel.
        log_y (bool): Use logarithmic probability-density axes when true.
        ncols (int): Number of panel columns.
        title (str | None): Optional figure title.
        qc_min (float): Minimum cloud fraction for the three ``qc`` panels.
            Their densities are normalized after this cut; other panels and
            the input catalog are unchanged.

    Returns:
        tuple[Figure, np.ndarray]: Figure and two-dimensional axes array.
    """
    available = [quantity for quantity in quantities if quantity in samples]
    if not available:
        raise ValueError("none of the requested sample quantities are available")
    if selection_mask is not None:
        selected = np.asarray(selection_mask, dtype=bool)
        expected_shape = np.asarray(samples[available[0]]).shape
        if selected.shape != expected_shape:
            raise ValueError(
                f"selection_mask has shape {selected.shape}; expected {expected_shape}"
            )
        effective_selection = selected.copy()
        if valid_only:
            effective_selection &= np.asarray(samples["valid"], dtype=bool)
        if not np.any(effective_selection):
            raise ValueError("selection_mask selects no samples")
    nrows = int(np.ceil(len(available) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.8 * ncols, 3.0 * nrows),
        constrained_layout=True,
        squeeze=False,
    )
    for index, (ax, quantity) in enumerate(zip(axes.flat, available)):
        if selection_mask is not None:
            shared_edges: int | Sequence[float] = bins
            if include_total:
                baseline_label = "Valid" if valid_only else "All"
                _, _, shared_edges = plot_quantity_distribution(
                    samples,
                    quantity,
                    ax=ax,
                    weight_field=weight_field,
                    qc_min=qc_min,
                    valid_only=valid_only,
                    bins=bins,
                    log_y=log_y,
                    color="C1",
                    alpha=0.8,
                    label=baseline_label if index == 0 else None,
                    fill=False,
                )
            plot_quantity_distribution(
                samples,
                quantity,
                ax=ax,
                weight_field=weight_field,
                qc_min=qc_min,
                valid_only=valid_only,
                selection_mask=selection_mask,
                bins=shared_edges if np.size(shared_edges) else bins,
                log_y=log_y,
                color="C0",
                alpha=0.9,
                label=selection_label if index == 0 else None,
                fill=False if include_total else None,
            )
            if quantity == "inclination" and include_total:
                baseline_angles, _ = _distribution_values(
                    samples, quantity, None, valid_only
                )
                _set_inclination_cos_ticks(
                    ax, _inclination_cos_values(baseline_angles)
                )
        elif include_total:
            _, _, shared_edges = plot_quantity_distribution(
                samples,
                quantity,
                ax=ax,
                weight_field=weight_field,
                qc_min=qc_min,
                valid_only=False,
                bins=bins,
                log_y=log_y,
                color="C1",
                alpha=0.8,
                label="All samples" if index == 0 else None,
                fill=False,
            )
            plot_quantity_distribution(
                samples,
                quantity,
                ax=ax,
                weight_field=weight_field,
                qc_min=qc_min,
                valid_only=True,
                bins=shared_edges if np.size(shared_edges) else bins,
                log_y=log_y,
                color="C0",
                alpha=0.9,
                label="Valid samples" if index == 0 else None,
                fill=False,
            )
            if quantity == "inclination":
                all_angles, _ = _distribution_values(
                    samples, quantity, None, valid_only=False
                )
                _set_inclination_cos_ticks(ax, _inclination_cos_values(all_angles))
        else:
            plot_quantity_distribution(
                samples,
                quantity,
                ax=ax,
                weight_field=weight_field,
                qc_min=qc_min,
                valid_only=valid_only,
                bins=bins,
                log_y=log_y,
            )
    for ax in axes.flat[len(available):]:
        ax.set_visible(False)
    weighting = "raw" if weight_field is None else weight_field.replace("_", " ")
    fig.suptitle(title or f"Event distributions: {weighting}")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, format="pdf", bbox_inches="tight")
    return fig, axes


def plot_intrinsic_rate_distributions(
    models, panels, output_path, *, title=None, layout="standard",
):
    """Compare absolute intrinsic-rate histograms with independent-batch errors.

    For equal-sized batches b, dR/dQ in bin j is estimated by
    mean_b [sum_(i in b,j) w_i/(N_b Delta Q_j)]. This histograms the
    intrinsic rate measure of Khalaf et al. (arXiv:2609.12052v1), Eq. (S58).

    ``models`` maps legend labels to (DetectionRateEstimate, sample catalog).
    ``panels`` contains (field, edges, log_coordinate, xlabel, ylabel) tuples.
    Catalog merger weights are in Mpc^-3 yr^-1; output densities are in
    Gpc^-3 yr^-1 per linear unit or per dex. Edges must cover every positive
    valid draw. Bands are +/- one batch standard error, not 90% intervals.
    The influence-radius and segregation comparisons put totals beside the
    panels and draw errors at bin centers. The standard layout lists totals
    in the legend and shades the full bin widths.
    """
    side_legends = {"influence": ((1.15, 1.11), 2), "segregation": ((1., 1.1), 5)}
    if layout != "standard" and layout not in side_legends:
        raise ValueError(f"Unknown intrinsic-rate layout {layout!r}")
    side_totals = layout in side_legends
    fig, axes = plt.subplots(int(np.ceil(len(panels)/2)), 2, figsize=(8, 6),
                             constrained_layout=True, squeeze=False)
    maxima = np.zeros(len(panels))
    for model_index, (label, (estimate, catalog)) in enumerate(models.items()):
        valid = (catalog['valid'] & np.isfinite(catalog['merger_weight'])
                 & (catalog['merger_weight'] > 0))
        batch_ids = np.asarray(catalog['batch_id'])
        batch_size = estimate.n_samples // estimate.n_batches
        np.testing.assert_array_equal(
            np.bincount(batch_ids, minlength=estimate.n_batches), batch_size)
        total = 1e9 * estimate.mean.rate_merger
        total_error = 1e9 * estimate.stderr.rate_merger
        color = f'C{model_index}'
        rate_text = rf"{{\cal R}}={format_value_error(total, total_error)}"
        if side_totals:
            legend = label
            fig.text(1.025, 0.6 - 0.05 * model_index,
                     rf"${rate_text}\ \mathrm{{Gpc}}^{{-3}}\,\mathrm{{yr}}^{{-1}}$",
                     fontsize=16, color=color)
        else:
            legend = f"{label}, ${rate_text}$"
        for panel_index, (ax, panel) in enumerate(zip(axes.flat, panels)):
            field, edges, logarithmic, xlabel, ylabel = panel
            widths = np.diff(np.log10(edges)) if logarithmic else np.diff(edges)
            if np.any(~np.isfinite(widths)) or np.any(widths <= 0):
                raise ValueError('Histogram edges must be finite and strictly increasing')
            batches = []
            for batch in range(estimate.n_batches):
                selected = valid & (batch_ids == batch)
                counts = np.histogram(catalog[field][selected], bins=edges,
                    weights=1e9*catalog['merger_weight'][selected]/batch_size)[0]
                batches.append(counts / widths)
            batches = np.asarray(batches)
            rate = batches.mean(axis=0)
            error = batches.std(axis=0, ddof=1)/np.sqrt(estimate.n_batches)
            np.testing.assert_allclose(np.sum(rate*widths), total, rtol=2e-12)
            maxima[panel_index] = max(maxima[panel_index], rate.max())
            ax.stairs(rate, edges, color=color, linewidth=1.8, label=legend)
            floor = .01 * rate if side_totals else np.finfo(float).tiny
            lower = np.where(rate > 0, np.maximum(rate - error, floor), np.nan)
            upper = np.where(rate > 0, rate + error, np.nan)
            if side_totals:
                centers = (np.sqrt(edges[:-1] * edges[1:]) if logarithmic else
                           .5 * (edges[:-1] + edges[1:]))
                ax.fill_between(centers, lower, upper, step="mid", color=color,
                                alpha=.16, linewidth=0)
            else:
                ax.stairs(upper, edges, baseline=lower, fill=True,
                          color=color, alpha=.16, linewidth=0)
            ax.set_xlabel(xlabel, fontsize=16)
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_yscale('log')
            if logarithmic:
                ax.set_xscale('log')
            ax.grid(alpha=.2, which='both')
    for ax, maximum in zip(axes.flat, maxima):
        ax.set_ylim(1e-4*maximum, 2*maximum)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if side_totals:
        anchor, columns = side_legends[layout]
        fig.legend(handles=handles, frameon=False, fontsize=12, bbox_to_anchor=anchor,
                   ncols=columns)
    else:
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, 1.0),
                   frameon=False, fontsize=12, ncols=2)
    fig.suptitle(title, fontsize=18, y=1.15 if side_totals else 1.20)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, format='pdf', bbox_inches='tight')
    return fig, axes


def plot_population_prescriptions(
    comparison_catalog, prescriptions, output_path, *, cloud, layout, title,
):
    """Compare influence radii or mass segregation at fixed capture physics.

    Each model uses the same bin edges and the absolute batch-averaged
    densities from plot_intrinsic_rate_distributions. Verify that the sum
    of valid event weights divided by all draws recovers the merger rate.
    """
    models = {}
    radii, ratios = [], []
    for label, prescription in prescriptions.items():
        estimate, catalog = comparison_catalog(cloud=cloud, **prescription)
        weights = catalog["merger_weight"]
        valid = catalog["valid"] & np.isfinite(weights) & (weights > 0)
        np.testing.assert_allclose(
            weights[valid].sum() / estimate.n_samples, estimate.mean.rate_merger, rtol=2e-12,
        )
        models[label] = (estimate, catalog)
        radii.append(catalog["r_pc"][valid])
        ratios.append(catalog["q"][valid])
        print(f"{label:42s}: R_merge = {1e9 * estimate.mean.rate_merger:.4g} "
              f"+/- {1e9 * estimate.stderr.rate_merger:.2g} Gpc^-3 yr^-1")

    # Use one set of bin edges across all prescriptions in this figure.
    r, q = np.concatenate(radii), np.concatenate(ratios)
    params = comparison_catalog.parameters
    r_edges = np.geomspace(np.nextafter(r.min(), 0.), np.nextafter(r.max(), np.inf), 41)
    q_edges = np.linspace(np.nextafter(q.min(), -np.inf), np.nextafter(q.max(), np.inf), 31)
    mass_edges = np.linspace(2 * params["MBH_MIN"], 2 * params["MBH_MAX"], 31)
    host_edges = np.geomspace(params["MSMBH_MIN"], params["MSMBH_MAX"], 31)
    panels = (
        ("r_pc", r_edges, True, r"$r\ [{\rm pc}]$",
         r"$d{\cal R}/d\log_{10}(r/{\rm pc})\ [\mathrm{Gpc}^{-3}\,\mathrm{yr}^{-1}\,\mathrm{dex}^{-1}]$"),
        ("Mtot", mass_edges, False, r"$M_{\rm tot}\ [M_\odot]$",
         r"$d{\cal R}/dM_{\rm tot}\ [\mathrm{Gpc}^{-3}\,\mathrm{yr}^{-1}\,M_\odot^{-1}]$"),
        ("q", q_edges, False, r"$q=M_2/M_{1,\mathrm{f}}$",
         r"$d{\cal R}/dq\ [\mathrm{Gpc}^{-3}\,\mathrm{yr}^{-1}]$"),
        ("MSMBH", host_edges, True, r"$M_{\rm SMBH}\ [M_\odot]$",
         r"$d{\cal R}/d\log_{10}(M_{\rm SMBH}/M_\odot)\ [\mathrm{Gpc}^{-3}\,\mathrm{yr}^{-1}\,\mathrm{dex}^{-1}]$"),
    )
    return plot_intrinsic_rate_distributions(
        models, panels, output_path, layout=layout, title=title,
    )


def plot_capture_channels(comparison_catalog, p0, output_path, *, rg_pc_per_msun):
    r"""Compare GW and cloud capture with the same segregation parameter.

    Express nuclear radii as r/r_g = r c^2/(G M_SMBH), where rg_pc_per_msun
    is G/c^2 in pc per solar mass. Use independent batches to estimate
    errors on the rate densities of arXiv:2609.12052v1, Eq. (S58).
    """
    comparison_parameters = comparison_catalog.parameters
    models = {}
    for label, cloud_enabled in ((r"${\rm SC\textrm{-}enhanced}$", True),
                                  (r"${\rm GW\textrm{-}capture}$", False)):
        estimate, catalog = comparison_catalog(cloud=cloud_enabled, p0=p0)
        catalog = dict(catalog)
        catalog["r_over_rG"] = catalog["r_pc"] / (rg_pc_per_msun * catalog["MSMBH"])
        models[label] = (estimate, catalog)
        print(f"{label}, p0={p0}: R_merge = {1e9*estimate.mean.rate_merger:.5g} "
              f"+/- {1e9*estimate.stderr.rate_merger:.3g} Gpc^-3 yr^-1 (MC standard error); "
              f"{estimate.n_samples:,} samples, {estimate.n_batches} batches")

    panels = []
    for field, logarithmic, n_edges, xlabel, ylabel in (
        ("r_over_rG", True, 41, r"$r/r_{g,{\rm SMBH}}$",
         r"$d{\cal R}/d\log_{10}(r/r_{g,{\rm SMBH}})\ [{\rm Gpc}^{-3}\,{\rm yr}^{-1}\,{\rm dex}^{-1}]$"),
        ("Mtot", False, 31, r"$M_{\rm tot}\ [M_\odot]$",
         r"$d{\cal R}/dM_{\rm tot}\ [{\rm Gpc}^{-3}\,{\rm yr}^{-1}\,M_\odot^{-1}]$"),
        ("q", False, 31, r"$q=M_2/M_{1,{\rm f}}$",
         r"$d{\cal R}/dq\ [{\rm Gpc}^{-3}\,{\rm yr}^{-1}]$"),
        ("MSMBH", True, 41, r"$M_{\rm SMBH}\ [M_\odot]$",
         r"$d{\cal R}/d\log_{10}(M_{\rm SMBH}/M_\odot)\ [{\rm Gpc}^{-3}\,{\rm yr}^{-1}\,{\rm dex}^{-1}]$"),
    ):
        values = np.concatenate([
            cat[field][cat["valid"] & (cat["merger_weight"] > 0)]
            for _, cat in models.values()
        ])
        edge_limits = (np.nextafter(values.min(), -np.inf),
                       np.nextafter(values.max(), np.inf), n_edges)
        edges = np.geomspace(*edge_limits) if logarithmic else np.linspace(*edge_limits)
        panels.append((field, edges, logarithmic, xlabel, ylabel))

    return plot_intrinsic_rate_distributions(
        models, panels, output_path,
        title=r"${\rm Segregation\ comparison},\ p_0=" + str(p0) + "$" + "\n"
              + rf"$\mu={PowerTen(comparison_parameters['mu']).strip('$')}\ {{\rm eV}},\ f={PowerTen(comparison_parameters['cloud_f_GeV']).strip('$')}\ {{\rm GeV}}$",
    )
