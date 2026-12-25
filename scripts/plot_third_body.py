"""Plot pre-capture flybys, post-capture timescales and paired O4 rate comparisons."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullFormatter
import numpy as np


_STYLE = {
    'font.size': 13, 'axes.labelsize': 16, 'axes.titlesize': 15,
    'xtick.labelsize': 12.8, 'ytick.labelsize': 12.8,
    'axes.linewidth': .85, 'axes.axisbelow': True, 'axes.titlepad': 7,
    'xtick.major.width': .8, 'ytick.major.width': .8,
    'legend.frameon': False, 'legend.fontsize': 11.5,
    'lines.solid_capstyle': 'round', 'lines.dash_capstyle': 'butt',
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
}
BLUE, GRAY, RED, VIOLET, BROWN = '#1f77b4', '#34383d', '#d62728', '#9467bd', '#8c564b'
MODEL = r"$M_{\max}=100\,M_\odot,\quad \beta=1,\quad f=10^{19}\,\mathrm{GeV}$"
JOINT = r"$q<0.3,\ M_1>50\,M_\odot$"
TIME = r"$\tau_{\rm 3rd}<\tau_{\rm GW}$"
MASS = r"$\mu\ \,[\mathrm{eV}]$"


def _grid(ax):
    ax.grid(which='major', color='#e4e5e6', lw=.52)


@mpl.rc_context(_STYLE)
def plot_encounter_distribution(distribution, *, gw_only=False):
    """Plot the normalized rate per dex, optionally for GW capture alone."""
    edges = distribution["edges"]
    fig, ax = plt.subplots(figsize=(6.55, 4.34))
    ax.axvspan(-20., 0., color=RED, alpha=.085, ec='none', zorder=-3)
    ax.set_yscale("log")
    ax.set_xlim(-20., 28.)
    ax.set_ylim(1.e-6, 1.)
    ax.set_ylabel(r"$\mathrm{Probability\ density}\ \,[\mathrm{dex}^{-1}]$")
    ax.set_xlabel(r"$\tau_{\rm 3rd}/\tau_{\rm GW}$")
    ax.set_title("GW capture" if gw_only else
                 r"$\mu=10^{-13}\,\mathrm{eV},\quad f=10^{19}\,\mathrm{GeV}$")
    ax.xaxis.set_major_locator(MultipleLocator(6))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: '$1$' if v == 0 else rf'$10^{{{int(v)}}}$'))
    _grid(ax)
    ax.axvline(0., color=RED, ls=(0, (4, 2.3)), lw=1.55)
    ax.text(.038, .925, TIME, color='#9a2528', va='center', transform=ax.transAxes, fontsize=13.5)
    curves = [('GW', 'GW capture', GRAY, 1.55)]
    if not gw_only:
        curves.insert(0, ('SC', 'SC-enhanced', BLUE, 1.8))
    for index, (name, label, col, lw) in enumerate(curves):
        ax.stairs(distribution[name]["per_dex"], edges, baseline=None, color=col, lw=lw,
                  zorder=3-index)
        y = .843 - .073*index
        ax.text(.038, y, label, color=col, va='center', fontsize=11.5, transform=ax.transAxes)
        ax.text(.326, y, "$"+rf"{100*distribution[name]['fraction']:.2f}\%$", color=col, ha='right',
                va='center', fontsize=12, transform=ax.transAxes)
    return fig


def _tick_mass(ax):
    ax.set_xscale('log')
    ax.set_xlim(9.6e-15, 3.14e-12)
    ax.xaxis.set_major_locator(FixedLocator([1e-14, 3e-14, 1e-13, 3e-13, 1e-12, 3e-12]))

    def label(x, _):
        decade = int(np.floor(np.log10(x)))
        prefix = '' if x/10.**decade < 1.5 else r'3\!\times\!'
        return '$'+prefix+'10^{'+str(decade)+'}$'

    ax.xaxis.set_major_formatter(FuncFormatter(label))
    ax.xaxis.set_minor_formatter(NullFormatter())
    _grid(ax)


@mpl.rc_context(_STYLE)
def plot_joint_veto(scan, limits):
    """Plot the joint detection rate and paired fractional decrease with one-SE errors."""
    t = scan["joint"]
    x = t['mu_eV']
    fig, (ax, sub) = plt.subplots(2, 1, figsize=(7.1, 5.85), sharex=True,
                                  gridspec_kw={'height_ratios': [2.05, 1], 'hspace': .062})
    for a in (ax, sub):
        _tick_mass(a)
    ax.set_title(MODEL)
    ax.set_ylim(0, 14.5)
    ax.set_ylabel(r"$\mathcal{R}_{\rm det}^{\rm joint}\ \,[\mathrm{yr}^{-1}]$")
    ax.yaxis.set_major_locator(MultipleLocator(3))
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.fill_between(x, t['veto_rate'], t['rate'], color=RED, alpha=.12, lw=0)
    ax.axhline(limits['joint'], lw=1.3, color=RED, ls=(0, (4, 2.5)), zorder=1)
    ax.annotate(r"\textbf{joint} $90\%$ limit, $" + f"{limits['joint']:.2f}" + r"\,\mathrm{yr}^{-1}$",
                (.977, limits['joint']), xycoords=('axes fraction', 'data'),
                xytext=(0, 3.5), textcoords='offset points', ha='right', va='bottom',
                color=RED, fontsize=11.2)
    for key, error, col, fill in [('rate', 'rate_se', GRAY, 'white'),
                                  ('veto_rate', 'veto_se', RED, RED)]:
        ax.errorbar(x, t[key], yerr=t[error], fmt='o-', lw=1.32, ms=4.25, color=col,
                    elinewidth=.9, capsize=1.8, mew=.95, mfc=fill)
    handles = [Line2D([], [], color=GRAY, marker='o', mfc='white', lw=1.35, ms=4.5,
                      label='Without veto'),
               Line2D([], [], color=RED, marker='o', lw=1.35, ms=4.5,
                      label='Veto if '+TIME)]
    leg = ax.legend(handles=handles, title=JOINT, loc='upper right', bbox_to_anchor=(1., .995),
                    handlelength=1.85, handletextpad=.6, labelspacing=.38, borderaxespad=.37)
    leg.get_title().set_fontsize(12)
    sub.set_ylim(0, 26.)
    sub.set_yticks([0, 10, 20])
    sub.yaxis.set_minor_locator(MultipleLocator(5))
    sub.fill_between(x, 0., t['flagged_pct'], color=RED, alpha=.075, lw=0)
    sub.errorbar(x, t['flagged_pct'], yerr=t['flagged_se_pp'], fmt='o-', c=RED,
                 lw=1.3, ms=3.35, capsize=1.7, mew=.9, elinewidth=.85)
    sub.set_ylabel(r"Reduction $[\%]$", fontsize=14)
    sub.set_xlabel(MASS)
    return fig


@mpl.rc_context(_STYLE)
def plot_selection_veto(scan, limits, reference):
    """Compare four selections with the full O4 scan and GWTC-5 posterior limits."""
    fig, axs = plt.subplots(2, 2, figsize=(9.5, 5.95), sharex=True,
                            gridspec_kw={'wspace': .16, 'hspace': .30, 'bottom': .195})
    spec = [('total', 'Total', BLUE, (1.8, 209.)),
            ('M1', r'$M_1>50\,M_\odot$', BROWN, (1.8, 46.)),
            ('q', r'$q<0.3$', VIOLET, (.4, 22.)),
            ('joint', r'\textbf{Joint}\quad '+JOINT, RED, (.4, 22.))]
    for ax, (key, label, color, lim) in zip(axs.flat, spec):
        t = scan[key]
        x = t['mu_eV']
        ax.set_title(label, fontsize=14, pad=5)
        ax.set_xlim(9.05e-15, 3.33e-12)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(*lim)
        ax.tick_params(labelsize=12)
        _grid(ax)
        ax.plot(reference['mu_eV'], reference[key], lw=1.15, c='#bac0c4')
        for series, error, col, fill in [('rate', 'rate_se', GRAY, 'white'),
                                         ('veto_rate', 'veto_se', color, color)]:
            ax.errorbar(x, t[series], yerr=t[error], color=col, fmt='o-', ms=3.4, mew=.9,
                        mfc=fill, capsize=1., lw=1., elinewidth=.78)
        ax.axhline(limits[key], c=color, lw=1., ls=(0, (4, 2)), zorder=1)
        ax.annotate(r'$R_{90}='+f"{limits[key]:.2f}"+r'$',
                    (.975, limits[key]), xycoords=('axes fraction', 'data'),
                    xytext=(0, 1.8), textcoords='offset points', ha='right', va='bottom',
                    fontsize=10.5, color=color)
    for ax in axs[:, 0]:
        ax.set_ylabel(r'$\mathcal{R}_{\rm det}\,[\mathrm{yr}^{-1}]$', fontsize=14)
    for ax in axs[1]:
        ax.set_xlabel(MASS, fontsize=14)
    handles = [
        Line2D([], [], color=GRAY, marker='o', mfc='white', ms=4, lw=1.2, label='Without veto'),
        Line2D([], [], color=GRAY, marker='o', ms=4, lw=1.2, label='Veto if '+TIME),
        Line2D([], [], color='#adb4bb', lw=1.4, label='Full mass scan'),
        Line2D([], [], color=GRAY, lw=1.1, ls=(0, (4, 2)), label=r'GWTC-5 $90\%$ upper limit'),
    ]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.51, .007),
               ncol=4, fontsize=11.5, columnspacing=1.5, handlelength=1.7, handletextpad=.55)
    fig.suptitle(MODEL, y=.997, fontsize=16)
    return fig


@mpl.rc_context(_STYLE)
def plot_flyby_histograms(samples, *, selection="intrinsic", radius=10.):
    """Compare local waiting and growth times and predict post-onset counts."""
    from .flyby import flyby_counts, flyby_summary

    fig, axes = plt.subplots(len(samples), 2, figsize=(11.8, 3.05*len(samples)+.5),
                             gridspec_kw={"width_ratios": (1.24, 1.)}, squeeze=False)
    fig.subplots_adjust(wspace=.23, hspace=.19, top=1.-.80/fig.get_figheight(), bottom=.12)
    label = ("Intrinsic mergers with a 211 cloud" if selection == "intrinsic"
             else r"O4 detections with a 211 cloud, $q<0.3$, $M_1>50\,M_\odot$")
    fig.suptitle(rf"{label} $\quad\vert\quad r_{{\rm p}} < {radius:g}\,r_{{\rm B}}$",
                 y=.995, fontsize=17)
    colors = ("#cf6818", "#07836d", "#265aab")
    labels = (r"Cloud growth $t_{\rm SR}$", r"BH age $t_{\rm age}$",
              r"Mean wait $t_{\rm flyby}$")
    axes[0, 0].legend([Line2D([], [], lw=2.5, color=c) for c in colors], labels,
                      loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3, borderaxespad=0.,
                      handlelength=1.3, columnspacing=1.25, handletextpad=.45, fontsize=12.3)
    axes[0, 1].set_title("Candidate flybys after cloud formation")
    # The 30 r_B cut includes waiting times below 100 yr in the inner cusp.
    bins = np.arange(1., 15.01, .25)
    ymax = 0.
    for row, (s, (ax, bars)) in enumerate(zip(samples, axes, strict=True)):
        stats = flyby_summary(s, selection, radius)
        weight = s[selection] / s[selection].sum()
        rate, = s["rates"][s["radii"] == radius]
        for t, color in zip((s["onset"], s["age"], 1./rate), colors, strict=True):
            hist = np.histogram(np.log10(t), bins, weights=weight)[0]
            if not np.isclose(hist.sum(), 1.):
                raise ValueError("Extend the timescale histogram to cover all hosts")
            density = hist/np.diff(bins)
            ymax = max(ymax, density.max())
            ax.stairs(density, bins, color=color, fill=True, alpha=.13)
            ax.stairs(density, bins, color=color, lw=1.6)
        mass = r"10^{-13}" if s["mu"] == 1.e-13 else r"5\times10^{-14}"
        ax.text(.035, .92, r"$\mu = "+mass+r"\,\mathrm{eV}$", transform=ax.transAxes,
                va="top", fontsize=14.5)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_ylabel(r"Density [dex$^{-1}$]")
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"$10^{{{int(v)}}}$"))
        _grid(ax)
        prob = 100.*flyby_counts(s, selection, radius)
        bars.bar(np.arange(len(prob)), prob, width=.75,
                 color=["#adb7c4"] + [colors[-1]]*(len(prob)-1))
        for i, pct in enumerate(prob):
            bars.text(i, pct+1.7, rf"${pct:.1f}$", ha="center", va="bottom", fontsize=12.8)
        bars.set_xticks(range(len(prob)), ["0", "1", "$2{-}4$", "$5{-}9$", "$10{-}99$", r"$\geq 100$"])
        bars.set_ylim(0., 94.)
        bars.yaxis.set_major_locator(MultipleLocator(20))
        bars.set_ylabel(r"Probability [$\%$]")
        bars.grid(False)
        bars.text(.69, .91, "At least one flyby", ha="center", va="top",
                  transform=bars.transAxes, fontsize=13.5)
        for y, name, key in ((.77, "Since birth", "since_birth"),
                             (.66, "During growth", "during_growth"),
                             (.55, "After growth", "since_onset")):
            bars.text(.445, y, name, transform=bars.transAxes, va="top", fontsize=12.5)
            bars.text(.935, y, rf"${100*stats[key]:.2f}\%$", transform=bars.transAxes,
                      va="top", ha="right", fontsize=12.5)
        if row < len(samples)-1:
            ax.tick_params(labelbottom=False)
            bars.tick_params(labelbottom=False)
    for ax in axes[:, 0]:
        ax.set_ylim(0., 1.29*ymax)
    axes[-1, 0].set_xlabel("Time [yr]")
    axes[-1, 1].set_xlabel(r"Count in $t_{\rm age}-t_{\rm SR}$")
    return fig


@mpl.rc_context(_STYLE)
def plot_flyby_depletion(scan):
    """Compare the loss of 211 occupation with the reweighted joint detection rate."""
    fig, (cloud, rate) = plt.subplots(1, 2, figsize=(11.8, 4.5), sharey=True)
    fig.subplots_adjust(left=.19, right=.985, top=.77, bottom=.23, wspace=.12)
    fig.suptitle(r"Earlier flybys  $\vert$  O4, "+JOINT+r",  $f=10^{19}\,\mathrm{GeV}$",
                 y=.99, fontsize=16)
    base = scan["fiducial"]
    y = np.arange(len(base), dtype=float)[::-1]
    labels = []
    for row in base:
        mass = r"10^{-13}" if row["mu"] == 1.e-13 else r"5\times10^{-14}"
        labels.append(r"$"+mass+r"\,\mathrm{eV},\quad "+f"{row['radius']:g}"+r"r_{\rm B}$")
    cloud.set_yticks(y, labels)
    cloud.set_title("Loss from the original 211 state")
    rate.set_title("Decrease in joint detection rate")
    for ax in (cloud, rate):
        ax.set_ylim(-.5, len(base)-.5)
        ax.grid(axis="x", lw=.5, color="#dedede")
        ax.axhline(1.5, color="#b8bdc4", lw=.8)
        ax.set_xlim(left=0.)
        ax.tick_params(axis="y", length=0, pad=8)
    left = np.array([r["loss211"]*100 for r in base])
    ion = np.array([r["ionized"]*100 for r in base])
    cloud.barh(y, ion, height=.46, color="#2166a8", label="Ionization")
    cloud.barh(y, left-ion, left=ion, height=.46, color="#8fc5df", label="Other bound states")
    for i, value in zip(y, left, strict=True):
        cloud.text(value+.07, i, f"{value:.2f}", ha="left", va="center", fontsize=12.)
    cloud.set_xlim(0., max(left)*1.24)
    for offset, key, color, marker, name in (
            (.105, "fiducial", "#a62a32", "o", r"$P_{\rm tot}\leq 0.1$"),
            (-.105, "strong", "#755397", "D", "Strong-passage test")):
        r = scan[key]
        values = np.array([v["depleted"]*100 for v in r])
        errors = [v["depleted_se"]*100 for v in r]
        rate.errorbar(values, y+offset, xerr=errors, fmt=marker, capsize=3.,
                      color=color, ms=6., lw=1.35, label=name)
        for i, value, error in zip(y, values, errors, strict=True):
            rate.text(value+error+.10, i+offset, f"{value:.2f}",
                      color=color, va="center", ha="left", fontsize=11.5)
    rate.set_xlim(0., max(values)*1.25)
    cloud.set_xlabel(r"Fraction of 211 occupation [$\%$]", fontsize=14)
    rate.set_xlabel(r"Rate decrease [$\%$]", fontsize=14)
    for ax in (cloud, rate):
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2,
                  borderaxespad=0., columnspacing=1., handlelength=1.25, handletextpad=.5)
    return fig
