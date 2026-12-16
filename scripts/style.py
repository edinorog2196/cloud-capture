"""Shared Matplotlib/LaTeX styling and numerical label formatters.

Importing this module enables TeX and the paper tick/line defaults. Helpers
format physical scales and uncertainties and decorate existing plots."""

from __future__ import annotations
from matplotlib import pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib as mpl

if __package__:
    from .plot_fonts import use_roman_fonts
else:
    from plot_fonts import use_roman_fonts

# Define a wrapper class for the loaded function
class HashableFunctionWrapper:
    def __init__(self, func):
        """Wrap a callable with a stable hash based on its bytecode.

        Args:
            func (Callable): Function to wrap.

        Returns:
            None: Initializes the wrapper.
        """
        self.func = func

    def __call__(self, *args, **kwargs):
        """Forward arguments to the wrapped callable.

        Args:
            *args (Any): Positional arguments for the wrapped function.
            **kwargs (Any): Keyword arguments for the wrapped function.

        Returns:
            Any: Value returned by the wrapped function.
        """
        return self.func(*args, **kwargs)

    def __hash__(self):
        """Hash the wrapped function using its compiled bytecode.

        Returns:
            int: Hash of the wrapped function's bytecode.
        """
        # Create a unique hash based on the function's code
        return hash(self.func.__code__.co_code)
                    

use_roman_fonts()
plt.rcParams.update({
    "text.usetex"        : True,
    'font.size'          : 15,
    'xtick.top'          : True,
    'ytick.right'        : True,
    'xtick.direction'    : 'in',
    'ytick.direction'    : 'in',
    'xtick.major.size'   : 5,
    'xtick.minor.size'   : 3,
    'ytick.major.size'   : 5,
    'ytick.minor.size'   : 3,
    'xtick.labelsize'    : 18,
    'ytick.labelsize'    : 18
})

def format_value_error(value, error, error_digits=1):
    r"""Format value and uncertainty as LaTeX with matching decimal precision.

    Args:
        value: Central value in the same units as error.
        error: Finite, nonzero uncertainty used to set rounding precision.
        error_digits: Number of significant uncertainty digits.

    Returns:
        str: Rounded value\pm error without enclosing math delimiters."""
    exponent = int(np.floor(np.log10(abs(error))))
    decimals = error_digits - 1 - exponent

    value = round(value, decimals)
    error = round(error, decimals)
    displayed_decimals = max(decimals, 0)

    return (
        f"{value:.{displayed_decimals}f}"
        rf"\pm"
        f"{error:.{displayed_decimals}f}"
    )

def PowerTen(num,pos=None):
    """Format a number as a compact LaTeX power of ten.

    Args:
        num (float): Numeric tick value.
        pos (int | None): Optional formatter position; unused.

    Returns:
        str: LaTeX-formatted tick label.
    """
    if (num==0.):
        return "$0$"
    decimal_digits=3
    exponent=int(np.floor(np.log10(abs(num))))
    coeff=round(num/float(10.0**exponent),decimal_digits)
    # if (exponent==0.):
    #     return "${:.2f}$".format(coeff)
    if (abs(coeff)==1.):
        sign = "-" if coeff < 0 else ""
        return rf"${sign}10^{{{exponent:d}}}$"
    else:
        return r"${0:.1f}\times10^{{{1:d}}}$".format(coeff,exponent)
    
path_data = "./data/"
path_out = "./results/"


def FracClip(x):
    """Return a numerically clipped reciprocal.

    Args:
        x (float | np.ndarray): Input value(s).

    Returns:
        float | np.ndarray: Reciprocal after clipping the denominator.
    """
    return 1/np.clip(x, 1e-20, None)
  
def LogTicks(beg,end,mod=2,even=0):
    """Build logarithmic major ticks with selectively displayed labels.

    Args:
        beg (int): Lowest base-10 exponent.
        end (int): Highest base-10 exponent.
        mod (int): Label every ``mod``-th tick.
        even (int): Residue class of ticks to label.

    Returns:
        tuple[np.ndarray, list[str]]: Tick locations and LaTeX labels.
    """
    beg = int(beg)
    end = int(end)
    ticks  = np.logspace(beg,end,end-beg+1)
    labels = []
    
    for i,num in enumerate(ticks):
        if i%mod == even: 
            labels.append(PowerTen(num)) 
        else:
            labels.append("") 
    return ticks,labels


def SymLogTicks(beg,end,mod=2,even=0):
    """Build symmetric logarithmic major ticks and selected labels.

    The logarithmic regions start at ``10.0**beg`` and extend through
    ``10.0**end`` on both sides of zero.

    Args:
        beg (int): Base-10 exponent of the linear threshold.
        end (int): Highest absolute-value base-10 exponent.
        mod (int): Label every ``mod``-th logarithmic decade.
        even (int): Residue class of logarithmic ticks to label.

    Returns:
        tuple[np.ndarray, list[str]]: Tick locations and LaTeX labels.
    """
    positive_ticks, positive_labels = LogTicks(beg,end,mod,even)
    negative_ticks = -positive_ticks[::-1]
    negative_labels = [
        PowerTen(tick) if label else ""
        for tick, label in zip(negative_ticks, positive_labels[::-1])
    ]
    ticks = np.concatenate((negative_ticks, [0.0], positive_ticks))
    labels = negative_labels + [PowerTen(0.0)] + positive_labels
    return ticks,labels


def set_ymix(ax,beg,end,endlin,mod=2,even=0,rot=0,size=1.5):
    """Attach a linear upper segment to a logarithmic y axis.

    Args:
        ax (matplotlib.axes.Axes): Base logarithmic axis.
        beg (int): Lowest logarithmic exponent.
        end (int): Highest logarithmic exponent.
        endlin (float): Upper limit of the linear segment.
        mod (int): Major-label spacing.
        even (int): Residue class of labels to show.
        rot (float): Tick-label rotation in degrees.
        size (float | str): Height of the appended axis.

    Returns:
        matplotlib.axes.Axes: Appended linear axis.
    """
 
    ax.set_yscale("log")
    ax.set_ylim((10.0**beg,10.0**end))
    ymajticks,ylabels =  LogTicks(beg,end,mod,even)     
    ax.set_xticks(ymajticks,labels=ylabels)
    # ax.xaxis.set_major_formatter(mpl.ticker.NullFormatter())
    y_minor = mpl.ticker.LogLocator(base = 10.0, subs = np.arange(1.0, 10.0) * 0.1, numticks = 999)
    ax.yaxis.set_minor_locator(y_minor)
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    if rot: ax.yaxis.set_tick_params(rotation=rot)
    ax.spines['top'].set_visible(False)
    # ax.yaxis.set_ticks_position('bottom')

    # otherhalf (linear)
    divider = make_axes_locatable(ax)
    axLin = divider.append_axes("top", size=size, pad=0, sharex=ax)

    axLin.set_xscale('linear')
    axLin.set_ylim((10.0**end, 10.0**endlin))

    # Removes bottom axis line
    axLin.spines['bottom'].set_visible(False)
    axLin.xaxis.set_ticks_position('top')
    plt.setp(axLin.get_xticklabels(), visible=False)

    return axLin


def set_xlogticks(ax,beg,end,mod=2,even=0,rot=0):
    """Configure logarithmic x-axis limits and ticks.

    Args:
        ax (matplotlib.axes.Axes): Axis to modify.
        beg (int): Lowest base-10 exponent.
        end (int): Highest base-10 exponent.
        mod (int): Major-label spacing.
        even (int): Residue class of labels to show.
        rot (float): Tick-label rotation in degrees.

    Returns:
        None: Modifies ``ax`` in place.
    """
    ax.set_xscale("log")
    ax.set_xlim(10.0**beg,10.0**end)
    xmajticks,xlabels =  LogTicks(beg,end,mod,even)     
    ax.set_xticks(xmajticks,labels=xlabels)
    # ax.xaxis.set_major_formatter(mpl.ticker.NullFormatter())
    x_minor = mpl.ticker.LogLocator(base = 10.0, subs = np.arange(1.0, 10.0) * 0.1, numticks = 999)
    ax.xaxis.set_minor_locator(x_minor)
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    if rot: ax.xaxis.set_tick_params(rotation=rot)
    

def set_ylogticks(ax,beg,end,mod=2,even=0,rot=0,nolab=0):
    """Configure logarithmic y-axis limits and ticks.

    Args:
        ax (matplotlib.axes.Axes): Axis to modify.
        beg (int): Lowest base-10 exponent.
        end (int): Highest base-10 exponent.
        mod (int): Major-label spacing.
        even (int): Residue class of labels to show.
        rot (float): Tick-label rotation in degrees.
        nolab (bool): Hide major tick labels when true.

    Returns:
        None: Modifies ``ax`` in place.
    """
    ax.set_yscale("log")
    ymajticks,ylabels =  LogTicks(beg,end,mod,even)     
    ax.set_yticks(ymajticks,labels=ylabels)
    # ax.yaxis.set_major_formatter(mpl.ticker.NullFormatter())
    y_minor = mpl.ticker.LogLocator(base = 10.0, subs = np.arange(1.0, 10.0) * 0.1, numticks = 999)
    ax.yaxis.set_minor_locator(y_minor)
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter()) 
    if nolab: ax.yaxis.set_major_formatter(mpl.ticker.NullFormatter()) 
    if rot: ax.yaxis.set_tick_params(rotation=rot)
    ax.set_ylim(10.0**beg,10.0**end)


def set_xsymlogticks(ax,beg,end,mod=2,even=0,rot=0):
    """Configure symmetric-logarithmic x-axis limits and ticks.

    Args:
        ax (matplotlib.axes.Axes): Axis to modify.
        beg (int): Base-10 exponent of the linear threshold.
        end (int): Highest absolute-value base-10 exponent.
        mod (int): Major-label spacing across logarithmic decades.
        even (int): Residue class of logarithmic labels to show.
        rot (float): Tick-label rotation in degrees.

    Returns:
        None: Modifies ``ax`` in place.
    """
    linthresh = 10.0**beg
    ax.set_xscale("symlog", base=10, linthresh=linthresh)
    xmajticks,xlabels = SymLogTicks(beg,end,mod,even)
    ax.set_xticks(xmajticks,labels=xlabels)
    x_minor = mpl.ticker.SymmetricalLogLocator(
        base=10.0,
        linthresh=linthresh,
        subs=np.arange(2.0, 10.0),
    )
    ax.xaxis.set_minor_locator(x_minor)
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    if rot: ax.xaxis.set_tick_params(rotation=rot)
    ax.set_xlim(-10.0**end,10.0**end)


def set_ysymlogticks(ax,beg,end,mod=2,even=0,rot=0,nolab=0):
    """Configure symmetric-logarithmic y-axis limits and ticks.

    Args:
        ax (matplotlib.axes.Axes): Axis to modify.
        beg (int): Base-10 exponent of the linear threshold.
        end (int): Highest absolute-value base-10 exponent.
        mod (int): Major-label spacing across logarithmic decades.
        even (int): Residue class of logarithmic labels to show.
        rot (float): Tick-label rotation in degrees.
        nolab (bool): Hide major tick labels when true.

    Returns:
        None: Modifies ``ax`` in place.
    """
    linthresh = 10.0**beg
    ax.set_yscale("symlog", base=10, linthresh=linthresh)
    ymajticks,ylabels = SymLogTicks(beg,end,mod,even)
    ax.set_yticks(ymajticks,labels=ylabels)
    y_minor = mpl.ticker.SymmetricalLogLocator(
        base=10.0,
        linthresh=linthresh,
        subs=np.arange(2.0, 10.0),
    )
    ax.yaxis.set_minor_locator(y_minor)
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    if nolab: ax.yaxis.set_major_formatter(mpl.ticker.NullFormatter())
    if rot: ax.yaxis.set_tick_params(rotation=rot)
    ax.set_ylim(-10.0**end,10.0**end)


def set_cblogticks(cb,beg,end,mod=2,even=0,rot=0,nolab=0):
    """Configure logarithmic tick positions and labels on a colorbar.

    Args:
        cb (matplotlib.colorbar.Colorbar): Colorbar to modify.
        beg (int): Lowest base-10 exponent.
        end (int): Highest base-10 exponent.
        mod (int): Major-label spacing.
        even (int): Residue class of labels to show.
        rot (float): Reserved label-rotation argument.
        nolab (bool): Hide labels when true.

    Returns:
        None: Modifies ``cb`` in place.
    """
    ymajticks,ylabels =  LogTicks(beg,end,mod,even)     
    y_minor = mpl.ticker.LogLocator(base = 10.0, subs = np.arange(1.0, 10.0) * 0.1, numticks = 999)
    cb.set_ticks(y_minor,labels=ylabels)
    if nolab: cb.set_ticklabels([])

 


def set_xlinticks(ax,multmaj,mult):
    """Configure major and minor linear tick spacing on an x axis.

    Args:
        ax (matplotlib.axes.Axes): Axis to modify.
        multmaj (float): Major tick interval.
        mult (float): Minor tick interval.

    Returns:
        None: Modifies ``ax`` in place.
    """
    xlocmaj = mpl.ticker.MultipleLocator(multmaj) 
    ax.xaxis.set_major_locator(xlocmaj)
    x_minor = mpl.ticker.MultipleLocator(mult)
    ax.xaxis.set_minor_locator(x_minor)
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())

def set_ylinticks(ax,multmaj,mult,nolab=0):
    """Configure major and minor linear tick spacing on a y axis.

    Args:
        ax (matplotlib.axes.Axes): Axis to modify.
        multmaj (float): Major tick interval.
        mult (float): Minor tick interval.
        nolab (bool): Hide major labels when true.

    Returns:
        None: Modifies ``ax`` in place.
    """
    ylocmaj = mpl.ticker.MultipleLocator(multmaj) 
    ax.yaxis.set_major_locator(ylocmaj)
    y_minor =mpl.ticker.MultipleLocator(mult)
    ax.yaxis.set_minor_locator(y_minor)
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter()) 
    if nolab: ax.yaxis.set_major_formatter(mpl.ticker.NullFormatter()) 
    
from fractions import Fraction
def float_to_pi_tex(x, tol=1e-6, max_den=16):
    """Converts a float x to a LaTeX string like '\\frac{3\\pi}{4}' if x ≈ (p/q)π.
    Otherwise returns a decimal in LaTeX math format.

    Args:
        x (float | np.ndarray): Evaluation or integration coordinate.
        tol (float): Relative convergence threshold for terminating the adaptive sum.
        max_den (int): Largest denominator used for rational multiples of pi.

    Returns:
        str: LaTeX label representing a rational multiple of pi or a decimal.
    """
    r = x / np.pi
    frac = Fraction(r).limit_denominator(max_den)

    if abs(frac * np.pi - x) < tol:
        num, den = frac.numerator, frac.denominator
        if num == 0:
            return "0"
        elif den == 1:
            return f"{num}\\pi" if num != 1 else "\\pi"
        elif num == 1:
            return f"\\frac{{\\pi}}{{{den}}}"
        else:
            return f"\\frac{{{num}\\pi}}{{{den}}}"
    else:
        return f"{x:.5f}"
import matplotlib.patheffects as pe
def line_background(lw,col):
    r"""Return Matplotlib path effects for a stroke behind text or a line.

    Args:
        lw: Background stroke width in points.
        col: Matplotlib color of the background stroke.

    Returns:
        list: Stroke followed by Normal, suitable for path_effects."""
    return [pe.Stroke(linewidth=lw, foreground=col), pe.Normal()]
