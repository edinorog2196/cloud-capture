"""Roman text for plots, independent of the choice to use external LaTeX."""


def use_roman_fonts():
    r"""Match plain labels to $\mathrm{Text}$ in TeX and Matplotlib mathtext."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "serif",
        # TeX knows the family name, Matplotlib bundles the cmr10 font.
        "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
    })
