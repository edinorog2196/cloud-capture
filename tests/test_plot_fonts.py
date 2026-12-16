"""Plain and math-mode labels should use the same Roman face."""
from pathlib import Path

import matplotlib as mpl
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.mathtext import MathTextParser
from matplotlib.texmanager import TexManager

from plot_fonts import use_roman_fonts


def test_paper_style_uses_roman_for_mixed_tex_titles():
    # The test fixture imports the paper style and switches off external TeX.
    # Inspect the generated source without requiring a TeX installation.
    with mpl.rc_context({"text.usetex": True}):
        title = r"Cloud evolution $\rm Text$"
        source = Path(TexManager.make_tex(title, 16)).read_text()
        assert r"\rmfamily " + title in source


def test_standalone_mathtext_matches_plain_roman_without_enabling_tex():
    with mpl.rc_context({"text.usetex": False, "font.family": "sans-serif",
                         "mathtext.fontset": "dejavusans"}):
        use_roman_fonts()
        assert not mpl.rcParams["text.usetex"]
        prop = FontProperties()
        plain = Path(findfont(prop))
        glyphs = MathTextParser("path").parse(r"$\rm Text$", prop=prop).glyphs
        assert plain.stem == "cmr10"
        assert {Path(glyph[0].fname) for glyph in glyphs} == {plain}
