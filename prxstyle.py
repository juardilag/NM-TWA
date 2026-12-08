r"""One house style for every figure in the paper.

Every ``figure_*/`` script had its own copy of the same four constants, and the
copies had drifted: legend text at 7.5, 8 and 9 pt across five figures, inset
tick labels at 6, 7.5 and 8 pt, and four insets of four different shapes
(0.285x0.245, 0.325x0.320, 0.30x0.30, 0.37x0.27 of their parent axes). None of
that is visible while looking at one figure and all of it is visible when they are
bound together, so the constants live here now and the scripts import them.

    from prxstyle import ONE_COLUMN, PANEL_H, FONT, panel_inset

WHAT IS FIXED, AND WHY IT IS THESE VALUES

``ONE_COLUMN``   8.6 cm, the APS single-column measure. Figures are drawn at the
                 size they are typeset at so LaTeX scales them by 1; any
                 ``\includegraphics`` rescaling shrinks the lettering with the
                 figure, and the smallest capitals have to stay above 2 mm.
``PANEL_H``      1.45 in (was 1.80 until 2026-11-06; 1.30 too flat), the axes-box HEIGHT every panel is held to. Height and
                 not aspect ratio, because the panels have different widths --
                 2.48 to 2.80 in, set by how many characters their y tick labels
                 run to -- so equal height and equal h/w cannot both hold, and
                 equal height is the one a reader sees when flipping pages. Each
                 script carries its own canvas height, tuned BY MEASUREMENT to
                 land its panels here (render, read `get_window_extent`, adjust),
                 since no formula in the canvas height can predict what
                 ``constrained_layout`` takes off for a two-line ylabel, an
                 outside key or a shared x-axis. At 1.45 in the heights that do it
                 are 1.74 (figure_1), 4.19 (figure_2), 1.95 (figure_3),
                 3.87 (figure_4C), 1.95 (figure_5), 1.96 (figure_6), 2.10 (figure_7).
``PANEL_HEIGHT`` The old 2.45 in canvas constant, kept only for `figure_chain/`,
                 which is not in the paper. Do not use it for a paper figure: it
                 is a CANVAS height, and equal canvas per panel does not give
                 equal axes boxes.
``FONT``         9 pt for everything a panel LABELS with -- axis names, tick labels
                 and panel letters -- one step below the 10 pt body, which is where
                 APS wants figure lettering. A capital is about 0.7 em, so 8 pt
                 gives 1.97 mm at final size and 9 pt gives 2.2 mm.

                 LEGENDS ARE 8 pt, and that is a deliberate exception rather than
                 drift. Tried at 9 to match the rest, three of the five panels
                 broke: figure 1's six keys either grew wider than the axes in
                 three columns or into the kappa->0 curve in two, figure 2's
                 two-column key hung over both spines, and figure 3's six rows
                 reached the data. A key is read once and the panel is read
                 throughout, so the key is the thing that gives way. What matters
                 is that ONE size is used, not that it equals the body: 7.5, 8 and
                 9 across five figures is the actual defect, and it is gone.

INSETS repeat the shape of the panel they sit in rather than being square, which
falls out of giving them equal width and height *fractions*: the parent axes box
is about 2.69 x 1.90 in, so a rectangle of 0.30 x 0.30 of it is 0.81 x 0.57 in and
carries the parent's own aspect ratio. One number, ``INSET_SIZE``, therefore fixes
both the size and the shape of every inset in the paper.
"""
from __future__ import annotations

# --- geometry ---------------------------------------------------------------
ONE_COLUMN = 3.375
# The axes-box HEIGHT every panel in the paper is held to, in inches. Height, not
# aspect ratio: the panels have different widths (2.48 to 2.80 in, set by how many
# characters their y tick labels run to), so equal height and equal h/w cannot both
# hold, and equal height is the one a reader sees when flipping pages. Canvas
# heights are then per figure and MEASURED against this -- render, read
# `get_window_extent`, adjust -- since no formula can predict what
# constrained_layout takes off for a two-line ylabel, an outside key or a shared
# x-axis. Figures grow to pay for it rather than panels shrinking.
#
# 2026-11-06 (author): 1.45 in -- 1.80 was too tall, 1.30 too flat. The 1.80 below is history:
# 1.80 in, which is TALLER than any panel in the paper was (1.51 to 1.76). The
# figures were legible but cramped at a common 1.60, and a figure is cheap next to
# a reader squinting at a 1/N inset, so the common height was set above the whole
# range rather than inside it.
PANEL_H = 1.45  # author 2026-11-06: was 1.80 (too tall), 1.30 (too flat)
PANEL_HEIGHT = 2.45

# --- type -------------------------------------------------------------------
FONT = {"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10,
        "ytick.labelsize": 10, "legend.fontsize": 9,  # 10 pt = body text (author, 2026-11-02)
        # The paper's own font: DejaVu Sans at 10 pt has a 27% taller x-height than
        # Computer Modern, so sans ticks read larger than the text they sit beside.
        # Typeset by LaTeX: the same Type 1 Computer Modern as the paper. mathtext's
        # cmr10 embeds as Type 3, which viewers draw unhinted, thinner and lighter.
        "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}"}
# Panel letters. Bold, same size as everything else on the panel: at 10 pt they
# were the largest type in the paper's figures and read as headings.
PANEL_LETTER = 10

# --- insets -----------------------------------------------------------------
# Side as a fraction of the parent axes, applied to BOTH width and height, so the
# inset is a scaled copy of the panel: 0.30 gives 0.81 x 0.57 in, about 21 x 15 mm,
# which holds three ticks a side at 8 pt without crowding.
INSET_SIZE = 0.30
INSET_TICK = 9          # tick labels
INSET_LABEL = 9         # axis names
INSET_LEGEND = 8        # keys inside an inset, one step under the panel's own
# Inset markers repeat the shape and colour of the main-panel series they extend,
# one size smaller and FILLED, so an inset never reads as part of the main panel.
INSET_MS = 4.0   # same as main-panel markers (author, 2026-10-25)
INSET_MEW = 1.1
# Gap between an inset's frame and the parent's frame, in parent-axes fractions.
# Every panel is held to PANEL_H, so the same fraction is the same distance on paper.
INSET_GAP = 0.02
# --- palette ----------------------------------------------------------------
# Cold four-slot categorical set, CVD-validated at all pairs (worst separation
# protan 10.5, tritan 10.2, normal-vision floor 15.1). Grey is reserved throughout
# for things that are exact or bath-free, so every coloured curve carries a method
# and every grey one a reference.
COLD = ["#00588C", "#00A08A", "#7B5EC7"]
SKY = "#58B7E6"
# Colours in order (author, 2026-10-30): the k-th curve of every figure, in legend
# order, takes ORDER[k] -- green and purple (the text's), then dark blue, then SKY.
ORDER = [COLD[1], COLD[2], COLD[0], SKY]
PAIR = ORDER[:2]
GREY = "0.45"


def panel_inset(ax, x1, y1, *, size=INSET_SIZE, height=None, anchor="NE"):
    """An inset shaped like its parent panel, ``anchor`` corner at ``(x1, y1)``.

    Width and height are the same fraction of the parent axes, which is what makes
    the inset a scaled copy of the panel rather than a square: fractions of a
    2.69 x 1.90 in box are not equal lengths.

    Args:
        ax: Parent axes.
        x1, y1: The corner named by ``anchor``, in parent-axes fractions. For the
            default ``"NE"`` this is the inset's top right.
        size: Side as a fraction of the parent axes, both directions.
        height: Override for the height fraction alone, breaking the square. Use
            it only where a full-height box has nowhere to put its x axis name --
            the default is the house shape and the exception should be visible in
            the calling code.
        anchor: Which corner ``(x1, y1)`` names, as a matplotlib anchor string.

    Returns:
        The inset axes, already styled: opaque white over the parent's curves,
        spines above it, and ticks at the house size.
    """
    h = size if height is None else height
    x0 = x1 - size if "E" in anchor else x1
    y0 = y1 - h if "N" in anchor else y1
    axi = ax.inset_axes([x0, y0, size, h], facecolor="white", zorder=8)
    axi.patch.set_alpha(1.0)
    for spine in axi.spines.values():
        spine.set_zorder(9)
    axi.tick_params(labelsize=INSET_TICK, pad=1, length=2)
    return axi
