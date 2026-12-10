r"""Figure 1 (fig:protocol): the construction. Run: python figure_1.py

The counterpart of figure 1 of Ref. Hosseinabadi2025, drawn for a method whose
input is a microscopic reservoir rather than a Lindblad master equation.

WHAT EACH PANEL HAS TO CARRY, and why it is drawn and not written:

  (a) a generic driven system (H_S drawn as its spectrum of levels and bands in the
      box; nothing of the bath inside it) coupled through A to a bath drawn
      as its J(omega): an Ohmic background with a resonance. Over J, in blue,
      the frequencies at which A acts, broad and with two peaks; the bullets
      are the values of J at their centres, all the Lindblad limit uses.
  (b) the Langevin equation with the force written out, noise in the noise
      colour and the memory integral in the memory colour, and the two bath
      functions computed from the J of (a): Sigma^R(tau) = i int J e^{-i w tau}
      and the noise correlation, real parts solid, imaginary parts dashed.
      Sigma^R(0+) = i int J is imaginary and nonzero (J. Marino, 2026-12-09);
      no memory cutoff is drawn.
  (c) the ensemble: discrete Wigner points on the sphere, propagated, averaged.

  There were four stages. The third was the bath elimination, drawn as a delay
  between two times; it is gone because the bath's response IS Sigma^R(tau) and
  Sigma^K(omega), which (b) already draws, so the stage restated the next one.

Every element is a matplotlib primitive, so the figure carries the paper's own
fonts and palette and depends on no external asset.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Ellipse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from prxstyle import FONT, COLD, SKY, GREY, PANEL_LETTER, INSET_LABEL  # noqa: E402

BLUE, TEAL, PURPLE = COLD
TWO_COLUMN = 7.0
# 9 pt, the size the data figures label their axes at. At the 8 pt of
# INSET_LABEL this figure read as a footnote beside them: its lettering was a
# step smaller and its strokes a step thinner, so the whole stage looked faded.
LAB = 10
SMALL = 8.5                # annotations hanging off an element
LW = 1.8                   # the weight of a primary stroke, matched to the
                           # 1.3-1.8 the data panels draw their curves at
LW_THIN = 1.1              # guides, leaders
AX_LW = 0.8                # the axes of every mini panel

# --- layout, and the one place it is load-bearing ---------------------------
FIG_H = 2.0
_L, _R, _TOP, _BOT, _WS = 0.012, 0.988, 0.855, 0.02, 0.13
# Axes box in inches. Four panels share (_R - _L) of the canvas with `wspace`
# measured in units of the average axes width, so 4w + 3*_WS*w = _R - _L.
_AX_W = TWO_COLUMN * (_R - _L) / (3 + 2 * _WS)
_AX_H = FIG_H * (_TOP - _BOT)
# A `Circle` patch is drawn in DATA coordinates, and each stage sets
# xlim = ylim = (0, 1) on a box that is not square, so a circle of equal radii
# renders as an ellipse. This is the factor that undoes it: at FIG_H = 1.78 the
# box was wider than tall and the sphere was stretched sideways; at 2.15 it is
# taller than wide and the stretch reversed. Deriving it from the layout rather
# than fitting it by eye means the sphere stays round if the canvas changes.
SPH = _AX_W / _AX_H

# Panel edges in FIGURE coordinates, and the centre of each gap between them.
# The three connectors were hardcoded at 0.2535, 0.5, 0.7465 and so sat 0.005
# right, 0.000 and 0.005 left of their gaps: the outer two leaned inwards by
# equal and opposite amounts, which is the asymmetry a reader sees before they
# see the offset. Derived, they cannot drift when the layout changes.
_W_FRAC = (_R - _L) / (3 + 2 * _WS)
_GAP = _WS * _W_FRAC
_EDGES = [(_L + i * (_W_FRAC + _GAP), _L + i * (_W_FRAC + _GAP) + _W_FRAC)
          for i in range(3)]
ARROW_X = [(_EDGES[i][1] + _EDGES[i + 1][0]) / 2 for i in range(2)]
ARROW_Y = (_TOP + _BOT) / 2


def _stage(ax, letter, title):
    """A flat tinted field with the letter and title on one line above it.

    The title was centred INSIDE the box in the first version, which cost a
    fifth of the panel's height to a line of text and left the content floating
    in what remained. Outside and on the letter's own line it costs nothing and
    matches the panel letters of the data figures.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch(
        (0.0, 0.0), 1.0, 1.0,
        boxstyle="round,pad=0.005,rounding_size=0.03",
        transform=ax.transAxes, lw=0, facecolor="0.98", zorder=0))
    ax.annotate(rf"$\mathbf{{({letter})}}$", xy=(0.0, 1.0),
                xycoords="axes fraction", xytext=(0, 4),
                textcoords="offset points", fontsize=PANEL_LETTER, va="bottom")
    ax.annotate(title, xy=(0.0, 1.0), xycoords="axes fraction",
                xytext=(17, 4), textcoords="offset points",
                fontsize=LAB, va="bottom", color="0.25")


def _mini(ax, rect):
    """A bare mini-axes inside a stage: two spines, no ticks, no numbers.

    These carry SHAPE, not values -- which frequency the system sits at, that
    the kernel decays, that the noise is not white -- so numbered ticks would be
    read as data the figure does not have.
    """
    axi = ax.inset_axes(rect, zorder=3)
    axi.set_facecolor("none")
    axi.set_xticks([])
    axi.set_yticks([])
    for s in ("top", "right"):
        axi.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        # One width for every axis of the figure, drawn above the data so a
        # curve or fill lying on an axis cannot make it look thicker.
        axi.spines[s].set_linewidth(AX_LW)
        axi.spines[s].set_color("0.55")
        axi.spines[s].set_capstyle("projecting")
        axi.spines[s].set_zorder(10)
    return axi


def _arrow(fig, x, y=0.46):
    fig.patches.append(FancyArrowPatch((x - 0.011, y), (x + 0.011, y),
                                       transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=10,
                                       lw=1.0, color="0.4", zorder=5))


# ------------------------------------------------------------------ the bath
# ONE REALISTIC SPECTRAL DENSITY FOR (a) AND (b): an Ohmic background with an
# exponential cutoff and one resonance on top of it (a structured reservoir: a
# lossy mode, a phonon line). Panel (b) computes both of its functions from this
# J, so the two panels show the same bath. Frequencies in units where the
# drawn omega axis runs from 0 to 1.
ALPHA, WC = 1.5, 0.30                    # Ohmic background, cutoff
WP, GP, BP = 0.64, 0.07, 0.045           # the resonance: centre, half-width, weight
TEMP = 0.10                              # bath temperature (noise only)


def J_of(w):
    w = np.asarray(w, dtype=float)
    return (ALPHA * w * np.exp(-w / WC)
            + BP * (GP / np.pi) * (1.0 / ((w - WP) ** 2 + GP ** 2)
                                  - 1.0 / ((w + WP) ** 2 + GP ** 2)))


# The frequencies at which A acts on the bath: two broad lines, not one sharp
# transition (A of an interacting, driven system has a wide support). Their
# centres are where the Lindblad limit reads J.
A_PEAKS = ((0.30, 0.070, 1.0), (0.56, 0.045, 0.8))


def _spec_A(w):
    return sum(h * np.exp(-0.5 * ((w - c) / s) ** 2) for c, s, h in A_PEAKS)


def _eq_pieces(ax, y, pieces, fontsize=LAB):
    """Draw one centred line of LaTeX made of differently coloured pieces.

    usetex does not carry \\color into the PDF, so the colours of the noise and
    memory terms are separate text objects, laid side by side from their
    rendered widths.
    """
    fig = ax.figure
    r = fig.canvas.get_renderer()
    pieces = [pc if len(pc) == 3 else (*pc, 0.018) for pc in pieces]
    arts = [ax.text(0, y, s, fontsize=fontsize, color=c, ha="left",
                    va="baseline") for s, c, _ in pieces]
    inv = ax.transData.inverted()
    widths = []
    for a in arts:
        bb = a.get_window_extent(renderer=r)
        x0, _ = inv.transform((bb.x0, bb.y0))
        x1, _ = inv.transform((bb.x1, bb.y0))
        widths.append(x1 - x0)
    # Rendered extents are tight, so a leading \, is lost: the spacing after
    # each piece (a binary operator's by default) is put back by hand.
    gaps = [g for _, _, g in pieces][:-1]
    x = 0.5 - (sum(widths) + sum(gaps)) / 2
    for a, wdt, g in zip(arts, widths, gaps + [0.0]):
        a.set_x(x)
        x += wdt + g


# ------------------------------------------------------------------ the stages
def panel_a(ax):
    """A generic driven system, and the reservoir it couples to through A.

    The system is a box with interacting spins AND a bosonic mode in it: the
    method treats any phase-space system, not a cavity. The bath is outside the
    box and is drawn only as what the method takes from it, J(omega). Over J,
    in the system's colour, the frequencies at which A acts: broad and with
    several peaks, so that J varies across them.
    """
    _stage(ax, "a", "driven system, bath")

    # The drive, above the system and pointing at it.
    xd = np.linspace(0, 1, 160)
    ax.plot(0.035 + 0.26 * xd, 0.792 + 0.035 * np.sin(5.2 * np.pi * xd),
            lw=LW * 0.8, color=PURPLE, zorder=3)
    ax.annotate("", xy=(0.165, 0.707), xytext=(0.165, 0.762),
                arrowprops=dict(arrowstyle="-|>", lw=LW_THIN, color=PURPLE,
                                mutation_scale=6, shrinkA=0, shrinkB=0))
    ax.text(0.325, 0.792, r"$\Omega$", fontsize=LAB, ha="left", va="center",
            color=PURPLE)

    ax.text(0.71, 0.86, r"Gaussian bath", fontsize=SMALL + 0.5,
            ha="center", va="center", color=TEAL)

    # The system box. Nothing of the bath is inside it.
    ax.add_patch(FancyBboxPatch((0.045, 0.290), 0.235, 0.400,
                                boxstyle="round,pad=0.008,rounding_size=0.03",
                                lw=0.7, ls=(0, (2.5, 2)), edgecolor="0.62",
                                facecolor="none", zorder=2))
    ax.text(0.1625, 0.17, r"$H_S$", fontsize=LAB, ha="center", color=BLUE)
    ax.text(0.1625, 0.06, "system", fontsize=SMALL, ha="center", color=BLUE)

    # H_S AS ITS SPECTRUM. Any system Hamiltonian has one, so this commits to
    # no model: a ground level and two bands of closely spaced many-body
    # levels. The two blue arrows are transitions A drives; their energies are
    # the two blue peaks over J(omega) on the right, at the same ratio.
    x0l, x1l = 0.080, 0.250
    yg = 0.335
    ax.plot([x0l, x1l], [yg, yg], lw=1.3, color=BLUE, zorder=4)
    bands = []
    # Uneven spacings inside each band, so the levels read as a many-body
    # manifold rather than as a ladder.
    for yc_b, offs in ((0.470, (-0.022, -0.006, 0.006, 0.024)),
                       (0.590, (-0.036, -0.018, -0.004, 0.014, 0.034))):
        ys_b = yc_b + np.array(offs)
        for yl in ys_b:
            ax.plot([x0l, x1l], [yl, yl], lw=0.7, color=BLUE, alpha=0.85,
                    zorder=4)
        bands.append(yc_b)
    for xa, yb in ((0.115, bands[0]), (0.205, bands[1])):
        ax.annotate("", xy=(xa, yb), xytext=(xa, yg),
                    arrowprops=dict(arrowstyle="<|-|>", lw=1.0, color=SKY,
                                    mutation_scale=6, shrinkA=0, shrinkB=0),
                    zorder=5)

    # The coupling to the reservoir, drawn as the operator it is.
    ax.annotate("", xy=(0.445, 0.495), xytext=(0.290, 0.495),
                arrowprops=dict(arrowstyle="<->", lw=LW_THIN, color="0.4",
                                mutation_scale=8))
    ax.text(0.3675, 0.565, r"$A$", fontsize=LAB, ha="center")

    # The bath, AS ITS SPECTRAL DENSITY, and the frequencies of A over it.
    axi = _mini(ax, [0.46, 0.29, 0.50, 0.44])
    w = np.linspace(0, 1, 400)
    J = J_of(w)
    jmax = J.max()
    J = J / jmax
    axi.fill_between(w, 0, J, color=TEAL, alpha=0.22, lw=0)
    axi.plot(w, J, lw=LW, color=TEAL)
    SA = 0.55 * _spec_A(w)
    axi.plot(w, SA, lw=LW_THIN, color=BLUE, zorder=4)
    # The Lindblad limit reads J only at the centres of A's lines.
    for c, _, _ in A_PEAKS:
        axi.plot(c, J_of(c) / jmax, "o", ms=2.6, color="0.35", zorder=5,
                 clip_on=False)
    axi.set_xlim(-0.02, 1.02)
    axi.set_ylim(-0.03, 1.30)
    ax.text(0.71, 0.17, r"$J(\omega)$", fontsize=LAB, ha="center",
            color=TEAL)
    ax.text(0.71, 0.06, "spectral density", fontsize=SMALL, ha="center",
            color=TEAL)
    XA = 0.80
    axi.text(XA, 0.5 * J_of(XA) / jmax, r"$A$", fontsize=LAB, color=BLUE,
             ha="center", va="center")
    LX, LY = 0.33, 0.95
    axi.text(LX, LY, "Lindblad", fontsize=SMALL, color=GREY, ha="center",
             va="center")
    for c, xe in zip((A_PEAKS[0][0], A_PEAKS[1][0]), (0.27, 0.43)):
        axi.plot([c, xe], [J_of(c) / jmax + 0.04, LY - 0.08],
                 lw=0.6, color="0.6", zorder=4)
    axi.text(1.02, -0.07, r"$\omega$", fontsize=LAB, ha="right", va="top",
             transform=axi.get_xaxis_transform())


def panel_b(ax):
    """The Langevin equation, and the two bath functions it contains."""
    _stage(ax, "b", "Langevin equation")

    # Eqs. (semiclassical_eom) and (force) for one coupling operator A. The
    # noise and the memory integral carry the colours of their panels below.
    _eq_pieces(ax, 0.905, fontsize=SMALL + 0.5, pieces=[
        (r"$\dot\phi=\{\phi,$", "black", 0.008),
        (r"$H_S$", BLUE, 0.002),
        (r"$\}_p+\{\phi,A\}_p\,F^*+{\rm c.c.}$", "black"),
    ])
    _eq_pieces(ax, 0.745, fontsize=SMALL + 0.5, pieces=[
        (r"$F(t)=$", "black"),
        (r"$\xi(t)$", TEAL),
        (r"$-$", "black"),
        (r"$\int_{t_0}^{t}\!dt'\,\Sigma^{R}(t-t')\,A(t')$", PURPLE),
    ])

    # BOTH FUNCTIONS OF THE TIME LAG, computed from the J(omega) of panel (a):
    #   Sigma^R(tau)            = i int J e^{-i w tau}             (Eq. sigmaR_main)
    #   xi(tau) xi^*(0) average = 1/2 int J coth(w/2T) e^{-i w tau} (Eq. sigmaK_main)
    # Real parts solid, imaginary parts dashed. Sigma^R(0+) = i int J is
    # imaginary and nonzero; its real part starts at zero.
    wq = np.linspace(1e-6, 40 * WC, 400001)
    Jq = J_of(wq)
    # Up to where both functions have settled: further out is flat line.
    tau = np.linspace(0.0, 1.0, 400) * 16.0
    C, S = np.cos(wq[None, :] * tau[:, None]), np.sin(wq[None, :] * tau[:, None])
    SR = np.trapezoid(Jq * S, wq, axis=1) + 1j * np.trapezoid(Jq * C, wq, axis=1)
    Jc = 0.5 * Jq / np.tanh(wq / (2 * TEMP))
    NK = np.trapezoid(Jc * C, wq, axis=1) - 1j * np.trapezoid(Jc * S, wq, axis=1)
    x = tau / tau[-1]

    SR, NK = SR / np.abs(SR).max(), NK / np.abs(NK).max()
    # ONE y-range for both, fitted to the data of both, so neither panel has
    # blank space and their amplitudes compare.
    lo = min(SR.real.min(), SR.imag.min(), NK.real.min(), NK.imag.min())
    YLIM = (lo - 0.10, 1.08)

    def mini(rect, f, col):
        axi = _mini(ax, rect)
        f = f / np.abs(f).max()
        axi.axhline(0, lw=0.5, color="0.8", zorder=1)
        axi.plot(x, f.real, lw=LW, color=col, zorder=3)
        axi.plot(x, f.imag, lw=LW * 0.75, ls=(0, (3, 1.6)), color=col,
                 zorder=3)
        axi.set_xlim(0, 1)
        axi.set_ylim(*YLIM)
        axi.text(1.0, -0.04, r"$\tau$", fontsize=LAB, ha="right", va="top",
                 transform=axi.transAxes)
        return axi

    axi = mini([0.07, 0.29, 0.37, 0.37], SR, PURPLE)
    ax.text(0.255, 0.17, r"$\Sigma^{R}(\tau)$", fontsize=LAB, ha="center",
            color=PURPLE)
    ax.text(0.255, 0.06, "memory", fontsize=SMALL, ha="center", color=PURPLE)

    mini([0.57, 0.29, 0.37, 0.37], NK, TEAL)
    ax.text(0.755, 0.17, r"$\overline{\xi(\tau)\,\xi^*(0)}$", fontsize=LAB,
            ha="center", color=TEAL)
    ax.text(0.755, 0.06, "noise", fontsize=SMALL, ha="center", color=TEAL)


def panel_c(ax):
    """Sample the Wigner function, propagate, average.

    Laid out as (c) is, because it carries the same kind of content: two objects
    side by side, each labelled underneath with its symbol and then its name.
    The ensemble is a `_mini` with two spines rather than curves floating in the
    panel -- it is a quantity against time and was drawn without an ordinate,
    which left the right half of the stage reading as blank.
    """
    _stage(ax, "c", "sample and average")

    # ---------------------------------------------------------------- the ball
    # cy IS THE VERTICAL CENTRE OF THE `_mini` BESIDE IT (0.30 + 0.56/2), so the
    # two objects in this stage sit on one line rather than stepping down, and r
    # is as large as the panel's left half allows, which is what fills the band
    # the label rows cannot be moved into.
    cx, cy, r = 0.26, 0.57, 0.215
    ry = r * SPH                   # equal PHYSICAL extent in x and y
    asp = 0.34                     # foreshortening of a circle seen near edge-on
    th = np.linspace(0, 2 * np.pi, 240)
    for f, g in zip(np.linspace(1.0, 0.1, 22), np.linspace(0.94, 0.995, 22)):
        ax.add_patch(Ellipse((cx, cy), 2 * r * f, 2 * ry * f, fill=True, lw=0,
                             fc=str(g), zorder=1))
    ax.add_patch(Ellipse((cx, cy), 2 * r, 2 * ry, fill=False, lw=0.9,
                         ec="0.68", zorder=5))

    # Equator and meridian, each split at its own horizon: near half solid, far
    # half faint. Drawn as two whole ellipses they read as rings lying on a disc.
    # The depth runs with sin(th) for one and cos(th) for the other, so the two
    # masks differ and cannot share a loop.
    eq_x, eq_y = r * np.cos(th), asp * ry * np.sin(th)
    mer_x, mer_y = asp * r * np.cos(th), ry * np.sin(th)
    for gx, gy, near in ((eq_x, eq_y, np.sin(th) < 0),
                         (mer_x, mer_y, np.cos(th) > 0)):
        ax.plot(cx + np.where(near, gx, np.nan), cy + np.where(near, gy, np.nan),
                lw=0.75, color="0.72", zorder=4)
        ax.plot(cx + np.where(~near, gx, np.nan), cy + np.where(~near, gy, np.nan),
                lw=0.7, color="0.90", zorder=2)

    # THE SAMPLES ARE A CLUSTER, NOT A SCATTER. rho_W here is a spin coherent
    # state, whose discrete representative fixes the component along n and takes
    # the two transverse ones from {-1,+1}: the draws sit in a tight group about
    # n, not spread over the sphere. The first version drew 20 uniformly random
    # surface points, which is the Wigner function of nothing the paper samples.
    rng = np.random.default_rng(7)
    n = np.array([0.25, -0.70, 0.66])
    n /= np.linalg.norm(n)
    e1 = np.cross(n, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    M = 44
    a_ = rng.uniform(0, 2 * np.pi, M)
    # sqrt of a uniform gives a flat areal density on the cap, so the cluster
    # reads as a distribution rather than as a ring.
    rad = 0.55 * np.sqrt(rng.uniform(0.0, 1.0, M))
    pts = (n[None, :] + rad[:, None] * (np.cos(a_)[:, None] * e1[None, :]
                                        + np.sin(a_)[:, None] * e2[None, :]))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    # ORTHOGRAPHIC, AND THEREFORE NORM-PRESERVING. The screen ordinate was
    # 0.34 py + 0.95 pz, whose coefficients have length 1.009, so a point near
    # the top of the ball projected up to 0.9 % beyond the outline and sat
    # visibly outside it. With (asp, sqrt(1 - asp^2)) the pair is a rotation of
    # (py, pz): the ordinate and the depth below are its two components, no
    # point can leave the ellipse, and the horizon is exact rather than assumed
    # to be py = 0.
    cos_e = np.sqrt(1.0 - asp ** 2)
    proj = lambda v: (cx + r * v[0], cy + ry * (asp * v[1] + cos_e * v[2]))
    px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]
    depth = asp * pz - cos_e * py
    # One marker size for every draw: these are samples of one Wigner
    # distribution, so a size that varied with depth would read as a weight.
    for i in np.argsort(depth):
        front = depth[i] > 0
        X, Y = proj(pts[i])
        ax.plot(X, Y, ".", ms=5.0, color=SKY,
                alpha=1.0 if front else 0.45, zorder=6 if front else 3)
    ax.annotate("", xy=proj(1.3 * n),
                xytext=(cx, cy),
                arrowprops=dict(arrowstyle="-|>", lw=LW * 0.8, color=BLUE,
                                mutation_scale=9, shrinkA=0, shrinkB=0),
                zorder=7)
    ax.text(0.26, 0.19, r"$\rho_W$", fontsize=LAB, ha="center")
    ax.text(0.26, 0.06, "initial sampling", fontsize=SMALL, ha="center", color="0.35")

    # ------------------------------------------------------------ the ensemble
    axi = _mini(ax, [0.53, 0.30, 0.42, 0.56])
    # The average is the real NM-TWA curve of Fig. 2(b) at g = 0.6 omega_0 (one
    # atom, star correction), band = its standard error. The grey trajectories
    # are schematic: each follows the average with its own amplitude, frequency
    # and phase, so they dephase about it as real trajectories do.
    t, mean, se = np.load(os.path.join(HERE, "..", "results_A", "data", "twax_a_g0.6.npy"))
    x = t / t[-1]
    # Each trajectory starts where its own draw from rho_W puts it and keeps
    # oscillating at its own frequency, so the spread grows as they dephase. The
    # deviations are made zero-mean over the curves drawn, so the green curve IS
    # the average of the grey ones: its damping is their dephasing.
    devs = []
    for _ in range(10):
        y0 = rng.uniform(-0.3, 0.3)
        om = rng.uniform(9.0, 16.0)
        c, ph = rng.uniform(0.4, 0.8), rng.uniform(0, 2 * np.pi)
        devs.append(y0 * np.cos(om * x)
                    + c * (1 - np.exp(-4 * x)) * np.sin(om * x + ph))
    devs = np.array(devs)
    devs -= devs.mean(axis=0)
    for d in devs:
        axi.plot(x, mean + d, lw=0.5, color=GREY, alpha=0.35, zorder=2)
    axi.plot(x, mean, lw=1.6, color=TEAL, zorder=4)
    axi.set_xlim(0, 1)
    axi.set_ylim(-1.25, 1.45)
    axi.text(1.0, -0.04, r"$t$", fontsize=LAB, ha="right", va="top",
             transform=axi.transAxes)
    ax.text(0.74, 0.19, r"$\langle\hat{\mathcal{O}}(t)\rangle$", fontsize=LAB,
            ha="center", color=TEAL)
    ax.text(0.74, 0.06, "average", fontsize=SMALL, ha="center", color=TEAL)


def build():
    mpl.rcParams.update(FONT)
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COLUMN, FIG_H))
    # Layout first: panel (b) places its equation from rendered text widths.
    fig.subplots_adjust(left=_L, right=_R, top=_TOP, bottom=_BOT, wspace=_WS)
    for ax, fn in zip(axes, (panel_a, panel_b, panel_c)):
        fn(ax)
    for x in ARROW_X:
        _arrow(fig, x, ARROW_Y)
    p = os.path.join(HERE, "figures", "figure_1.pdf")
    fig.savefig(p)
    print(f"wrote {os.path.normpath(p)}")
    plt.close(fig)


if __name__ == "__main__":
    build()
