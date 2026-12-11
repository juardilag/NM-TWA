r"""Figure 1 (fig:protocol): the construction. Run: python figure_1.py

The counterpart of figure 1 of Ref. Hosseinabadi2025, drawn for a method whose
input is a microscopic reservoir rather than a Lindblad master equation.

WHAT EACH PANEL HAS TO CARRY, and why it is drawn and not written:

  (a) a generic driven system (H_S drawn as a well with its levels and wavefunctions in
      the box; nothing of the bath inside it) coupled through A to a bath drawn
      as its J(omega): an Ohmic background with a resonance. Over J, in blue,
      the frequencies at which A acts, broad and with two peaks; the bullets
      are the values of J at their centres, all the Lindblad limit uses.
  (b) the Langevin equation with the force written out, noise in the noise
      colour and the memory integral in the memory colour, and the two bath
      functions computed from the J of (a): Sigma^R(tau) = i int J e^{-i w tau}
      and the noise correlation, real parts only, noise first as in the force.
      Sigma^R(0+) = i int J is imaginary and nonzero (J. Marino, 2026-12-09);
      no memory cutoff is drawn.
  (c) the ensemble: initial conditions sampled from rho_W(t=0) projected onto two of the
      phase-space variables phi_mu, phi_nu (not a Bloch sphere: the system need not be a spin),
      propagated, averaged.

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


V_TOP = 0.70                             # top of the drawn well, in units of its depth
ARROW = "#2E9BE0"                        # the transitions, darker than the SKY of the wavefunctions


def _well():
    """Morse potential (depth 1): grid, V, lowest levels and wavefunctions.

    With anharmonicity x, E_n - E_0 is proportional to n [1 - x (n + 1)]; x is fixed by
    the ratio of the two frequencies of A_PEAKS.
    """
    r = A_PEAKS[1][0] / A_PEAKS[0][0]
    xe = (2 - r) / (6 - 2 * r)
    lam = 1 / (2 * xe)                   # sqrt(2 m D)/(a hbar)
    q = np.linspace(-0.62, 1.75, 900)
    V = (1 - np.exp(-q)) ** 2
    h = q[1] - q[0]
    H = (np.diag(2 * np.ones(q.size)) - np.diag(np.ones(q.size - 1), 1)
         - np.diag(np.ones(q.size - 1), -1)) / (h * lam) ** 2 + np.diag(V)
    E, v = np.linalg.eigh(H)
    psi = v[:, :3].T / np.abs(v[:, :3]).max(axis=0)[:, None]
    # Every wavefunction starts upward at the left wall.
    psi *= np.sign([p[np.argmax(np.abs(p) > 0.2)] for p in psi])[:, None]
    return q, V, E[:3], psi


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

    The system is a box with a well, its levels and wavefunctions in it, a picture
    of any quantum system and not of one model. The bath is outside the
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
    ax.text(0.1625, 0.17, r"$\hat H_S$", fontsize=LAB, ha="center", color=BLUE)
    ax.text(0.1625, 0.06, "system", fontsize=SMALL, ha="center", color=BLUE)

    # H_S AS A PARTICLE IN A WELL: an anharmonic potential with its levels and
    # wavefunctions, the textbook picture of a quantum system. Computed, not
    # sketched: a Morse potential whose first two excitation energies have the
    # ratio of the two blue peaks over J(omega) on the right, so the two blue
    # arrows are the transitions at those peaks.
    q, V, E, psi = _well()
    px = lambda u: 0.052 + 0.222 * (u - q[0]) / (q[-1] - q[0])
    py = lambda e: 0.302 + 0.375 * e / V_TOP
    inside = V <= V_TOP
    ax.fill_between(px(q[inside]), py(V[inside]), py(V_TOP), color=SKY, alpha=0.13, lw=0, zorder=2)
    for n in range(3):
        turn = q[V <= E[n]]
        ax.plot(px(turn[[0, -1]]), [py(E[n])] * 2, lw=0.7, color=BLUE, alpha=0.75, zorder=3)
        wave = E[n] + 0.42 * (E[1] - E[0]) * psi[n]
        near = np.abs(psi[n]) > 0.07
        near = slice(np.argmax(near), near.size - np.argmax(near[::-1]))
        ax.fill_between(px(q[near]), py(E[n]), py(wave[near]), color=SKY, alpha=0.40, lw=0, zorder=3)
        ax.plot(px(q[near]), py(wave[near]), lw=0.8, color=BLUE, zorder=4)
    ax.plot(px(q[inside]), py(V[inside]), lw=LW * 0.85, color=BLUE, zorder=5, solid_capstyle="round")
    for xa, n in ((px(-0.10), 1), (px(0.24), 2)):
        ax.annotate("", xy=(xa, py(E[n])), xytext=(xa, py(E[0])),
                    arrowprops=dict(arrowstyle="<|-|>", lw=1.1, color=ARROW, mutation_scale=6,
                                    shrinkA=0, shrinkB=0), zorder=6)

    # The coupling to the reservoir, drawn as the operator it is.
    ax.annotate("", xy=(0.445, 0.495), xytext=(0.290, 0.495),
                arrowprops=dict(arrowstyle="<->", lw=LW_THIN, color="0.4",
                                mutation_scale=8))
    ax.text(0.3675, 0.565, r"$\hat A$", fontsize=LAB, ha="center")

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
    axi.text(XA, 0.36 * J_of(XA) / jmax, r"$\hat A$", fontsize=LAB, color=BLUE,
             ha="center", va="center")
    LX, LY = 0.33, 1.10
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
        (r"$\dot\phi_\mu=\{\phi_\mu,$", "black", 0.008),
        (r"$H_S$", BLUE, 0.002),
        (r"$\}_p+\big(\{\phi_\mu,A\}_p\,F^*+{\rm c.c.}\big)$", "black"),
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
    # Only the real parts are drawn (author, 2026-12-11): they are all that enters
    # for a Hermitian A. Sigma^R(0+) = i int J is imaginary, so the real part of the
    # kernel starts at zero. The noise comes first, as in the force above.
    wq = np.linspace(1e-6, 40 * WC, 400001)
    Jq = J_of(wq)
    # Up to where both functions have settled: further out is flat line.
    tau = np.linspace(0.0, 1.0, 400) * 16.0
    C, S = np.cos(wq[None, :] * tau[:, None]), np.sin(wq[None, :] * tau[:, None])
    SR = np.trapezoid(Jq * S, wq, axis=1) + 1j * np.trapezoid(Jq * C, wq, axis=1)
    Jc = 0.5 * Jq / np.tanh(wq / (2 * TEMP))
    NK = np.trapezoid(Jc * C, wq, axis=1) - 1j * np.trapezoid(Jc * S, wq, axis=1)
    x = tau / tau[-1]

    SR, NK = SR.real / np.abs(SR.real).max(), NK.real / np.abs(NK.real).max()
    # ONE y-range for both, fitted to the data of both, so neither panel has
    # blank space and their amplitudes compare.
    lo = min(SR.min(), NK.min())
    YLIM = (lo - 0.10, 1.08)

    def mini(rect, f, col):
        axi = _mini(ax, rect)
        axi.axhline(0, lw=0.5, color="0.8", zorder=1)
        axi.plot(x, f, lw=LW, color=col, zorder=3)
        axi.set_xlim(0, 1)
        axi.set_ylim(*YLIM)
        axi.text(1.0, -0.04, r"$\tau$", fontsize=LAB, ha="right", va="top",
                 transform=axi.transAxes)
        return axi

    mini([0.57, 0.29, 0.37, 0.37], SR, PURPLE)
    ax.text(0.755, 0.17, r"$\Sigma^{R}(\tau)$", fontsize=LAB, ha="center",
            color=PURPLE)
    ax.text(0.755, 0.06, "memory", fontsize=SMALL, ha="center", color=PURPLE)

    mini([0.07, 0.29, 0.37, 0.37], NK, TEAL)
    ax.text(0.255, 0.17, r"$\overline{\xi(\tau)\,\xi^*(0)}$", fontsize=LAB,
            ha="center", color=TEAL)
    ax.text(0.255, 0.06, "noise", fontsize=SMALL, ha="center", color=TEAL)


def panel_c(ax):
    """Sample the Wigner function, propagate, average.

    Laid out as (c) is, because it carries the same kind of content: two objects
    side by side, each labelled underneath with its symbol and then its name.
    The ensemble is a `_mini` with two spines rather than curves floating in the
    panel -- it is a quantity against time and was drawn without an ordinate,
    which left the right half of the stage reading as blank.
    """
    _stage(ax, "c", "sample and average")

    # ------------------------------------------------- the Wigner function
    # GENERIC PHASE SPACE, NOT A BLOCH SPHERE: the system need not be a spin,
    # so rho_W is drawn as a density projected onto two of its many phase-space
    # variables phi_mu, phi_nu (the phi of panel (b)), with the sampled initial conditions
    # as dots. A tilted, squeezed Gaussian, so it reads as no particular state.
    rng = np.random.default_rng(7)
    axw = _mini(ax, [0.07, 0.30, 0.33, 0.56])
    ang, sa, sb = 0.6, 0.26, 0.115
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    C = R @ np.diag([sa ** 2, sb ** 2]) @ R.T
    Ci = np.linalg.inv(C)
    mu = np.array([0.66, 0.55])
    g = np.linspace(-0.2, 1.3, 300)
    X, Y = np.meshgrid(g, g)
    d = np.stack([X - mu[0], Y - mu[1]], -1)
    W = np.exp(-0.5 * np.einsum("...i,ij,...j->...", d, Ci, d))
    for lev, a in zip(([0.08, 1.01], [0.3, 1.01], [0.6, 1.01]), (0.20, 0.25, 0.35)):
        axw.contourf(X, Y, W, levels=lev, colors=[SKY], alpha=a, zorder=1)
    # A batch drawn a little wider than rho_W and cut at its outer contour,
    # so the dots cover the distribution instead of crowding its centre.
    pts = np.random.default_rng(11).multivariate_normal(mu, 1.8 * C, 200)
    # Samples inside the outer contour only, so none sits on the frame.
    dm = pts - mu
    pts = pts[np.einsum("ni,ij,nj->n", dm, Ci, dm) < 2.0 ** 2][:32]
    axw.plot(pts[:, 0], pts[:, 1], ".", ms=3.6, color=BLUE, zorder=4)
    axw.set_xlim(0, 1.24)
    axw.set_ylim(0, 1.12)
    axw.text(1.02, 0.0, r"$\phi_\mu$", fontsize=LAB, ha="left", va="center",
             transform=axw.transAxes)
    axw.text(-0.04, 1.0, r"$\phi_\nu$", fontsize=LAB, ha="right", va="top",
             transform=axw.transAxes)
    ax.text(0.235, 0.19, r"$\rho_W(t=0)$", fontsize=LAB, ha="center")
    ax.text(0.235, 0.06, "initial sampling", fontsize=SMALL, ha="center", color="0.35")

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
        y0 = rng.uniform(-0.6, 0.6)
        om = rng.uniform(9.0, 16.0)
        c, ph = rng.uniform(0.4, 0.8), rng.uniform(0, 2 * np.pi)
        devs.append(y0 * np.cos(om * x)
                    + c * (1 - np.exp(-4 * x)) * np.sin(om * x + ph))
    devs = np.array(devs)
    devs -= devs.mean(axis=0)
    for d in devs:
        axi.plot(x, mean + d, lw=0.5, color=GREY, alpha=0.35, zorder=2)
        # Each trajectory starts at one of the initial conditions sampled on
        # the left, in their colour.
        # On the y axis itself (t = 0), drawn over the spine.
        axi.plot(x[0], mean[0] + d[0], ".", ms=3.6, color=BLUE, zorder=12,
                 clip_on=False)
    axi.plot(x, mean, lw=1.6, color=TEAL, zorder=4)
    axi.set_xlim(0, 1)
    # Fitted to the trajectories and their starting dots: no blank band.
    allv = mean[None, :] + devs
    pad = 0.04 * (allv.max() - allv.min())
    axi.set_ylim(allv.min() - pad, allv.max() + pad)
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
