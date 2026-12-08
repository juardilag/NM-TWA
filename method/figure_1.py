r"""Figure 1 (fig:protocol): the construction. Run: python figure_1.py

The counterpart of figure 1 of Ref. Hosseinabadi2025, drawn for a method whose
input is a microscopic reservoir rather than a Lindblad master equation.

WHAT EACH PANEL HAS TO CARRY, and why it is drawn and not written:

  (a) the INPUT is a spectral density with shape. Drawn as a real curve with the
      system frequency marked on it and the flat Lindblad rate over it in grey,
      because "the bath has structure where the system lives" is the entire
      premise and a written rate would state the opposite.
  (b) the ONLY approximation, and what it leaves: the Langevin equation, with
      the two objects it introduces drawn as the functions they are, a decaying
      kernel in tau and a coloured spectrum in omega. Leader lines into a
      formula were what the previous version used and they crossed it. The
      spectrum is labelled as the spectrum OF XI, because xi is what the
      equation above it contains: Sigma^K appears nowhere in the equation, and
      labelled only by its own symbol it reads as a third object.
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


# ------------------------------------------------------------------ the stages
def panel_a(ax):
    """Spins, and a reservoir that has structure at the system's own frequency.

    The whole stage sits 0.09 lower than its natural placement: laid out from the
    top it ran 0.21 to 0.96, centred on 0.59 against a panel centred on 0.50, and
    every bit of the slack was underneath the spectral density.
    """
    _stage(ax, "a", "driven system, bath")

    # The drive, above the system and pointing at it. It belongs in the input
    # panel because it is what the rest of the paper turns on: a coherent drive
    # moves both the response frequency and the order-parameter direction, which
    # is the pair of failures sec:lmg prices.
    xd = np.linspace(0, 1, 160)
    ax.plot(0.035 + 0.26 * xd, 0.792 + 0.035 * np.sin(5.2 * np.pi * xd),
            lw=LW * 0.8, color=PURPLE, zorder=3)
    ax.annotate("", xy=(0.165, 0.707), xytext=(0.165, 0.762),
                arrowprops=dict(arrowstyle="-|>", lw=LW_THIN, color=PURPLE,
                                mutation_scale=6, shrinkA=0, shrinkB=0))
    ax.text(0.325, 0.792, r"$\Omega$", fontsize=LAB, ha="left", va="center",
            color=PURPLE)

    # The bath is labelled by its state, not by {omega_k, g_k} "at T": modes
    # and couplings have no temperature; the bath's initial state has.
    # "Gaussian": the method's one assumption on that state (Sec. II), thermal or not.
    ax.text(0.71, 0.86, r"Gaussian bath", fontsize=SMALL + 0.5,
            ha="center", va="center", color=TEAL)

    # THE SYSTEM IS A BOX, and the cavity is inside it. In this construction a
    # mode is never a third sector: it is either part of H_S, integrated with the
    # spins, or part of the reservoir, in which case it IS the J(omega) on the
    # right -- which is what app:cavity measures. Drawn between the two it would
    # show three sectors where the method has two, so it goes in the box and the
    # caption carries the alternative.
    ax.add_patch(FancyBboxPatch((0.045, 0.247), 0.235, 0.435,
                                boxstyle="round,pad=0.008,rounding_size=0.03",
                                lw=0.7, ls=(0, (2.5, 2)), edgecolor="0.62",
                                facecolor="none", zorder=2))
    ax.text(0.1625, 0.177, r"$H_S$", fontsize=LAB, ha="center", color=BLUE)

    # A Dicke picture: the spins sit inside the cavity, at the antinodes of the
    # standing wave of the mode they share (J. E. Ardila-Garcia).
    yc, x0m, x1m = 0.465, 0.072, 0.253
    for xm, sign in ((x0m, -1.0), (x1m, 1.0)):
        arc = np.linspace(-1.0, 1.0, 60)
        ax.plot(xm + sign * 0.014 * (1 - arc ** 2), yc + 0.100 * arc,
                lw=LW * 1.6, color=BLUE, solid_capstyle="round", zorder=4)
    xw = np.linspace(0, 1, 300)
    xs = x0m + 0.012 + (x1m - x0m - 0.024) * xw
    env = 0.068 * np.abs(np.sin(3 * np.pi * xw))
    ax.fill_between(xs, yc - env, yc + env, color=SKY, alpha=0.45, lw=0, zorder=2)
    # Spins at the three antinodes, tilted so they read as a state.
    for k in range(3):
        xa = x0m + 0.012 + (x1m - x0m - 0.024) * (k + 0.5) / 3
        ax.plot(xa, yc - 0.030, "o", ms=2.0, color=BLUE, zorder=5)
        ax.annotate("", xy=(xa + 0.010, yc + 0.034), xytext=(xa, yc - 0.030),
                    arrowprops=dict(arrowstyle="-|>", lw=LW * 0.8, color=BLUE,
                                    mutation_scale=5.5, shrinkA=0, shrinkB=0),
                    zorder=5)

    # The coupling to the reservoir, drawn as the operator it is.
    ax.annotate("", xy=(0.445, 0.467), xytext=(0.290, 0.467),
                arrowprops=dict(arrowstyle="<->", lw=LW_THIN, color="0.4",
                                mutation_scale=8))
    ax.text(0.3675, 0.537, r"$A$", fontsize=LAB, ha="center")

    # The bath, AS ITS SPECTRAL DENSITY. The flat grey line is the Lindblad
    # input drawn on the same axes: the difference between the two curves at
    # omega_0 is what the rest of the paper measures.
    axi = _mini(ax, [0.46, 0.21, 0.50, 0.50])
    w = np.linspace(0, 1, 300)
    J = w ** 0.5 * np.exp(-w / 0.38)
    J = J / J.max()
    axi.fill_between(w, 0, J, color=TEAL, alpha=0.22, lw=0)
    axi.plot(w, J, lw=LW, color=TEAL)
    # The flat Lindblad J takes the value of J at omega_0, so the two meet there.
    # (It was at 0.62 while J(omega_0) = 0.696: the line missed omega_0.)
    W0 = 0.52
    J0 = np.interp(W0, w, J)
    # No flat Lindblad-rate line (it would mislead); the Lindblad limit
    # is marked only by the vertical line at omega_A, where it reads J.
    # omega_0 sits on the SLOPE, not on the peak: the premise is that the bath
    # varies over the range the system occupies, and a system parked on the
    # maximum would be the one case where a flat rate is locally right.
    axi.axvline(W0, lw=1.1, ls=":", color="0.35", ymax=0.80)
    # The one value of J(omega) the Lindblad limit uses, where the line meets it.
    axi.plot(W0, J0, "o", ms=2.6, color="0.35", zorder=5, clip_on=False)
    axi.set_xlim(-0.02, 1.02)
    axi.set_ylim(-0.03, 1.30)
    axi.text(0.16, 1.26, r"$J(\omega)$", fontsize=LAB, color=TEAL,
             ha="left", va="top")
    axi.text(W0 + 0.03, 1.02, "Lindblad", fontsize=SMALL, color=GREY,
             ha="left", va="center")
    axi.text(W0, -0.07, r"$\omega_A$", fontsize=LAB, ha="center", va="top",
             transform=axi.get_xaxis_transform(), color="0.25")
    axi.text(1.02, -0.07, r"$\omega$", fontsize=LAB, ha="right", va="top",
             transform=axi.get_xaxis_transform())


def panel_b(ax):
    """The one approximation, and the two objects it leaves behind."""
    _stage(ax, "b", "Langevin equation")

    # The schematic form of Eq. (3) for one Hermitian A: the force F is named, as
    # in the text, and spelled out on its own line.
    ax.text(0.5, 0.900, r"$\dot\phi=\{\phi,H_S\}_p+\{\phi,A\}_p\,F$",
            fontsize=LAB, ha="center", va="center")
    ax.text(0.5, 0.755, r"$F=\xi-\Sigma^{R}\ast A$",
            fontsize=LAB, ha="center", va="center")

    # BOTH IN TIME, computed from the J(omega) of panel (a) through the
    # Hermitian column of the bath table. The kernel decays over the memory
    # time; for this sub-Ohmic J at finite T the noise correlation decays only
    # as tau^(s-1), so it is still at a quarter of its start at the right edge
    # The caption says so. In time the Hermitian kernel is a single real function.
    S, WC, TEMP = 0.5, 0.38, 0.23        # the s, omega_c, T of panel (a)
    wq = np.linspace(1e-6, 60 * WC, 200001)
    Jq = wq ** S * np.exp(-wq / WC)
    tau = np.linspace(0.0, 1.0, 300) * 9.0 / WC
    # Sigma^R(tau) = 2 int J sin(w tau); noise correlation ~ int J coth cos(w tau)
    SR = np.trapezoid(Jq[None, :] * np.sin(wq[None, :] * tau[:, None]), wq, axis=1)
    NK = np.trapezoid((Jq / np.tanh(wq / (2 * TEMP)))[None, :]
                      * np.cos(wq[None, :] * tau[:, None]), wq, axis=1)
    x = tau / tau[-1]

    axi = _mini(ax, [0.07, 0.29, 0.37, 0.37])
    axi.plot(x, SR / np.abs(SR).max(), lw=LW, color=PURPLE)
    # The memory cutoff of the protocol (Sec. II, step 4): the convolution keeps
    # the kernel up to tau_mem and drops the tail beyond, shaded.
    XM = 0.72
    axi.axvspan(XM, 1.0, color="0.94", lw=0, zorder=0)   # = the "Redfield grows" shade of figure_crit.py
    axi.axvline(XM, lw=LW_THIN, ls="--", color="0.45", ymax=0.80)
    axi.text(XM + 0.02, 0.98, r"$\tau_{\rm mem}$", fontsize=SMALL, color="0.3",
             ha="left", va="center")
    axi.set_xlim(0, 1)
    axi.set_ylim(-0.1, 1.12)
    axi.text(1.0, -0.04, r"$\tau$", fontsize=LAB, ha="right", va="top",
             transform=axi.transAxes)
    ax.text(0.255, 0.17, r"$\Sigma^{R}(\tau)$", fontsize=LAB, ha="center",
            color=PURPLE)
    ax.text(0.255, 0.06, "memory", fontsize=SMALL, ha="center", color=PURPLE)

    axj = _mini(ax, [0.57, 0.29, 0.37, 0.37])
    axj.plot(x, NK / np.abs(NK).max(), lw=LW, color=TEAL)
    axj.set_xlim(0, 1)
    axj.set_ylim(-0.1, 1.12)
    axj.text(1.0, -0.04, r"$\tau$", fontsize=LAB, ha="right", va="top",
             transform=axj.transAxes)
    ax.text(0.755, 0.17, r"$\overline{\xi(\tau)\xi(0)}$", fontsize=LAB,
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
    for ax, fn in zip(axes, (panel_a, panel_b, panel_c)):
        fn(ax)
    fig.subplots_adjust(left=_L, right=_R, top=_TOP, bottom=_BOT, wspace=_WS)
    for x in ARROW_X:
        _arrow(fig, x, ARROW_Y)
    p = os.path.join(HERE, "figures", "figure_1.pdf")
    fig.savefig(p)
    print(f"wrote {os.path.normpath(p)}")
    plt.close(fig)


if __name__ == "__main__":
    build()
