r"""Fig. 4 (fig:fdr): fluctuations and response of a_x and sigma^x, atomic bath, T = 0.3.

(a) S_O (lines) and the FDR prediction chi''_O / tanh(omega/2T) (markers), both divided
    by the maximum of S_O, against omega/2T.
(b) chi''_O / S_O against omega/2T with tanh(omega/2T) (solid) and omega/2T (dashed).
    Error bars: one standard error across the eight seeds. A subset of the points of
    `fdr_spectra.series` is drawn: nine per normal-phase cell, three across each
    superradiant peak.

Circles: normal phase (g = 0.4), squares: superradiant phase (g = 1.2), N = 512.
The a_x superradiant squares are drawn under the other markers.

    PYTHONPATH=.:.. python figure_4.py     # -> figures/figure_4D.pdf
"""
from __future__ import annotations

import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import fdr_spectra as fs
from prxstyle import GREY, ORDER, ONE_COLUMN, FONT, PANEL_LETTER

T = fs.T
MARKERS = ("o", "o", "s", "s")
OUT = os.path.join(fs.FIGS, "figure_4D.pdf")


def letter(ax, k, dx=-30):
    ax.annotate(rf"$\mathbf{{({'abcd'[k]})}}$", xy=(0.0, 1.0), xycoords="axes fraction",
                xytext=(dx, 2), textcoords="offset points", fontsize=PANEL_LETTER, va="bottom")


def main():
    fig, (top, ax) = plt.subplots(2, 1, figsize=(ONE_COLUMN, 3.2), sharex=True,
                                  gridspec_kw=dict(height_ratios=(0.56, 1.0)),
                                  constrained_layout=True)
    lo_x, hi_x = 0.7, 4.0
    w = np.unique(np.r_[np.geomspace(2 * T * lo_x, 2 * T * hi_x, 3000), np.linspace(0.76, 0.86, 600)])
    xs = np.geomspace(lo_x, hi_x, 400)
    ax.plot(xs, np.tanh(xs), color=GREY, lw=1.3, zorder=2)
    for j, ((pattern, key, (rlo, rhi), floor, ref), col, mk) in enumerate(zip(fs.FIG4, ORDER, MARKERS)):
        S, X, _ = fs.spectra(pattern, w)
        # (a) one line per cell, S, with the FDR prediction chi''/tanh(w/2T) as markers on it
        top.plot(w / (2 * T), S / S.max(), color=col, lw=1.3)
        on = np.flatnonzero(S > 0.08 * S.max())
        im = np.unique(np.r_[on[np.linspace(0, len(on) - 1, 6).astype(int)], np.argmax(S)])
        top.plot(w[im] / (2 * T), X[im] / np.tanh(w[im] / (2 * T)) / S.max(), ls="none", marker=mk, ms=3.4, mfc="white",
                 mew=1.0, mec=col, zorder=5 - (j == 2))
        # (b) the ratio
        x, y, e, _ = fs.series(pattern, rlo, rhi, floor, npts=1201, ref_lo=ref)
        if np.ptp(np.log(x)) > 0.3:   # normal-phase cells: evenly in log x, shifted per cell
            lg = np.log(x)
            want = lg.min() + (np.arange(9) + (j + 0.5) / 2) * np.ptp(lg) / 9
            i = np.unique(np.abs(lg[:, None] - want[want <= lg.max()]).argmin(0))
        else:                         # a single peak: three points across it
            i = np.unique(np.linspace(0, len(x) - 1, 3).astype(int))
        ax.errorbar(x[i], y[i], yerr=e[i], ls="none", marker=mk, ms=4.0, mfc="white", mew=1.1, mec=col,
                    ecolor=col, elinewidth=1.0, capsize=0, zorder=4 - (j == 2), label=key)
        print(f"{key}: ratio {y.min():.3f}-{y.max():.3f} over w/2T {x.min():.2f}-{x.max():.2f}, "
              f"largest relative error of the drawn points {np.max(e[i] / y[i]):.3f}")
    top.set(ylim=(-0.05, 1.12), yticks=[0, 1], ylabel=r"$S_{\mathcal O}$ (norm.)")
    ax.set(xscale="log", yscale="log", xlim=(lo_x, hi_x), ylim=(0.4, 2.2), xlabel=r"$\omega/2T$",
           ylabel=r"$\chi''_{\mathcal O}/S_{\mathcal O}$")
    fmt = mpl.ticker.FuncFormatter(lambda v, _: "%g" % v)
    ax.xaxis.set_major_formatter(fmt)
    ax.set_xticks([0.7, 1, 2, 3, 4])
    ax.set_yticks([0.4, 1, 2])
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.plot(xs, xs, color=GREY, lw=1.3, ls=(0, (5, 2)), zorder=2)
    for a_ in (top, ax):      # the two labels on one baseline
        a_.yaxis.label.set(va="baseline", rotation_mode="anchor")
        a_.yaxis.set_label_coords(-0.115, 0.5)
    h, l = ax.get_legend_handles_labels()
    k = [2, 3, 0, 1]   # superradiant keys first
    ax.legend([h[i] for i in k], [l[i] for i in k], loc="lower right", frameon=False, handletextpad=0.2,
              borderaxespad=0.2, labelspacing=0.15)
    for a_ in (top, ax):
        a_.grid(True, lw=0.5, alpha=0.2)
        a_.set_axisbelow(True)
    letter(top, 0); letter(ax, 1)
    os.makedirs(fs.FIGS, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    mpl.rcParams.update(FONT)
    main()
