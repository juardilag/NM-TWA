r"""Fig. 6 (fig:persp): Rabi N = 1, cavity kept vs integrated out vs + correction.

    python figure_6.py             # plot from data/ -> figures/figure_6.pdf
    python figure_6.py --compute   # first compute missing curves (GPU; qutip for exact)
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, ".."))
from prxstyle import ONE_COLUMN, FONT, ORDER, GREY, PANEL_LETTER  # noqa: E402

DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "figures", "figure_6.pdf")
SCAN = "star_scan_converged_k1.0_w0.4.json"   # panel (b): dt 0.01 up to 2.8, dt 0.0025 from 3.2 (12-11)
G_MAX = 2.8   # panel (b) ends at 3.1 g_c, where all points have the settings of Fig. 2(b) (author, 12-11)
GS = (0.6, 1.2, 1.8)   # the couplings of Fig. 2(b)
G_COLOUR = dict(zip(GS, ORDER))   # same colours as Fig. 2(b)
X_LO = 0.0
PANEL = dict(N=1, Delta=0.4, obs="sx", t_max=30.0, x_max=30.0,
             ncut=(16, 24, 36, 52))
N_TRAJ, BATCH, DT, N_SAVES, MARK_DT = 120_000, 8_000, 0.01, 300, 3.0
CELLS = (
    dict(engine="explicit", star=False, ls=":", label="cavity propagated"),
    dict(engine="eliminated", star=False, ls="--",
         label="cavity integrated out"),
    dict(engine="eliminated", star=True, ls=":",
         label=r"integrated out $+$ correction"),
    dict(engine="eliminated", star=True, identity=True, ls="-",
         label=r"integrated out $+$ correction $+$ identity"),
)

# The propagated cavity is the same stochastic process as the integrated-out one
# without the correction (App. B), so it is computed but not drawn (author).
# The trajectory part alone (CELLS[2]) is computed but not drawn either (author, 12-11).
SHOWN = (CELLS[1], CELLS[3])


def name(cell, g):
    if cell["engine"] == "explicit":
        return f"star_g{g:.1f}_explicit"
    if cell.get("identity"):
        return f"star_g{g:.1f}_memory_staridt"
    return f"star_g{g:.1f}_memory_{'star' if cell['star'] else 'plain'}"


def load(stem):
    p = os.path.join(DATA, f"{stem}.npy")
    return np.load(p) if os.path.exists(p) else None


def store(stem, array):
    os.makedirs(DATA, exist_ok=True)
    np.save(os.path.join(DATA, f"{stem}.npy"), np.asarray(array))


def compute():
    """Missing curves only: three twax engines and a converged qutip reference per g."""
    import jax
    from rabi import Rabi
    from run import sigma_of_t
    for gi, g in enumerate(GS):
        model = Rabi(N=PANEL["N"], w=1.0, Delta=PANEL["Delta"], g=g, kappa=1.0)
        for i, cell in enumerate(CELLS):
            if load(f"twax_{name(cell, g)}") is not None:
                continue
            got = sigma_of_t(
                model, jax.random.fold_in(jax.random.key(2027), 90 + 10 * gi + i),
                engine=cell["engine"], obs=PANEL["obs"], t_max=PANEL["t_max"],
                dt=DT, n_traj=N_TRAJ, n_saves=N_SAVES, batch_size=BATCH,
                star=cell["star"], identity=cell.get("identity", False))
            store(f"twax_{name(cell, g)}", np.stack(
                [np.asarray(got["t"]), np.asarray(got["sigma"]), np.asarray(got["sem"])]))
        if load(f"exact_star_g{g:.1f}") is None:
            import exact
            times = load(f"twax_{name(CELLS[0], g)}")[0]
            ncut, curve, gap = exact.converged_ncut(
                PANEL["N"], 1.0, PANEL["Delta"], g, 1.0, times, PANEL["obs"],
                PANEL["ncut"], tol=1e-4)
            store(f"exact_star_g{g:.1f}", np.stack([times, curve]))
            print(f"exact g={g}: ncut={ncut} (gap {gap:.1e})")


def plot():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcParams.update(FONT)
    # (b): largest deviation against g from the coupling scan of App. B (Martino 12-05
    # asked for it as an inset; no free area in (a), so a panel below)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(ONE_COLUMN, 3.15), constrained_layout=True,
                                 gridspec_kw=dict(height_ratios=(1.9, 1.0)))
    for g in GS:
        colour = G_COLOUR[g]
        for i, cell in enumerate(SHOWN):
            t, curve, sem = load(f"twax_{name(cell, g)}")
            keep = t <= PANEL["x_max"]
            ax.plot(t[keep], curve[keep], cell["ls"], lw=1.3, color=colour, zorder=3 + i)
            ax.fill_between(t[keep], (curve - sem)[keep], (curve + sem)[keep],
                            color=colour, alpha=0.22, lw=0, zorder=2)
        ref = load(f"exact_star_g{g:.1f}")
        keep = ref[0] <= PANEL["x_max"]
        # Exact solution as open circles of the line colour, as in figure 2.
        ev = max(1, int(round(MARK_DT / (ref[0][1] - ref[0][0]))))
        ax.plot(ref[0][keep][::ev], ref[1][keep][::ev], "o", ms=4.0, mfc="white",
                mec=colour, mew=1.1, linestyle="none", zorder=6)
    ax.set_xlim(X_LO, PANEL["x_max"])
    ax.set_xlabel(r"$\omega_0 t$")
    ax.set_ylabel(r"$\langle\hat\sigma^x(t)\rangle$")
    ax.grid(True, lw=0.5, alpha=0.2)
    ax.set_axisbelow(True)
    # Headroom above the curves holds the key, inside the axes as in figure 2(a).
    ax.set_ylim(-0.55, 1.14)
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0])
    # Line styles and markers are named in the caption (author, 2026-10-30).
    couplings = [Line2D([], [], color=G_COLOUR[g], lw=2.0,
                        label=rf"$g/\omega_0={g}$") for g in GS]
    ax.legend(handles=couplings, loc="upper right", ncol=2,
              frameon=False, handlelength=1.2, handletextpad=0.3,
              borderaxespad=0.2, labelspacing=0.12, columnspacing=0.6)
    import json
    rows = json.load(open(os.path.join(DATA, "star_general",
                                       SCAN)))["engines"]
    rows = [r for r in rows if r["g"] <= G_MAX]
    g = np.array([r["g"] for r in rows])
    for key, ls in (("plain", "--"), ("star_identity", "-")):
        bx.plot(g, [r[key][0] for r in rows], ls, color=GREY, lw=1.3, marker="o", ms=2.5)
    gc = rows[0]["g"] / rows[0]["g_over_gc"]
    bx.axvline(gc, color=GREY, lw=0.6, alpha=0.6)
    bx.text(gc + 0.06, 0.215, r"$g_c$", va="top")
    bx.set_xlim(0, g.max())
    bx.set_ylim(0, 0.23)                   # top tick clear of the panel letter, as in (a)
    bx.set_xlabel(r"$g/\omega_0$")
    bx.set_ylabel(r"$|\delta\langle\hat\sigma^x\rangle|_{\max}$")
    bx.set_yticks([0, 0.1, 0.2])
    bx.grid(True, lw=0.5, alpha=0.2)
    bx.set_axisbelow(True)
    for k, a in enumerate((ax, bx)):
        a.annotate(rf"$\mathbf{{({'ab'[k]})}}$", xy=(0.0, 1.0), xycoords="axes fraction",
                   xytext=(-30, 2), textcoords="offset points", fontsize=PANEL_LETTER,
                   va="bottom")
    fig.savefig(OUT)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    if ap.parse_args().compute:
        compute()
    plot()
