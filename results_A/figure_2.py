r"""Figure 2 (fig:rabi): Dicke model with Markovian cavity loss, cavity integrated out.

(a) N = 30, omega_z = omega_0, <sigma^x(t)> at g = 0.4, 1.0, 2.0 (g_c = sqrt 2),
    Gaussian sampling.
(b) N = 1 (quantum Rabi model), omega_z = 0.4 omega_0, <sigma^x(t)> at
    g = 0.6, 1.2, 1.8 (g_c = 0.89), discrete sampling plus the star-product
    correction and the spin-1/2 identity (keldax.spin_identity).
kappa = omega_0 in both. NM-TWA (rabi_run.py) against the exact Lindblad
solution (rabi_exact.py, qutip).

Run:
    python figure_2.py                # from the cached data, plot only
    python figure_2.py --compute      # compute what is missing, then plot
    python figure_2.py --point I      # one curve (for an array job)
    python figure_2.py --list
"""
from __future__ import annotations

import argparse
import os
import sys

import jax
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(HERE, "data")
FIGURES = os.path.join(HERE, "figures")

from rabi import Rabi
from rabi_run import sigma_of_t

# The shared plot style (prxstyle.py) lives one directory up. Appended, not
# inserted first, so this folder's own modules take precedence.
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from prxstyle import (  # noqa: E402
    ONE_COLUMN as PRX_ONE_COLUMN, FONT, ORDER, PANEL_LETTER)

# Panel (a), tag "c": N = 30, w = kappa = Delta = 1 -> g_c = sqrt(2); 0.4 normal,
#     1.0 near-critical, 2.0 superradiant.
# Panel (b), tag "a": N = 1, w = kappa = 1, Delta = 0.4 -> g_c = sqrt(0.8) = 0.89;
#     0.6 and 1.2 plus 1.8, well past g_c.
# The tags are file-name prefixes kept from an earlier panel order.
PANELS = (
    dict(tag="c", N=30, Delta=1.0, obs="sx", t_max=20.0, x_max=15.0, star=False,
         couplings=(0.4, 1.0, 2.0), ncut=(24, 36, 52, 72),
         label=r"$\langle\hat\sigma^x(t)\rangle$"),
    dict(tag="a", N=1, Delta=0.4, obs="sx", t_max=30.0, x_max=30.0, star=True, identity=True,
         couplings=(0.6, 1.2, 1.8), ncut=(16, 24, 36, 52),
         label=r"$\langle\hat\sigma^x(t)\rangle$"),
)
N_TRAJ = 120_000
BATCH = 8_000
DT = 0.01
N_SAVES = 300
MARK_DT = 1.5          # marker spacing in time units, so both panels look alike


def model_of(panel, g) -> Rabi:
    return Rabi(N=panel["N"], w=1.0, Delta=panel["Delta"], g=g,
                kappa=panel.get("kappa", 1.0))


def _path(name):
    return os.path.join(DATA, f"{name}.npy")


def _load(name):
    p = _path(name)
    return np.load(p) if os.path.exists(p) else None


def _store(name, array):
    """Atomic, so a killed job leaves no half-file and an array job cannot clash."""
    os.makedirs(DATA, exist_ok=True)
    # np.save appends ".npy" unless the name already ends in it, so write through
    # a handle: the temp name then stays exactly what os.replace is given.
    tmp = _path(name) + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as handle:
        np.save(handle, np.asarray(array))
    os.replace(tmp, _path(name))


def curves():
    """Every (panel, coupling) pair, in a fixed order so ``--point I`` is stable."""
    # "_idt": star-product correction plus the spin-1/2 identity (2026-12-01); the
    # star-only curves keep their old names.
    return [(p, g, f"{p['tag']}_g{g:.1f}" + ("_idt" if p.get("identity") else ""))
            for p in PANELS for g in p["couplings"]]


def compute_curve(index):
    """One keldax curve plus its exact reference, cached.

    ``exact`` is imported here rather than at module scope: it needs qutip, this
    module's constants and cache helpers are imported by scripts that run where
    qutip is not installed (the GPU queue), and a reference is only wanted in the
    one function that computes one.
    """
    import rabi_exact as exact
    panel, g, name = curves()[index]
    if _load(f"twax_{name}") is not None and _load(f"exact_{name}") is not None:
        print(f"{name}: cached")
        return

    key = jax.random.fold_in(jax.random.key(2027), index)
    got = sigma_of_t(model_of(panel, g), key,
                     obs=panel["obs"], t_max=panel["t_max"], dt=DT,
                     n_traj=N_TRAJ, n_saves=N_SAVES, batch_size=BATCH,
                     star=panel["star"], identity=panel.get("identity", False))
    t = np.asarray(got["t"])
    _store(f"twax_{name}", np.stack([t, np.asarray(got["sigma"]),
                                     np.asarray(got["sem"])]))

    # The Fock cutoff is the exact reference's one free parameter, and a
    # superradiant point needs far more of it than a normal-phase one. Converged,
    # not assumed.
    ncut, curve, gap = exact.converged_ncut(
        panel["N"], 1.0, panel["Delta"], g, panel.get("kappa", 1.0), t, panel["obs"],
        panel["ncut"], tol=1e-4)
    _store(f"exact_{name}", np.stack([t, curve]))
    print(f"{name}: keldax {got['seconds']:.0f}s, exact ncut={ncut} (gap {gap:.1e})",
          flush=True)


def make_figure():
    """N = 30 and N = 1 as the two panels of one single-column figure."""
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update(FONT)
    have = 0
    os.makedirs(FIGURES, exist_ok=True)

    # Height chosen so both axes boxes come out at prxstyle.PANEL_HEIGHT.
    fig, axes = plt.subplots(2, 1, figsize=(PRX_ONE_COLUMN, 4.19),
                             constrained_layout=True)
    for number, (panel, ax) in enumerate(zip(PANELS, axes), start=1):

        span = []
        for i, g in enumerate(panel["couplings"]):
            name = f"{panel['tag']}_g{g:.1f}" + ("_idt" if panel.get("identity") else "")
            tw, ex = _load(f"twax_{name}"), _load(f"exact_{name}")
            if tw is None:
                continue
            have += 1
            t, s, sem = tw
            keep = t <= panel["x_max"]
            # NM-TWA as the solid coloured line, the exact solution as open markers of
            # the same colour on top, so a deviation shows as markers off the line.
            ax.plot(t[keep], s[keep], "-", lw=1.3, color=ORDER[i], zorder=3,
                    label=rf"$g/\omega_0={g}$")
            ax.fill_between(t[keep], (s - sem)[keep], (s + sem)[keep],
                            color=ORDER[i], alpha=0.25, lw=0, zorder=2)
            span += [float(np.min(s[keep])), float(np.max(s[keep]))]
            if ex is not None:
                te, ce = ex
                k = te <= panel["x_max"]
                # same number of markers per panel, whatever its time span
                ev = max(1, int(round(MARK_DT * panel["x_max"] / 15.0 / (te[1] - te[0]))))
                ax.plot(te[k][::ev], ce[k][::ev], "o", ms=4.0, mfc="white",
                        mec=ORDER[i], mew=1.1, linestyle="none", zorder=4)

        ax.set_xlim(0.0, panel["x_max"])
        # integer ticks: "15.0" overran the right edge of (a)
        ax.set_xticks(range(0, int(panel["x_max"]) + 1, int(panel["x_max"]) // 3))
        # Headroom for the legend, which sits inside the axes. Just enough for the
        # two rows plus a gap -- the curves keep the rest of the height.
        if span:
            lo, hi = min(span), max(span)
            head = 0.30
            ax.set_ylim(lo - 0.06 * (hi - lo), hi + head * (hi - lo))
        ax.set_xlabel(r"$\omega_0 t$")
        ax.set_ylabel(panel["label"])
        ax.grid(True, lw=0.5, alpha=0.2)
        ax.set_axisbelow(True)

        handles, labels = ax.get_legend_handles_labels()
        # No NM-TWA/exact key: the caption says lines are NM-TWA and circles exact.
        ax.legend(handles=handles, labels=labels, ncol=3,
                  loc="upper center", frameon=False,
                  handlelength=1.0, columnspacing=0.8, handletextpad=0.3,
                  borderaxespad=0.3, labelspacing=0.3)

        # Panel letter outside the axes, top left.
        ax.annotate(rf"$\mathbf{{({'ab'[number - 1]})}}$", xy=(0.0, 1.0),
                    xycoords="axes fraction", xytext=(-30, 2),
                    textcoords="offset points", fontsize=PANEL_LETTER,
                    va="bottom")

    for path in (os.path.join(FIGURES, "figure_2.pdf"), os.path.join(HERE, "figures", "figure_2.png")):
        fig.savefig(path, dpi=300 if path.endswith("png") else None)
        print(f"wrote {path}")
    plt.close(fig)

    print(f"curves available: {have}/{len(curves())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true", help="compute missing curves")
    ap.add_argument("--point", type=int, default=None, metavar="I")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for i, (panel, g, name) in enumerate(curves()):
            print(f"{i:3d}  {name:12s} N={panel['N']:3d} obs={panel['obs']} g={g}")
        return
    if args.point is not None:
        compute_curve(args.point)
        return
    if args.compute:
        for i in range(len(curves())):
            compute_curve(i)
    make_figure()


if __name__ == "__main__":
    main()
