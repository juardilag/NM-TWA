r"""Fig. 5 (fig:methods) and the same figure at Delta_s = U/2 (not in the paper), and the error columns of tab:lmg.

Driven LMG, field 2 (Delta_s + eps cos Omega t) S^x with eps = Delta_d = 0.3 U, N = 64,
Ohmic bath of Sec. III C, start along the ordered direction at Delta = U/2.
figures/figure_crit.pdf: Delta_s = U; figures/figure_crit_app.pdf: Delta_s = U/2.
HEOM open dark-blue circles, NM-TWA purple line, Lindblad (secular) dashed sky-blue
line, Redfield green squares where its one-period map has no mode growing faster than
1e-3 U (shaded where it has one; with the shipped data it never does). For legibility the markers are thinned: HEOM is drawn every
0.4 U up to 6 U, every 1 U above, plus a few listed points (KEEP); Redfield between
the HEOM markers. The printed errors use every computed point.
Also prints the tab:lmg row of Delta_s = 0, which has no figure.
Data: data/delta_scan/ (Redfield, multipliers "margin", Lindblad) and
data/delta_scan/crit_T3200/ (HEOM, NM-TWA); see README.md.
"""
import glob
import os
import re
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prxstyle import ONE_COLUMN, FONT, COLD, GREY, SKY, PANEL_LETTER  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 0.3
N = 64
# HEOM points shown off the display grid: the slow-drive end, the 1->3 resonance peak
# (1.5), the middle of the fall above the main peak (3.4), and 4.5, 5.5
KEEP = (0.1, 1.5, 3.4, 3.8, 4.5, 5.5)
# Redfield points added on the loss of order (Fig. 5 only), between the HEOM markers
FALL = (3.3, 3.5, 3.7, 3.9, 4.2)
FIGS = {"": (1.0,), "_app": (0.5,)}


def _shown(w):
    """HEOM display grid: every 0.4 U up to 6 U, every 1 U above, plus KEEP."""
    w = np.asarray(w)
    return np.where(w <= 6.0 + 1e-9, np.isclose(w * 2.5, np.round(w * 2.5)),
                    np.isclose(w, np.round(w))) | np.isin(np.round(w, 2), KEEP)


def _red_shown(w):
    """Redfield display grid, between the HEOM markers: 0.05, then 0.2, 0.6, 1.0, ...
    (every 0.4 U) up to 6 U, then 6.5 and 7.5; panel() drops any within 0.15 U of a
    HEOM marker."""
    w = np.asarray(w)
    k = np.round(w * 10)
    return np.where(w <= 6.0 + 1e-9, np.isclose(w * 10, k) & ((k - 2) % 4 == 0),
                    np.isin(np.round(w, 2), (6.5, 7.5))) | np.isclose(w, 0.05)


def _load(arm, eps, ds, sub="", n=N):
    """Cached points data/delta_scan/<sub>/<arm>_N<n>_S<ds>_D<eps>_W<Omega>.npy, sorted in Omega."""
    pts = []
    for p in glob.glob(os.path.join(HERE, "data", "delta_scan", sub, f"{arm}_N{n}_S{ds:.2f}_D{eps:.2f}_W*.npy")):
        pts.append((float(re.search(r"_W([\d.]+)\.npy", p).group(1)), np.load(p)))
    pts.sort(key=lambda x: x[0])
    return np.array([w for w, _ in pts]), [v for _, v in pts]


def thermal(ds, T=0.4, n=N):
    """sqrt<(sigma^z)^2> of the undriven spin at static field ds in its Gibbs state at T
    (bare Hamiltonian, no bath), the plateau reference of the caption; 0.287 at ds = U."""
    j = n / 2
    m = np.arange(j, -j - 1, -1)
    jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1)
    E, V = np.linalg.eigh(-(2.0 / n) * np.diag(m ** 2) - ds * (jp + jp.T))
    p = np.exp(-(E - E[0]) / T)
    return float(np.sqrt((p / p.sum()) @ ((V ** 2).T @ (2 * m / n) ** 2)))


def panel(ax, ds, mk):
    eps = EPS
    ax.axhline(thermal(ds), color=GREY, lw=1.0, ls=":", zorder=2.5, label="thermal")
    ax.grid(True, lw=0.5, alpha=0.2)
    ax.set_axisbelow(True)
    wm, mm = _load("margin", eps, ds)
    grow = np.array([np.isfinite(m[1]) and m[1] > 1e-3 for m in mm], bool)
    edges = np.concatenate([[wm[0] - (wm[1] - wm[0]) / 2], (wm[1:] + wm[:-1]) / 2,
                            [wm[-1] + (wm[-1] - wm[-2]) / 2]])
    for k in np.flatnonzero(grow):     # each frequency shades its own cell
        ax.axvspan(edges[k], edges[k + 1], color="0.94", lw=0,
                   label="Redfield unstable" if not ax.patches else None)
    stable = dict(zip(wm, ~grow))
    wr, vr = _load("redfield", eps, ds)
    # no growing mode; drawn also where the periodic state is not positive (Delta_s = U, see the caption)
    ok = np.array([np.isfinite(v[0]) and v[0] < 1 and stable.get(w, False)
                   for w, v in zip(wr, vr)], bool)
    wh, vh = _load("heom", eps, ds, "crit_T3200")
    hs = wh[_shown(wh)]
    sel = ok & _red_shown(wr) & np.array([np.abs(hs - w).min() > 0.15 or w < 0.06 for w in wr], bool)
    if ds == 1.0:
        sel |= ok & np.isin(np.round(wr, 2), FALL)
    if sel.any():
        ax.plot(wr[sel], [v[0] for v, o in zip(vr, sel) if o], "s", ls="none", mec=COLD[1],
                zorder=3, clip_on=False, label="Redfield", **mk)
    wl, vl = _load("lindblad", eps, ds)
    fin = np.array([np.isfinite(v[0]) for v in vl], bool)
    ax.plot(wl[fin], [v[0] for v, f in zip(vl, fin) if f], color=SKY, lw=1.3,
            ls=(0, (3.5, 1.8)), zorder=2, label="Lindblad")
    wt, vt = _load("twa", eps, ds, "crit_T3200")
    ax.plot(wt, [v[0] for v in vt], color=COLD[2], lw=1.3, label="NM-TWA")
    wh, vh = _load("heom", eps, ds, "crit_T3200")
    # NM-TWA the solid line, the exact solution open markers on top; one palette
    # slot per method (prxstyle.ORDER: green, purple, then dark blue); markers thinned
    # to the display grid, all points in the printed errors
    sel = _shown(wh)
    ax.plot(wh[sel], [v[0] for v, o in zip(vh, sel) if o], "o", ls="none", mec=COLD[0],
            zorder=4, clip_on=False, label="HEOM", **mk)
    ax.set_ylabel(r"$\sqrt{\langle(\hat\sigma^z)^2\rangle}$")
    lo, hi = ax.get_ylim()              # label in the right corner away from the high-Omega plateau
    up = (vt[-1][0] - lo) / (hi - lo) < 0.5
    ax.text(0.97, 0.93 if up else 0.07, rf"$\Delta_s={ds:g}U$".replace("=1U", "=U").replace("=0U", "=0"),
            transform=ax.transAxes, ha="right", va="top" if up else "bottom")
    return wt.max()


def stats(ds, eps=EPS, verbose=True):
    """tab:lmg quantities at static field ds: growing-mode count, relative errors
    (method - HEOM)/HEOM at the HEOM frequencies, Redfield only where it has no
    growing mode and a positive periodic state (smallest eigenvalue > -1e-3)."""
    wm, mm = _load("margin", eps, ds)
    grow = np.array([np.isfinite(m[1]) and m[1] > 1e-3 for m in mm], bool)
    stable = dict(zip(wm, ~grow))
    wr, vr = _load("redfield", eps, ds)
    ok = np.array([np.isfinite(v[0]) and v[0] < 1 and stable.get(w, False)
                   for w, v in zip(wr, vr)], bool)
    wl, vl = _load("lindblad", eps, ds)
    fin = np.array([np.isfinite(v[0]) for v in vl], bool)
    wt, vt = _load("twa", eps, ds, "crit_T3200")
    wh, vh = _load("heom", eps, ds, "crit_T3200")
    hv = dict(zip(wh, [v[0] for v in vh]))
    dt = [(w, (v[0] - hv[w]) / hv[w]) for w, v in zip(wt, vt) if w in hv]
    dr = [(w, (v[0] - hv[w]) / hv[w]) for w, v, o in zip(wr, vr, ok) if o and w in hv]
    dl = [(w, (v[0] - hv[w]) / hv[w]) for w, v, f in zip(wl, vl, fin) if f and w in hv]
    out = dict(n_freq=len(wm), grow=wm[grow], n_heom=len(wh), redfield=dr, lindblad=dl, twa=dt,
               dropped=[(w, v[1]) for w, v in zip(wr, vr)
                        if stable.get(w, False) and np.isfinite(v[0]) and not (v[1] > -1e-3 and v[0] < 1)],
               nan_redfield=wr[~np.isfinite([v[0] for v in vr])],
               capped=wr[(np.array([v[2] for v in vr]) >= 3000) & ~grow],
               heom_fit_err=sorted({round(float(v[1]), 6) for v in vh}))
    if verbose:
        print(f"Delta_s={ds}: Redfield grows at {grow.sum()}/{len(mm)} "
              f"({', '.join(f'{w:g}' for w in wm[grow])})")
        print("  Redfield rel err:", " ".join(f"{w:g}:{x:+.3f}" for w, x in dr))
        for name, d in (("Redfield", dr), ("Lindblad", dl), ("NM-TWA", dt)):
            a = np.abs([x for _, x in d])
            print(f"  {name}: median |rel err| {np.median(a):.3f}, max {a.max():.3f} "
                  f"over {len(a)} of {len(wh)} HEOM frequencies")
        print("  NM-TWA rel err:", " ".join(f"{w:g}:{x:+.3f}" for w, x in dt))
    return out


def figure(tag, DS):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update(FONT)
    fig, axes = plt.subplots(len(DS), 1, figsize=(ONE_COLUMN, 1.9 * len(DS) + 0.6),
                             sharex=True, constrained_layout=True, squeeze=False)
    axes = axes[:, 0]
    mk = dict(ms=4.0, mfc="white", mew=1.1)
    wmax = max(panel(ax, ds, mk) for ax, ds in zip(axes, DS))
    if len(DS) > 1:
        for k, ax in enumerate(axes):
            ax.annotate(rf"$\mathbf{{({'abc'[k]})}}$", xy=(0.0, 1.0), xycoords="axes fraction",
                        xytext=(-30, 2), textcoords="offset points", fontsize=PANEL_LETTER,
                        va="bottom")
    axes[-1].set_xlabel(r"$\Omega/U$")
    axes[-1].set_xlim(0.0, np.ceil(max(wmax, 4.0)))
    h, l = [], []
    for ax in axes:                     # one legend entry per method over both panels
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    order = [l.index(x) for x in ("Redfield", "Redfield unstable", "Lindblad", "NM-TWA", "HEOM", "thermal")
             if x in l]
    fig.legend([h[k] for k in order], [l[k] for k in order], loc="outside upper center",
               frameon=False, ncol=3, handlelength=1.8, columnspacing=1.0)
    for ext in ("pdf", "png"):
        p = os.path.join(HERE, "figures", f"figure_crit{tag}{os.environ.get('SUFFIX', '')}.{ext}")   # SUFFIX: draft copy the Overleaf hook does not push
        fig.savefig(p, dpi=300 if ext == "png" else None)
        print("wrote", p)


if __name__ == "__main__":
    for tag, DS in FIGS.items():
        figure(tag, DS)
    for ds in (0.0, 0.5, 1.0):
        stats(ds)
