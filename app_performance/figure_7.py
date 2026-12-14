r"""Fig. 7 (fig:cost): cost of NM-TWA for the Dicke model with the cavity integrated out.

(a) throughput on one H100 (80GB HBM3) against the number of trajectories;
(b) wall time against N for the collective spin and for N separate spins on one H100,
    and for the exact Lindblad solution on the host CPU and on the H100;
(c) throughput against the memory cutoff on the H100, A100 and L40S (window.py).

Every point is the mean over independent runs (one Slurm job each), with the sample
standard deviation as error bar (rep_stats.py). NM-TWA: data_rep2_v2/, data_n1e5_v2/,
data_window_v2/ (ccr_v2.sbatch); exact solution: data_rep2/, data_n1e5/.

Run:  PYTHONPATH=.:.. python figure_7.py    # writes figures/figure_7.pdf
"""
import glob
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, ".."))
from prxstyle import FONT, COLD, SKY, GREY, PAIR, ORDER, PANEL_LETTER, ONE_COLUMN  # noqa: E402
import rep_stats as rs  # noqa: E402
import window as fw  # noqa: E402

# The NM-TWA arms are in the *_v2 folders; the exact arms, which do not use twax,
# in the folders without suffix.
SUFFIX = "_v2"
OUT = os.path.join(HERE, "figures", "figure_7.pdf")
# Separate-spin jobs (b) share 8-GPU nodes, and single runs came out about twice as slow as
# their repeats: a run is kept only if its largest size is within this fraction of the median
# of the runs with the same settings.
OUTLIER_TOL = 0.05
TWA_REP = rs.REP + SUFFIX
fw.DATA = fw.DATA + SUFFIX
TWO_COLUMN, HEIGHT = 7.0, 1.85          # one row of three, as the original figure


TAGS = ["n1000", "n2000", "n5000", "n10000", "n20000", "n50000", "n100000", "n200000",
        "n400000", "n1000000_b1e5", "n2000000_b1e5"]


def ext_arrays(name):
    """(N, t [runs, N]) of the extension jobs (ccr_ext_h100.sbatch) that completed both
    arms; a preempted first attempt leaves a folder with only the per-site file."""
    rows, ns = [], None
    if name not in ("persite_gpu", "exact"):
        return None, None
    for d in rs.jobs("ext", rs.HBM3):
        if not all(os.path.exists(os.path.join(d, f"bench_{k}_ext.npz"))
                   for k in ("persite_gpu", "exact")):
            continue
        z = np.load(os.path.join(d, f"bench_{name}_ext.npz"), allow_pickle=True)
        ns = z["N"] if ns is None else ns
        if len(z["N"]) == len(ns) and (z["N"] == ns).all():
            rows.append(z["t_med"])
    return (ns, np.array(rows)) if rows else (None, None)


N1E5 = os.path.join(HERE, "data_n1e5")
TWA_N1E5 = N1E5 + SUFFIX
# Panel (b) TWA arms at 1e5 trajectories (ccr_n1e5_h100.sbatch), extended past the sizes
# that fit as one call: (job kind, file suffix) in order, each starting at an overlap size.
N1E5_EXT = {"persite_gpu": (("h100x", "_ext"), ("h100z", "_ext3"))}


def n1e5_arrays(kind, name):
    """(N, t [runs, N]) from data_n1e5/<kind>_*/bench_<name>.npz."""
    rep, rs.REP = rs.REP, TWA_N1E5
    try:
        return rs.arrays_across_jobs(kind, name, "t_med", rs.HBM3)
    finally:
        rs.REP = rep


def not_slowed(t):
    """Mask of the runs [runs, N] whose largest size is within OUTLIER_TOL of their median."""
    return np.abs(t[:, -1] / np.median(t[:, -1]) - 1) < OUTLIER_TOL


def per_size(kind, name):
    """(N, mean, sd) of t_med over runs, pooled per size, from data_n1e5/<kind>_*/bench_<name>.npz.
    For the exact arms, whose runs stop at different sizes (one job per size on the CPU,
    out of device memory on the GPU)."""
    by = {}
    for p in glob.glob(os.path.join(N1E5, f"{kind}_*", f"bench_{name}.npz")):
        z = np.load(p, allow_pickle=True)
        for n, t in zip(z["N"], z["t_med"]):
            by.setdefault(int(n), []).append(float(t))
    ns = np.array(sorted(by))
    if not len(ns):
        return ns, ns, ns
    return (ns, np.array([np.mean(by[n]) for n in ns]),
            np.array([np.std(by[n], ddof=1) if len(by[n]) > 1 else 0.0 for n in ns]))


def throughput():
    n, m, s, batched = [], [], [], []
    rep, rs.REP = rs.REP, TWA_REP
    try:
        runs_of = {tag: rs.device_runs("h100", tag, rs.HBM3) for tag in TAGS}
    finally:
        rs.REP = rep
    for tag in TAGS:
        runs = runs_of[tag]
        mean, sd, _ = rs.throughput_stat(runs)
        n.append(runs[0]["n_traj"]); m.append(mean); s.append(sd)
        batched.append(tag.endswith("_b1e5"))
    return np.array(n), np.array(m), np.array(s), np.array(batched)


LW, MS = 1.3, 4.0                       # the main-panel style of the other figures


def open_marker(colour):
    return dict(ms=MS, mfc="white", mec=colour, mew=1.1)


def letter(ax, s):
    ax.annotate(rf"$\mathbf{{({s})}}$", xy=(0.0, 1.0), xycoords="axes fraction",
                xytext=(-30, 2), textcoords="offset points", fontsize=PANEL_LETTER,
                va="bottom")


def main():
    mpl.rcParams.update(FONT)
    # Trajectories, spins and memory cutoff, the three parameters of the cost (author, 2026-10-30).
    fig, (a, b, d) = plt.subplots(1, 3, figsize=(TWO_COLUMN, HEIGHT), constrained_layout=True)

    n, th, th_sd, batched = throughput()
    # One colour and marker per series, open markers, as in every other figure.
    a.errorbar(n[~batched], th[~batched], th_sd[~batched], marker="o", ls="-", lw=LW,
               color=PAIR[0], zorder=3, label="one batch", **open_marker(PAIR[0]))
    a.errorbar(n[batched], th[batched], th_sd[batched], marker="s", ls="none",
               color=PAIR[1], zorder=4, label=r"batches of $10^5$", **open_marker(PAIR[1]))
    a.legend(frameon=False, loc="lower right")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("trajectories")
    a.set_ylabel("steps per s")
    letter(a, "a")
    for ax in (a, b, d):
        ax.grid(True, lw=0.5, alpha=0.2)
        ax.set_axisbelow(True)

    for name, col, mk, ls, lab in (("collective_gpu", ORDER[0], "o", "-", "collective"),
                                   ("persite_gpu", ORDER[1], "s", "-", "separate spins"),
                                   ("exact", ORDER[2], "^", "--", "exact (CPU)")):
        if name == "exact":                 # no trajectories: the 2026-10-13 campaign
            N, t = rs.arrays_across_jobs("h100", name, "t_med", rs.HBM3)
            exts = [ext_arrays(name)]
        else:
            N, t = n1e5_arrays("h100s", name)
            exts = [n1e5_arrays(k, name + suf) for k, suf in N1E5_EXT.get(name, ())]
        if name.startswith("persite"):
            ok = not_slowed(t)
            print(f"  {name}: {int((~ok).sum())} of {len(t)} runs dropped")
            t = t[ok]
        m, sd = t.mean(0), t.std(0, ddof=1)
        # Extension jobs add sizes beyond the ladder; the first size of each repeats the
        # last one so far as an overlap check.
        for Ne, te in exts:
            if Ne is None:
                continue
            new = Ne > N.max()
            if name.startswith("persite"):
                ok = not_slowed(te)
                print(f"  {name} extension: {int((~ok).sum())} of {len(te)} runs dropped")
                te = te[ok]
            print(f"  {name}: overlap N={int(Ne[0])}: campaign {m[-1]:.2f} s, extension "
                  f"{te[:, 0].mean():.2f} s; added N = {Ne[new].tolist()} "
                  f"t = {np.round(te.mean(0)[new], 2).tolist()} (n={len(te)})")
            N = np.concatenate([N, Ne[new]])
            m = np.concatenate([m, te.mean(0)[new]])
            sd = np.concatenate([sd, te.std(0, ddof=1)[new]])
        if name == "exact":                 # N = 40..64, one job per size (ccr_exact_cpu.sbatch)
            for n in (40, 48, 56, 64):
                Nc, mc, sc = per_size("exactcpu", f"exact_cpuN{n}")
                if len(Nc) and Nc[0] > N.max():
                    N, m, sd = (np.concatenate([N, Nc]), np.concatenate([m, mc]),
                                np.concatenate([sd, sc]))
        keep = (N & (N - 1)) == 0        # powers of two, the ladder of the TWA arms
        N, m, sd = N[keep], m[keep], sd[keep]
        b.errorbar(N, m, sd, ls=ls, lw=LW, color=col, marker=mk,
                   label=lab, **open_marker(col))
    # The exact arm on the H100 through qutip-jax (ccr_exact_gpu.sbatch).
    Ng, mg, sg = per_size("exactgpu", "exact_gpu*")
    keep = ((Ng & (Ng - 1)) == 0) | (Ng == 144)   # 144: largest N whose ncut check fits in 80 GB
    Ng, mg, sg = Ng[keep], mg[keep], sg[keep]
    if len(Ng):
        b.errorbar(Ng, mg, sg, ls="--", lw=LW, color=ORDER[3], marker="v",
                   label="exact (GPU)", **open_marker(ORDER[3]))
    b.set_xscale("log", base=2)
    b.set_yscale("log")
    b.set_xticks([1, 16, 256, 4096], ["1", "16", "256", "4096"])
    b.set_xlabel(r"$N$")
    b.set_ylabel("wall time (s)")
    b.set_ylim(1e-4, 3e3)                  # room below the curves for the key
    b.set_yticks([1e-3, 1e-1, 10, 1e3], [r"$10^{-3}$", r"$10^{-1}$", r"$10^{1}$", r"$10^{3}$"])
    # Two-column key (author 2026-11-26) so the y range need not grow for it.
    b.legend(frameon=False, loc="lower right", ncol=2, labelspacing=0.15, borderaxespad=0.2,
             handlelength=0.8, handletextpad=0.25, columnspacing=0.4, fontsize=8, borderpad=0.1)
    letter(b, "b")


    for kind, lab, col, mk in (("h100", "NVIDIA H100", ORDER[0], "o"), ("a100", "NVIDIA A100", ORDER[1], "s"),
                               ("l40s", "NVIDIA L40S", ORDER[2], "^")):
        mt, th, _ = fw.runs(kind)
        d.errorbar(mt, th.mean(0), th.std(0, ddof=1), marker=mk, ls="-", lw=LW, color=col,
                   label=lab, **open_marker(col))
    d.set_xscale("log")
    d.set_yscale("log")
    d.set_xlabel(r"$\tau_{\rm mem}\kappa$")
    d.set_ylabel("steps per s")
    # The key sits below the lowest curve: room of a factor 8 under it (the v2 curves
    # are flat enough to cross a key placed inside their range).
    lowest = min(line.get_ydata().min() for line in d.get_lines())
    d.set_ylim(bottom=lowest / 8)
    d.legend(frameon=False, loc="lower left", labelspacing=0.15, handlelength=1.4)
    letter(d, "c")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
