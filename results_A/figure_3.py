r"""Figure 3 (fig:exponents): steady-state photon number near the superradiant transition.

Approaching the transition from below, the steady-state photon number diverges as
``<a^dag a> ~ delta^-nu`` with ``delta = 1 - g/g_c``, and the exponent depends on
which baths are present (Sec. III B 1):

    T = 0, both baths     nu = 2 - 1/s    set by the bath exponent (1/2 < s < 1)
    T > 0, both baths     nu = 1
    photon loss only      nu = 1
    atomic bath only      nu = 0          (kappa = 1e-4)

Two things are plotted:

* **Open circles** -- the exact ``N -> infinity`` steady state (dicke_exact.py),
  computed on 24 values of delta from 0.3 to 1e-6 and drawn at 10 positions
  between 1e-3 and 0.3 by log-log interpolation of those 24 values.
* **Lines with error bars** -- NM-TWA at N = 1e8 (dicke_run.py), 400 trajectories
  per point. The two smallest delta of the cases with the atomic bath are the
  reruns at dt = 0.01, tau_mem = 1000 (`DEEP`) where they exist.

The inset compares the slope nu fitted over 2e-3 <= delta <= 2e-2 to NM-TWA
(dt = 0.005) and to the exact solution in the same window, as a function of s.

Each NM-TWA point is cached in its own file under ``data/``, written atomically,
so an array job can compute the points independently and a killed job costs one
point.

Run:
    python figure_3.py                  # exact lines (if missing) + plot, from cache
    python figure_3.py --sampled        # also compute missing NM-TWA points, serially (slow)
    python figure_3.py --list           # enumerate the NM-TWA points
    python figure_3.py --point 7        # compute exactly one point, no plot
    python figure_3.py --inset-point 7 --dt 0.005   # one inset point
    python figure_3.py --recompute      # recompute the exact-solution cache only
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import jax
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dicke_exact as exact
from dicke import Dicke
from dicke_run import photon_number

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIGURES = os.path.join(HERE, "figures")

S_FIX = 0.7
BASE = dict(Delta=2.0, omega_z=1.0, omega_M=2.0, s=S_FIX)

# Colours of prxstyle.ORDER, repeated here because CASES is built before that import.
PALETTE = ["#00588C", "#00A08A", "#7B5EC7", "#58B7E6"]
ORDER = [PALETTE[1], PALETTE[2], PALETTE[0], PALETTE[3]]

# Four bath configurations: (key, parameters, label, exponent, colour).
# `kappa=1e-4` rather than 0 for the last one: with no cavity loss at all there is
# no steady state to measure. both_T2 is not plotted; Sec. III B 1 quotes it.

CASES = (
    ("both_T0", dict(kappa=0.5, gamma=0.1, T=0.0),
     r"$T=0$", r"2-1/s", ORDER[0]),
    ("both_T2", dict(kappa=0.5, gamma=0.1, T=2.0),
     r"$T=2\,\omega_z$", r"1", ORDER[3]),
    ("markov", dict(kappa=0.5, gamma=0.0, T=0.0),
     r"$\gamma=0$", r"1", ORDER[1]),
    ("no_loss", dict(kappa=1e-4, gamma=0.1, T=0.0),
     r"$\kappa\to0$", r"0", ORDER[2]),
)

DELTAS = np.logspace(np.log10(0.3), -6.0, 24)          # exact lines
S_SCAN = np.linspace(0.55, 2.0, 16)                    # nu(s) inset

# NM-TWA points. The collective reduction makes N free -- it enters only as the
# sphere radius N/2 and the sqrt(N) coupling -- so the cost is set by the run
# length, n_steps ~ 15/delta. N = 1e4 stays in the list only so that the indices
# of --point (and of the job scripts) do not move; its data are not shipped and
# not used.
SAMPLED_N = (1e4, 1e8)
SAMPLED_DELTAS = np.logspace(np.log10(0.3), -3.0, 8)
N_TRAJ = 400
BATCH = 100        # bounds the colored-noise record at the deepest points

# Inset. The asymptotic exponent 2 - 1/s is reached only below delta ~ 1e-5, out
# of reach of trajectories (t_max = 15/delta), so the inset compares the NM-TWA
# slope with the exact slope fitted in the SAME window, at N = 1e8.
# INSET_S is in the order the points were computed (it fixes the indices of
# --inset-point); the plot sorts it.
INSET_S = (0.55, 0.6, 0.7, 0.85, 1.0, 1.5, 1.15, 1.3, 1.65, 1.8, 2.0)
INSET_N = 1e8
INSET_WINDOW = (2e-3, 2e-2)
INSET_DELTAS = np.logspace(np.log10(INSET_WINDOW[1]), np.log10(INSET_WINDOW[0]), 4)
# dt = 0.02 under-resolves the bath as s -> 2 (slope at s = 2: 0.85, 0.98, 1.02 at
# dt = 0.02, 0.01, 0.005 against 1.04), so the inset uses dt = 0.005 throughout.
INSET_DT = 0.005

# The two smallest delta of the cases with the atomic bath: there mem_time = 300
# truncates the kernel visibly (T = 2, N = 1e8, delta = 1e-3: 179 at 300, 205 at
# 1000, 210 at 3000, exact 217; fig3_deep_point_check.py). They are rerun at the
# settings below and the plot takes that file when it exists (Table I).
DEEP = dict(dt=0.01, mem_time=1000.0)

# The shared plot style (prxstyle.py) lives one directory up. Appended, not
# inserted first, so this folder's own modules take precedence.
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from prxstyle import (  # noqa: E402
    ONE_COLUMN as PRX_ONE_COLUMN, PANEL_HEIGHT as PRX_HEIGHT, FONT,
    INSET_LABEL, INSET_MS, INSET_MEW, INSET_SIZE, panel_inset)



def model(case_kw, delta, N=10_000):
    """A `Dicke` for one case, placed at fractional distance ``delta``."""
    return Dicke(**BASE, **case_kw, N=int(N)).at_delta(delta)


def _path(name):
    return os.path.join(DATA, f"{name}.npy")


def _load(name):
    """The cached array for ``name``, or ``None`` if it was never computed."""
    path = _path(name)
    return np.load(path) if os.path.exists(path) else None


def _store(name, array):
    """Write one point atomically, so a killed job never leaves a partial file."""
    os.makedirs(DATA, exist_ok=True)
    temp = _path(name) + f".{os.getpid()}.tmp"
    np.save(temp, np.asarray(array))
    os.replace(temp + ".npy" if os.path.exists(temp + ".npy") else temp, _path(name))


def sampled_points():
    """Every (case, N, delta) the overlay needs, in a fixed order.

    The order is what makes ``--point i`` a stable address, so an array job and a
    later gather agree on which index is which physics. Appending to `CASES`,
    `SAMPLED_N` or `SAMPLED_DELTAS` is safe; reordering them is not.
    """
    points = []
    for case_key, kw, *_ in CASES:
        for N in SAMPLED_N:
            for i, delta in enumerate(SAMPLED_DELTAS):
                points.append((f"twa_{case_key}_N{N:.0e}_d{i:02d}", kw, N, delta, i))
    return points


def _dt_tag(dt, mem_time=300.0):
    """Name suffix for a run at non-default settings: the default cache keeps its names."""
    return ("" if dt == 0.02 else f"_dt{dt:g}") + ("" if mem_time == 300.0 else f"_mem{mem_time:g}")


def _load_sampled(name):
    """A sampled point, at the DEEP settings if that run exists."""
    deep = _load(name + _dt_tag(**DEEP))
    return deep if deep is not None else _load(name)


def inset_points(dt=0.02):
    """Every (s, delta) of the NM-TWA inset, in a fixed order (append-only)."""
    return [(f"twa_inset_s{s_:.2f}_d{i:02d}{_dt_tag(dt)}", s_, d, i)
            for s_ in INSET_S for i, d in enumerate(INSET_DELTAS)]


def compute_inset_point(index, dt=0.02):
    """One NM-TWA point of the inset, T = 0, both baths, N = INSET_N."""
    name, s_, delta, i = inset_points(dt)[index]
    if _load(name) is not None:
        print(f"{name}: cached")
        return name
    key = jax.random.split(jax.random.key(23), len(INSET_DELTAS))[i]
    t0 = time.time()
    m = Dicke(**{**BASE, **CASES[0][1], "s": s_}, N=int(INSET_N)).at_delta(delta)
    got = photon_number(m, key, n_traj=N_TRAJ, batch_size=BATCH, n_omega=100_000, dt=dt)
    _store(name, [got["n"], got["sem"]])
    print(f"{name}: {got['n']:.5f} +- {got['sem']:.5f}  "
          f"({got['n_steps']} steps, {time.time() - t0:.0f}s)", flush=True)
    return name


def inset_slopes(dt=INSET_DT):
    """NM-TWA slope per s fitted over INSET_DELTAS, with its error; None if incomplete."""
    out = []
    for s_ in INSET_S:
        v = [_load(f"twa_inset_s{s_:.2f}_d{i:02d}{_dt_tag(dt)}") for i in range(len(INSET_DELTAS))]
        if any(x is None for x in v):
            return None
        y = np.array([x[0] for x in v]); e = np.array([x[1] for x in v])
        X = np.log(INSET_DELTAS); W = (y / e) ** 2          # weights on log y
        A = np.vstack([X, np.ones_like(X)]).T
        cov = np.linalg.inv(A.T @ (A * W[:, None]))
        coef = cov @ (A.T @ (W * np.log(y)))
        out.append((-coef[0], np.sqrt(cov[0, 0])))
    return np.array(out)


def compute_point(index, dt=0.02, mem_time=300.0):
    """Compute one sampled point and cache it. Returns its name."""
    name, kw, N, delta, i = sampled_points()[index]
    name += _dt_tag(dt, mem_time)
    # keldax reads KELDAX_NOISE_PAD itself; a padded run is cached under its own name.
    if os.environ.get("KELDAX_NOISE_PAD", "1") != "1":
        name += f"_pad{os.environ['KELDAX_NOISE_PAD']}"
    if _load(name) is not None:
        print(f"{name}: cached")
        return name
    key = jax.random.split(jax.random.key(17), len(SAMPLED_DELTAS))[i]
    t0 = time.time()
    got = photon_number(model(kw, delta, N), key, n_traj=N_TRAJ,
                        batch_size=int(os.environ.get("F3_BATCH", BATCH)), n_omega=100_000, dt=dt,
                        mem_time=mem_time)
    _store(name, [got["n"], got["sem"]])
    print(f"{name}: {got['n']:.5f} +- {got['sem']:.5f}  "
          f"({got['n_steps']} steps, {time.time() - t0:.0f}s)", flush=True)
    return name


def compute_exact(recompute=False):
    """The exact lines and the nu(s) inset. Cheap -- minutes, no cluster needed.

    ``recompute`` deletes only these exact-solution files first, never NM-TWA data.
    """
    if recompute:
        for name in [f"exact_{c[0]}" for c in CASES] + ["nu_window_of_s", "nu_of_s"]:
            if os.path.isfile(_path(name)):
                os.remove(_path(name))

    for key, kw, *_ in CASES:
        if _load(f"exact_{key}") is None:
            t0 = time.time()
            _store(f"exact_{key}",
                   [exact.photon_number(model(kw, d)) for d in DELTAS])
            print(f"exact_{key}: {time.time() - t0:.1f}s", flush=True)

    if _load("nu_window_of_s") is None:
        t0 = time.time()
        _store("nu_window_of_s", [_fit_nu(CASES[0][1], s_, *INSET_WINDOW) for s_ in S_SCAN])
        print(f"nu_window_of_s: {time.time() - t0:.1f}s", flush=True)

    if _load("nu_of_s") is None:
        t0 = time.time()
        _store("nu_of_s", [_fit_nu(CASES[0][1], s) for s in S_SCAN])
        print(f"nu_of_s: {time.time() - t0:.1f}s", flush=True)


def _fit_nu(case_kw, s, lo=1e-6, hi=1e-4):
    r"""Local slope of the exact curve between ``lo`` and ``hi``, i.e. ``nu``.

    Fitted deep in the asymptotic window rather than over the whole range: the
    crossover to the anomalous exponent sits below ``delta ~ 10^-5``, so a fit
    across the visible decades would return something between the two exponents
    and call it ``nu``.
    """
    deltas = np.logspace(np.log10(hi), np.log10(lo), 8)
    kw = dict(case_kw)
    values = np.array([exact.photon_number(Dicke(**{**BASE, **kw, "s": s}).at_delta(d))
                       for d in deltas])
    good = values > 0
    return -np.polyfit(np.log(deltas[good]), np.log(values[good]), 1)[0]


def nu_theory(s):
    """``nu = min(1, 2 - 1/s)``: anomalous while sub-Ohmic, mean field above."""
    return np.minimum(1.0, 2.0 - 1.0 / np.asarray(s, dtype=float))


# One panel at T = 0: what the atomic bath and the photon loss each do. Each entry:
# case key and its legend label; the caption gives kappa and gamma of each case.
PANELS3 = (
    (("both_T0", r"loss + bath"), ("markov", r"loss only"),
     ("no_loss", r"bath only")),
)


def make_figure(sampled=True):  # plot whatever is cached; --sampled only gates computing
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update(FONT)
    fig, ax0 = plt.subplots(figsize=(PRX_ONE_COLUMN, 1.95), constrained_layout=True)  # axes 1.75 in, as Fig. 2(a)
    axes = [ax0]
    d = DELTAS
    xlim = (7e-4, 0.45)
    marks = np.exp(np.linspace(np.log(1e-3), np.log(0.3), 10))
    by_key = {c[0]: c for c in CASES}
    N = SAMPLED_N[-1]                          # N = 1e8 only
    have_all = 0
    for number, (ax, panel) in enumerate(zip(axes, PANELS3)):
        lo, hi = np.inf, 0.0
        for key, lab in panel:
            _, kw, _, nu, colour = by_key[key]
            ex = _load(f"exact_{key}")
            ex_m = np.exp(np.interp(np.log(marks), np.log(d[::-1]), np.log(ex[::-1])))
            ax.loglog(marks, ex_m, "o", ms=4.0, mfc="white", mec=colour, mew=1.1, zorder=6)
            lo, hi = min(lo, ex_m.min()), max(hi, ex_m.max())
            if sampled:
                have = [(SAMPLED_DELTAS[i], _load_sampled(f"twa_{key}_N{N:.0e}_d{i:02d}"))
                        for i in range(len(SAMPLED_DELTAS))]
                have = sorted((x, v) for x, v in have if v is not None)
                have_all += len(have)
                if have:
                    xs = np.array([x for x, _ in have]); ys = np.array([v[0] for _, v in have])
                    es = np.array([v[1] for _, v in have])
                    ax.errorbar(xs, ys, yerr=es, fmt="-", lw=1.3, color=colour,
                                elinewidth=0.8, capsize=1.5, zorder=4)
            ax.plot([], [], "-", lw=1.4, color=colour, label=lab)  # exponents are in the text, not reached on the plot
        ax.set_xlim(*xlim)
        ax.set_ylim(lo / (40.0 if number == 0 else 6.0), hi * 3.0)
        ax.set_xlabel(r"$\delta = 1 - g/g_c$")
        ax.set_ylabel(r"$\langle \hat a^\dagger \hat a\rangle$")
        ax.grid(True, which="major", lw=0.5, alpha=0.2)
        ax.set_axisbelow(True)
        handles, _ = ax.get_legend_handles_labels()
        # No NM-TWA/exact key: the caption says lines are NM-TWA and circles exact.
        ax.legend(handles=handles, loc="lower left", frameon=False, handlelength=1.3,
                  handletextpad=0.5, borderaxespad=0.4, labelspacing=0.3)
    _inset(axes[0])
    print(f"sampled points available: {have_all}")

    os.makedirs(FIGURES, exist_ok=True)
    for path in (os.path.join(FIGURES, "figure_3.pdf"), os.path.join(HERE, "figures", "figure_3.png")):
        fig.savefig(path, dpi=300 if path.endswith("png") else None)
        print(f"wrote {path}")
    plt.close(fig)


def _inset(ax):
    """NM-TWA slope against the exact slope in the same window, as in the main
    panel: the line is NM-TWA at N = 10^8, the open circles the exact solution."""
    # Upper right, past delta ~ 0.05, where every curve has already fallen below
    # it -- the only region of a one-column panel that is genuinely clear.
    axi = panel_inset(ax, 0.98, 0.98, size=0.22, height=0.75 * INSET_SIZE)
    s = S_SCAN
    window = _load("nu_window_of_s")
    twa = inset_slopes()
    if window is not None and twa is not None:
        colour = CASES[0][4]
        axi.plot(s[::2], window[::2], "o", ms=INSET_MS, mfc="white", mec=colour, mew=INSET_MEW, zorder=4)
        order = np.argsort(INSET_S)   # INSET_S is in computation order, not sorted
        axi.errorbar(np.asarray(INSET_S)[order], twa[order, 0], yerr=twa[order, 1], fmt="-", lw=1.2,
                     color=colour, elinewidth=0.6, capsize=0, zorder=2)
    axi.set_xlim(s.min(), s.max())
    axi.set_ylim(0.4, 1.15)
    axi.set_xlabel(r"$s$", fontsize=INSET_LABEL, labelpad=0)
    axi.set_ylabel(r"$\nu$", fontsize=INSET_LABEL, labelpad=0)
    axi.set_yticks([0.5, 1.0])
    axi.set_xticks([1.0, 2.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true",
                    help="recompute the exact-solution files (never the NM-TWA data)")
    ap.add_argument("--sampled", action="store_true",
                    help="also compute missing NM-TWA points (slow)")
    ap.add_argument("--point", type=int, default=None, metavar="I",
                    help="compute sampled point I only, then exit (for array jobs)")
    ap.add_argument("--dt", type=float, default=0.02,
                    help="time step of --point / --inset-point (cached under its own name)")
    ap.add_argument("--mem-time", type=float, default=300.0,
                    help="memory cutoff of --point (cached under its own name)")
    ap.add_argument("--inset-point", type=int, default=None, metavar="I",
                    help="compute NM-TWA inset point I only (0..%d)" % (len(INSET_S) * len(INSET_DELTAS) - 1))
    ap.add_argument("--list", action="store_true",
                    help="list the sampled points and their indices")
    args = ap.parse_args()

    points = sampled_points()
    if args.list:
        for i, (name, _, N, delta, _) in enumerate(points):
            state = "cached" if _load(name) is not None else "-"
            print(f"{i:4d}  {name:34s} N={N:.0e} delta={delta:.4g}  {state}")
        print(f"\n{len(points)} points; SBATCH --array=0-{len(points) - 1}")
        return 0

    if args.inset_point is not None:
        compute_inset_point(args.inset_point, args.dt)
        return 0

    if args.point is not None:
        if not 0 <= args.point < len(points):
            raise SystemExit(f"--point must be in [0, {len(points) - 1}]")
        compute_point(args.point, args.dt, args.mem_time)
        return 0

    compute_exact(args.recompute)
    if args.sampled:
        for i in range(len(points)):
            compute_point(i)
    make_figure()
    have = sum(_load(n) is not None for n, *_ in points)
    print(f"sampled points available: {have}/{len(points)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
