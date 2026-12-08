"""Numbers behind Figs. 2 and 3, Sec. III A (sec:dicke_cavity), Sec. III B 1
(sec:dicke_spinbath), Table I (tab:settings) and App. D (app:checks), from data/.

    PYTHONPATH=.:.. python paper_numbers.py

Each block is headed by the paper label it concerns. The time-step check of
Fig. 2 is printed by `dt_check.py --report`.
"""
import glob
import os

import numpy as np

import figure_2 as f2
import figure_3 as f3

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
L = f2._load


def head(s):
    print(f"\n== {s}")


# ---------------------------------------------------------------- Fig. 2 ----
head("tab:settings, fig:rabi: NM-TWA settings (figure_2.py, rabi.py, rabi_run.py)")
print(f"trajectories {f2.N_TRAJ:.1e}, dt = {f2.DT}/omega_0, memory over the whole run "
      f"(no cutoff), omega_max = 200 kappa, 2e5 quadrature nodes")
print(f"g_c, Eq. (eq:gc): N = 30 panel {np.sqrt(2.0):.3f}, one-atom panel {np.sqrt(0.8):.3f}")

sem_max = 0.0
for number, panel in enumerate(f2.PANELS):
    head(f"sec:dicke_cavity, fig:rabi({'ab'[number]}), N = {panel['N']}: "
         f"max |NM-TWA - exact| in <sigma^x> over omega_0 t <= {panel['x_max']:g}")
    for g in panel["couplings"]:
        nm = f"{panel['tag']}_g{g:.1f}" + ("_idt" if panel.get("identity") else "")
        tw, ex = L(f"twax_{nm}"), L(f"exact_{nm}")
        assert np.allclose(tw[0], ex[0])
        k = tw[0] <= panel["x_max"]
        sem_max = max(sem_max, np.max(tw[2][k]))
        print(f"  g = {g}: {np.max(np.abs(tw[1] - ex[1])[k]):.4f}")
print(f"largest standard error over both panels: {sem_max:.1e}")

# ---------------------------------------------------------------- Fig. 3 ----
d = f3.DELTAS
head("sec:dicke_spinbath: exponent nu of the exact lines (N -> infinity)")
win = (d >= 1e-6 * 0.999) & (d <= 1e-4 * 1.001)
for key, _, _, nu, _ in f3.CASES:
    n = f3._load(f"exact_{key}")
    fit = -np.polyfit(np.log(d[win]), np.log(n[win]), 1)[0]
    local = -np.log(n[-1] / n[-2]) / np.log(d[-1] / d[-2])
    print(f"  {key:8s} fit over 1e-6 <= delta <= 1e-4: {fit:.3f}   "
          f"local slope at delta = {d[-1]:.0e} (last two points): {local:.3f}   "
          f"theory nu = {nu}")
print(f"  2 - 1/s = {2 - 1 / f3.S_FIX:.3f} at s = {f3.S_FIX}")

head("Supplementary: asymptotic nu(s) of the exact solution (data/nu_of_s.npy, "
     "fit over 1e-6..1e-4) against min(1, 2 - 1/s)")
nu = f3._load("nu_of_s")
for s, v in zip(f3.S_SCAN, nu):
    print(f"  s = {s:.3f}  nu = {v:.3f}  theory {f3.nu_theory(s):.3f}")

head("fig:exponents, sec:dicke_spinbath: NM-TWA at N = 1e8 against the exact line")
print(f"  {f3.N_TRAJ} trajectories, dt 0.02, tau_mem 300, except {f3.DEEP} at the two "
      "smallest delta of the cases with the atomic bath; t_max 15/delta, "
      "omega_max 20, 1e5 nodes")
print("  delta: " + " ".join(f"{x:.1e}" for x in f3.SAMPLED_DELTAS))
for key, *_ in f3.CASES:
    line = np.exp(np.interp(np.log(f3.SAMPLED_DELTAS[::-1]), np.log(d[::-1]),
                            np.log(f3._load(f"exact_{key}")[::-1])))[::-1]
    v = np.array([f3._load_sampled(f"twa_{key}_N1e+08_d{i:02d}") for i in range(8)])
    rel = v[:, 0] / line - 1
    z = (v[:, 0] - line) / v[:, 1]
    print(f"  {key:8s} rel. dev " + " ".join(f"{r:+.2f}" for r in rel)
          + "   in SE " + " ".join(f"{x:+.1f}" for x in z))
print("  (both_T2 is not plotted; it backs the T = 2 omega_z sentence of sec:dicke_spinbath)")

head(f"fig:exponents inset: NM-TWA slope (dt = {f3.INSET_DT}) against the exact slope, "
     f"both fitted over {f3.INSET_WINDOW[0]:g} <= delta <= {f3.INSET_WINDOW[1]:g}")
twa = f3.inset_slopes()
window = f3._load("nu_window_of_s")
for s, (v, e) in sorted(zip(f3.INSET_S, twa)):
    th = np.interp(s, f3.S_SCAN, window)
    print(f"  s = {s:.2f}  NM-TWA {v:.3f} +- {e:.3f}  exact {th:.3f}  in SE {(v - th) / e:+.1f}")

head("app:checks: standard error of the N = 1e8 points relative to the photon number")
rel = []
for key, *_ in f3.CASES:
    v = np.array([f3._load_sampled(f"twa_{key}_N1e+08_d{i:02d}") for i in range(8)])
    r = v[:, 1] / v[:, 0]
    rel.append(r)
    print(f"  {key:8s} " + " ".join(f"{x:.3f}" for x in r))
m = np.tile(f3.SAMPLED_DELTAS <= 1e-2 + 1e-12, len(f3.CASES))
print(f"  delta <= 1e-2: {np.concatenate(rel)[m].min():.3f}..{np.concatenate(rel)[m].max():.3f}")

head("app:checks, tab:settings: memory cutoff at the deepest thermal point "
     "(T = 2, N = 1e8, delta = 1e-3, dt = 0.02)")
ex = f3._load("exact_both_T2")
print(f"  exact {np.exp(np.interp(np.log(1e-3), np.log(d[::-1]), np.log(ex[::-1]))):.0f}")
v = f3._load("twa_both_T2_N1e+08_d07")
print(f"  tau_mem 300 (main setting)      {v[0]:.0f} +- {v[1]:.0f}")
for tag, what in (("mem1000", "tau_mem 1000"), ("mem3000_nw3e5", "tau_mem 3000, 3e5 nodes"),
                  ("nw3e5", "tau_mem 300, 3e5 nodes"), ("tmax30", "tau_mem 300, run 30/delta")):
    v = f3._load(f"deepcheck_both_T2_N1e+08_d07_{tag}")
    print(f"  {what:31s} {v[0]:.0f} +- {v[1]:.0f}")
v = f3._load("twa_both_T2_N1e+08_d07_dt0.01_mem1000")
print(f"  used in the paper: dt 0.01, tau_mem 1000: {v[0]:.0f} +- {v[1]:.0f}")

head("tab:settings: the two smallest delta at N = 1e8, main setting (dt 0.02, tau_mem 300) "
     "against the rerun used in Fig. 3 (dt 0.01, tau_mem 1000)")
for key in ("both_T0", "both_T2", "no_loss"):
    line = np.exp(np.interp(np.log(f3.SAMPLED_DELTAS[6:][::-1]), np.log(d[::-1]),
                            np.log(f3._load(f"exact_{key}")[::-1])))[::-1]
    for i, ex_i in zip((6, 7), line):
        a = f3._load(f"twa_{key}_N1e+08_d{i:02d}")
        b = f3._load(f"twa_{key}_N1e+08_d{i:02d}_dt0.01_mem1000")
        print(f"  {key:8s} delta {f3.SAMPLED_DELTAS[i]:.1e}: {a[0]:8.3f} +- {a[1]:.3f}  ->  "
              f"{b[0]:8.3f} +- {b[1]:.3f}   exact {ex_i:.3f}")

head("app:checks, tab:settings: inset slope at s = 2 against the time step")
for dt in (0.02, 0.01, 0.005):
    sl = f3.inset_slopes(dt)
    print(f"  dt = {dt}: " + ("missing" if sl is None else f"{sl[list(f3.INSET_S).index(2.0)][0]:.2f}"))
print(f"  exact: {np.interp(2.0, f3.S_SCAN, window):.2f}")

head("app:checks: time step of the main panel, dt 0.02 -> 0.01 at the same tau_mem")
z = []
for f in sorted(glob.glob(os.path.join(DATA, "twa_*_N1e+08_d*_dt0.01.npy"))):
    a, b = np.load(f.replace("_dt0.01", "")), np.load(f)
    z.append((b[0] - a[0]) / np.hypot(a[1], b[1]))
print(f"  {len(z)} points, max |change| = {np.abs(z).max():.2f} combined SE")

head("app:integration: noise period 4x longer at the deepest points (data/padcheck)")
rel, z = [], []
for f in sorted(glob.glob(os.path.join(DATA, "padcheck", "*mem1000.npy"))):
    a, b = np.load(f), np.load(f.replace(".npy", "_pad4.npy"))
    rel.append(abs(a[0] - b[0]) / b[0])
    z.append(abs(a[0] - b[0]) / np.hypot(a[1], b[1]))
print(f"  {len(rel)} points, max relative change {max(rel):.3f}, max {max(z):.2f} combined SE")
