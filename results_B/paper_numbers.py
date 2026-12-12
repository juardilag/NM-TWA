"""Numbers of Sec. III B2 (sec:thermalization), the Fig. 4 caption (fig:fdr) and the
Fig. 4 paragraphs of App. D (app:checks, tab:settings), from data/.

Run:  PYTHONPATH=.:.. python paper_numbers.py

Each line starts with the label of the part of main.tex it supports. Only the fig:fdr,
tab:settings, g_c and normal-phase lines back the final text; the g = 2, temperature-scan,
waiting-time and cavity-bath lines are further checks at N = 128 that the paper does not quote.
"""
import os

import numpy as np
from scipy.integrate import quad
from scipy.signal import find_peaks

import fdr_spectra as fs


def show(where, text, value):
    print(f"[{where}] {text}: {value}")


def peak(pattern, window=fs.GAP, floor=fs.GAP_FLOOR):
    """(omega/2T, ratio, standard error, seeds) at the maximum of S in the window."""
    x, y, e, n = fs.series(pattern, *window, floor, at_peak=True)
    return float(x[0]), float(y[0]), float(e[0]), n


def lower(pattern):
    """The same at the lower polariton omega_- of the superradiant phase (a_x)."""
    x, y, e, n = peak(pattern + "_s*", fs.LOWER, fs.FLOOR)
    return f"{y:.3f} +- {e:.3f} ({n} seeds; w/2T = {x:.3f}, tanh {np.tanh(x):.3f})"


# --- upper polariton of the superradiant phase, atomic bath, T = 0.3 ----------------
x_gap, y_gap, e_gap, n = peak(fs.GAPPAT)
show("sec:thermalization", "omega_+/2T, and classical/quantum prediction there",
     f"{x_gap:.2f}, {x_gap / np.tanh(x_gap):.2f}")
show("g = 2 check", "chi''/S of sigma^x at omega_+", f"{y_gap:.4f} +- {e_gap:.4f} ({n} seeds)")


# --- critical couplings with the static part of the cut kernel ----------------------
# A Hermitian coupling X sum_k (lambda_k^* b_k + h.c.) shifts the energy by -X^2 int J/omega.
# Atoms, X = S^x/sqrt(N): g_c^2 = omega_0 (omega_z - I). Cavity, X = a + a^dag: omega_0 -> omega_0 - 4 I.
def static_shift(wc, cut=60.0):
    """int J/omega with the kernel cut at tau_mem = cut (and without the cut)."""
    J = lambda w: 0.1 * wc ** 0.5 * w ** 0.5 * np.exp(-w / wc)
    full = quad(lambda w: J(w) / w, 0, np.inf)[0]
    tail = quad(lambda w: J(w) * np.cos(cut * w) / w, 0, 60 * wc, limit=4000)[0]
    return full - tail, full


I_atom, _ = static_shift(2.0)
I_cav, _ = static_shift(1.0)
show("sec:thermalization, app:checks", "g_c, atomic bath (omega_c = 2) / cavity bath (omega_c = 1)",
     f"{np.sqrt(1 - I_atom):.2f} / {np.sqrt(1 - 4 * I_cav):.2f}")

# --- polariton peaks against the Dicke model without the bath (Emary-Brandes) -------
w = np.linspace(0.3, 6, 40000)
for pattern, key, *_ in fs.FIG4:
    S, _, _ = fs.spectra(pattern, w)
    p, _ = find_peaks(S, height=0.05 * S.max())
    show("app:checks", f"peaks of S, {key}", np.round(w[p], 2))
a = 1 / 0.25**2   # (omega_z / mu)^2 at g = 2 g_c, mu = g_c^2 / g^2
show("app:checks", "without the bath: normal g=0.4 (w-, w+); superradiant g=2 (w-, w+)",
     f"{np.sqrt(0.6):.2f} {np.sqrt(1.4):.2f}; {np.sqrt((a + 1 - np.sqrt((a - 1)**2 + 4)) / 2):.2f} "
     f"{np.sqrt((a + 1 + np.sqrt((a - 1)**2 + 4)) / 2):.2f}")

# --- normal phase: both baths, both observables --------------------------------------
normal = [(p, k) for p, k, *_ in fs.FIG4[:2]] + list(fs.CAVITY)
worst = 0.0
for pattern, key in normal:
    x, y, e, n = fs.series(pattern, *fs.BAND, fs.FLOOR, ref_lo=0.1)
    d = np.abs(y - np.tanh(x))
    worst = max(worst, d.max())
    show("app:checks", f"normal phase, {key}: mean / max |ratio - tanh| over w/2T {x.min():.2f}-{x.max():.2f}",
         f"{d.mean():.4f} / {d.max():.4f}")
show("app:checks", "normal phase, largest |ratio - tanh| of any cell", f"{worst:.4f}")

# --- temperature scan of sigma^x at omega_+ ------------------------------------------
xs, ys, es = fs.measure_tsweep()
show("sec:thermalization, app:checks", "T scan: omega_+/2T range, max |ratio - tanh|",
     f"{xs.min():.1f} - {xs.max():.1f}, {np.abs(ys - np.tanh(xs)).max():.4f}")

# --- sigma^x at omega_+: time step, memory cutoff, N, pulse strength ------------------
_, yb, eb, _ = peak("c030_base_s*")
show("app:checks", "rerun of the g = 2 sigma^x cell with the current library (baseline of the shifts)",
     f"{yb:.4f} +- {eb:.4f}")
for pat, lab in (("c030_dt0005_s*", "dt 0.01 -> 0.005"), ("c030_mem150_s*", "tau_mem 60 -> 150"),
                 ("c030_N256_s*", "N 128 -> 256")):
    _, yk, ek, _ = peak(pat)
    show("app:checks", f"shift of the ratio, {lab}", f"{yk - yb:+.4f} +- {np.hypot(eb, ek):.4f}")
_, yk, ek, _ = peak("tsw_T030_tp4800_eps025_s*")
show("app:checks", "shift of the ratio, pulse strength 0.5 -> 0.25 (against the g = 2 sigma^x cell)",
     f"{yk - y_gap:+.4f} +- {np.hypot(e_gap, ek):.4f}")

# --- lower polariton of the superradiant phase, a_x, atomic bath ----------------------
for pat, lab in (("t030_uspcs_tp4800", "+x start, t_w 4800"),
                 ("t030_uspcs_tp19200", "+x start, t_w 19200"),
                 ("t030_uspcs_tp38400", "+x start, t_w 38400"),
                 ("d_mf", "mean-field start, t_w 4800"),
                 ("d_mf_tp19200", "mean-field start, t_w 19200"),
                 ("d2_mf_tp38400", "mean-field start, t_w 38400"),
                 ("leak_cl", "+x start, classical noise, t_w 4800"),
                 ("d2_cl_tp19200", "+x start, classical noise, t_w 19200"),
                 ("d2_cl_tp38400", "+x start, classical noise, t_w 38400"),
                 ("f3_lin_tp4800", "mean-field start, linearized, t_w 4800")):
    show("sec:thermalization, app:checks", f"chi''/S of a_x at omega_-, {lab}", lower(pat))

# --- Fig. 4 superradiant cells (N = 512, g = 1.2): the ratio at each polariton ----------
for (pat, key, win, floor, _), lab in zip(fs.FIG4[2:], ("omega_-", "omega_+")):
    x, y, e, n = peak(pat, win, floor)
    show("fig:fdr", f"chi''/S of {key} at {lab}", f"{y:.4f} +- {e:.4f} ({n} seeds; w/2T = {x:.3f}, tanh {np.tanh(x):.4f})")

x, y, e, n = peak(fs.FIG4[3][0], (0.6, 1.1), fs.GAP_FLOOR)   # sigma^x at omega_-, "not shown"
show("sec:thermalization", "chi''/S of sigma^x, superradiant (N = 512, g = 1.2), at omega_-",
     f"{y:.4f} +- {e:.4f} ({n} seeds; w/2T = {x:.3f}, tanh {np.tanh(x):.4f})")

# --- bath on the cavity, superradiant phase -------------------------------------------
for pat in ("t030_ucavs_s*", "t030_ucavs_dt0005_s*", "t030_ucavs_dt00025_s*"):
    x, y, e, n = peak(pat, fs.LOWER, fs.FLOOR)
    show("app:checks", f"cavity bath, a_x at omega_-, {pat}", f"{y:.3f} +- {e:.3f} vs tanh {np.tanh(x):.3f}")
wg = np.linspace(3.0, 15.0, 2401)
for pat in ("t030_ucsxs_tp4800_s*", "t030_ucsxs_tp4800_dt0005_s*"):
    S, X, _ = fs.per_seed(pat, wg)
    i = int(np.argmax(S.mean(0)))
    r = X[:, i] / S.mean(0)[i]
    show("app:checks", f"cavity bath, sigma^x at the peak of S, {pat}: omega, chi''/S",
         f"{wg[i]:.2f}, {r.mean():.3f} +- {r.std(ddof=1) / np.sqrt(len(r)):.3f}")

# --- drift of the superradiant order parameter, bath on the cavity --------------------
# relaxation.py runs, 500 trajectories: noiseless at several dt, and at dt = 0.01 with
# other memory cutoffs and with classical noise. The pulse comes at t_w = 4800.
at = (1000, 3000, 4800, 5300, 8000)
for f in sorted(fs.files("relax*_s707*")):
    z = np.load(f)
    t, A = z["times"], np.abs(z["A_batches"].mean(0))
    vals = "/".join(f"{A[np.argmin(abs(t - s))]:.1f}" for s in at)
    show("app:checks", f"|<a_x>|(t) at t = {at}, {os.path.basename(f)} (dt {float(z['dt']):g}, "
         f"tau_mem {float(z['mem_time']):g}); peak {A.max():.1f}", vals)
at = (500, 1200, 2400, 4800, 5300)
for pat in ("t030_ucavs_s*", "t030_ucavs_dt0005_s*", "t030_ucavs_dt00025_s*",
            "t030_ucsxs_tp4800_s*", "t030_ucsxs_tp4800_dt0005_s*"):
    fl = fs.files(pat)
    d = np.load(fl[0])
    t = d["times_equilibrium"]
    A = np.abs(np.mean([np.load(f)["A_mean_equilibrium"] for f in fl], 0))
    dt = float(d["dt_equilibrium"]) if "dt_equilibrium" in d else 0.01
    show("app:checks", f"|<A>|(t) at t = {at}, {pat} (dt {dt:g}, A = probe)",
         "/".join(f"{A[np.argmin(abs(t - s))]:.3f}" for s in at))

# --- settings of the Fig. 4 cells (caption, tab:settings) -----------------------------
for pattern, key, *_ in fs.FIG4:
    fl = fs.files(pattern)
    d = np.load(fl[0])
    get = lambda k, dflt: d[k + "_equilibrium"].item() if k + "_equilibrium" in d else dflt
    show("fig:fdr, tab:settings", key,
         f"seeds={len(fl)} n_traj={get('n_traj', '?')} N={get('N', '?')} g={get('g', '?')} "
         f"T={get('T', '?')} gamma={get('alpha', '?')} s={get('s', '?')} omega_c={get('omega_c', '2 (not stored)')} "
         f"dt={get('dt', '0.01 (not stored)')} tau_mem={get('mem_time', '60 (not stored)')} "
         f"t_w={get('t_pulse', '?')} eps={get('eps', '?')}")

# --- Fig. 4 checks (README "Convergence"): dt halved, tau_mem 60 -> 150, N = 512, g = 1.2 ------
for key, win in (("ax", (0.6, 1.4)), ("sx", (0.6, 1.1)), ("sx", (1.6, 3.4))):
    for pat in (f"f6_{key}_s_g1.2_N512", f"f7_{key}_dt0005", f"f7_{key}_mem150"):
        x, y, e, n = peak(pat + "_s*", win, fs.GAP_FLOOR)
        show("README:convergence", f"{key} peak in {win}, {pat}", f"{y:.4f} +- {e:.4f} ({n} seeds; tanh {np.tanh(x):.4f})")
