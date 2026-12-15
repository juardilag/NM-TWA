"""Numbers of Sec. III B2 (sec:thermalization), the Fig. 4 caption (fig:fdr) and the
Fig. 4 paragraphs of App. D (app:checks, tab:settings), from data/.

Run:  PYTHONPATH=.:.. python paper_numbers.py

Each line starts with the label of the part of main.tex or of the root README it supports.
"""
import os

import numpy as np
from scipy.integrate import quad
from scipy.signal import find_peaks

import fdr_spectra as fs


def show(where, text, value):
    print(f"[{where}] {text}: {value}")


def peak(pattern, window, floor):
    """(omega/2T, ratio, standard error, seeds) at the maximum of S in the window."""
    x, y, e, n = fs.series(pattern, *window, floor, at_peak=True)
    return float(x[0]), float(y[0]), float(e[0]), n


# --- critical couplings with the static part of the cut kernel ----------------------
# A Hermitian coupling X sum_k (lambda_k^* b_k + h.c.) shifts the energy by -X^2 int J/omega.
# Atoms, X = S^x/sqrt(N): g_c^2 = omega_0 (omega_z - I).
def static_shift(wc, cut=60.0):
    """int J/omega with the kernel cut at tau_mem = cut (and without the cut)."""
    J = lambda w: 0.1 * wc ** 0.5 * w ** 0.5 * np.exp(-w / wc)
    full = quad(lambda w: J(w) / w, 0, np.inf)[0]
    tail = quad(lambda w: J(w) * np.cos(cut * w) / w, 0, 60 * wc, limit=4000)[0]
    return full - tail, full


I_atom, _ = static_shift(2.0)
show("sec:thermalization, app:checks", "g_c, atomic bath (omega_c = 2)",
     f"{np.sqrt(1 - I_atom):.2f}")

# --- polariton peaks against the Dicke model without the bath (Emary-Brandes) -------
w = np.linspace(0.3, 6, 40000)
for pattern, key, *_ in fs.FIG4:
    S, _, _ = fs.spectra(pattern, w)
    p, _ = find_peaks(S, height=0.05 * S.max())
    show("app:checks", f"peaks of S, {key}", np.round(w[p], 2))
a = 1.2**4   # (omega_z / mu)^2 at g = 1.2 g_c, mu = g_c^2 / g^2, g_c = omega_0 without the bath
show("app:checks", "without the bath: normal g=0.4 (w-, w+); superradiant g=1.2 (w-, w+)",
     f"{np.sqrt(0.6):.2f} {np.sqrt(1.4):.2f}; {np.sqrt((a + 1 - np.sqrt((a - 1)**2 + 4)) / 2):.2f} "
     f"{np.sqrt((a + 1 + np.sqrt((a - 1)**2 + 4)) / 2):.2f}")

# --- normal phase, both observables --------------------------------------
normal = [(p, k) for p, k, *_ in fs.FIG4[:2]]
worst = 0.0
for pattern, key in normal:
    x, y, e, n = fs.series(pattern, *fs.BAND, fs.FLOOR, ref_lo=0.1)
    d = np.abs(y - np.tanh(x))
    worst = max(worst, d.max())
    show("app:checks", f"normal phase, {key}: mean / max |ratio - tanh| over w/2T {x.min():.2f}-{x.max():.2f}",
         f"{d.mean():.4f} / {d.max():.4f}")
show("app:checks", "normal phase, largest |ratio - tanh| of any cell", f"{worst:.4f}")

# --- Fig. 4 superradiant cells (N = 512, g = 1.2): the ratio at each polariton ----------
for (pat, key, win, floor, _), lab in zip(fs.FIG4[2:], ("omega_-", "omega_+")):
    x, y, e, n = peak(pat, win, floor)
    show("fig:fdr", f"chi''/S of {key} at {lab}", f"{y:.4f} +- {e:.4f} ({n} seeds; w/2T = {x:.3f}, tanh {np.tanh(x):.4f})")

x, y, e, n = peak(fs.FIG4[3][0], (0.6, 1.1), fs.GAP_FLOOR)   # sigma^x at omega_-, "not shown"
show("sec:thermalization", "chi''/S of sigma^x, superradiant (N = 512, g = 1.2), at omega_-",
     f"{y:.4f} +- {e:.4f} ({n} seeds; w/2T = {x:.3f}, tanh {np.tanh(x):.4f})")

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
