r"""Spectra and the ratio chi''_O / S_O from the saved runs in data/.

Shared by `figure_4.py` (Fig. 4) and `paper_numbers.py` (Sec. III B2 and the
Fig. 4 checks of App. D). Every cell is at T = 0.3 omega_0.

Each data file holds, for one seed (1000 to 4000 trajectories), the connected correlation
C(tau) of the run without the pulse and the response chi(tau) to the pulse,
measured after the waiting time t_w. `spectra` transforms both onto any frequency
grid with the same Gaussian-times-Tukey window (`dicke_fdr.spectra`, at the
file's own eta and dt) and averages over the seeds. `series` returns the ratio
chi''/S per seed, averaged, with the standard error across seeds.

Data floors. The ratio divides by S, so `series` keeps only frequencies where the
seed-averaged S exceeds a fraction of its maximum, FLOOR = 2 % for the normal-phase
cells and GAP_FLOOR = 5 % for the superradiant ones, and drops every frequency
where any single seed has S <= 0. The superradiant cells are read only in a window
around their polariton (`FIG4`), and `at_peak=True` returns the single point at the
maximum of S.
"""
from __future__ import annotations

import glob
import os

import jax.numpy as jnp
import numpy as np
from twax import reduce as red

import dicke_fdr as m
import run

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIGS = os.path.join(HERE, "figures")

T = 0.30                         # temperature of every Fig. 4 cell
FLOOR = 0.02                     # keep S / S_max above this (normal phase)
GAP_FLOOR = 0.05                 # the same for the superradiant cells

BAND = (2 * T * 0.3, 2.0)        # normal-phase window, omega = 0.18 - 2 omega_0

# Fig. 4: atomic bath, N = 512, normal phase g = 0.4 and superradiant g = 1.2 (mean-field
# start). (pattern, key, omega window of the ratio, floor, ref_lo)
FIG4 = (
    ("f6_ax_n_N512_s*",      r"$a_x$, normal",            BAND,       FLOOR,     0.1),
    ("f6_sx_n_N512_s*",      r"$\sigma^x$, normal",       BAND,       FLOOR,     0.1),
    ("f6_ax_s_g1.2_N512_s*", r"$a_x$, superradiant",      (0.6, 1.4), GAP_FLOOR, None),
    ("f8_sx_tau400_s*",      r"$\sigma^x$, superradiant", (1.6, 3.4), GAP_FLOOR, None),
)


def files(pattern):
    return sorted(glob.glob(os.path.join(DATA, f"{pattern}.npz")))


def _transform(d, w):
    lags = jnp.asarray(d["lags_equilibrium"])
    S, chi = m.spectra(
        red.Correlation(lags=lags, values=jnp.asarray(d["C_equilibrium"]),
                        sem=jnp.asarray(d["C_sem_equilibrium"])),
        red.Correlation(lags=lags, values=jnp.asarray(d["chi_t_equilibrium"]), sem=None),
        jnp.asarray(w),
        eta=float(d["eta_equilibrium"]),
        # The file's own step: the pulse transform divided out depends on dt.
        # Files that do not record dt were run at run.DT.
        dt=float(d["dt_equilibrium"]) if "dt_equilibrium" in d else run.DT)
    return np.asarray(S), np.asarray(chi)


def per_seed(pattern, w):
    """``(S, chi'', T)`` of every seed on the grid ``w``; arrays of shape (seeds, len(w))."""
    S, X, Ts = [], [], []
    for p in files(pattern):
        d = np.load(p)
        s, x = _transform(d, w)
        S.append(s); X.append(x); Ts.append(float(d["T_equilibrium"]))
    return np.array(S), np.array(X), Ts


def spectra(pattern, w):
    """Seed means of S and chi'' on ``w``, and the standard error of chi''."""
    S, X, _ = per_seed(pattern, w)
    return S.mean(0), X.mean(0), X.std(0, ddof=1) / np.sqrt(len(X))


def series(pattern, lo, hi, floor, npts=361, at_peak=False, ref_lo=None):
    """``(omega/2T, chi''/S, standard error, n_seeds)`` on ``[lo, hi]``, or None.

    The ratio is taken per seed and averaged; the error is the spread across seeds.
    Frequencies are kept where the mean S exceeds ``floor`` times its maximum (taken
    over ``omega >= ref_lo`` if given) and every seed has S > 0.
    """
    w = np.linspace(lo, hi, npts)
    S, X, Ts = per_seed(pattern, w)
    if len(S) == 0:
        return None
    assert max(Ts) - min(Ts) < 1e-9, f"{pattern}: mixed temperatures {set(Ts)}"
    mean_S = np.abs(S).mean(0)
    ref = mean_S[w >= ref_lo].max() if ref_lo is not None else mean_S.max()
    k = (mean_S / ref > floor) & np.all(S > 0, axis=0)
    if not k.any():
        return None
    if at_peak:
        i = int(np.argmax(mean_S * k))
        k = np.zeros_like(k); k[i] = True
    r = (X / S)[:, k]
    n = len(S)
    err = r.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(int(k.sum()))
    return w[k] / (2 * Ts[0]), r.mean(0), err, n
