r"""Shared constants of the LMG bath, imported by the production scripts.

Used for the paper: `GAMMA` = pi J(omega_0) at Delta = 0.5 (which fixes the Ohmic
coupling gamma = 0.026 of all four methods), `OMEGA_C` = 5, `LATE` = 0.2 (the
late window, the last fifth of a run) and `N` = 32 (the size at which the Lamb
shift table of `check_secular_artefact.py` is built; the Lamb shift does not depend
on N). `main()`, `GRID`, `T_MAX`, `N_TRAJ` and the comments below belong to an
earlier version of Sec. III C (drive without static field, N = 32); `main()` wrote
a data file that is not shipped and is not used in the paper.
"""
from __future__ import annotations

import os
import time

import numpy as np

import exact
import lmg
import run as R

HERE = os.path.dirname(os.path.abspath(__file__))
GAMMA = 0.0997997584884423
# ONE CUTOFF FOR ALL THREE ARMS. Until now the Floquet arms ran at omega_c =
# 20 while the TWA arm ran at 1, so the comparison mixed two changes: the
# approximation AND the bath's shape. gamma(omega_0) was matched, which fixes
# the damping of the undriven magnon but says nothing about the spectral weight
# away from it -- and that weight is precisely what memory is made of. At a
# common omega_c the arms differ ONLY by the approximation, which is the claim.
# 5 J is the middle of the range: omega_0 = 1.73, so the bath is structured on
# the scale of the gap without being so narrow that the Markovian arms are
# being asked for something no Markovian theory could give.
OMEGA_C = 5.0
# T_MAX IS 800, NOT 200. `make_tconv` measured the late-window rms still moving
# at 200 across the onset -- it falls 0.022 at Omega = 0.45 and 0.030 at 0.60
# between Jt = 200 and 1600 -- and settled by 800 (0.7818 against 0.7817 at 1600).
# Those frequencies are the onset, which is what the figure argues about, so the
# number is taken from that measurement rather than assumed. The two master
# equation arms are fixed points of their generators and have no run length.
N, LATE, T_MAX, N_TRAJ = 32, 0.2, 800.0, 20_000
# batch scales INVERSELY with t_max: the bath's coloured-noise array is
# (batch x n_steps) complex128 and is what fills the GPU, so a 4x longer run at
# the stock batch is a 4x larger allocation.
BATCH = max(200, int(10_000 * 200.0 / T_MAX))
# ONE GRID for the three plotted methods, so no curve can be read as smoother
# than another for a reason that is only the sampling. 0.01 is what the Redfield
# and TWA arms can afford at 111 points; it undersamples the Lindblad band's
# ~0.002 structure by five times, which is stated rather than hidden.
# ONE GRID, SHARED BY THE THREE METHODS, but not uniform in Omega. The range runs
# to 3.2 because that is where the recovery COMPLETES: measured against the
# low-Omega plateau of 0.9296, the arm is at 90.5% at Omega = 2.6 and 100.6% at
# 3.2, crossing back through its own starting value there. Past 3.2 it only creeps
# toward the undriven Gibbs state as the drive averages away (105% by 4.5), which
# is asymptotics, not a feature. The tongue has an UPPER edge: the order recovers from about
# 1.6 and is back to 0.85 by 2.5, and a figure stopping at 1.2 shows the system
# losing order without ever showing it come back. Resolution is spent where there
# is structure -- 0.01 across the onset and the band, 0.04 through the smooth
# recovery -- rather than uniformly over a range that is flat for a third of its
# length. Every arm is evaluated on the SAME points, which is what makes the
# curves comparable; uniformity in Omega is not required for that.
GRID = np.round(np.concatenate([np.arange(0.10, 1.2001, 0.01),
                                np.arange(1.24, 3.2001, 0.04)]), 3)
# The field-parallel arm is a text-only number (it fails at every Omega), so it
# keeps the coarse grid rather than spending 111 GPU runs to say so again.
COARSE = np.round(np.arange(0.10, 3.2001, 0.10), 3)


def twa(case, **kw):
    o = R.twa_run(case, kind=kw.pop("kind", "bath"), n_traj=N_TRAJ,
                  t_max=T_MAX, batch=BATCH, **kw)
    k = max(1, int(LATE * len(o["t"])))
    return float(np.sqrt(o["szz"][-k:].mean()))


def main() -> None:
    t0 = time.time()
    ce = lmg.Case(N=N, Delta=0.5, T=0.4, omega_c=OMEGA_C)
    out = {"grid": GRID, "coarse": COARSE}

    out["lindblad"] = np.array([
        exact.floquet_lindblad(ce.at(Omega=float(w)), GAMMA, kmax=25)[2][2]
        for w in GRID])
    print(f"  lindblad done ({time.time()-t0:.0f}s)", flush=True)

    # SAVE THE RAW VALUES AND THE EIGENVALUE, MASK AT PLOT TIME. The positivity
    # violation is a continuum, not a binary: it runs from -1e-7 at Omega = 0.2,
    # where rho is a state for every practical purpose (trace 1 in dimension 33,
    # so typical eigenvalues are 1/33 and the deviation is 3e-6 relative), to
    # -1.85 at the tongue onset, where the arm reports 2.013 for a quantity
    # bounded by one. Discarding points inside the generator bakes one threshold
    # into the data and throws away the evidence for choosing any other; an
    # earlier cut at -1e-9 was below what a dense 1089x1089 eigendecomposition
    # can even resolve (measured: 1e-8 reproducibility at Omega = 0.1).
    red, mn = [], []
    for w in GRID:
        _, rho, sig, _sz = exact.floquet_redfield(ce.at(Omega=float(w)), GAMMA,
                                                  kmax=25, sec_cutoff=1.0)
        mn.append(float(np.linalg.eigvalsh(rho).min()))
        red.append(sig[2])
    out["redfield"] = np.array(red)
    out["redfield_min_eig"] = np.array(mn)
    mn = np.array(mn)
    print(f"  redfield done, min eig in [{mn.min():+.2e}, {mn.max():+.2e}]; "
          f"a state at {(mn > -1e-6).sum()}/{len(mn)} points at tol 1e-6 "
          f"({time.time()-t0:.0f}s)", flush=True)

    mem = R.structured(R.base_case(N=N), OMEGA_C)
    out["twa"] = np.array([twa(mem.at(Omega=float(w))) for w in GRID])
    print(f"  TWA done ({time.time()-t0:.0f}s)", flush=True)

    base = R.base_case(N=N, alpha=0.0)
    out["field"] = np.array([
        twa(base.at(Omega=float(w)), kind="comoving", gamma=GAMMA, axis="field")
        for w in COARSE])
    print(f"  field-parallel done ({time.time()-t0:.0f}s)", flush=True)

    np.savez(os.path.join(HERE, "data", "final.npz"), **out)
    print(f"-> data/final.npz  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
