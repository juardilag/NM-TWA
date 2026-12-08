r"""Bath of the HEOM reference: exponential fit of the bath correlation function.

Used for the paper (through `delta_scan.heom`): `bath_terms(case, n_terms)`, which
computes C(tau) = int dw J(w) [coth(w/2T) cos(w tau) - i sin(w tau)] for the Ohmic
J(w) = alpha w e^{-w/omega_c}, with alpha fixed by pi J(omega_0) = GAMMA at the
case's Delta (0.5, giving alpha = gamma = 0.026), fits it by `n_terms` complex
exponentials (`keldax.heom.fit_exponentials`) and returns the hierarchy terms and
the relative fit error. `keldax.heom.make_solver` uses H_int = A (x) sum_k g_k
(b_k + b_k^dag) with J = sum g_k^2 delta, the paper's convention for a Hermitian A.
`run` and `smoke` are from an earlier version of Sec. III C (drive without static
field); their data are not shipped.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "heom")
FLANK = (0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70)
CONTROLS = (1.00, 2.00, 2.50)            # NM-TWA and Redfield agree here: validates HEOM


def bath_terms(case, n_terms, omega_max=None, tau_max=12.0, dtau=0.01):
    """Exponential fit of C(tau) for the LMG bath; returns (c, ct, nu), fit error."""
    import lmg
    from keldax import heom
    from make_final import GAMMA
    w0, wc = case.omega_0, case.omega_c
    alpha = GAMMA / (np.pi * w0 * np.exp(-w0 / wc))
    J = lambda w: alpha * w * np.exp(-w / wc)
    taus = np.arange(0.0, tau_max, dtau)
    C = heom.correlation(J, case.T, taus, omega_max or 30 * wc, n_omega=200_000)
    c, nu, err = heom.fit_exponentials(C, dtau, n_terms)
    return heom.hierarchy_terms(c, nu), err


def run(N, n_terms, L, dt, omegas, t_max=800.0, late=0.2, snap_time=1.0, closed=False,
        series=False, tag="", obs=None):
    import exact
    import lmg
    from keldax import heom
    from make_final import OMEGA_C
    case = lmg.Case(N=N, Delta=0.5, T=0.4, omega_c=OMEGA_C)
    (c, ct, nu), err = bath_terms(case, n_terms)
    K = len(nu)
    _, Jx, _, Jz = exact._ops(case)
    Jx, Jz = Jx.full(), Jz.full()
    psi = exact.initial(case).full().ravel()
    rho0 = np.outer(psi, psi.conj())
    nsteps = int(round(t_max / dt))
    snap = max(1, int(round(snap_time / dt)))
    nsteps -= nsteps % snap
    H0 = -(2.0 / N) * Jz @ Jz
    solve = heom.make_solver(A=Jx / np.sqrt(N), sp=Jx, H0=H0, K=K, L=L,
                             dt=dt, nsteps=nsteps, snap=snap, obs=(2.0 * Jz / N) @ (2.0 * Jz / N) if obs is None else obs)
    th = 0.5 * dt * np.arange(2 * nsteps + 1)
    # make_solver: H = H0 - (Om sp + Om* sp^dag)/2 = H0 - Re(Om) Jx for sp = Jx, so
    # -2 Delta cos(Omega t) Jx needs Om = 2 Delta cos(Omega t).
    Om = np.array([2.0 * case.Delta * np.cos(w * th) for w in omegas])
    b = len(omegas)
    tile = lambda x: np.repeat(np.asarray(x)[None], b, 0)
    if closed:                                  # bath off: must reproduce exact.closed
        c, ct = 0 * c, 0 * ct
    t0 = time.time()
    rec = np.asarray(solve(Om, tile(c), tile(ct), tile(nu), rho0)).real   # (b, n_snap + 1)
    k = max(1, int(late * (rec.shape[1] - 1)))
    val = np.sqrt(rec[:, -k:].mean(1))
    print(f"N={N} K={K} (fit err {err:.1e}) L={L} ADOs={heom.n_ados(K, L)} dt={dt}: "
          f"{time.time() - t0:.0f}s", flush=True)
    for w, v in zip(omegas, val):
        print(f"  Omega={w:.2f}  sqrt<sz^2>={v:.4f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"heom{tag}_N{N}_K{n_terms}_L{L}_dt{dt:g}.npz"), Omega=np.array(omegas),
             value=val, series=rec, t=np.arange(rec.shape[1]) * snap * dt, fit_err=err,
             K=K, L=L, dt=dt, N=N)
    return (val, rec) if series else val


def smoke():
    """N = 8: HEOM converged in fit, depth and dt, then against Redfield at the same N."""
    import check_secular_artefact as csa
    ws = (0.54, 2.0)
    import exact, lmg
    # Drive and Hamiltonian convention: HEOM with the bath off against the exact unitary
    # dynamics, sqrt<sz^2> over t <= 100 sampled every 1/U.
    case = lmg.Case(N=8, Delta=0.5, T=0.4, omega_c=5.0)
    import qutip as qt
    _, rec = run(8, 4, 2, 0.01, ws, t_max=100.0, late=1.0, closed=True, series=True)
    j, _, _, Jz = exact._ops(case)
    for i, w in enumerate(ws):
        c = case.at(Omega=w)
        ex = qt.sesolve(exact.hamiltonian(c), exact.initial(c), np.arange(rec.shape[1]) * 1.0,
                        e_ops=[(Jz / j) * (Jz / j)], options={"atol": 1e-12, "rtol": 1e-10,
                                                               "nsteps": 200_000}).expect[0]
        print(f"closed N=8 Omega={w}: max |HEOM - exact| of <sz^2>(t) = "
              f"{np.abs(rec[i] - ex).max():.1e}", flush=True)
    for nt in (3, 4, 6):
        _, err = bath_terms(__import__("lmg").Case(N=8, Delta=0.5, T=0.4, omega_c=5.0), nt)
        print(f"fit with {nt} terms: max rel error {err:.1e}", flush=True)
    for nt, L, dt in ((4, 2, 0.01), (4, 3, 0.01), (6, 3, 0.01), (4, 3, 0.005)):
        run(8, nt, L, dt, ws, t_max=400.0)
    for w in ws:
        print(f"Redfield N=8 Omega={w}: {csa.point((8, w, 'redfield'))[0]:.4f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke()
    else:
        N, nt, L, dt = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
        ws = tuple(float(x) for x in sys.argv[6:]) or FLANK + CONTROLS
        run(N, nt, L, dt, ws)
