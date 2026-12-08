"""Floquet Redfield equation of the driven LMG, integrated in time to its periodic state.

Used for the paper (through `delta_scan.py`, `growmode.py`, `approx_check.py`):
`floquet(case)` (quasienergies and the harmonics X^(k) of the coupling operator
A = S^x/sqrt(N) and Z^(k) of Jz^2 in the Floquet-mode frame), the bath spectrum `C`
and Lamb-shift kernel `S` (Ohmic, omega_c = 5, T = 0.4, gamma = 0.026), and
`steady(case, "redfield")`. The equation is integrated with RK4 in the Floquet
frame, with every harmonic pair kept (no secular step):

  redfield  Lambda(t) = sum_k [C/2 + iS](w) X^(k) e^{-ik Omega t},
            rho' = -i[eps, rho] - [A, Lambda rho - rho Lambda^dag]      (not CP)

`steady` starts from the maximally mixed state and stops when the state after one
period changes by less than `tol` (1e-8) or after `max_periods` (3000) periods; it
returns the period-averaged sqrt<(2Jz/N)^2>, the smallest eigenvalue of the
period-averaged density matrix and the number of periods. The "redfield0" (no
Lamb shift) and "ule" variants and the command line (scan, wide, zoom, nscale,
grid) are from an earlier version of Sec. III C and are not used in the paper.
"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")   # 10 workers; BLAS threads oversubscribe otherwise
from multiprocessing import Pool
import numpy as np
import qutip as qt
import exact, lmg
from make_final import GAMMA, GRID, N as N0, OMEGA_C

HERE = os.path.dirname(os.path.abspath(__file__))
KMAX, NT, NSUB = 25, 128, 1024     # sidebands, Fourier samples, RK4 steps per period

# S(w) depends only on the bath (T, omega_c), not on Omega or N: tabulate once.
_base = lmg.Case(N=N0, Delta=0.5, T=0.4, omega_c=OMEGA_C)
_WS = np.linspace(-40.0, 40.0, 8001)
_SS = exact.lamb_shift(_base, GAMMA, _WS)
S = lambda w: np.interp(w, _WS, _SS)
C = exact._bath_spectrum(_base, GAMMA)


def floquet(case):
    """eps, X^(k) of A = S^axis/sqrt(N) and Z^(k) of Jz^2 in the Floquet-mode frame."""
    j, Jx, Jy, Jz = exact._ops(case)
    Td = 2 * np.pi / case.Omega
    fb = qt.FloquetBasis(exact.hamiltonian(case), Td)
    eps = np.asarray(fb.e_quasi, float)
    ts = np.arange(NT) * Td / NT
    A, Z2 = {"x": Jx, "y": Jy}[case.axis].full() / np.sqrt(case.N), (Jz * Jz).full()   # S^axis/sqrt(N), as in lmg.Drift
    mel = np.empty((2, NT, eps.size, eps.size), complex)
    for i, t in enumerate(ts):
        U = fb.mode(t, data=True).to_array()
        mel[0, i], mel[1, i] = U.conj().T @ A @ U, U.conj().T @ Z2 @ U
    ks = np.arange(-KMAX, KMAX + 1)
    ph = np.exp(1j * np.outer(ks, case.Omega * ts)) / NT
    X, Z = (np.einsum("ki,iab->kab", ph, m) for m in mel)
    return j, eps, ks, X, Z


def steady(case, kind, tol=1e-8, max_periods=3000, rho0=None):
    """Period-averaged sqrt<Jz^2>/j and min eigenvalue of rho over the last period."""
    j, eps, ks, X, Z = floquet(case)
    d, Om = eps.size, case.Omega
    Td = 2 * np.pi / Om
    w = eps[None, :] - eps[:, None] + ks[:, None, None] * Om
    red = kind.startswith("redfield")
    G = ((0.5 * C(w) + 1j * S(w) * (kind == "redfield")) * X if red
         else np.sqrt(C(w)) * X)
    # Operators at the 2*NSUB half-step times of one period (periodic, so reused).
    tt = np.arange(2 * NSUB) * Td / (2 * NSUB)
    e = np.exp(-1j * np.outer(tt, ks * Om))                       # (t, k)
    Gt = np.einsum("tk,kab->tab", e, G)
    At = np.einsum("tk,kab->tab", e, X)
    Zt = np.einsum("tk,kab->tab", e, Z)
    if kind == "ule":
        LdL = np.conj(np.transpose(Gt, (0, 2, 1))) @ Gt
    E = eps[:, None] - eps[None, :]

    def rhs(i, r):
        if red:
            K = Gt[i] @ r - r @ Gt[i].conj().T
            return -1j * E * r - (At[i] @ K - K @ At[i])
        L = Gt[i]
        return -1j * E * r + L @ r @ L.conj().T - 0.5 * (LdL[i] @ r + r @ LdL[i])

    r = np.eye(d, dtype=complex) / d if rho0 is None else rho0
    h = Td / NSUB
    for p in range(max_periods):
        r0 = r
        acc, rbar = 0.0, np.zeros_like(r)
        for n in range(NSUB):
            i = 2 * n
            acc += np.real(np.trace(r @ Zt[i])); rbar += r
            k1 = rhs(i, r); k2 = rhs(i + 1, r + 0.5 * h * k1)
            k3 = rhs(i + 1, r + 0.5 * h * k2); k4 = rhs((i + 2) % (2 * NSUB), r + h * k3)
            r = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        v = np.sqrt(max(acc / NSUB, 0.0)) / j
        if np.abs(r - r0).max() < tol:      # stroboscopic fixed point reached
            break
    rbar /= NSUB
    return v, float(np.linalg.eigvalsh(0.5 * (rbar + rbar.conj().T)).min()), p + 1


def secular(case):
    return float(exact.floquet_lindblad(case, GAMMA, kmax=KMAX)[2][2])


def point(args):
    Nn, Om, kind = args
    c = lmg.Case(N=Nn, Delta=0.5, T=0.4, omega_c=OMEGA_C, Omega=float(Om),
                 axis=os.environ.get("LMG_AXIS", lmg.Case.axis))
    return secular(c) if kind == "secular" else steady(c, kind)


def n_ext(v):
    dv = np.diff(v)
    return int(np.sum(dv[1:] * dv[:-1] < 0))


def run(grid, jobs, nproc=int(os.environ.get("NPROC", "10"))):
    with Pool(nproc) as pool:
        return pool.map(point, jobs, chunksize=1)


if __name__ == "__main__":
    mode = sys.argv[1]
    t0 = time.time()
    out = {}
    if mode in ("scan", "wide", "grid"):
        g = {"scan": np.round(np.linspace(0.600, 0.620, 201), 7),
             "wide": np.round(np.arange(0.40, 1.0001, 0.01), 4), "grid": GRID}[mode]
        out["grid"] = g
        # The Lamb-shifted redfield diverged at N=32 with the bath on S^y; it is tried
        # again on the figure grid now that the bath is on S^y/sqrt(N).
        kinds = (("redfield", "redfield0", "ule") if mode == "grid"
                 else ("secular", "redfield0", "ule"))
        for kind in kinds:
            tk = time.time()
            res = run(g, [(N0, w, kind) for w in g])
            out[kind + "_time"] = time.time() - tk      # wall time on the Pool's 10 workers
            if kind == "secular":
                out[kind] = np.array(res)
            else:
                out[kind] = np.array([x[0] for x in res])
                out[kind + "_mineig"] = np.array([x[1] for x in res])
                out[kind + "_periods"] = np.array([x[2] for x in res])
            v = out[kind]
            print(f"{kind:9s} range {v.min():.4f}-{v.max():.4f}  extrema {n_ext(v)}  "
                  f"max|step| {np.abs(np.diff(v)).max():.2e}  ({time.time()-t0:.0f}s)", flush=True)
            if kind != "secular":
                print(f"          min eig {out[kind+'_mineig'].min():.2e}  "
                      f"periods {out[kind+'_periods'].max()}", flush=True)
    elif mode == "zoom":                  # the largest non-secular blips, at 1e-6
        for c0 in (0.6048, 0.6146):
            g = np.round(np.linspace(c0 - 2e-4, c0 + 2e-4, 401), 8)
            out[f"grid{c0}"] = g
            for kind in ("secular", "ule"):
                res = run(g, [(N0, w, kind) for w in g])
                v = np.array(res if kind == "secular" else [x[0] for x in res])
                out[f"{kind}{c0}"] = v
                print(f"{c0} {kind:8s} range {v.min():.5f}-{v.max():.5f} extrema {n_ext(v)}  "
                      f"({time.time()-t0:.0f}s)", flush=True)
    elif mode == "nscale":
        g = np.round(np.linspace(0.600, 0.620, 2001), 7)
        out["grid"] = g
        for Nn in (8, 16, 32, 64):
            v = np.array(run(g, [(Nn, w, "secular") for w in g]))
            out[f"N{Nn}"] = v
            print(f"N={Nn:3d} range {v.min():.4f}-{v.max():.4f}  extrema/unit "
                  f"{n_ext(v)/0.02:.0f}  ({time.time()-t0:.0f}s)", flush=True)
    np.savez(os.path.join(HERE, "data", f"secart_{mode}.npz"), **out)
