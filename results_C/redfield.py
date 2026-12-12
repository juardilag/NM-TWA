"""Floquet Redfield equation of the driven LMG (Sec. III C, Fig. 5), one parity sector at a time.

    DS=1.0 python redfield.py N W [W ...]

drho/dt = -i[H(t), rho] - [A, Lambda(t) rho - rho Lambda(t)^dag], A = S^x/sqrt(N), in the Floquet
frame, with every pair of harmonics and the Lamb shift: Lambda^(k)_ab = [C/2 + iS](w) X^(k)_ab,
w = eps_b - eps_a + k Omega. The one-period map is built block by block (even-even, odd-odd, even-odd),
because H and A conserve the parity exp(-i pi S^x).
Saves in data/delta_scan/:
  redfield_*.npy  [order parameter of the periodic state, its smallest eigenvalue, nan,
                   order parameter over the last fifth of a run as long as the HEOM one (T = 3200/U)]
  margin_*.npy    [largest |multiplier| besides the periodic states, its growth rate]
Checked against a brute-force time integral of Lambda (4e-4) and against HEOM at weaker coupling;
see also redfield_check/.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
from scipy.linalg import schur
from scipy.signal import hilbert

import exact
import lmg
from make_final import GAMMA, OMEGA_C

HERE = os.path.dirname(os.path.abspath(__file__))
D1, T_RUN, LATE = 0.3, 3200.0, 5
DS = float(os.environ.get("DS", "1.0"))
C = exact._bath_spectrum(lmg.Case(N=32, Delta=0.5, T=0.4, omega_c=OMEGA_C), GAMMA)
_W = np.linspace(-400, 400, 800001)
_S = np.imag(hilbert(C(_W))) / 2           # (1/2 pi) P int C(w')/(w - w') dw'
_LAM = GAMMA / (np.pi * np.sqrt(3) * np.exp(-np.sqrt(3) / OMEGA_C)) * OMEGA_C
assert abs(np.interp(0.0, _W, _S) + _LAM) < 0.02 * _LAM      # S(0) = -int J/w


def sector(P, Jx, z, N, Om, M):
    """Quasienergies, modes at M times, and A, (2 S^z/N)^2 in one parity sector."""
    z, x = P.T @ z @ P, P.T @ Jx @ P
    H0, Td, d = -(2 / N) * z - 2 * DS * x, 2 * np.pi / Om, len(x)
    sub = max(1, int(np.ceil(Td / M / 0.01)))
    dt, U, Us = Td / M / sub, np.eye(d, dtype=complex), []
    for q in range(M):
        Us.append(U)
        t = (q * sub + np.arange(sub) + 0.5) * dt
        e, V = np.linalg.eigh(H0 - 2 * D1 * np.cos(Om * t)[:, None, None] * x)
        for s in range(sub):
            U = (V[s] * np.exp(-1j * e[s] * dt)) @ (V[s].T @ U)
    Tm, V = schur(U, output="complex")
    eps = -np.angle(np.diag(Tm)) / Td
    u = np.array(Us) @ V * np.exp(1j * eps * np.arange(M)[:, None] * Td / M)[:, None, :]
    return eps, u, x / np.sqrt(N), 4 * z / N**2


def redfield(N, Om):
    j, Jx, _, Jz = exact._ops(lmg.Case(N=N))
    Jx, z, Td = Jx.full().real, (Jz * Jz).full().real, 2 * np.pi / Om
    k = N // 2
    i = np.arange(k)
    Pe, Po = np.zeros((N + 1, k + 1)), np.zeros((N + 1, k))
    Pe[i, i] = Pe[N - i, i] = Po[i, i] = 2**-0.5
    Pe[k, k], Po[N - i, i] = 1, -2**-0.5
    M = max(256, int(2 ** np.ceil(np.log2(32 / Om))))
    ks, n2 = np.fft.fftfreq(M, 1 / M).astype(int), 2 * M

    def times(Y):                                  # harmonics -> 2M half-step times
        Z = np.zeros((n2,) + Y.shape[1:], complex)
        Z[ks] = Y
        return np.fft.fft(Z, axis=0)

    S = []
    for P in (Pe, Po):
        eps, u, A, O = sector(P, Jx, z, N, Om, M)
        X, Ok = (np.fft.ifft(np.einsum("tia,ij,tjb->tab", u.conj(), B, u, optimize=True), axis=0) for B in (A, O))
        w = eps[None, None, :] - eps[None, :, None] + ks[:, None, None] * Om
        S.append((eps, times((C(w) / 2 + 1j * np.interp(w, _W, _S)) * X), times(X), times(Ok), P @ u[0]))
    psi = exact.initial(lmg.Case(N=N, Delta=0.5)).full().ravel()
    nper = int(np.ceil(max(T_RUN, 5 * Td) / Td))
    nl = max(1, int(round(nper / LATE)))
    val = run = 0.0
    mineig, rates = np.inf, []
    for a, b in ((0, 0), (1, 1), (0, 1)):
        (ea, La, Aa, Oa, Ua), (eb, Lb, Ab, _, _) = S[a], S[b]
        da, db, E, Lb, h = len(ea), len(eb), ea[:, None] - eb[None, :], Lb.conj().transpose(0, 2, 1), Td / M

        def f(i, r):
            K = La[i] @ r - r @ Lb[i]
            return -1j * E * r - (Aa[i] @ K - K @ Ab[i])

        r, acc = np.eye(da * db, dtype=complex).reshape(da * db, da, db), np.zeros(da * db, complex)
        for s in range(M):
            i = 2 * s
            if a == b:
                acc += np.einsum("nij,ji->n", r, Oa[i], optimize=True) / M
            k1 = f(i, r); k2 = f(i + 1, r + h / 2 * k1)
            k3 = f(i + 1, r + h / 2 * k2); k4 = f((i + 2) % n2, r + h * k3)
            r = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        m = r.reshape(da * db, -1).T
        mu, V = np.linalg.eig(m)
        if a == b:
            q = np.argmin(abs(mu - 1))             # the periodic state of this sector
            v = V[:, q] / np.trace(V[:, q].reshape(da, db))
            c = Ua.conj().T @ psi
            weight = float(np.vdot(c, c).real)
            val += weight * (acc @ v).real
            R = v.reshape(da, db)
            mineig = min(mineig, weight * np.linalg.eigvalsh((R + R.conj().T) / 2)[0])
            mu = np.delete(mu, q)
            x = np.linalg.matrix_power(m, nper - nl) @ np.outer(c, c.conj()).ravel()
            for _ in range(nl):
                run += (acc @ x).real / nl
                x = m @ x
        rates.append(np.log(abs(mu).max()) / Td)
    return np.sqrt(val), mineig, np.sqrt(run), max(rates)


if __name__ == "__main__":
    N = int(sys.argv[1])
    for Om in map(float, sys.argv[2:]):
        tag = f"N{N}_S{DS:.2f}_D{D1:.2f}_W{Om:.3f}.npy"
        out = os.path.join(HERE, "data", "delta_scan")
        if os.path.exists(os.path.join(out, "redfield_" + tag)):
            continue
        v, me, vr, rate = redfield(N, Om)
        np.save(os.path.join(out, "margin_" + tag), np.array([np.exp(rate * 2 * np.pi / Om), rate]))
        np.save(os.path.join(out, "redfield_" + tag), np.array([v, me, np.nan, vr]))
        print(f"W={Om}: periodic {v:.4f} run {vr:.4f} mineig {me:+.1e} rate {rate:+.1e}", flush=True)
