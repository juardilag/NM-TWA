"""Eigenvector of the growing Redfield multiplier (Sec. III C, app:lmg): where does
it live in the Floquet basis (populations, coherences within or across parity sectors) and
what are the folded Bohr frequencies of its coherences compared with the decay rates?

    DS=1.0 python growmode.py N W
"""
import sys

import numpy as np
import qutip as qt

import axis_x
import check_secular_artefact as cs
import delta_scan as dsc
import exact

N, w = int(sys.argv[1]), float(sys.argv[2])
cs.KMAX, cs.NT, cs.NSUB = axis_x._floquet_res(w)
case = dsc.case_at(N, 0.3, w)
j, eps, ks, X, Z = cs.floquet(case)
d, Td = eps.size, 2 * np.pi / w
om = eps[None, :] - eps[:, None] + ks[:, None, None] * w
G = (0.5 * cs.C(om) + 1j * cs.S(om)) * X
tt = np.arange(2 * cs.NSUB) * Td / (2 * cs.NSUB)
e = np.exp(-1j * np.outer(tt, ks * w))
Gt, At = np.einsum("tk,kab->tab", e, G), np.einsum("tk,kab->tab", e, X)
E = eps[:, None] - eps[None, :]


def rhs(i, r):
    K = Gt[i] @ r - r @ Gt[i].conj().T
    return -1j * E * r - (At[i] @ K - K @ At[i])


r = np.eye(d * d, dtype=complex).reshape(d * d, d, d)
h = Td / cs.NSUB
for n in range(cs.NSUB):
    i = 2 * n
    k1 = rhs(i, r); k2 = rhs(i + 1, r + 0.5 * h * k1)
    k3 = rhs(i + 1, r + 0.5 * h * k2); k4 = rhs((i + 2) % (2 * cs.NSUB), r + h * k3)
    r = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
mu, V = np.linalg.eig(r.reshape(d * d, d * d).T)
k = np.argmax(np.abs(mu) * (np.abs(mu - 1) > 1e-8))
v = V[:, k].reshape(d, d)
wv = np.abs(v) ** 2 / (np.abs(v) ** 2).sum()
_, Jx, _, _ = exact._ops(case)
fb = qt.FloquetBasis(exact.hamiltonian(case), Td)
U0 = fb.mode(0.0, data=True).to_array()
P = (-1j * np.pi * Jx).expm().full()
par = np.real(np.einsum("ia,ij,ja->a", U0.conj(), P, U0))
same = np.sign(par)[:, None] == np.sign(par)[None, :]
bohr = np.mod(E + w / 2, w) - w / 2
off = ~np.eye(d, dtype=bool)
rates = -np.log(np.abs(mu[np.abs(mu - 1) > 1e-8])) / Td
print(f"N={N} DS={dsc.DS} W={w}: growth rate {np.log(abs(mu[k])) / Td:+.3e}U, "
      f"median decay rate {np.median(rates[rates > 0]):.3e}U")
print(f"  weight: populations {np.trace(wv):.3f}, coherences in one parity sector "
      f"{wv[same & off].sum():.3f}, across sectors {wv[~same].sum():.3f}")
for t in np.argsort(-wv.ravel())[:6]:
    a, b = divmod(t, d)
    print(f"  rho_{a},{b}: weight {wv.ravel()[t]:.3f}, folded Bohr frequency {bohr[a, b]:+.4f}U, "
          f"same parity {same[a, b]}")
# growth within the parity-diagonal blocks, which carry <(sigma^z)^2>: eigenvectors whose weight
# lies (> 0.99) in coherences/populations of one sector
blk = np.array([(np.abs(V[:, q].reshape(d, d)) ** 2 * same).sum() / (np.abs(V[:, q]) ** 2).sum()
                for q in range(d * d)])
sel = (blk > 0.99) & (np.abs(mu - 1) > 1e-8)
print(f"  fastest growth within the parity-diagonal blocks: {np.log(np.abs(mu[sel])).max() / Td:+.3e}U")
t2 = np.argsort(-wv.ravel())[:2]
f2 = [bohr[divmod(t, d)] for t in t2]
print(f"  two leading coherences differ in frequency by {abs(f2[0] - f2[1]):.3f}U "
      f"= {abs(f2[0] - f2[1]) / np.median(rates[rates > 0]):.1f} median decay rates")
