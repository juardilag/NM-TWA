"""Which approximation of the Redfield equation breaks in the driven LMG (Sec. III C, app:lmg; Fig. 5 bath, eps = 0.3U)?
Markov: bath correlation time vs slowest relaxation time; C(w) change across a linewidth.
Secular: typical relaxation rate vs folded quasienergy spacing.
Born: growth rate of the Redfield one-period map at coupling x lam (lam = 1, 1/2, 1/4).
Sideband weight: fraction of |X^(k)_ab|^2 at |eps_a - eps_b + k Omega| < T.
Run from results_C: DS=<Delta_s> python approx_check.py N W [lam ...]
                    python approx_check.py bath      # bath correlation time only
N=32 results (2026-11-27): tau_B 0.3/U (|C| < 1% of C(0) after 1.4/U); relaxation
times 90-6000/U; growth ~ linear in lam at Delta_s=U; weaker coupling creates growth at
Delta_s=0.5U, Omega=1.5U; rate/spacing largest at Delta_s=0 (stable).
"""
import os, sys
import numpy as np
import delta_scan as dsc
import axis_x
import check_secular_artefact as cs

if sys.argv[1] == "bath":
    import lmg, exact
    from make_final import GAMMA
    C = exact._bath_spectrum(lmg.Case(N=32, Delta=0.5, T=0.4, omega_c=5.0), GAMMA)
    ws = np.linspace(-60, 60, 240001)
    t = np.linspace(0, 20, 2001)
    a = np.abs([np.sum(C(ws) * np.exp(-1j * ws * x)) * (ws[1] - ws[0]) / (2 * np.pi) for x in t])
    print(f"tau_B = {np.trapezoid(t * a, t) / np.trapezoid(a, t):.2f}/U, "
          f"|C| < 1% of C(0) after {t[np.argmax(a < 1e-2 * a[0])]:.2f}/U")
    sys.exit()
N, w = int(sys.argv[1]), float(sys.argv[2])
lams = [float(x) for x in sys.argv[3:]] or [1.0]
cs.KMAX, cs.NT, cs.NSUB = axis_x._floquet_res(w)
case = dsc.case_at(N, 0.3, w)
j, eps, ks, X, Z = cs.floquet(case)
d, Td = eps.size, 2 * np.pi / w
om = eps[None, :] - eps[:, None] + ks[:, None, None] * w
wt = np.abs(X) ** 2
low = wt[np.abs(om) < case.T].sum() / wt.sum()
tt = np.arange(2 * cs.NSUB) * Td / (2 * cs.NSUB)
e = np.exp(-1j * np.outer(tt, ks * w))
At = np.einsum("tk,kab->tab", e, X)
E = eps[:, None] - eps[None, :]


def map_eigs(lam):
    G = lam * (0.5 * cs.C(om) + 1j * cs.S(om)) * X
    Gt = np.einsum("tk,kab->tab", e, G)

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
    mu = np.linalg.eigvals(r.reshape(d * d, d * d).T)
    mu = mu[np.abs(mu - 1) > 1e-8]
    return np.log(np.abs(mu)) / Td      # rates: > 0 grows


for lam in lams:
    rate = map_eigs(lam)
    grow = rate.max()
    dec = -rate[rate < -1e-9]
    slow, typ = dec.min(), np.median(dec)
    spacing = w / (d / 2)               # folded spacing within one parity sector
    print(f"DS={dsc.DS} N={N} W={w} lam={lam}: growth {grow:+.2e}  slowest decay {slow:.2e} "
          f"(tau_R {1/slow:.0f})  median rate {typ:.2e}  rate/spacing {typ/spacing:.2f}  "
          f"low-freq weight {low:.3f}", flush=True)
