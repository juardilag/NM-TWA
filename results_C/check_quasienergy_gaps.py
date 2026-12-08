"""Usage: python check_quasienergy_gaps.py DS (0.0, 0.5 or 1.0). Near-degenerate Floquet quasienergies vs decay rates, LMG N=64, D=0.3, the delta_scan grid."""
import os, sys, glob, numpy as np
sys.path.insert(0, os.path.expanduser('~/keldax/NM-TWA-paper/results_C'))
DS = float(sys.argv[1]); os.environ['DS'] = str(DS)
import delta_scan as ds, axis_x, check_secular_artefact as cs
from scipy.sparse.csgraph import connected_components
D = os.path.expanduser('~/keldax/NM-TWA-paper/results_C/data/delta_scan')
Ws = sorted(float(f.split('_W')[1][:-4]) for f in glob.glob(f'{D}/margin_N64_S{DS:.2f}_D0.30_W*.npy'))
out = []
for w in Ws:
    cs.KMAX, cs.NT, cs.NSUB = axis_x._floquet_res(w)
    cs.KMAX = min(cs.KMAX, 60); cs.NT = max(128, 2 ** int(np.ceil(np.log2(4 * cs.KMAX))))
    j, eps, ks, X, Z = cs.floquet(ds.case_at(64, 0.3, w))
    om = eps[None, :] - eps[:, None] + ks[:, None, None] * w
    R = np.einsum('kab,kab->ab', cs.C(om), np.abs(X) ** 2)   # rate between a and b (one direction)
    best = None
    for Wm in (R, R.T):
        M = Wm.copy(); np.fill_diagonal(M, 0)
        n, lab = connected_components(M + M.T > 1e-14 * M.max())
        p = np.zeros(eps.size)
        for c in range(n):
            s = lab == c
            G = M[np.ix_(s, s)]; G = G - np.diag(G.sum(0))
            v, V = np.linalg.eig(G); q = np.abs(np.real(V[:, np.argmin(abs(v))])); p[s] = q / q.sum() / n
        op = np.sqrt(np.real(p @ np.diag(Z[ks == 0][0]))) / j
        best = (op, p, M) if best is None or True else best
        if Wm is R: opR = (op, p, M)
        else: opT = (op, p, M)
    lin = np.load(f'{D}/lindblad_N64_S{DS:.2f}_D0.30_W{w:.3f}.npy')[0]
    op, p, M = min((opR, opT), key=lambda t: abs(t[0] - lin))
    gam = M.sum(0)                        # total out-rate of each state
    pop = p > 1e-3
    Gtyp = np.median(gam[pop])
    d = (eps[:, None] - eps[None, :] + w / 2) % w - w / 2
    same = np.einsum('kab->ab', np.abs(X) ** 2) > 0  # connected (same sector)
    _, lab = connected_components(M + M.T > 1e-14 * M.max()); same = lab[:, None] == lab[None, :]
    mask = pop[:, None] & pop[None, :] & same & ~np.eye(eps.size, dtype=bool)
    ratio = np.min(np.abs(d[mask])) / Gtyp if mask.any() else np.inf
    mg = np.load(f'{D}/margin_N64_S{DS:.2f}_D0.30_W{w:.3f}.npy')[1]
    out.append((w, ratio, Gtyp, pop.sum(), mg, op, lin))
    print(f'{w:.3f} gap/G={ratio:.3g} G={Gtyp:.2e} npop={pop.sum()} grow={mg:+.2e} op={op:.3f} lin={lin:.3f}', flush=True)
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'qegap', f'qegap_S{DS:.2f}.npy'), np.array(out))
