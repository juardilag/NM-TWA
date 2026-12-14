r"""NM-TWA, HEOM, Redfield and Lindblad for the driven LMG of Sec. III C (production script).

Field 2 (Delta_s + D cos Omega t) S^x, with the static field Delta_s from the
environment variable DS (the paper: 0, 0.5, 1.0) and the drive amplitude D (the paper:
Delta_d = 0.3). Bath: Ohmic on S^x/sqrt(N), gamma = 0.026 (fixed by matching
pi J(omega_0) at Delta = 0.5), omega_c = 5, T = 0.4. Every method starts in the spin
coherent state along the ordered direction at Delta = 0.5 (`lmg.fixed_point(J, 0.5)`),
which gives both parity sectors equal weight. Observable sqrt<(2S^z/N)^2>: NM-TWA and
HEOM average it over the last fifth of a run of T_CRIT = 3200 (rounded up to whole
drive periods, `axis_x._periods`); the master equations give their periodic state.

    DS=1.0 python delta_scan.py twa N D W [W ...]   # NM-TWA, 4000 trajectories (GPU)
    DS=1.0 python delta_scan.py twad N D W [W ...]  # same, dTWA sampling of N spins 1/2
    DS=1.0 python delta_scan.py heom N D W [W ...]  # HEOM, 4 exponentials, depth 3 (GPU)
    DS=1.0 python delta_scan.py cpu N D W [W ...]   # Redfield + one-period multipliers
                                                    # ("margin") + Lindblad (CPU pool)
NM-TWA and HEOM points are cached in data/delta_scan/crit_T<T_CRIT>/, the master
equations in data/delta_scan/, as <arm>_N<N>_S<DS>_D<D>_W<Omega>.npy; an existing
file is skipped. The job scripts ccr_*.sbatch set OUT and T_CRIT explicitly (the
run-length check uses T_CRIT = 6400 in crit_T6400/, the depth check L = 4 in
crit_L4/). The other arms (redfield/ule/table, twacl, the default DS = 0 grid
DELTAS x OMEGAS) are from the exploration described in README.md and are not used
in the paper.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np

import lmg
import exact

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "delta_scan")
DELTAS = (0.5, 0.75, 1.0, 1.25, 1.5)
OMEGAS = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)

# Static field Delta_s (DS): the field is 2 (DS + D cos Omega t); runs are T_CRIT long
# (critical slowing down) and cached with an _S tag. The start: R = exp(i pi S^x) is
# conserved, and a start along x (the static fixed point at U) would sit in one sector
# of R, which the exact solution keeps and NM-TWA cannot; the ordered state at
# Delta = 0.5 weights both sectors 1/2.
DS = float(os.environ.get("DS", "0"))
T_CRIT = 3200.0

# Start every arm in the same state: the fixed point at Delta = 0.5, whatever Delta.
_fp = lmg.fixed_point
lmg.fixed_point = exact.fixed_point = lambda J, D: _fp(J, 0.5)


def case_at(N, D, w, base=None):
    """The LMG case at Omega = w, then Delta (the drive amplitude) and Delta_s set past
    the Delta < J check of `lmg.Case`."""
    c = (base or lmg.Case(N=N, Delta=0.5, T=0.4, omega_c=5.0, axis="x")).at(Omega=float(w))
    object.__setattr__(c, "Delta", float(D))
    object.__setattr__(c, "Delta_s", DS)
    return c


def _periods(w):
    import axis_x
    if "DS" in os.environ:
        axis_x.T_MAX = T_CRIT
    return axis_x._periods(w)


def _floquet_safe(job):
    """(arm, N, D, w): a Floquet basis that does not converge (critical drive) is
    saved as NaN."""
    arm, *args = job
    try:
        globals()[arm](tuple(args))
    except Exception as e:   # noqa: BLE001
        np.save(_path(arm.strip('_'), *args), np.full(3, np.nan))
        print(f"{arm} {args}: {type(e).__name__}", flush=True)


def _path(arm, N, D, w, timed=False):
    """Cache file; timed=True (NM-TWA, HEOM) puts it in crit_T<T_CRIT>/ unless OUT
    already names such a folder (the job scripts set it)."""
    s = f"_S{DS:.2f}" if "DS" in os.environ else ""
    out = OUT
    if timed and not os.path.basename(OUT).startswith("crit_"):
        out = os.path.join(OUT, f"crit_T{T_CRIT:.0f}")
    os.makedirs(out, exist_ok=True)
    return os.path.join(out, f"{arm}_N{N}{s}_D{D:.2f}_W{w:.3f}.npy")


def _redfield(args):
    N, D, w = args
    p = _path("redfield", N, D, w)
    if os.path.exists(p):
        return
    import axis_x
    import check_secular_artefact as cs
    cs.KMAX, cs.NT, cs.NSUB = axis_x._floquet_res(w)
    v, mineig, periods = cs.steady(case_at(N, D, w), "redfield")
    np.save(p, np.array([v, mineig, periods], float))
    print(f"redfield N={N} D={D} W={w}: {v:.4f} mineig {mineig:+.1e} ({periods} periods)", flush=True)


def _ule(args):
    """Universal Lindblad equation (Nathan-Rudner; check_secular_artefact.steady 'ule',
    no Lamb shift): Lindblad form without a secular step. Saves [value, min eig, periods]."""
    N, D, w = args
    p = _path("ule", N, D, w)
    if os.path.exists(p):
        return
    import axis_x
    import check_secular_artefact as cs
    cs.KMAX, cs.NT, cs.NSUB = axis_x._floquet_res(w)
    v, mineig, periods = cs.steady(case_at(N, D, w), "ule", max_periods=8000)
    np.save(p, np.array([v, mineig, periods], float))
    print(f"ule N={N} D={D} W={w}: {v:.4f} mineig {mineig:+.1e} ({periods} periods)", flush=True)


def margin(args):
    """Floquet multipliers of the Redfield equation: its one-period map on all d^2
    basis matrices (same generator and RK4 as check_secular_artefact.steady).
    Saves [max |mu| over the non-stationary modes, its rate ln|mu|/T_d]; a rate
    above zero is the divergence, a rate near zero the edge of it."""
    N, D, w = args
    p = _path("margin", N, D, w)
    if os.path.exists(p):
        return
    import axis_x
    import check_secular_artefact as cs
    cs.KMAX, cs.NT, cs.NSUB = axis_x._floquet_res(w)
    j, eps, ks, X, Z = cs.floquet(case_at(N, D, w))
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
    mu = np.linalg.eigvals(r.reshape(d * d, d * d).T)
    # parity splits the space in two sectors, each with its own conserved trace:
    # two multipliers are exactly 1 and are not modes of relaxation
    mu = mu[np.abs(mu - 1) > 1e-8]
    mu = mu[np.argsort(-np.abs(mu))]
    out = np.array([np.abs(mu[0]), np.log(np.abs(mu[0])) / Td])
    np.save(p, out)
    print(f"margin N={N} D={D} W={w}: max|mu| {out[0]:.4f}, rate {out[1]:+.4f}", flush=True)


def _lindblad(args):
    """Secular Floquet-Lindblad; bath spectrum taken from the Delta = 0.5 case,
    since omega_0 = sqrt(1 - Delta^2) is undefined for Delta > 1."""
    N, D, w = args
    p = _path("lindblad", N, D, w)
    if os.path.exists(p):
        return
    import axis_x
    from make_final import GAMMA
    o, b = exact._bath_spectrum, lmg.Case(N=N, Delta=0.5, T=0.4, omega_c=5.0)
    exact._bath_spectrum = lambda c, g: o(b, g)
    k, nT, _ = axis_x._floquet_res(w)
    v = float(exact.floquet_lindblad(case_at(N, D, w), GAMMA, kmax=k, nT=nT, sectors=True)[2][2])
    np.save(p, np.array([v], float))
    print(f"lindblad N={N} D={D} W={w}: {v:.4f}", flush=True)


def twa(N, D, ws, n_traj=4000, classical=False, discrete=False):
    """classical=True: bath noise 2T/omega, no zero-point part (lmg.Case.classical);
    the initial Wigner spread of the spin is kept. Cached as twacl.
    discrete=True: the collective spin sampled as the sum of N dTWA spin-1/2
    (binomial transverse components, same first and second moments). Cached as twad."""
    os.environ.setdefault("LMG_WMAX", "150")
    import axis_x
    import run as R
    base = R.structured(R.base_case(N=N, axis="x"), 5.0)
    if discrete:
        import jax.numpy as jnp
        import twax

        def _init(key, case, n_traj):
            n0 = jnp.asarray(lmg.fixed_point(case.J, case.Delta), dtype=lmg.REAL)
            return twax.spin_discrete(key, n_traj, jnp.tile(n0, (case.N, 1))).sum(1, keepdims=True)
        R.initial_state = _init
    arm = "twacl" if classical else "twad" if discrete else "twa"
    for w in ws:
        p = _path(arm, N, D, w, timed=True)
        if os.path.exists(p):
            continue
        t_max, t_late = _periods(w)
        c = case_at(N, D, w, base)
        object.__setattr__(c, "classical", classical)
        o = R.twa_run(c, kind="bath", n_traj=n_traj, t_max=t_max,
                      save_every=5, batch=int(os.environ.get("TWA_BATCH", 32)))
        t, zz = np.asarray(o["t"]), np.asarray(o["szz"])
        late = t > t[-1] - t_late
        np.save(p, np.array([np.sqrt(zz[late].mean()), n_traj], float))
        print(f"{arm} N={N} D={D} W={w}: {np.sqrt(zz[late].mean()):.4f}", flush=True)


def heom(N, D, ws, n_terms=4, L=3, dt=0.01):
    import axis_x
    import heom_flank as hf
    from twax import heom as H
    (c, ct, nu), err = hf.bath_terms(lmg.Case(N=N, Delta=0.5, T=0.4, omega_c=5.0), n_terms)
    case = case_at(N, D, 1.0)
    _, Jx, _, Jz = exact._ops(case)
    Jx, Jz = Jx.full(), Jz.full()
    psi = exact.initial(case).full().ravel()
    rho0 = np.outer(psi, psi.conj())
    obs = (2.0 * Jz / N) @ (2.0 * Jz / N)
    for w in ws:
        p = _path("heom", N, D, w, timed=True)
        if os.path.exists(p):
            continue
        t_max, t_late = _periods(w)
        snap = max(1, int(round(min(1.0, 2 * np.pi / w / 40) / dt)))
        nsteps = int(round(t_max / dt)); nsteps -= nsteps % snap
        solve = H.make_solver(A=Jx / np.sqrt(N), sp=Jx, H0=-(2.0 / N) * Jz @ Jz, K=len(nu), L=L,
                              dt=dt, nsteps=nsteps, snap=snap, obs=obs)
        th = 0.5 * dt * np.arange(2 * nsteps + 1)
        rec = np.asarray(solve(np.array([2.0 * (DS + D * np.cos(w * th))]), c[None], ct[None],
                               nu[None], rho0)).real[0]
        t = np.arange(rec.size) * snap * dt
        v = float(np.sqrt(rec[t > t[-1] - t_late].mean()))
        np.save(p, np.array([v, err], float))
        print(f"heom N={N} D={D} W={w}: {v:.4f} (fit err {err:.1e})", flush=True)


def table(N):
    print(f"N={N}   Omega  " + "  ".join(f"D={D:<26}" for D in DELTAS))
    print("              " + "  ".join(f"{'Red  mineig  TWA   HEOM':<28}" for _ in DELTAS))
    for w in OMEGAS:
        row = []
        for D in DELTAS:
            g = lambda a: np.load(_path(a, N, D, w)) if os.path.exists(_path(a, N, D, w)) else None
            r, t, h = g("redfield"), g("twa"), g("heom")
            row.append(("  --  " if r is None else f"{r[0]:.3f} {r[1]:+.0e}") + " "
                       + ("  -- " if t is None else f"{t[0]:.3f}") + " "
                       + ("  -- " if h is None else f"{h[0]:.3f}"))
        print(f"      {w:5.2f}  " + "  ".join(f"{x:<28}" for x in row))


if __name__ == "__main__":
    arm, N = sys.argv[1], int(sys.argv[2])
    if arm == "redfield":
        from multiprocessing import Pool
        jobs = [(N, D, w) for D in DELTAS for w in OMEGAS]
        with Pool(int(os.environ.get("NPROC", "6"))) as pool:
            pool.map(_redfield, jobs, chunksize=1)
    elif arm in ("cpu", "margin", "ule", "lindblad"):   # cpu N D W...: Redfield + margin + Lindblad
        from multiprocessing import Pool
        D, ws = float(sys.argv[3]), [float(x) for x in sys.argv[4:]]
        fns = {"margin": ("margin",), "ule": ("_ule",), "lindblad": ("_lindblad",)}.get(arm, ("_redfield", "margin", "_lindblad"))
        with Pool(int(os.environ.get("NPROC", "6"))) as pool:
            for f in fns:
                pool.map(_floquet_safe, [(f, N, D, w) for w in ws], chunksize=1)
    elif arm in ("twa", "twacl", "twad", "heom"):
        D, ws = float(sys.argv[3]), [float(x) for x in sys.argv[4:]]
        if arm == "heom":
            heom(N, D, ws)
        else:
            twa(N, D, ws, classical=arm == "twacl", discrete=arm == "twad")
    else:
        table(N)
