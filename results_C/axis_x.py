r"""Run-length and Floquet-resolution rules shared by the production scripts.

Used for the paper (through `delta_scan.py`, `growmode.py`, `approx_check.py`):
`_periods(w)`, which makes the run length and the late window whole drive
periods (run length >= `T_MAX`, which `delta_scan.py` sets to its `T_CRIT`, late
window the last fifth), and `_floquet_res(w)`, the number of harmonics (>= 25),
Fourier samples per period and RK4 steps per period of the Floquet master
equations, scaled with 1/Omega. The `*_point`, `full_*` and `collect*` functions and
the command line are from an earlier version of Sec. III C (drive without static
field, N = 32); their data are not shipped.
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "axis_x")

from make_final import GAMMA, GRID, LATE, N, N_TRAJ, OMEGA_C, T_MAX  # noqa: E402

FULL = np.round(np.concatenate([[0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07], GRID,
                                [3.6, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0]]), 3)
FULL_CACHE = os.path.join(HERE, "data", "fig5_full")


def _periods(w):
    """Run length and late window, both whole drive periods: >= T_MAX, >= 5 periods."""
    Td = 2 * np.pi / w
    n = int(np.ceil(max(T_MAX, 5 * Td) / Td))
    return n * Td, max(1, int(round(LATE * n))) * Td


def _floquet_res(w):
    """Sidebands, Fourier samples and RK4 steps per period, converged at 0.01-10
    (KMAX 400 -> 600 and NSUB 4096 -> 16384 move Redfield at 0.01 by < 1e-4)."""
    k = max(25, int(np.ceil(8 / w)))
    return k, max(128, 2 ** int(np.ceil(np.log2(4 * k)))), \
        max(1024, 2 ** int(np.ceil(np.log2(2 * np.pi / w / 0.15))))


def full_closed(w):
    import qutip as qt
    import exact
    import lmg
    c = lmg.Case(N=N, Delta=0.5, T=0.4, omega_c=OMEGA_C, Omega=float(w))
    j, Jx, Jy, Jz = exact._ops(c)
    t_max, t_late = _periods(w)
    times = np.linspace(0.0, t_max, int(t_max / min(0.05, 2 * np.pi / w / 40)) + 1)
    res = qt.sesolve(exact.hamiltonian(c), exact.initial(c), times, e_ops=[Jz * Jz],
                     options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 5_000_000})
    zz = np.asarray(res.expect[0]).real
    return float(np.sqrt(zz[times > t_max - t_late].mean()) / j)


def full_lindblad(w):
    import exact
    import lmg
    k, nT, _ = _floquet_res(w)
    c = lmg.Case(N=N, Delta=0.5, T=0.4, omega_c=OMEGA_C, Omega=float(w), axis="x")
    return float(exact.floquet_lindblad(c, GAMMA, kmax=k, nT=nT)[2][2])


def full_redfield(w):
    os.environ["LMG_AXIS"] = "x"
    import check_secular_artefact as cs
    cs.KMAX, cs.NT, cs.NSUB = _floquet_res(w)
    v, mineig, periods = cs.point((N, float(w), "redfield"))
    return np.array([v, mineig, periods], float)


def full_twa(w, dt=None):
    os.environ.setdefault("LMG_WMAX", "150")
    import run as R
    t_max, t_late = _periods(w)
    case = R.structured(R.base_case(N=N, axis="x"), OMEGA_C).at(Omega=float(w))
    kw = {} if dt is None else {"dt": dt}
    o = R.twa_run(case, kind="bath", n_traj=N_TRAJ, t_max=t_max, save_every=5,
                  batch=max(200, int(10_000 * 200.0 / t_max)) // (1 if dt is None else 2), **kw)
    t = np.asarray(o["t"])
    return float(np.sqrt(o["szz"][t > t[-1] - t_late].mean()))


def full_twa_dt(w):
    """dt/2 control at the fast end, where the step resolves fewest points per period."""
    return full_twa(w, dt=0.01)


def _path(arm, w):
    if arm.startswith("full_"):
        os.makedirs(FULL_CACHE, exist_ok=True)
        return os.path.join(FULL_CACHE, f"{arm[5:]}_{w:.3f}.npy")
    os.makedirs(CACHE, exist_ok=True)
    return os.path.join(CACHE, f"{arm}_{w:.3f}.npy")


def closed_point(w):
    import qutip as qt
    import exact
    import lmg
    c = lmg.Case(N=N, Delta=0.5, T=0.4, omega_c=OMEGA_C, Omega=float(w))
    j, Jx, Jy, Jz = exact._ops(c)
    times = np.linspace(0.0, T_MAX, 8001)
    res = qt.sesolve(exact.hamiltonian(c), exact.initial(c), times, e_ops=[Jz * Jz],
                     options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 500_000})
    zz = np.asarray(res.expect[0]).real
    k = max(1, int(LATE * len(times)))
    return float(np.sqrt(zz[-k:].mean()) / j)


def lindblad_point(w):
    import exact
    import lmg
    c = lmg.Case(N=N, Delta=0.5, T=0.4, omega_c=OMEGA_C, Omega=float(w), axis="x")
    return float(exact.floquet_lindblad(c, GAMMA, kmax=25)[2][2])


def redfield_point(w):
    os.environ["LMG_AXIS"] = "x"
    import check_secular_artefact as cs
    v, mineig, periods = cs.point((N, float(w), "redfield"))
    return np.array([v, mineig, periods], float)


def _twa(w, axis):
    os.environ.setdefault("LMG_WMAX", "150")   # pi/dt = 157 at dt = 0.02; J(150U) ~ e^-30
    import make_final as F
    import run as R
    mem = R.structured(R.base_case(N=N, axis=axis), OMEGA_C)
    return F.twa(mem.at(Omega=float(w)))


def twa_point(w):
    return _twa(w, "x")


def twa_y_point(w):
    """Control: the paper's S^y arm rerun with the current code and the omega_max cap."""
    return _twa(w, "y")


ARMS = {"closed": closed_point, "lindblad": lindblad_point,
        "redfield": redfield_point, "twa": twa_point, "twa_y": twa_y_point,
        "full_closed": full_closed, "full_lindblad": full_lindblad,
        "full_redfield": full_redfield, "full_twa": full_twa, "full_twa_dt": full_twa_dt}


def _one(args):
    arm, w = args
    p = _path(arm, w)
    if os.path.exists(p):
        return
    t0 = time.time()
    v = ARMS[arm](w)
    np.save(p, np.asarray(v))
    print(f"{arm} Omega={w:.3f} -> {np.ravel(v)[0]:.4f} ({time.time()-t0:.0f}s)", flush=True)


def main():
    arm = sys.argv[1]
    grid = (FULL if arm.startswith("full_") else GRID) if len(sys.argv) < 3 \
        else np.array([float(x) for x in sys.argv[2].split(",")])
    if arm == "collect_full":
        out = {"grid": FULL}
        for a in ("closed", "lindblad", "redfield", "twa", "twa_dt"):
            v = np.array([np.ravel(np.load(_path("full_" + a, w))) if os.path.exists(_path("full_" + a, w))
                          else np.full(3 if a == "redfield" else 1, np.nan) for w in FULL])
            out[a] = v[:, 0]
            if a == "redfield":
                out["redfield_mineig"], out["redfield_periods"] = v[:, 1], v[:, 2]
            print(f"{a}: {np.isfinite(out[a]).sum()}/{len(FULL)} points")
        np.savez(os.path.join(HERE, "data", "fig5_full.npz"), **out)
        return
    if arm == "collect":
        out = {"grid": GRID}
        for a in ARMS:
            vals = [np.load(_path(a, w)) if os.path.exists(_path(a, w)) else np.full(3 if a == "redfield" else 1, np.nan)
                    for w in GRID]
            v = np.array([np.ravel(x) for x in vals])
            out[a] = v[:, 0]
            if a == "redfield":
                out["redfield_mineig"], out["redfield_periods"] = v[:, 1], v[:, 2]
            print(f"{a}: {np.isfinite(out[a]).sum()}/{len(GRID)} points")
        np.savez(os.path.join(HERE, "data", "axis_x.npz"), **out)
        return
    if "twa" in arm:
        import jax
        print("jax devices:", jax.devices(), flush=True)
    if "SLICE" in os.environ:                  # "i/n": every n-th point from i, one cluster task each
        i, n = (int(x) for x in os.environ["SLICE"].split("/"))
        grid = grid[i::n]
    jobs = [(arm, float(w)) for w in grid]
    if arm in ("redfield", "closed", "full_redfield", "full_closed", "full_lindblad") and len(jobs) > 1:
        from multiprocessing import Pool
        with Pool(int(os.environ.get("NPROC", "10"))) as pool:
            pool.map(_one, jobs, chunksize=1)
    else:
        for j in jobs:
            _one(j)


if __name__ == "__main__":
    main()
