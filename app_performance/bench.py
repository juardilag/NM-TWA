r"""COST AGAINST SYSTEM SIZE, on the Dicke model, on one device.

The Perspectives figure. The claim is NOT "it is fast" -- a wall-clock number
ages with the hardware and invites an argument about whose GPU. The claim is
about what GROWS:

    collective TWA   the state is ONE spin of length N/2, three floats per
                     trajectory, so N survives only as the radius of the sphere.
                     Cost should be FLAT in N, and the bath's history buffer is
                     ``(batch, mem_window)`` at every N, so the memory is flat too.
    per-site TWA     the SAME Dicke model integrated as N spin-1/2 sites. Same
                     answer -- `validate.check_collective_reduction` scores the
                     two at 0.8 sigma -- so the two arms differ in COST ALONE,
                     which is what makes the pair a benchmark instead of two
                     unrelated curves. Cost should be linear in N.
    exact            the density matrix on (N+1) collective spin states times
                     ``ncut`` Fock states. Cost grows as a power of N and the
                     MEMORY as its square, which is the wall.

WHAT THIS BENCHMARK MAY NOT CLAIM, stated here because it is the obvious
overreach. The Dicke model in its symmetric sector is POLYNOMIAL for an exact
method, not exponential: the honest contrast here is a steep polynomial against
a flat line, and the exponential wall belongs to models without a collective
spin, which this paper does not treat. What the Dicke benchmark does carry that
no scaling argument can is this: the exact arm exists only for the MARKOVIAN
problem. There is no exact counterpart for the memory bath at any N, which is
the reason the method exists.

FAIRNESS, since a timing comparison is easy to rig.

  * The NORMAL phase, g = 1.0 against g_c = sqrt 2. It is the conservative
    choice: there the photon number is O(1) and ``ncut`` barely grows with N, so
    the exact arm scales as gently as it ever will. In the superradiant phase the
    photon number is proportional to N, ``ncut`` grows with it and the exact
    dimension goes as N^2 -- a benchmark run there would flatter us.
  * Same t_max, same dt, same observable, same reported times for every arm.
  * The TWA arms carry a STATISTICAL error the exact arm does not, so the
    trajectory count is fixed and its resulting error is reported next to the
    times. A cost comparison at unstated accuracy is not a comparison.
  * Warm-up discarded (the first call compiles), median of `REPEATS`.
  * ONE job, back to back, no slurm array: a timing is comparable only to another
    timing on the same device under the same clocks and driver.

Run:
    python bench.py --arm twa        # GPU pass  (or JAX_PLATFORMS=cpu for CPU)
    python bench.py --arm exact      # qutip pass
    python bench.py --figure         # render from cache
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import jax
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# One data directory per job when the repeat campaign runs (BENCH_DATA), so that jobs on
# different nodes never overwrite one another's fixed-name files.
DATA = os.environ.get("BENCH_DATA") or os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)
FIGURES = os.path.join(HERE, "figure")

from rabi import Rabi
from run import sigma_of_t

# Dicke in the NORMAL phase: w = Delta = kappa = 1, g_c = sqrt(2). See the
# docstring on why not superradiant.
PARAMS = dict(w=1.0, Delta=1.0, g=1.0, kappa=1.0)
T_MAX, DT, N_SAVES = float(os.environ.get("BENCH_TMAX", 20.0)), 0.01, 200
OBS = "sz"
# Trajectories: the accuracy the cost buys. Reported with the times.
N_TRAJ = int(os.environ.get("BENCH_NTRAJ", 20_000))
BATCH = int(os.environ.get("BENCH_BATCH", N_TRAJ))
# The twa arm in CALLS separate calls of N_TRAJ/CALLS: keldax batches the integration but
# draws all initial states at once, 19.7 GB for 1e5 trajectories of 8192 separate spins.
CALLS = int(os.environ.get("BENCH_CALLS", 1))
REPEATS = 3

# The collective arm is flat in N, so it is run far past where the others stop:
# the point of the top rungs is that nothing happens to the cost.
SIZES_COLLECTIVE = (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
# Per-site: linear in N and in memory, so it stops where the batch stops fitting.
SIZES_PERSITE = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
# Exact: the density matrix is (dim x dim) with dim = (N+1) * ncut.
SIZES_EXACT = (1, 2, 4, 6, 8, 12, 16, 20, 24)
# Extension runs: other ladders, written to bench_<arm><BENCH_SUFFIX>.npz.
_env_sizes = lambda k, d: tuple(int(x) for x in os.environ[k].split(",")) if os.environ.get(k) else d
SIZES_PERSITE = _env_sizes("BENCH_SIZES_PERSITE", SIZES_PERSITE)
SIZES_EXACT = _env_sizes("BENCH_SIZES_EXACT", SIZES_EXACT)
SUFFIX = os.environ.get("BENCH_SUFFIX", "")
NCUT = (16, 24, 36, 52)
# Exact arm on the GPU through qutip-jax (BENCH_EXACT_GPU=1), for a like-for-like device.
EXACT_GPU = bool(os.environ.get("BENCH_EXACT_GPU"))


# Overridable so the CPU control, which is three orders of magnitude slower than
# the GPU sweep, can be run with fewer repeats inside a queue limit.
REPEATS = int(os.environ.get("BENCH_REPEATS", REPEATS))


def _timed(fn, repeats: int = REPEATS):
    """Median wall time, warm-up discarded. Returns (median, min, max)."""
    fn()                                    # compile / page in
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(min(ts)), float(max(ts))


def _device() -> dict:
    d = jax.devices()[0]
    cpu = ""
    try:
        with open("/proc/cpuinfo") as fh:
            cpu = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"platform": d.platform, "device": str(d.device_kind),
            "jax": jax.__version__, "host": platform.platform(),
            "node": platform.node(), "cpu_model": cpu}


def twa_pass(collective: bool):
    """One TWA arm across its size ladder, on whatever device jax is using."""
    sizes = SIZES_COLLECTIVE if collective else SIZES_PERSITE
    tag = ("collective" if collective else "persite") + \
          ("_gpu" if jax.devices()[0].platform == "gpu" else "_cpu")
    out = {"N": [], "t_med": [], "t_lo": [], "t_hi": [], "sem": []}
    for N in sizes:
        model = Rabi(N=N, **PARAMS)
        got = {}

        def once():
            rs = [sigma_of_t(
                model, jax.random.fold_in(jax.random.key(11), c), obs=OBS, t_max=T_MAX,
                dt=DT, n_traj=N_TRAJ // CALLS, n_saves=N_SAVES, batch_size=min(BATCH, N_TRAJ // CALLS),
                collective=collective) for c in range(CALLS)]
            # equal parts: the error of the mean of CALLS means is their rms over sqrt(CALLS)
            got["r"] = rs[0] if CALLS == 1 else {"sem": np.sqrt(np.mean(
                [np.asarray(r["sem"]) ** 2 for r in rs], axis=0) / CALLS)}
        try:
            med, lo, hi = _timed(once)
            # inside the try: jax raises an out-of-memory error only when the result is read
            sem = float(np.mean(np.asarray(got["r"]["sem"])))
        except Exception as exc:                      # out of memory is a RESULT
            print(f"  {tag} N={N}: stopped -- {type(exc).__name__}", flush=True)
            break
        out["N"].append(N); out["t_med"].append(med)
        out["t_lo"].append(lo); out["t_hi"].append(hi); out["sem"].append(sem)
        print(f"  {tag} N={N:5d}: {med:8.3f} s  [{lo:.3f}, {hi:.3f}]  "
              f"mean sem {sem:.5f}", flush=True)
    payload = {k: np.array(v) for k, v in out.items()}
    payload["meta"] = np.array(json.dumps(_device()))
    np.savez(os.path.join(DATA, f"bench_{tag}{SUFFIX}.npz"), **payload)
    print(f"  -> data/bench_{tag}{SUFFIX}.npz")


def exact_pass():
    """The density-matrix arm: wall time, Hilbert dimension and its memory."""
    import exact
    times = np.linspace(0.0, T_MAX, N_SAVES + 1)
    out = {"N": [], "t_med": [], "t_lo": [], "t_hi": [], "dim": [], "bytes": []}
    for N in SIZES_EXACT:
        def once():
            exact.sigma_of_t(N, PARAMS["w"], PARAMS["Delta"], PARAMS["g"],
                             PARAMS["kappa"], times, obs=OBS, ncut=ncut, gpu=EXACT_GPU)
        try:                                   # out of memory is a RESULT, as in window_pass
            ncut, _, gap = exact.converged_ncut(
                N, PARAMS["w"], PARAMS["Delta"], PARAMS["g"], PARAMS["kappa"],
                times, OBS, NCUT, tol=1e-4, gpu=EXACT_GPU)
            med, lo, hi = _timed(once, repeats=max(1, REPEATS - 1))
        except Exception as exc:
            print(f"  exact N={N}: stopped -- {type(exc).__name__}", flush=True)
            break
        dim = (N + 1) * ncut
        # The wall is the DENSITY MATRIX, dim x dim complex128.
        nbytes = dim * dim * 16
        out["N"].append(N); out["t_med"].append(med)
        out["t_lo"].append(lo); out["t_hi"].append(hi)
        out["dim"].append(dim); out["bytes"].append(nbytes)
        print(f"  exact N={N:3d}: {med:8.3f} s   ncut {ncut:3d}  dim {dim:5d}  "
              f"rho {nbytes / 2**20:8.1f} MiB  (converged {gap:.1e})", flush=True)
        # Saved after every size: a preemption or an out-of-memory at the next one
        # must not lose the sizes already timed.
        payload = {k: np.array(v) for k, v in out.items()}
        payload["meta"] = np.array(json.dumps({"qutip": True, "gpu": EXACT_GPU, **_device()}))
        np.savez(os.path.join(DATA, f"bench_exact{SUFFIX}.npz"), **payload)
    print(f"  -> data/bench_exact{SUFFIX}.npz")


# ---------------------------------------------------------------------------
# (1) WHAT THE MEMORY COSTS. One device, N and trajectories fixed, the history
# window swept. The convolution is O(mem_window) per step per trajectory, so the
# expectation is a straight line whose intercept is everything else -- drift,
# sampling, noise -- and whose slope is the price of being non-Markovian. The
# Markovian arm is the same solver with `markovian=True`, i.e. no history buffer
# at all, and it is the zero of that line rather than a different code path.
#
# N = 64 collective: past the small-N end where the device is idle, and cheap.
WINDOW_N = 64
# Kernel truncations in units of 1/kappa. The physics default is 12/kappa
# (`run.sigma_of_t`), so the sweep brackets it by a decade on each side. In steps
# at dt = 0.01 this is 25 ... 2400.
# The first two rungs are one and five steps: they are not a physical kernel,
# they are the INTERCEPT -- the same code path with the convolution switched off
# in all but name, which is what makes the slope attributable to the memory.
# `run.sigma_of_t` clips the window at the number of steps, so the sweep stops
# at t_max * kappa = 20 rather than reporting the same clipped run twice.
WINDOW_TIMES = (0.01, 0.05, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0,
                20.0)
# The convolution costs batch x window multiply-adds per step, so whether it is
# visible at all depends on how full the device is. A local smoke test at 2000
# trajectories found the time FLAT from 1 to 800 steps of window -- the kernel
# was latency bound and the memory was free. This second sweep is what says
# where that stops: the longest window against the shortest, at several batch
# sizes. If the ratio stays at one the honest report is "free at these sizes",
# which is a result and not a failure to measure.
WINDOW_BATCHES = (2_500, 5_000, 10_000, 20_000)


def _peak_bytes():
    """Peak device memory, or 0 where the platform does not report it."""
    try:
        return int(jax.local_devices()[0].memory_stats()["peak_bytes_in_use"])
    except Exception:
        return 0


def window_pass():
    """Wall time against the length of the history buffer, plus the Markovian arm."""
    global WINDOW_TIMES, WINDOW_BATCHES
    if os.environ.get("BENCH_WINDOWS"):          # a shorter ladder for the CPU
        WINDOW_TIMES = tuple(float(x) for x in
                             os.environ["BENCH_WINDOWS"].split(","))
    if os.environ.get("BENCH_NOBATCH"):          # skip the occupancy sub-sweep
        WINDOW_BATCHES = ()
    model = Rabi(N=WINDOW_N, **PARAMS)
    # Tagged by device: a sweep is a slope on ONE card, and two cards writing to
    # one file would splice two slopes together.
    plat = "gpu" if jax.devices()[0].platform == "gpu" else "cpu"
    tag = f"{plat}_{os.environ['BENCH_TAG']}" if os.environ.get("BENCH_TAG") \
        else plat
    out = {"mem_time": [], "window": [], "t_med": [], "t_lo": [], "t_hi": [],
           "peak_bytes": []}

    def _run(**kw):
        got = {}

        def once():
            got["r"] = sigma_of_t(
                model, jax.random.key(11), obs=OBS, t_max=T_MAX, dt=DT,
                n_traj=N_TRAJ, n_saves=N_SAVES, batch_size=BATCH,
                collective=True, **kw)
        med, lo, hi = _timed(once)
        return med, lo, hi

    # The Markovian REFERENCE, not the intercept: this arm keeps the cavity and
    # damps it with a Lindblad channel, so it is what a Markovian TWA of the same
    # physics costs -- a different state vector, not the same one minus a buffer.
    # The intercept of the sweep is the one-step rung below.
    med, lo, hi = _run(engine="explicit")
    markov = dict(t_med=med, t_lo=lo, t_hi=hi, peak_bytes=_peak_bytes())
    print(f"  markovian reference (cavity kept): {med:8.3f} s  "
          f"[{lo:.3f}, {hi:.3f}]", flush=True)

    for mt in WINDOW_TIMES:
        try:
            med, lo, hi = _run(engine="eliminated", mem_time=mt)
        except Exception as exc:                      # out of memory is a RESULT
            print(f"  window {mt}/kappa: stopped -- {type(exc).__name__}",
                  flush=True)
            break
        window = min(int(mt / DT), int(T_MAX / DT))
        peak = _peak_bytes()
        out["mem_time"].append(mt); out["window"].append(window)
        out["t_med"].append(med); out["t_lo"].append(lo); out["t_hi"].append(hi)
        out["peak_bytes"].append(peak)
        print(f"  window {window:5d} steps ({mt:5.2f}/kappa): {med:8.3f} s  "
              f"[{lo:.3f}, {hi:.3f}]  peak {peak / 2**20:7.1f} MiB", flush=True)

    # Does the window cost anything at this occupancy? Longest against shortest,
    # at several batch sizes.
    ratio = {"batch": [], "t_short": [], "t_long": [], "peak_short": [],
             "peak_long": []}
    for batch in WINDOW_BATCHES:
        if batch > N_TRAJ:
            continue
        try:
            got = {}
            for key, mt in (("t_short", DT), ("t_long", WINDOW_TIMES[-1])):
                def once(mt=mt, batch=batch):
                    sigma_of_t(model, jax.random.key(11), obs=OBS, t_max=T_MAX,
                               dt=DT, n_traj=N_TRAJ, n_saves=N_SAVES,
                               batch_size=batch, collective=True,
                               engine="eliminated", mem_time=mt)
                got[key] = _timed(once)[0]
                got["peak_" + key.split("_")[1]] = _peak_bytes()
        except Exception as exc:
            print(f"  batch {batch}: stopped -- {type(exc).__name__}", flush=True)
            break
        ratio["batch"].append(batch)
        ratio["t_short"].append(got["t_short"]); ratio["t_long"].append(got["t_long"])
        ratio["peak_short"].append(got["peak_short"])
        ratio["peak_long"].append(got["peak_long"])
        print(f"  batch {batch:6d}: short {got['t_short']:7.3f} s  "
              f"long {got['t_long']:7.3f} s  ratio "
              f"{got['t_long'] / got['t_short']:5.2f}", flush=True)

    payload = {k: np.array(v) for k, v in out.items()}
    payload.update({f"ratio_{k}": np.array(v) for k, v in ratio.items()})
    payload["markov"] = np.array(json.dumps(markov))
    payload["meta"] = np.array(json.dumps({"N": WINDOW_N, "n_traj": N_TRAJ,
                                           "dt": DT, "t_max": T_MAX,
                                           **_device()}))
    np.savez(os.path.join(DATA, f"bench_window_{tag}.npz"), **payload)
    print(f"  -> data/bench_window_{tag}.npz")


# ---------------------------------------------------------------------------
# (2) THE SAME WORKLOAD ON DIFFERENT HARDWARE. One number per device, so the
# comparison is portability and throughput and not a scaling claim. Everything
# is fixed: size, trajectories, steps, window, observable, dtype.
DEVICE_N = 64
DEVICE_MEM_TIME = float(os.environ.get("BENCH_MEMTIME", 12.0))   # >= t_max: full history


def device_pass(tag: str | None = None):
    """One fixed workload on whatever device jax is using."""
    model = Rabi(N=DEVICE_N, **PARAMS)
    got = {}

    def once():
        got["r"] = sigma_of_t(
            model, jax.random.key(11), obs=OBS, t_max=T_MAX, dt=DT,
            n_traj=N_TRAJ, n_saves=N_SAVES, batch_size=BATCH, collective=True,
            engine="eliminated", mem_time=DEVICE_MEM_TIME)
    med, lo, hi = _timed(once)
    steps = int(T_MAX / DT)
    payload = dict(t_med=med, t_lo=lo, t_hi=hi, peak_bytes=_peak_bytes(),
                   traj_steps_per_s=N_TRAJ * steps / med,
                   n_traj=N_TRAJ, N=DEVICE_N, steps=steps,
                   mem_time=DEVICE_MEM_TIME, batch=BATCH, t_max=T_MAX, **_device())
    tag = tag or os.environ.get("BENCH_TAG") or \
        payload["device"].replace(" ", "_").replace("/", "_")
    with open(os.path.join(DATA, f"bench_device_{tag}.json"), "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"  {tag}: {med:8.3f} s  [{lo:.3f}, {hi:.3f}]  "
          f"{payload['traj_steps_per_s']:.3e} traj-steps/s  "
          f"peak {payload['peak_bytes'] / 2**20:7.1f} MiB", flush=True)
    print(f"  -> data/bench_device_{tag}.json")


# ---------------------------------------------------------------------------
# (3) SCALING ACROSS DEVICES. Trajectories are independent, so the parallel unit
# is a process with one GPU and there is no collective communication anywhere:
# the sbatch launches `SCALE_G` copies of this arm, one per device, and the wall
# time of the slowest is the number. Two modes, because they answer different
# questions:
#
#   weak    each device carries `N_TRAJ` trajectories. Efficiency below one is
#           contention -- host memory, PCIe, the queue -- and nothing else.
#   strong  the same total `N_TRAJ` split over the devices. Efficiency falls
#           when the per-device share stops amortising the fixed costs
#           (compilation, kernel quadrature, noise synthesis), and where it
#           falls is the useful answer: how many devices one production point
#           can spend.
def scaling_pass():
    mode = os.environ.get("SCALE_MODE", "weak")
    g = int(os.environ.get("SCALE_G", "1"))
    rank = int(os.environ.get("SCALE_RANK", "0"))
    n_traj = N_TRAJ if mode == "weak" else max(1, N_TRAJ // g)
    model = Rabi(N=DEVICE_N, **PARAMS)
    got = {}

    def once():
        got["r"] = sigma_of_t(
            model, jax.random.fold_in(jax.random.key(11), rank), obs=OBS,
            t_max=T_MAX, dt=DT, n_traj=n_traj, n_saves=N_SAVES,
            batch_size=min(BATCH, n_traj), collective=True,
            engine="eliminated", mem_time=DEVICE_MEM_TIME)
    med, lo, hi = _timed(once)
    payload = dict(mode=mode, g=g, rank=rank, n_traj=n_traj, t_med=med,
                   t_lo=lo, t_hi=hi, peak_bytes=_peak_bytes(), **_device())
    # Tagged by device: a fallback run on a different card must not be mixed
    # into the same efficiency curve as the primary one.
    dev = os.environ.get("SCALE_TAG", "gpu")
    name = f"bench_scale_{dev}_{mode}_G{g}_r{rank}.json"
    with open(os.path.join(DATA, name), "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"  {mode} G={g} rank={rank}: {n_traj} traj, {med:8.3f} s", flush=True)
    print(f"  -> data/{name}")


def report():
    """Scaling EXPONENTS, which is what survives a change of hardware."""
    for tag in ("collective_gpu", "persite_gpu", "collective_cpu",
                "persite_cpu", "exact"):
        path = os.path.join(DATA, f"bench_{tag}.npz")
        if not os.path.exists(path):
            continue
        d = np.load(path, allow_pickle=True)
        N, t = d["N"].astype(float), d["t_med"]
        if len(N) < 3:
            continue
        # Fit over the TOP HALF of the ladder: the small-N end of every arm is
        # dominated by fixed overhead and a fit through it reports the overhead's
        # slope, not the method's.
        k = len(N) // 2
        p = np.polyfit(np.log(N[k:]), np.log(t[k:]), 1)[0]
        print(f"  {tag:16s} {len(N):2d} rungs, N = {int(N[0])}-{int(N[-1])}, "
              f"t = {t[0]:.2f}-{t[-1]:.2f} s, top-half slope d(log t)/d(log N) "
              f"= {p:+.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("twa", "exact", "window", "device",
                                      "scaling"))
    ap.add_argument("--tag", help="device label for --arm device")
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    if args.arm == "twa":
        print(f"[bench twa] {json.dumps(_device())}", flush=True)
        if not os.environ.get("BENCH_PERSITE_ONLY"):
            twa_pass(collective=True)
        twa_pass(collective=False)
    elif args.arm == "exact":
        print("[bench exact]", flush=True)
        exact_pass()
    elif args.arm == "window":
        print(f"[bench window] {json.dumps(_device())}", flush=True)
        window_pass()
        return
    elif args.arm == "device":
        print(f"[bench device] {json.dumps(_device())}", flush=True)
        device_pass(args.tag)
        return
    elif args.arm == "scaling":
        scaling_pass()
        return
    report()


if __name__ == "__main__":
    main()
