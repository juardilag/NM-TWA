"""Wall time of NM-TWA against N for N separate spins, each coupled to its OWN bath.

Tests the claim of App. D 2, the introduction and the abstract that the cost is linear in
the number of spins for individual baths. Same model parameters, time step, run length and
memory cutoff as Fig. 7(b); every spin has the kernel and noise of the N = 1 cavity, with
an independent noise and its own memory integral. The common-bath arm (one memory integral
and one noise for all spins, Fig. 7(b)) is timed next to it with the same batches.

The batch is fixed (IND_BATCH) so that the largest N fits in device memory; both arms use it.
    PYTHONPATH=.:.. python bench_individual.py      # IND_* variables below
Check: with individual baths the spins are independent, so <sigma^z> must agree with N = 1.
"""
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

import twax
from bench import DT, N_SAVES, PARAMS, T_MAX, _device
from rabi import Rabi, _omega_max, eliminated_bath, eliminated_drift, initial_state, observables

SIZES = [int(n) for n in os.environ.get("IND_SIZES", "1,2,4,8,16,32,64,128,256,512,1024").split(",")]
N_TRAJ = int(os.environ.get("IND_NTRAJ", 10_000))
BATCH = int(os.environ.get("IND_BATCH", 1_000))
REPEATS = int(os.environ.get("IND_REPEATS", 3))
OUT = os.environ.get("BENCH_DATA", "data_individual")
PROJECT = twax.renormalize("spin")


def individual_bath():
    """The bath of one atom (N = 1), coupled to every spin separately."""
    b = eliminated_bath(Rabi(N=1, **PARAMS))
    return twax.Bath(twax.bath.spin("x", "spin", collective=False), T=0.0, rwa=False,
                     kernel=b.kernel, noise_spectrum=b.noise_spectrum,
                     omega_max=b.omega_max, n_omega=b.n_omega)


def arm(N, individual):
    model = Rabi(N=N, **PARAMS)
    bath = individual_bath() if individual else eliminated_bath(model)
    drift, obs = eliminated_drift(model), observables(model)
    n_steps = int(round(T_MAX / DT))

    def once(seed):
        key = jax.random.key(seed)
        z0 = initial_state(jax.random.fold_in(key, 0), model, N_TRAJ, cavity=False,
                           sampler="continuous")
        r = twax.solve(drift, z0, DT, n_steps, save_every=n_steps // N_SAVES, baths=bath,
                       key=jax.random.fold_in(key, 1), batch_size=BATCH, project=PROJECT,
                       observables=obs, mem_float32=False,
                       mem_window=min(int(12.0 / model.kappa / DT), n_steps))
        return np.asarray(r.expect["sz"]), np.asarray(r.sem["sz"])

    once(0)                                             # compile
    times = []
    for s in range(1, REPEATS + 1):
        t0 = time.perf_counter()
        sz, sem = once(s)
        times.append(time.perf_counter() - t0)
    return times, sz, sem


os.makedirs(OUT, exist_ok=True)
out = dict(meta=dict(_device(), n_traj=N_TRAJ, batch=BATCH, dt=DT, t_max=T_MAX), rows=[])
ref = {}
for individual in (True, False):
    for N in SIZES:
        name = "individual" if individual else "common"
        try:
            t, sz, sem = arm(N, individual)
        except Exception as exc:                        # out of memory is a result
            print(f"{name} N={N}: stopped -- {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            break
        row = dict(arm=name, N=N, seconds=t)
        if individual:
            ref.setdefault("sz", (sz, sem))
            d = np.abs(sz - ref["sz"][0]) / np.maximum(np.hypot(sem, ref["sz"][1]), 1e-12)
            row["max_dev_from_N1"] = float(np.max(np.abs(sz - ref["sz"][0])))
            row["rms_sigma_from_N1"] = float(np.sqrt(np.mean(d[1:] ** 2)))
        out["rows"].append(row)
        print({k: (np.round(v, 4).tolist() if not isinstance(v, str) else v) for k, v in row.items()}, flush=True)
        with open(os.path.join(OUT, "bench_individual.json"), "w") as fh:
            json.dump(out, fh, indent=1)
