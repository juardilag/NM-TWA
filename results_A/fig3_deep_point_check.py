r"""Re-run the Fig. 3 thermal marker (T = 2 omega_z, N = 1e8, delta = 1e-3) with one
setting changed at a time, to find why it sits 3 sem below its line.

Same PRNG key as `figure_3.compute_point` for that point, so variants that keep
n_steps (mem_time, n_omega) see the identical noise record and differ from the
production value (178.8 +- 12.5) by the setting alone.

    python fig3_deep_point_check.py --variant I     (I = 0..3, --list)
"""
import argparse
import time

import jax

import figure_3 as f3
from dicke_run import photon_number

KW = dict(kappa=0.5, gamma=0.1, T=2.0)
I = 7                                   # SAMPLED_DELTAS[7] = 1e-3
DELTA = f3.SAMPLED_DELTAS[I]

VARIANTS = (                            # (tag, photon_number overrides)
    ("mem1000", dict(mem_time=1000.0)),
    ("mem3000_nw3e5", dict(mem_time=3000.0, n_omega=300_000)),
    ("tmax30", dict(t_max=30.0 / DELTA)),
    ("nw3e5", dict(n_omega=300_000)),   # control for the n_omega change in mem3000
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for i, (tag, kw) in enumerate(VARIANTS):
            print(i, tag, kw)
        raise SystemExit
    tag, over = VARIANTS[a.variant]
    name = f"deepcheck_both_T2_N1e+08_d07_{tag}"
    if f3._load(name) is not None:
        raise SystemExit(f"{name}: cached {f3._load(name)}")
    key = jax.random.split(jax.random.key(17), len(f3.SAMPLED_DELTAS))[I]
    kw = dict(n_traj=f3.N_TRAJ, batch_size=f3.BATCH, n_omega=100_000) | over
    t0 = time.time()
    got = photon_number(f3.model(KW, DELTA, 1e8), key, **kw)
    f3._store(name, [got["n"], got["sem"]])
    print(f"{name}: {got['n']:.3f} +- {got['sem']:.3f}  ({got['n_steps']} steps, "
          f"{time.time() - t0:.0f}s)", flush=True)
