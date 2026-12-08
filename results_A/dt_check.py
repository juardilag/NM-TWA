"""Time-step check of Fig. 2 (App. D): each curve again at dt/2 = 0.005, same key and settings.

    PYTHONPATH=.:.. python dt_check.py --point I     # I = 0..5, order of figure_2.curves()
    PYTHONPATH=.:.. python dt_check.py --report      # max|d sigma| per curve
Writes data/dtcheck_<name>.npy as (t, sigma, sem). Like Fig. 2, the memory
integral runs over the whole history.
"""
import argparse

import jax
import numpy as np

import figure_2 as f2
from rabi_run import sigma_of_t


def point(i):
    panel, g, name = f2.curves()[i]
    key = jax.random.fold_in(jax.random.key(2027), i)
    got = sigma_of_t(f2.model_of(panel, g), key, obs=panel["obs"],
                     t_max=panel["t_max"], dt=f2.DT / 2, n_traj=f2.N_TRAJ,
                     n_saves=f2.N_SAVES, batch_size=f2.BATCH // 2, star=panel["star"],
                     identity=panel.get("identity", False))
    f2._store(f"dtcheck_{name}", np.stack([np.asarray(got["t"]), np.asarray(got["sigma"]),
                                           np.asarray(got["sem"])]))


def report():
    """Largest change of <sigma^x> when dt is halved, and that change in combined
    standard errors (t > 0 only: at t = 0 both arms are exact and have zero error)."""
    for _, _, name in f2.curves():
        a, b = f2._load(f"twax_{name}"), f2._load(f"dtcheck_{name}")
        if b is None:
            print(f"{name}: missing"); continue
        d = np.abs(a[1] - np.interp(a[0], b[0], b[1]))
        err = np.hypot(a[2], np.interp(a[0], b[0], b[2]))
        k = a[0] > 0
        print(f"{name}: max|d sigma| {d.max():.4f}  = {np.max(d[k] / err[k]):.2f} "
              "combined standard errors")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", type=int)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else point(a.point)
