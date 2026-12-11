r"""Batch checks of the star-product correction, App. D 2 (app:checks).

The ensemble part of the correction couples the trajectories of a batch, so the standard
error computed as if they were independent is not the true one. For the one-atom curves of
Figs. 2(b) and 6 this script runs independent batches and reports

* the scatter of the batch means over the standard error drawn in the figures
  (rms over the run, with a bootstrap error over the batches), and
* the difference between the means at batch sizes 1000, 4000, 16000 and the 8000 of the
  figures, in units of the combined scatter-based standard error.

    PYTHONPATH=.:.. python batch_check.py            # simulate (one GPU), writes data/batch_check.npz
    PYTHONPATH=.:.. python batch_check.py --report   # print from the saved data
"""
import argparse
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "batch_check.npz")
GS = (0.6, 1.2, 1.8)
BATCHES = {1000: 128, 4000: 64, 8000: 64, 16000: 32}     # batch size: independent batches


def compute():
    import jax
    from rabi import Rabi
    from run import sigma_of_t
    assert jax.devices()[0].platform == "gpu"
    done = dict(np.load(OUT)) if os.path.exists(OUT) else {}
    for i, g in enumerate(GS):
        for b, n in BATCHES.items():
            tag = f"g{g}_b{b}"
            if f"{tag}_mean" in done:
                continue
            key = jax.random.fold_in(jax.random.fold_in(jax.random.key(1611), i), b)
            runs = [sigma_of_t(Rabi(N=1, w=1.0, Delta=0.4, g=g, kappa=1.0),
                               jax.random.fold_in(key, k), n_traj=b, batch_size=b,
                               star=True, identity=True) for k in range(n)]
            done[f"{tag}_mean"] = np.array([r["sigma"] for r in runs])
            done[f"{tag}_sem"] = np.array([r["sem"] for r in runs])
            np.savez_compressed(OUT, **done)
            print(tag, "done", flush=True)


def report():
    d = np.load(OUT)
    rng = np.random.default_rng(0)

    def ratio(m, s):
        return np.sqrt(m.var(axis=0, ddof=1)[1:].mean() / (s ** 2).mean(axis=0)[1:].mean())
    print("== app:checks: batch coupling of the ensemble part, one atom (data/batch_check.npz)")
    for g in GS:
        ref = d[f"g{g}_b8000_mean"]
        for b, n in BATCHES.items():
            m, s = d[f"g{g}_b{b}_mean"], d[f"g{g}_b{b}_sem"]
            boot = [ratio(m[k], s[k]) for k in rng.integers(0, len(m), (400, len(m)))]
            line = (f"g={g} batch {b:5d} x{n:3d}: scatter / drawn standard error "
                    f"{ratio(m, s):.3f} +- {np.std(boot):.3f}")
            if b != 8000:
                se = np.sqrt(m.var(0, ddof=1) / len(m) + ref.var(0, ddof=1) / len(ref))[1:]
                z = (m.mean(0) - ref.mean(0))[1:] / se
                line += (f"; against 8000: rms {np.sqrt((z**2).mean()):.2f}, max {np.abs(z).max():.2f} "
                         f"combined SE, max |diff| {np.abs(m.mean(0) - ref.mean(0)).max():.4f}")
            print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    if not ap.parse_args().report:
        compute()
    report()
