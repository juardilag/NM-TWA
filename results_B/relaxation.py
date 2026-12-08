r"""Relaxation of the order parameter <a_x>(t), normal and superradiant phase.

Same cells as the cavity-bath a_x series of Fig. 4 (T = 0.3, N = 128, alpha = 0.1,
s = 1/2, w_c = 1, g = 0.4 / 2.0, dt = 0.01, memory 60), but only the unkicked
reference run, carried much further than the FDR runs need.

Relaxation time (the criterion of run.py's waiting-time comments): the last time
at which |<a_x>(t) - a_inf| exceeds 5 % of its largest value. a_inf = 0 in the
normal phase (Z2 symmetry); in the superradiant phase a_inf is the mean of the
last third of the trace (t > 20000), where it has stopped moving.

Run:   flock /tmp/claude-1000/gpu.lock python relaxation.py --phase superradiant
       python relaxation.py --report          (reads data/relax_*.npz)
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import jax
import numpy as np

import keldax
import dicke_fdr as m
from dicke_fdr import Case

HERE = os.path.dirname(os.path.abspath(__file__))
G = {"normal": 0.4, "superradiant": 2.0}
DT, MEM, SAVE = 0.01, 60.0, 1.0


def run(phase, t_end, n_traj, batch, seed, mem=MEM, classical=False, noiseless=False, dt=DT):
    case = Case(where="cavity", probe="cavity", N=128, g=G[phase], T=0.3,
                alpha=0.1, s=0.5, omega_c=1.0, classical=classical,
                noiseless=noiseless)
    every = int(round(SAVE / dt))
    n_steps = int(round(t_end / dt / every)) * every
    f = m.drift(case, dt, t_kick=10 * t_end)          # kick never fires
    kw = dict(dt=dt, n_steps=n_steps, baths=case.bath(mem),
              mem_window=int(round(mem / dt)), save_every=every,
              observables={"A": m.observable(case)},
              project=keldax.renormalize("spin"),
              mem_float32=False)   # double-precision memory history, as the data were made
    per = []
    t0 = time.time()
    for b in range(int(np.ceil(n_traj / batch))):
        sk, nk = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), b))
        r = keldax.solve(f, m.initial_state(sk, case, batch), args=0.0, key=nk, **kw)
        per.append(np.asarray(r.expect["A"]))
        print(f"  {phase} batch {b + 1}  {time.time() - t0:.0f}s", flush=True)
    per = np.array(per)
    tag = f"relax_{phase}" if mem == MEM else f"relaxmem{mem:g}_{phase}"   # memory-cutoff check: own prefix
    if noiseless:
        tag = f"relaxnn{mem:g}_{phase}" + (f"_dt{dt:g}" if dt != DT else "")   # no bath noise
    elif classical:
        tag = f"relaxcl{mem:g}_{phase}"                                     # classical noise 2T/w
    np.savez(os.path.join(HERE, "data", f"{tag}_s{seed}.npz"),
             times=np.asarray(r.times), A_batches=per, batch=batch, T=0.3,
             g=case.g, N=case.N, dt=dt, mem_time=mem)


def relaxation_time(phase):
    fs = sorted(glob.glob(os.path.join(HERE, "data", f"relax_{phase}_s*.npz")))
    if not fs:
        return None
    t = np.load(fs[0])["times"]
    A = np.concatenate([np.load(f)["A_batches"] for f in fs])
    a, sem = A.mean(0), A.std(0, ddof=1) / np.sqrt(len(A))
    if phase == "normal":
        a_inf, p = 0.0, None
    else:
        a_inf, p = float(a[t > 2 * t[-1] / 3].mean()), None
    d = np.abs(a - a_inf)
    above = np.nonzero(d > 0.05 * d.max())[0]
    return dict(t_relax=float(t[above[-1]]), a_inf=a_inf, p=p, t_end=float(t[-1]),
                n=len(A) * int(np.load(fs[0])["batch"]), noise=float(sem[-1]),
                last=float(a[-1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=list(G))
    ap.add_argument("--t-end", type=float, default=None)
    ap.add_argument("--n-traj", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--mem", type=float, default=MEM)
    ap.add_argument("--classical", action="store_true")
    ap.add_argument("--noiseless", action="store_true")
    ap.add_argument("--dt", type=float, default=DT)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        for ph in G:
            print(ph, relaxation_time(ph))
    else:
        run(a.phase, a.t_end or (600.0 if a.phase == "normal" else 30000.0),
            a.n_traj, a.batch, a.seed, a.mem, a.classical, a.noiseless, a.dt)
