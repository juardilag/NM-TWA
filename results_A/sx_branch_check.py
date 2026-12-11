"""Check behind the Sec. III A sentence on <sigma^x> above g_c (Fig. 2(a), N = 30, g = 2):
trajectories settle at |sigma^x| ~ 0.83 on both branches (57%/43%), mean ~0.12 (exact 0.116).
Run from this folder: PYTHONPATH=.:.. python sx_branch_check.py (8000 trajectories, local GPU, ~1 min)."""
import sys, jax, jax.numpy as jnp, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rabi, rabi_run
def obs():
    return {"sx": lambda z: 2.0*jnp.mean(z["spin"][...,0]),
            "abs": lambda z: 2.0*jnp.abs(jnp.mean(z["spin"][...,0])),
            "sgn": lambda z: jnp.sign(jnp.mean(z["spin"][...,0]))}
rabi_run.observables = obs
for g in (2.0, 0.4):
    m = rabi.Rabi(N=30, w=1.0, Delta=1.0, g=g, kappa=1.0)
    out = {}
    for o in ("sx","abs","sgn"):
        r = rabi_run.sigma_of_t(m, jax.random.key(1), obs=o, t_max=20.0, n_traj=8000, n_saves=100)
        out[o] = np.asarray(r["sigma"])
    print("g",g, "platform", jax.devices()[0].platform)
    for k,v in out.items(): print(k, np.round(v[::10],3))
