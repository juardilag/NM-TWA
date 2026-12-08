r"""Coupling scan of App. B: the largest deviation of <sigma^x>(t) from the exact solution.

One atom (quantum Rabi model, omega_z = 0.4 omega_0, kappa = omega_0), solved three ways
at each coupling: cavity propagated with its Markovian loss (``explicit``), cavity
integrated out (``plain``), integrated out with the star-product correction
(``star``), with the spin-1/2 identity kept on the ensemble (``identity``,
`keldax.spin_identity`), and with both (``star_identity``), each against the exact Lindblad solution (`exact.py`, qutip). Each row of
the output stores the largest and the rms deviation of each form.

Run (one GPU, see ccr_starscan_identity.sbatch):
    PYTHONPATH=.:.. python star_scan.py --part engines --out star_scan_identity.json \
        --couplings 0.2,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8,2.0,2.4,2.8,3.0
"""
from __future__ import annotations

import argparse
import json
import time

import jax
import numpy as np

import exact
from rabi import Rabi
from run import sigma_of_t

TRAJ = 60_000
BATCH = int(__import__("os").environ.get("SCAN_BATCH", 8_000))
SEED = 12


def _keldax(model, *, engine, star, obs, t_max, traj, identity=False, dt=0.01):
    r = sigma_of_t(model, jax.random.key(SEED), engine=engine, obs=obs,
                   t_max=t_max, dt=dt, n_traj=traj, batch_size=BATCH, star=star,
                   identity=identity)
    return np.asarray(r["t"]), np.asarray(r["sigma"]), r["seconds"]


def _errors(curve, ref):
    d = curve - ref
    return float(np.max(np.abs(d))), float(np.sqrt(np.mean(d**2)))


def three_engines(couplings=(0.6, 1.2, 1.8), obs="sx", t_max=30.0, traj=TRAJ,
                  kappa=1.0, omega_z=0.4, ncuts=(12, 16, 24, 36), dt=0.01):
    """Rabi, N = 1: explicit vs eliminated vs eliminated+star, against qutip."""
    rows = []
    for g in couplings:
        model = Rabi(N=1, w=1.0, Delta=omega_z, g=g, kappa=kappa)
        t, plain, s_plain = _keldax(model, engine="eliminated", star=False,
                                  obs=obs, t_max=t_max, traj=traj, dt=dt)
        _, star, s_star = _keldax(model, engine="eliminated", star=True,
                                obs=obs, t_max=t_max, traj=traj, dt=dt)
        _, sidt, s_sidt = _keldax(model, engine="eliminated", star=True,
                                obs=obs, t_max=t_max, traj=traj, identity=True, dt=dt)
        _, idt, s_idt = _keldax(model, engine="eliminated", star=False,
                                obs=obs, t_max=t_max, traj=traj, identity=True, dt=dt)
        _, expl, s_expl = _keldax(model, engine="explicit", star=False,
                                obs=obs, t_max=t_max, traj=traj, dt=dt)
        ncut, ref, gap = exact.converged_ncut(
            model.N, model.w, model.Delta, model.g, model.kappa, t, obs,
            candidates=ncuts, tol=1e-4)
        row = dict(g=g, kappa=kappa, omega_z=omega_z, dt=dt, g_over_gc=g / model.g_crit,
                   ncut=ncut, ncut_gap=gap,
                   explicit=_errors(expl, ref), plain=_errors(plain, ref),
                   star=_errors(star, ref),
                   star_identity=_errors(sidt, ref), identity=_errors(idt, ref),
                   engines_differ=float(np.max(np.abs(expl - plain))),
                   seconds=dict(explicit=s_expl, plain=s_plain, star=s_star,
                                star_identity=s_sidt, identity=s_idt))
        rows.append(row)
        print(f"g={g:.1f}  g/gc={row['g_over_gc']:.2f}  ncut={ncut} (gap {gap:.1e})\n"
              f"   explicit (Markovian, cavity kept) max {row['explicit'][0]:.4f}"
              f"  rms {row['explicit'][1]:.4f}   [{s_expl:.0f}s]\n"
              f"   eliminated, no star             max {row['plain'][0]:.4f}"
              f"  rms {row['plain'][1]:.4f}   [{s_plain:.0f}s]\n"
              f"   eliminated + star               max {row['star'][0]:.4f}"
              f"  rms {row['star'][1]:.4f}   [{s_star:.0f}s]\n"
              f"   eliminated + star + identity    max {row['star_identity'][0]:.4f}"
              f"  rms {row['star_identity'][1]:.4f}   [{s_sidt:.0f}s]\n"
              f"   eliminated + identity           max {row['identity'][0]:.4f}"
              f"  rms {row['identity'][1]:.4f}   [{s_idt:.0f}s]\n"
              f"   |explicit - eliminated|         max {row['engines_differ']:.4f}"
              f"   <- same model, two solvers\n"
              f"   star gain: max {row['plain'][0]/row['star'][0]:.1f}x"
              f"   rms {row['plain'][1]/row['star'][1]:.1f}x", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--traj", type=int, default=TRAJ)
    p.add_argument("--part", choices=("engines",), default="engines")
    p.add_argument("--out", default="star_scan_identity.json")
    p.add_argument("--kappa", type=float, default=1.0,
                   help="cavity linewidth; sets the kernel memory "
                        "time tau_mem ~ 1/kappa, which is the "
                        "quantity the projection's validity "
                        "condition |h| tau_mem <~ 1 depends on")
    p.add_argument("--omega-z", type=float, default=0.4, help="atom frequency")
    p.add_argument("--dt", type=float, default=0.01,
                   help="time step; must resolve omega_max = 200 max(w, kappa), "
                        "so 0.005 at kappa = 2")
    p.add_argument("--ncuts", default="12,16,24,36", help="photon cutoffs tried by exact.py")
    p.add_argument("--couplings", default=None,
                   help="comma-separated g values for the engines scan")
    args = p.parse_args()

    started = time.time()
    out = {}
    if args.part == "engines":
        print("=" * 72)
        print("1. Rabi N=1: the same model by three routes, against qutip")
        print("=" * 72)
        gs = ((0.6, 1.2, 1.8) if args.couplings is None
              else tuple(float(x) for x in args.couplings.split(",")))
        out["engines"] = three_engines(couplings=gs, traj=args.traj,
                                       kappa=args.kappa, omega_z=args.omega_z,
                                       ncuts=tuple(int(x) for x in args.ncuts.split(",")),
                                       dt=args.dt)
    out["traj"] = args.traj
    out["total_seconds"] = time.time() - started
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {args.out}  ({out['total_seconds']:.0f}s total)")


if __name__ == "__main__":
    main()
