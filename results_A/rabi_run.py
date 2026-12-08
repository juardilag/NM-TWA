r"""One NM-TWA run of the Dicke/Rabi model with the cavity integrated out (Fig. 2).

The memory integral is evaluated over the **whole history** of the run, with no
cutoff ``tau_mem``: the kernel decays as ``e^{-kappa tau}``, so at the run lengths
used here (20/w and 30/w at kappa = w) the whole history costs little, and it is
what produced the shipped data.
"""
from __future__ import annotations

import time

import jax

import keldax
from rabi import (Rabi, eliminated_bath, eliminated_drift, initial_state,
                  observables)


def sigma_of_t(
    model: Rabi,
    key,
    *,
    obs: str = "sx",
    t_max: float = 30.0,
    dt: float = 0.01,
    n_traj: int = 40_000,
    n_saves: int = 300,
    batch_size: int | None = None,
    star: bool = False,
    identity: bool = False,
):
    r"""``<sigma^obs>(t)`` per atom from NM-TWA with the cavity integrated out.

    Args:
        model: Parameters.
        key: PRNG key.
        obs: ``"sx"``, ``"sy"`` or ``"sz"``.
        t_max: Run length in units of ``1/w``.
        dt: Step.
        n_traj: Trajectories.
        n_saves: Saved points; the run saves every ``n_steps // n_saves`` steps.
        batch_size: Trajectories in flight.
        star: Star-product correction to the memory, ``N = 1`` only.
        identity: Keep the spin-1/2 identity E[S^a S^b] = delta_ab / 4 on the
            ensemble after every step (`keldax.spin_identity`), ``N = 1`` only.

    Returns:
        ``{"t", "sigma", "sem", "seconds"}``.
    """
    n_steps = int(round(t_max / dt))
    n_steps -= n_steps % n_saves

    started = time.time()
    result = keldax.solve(
        eliminated_drift(model),
        initial_state(jax.random.fold_in(key, 0), model, n_traj),
        dt,
        n_steps,
        save_every=n_steps // n_saves,
        baths=eliminated_bath(model, star=star),
        key=jax.random.fold_in(key, 1),
        batch_size=batch_size,
        # mem_window left at None: the memory integral runs over the whole history.
        # Double precision throughout, as stated in the paper (keldax >= 0.9
        # defaults to a single-precision memory history).
        mem_float32=False,
        # |S| is conserved exactly by the equations of motion and only
        # approximately by Heun; without this the spin length drifts outward and
        # every component inherits the error.
        # keldax.spin_identity: renormalize, then E[s_a s_b] = delta_ab/4 on the batch (App. A3)
        project=keldax.spin_identity("spin") if identity else keldax.renormalize("spin"),
        observables=observables(),
    )
    return {
        "t": result.times,
        "sigma": result.expect[obs],
        "sem": result.sem[obs],
        "seconds": time.time() - started,
    }
