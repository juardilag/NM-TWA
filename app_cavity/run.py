r"""One keldax run of the spin-cavity benchmark, by either engine.

`sigma_of_t` takes ``engine="explicit"`` or ``engine="eliminated"`` and returns the
same observable either way. That is the point of the figure: the cavity kept and
the cavity integrated out are two solvers for one model, and they have to agree.

The two differ in what they cost. ``explicit`` carries one extra complex number
per trajectory and no history; ``eliminated`` carries no cavity but the whole
history of S^x (no memory cutoff: ``mem_window`` is not passed to `keldax.solve`, as
for the data of Fig. 6 and star_scan_identity.json) and an O(step) convolution per step.
At these parameters the explicit engine is the cheaper one -- eliminating a single
mode is not an optimisation. It is worth doing here because it is *exact*, so it
turns the memory-kernel machinery into something with a closed-form answer to be
checked against; the same elimination is what makes a structured continuum
tractable when there is no mode left to keep.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp

import keldax
from rabi import (
    Rabi, cavity_bath, eliminated_bath, eliminated_drift, explicit_drift,
    initial_state, observables,
)


def sigma_of_t(
    model: Rabi,
    key,
    *,
    engine: str = "eliminated",
    obs: str = "sx",
    t_max: float = 30.0,
    dt: float = 0.01,
    n_traj: int = 40_000,
    n_saves: int = 300,
    batch_size: int | None = None,
    star: bool = False,
    identity: bool = False,
    collective: bool = False,
    sampler: str | None = None,
):
    r"""``<sigma^obs>(t)`` from keldax, by one engine or the other.

    Args:
        model: Parameters.
        key: PRNG key.
        engine: ``"eliminated"`` (memory kernel, no cavity) or ``"explicit"``
            (cavity kept, Markovian bath).
        obs: ``"sx"``, ``"sy"`` or ``"sz"``.
        t_max: Run length in units of ``1/w``.
        dt: Step. 0.01 here rather than figure 1's 0.02 because the benchmark
            resolves oscillations at ``w`` and ``g`` rather than a steady state.
        n_traj: Trajectories.
        n_saves: Saved points.
        batch_size: Trajectories in flight.
        collective: Integrate one spin of length N/2 instead of N spin-1/2
            sites. Exact whenever the field is common, which it is here; see
            `rabi.initial_state`. Default False.
        star: Star-product correction to the memory, ``N = 1`` only. Meaningless
            for the explicit engine, which has no memory term, so it raises there
            rather than being silently ignored.
        identity: Keep the spin-1/2 identity E[S^a S^b] = delta_ab / 4 on the
            ensemble after every step (`keldax.spin_identity`). Spin-1/2 sites
            only, so not with ``collective``.

    Returns:
        ``{"t", "sigma", "sem", "engine", "seconds"}``.
    """
    if engine not in ("explicit", "eliminated"):
        raise ValueError(f"unknown engine {engine!r}")
    if star and engine != "eliminated":
        raise ValueError(
            "the star-product correction corrects the memory integral, and the "
            "explicit engine has no memory integral -- it keeps the cavity. It is "
            "available only after elimination."
        )

    if identity and collective:
        raise ValueError("the spin-1/2 identity has no counterpart for the "
                         "collective spin of length N/2")

    n_steps = int(round(t_max / dt))
    n_steps -= n_steps % n_saves
    eliminated = engine == "eliminated"

    if eliminated:
        # The memory integral runs over the whole history (no mem_window), which
        # is how the saved data were made. The kernel decays as e^{-kappa tau}.
        baths, drift = eliminated_bath(model, star=star), eliminated_drift(model)
    else:
        baths, drift = cavity_bath(model), explicit_drift(model)

    started = time.time()
    result = keldax.solve(
        drift,
        initial_state(jax.random.fold_in(key, 0), model, n_traj,
                      cavity=not eliminated, collective=collective,
                      sampler=sampler),
        dt,
        n_steps,
        save_every=n_steps // n_saves,
        baths=baths,
        key=jax.random.fold_in(key, 1),
        batch_size=batch_size,
        # |S| is conserved exactly by the equations of motion and only
        # approximately by Heun; without this the spin length drifts outward and
        # every component inherits the error.
        # keldax.spin_identity: renormalize, then E[s_a s_b] = delta_ab/4 on the batch (App. A3)
        project=keldax.spin_identity("spin") if identity else keldax.renormalize("spin"),
        observables=observables(model, collective),
        mem_float32=False,   # double-precision memory history, as the data were made
    )
    return {
        "t": result.times,
        "sigma": result.expect[obs],
        "sem": result.sem[obs],
        "engine": engine,
        "seconds": time.time() - started,
    }
