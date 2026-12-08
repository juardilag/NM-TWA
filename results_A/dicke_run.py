r"""Steady-state photon number from a keldax run of the Dicke model.

One function, because there is only one measurement in Fig. 3: evolve to the
steady state and average ``<a^dag a> = <|alpha|^2> - 1/2`` over the tail of the
record. Everything expensive is a keyword with a stated cost.

Two costs dominate and neither is optional near the transition:

* **Critical slowing down.** The soft mode relaxes on ``~1/delta``, so the run
  length must grow as ``delta`` shrinks. This is why approaching the critical
  point costs time even before finite size enters.
* **Memory.** A non-Markovian bath convolves against the whole history, so work
  per step is ``O(mem_window)`` and the history buffer is
  ``batch_size x n_steps``. ``mem_window`` truncates the first; ``batch_size``
  bounds the second.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import keldax

from dicke import Dicke, counter_term, drift, initial_state


def photon_number(
    model: Dicke,
    key: jax.Array,
    *,
    n_traj: int,
    dt: float = 0.02,
    t_max: float | None = None,
    tail_frac: float = 0.5,
    n_saves: int = 40,
    mem_time: float = 300.0,
    omega_max: float = 20.0,
    n_omega: int = 18_000,
    batch_size: int | None = None,
    per_atom: bool = False,
) -> dict:
    r"""Evolve to the steady state and return ``<a^dag a>`` with its error.

    Args:
        model: Parameters, already placed at the wanted ``y``.
        key: PRNG key; split internally for the ensemble and the noise.
        n_traj: Trajectories. The Monte-Carlo error falls as ``1/sqrt(n_traj)``.
        dt: Step size. 0.02 is the Fig. 3 setting (Table I).
        t_max: Run length. Default ``None``, meaning ``15/delta`` --
            the soft mode relaxes on ``1/delta``, so this is set by the physics
            and not by taste.
        tail_frac: Fraction of the record averaged over, from the end.
        n_saves: Snapshots kept. Only the tail is averaged, so this is small.
        mem_time: Memory cutoff ``tau_mem``: the lag beyond which the memory
            kernel is truncated. 300 for Fig. 3 (Table I), 1000 at the two
            smallest delta. The uncancelled kernel tail beyond it shifts ``y_c``,
            with an effect on the photon number that grows as ``1/delta``, so it
            has to grow as delta -> 0 (App. D); check by raising it.
        omega_max: Quadrature ceiling for the kernel and the coloured noise.
        n_omega: Quadrature nodes.
        batch_size: Trajectories in flight. Rarely needed now: the state is a
            cavity mode plus one collective spin, and the history is a ring of
            ``batch_size x mem_window``, so a deep run is kilobytes.
        per_atom: Evolve N individual spins rather than the collective vector.
            Default False. A validation path only -- see `dicke.initial_state`.

    Returns:
        ``{"n": photon number, "sem": its Monte-Carlo error, "t_max": ...,
        "n_steps": ...}``.
    """
    delta = 1.0 - model.y / model.y_c
    if t_max is None:
        # No ceiling. A cap here is silent truncation exactly where it hurts: the
        # relaxation time grows as 1/delta, so a fixed cap stops the deepest points
        # short of steady state and biases them *low*, which reads as the curve
        # bending away from the exact line -- indistinguishable by eye from the
        # finite-size peel-off this figure is meant to show.
        t_max = 15.0 / max(abs(delta), 1e-9)
    n_steps = int(round(t_max / dt))
    n_steps -= n_steps % n_saves  # solve wants n_steps divisible by save_every

    mem_steps = min(int(mem_time / dt), n_steps)
    # The counter-term must cancel the static part of the kernel the integrator
    # *actually* convolves -- same quadrature ceiling, same truncation, same
    # trapezoidal weights. Any mismatch leaves a residual shift in omega_z, hence
    # in y_c, and delta = 1 - y/y_c amplifies that by 1/delta. Two mismatches were
    # found this way, both invisible at large delta and dominant at small:
    # omega_max 400 vs the bath's 20 -- 2% in M~(0), 41% in the answer at
    # delta = 0.005.
    #
    # Matching the *truncation* as well (cancelling the static part of the
    # windowed, trapezoidal kernel rather than the exact one) was tried and is
    # worse: it overshoots, 1.22x at delta = 0.005 against the frequency form's
    # 0.98x, and 1.19x even with the spurious real part dropped. The two forms
    # bracket the truth and the gap between them is only 0.0024, but the answer
    # has gain ~nu/delta on the counter-term (~90 at delta = 0.005, measured), so
    # 0.0024 is 22%. The way through is not a cleverer counter-term -- it is a
    # mem_time long enough that the truncated static part *equals* the exact one,
    # which is what the convergence below tests.
    counter = counter_term(model, n_omega, omega_max)

    ensemble_key, noise_key = jax.random.split(key)

    result = keldax.solve(
        drift(model, counter),
        initial_state(ensemble_key, model, n_traj, per_atom=per_atom),
        dt,
        n_steps,
        save_every=n_steps // n_saves,
        baths=(model.cavity_bath(), model.atomic_bath(omega_max, n_omega)),
        key=noise_key,
        mem_window=mem_steps,
        mem_float32=False,  # double precision, as stated in the paper
        batch_size=batch_size,
        project=keldax.renormalize("spin"),
        observables={"n": keldax.observe.number("cavity")},
    )

    tail = int((1.0 - tail_frac) * (n_saves + 1))
    return {
        "n": float(jnp.mean(result.expect["n"][tail:])),
        # The tail points are correlated in time, so averaging them does not shrink
        # the error the way independent samples would; quoting the per-snapshot
        # error is the conservative reading.
        "sem": float(jnp.mean(result.sem["n"][tail:])),
        "t_max": t_max,
        "n_steps": n_steps,
    }
