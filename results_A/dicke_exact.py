r"""Exact ``N -> infinity`` steady state of the linear Dicke Langevin equation.

No trajectories and no time propagation: the linearised model is Gaussian, so its
steady state is a frequency integral that can be evaluated directly. That matters
for two reasons.

**It has no critical slowing down.** Sampling near the transition costs
``n_steps ~ 1/delta`` because the soft mode relaxes on that timescale. This does
not care: ``delta = 10^-6`` costs the same as ``delta = 0.1``, which is why the
*asymptotic* exponent in Fig. 3 is read off these curves and not off the
trajectories.

**It is the thing the sampling has to reproduce.** ``N -> infinity`` is exactly
the limit in which the truncated-Wigner equations become the linear Langevin
equations, so any disagreement beyond Monte-Carlo error at large N and moderate
``delta`` is a bug in the sampled calculation, never "TWA error".

This is deliberately *not* built on keldax. keldax integrates trajectories; this
solves a linear response problem, and pretending otherwise would be dressing up
matrix inversion as a simulation.

Method
------
In the doubled basis ``V = (a, a*, b, b*)`` the Langevin equations read
``P(w) V = Xi`` with

    P = [[D_a,      0,     i y/2,   i y/2 ],
         [0,        D_a*, -i y/2,  -i y/2 ],
         [i y/2,   i y/2,  D_b,     0     ],
         [-i y/2, -i y/2,  0,       D_b*  ]]

    D_a  = -i w + i Delta + kappa
    D_b  = -i(w - w_z) + M~(w) - M~(0)

and diagonal noise ``N = diag(kappa, kappa, S(w), S(-w))``. Then
``<a a*> = INT dw/2pi [P^-1 N P^-dag]_11`` and ``<a^dag a>`` is that minus 1/2 --
the same symmetric-ordering 1/2 as everywhere else in keldax.

Two grids do the work, both logarithmic, because everything here is scale-free
near the transition: the bath's ``w^s`` structure at low frequency, and the soft
mode itself, which sits at ``|w| ~ delta`` and would be stepped straight over by
a uniform grid whose first node lies above it.
"""

from __future__ import annotations

import jax.numpy as jnp

from keldax.backend import COMPLEX, REAL

from dicke import Dicke


def pv_grid(w_min: float = 1e-13, w_max: float = 400.0, n: int = 8000):
    """Log-spaced midpoints and cell widths for the principal-value integrals.

    Returns ``(nodes, weights, w_max)``.
    """
    edges = jnp.geomspace(w_min, w_max, n + 1)
    return 0.5 * (edges[1:] + edges[:-1]), edges[1:] - edges[:-1], w_max


def self_energy(model: Dicke, omega, grid):
    r"""``M~(w) = pi J(w) theta(w) + i P INT_0^W J(w')/(w - w') dw'``.

    The principal value is taken by singularity subtraction,

        P INT [J(w')] / (w - w') = INT [J(w') - J(w)] / (w - w')
                                   + J(w) ln(|w - w_min| / |W - w|),

    whose integrand is regular at ``w' = w``; the one node that can still land on
    the pole is dropped, costing O(local cell width).

    Args:
        model: Parameters, for its spectral density.
        omega: Frequencies, any 1-D shape.
        grid: From `pv_grid`.

    Returns:
        Complex array shaped like ``omega``.
    """
    nodes, weights, W = grid
    J = model.density()
    J_nodes = J(nodes)

    omega = jnp.atleast_1d(jnp.asarray(omega, dtype=REAL))
    inside = (omega > nodes[0]) & (omega < W)
    J_at = jnp.where(inside, J(jnp.abs(omega)), 0.0)

    # J is cut at the ceiling W, as NM-TWA cuts its kernel and noise at omega_max
    # (dicke_run.py): for s >= 1 the ceiling is part of the model (App. D2).
    real = jnp.pi * jnp.where((omega > 0) & (omega < W), J(jnp.abs(omega)), 0.0)
    log_term = jnp.where(
        inside,
        J_at * jnp.log(jnp.abs(omega - nodes[0]) / jnp.abs(W - omega) + 1e-300),
        0.0,
    )

    # Chunked: the (n_omega, n_nodes) matrix is the memory hazard here, exactly as
    # in keldax's own kernel quadrature.
    parts = []
    for lo in range(0, omega.shape[0], 256):
        w = omega[lo : lo + 256]
        numerator = (J_nodes[None, :] - J_at[lo : lo + 256, None]) * weights[None, :]
        denominator = w[:, None] - nodes[None, :]
        safe = jnp.abs(denominator) > 0.5 * weights[None, :]
        term = jnp.where(safe, numerator / jnp.where(safe, denominator, 1.0), 0.0)
        parts.append(jnp.sum(term, axis=1) + log_term[lo : lo + 256])

    return real + 1j * jnp.concatenate(parts)


def noise_psd(model: Dicke, omega, W: float = jnp.inf):
    r"""``S(w) = pi J(w) coth((w - mu)/2T) theta(w)``, the FDT pairing keldax uses.

    **One-sided.** An RWA bath absorbs and emits through ``b`` and ``b^dag``
    separately, so its spectrum has support only at ``w > 0`` -- which is also what
    keeps ``S >= 0``. Dropping the ``theta`` does not merely add a harmless term:
    ``coth`` is odd, so ``S(-w)`` comes back *negative*, and since the integrand
    weights it by ``|P^-1|^2 >= 0`` the result is a photon number biased low by
    ~10% here. `keldax.bath.noise_psd` avoids this by construction, its ``gamma``
    being one-sided already; this file re-derives the pair and so has to say it.
    """
    w = jnp.asarray(omega, dtype=REAL)
    gamma = jnp.pi * model.density()(w)
    arg = w - model.mu
    if model.T == 0.0:
        coth = jnp.sign(arg)
    else:
        coth = 1.0 / jnp.tanh(jnp.where(arg == 0, 1.0, arg) / (2.0 * model.T))
    return jnp.where((w > 0) & (w < W), gamma * coth, 0.0)


def spectral_density(model: Dicke, omega, grid, counter):
    """``[P^-1 N P^-dag]_11``, the spectrum of ``<a a*>`` at each frequency."""
    D, wz, k, y = model.Delta, model.omega_z, model.kappa, model.y
    w = jnp.asarray(omega, dtype=REAL)

    M_plus = self_energy(model, w, grid)
    M_minus = self_energy(model, -w, grid)
    S_plus, S_minus = noise_psd(model, w, grid[2]), noise_psd(model, -w, grid[2])

    Da = -1j * w + 1j * D + k
    Da_c = -1j * w - 1j * D + k
    Db = -1j * (w - wz) + M_plus - counter
    Db_c = -1j * (w + wz) + jnp.conj(M_minus) - jnp.conj(counter)

    zero = jnp.zeros_like(Da)
    g = 0.5j * y * jnp.ones_like(Da)
    P = jnp.stack([
        jnp.stack([Da, zero, g, g], axis=-1),
        jnp.stack([zero, Da_c, -g, -g], axis=-1),
        jnp.stack([g, g, Db, zero], axis=-1),
        jnp.stack([-g, -g, zero, Db_c], axis=-1),
    ], axis=-2).astype(COMPLEX)

    P_inv = jnp.linalg.inv(P)
    N = jnp.stack([k * jnp.ones_like(S_plus), k * jnp.ones_like(S_plus),
                   S_plus, S_minus], axis=-1)
    return jnp.sum(jnp.abs(P_inv[:, 0, :]) ** 2 * N, axis=-1)


def photon_number(model: Dicke, w_max: float = 80.0, n_tail: int = 8000,
                  n_pv: int = 8000, n_soft: int = 6000,
                  w_floor: float = 1e-13) -> float:
    r"""``<a^dag a> = INT dw/2pi [P^-1 N P^-dag]_11 - 1/2``, exact at ``N -> inf``.

    The outer grid is log-dense on **both** sides of ``w = 0`` plus a broad linear
    tail: the soft peak sits at a tiny ``|w|`` that moves with ``delta``, and a log
    grid finds it without anyone having to locate it first. Reliable to
    ``delta ~ 10^-7``; below that ``P`` is near-singular and float64 conditioning
    is the limit, not the grids.

    Args:
        model: Parameters, already placed at the wanted ``y``.
        w_max: Half-width of the linear tail, which carries the cavity Lorentzian.
        n_tail: Nodes in that tail.
        n_pv: Nodes in the principal-value grid.
        n_soft: Nodes per side of the logarithmic grid about zero.
        w_floor: Smallest frequency resolved.

    Returns:
        The steady-state photon number.
    """
    grid = pv_grid(w_min=w_floor, w_max=max(20.0, 8.0 * model.omega_M), n=n_pv)
    counter = -1j * jnp.sum(model.density()(grid[0]) / grid[0] * grid[1])

    soft = jnp.geomspace(w_floor, 2.0, n_soft)
    tail = jnp.linspace(-w_max, w_max, n_tail)
    # Sorted, not deduplicated, so the grid keeps a fixed length across calls and
    # the whole integrand compiles once; coincident points give zero-width cells.
    w = jnp.sort(jnp.concatenate([tail, jnp.array([0.0]), soft, -soft]))

    integral = jnp.trapezoid(spectral_density(model, w, grid, counter), w)
    return float(jnp.real(integral) / (2.0 * jnp.pi)) - 0.5
