r"""Exact reference for the spin-cavity benchmark, from ``qutip.mesolve``.

Tractable because the *only* dissipation is cavity loss. It acts on the cavity
alone, so the atoms never leave the permutation-symmetric ``j = N/2`` sector and
the Hilbert space is one spin-``N/2`` times a truncated Fock space -- ``(N+1) x
ncut`` rather than ``2^N x ncut``. At ``N = 30`` that is 31 x ncut, which is why a
30-atom exact curve is possible at all.

Deliberately independent of `rabi.py`: it builds ``H`` and the collapse operator
from the parameters directly, so a sign or a factor of two that is wrong in the
keldax model cannot be wrong in the same way here.
"""
from __future__ import annotations

import numpy as np
import qutip as qt


def sigma_of_t(
    N: int, w: float, Delta: float, g: float, kappa: float,
    times, obs: str = "sx", ncut: int = 30,
) -> np.ndarray:
    r"""``<sigma^obs>(t)`` per atom for the collective spin-``N/2`` + cavity model.

    ``H = w a^dag a + Delta S^z + (g/sqrt N)(a + a^dag) S^x``, Lindblad collapse
    ``sqrt(2 kappa) a`` so that the amplitude decays at ``kappa`` -- matching
    `rabi.Rabi.kappa`, and note the factor of two that convention costs.

    Initial state: spin coherent on the equator along ``+x``, cavity in vacuum.

    Args:
        N: Number of atoms.
        w: Cavity frequency.
        Delta: Atomic splitting.
        g: Collective coupling.
        kappa: Cavity amplitude decay rate.
        times: Times to report, in units of ``1/w``.
        obs: ``"sx"``, ``"sy"`` or ``"sz"``.
        ncut: Fock cutoff. Must be checked, not assumed -- see `converged_ncut`.

    Returns:
        Real array of ``<sigma^obs>(t)``, one entry per time, normalised per atom.
    """
    j = N / 2.0
    dim = int(2 * j + 1)
    S = {a: qt.tensor(qt.jmat(j, a), qt.qeye(ncut)) for a in "xyz"}
    a = qt.tensor(qt.qeye(dim), qt.destroy(ncut))

    H = w * a.dag() * a + Delta * S["z"] + (g / np.sqrt(N)) * (a + a.dag()) * S["x"]
    psi0 = qt.tensor(qt.spin_coherent(j, np.pi / 2, 0.0), qt.basis(ncut, 0))

    result = qt.mesolve(H, psi0, np.asarray(times), [np.sqrt(2.0 * kappa) * a],
                        e_ops=[S[obs[-1]]])
    return np.asarray(result.expect[0]) * 2.0 / N     # <S^a> -> <sigma^a> per atom


def converged_ncut(N, w, Delta, g, kappa, times, obs, candidates, tol=1e-4):
    """Smallest ``ncut`` in ``candidates`` whose curve is within ``tol`` of the next.

    The Fock cutoff is the one free parameter of an "exact" reference, and a
    superradiant point needs a much larger one than a normal-phase point at the
    same ``N`` -- the cavity is macroscopically occupied there. Reporting a curve
    without checking this is how an exact reference quietly becomes a variational
    one.

    Returns:
        ``(ncut, curve, gap)`` for the first converged candidate, or the largest
        candidate and its gap if none converged.
    """
    previous = None
    for ncut in candidates:
        curve = sigma_of_t(N, w, Delta, g, kappa, times, obs, ncut)
        if previous is not None:
            gap = float(np.max(np.abs(curve - previous[1])))
            if gap < tol:
                return previous[0], previous[1], gap
        previous = (ncut, curve)
    return previous[0], previous[1], float("nan")
