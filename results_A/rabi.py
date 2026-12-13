r"""The Rabi/Dicke model with a lossy cavity, with the cavity integrated out (Fig. 2).

    H = w a^dag a + Delta S^z_tot + (g/sqrt N)(a + a^dag) S^x_tot

with the cavity losing amplitude at rate ``kappa`` (Lindblad ``sqrt(2 kappa) a``).
The bath in this problem is **Markovian** -- flat cavity loss, nothing more. The
non-Markovian dynamics is not put in; it comes out, and only for the spins.

The cavity equation is linear, so integrating it out is exact:

    a(t) = a(0) e^{-(i w + kappa) t}
           - i g_N INT_0^t e^{-(i w + kappa)(t-s)} S^x_tot(s) ds

and the field the spins feel, ``B^x = 2 g_N Re a``, becomes

    B^x(t) = xi(t) - INT_0^t Sigma^R(t - s) S^x_tot(s) ds
    Sigma^R(tau) = 2 g_N^2 e^{-kappa tau} sin(w tau)

which is `twax.solve`'s bath term verbatim (Eqs. (eq:elim), (eq:cavkernel) of
the paper). The state loses the cavity entirely; the memory kernel *is* the
eliminated mode.

**Why this bath needs `twax.Bath`'s explicit (kernel, noise_spectrum) pair.** The
noise left behind is stationary,

    C(tau) = g_N^2 e^{-kappa tau} cos(w tau),

and it is *not* the FDT partner of that kernel. Reproducing ``Sigma^R`` from a
spectral density needs ``J ~ L(w'-w) - L(w'+w)``, a **difference** of Lorentzians;
the noise is their **sum**. The two agree only when ``kappa << w``, and this
benchmark runs at ``kappa = w``.

That is not a defect in either object. ``kappa`` damps the amplitude in the
rotating frame, so the cavity's fluctuations are RWA vacuum noise, while a
quadrature coupling ``(a + a^dag) S^x`` probes the full non-RWA susceptibility. A
Lindblad-damped cavity is not a thermal bath, and an effective bath obtained by
eliminating one has no reason to satisfy a thermal FDT.

Stationarity is worth one more line, because it looks wrong at first. The
initial-vacuum term alone gives ``<xi(t) xi(t')> = g_N^2 e^{-kappa(t+t')} cos(...)``,
which decays away rather than being stationary. What restores it is the cavity's
*own* Lindblad vacuum noise driving it continuously; the two together give
``e^{-kappa|t-t'|}``. Drop the loss noise and the spins would see a bath that
switches off.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

import twax
from twax import REAL


@dataclass(frozen=True)
class Rabi:
    """Parameters. ``N = 1`` is the quantum Rabi model, ``N > 1`` the Dicke model.

    Attributes:
        N: Number of spin-1/2s.
        w: Cavity frequency ``omega_0``. Sets the time unit -- everything is
            quoted in ``w * t`` and ``g / w``.
        Delta: Atomic splitting ``omega_z``.
        g: Collective coupling; the per-atom coupling is ``g / sqrt(N)``.
        kappa: Cavity *amplitude* decay rate (Lindblad ``sqrt(2 kappa) a``).
    """

    N: int = 1
    w: float = 1.0
    Delta: float = 0.4
    g: float = 0.6
    kappa: float = 1.0

    @property
    def gN(self) -> float:
        """``g / sqrt(N)``, the coupling one atom actually feels."""
        return self.g / float(self.N) ** 0.5

    @property
    def g_crit(self) -> float:
        r"""``sqrt(Delta (w^2 + kappa^2) / w)``, the critical coupling of Eq. (eq:gc).

        ``0.89`` for the one-atom panel, Fig. 2(b), and ``sqrt(2)`` for the
        N = 30 panel, Fig. 2(a), so the chosen couplings straddle it.
        """
        return float((self.Delta * (self.w**2 + self.kappa**2) / self.w) ** 0.5)

    def at(self, **kw) -> "Rabi":
        """A copy with fields replaced."""
        return Rabi(**{**self.__dict__, **kw})


def eliminated_bath(model: Rabi, star: bool = False) -> twax.Bath:
    r"""The cavity, integrated out: a memory kernel on ``S^x_tot``.

    Built from the explicit ``(kernel, noise_spectrum)`` pair rather than a
    spectral density, because no density gives both -- see the module docstring.
    ``S_xi`` is the transform of ``C(tau) = g_N^2 e^{-kappa tau} cos(w tau)``, i.e.
    the *sum* of the two Lorentzians whose difference would give the kernel.

    Args:
        model: Parameters.
        star: Turn on the star-product correction to the memory (Sec. III A and
            App. A of the paper). **Only legitimate at ``N = 1``.** The memory
            contracts an operator bilinear ``A(t) A(t')``, not a product of
            symbols; for a single spin-1/2 with Pauli-linear ``A`` the component
            of ``A(t')`` along ``A`` is a c-number and contributes nothing, so
            subtracting it is exact. For a collective ``A`` on ``N`` spins
            ``A^2`` is not a c-number and the correction does not apply -- hence
            the guard below rather than a default.

            With the closed field along ``z`` and the coupling along ``x`` the
            overlap is ``g(tau) = cos(Delta tau)`` -- Rodrigues' formula with
            ``h_hat . a_hat = 0``.

    Raises:
        ValueError: If ``star`` is set for ``N > 1``.
    """
    if star and model.N != 1:
        raise ValueError(
            f"the star-product correction is derived for a single spin-1/2 whose "
            f"A^2 is a c-number; this model has N = {model.N} spins coupled "
            "collectively, where it is not. Leave star=False."
        )
    gN2, w, k = model.gN**2, model.w, model.kappa

    def kernel(tau):
        return 2.0 * gN2 * jnp.exp(-k * tau) * jnp.sin(w * tau)

    def noise_spectrum(omega):
        x = jnp.asarray(omega, dtype=REAL)
        return gN2 * (k / ((x - w) ** 2 + k**2) + k / ((x + w) ** 2 + k**2))

    field = (0.0, 0.0, model.Delta) if star else None
    return twax.Bath(
        twax.bath.spin("x", "spin", collective=True, field=field),
        T=0.0,
        rwa=False,                      # real A = S^x_tot, real noise
        kernel=kernel,
        noise_spectrum=noise_spectrum,
        omega_max=_omega_max(model),
        n_omega=200_000,
    )


def _omega_max(model: Rabi) -> float:
    """Quadrature ceiling for the eliminated bath (Table I: 200 kappa at kappa = w).

    The noise Lorentzians have ``1/omega^2`` tails, so the ceiling has to sit many
    linewidths out or the synthesised noise is missing power: at ``40 kappa`` past
    the peak the tail still holds ~1% of the variance.
    """
    return 200.0 * max(model.w, model.kappa)


def eliminated_drift(model: Rabi):
    r"""``{"spin"}`` alone: precession about ``z`` at ``Delta``.

    The transverse field is gone from the drift -- it is what the bath supplies,
    as ``xi - Sigma^R * S^x_tot`` through the ``S^x`` coupling, whose response is
    exactly a field along ``x``.
    """
    Delta = model.Delta

    def field(t, z, args=None):
        return {"spin": jnp.broadcast_to(jnp.array([0.0, 0.0, Delta], dtype=REAL), z["spin"].shape)}

    def f(t, z, args=None):
        return {"spin": jnp.cross(field(t, z)["spin"], z["spin"])}

    # The precession field itself, for the rotation stepper of twax.solve (App. D).
    f.field = field
    return f


def initial_state(key, model: Rabi, n_traj: int):
    r"""All N spins on the equator along ``+x`` (the cavity is integrated out).

    Discrete sampling (dTWA) for ``N = 1``: ``spin_discrete`` puts ``+-1`` on the
    two transverse axes, which is exact for a two-level system, where the Gaussian
    of `spin_continuous` carries ``|s|^2 = 3`` and the wrong fourth moment.

    Continuous (Gaussian) sampling for ``N > 1``: each of the N sites gets a
    tangent-plane Gaussian of length 1/2, so the collective spin has mean
    ``N/2`` along ``x`` and transverse variance ``N/4``, the distribution
    ``P(S^y, S^z)`` of Sec. III A. A sum of N two-valued variables would be
    binomial rather than Gaussian.
    """
    # The split is kept as it was when the data were made, so the spin key, and
    # with it every trajectory, is unchanged.
    k_spin, _ = jax.random.split(key)
    direction = jnp.tile(jnp.array([1.0, 0.0, 0.0], dtype=REAL), (model.N, 1))
    if model.N == 1:
        spin = twax.spin_discrete(k_spin, n_traj, direction, units="spin")
    else:
        spin = twax.spin_continuous(k_spin, n_traj, direction, spin=0.5)
    return {"spin": spin}


def observables():
    """``<sigma^a>`` per atom, i.e. twice the mean spin component over sites."""
    return {
        "sx": lambda z: 2.0 * jnp.mean(z["spin"][..., 0]),
        "sy": lambda z: 2.0 * jnp.mean(z["spin"][..., 1]),
        "sz": lambda z: 2.0 * jnp.mean(z["spin"][..., 2]),
    }
