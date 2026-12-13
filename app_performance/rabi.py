r"""The Rabi/Dicke model with a lossy cavity, solved two ways.

    H = w a^dag a + Delta S^z_tot + (g/sqrt N)(a + a^dag) S^x_tot

with the cavity losing amplitude at rate ``kappa`` (Lindblad ``sqrt(2 kappa) a``).
The bath in this problem is **Markovian** -- flat cavity loss, nothing more. The
non-Markovian dynamics is not put in; it comes out, and only for the spins.

Two engines, the same physics
-----------------------------
``explicit``   Keep the cavity. State ``{"cavity", "spin"}``, the cavity carries a
               Markovian bath, the coupling sits in the drift. No memory kernel.
``eliminated`` Integrate the cavity out. Its equation is linear, so this is exact:

                   a(t) = a(0) e^{-(i w + kappa) t}
                          - i g_N INT_0^t e^{-(i w + kappa)(t-s)} S^x_tot(s) ds

               and the field the spins feel, ``B^x = 2 g_N Re a``, becomes

                   B^x(t) = xi(t) - INT_0^t Sigma^R(t - s) S^x_tot(s) ds
                   Sigma^R(tau) = 2 g_N^2 e^{-kappa tau} sin(w tau)

               which is `twax.solve`'s bath term verbatim. The state loses the
               cavity entirely; the memory kernel *is* the eliminated mode.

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
    """Parameters. ``N = 1`` is the Rabi model, ``N > 1`` the Dicke model.

    Attributes:
        N: Number of spin-1/2s.
        w: Cavity frequency. Sets the time unit -- everything is quoted in
            ``w * t`` and ``g / w``.
        Delta: Atomic splitting.
        g: Collective coupling; the per-atom coupling is ``g / sqrt(N)``.
        kappa: Cavity *amplitude* decay rate. twax damps at ``kappa_twax / 2``,
            hence the factor of two in `cavity_bath`.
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
        r"""``sqrt(Delta (w^2 + kappa^2) / w)``, the mean-field superradiant point.

        From linearising about the polarised state. ``0.89`` for the panel-(a)
        parameters and ``sqrt(2)`` for panel (b), which is what makes the chosen
        couplings straddle the transition rather than merely differ.
        """
        return float((self.Delta * (self.w**2 + self.kappa**2) / self.w) ** 0.5)

    def at(self, **kw) -> "Rabi":
        """A copy with fields replaced."""
        return Rabi(**{**self.__dict__, **kw})


def cavity_bath(model: Rabi) -> twax.Bath:
    """Markovian cavity loss -- the *only* bath in the problem."""
    return twax.Bath(
        twax.bath.annihilation("cavity"),
        twax.flat(2.0 * model.kappa),   # twax damps at kappa_twax / 2
        T=0.0,
        rwa=True,
        markovian=True,
        omega0=model.w,
    )


def eliminated_bath(model: Rabi, star: bool = False) -> twax.Bath:
    r"""The same cavity, integrated out: a memory kernel on ``S^x_tot``.

    Built from the explicit ``(kernel, noise_spectrum)`` pair rather than a
    spectral density, because no density gives both -- see the module docstring.
    ``S_xi`` is the transform of ``C(tau) = g_N^2 e^{-kappa tau} cos(w tau)``, i.e.
    the *sum* of the two Lorentzians whose difference would give the kernel.

    Args:
        model: Parameters.
        star: Turn on the star-product correction to the memory
            (`twax.bath.Coupling.self_overlap`). **Only legitimate at ``N = 1``.**
            The memory contracts an operator bilinear ``A(t) A(t')``, not a product
            of symbols; for a single spin-1/2 with Pauli-linear ``A`` the component
            of ``A(t')`` along ``A`` is a c-number and contributes nothing, so
            subtracting it is exact. For a collective ``A`` on ``N`` spins
            ``A^2`` is not a c-number and the correction does not apply -- hence
            the guard below rather than a default.

            Note this exists *only* after elimination: it is a correction to the
            memory integral, and the explicit engine has no memory integral. The
            quantum correction is something the non-Markovian form buys.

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
    """Quadrature ceiling for the eliminated bath.

    The noise Lorentzians have ``1/omega^2`` tails, so the ceiling has to sit many
    linewidths out or the synthesised noise is missing power: at ``40 kappa`` past
    the peak the tail still holds ~1% of the variance. 200 units at these
    parameters, checked by convergence rather than assertion.
    """
    return 200.0 * max(model.w, model.kappa)


def explicit_drift(model: Rabi):
    r"""``{"cavity", "spin"}`` with the cavity kept.

    ``da/dt = -(i w + kappa) a - i g_N S^x_tot`` -- except the ``kappa`` is *not*
    written here. It comes from `cavity_bath`, together with the vacuum noise that
    must accompany it; putting the damping in the drift by hand and forgetting the
    noise is the classic way to get a cavity that decays to nothing.
    """
    w, Delta, gN = model.w, model.Delta, model.gN

    def field(t, z, args=None):
        S = z["spin"]
        Sx_tot = jnp.sum(S[..., 0])
        B = jnp.array([2.0 * gN * jnp.real(z["cavity"]), 0.0, Delta], dtype=REAL)
        return {
            "cavity": -1j * w * z["cavity"] - 1j * gN * Sx_tot,
            "spin": jnp.broadcast_to(B, S.shape),
        }

    def f(t, z, args=None):
        dz = field(t, z)
        return {**dz, "spin": jnp.cross(dz["spin"], z["spin"])}

    # The precession field itself (and the cavity velocity), for the rotation stepper of twax.solve (App. D).
    f.field = field
    return f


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


def initial_state(key, model: Rabi, n_traj: int, *, cavity: bool,
                  collective: bool = False, sampler: str | None = None):
    r"""All spins on the equator along ``+x``; cavity in vacuum.

    **Which sampler.** ``spin_discrete`` builds an orthonormal frame around any
    direction and puts ``+-1`` on the two transverse axes, so for the equatorial
    state it gives ``<sigma^x> = 1`` with ``<(sigma^y)^2> = <(sigma^z)^2> = 1``,
    exactly right for a two-level system, where the Gaussian of `spin_continuous`
    carries ``|s|^2 = 3`` and the wrong fourth moment. At ``N = 1`` there is no
    collective spin to hide behind and discrete is the better description; the
    default is kept continuous only so that this module's collective path stays
    available, since a sum of N two-valued variables is binomial rather than
    Gaussian and would make the reduction asymptotic instead of exact.

    (An earlier version of this docstring claimed the discrete distribution could
    not represent the equatorial state's transverse fluctuations. That was wrong:
    it represents them exactly, and it is the Gaussian that does not.)

    **One spin or N of them.** ``B`` in `drift` is built from ``Sx_tot`` alone and
    broadcast to every site, so the field is common, the rotation is rigid and
    ``dS_tot/dt = B x S_tot`` closes. Continuous sampling makes the reduction
    exact rather than asymptotic: the tangent-plane Gaussian is never projected
    back onto the sphere, so a sum of N of length 1/2 is again Gaussian with mean
    ``N n / 2`` and transverse variance ``N / 4``, which are the moments of one
    spin of length ``N/2``. ``collective=True`` integrates that single spin
    instead, at a cost independent of N; `validate.check_collective_reduction`
    measures that the two agree. The default stays the N-site path so that the
    N = 1 rung and the per-spin star projection share one code path.
    """
    if sampler is None:
        # THE RULE: discrete only where a collective spin cannot be used. At
        # N = 1 there is nothing to fold, so the degree of freedom is a bare
        # spin-1/2 and dTWA is the right description of it. At N > 1 the coupling
        # here is collective, the N sites fold exactly into one spin of length
        # N/2 (`validate.check_collective_reduction`, 0.8 sigma), and continuous
        # sampling is what makes that identity exact -- a sum of N two-valued
        # variables is binomial, not Gaussian. Keying this on `collective` rather
        # than on N was a bug: `figure2.py` never passes the flag, so the N = 30
        # panel silently took the discrete path the rule excludes.
        sampler = "discrete" if model.N == 1 else "continuous"
    if sampler not in ("continuous", "discrete"):
        raise ValueError(f"sampler must be 'continuous' or 'discrete', got {sampler!r}")
    if sampler == "discrete" and collective:
        raise ValueError(
            "discrete sampling is defined for spin-1/2 only, so it cannot draw the "
            "collective spin of length N/2; higher spins need SU(N) sampling.")
    k_spin, k_cav = jax.random.split(key)
    if collective:
        direction = jnp.array([[1.0, 0.0, 0.0]], dtype=REAL)
        length = 0.5 * model.N
    else:
        direction = jnp.tile(jnp.array([1.0, 0.0, 0.0], dtype=REAL), (model.N, 1))
        length = 0.5
    state = {"spin": (
        twax.spin_discrete(k_spin, n_traj, direction, units="spin")
        if sampler == "discrete"
        else twax.spin_continuous(k_spin, n_traj, direction, spin=length))}
    if cavity:
        state["cavity"] = twax.boson_continuous(k_cav, n_traj, 0.0)
    return state


def observables(model: Rabi | None = None, collective: bool = False):
    """``<sigma^a>`` per atom, i.e. twice the mean spin component.

    On the collective path the single site already carries ``S_tot``, so the mean
    over sites is ``S^a_tot`` rather than ``S^a_tot / N`` and the scale is ``2/N``.
    """
    scale = 2.0 / model.N if collective else 2.0
    return {
        "sx": lambda z: scale * jnp.mean(z["spin"][..., 0]),
        "sy": lambda z: scale * jnp.mean(z["spin"][..., 1]),
        "sz": lambda z: scale * jnp.mean(z["spin"][..., 2]),
    }
