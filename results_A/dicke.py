r"""Non-Markovian driven Dicke model, written against twax.

The model of Lundgren, Gorshkov and Maghrebi (arXiv:1910.04319): a lossy cavity
mode driven through a collective coupling to N atoms, the atoms in turn coupled
to a sub-Ohmic bath with memory. Approaching the superradiant transition from
below, the steady-state photon number diverges as

    <a^dag a> ~ delta^{-nu},    delta = 1 - y/y_c,    nu = min(1, 2 - 1/s)

and the exponent is *anomalous* -- set by the bath exponent s rather than by
mean-field counting -- only in the corner where the memory bath is present and
T = 0. Temperature, or removing the memory, collapses it to nu = 1.

Unlike a Holstein-Primakoff treatment this keeps N real spin-1/2 vectors and
lets the bath act on them as an exact SU(2) rotation, so it stays valid at any
polarisation rather than only near the fully-polarised pole. That is what makes
the finite-size rounding physical rather than an artefact of a boson clipped by
sqrt(1 - |b|^2/N).

Everything model-specific lives here: the drift
is derived by hand, the bath's response is supplied by hand, and twax provides
the kernel, the coloured noise, the memory convolution and the stepper.

Conventions, mapped once
------------------------
twax and the paper state the same physics with different
bookkeeping, so the translation is fixed here and nowhere else:

* **Cavity damping.** The paper writes ``da/dt = -(i Delta + kappa) a``, i.e.
  ``kappa`` is the *amplitude* rate. twax's Markovian bath damps the amplitude at
  ``kappa_twax / 2``, so ``kappa_twax = 2 kappa``. The vacuum noise then follows
  automatically: twax's diffusion ``kappa_twax (n + 1/2)`` is ``kappa`` at T = 0,
  which is the paper's ``<xi_a xi_a^*> = kappa delta``.
* **Memory kernel.** twax returns ``Sigma^R``; the paper's Langevin kernel is
  ``M(tau) = -i Sigma^R(tau)``. That factor is already inside twax's response
  convention (``annihilation`` applies ``-i`` to the force), so the coupling
  `twax.bath.spin_lowering` applies the same ``-i`` and the two agree with no further correction.
* **Noise normalisation.** Both use ``S_xi(w) = pi J(w) coth((w - mu)/2T)``, so
  the spectral density is passed through unchanged.
* **The collective variable.** The bath couples to ``S^- = Sx_tot - i Sy_tot``,
  which precesses at ``-omega_z`` like the HP boson it replaces. Its Langevin
  equation carries ``sqrt(N) xi`` against an unscaled memory kernel -- the two do
  not share a factor, so the coupling observable is ``S^-/sqrt(N)`` and the
  response multiplies by ``sqrt(N)``. Getting this backwards breaks
  fluctuation--dissipation rather than merely rescaling anything.

The ``S^-`` and not ``S^+`` choice is load-bearing: ``S^+`` precesses the other
way, so feeding it a kernel calibrated for ``S^-`` turns the bath's dissipation
into gain. It is the same mirrored-correlator failure `twax.reduce` warns about,
in a different guise.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

import twax
from twax.backend import COMPLEX, REAL


@dataclass(frozen=True)
class Dicke:
    """Parameters of the driven Dicke model, in the paper's own units.

    Attributes:
        Delta: Cavity detuning in the rotating frame.
        omega_z: Atomic splitting.
        kappa: Cavity *amplitude* loss rate (halved on the way into twax).
        y: Atom--photon drive strength. The transition is at `y_c`.
        gamma: Overall scale of the atomic bath's spectral density.
        s: Bath exponent. ``s < 1`` is sub-Ohmic, where the anomalous exponent
            lives; ``s >= 1`` gives the mean-field value.
        omega_M: Lorentzian cutoff of the atomic bath.
        T: Atomic bath temperature. Any ``T > 0`` collapses the exponent to 1.
        mu: Chemical potential of the RWA bath, in the noise only.
        N: Number of atoms.
    """

    Delta: float = 2.0
    omega_z: float = 1.0
    kappa: float = 0.5
    y: float = 1.0
    gamma: float = 0.1
    s: float = 0.7
    omega_M: float = 2.0
    T: float = 0.0
    mu: float = 0.0
    N: int = 10_000

    @property
    def y_c(self) -> float:
        """Critical drive, ``sqrt((Delta^2 + kappa^2) omega_z / Delta)``.

        Bath-independent by construction -- the counter-term in `counter_term`
        removes the bath's static frequency shift, which is what keeps the
        transition at the mean-field value and makes ``delta`` mean the same
        thing across all four bath configurations.
        """
        return float(jnp.sqrt((self.Delta**2 + self.kappa**2) / self.Delta * self.omega_z))

    def at_delta(self, delta: float) -> "Dicke":
        """The same model at fractional distance ``delta = 1 - y/y_c`` below y_c."""
        return Dicke(**{**self.__dict__, "y": (1.0 - delta) * self.y_c})

    def density(self):
        r"""``rho(w) = gamma (w/omega_z)^s / (1 + (w/omega_M)^2)``.

        A Lorentzian cutoff rather than twax's built-in exponential one, so it is
        written out here. `twax.bath.Spectrum` is just a callable, which is the
        reason a new bath shape needs no library change.
        """
        gamma, s, wz, wM = self.gamma, self.s, self.omega_z, self.omega_M

        def J(omega: jax.Array) -> jax.Array:
            w = jnp.abs(jnp.asarray(omega, dtype=REAL))
            return gamma * (w / wz) ** s / (1.0 + (w / wM) ** 2)

        return J

    def cavity_bath(self) -> twax.Bath:
        """The Markovian cavity loss, as a flat-spectrum RWA bath at T = 0."""
        return twax.Bath(
            twax.bath.annihilation("cavity"),
            twax.flat(2.0 * self.kappa),  # twax damps at kappa_twax/2
            T=0.0,
            rwa=True,
            markovian=True,
            omega0=self.Delta,
        )

    def atomic_bath(self, omega_max: float, n_omega: int) -> twax.Bath:
        """The coloured, non-Markovian bath the atoms see."""
        return twax.Bath(
            # sqrt(N): the density is calibrated for the HP mode b, and
            # S^- = sqrt(N) b. See twax.bath.spin_lowering.
            twax.bath.spin_lowering("spin", scale=jnp.sqrt(float(self.N))),
            self.density(),
            T=self.T,
            rwa=True,
            markovian=False,
            mu=self.mu,
            omega_max=omega_max,
            n_omega=n_omega,
        )


def counter_term(model: Dicke, n_omega: int = 200_000,
                 omega_max: float = 400.0) -> complex:
    r"""``M~(0) = pi J(0) - i P INT J(w)/w dw``, the bath's static self-energy.

    Added back into the drift so the bath does not renormalise ``omega_z``. That
    is what holds the critical point at its mean-field value, so ``delta``
    measures the same distance in all four bath configurations and the four
    exponents can be read off one axis. twax deliberately does not subtract this
    itself -- `twax.bath` treats the kernel's static part as the bath's physical
    reactive response -- so a model that wants it removed removes it here.

    **In frequency, not by summing the time-domain kernel.** The two agree only in
    the limit of an untruncated lag grid, and the error does not merely shrink the
    answer: ``Re M~(0) = pi J(0)`` is *exactly zero* for any ``J ~ w^s`` with
    ``s > 0``, so the counter-term is purely a frequency shift and carries no
    damping at all. Truncating the time integral at the memory time breaks that
    and leaks a spurious *damping* into the drift -- measured at ``tau_max = 15``,
    ``Re = +0.023`` against a physical ``pi J(omega_z) = 0.251``, i.e. a 9% error
    in the atomic linewidth, on top of 5% in the shift. The frequency form has no
    truncation, is one quadrature rather than one per run length, and cannot
    produce a non-zero real part by accident.

    ``J(w)/w ~ w^{s-1}`` is integrable at the origin for ``s > 0``, so the
    principal value is a regular integral and the midpoint grid below never lands
    on the singular point.

    Args:
        model: The parameters.
        n_omega: Quadrature nodes. Generous by default -- this runs once.
        omega_max: Upper limit; must sit well above ``omega_M``.

    Returns:
        Complex scalar, purely imaginary up to quadrature error.
    """
    J = model.density()
    domega = omega_max / n_omega
    omega = (jnp.arange(n_omega, dtype=REAL) + 0.5) * domega
    shift = jnp.sum(J(omega) / omega) * domega
    return complex(jnp.pi * J(jnp.asarray(0.0)) - 1j * shift)


def drift(model: Dicke, counter: complex):
    r"""The closed equations of motion, derived by hand.

    Cavity, with the loss supplied by its Markovian bath rather than here::

        da/dt = -i Delta a - i g_N Sx_tot,        g_N = y / sqrt(N)

    Spins, precessing under the coherent field plus the counter-term torque::

        dS_i/dt = B x S_i,   B = (2 g_N Re a + Bx_c, By_c, omega_z)

    where the counter-term enters exactly as the bath does, through the spin
    bracket of `twax.bath.spin_lowering`, because it is the static part of the same
    self-energy. In the ``shift`` convention below that bracket is the field
    ``-(2/N) (Im, Re, 0) shift``, independent of the polarisation.

    Args:
        model: The parameters.
        counter: ``M~(0)`` from `counter_term`.

    Returns:
        A drift ``(t, z, args) -> dz/dt`` on ``{"cavity": (), "spin": (N, 3)}``.
    """
    g_N = model.y / jnp.sqrt(jnp.asarray(model.N, dtype=REAL))
    Delta, omega_z = model.Delta, model.omega_z
    counter = jnp.asarray(counter, dtype=COMPLEX)
    # {S, A^*} with A = S^-/sqrt(N), in the shift convention: -2/N, for any S^z.
    bracket = -2.0 / jnp.asarray(model.N, dtype=REAL)

    def precession(t, z, args=None):
        a, spins = z["cavity"], z["spin"]
        total = jnp.sum(spins, axis=0)
        lowering = total[0] - 1j * total[1]

        shift = counter * lowering
        field = jnp.stack([
            2.0 * g_N * jnp.real(a) + bracket * jnp.imag(shift),
            bracket * jnp.real(shift),
            jnp.asarray(omega_z, dtype=REAL),
        ])
        return {
            "cavity": -1j * Delta * a - 1j * g_N * total[0],
            "spin": jnp.broadcast_to(field, spins.shape),
        }

    def f(t, z, args=None):
        dz = precession(t, z)
        return {**dz, "spin": jnp.cross(dz["spin"], z["spin"])}

    # The precession field itself (and the cavity velocity), for the rotation stepper of twax.solve (App. D).
    f.field = precession
    return f


def initial_state(key: jax.Array, model: Dicke, n_traj: int,
                  per_atom: bool = False) -> dict:
    r"""Vacuum cavity, atoms in the fully-polarised ground state ``S^z = -1/2``.

    Continuous (Gaussian) spin sampling rather than the discrete kind, for two
    reasons: the observable is a collective second moment near a critical point,
    where the discrete sampler's wrong fourth moment is not obviously harmless;
    and it is what makes the collective reduction below *exact* rather than
    asymptotic.

    One collective spin, not N of them
    ----------------------------------
    Both the cavity coupling and the bath coupling are collective, so **every atom
    feels the identical field** ``B``. Then

        dS_i/dt = B x S_i   for every i   =>   dS_tot/dt = B x S_tot

    is a *closed* equation, and `drift` and `twax.bath.spin_lowering` only ever read
    the totals. The N individual vectors carry no information that reaches any
    observable or any feedback: a common field rotates the whole configuration
    rigidly, so the relative orientations never change.

    The sampling closes the argument. `twax.spin_continuous` draws a Gaussian in
    the tangent plane and does **not** project back onto the sphere, so a sum of N
    of them is again exactly Gaussian, with mean ``N s n`` and transverse variance
    ``N s / 2``. A single spin of length ``N/2`` has precisely those moments -- so
    it is not an approximation to ``sum_i S_i``, it is the same distribution.

    Verified against the per-atom path at N = 200 and 2000: agreement to 0.00
    sigma, at a cost independent of N (21x faster already at N = 2000, and the
    ratio grows linearly with N). The consequence for this figure is the one that
    matters: **N becomes a free parameter**, entering only as the sphere radius
    ``N/2`` and the ``sqrt(N)`` coupling scale, so the finite-size fan costs no
    more than the smallest N in it.

    What this gives up, and it is not nothing:

    * a *fully* collective coupling is required -- per-atom disorder or an
      independent bath per atom breaks the common field and the reduction with it;
    * only collective observables remain accessible;
    * exactness needs continuous sampling. With `twax.spin_discrete` a sum of N
      two-point variables is binomial rather than Gaussian, so the equivalence
      degrades to a central-limit statement.

    It does *not* give up the reason for using real spins over Holstein-Primakoff:
    ``S_tot`` still moves on its exact sphere under an exact SU(2) rotation, valid
    at any polarisation, with no ``sqrt(1 - |b|^2/N)`` to clip.

    Args:
        key: PRNG key, split for the cavity and the spins.
        model: Parameters; only ``N`` is used.
        n_traj: Trajectories.
        per_atom: Sample N individual spins instead of the collective vector.
            Default False. Exists to *validate* the reduction, not to be run in
            production -- it costs a factor of N for an identical answer.

    Returns:
        ``{"cavity": (n_traj,), "spin": (n_traj, n_sites, 3)}`` with ``n_sites``
        either 1 or ``N``. The site axis is kept in the collective case so that
        the drift and the coupling need no special case.
    """
    cavity_key, spin_key = jax.random.split(key)
    down = jnp.array([0.0, 0.0, -1.0])

    if per_atom:
        direction, length = jnp.tile(down, (model.N, 1)), 0.5
    else:
        direction, length = down[None, :], 0.5 * model.N

    return {
        "cavity": twax.boson_continuous(cavity_key, n_traj),
        "spin": twax.spin_continuous(spin_key, n_traj, direction, spin=length),
    }
