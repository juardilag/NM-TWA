r"""Dicke model with ONE colored, non-Markovian bath, and the quantum FDR it obeys.

    H = w a^dag a + Delta S^z_tot + (g/sqrt N)(a + a^dag) S^x_tot  +  H_bath

The bath is sub-Ohmic, ``J(w) = alpha w_c^{1-s} w^s e^{-w/w_c}`` with ``s = 1/2``,
at temperature ``T``, and it is attached in exactly one of two places:

``"spin"``    to the collective spin, ``A = S^x_tot / sqrt(N)``  -- paper Fig. 4
``"cavity"``  to the cavity quadrature, ``A = a + a^dag``        -- App. D checks

There is no Markovian loss anywhere: whatever thermalises the system has memory,
and the question the figures ask is whether the *quantum* fluctuation--dissipation
relation

    chi''_A(w) / S_A(w) = tanh(w / 2T)

comes back out of a truncated-Wigner trajectory ensemble that was never told
about it. Nothing in the sampling, the drift or the noise imposes it; the noise
is coloured by ``coth(w/2T) J(w)`` and the memory kernel by the same ``J``, and
whether their *ratio in the interacting steady state* is the quantum ``tanh`` is
an output.

Measured at three waiting times ``t_p`` after a quench, so the panels show the
approach: two non-stationary curves below ``tanh`` and one equilibrated curve on
it.

Why the same file serves both figures
-------------------------------------
Only `Case.where` differs. The drift, the kick, the estimator, the Z2 handling
and the plotting are shared, and the physics contrast the two figures draw --
a bath on the *linear* cavity versus a bath on the *nonlinear* collective spin --
is only legible if everything else is provably identical.

The kick lives in the drift
---------------------------
``twax.reduce.response`` differences two runs; the perturbation itself is the
model's business. It cannot be applied by restarting from the state at ``t_p``,
because the memory convolution needs the history *before* ``t_p`` -- a restart
would silently measure the response of a system whose bath switched on at the
kick. So the kick is a rectangular pulse inside `drift`, of width
``KICK_STEPS * dt`` and unit area, and ``epsilon`` rides in through ``args`` so
the kicked and reference runs share one compilation and one PRNG key.

The area is *exactly* ``epsilon`` under Heun, for any pulse width: the stepper's
trapezoid gives the indicator's ``KICK_STEPS`` interior points weight ``dt`` and
its two ends weight ``dt/2``. A one-step delta would too, but a five-step pulse
is short against every timescale here (``0.1`` against ``w_0 = 1``) and does not
lean on the stepper's behaviour within a single step.

Being short is not enough, though, and this is the subtlety that cost the most
here: what a finite pulse measures is ``chi * p``, whose phase rotates the large
reactive ``chi'`` into the small absorptive ``chi''``. `spectra` divides ``p~``
back out -- exactly, since ``p`` is known -- and the note there records what the
uncorrected ratio looked like, because it looked like physics.

Z2, and why the broken phase is not a special case here
--------------------------------------------------------
The superradiant phase breaks ``(a, S^x) -> (-a, -S^x)``, and an ensemble split
between the two wells destroys the measurement: ``C`` picks up the *inter-well*
variance ``d^2``, tens of times the intra-well one, at zero frequency, with no
counterpart in ``chi``. The reference implementation fought this with sign folds
and post-selection, and the treatments disagreed.

Two things remove the problem rather than estimating around it.

1. **The initial condition already picks a well.** The spins start on the equator
   along ``+x``, which *is* the order-parameter axis, so every trajectory begins
   deep in the ``+`` basin. Nothing needs selecting; a symmetry-broken phase's FDR
   is a property of one ergodic component, and this prepares one.
2. **N is free, so raise it.** The barrier between the wells grows with ``N``
   while the temperature does not, so the thermal hop rate falls exponentially.
   `initial_state` uses the collective reduction of `results_A/dicke.py` -- one
   spin of length ``N/2`` in place of ``N`` of length ``1/2``, exact for a common
   field and continuous sampling -- so ``N = 64`` costs exactly what ``N = 16``
   costs. `hop_fraction` reports how many trajectories crossed anyway, and it is
   an output of every run, not an assumption.

The bath's ``scale = 1/sqrt(N)`` on the spin coupling is what makes that ``N``
sweep mean something: it holds the damping of the *intensive* spin fixed as ``N``
grows, the same way ``g/sqrt(N)`` holds the cavity coupling fixed. It rescales
the kernel and the noise together (`twax.bath.spin`'s ``scale``), so it cannot break
the very relation being measured -- unlike an ad-hoc rescaling of the noise
alone.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

import twax
from twax import REAL

# Pulse width in integrator steps. See the module docstring: the area is exactly
# `epsilon` for any value, and 5 steps = 0.1 time units is short against w_0 = 1.
KICK_STEPS = 5

# probe -> (spin component index kicked, or None for the cavity), LaTeX name.
# The third entry of the cavity pair says which quadrature. ``a_x`` is the one
# the bath couples to; ``a_y`` is its conjugate, and in the broken phase it is
# the better probe for the same reasons ``sigma^y`` beats ``sigma^x`` there:
# ``a_x`` IS the order parameter, so it carries a mean of -16 that every response
# has to be extracted from as a 0.1% difference, and it is the slow direction
# (relaxation 906 against 57). ``<a_y> = 0`` by symmetry, it is transverse, and
# it relaxes on the fast polariton timescale.
PROBES = {"sx": (0, r"\sigma^x"), "sy": (1, r"\sigma^y"), "sz": (2, r"\sigma^z"),
          "cavity": (None, "a_x"), "cavity_y": ("y", "a_y")}


@dataclass(frozen=True)
class Case:
    """One panel's worth of parameters.

    Attributes:
        where: ``"spin"`` or ``"cavity"`` -- which one the bath is attached to.
            The only difference between the two figures.
        probe: Which observable the FDR is measured on: ``"sz"`` (``<sigma^z>``),
            ``"sx"`` (``<sigma^x>``) or ``"cavity"`` (``a_x``). Default ``"sz"``.

            Not the same choice as ``where``, and the reason is measured.
            **``"sx"`` cannot measure the broken phase.** There the collective
            spin locks nearly along ``x``, so a field along ``x`` exerts almost no
            torque: ``chi_{sigma^x sigma^x}`` is second order in the tilt while
            ``sigma^x``'s own fluctuations are not, and the ratio becomes
            small-over-smaller. At ``g = 1.6`` with a clean single well and
            ``S_max = 0.16`` every band scattered between -5 and +8. In the normal
            phase ``"sx"`` is fine (``tanh`` to a couple of percent from
            ``w = 0.02`` to 1.75), so this is a broken-phase constraint.

            ``"sz"`` is the one that works in both, and for the same reason
            spelled the other way round: ``z`` is transverse to the order
            parameter *and* to the coupling axis, so it neither freezes out nor
            aligns with the kick.
        axis: Spin component the bath couples to, when ``where = "spin"``.
            Default ``"x"``, the collective-dephasing channel of the Dicke
            coupling itself.
        N: Atom number. Free, thanks to the collective reduction; raise it to
            suppress Z2 hopping in the broken phase.
        w: Cavity frequency, the unit of everything.
        Delta: Atomic splitting.
        g: Collective coupling. ``g_crit = sqrt(w Delta) = 1`` here, so 0.4 is the
            normal phase and 2.0 the superradiant one.
        alpha: Bath coupling.
        s: Bath exponent. 1/2, sub-Ohmic, for both figures.
        omega_c: Bath cutoff.
        T: Bath temperature. The ``tanh(w/2T)`` the panels are tested against.
    """

    where: str = "spin"
    N: int = 64
    w: float = 1.0
    Delta: float = 1.0
    g: float = 0.4
    alpha: float = 0.1
    s: float = 0.5
    omega_c: float = 1.0
    # THE CONTROL. False is the physical bath: S_xi = gamma coth(w/2T), the quantum
    # FDT, which is what every production run uses. True keeps the SAME dissipation
    # -- the identical Sigma^R, built by the identical quadrature -- and replaces the
    # fluctuation half by its classical limit, S_xi = gamma (2T/w). That is the one
    # substitution `coth(w/2T) -> 2T/w`, and it is the whole difference between a
    # bath that carries zero-point fluctuations and one that does not.
    #
    # It exists because the FDR figure is otherwise all agreement, and agreement with
    # tanh is weaker evidence than it looks: the dt = 0.02 runs satisfied the FDR
    # beautifully at T_eff = 0.6358 instead of 0.6, i.e. a one-parameter fit absorbs a
    # 6 % temperature error and the relation still holds. What distinguishes "TWA
    # propagates the bath's quantum fluctuations correctly" from "the estimator
    # returns tanh whatever you feed it" is running the SAME code with a bath that
    # must give the classical answer, and getting the classical answer.
    #
    # The two baths are IDENTICAL below w ~ 2T -- coth(w/2T) -> 2T/w is the same
    # limit -- and separate only above it. That is not a weakness of the control, it
    # is the check: the classical points must lie ON the quantum ones at small w/2T
    # and peel away at large w/2T. A control that differed everywhere would be broken.
    classical: bool = False
    noiseless: bool = False      # diagnostic: same kernel, no bath noise
    # AD HOC, NOT PHYSICAL (2026-11-06, ccr_leak.sbatch). (w_lo, w_hi, c): multiply
    # the noise spectrum by c inside |w| in [w_lo, w_hi] (smooth edges, width 0.03),
    # kernel untouched -- an adQTB-style test of whether rescaling the noise alone
    # can put the hot lower polariton back on tanh. Breaks the FDT of the bath.
    noise_factor: tuple = ()
    # DIAGNOSTIC (2026-11-07, ccr_diag.sbatch). Start at the superradiant mean-field
    # minimum, spins tilted to cos(theta) = w Delta / g^2 and the cavity at the matching
    # alpha, instead of along +x. The +x start sits ~0.06 N above that minimum at
    # g = 2, a quench energy that grows with N; this removes it.
    mf_start: bool = False
    # TEST (2026-11-11). Star-product correction of the bath memory for the collective
    # spin, per atom at the mean-field point: each spin-1/2 drops its own memory along
    # its coupling axis (twax.bath.spin field= overlap, precession about the
    # mean-field local field |h| = g^2/w), and with every atom at S/N the N per-atom
    # corrections add up to the collective overlap divided by N. Superradiant, where="spin" only.
    star: bool = False
    # TEST (2026-11-11). Gaussian (linearised) NM-TWA: drift and bath response
    # linearised about the mean-field minimum, no spin renormalisation. For linear
    # dynamics with an FDT bath the stationary state obeys the quantum FDR exactly
    # (Ford-Kac-Mazur), so any excess left in the full run comes from the nonlinear
    # coupling of the polaritons. Superradiant, where="spin" only.
    linear: bool = False
    # Static response of the bath, INT_0^mem Sigma^R dtau, in the mean-field point of the
    # linearised runs (set by run.py; 0 leaves the bath out, as in the f9_*_lin files).
    bath_static: float = 0.0
    T: float = 0.6
    probe: str = "sz"
    axis: str = "x"

    def __post_init__(self) -> None:
        if self.where not in ("spin", "cavity"):
            raise ValueError(f"where must be 'spin' or 'cavity', got {self.where!r}")
        if self.probe not in PROBES:
            raise ValueError(f"probe must be one of {sorted(PROBES)}, got {self.probe!r}")

    @property
    def g_crit(self) -> float:
        """``sqrt(w Delta)``, the mean-field superradiant point at zero loss."""
        return float((self.w * self.Delta) ** 0.5)

    @property
    def gN(self) -> float:
        """``g / sqrt(N)``, the coupling one atom feels."""
        return self.g / float(self.N) ** 0.5

    def at(self, **kw) -> "Case":
        """A copy with fields replaced."""
        return replace(self, **kw)

    def density(self):
        """``J(w) = alpha w_c^{1-s} w^s exp(-w/w_c)``, sub-Ohmic at ``s < 1``."""
        return twax.ohmic(self.alpha, s=self.s, omega_c=self.omega_c)

    def bath(self, mem_time: float) -> twax.Bath:
        r"""The one bath in the problem, on the spin or on the cavity.

        Non-RWA in both cases: ``A`` is a real observable (a spin component, or a
        quadrature), so the noise is real and ``chi''`` is the odd absorptive part
        -- which is what `twax.reduce.susceptibility(rwa=False)` returns and what
        pairs with ``coth`` in the FDT being tested.

        Args:
            mem_time: Longest lag the convolution will read, only used to size the
                frequency quadrature. The sub-Ohmic kernel decays as
                ``tau^{-(1+s)}``, so ``domega * mem_time << 1`` is the binding
                constraint and ``n_omega`` has to grow with the memory window.
        """
        coupling = (
            twax.bath.spin(self.axis, "spin", collective=True, scale=self.N**-0.5)
            if self.where == "spin"
            else twax.bath.quadrature("cavity")
        )
        omega_max = 30.0 * self.omega_c
        # domega * mem_time <= 0.01: the midpoint rule on an oscillatory integrand
        # (twax warns below this). Runs once per case, so buy the margin.
        n_omega = int(max(20_000, 100.0 * omega_max * mem_time))
        thermal = twax.Bath(
            coupling,
            self.density(),
            T=self.T,
            rwa=False,
            omega_max=omega_max,
            n_omega=n_omega,
        )
        if self.star or self.linear:
            assert self.where == "spin" and self.g > self.g_crit
            S0, _ = mf_point(self)
            coupling = twax.bath.spin(self.axis, "spin", collective=True, scale=self.N**-0.5)
        if self.star:
            sin2, Om = float((2 * S0[0] / self.N) ** 2), self.g**2 / self.w
            overlap = lambda tau: (jnp.cos(Om * tau) + (1 - jnp.cos(Om * tau)) * sin2) / self.N
            coupling = replace(coupling, self_overlap=overlap)
        if self.linear:
            # A(z) is linear already; the response force * (e_x x S) is replaced by
            # force x S0 + F0 x (S - S0), F0 = -A0 INT Sigma^R the static memory force.
            ker = twax.Bath(coupling, self.density(), T=self.T, rwa=False,
                              omega_max=omega_max, n_omega=n_omega)
            tau = jnp.arange(0.0, mem_time, 0.01)
            F0 = -float(S0[0] * self.N**-0.5) * float(jnp.trapezoid(twax.bath.retarded_kernel(tau, ker, omega_max, n_omega), tau))
            ex, s0, sc = jnp.eye(3, dtype=REAL)[0], jnp.asarray(S0, dtype=REAL), self.N**-0.5
            obs = coupling.observable

            def response(z, force):
                S = z["spin"]
                dS = jnp.cross(sc * jnp.asarray(force, dtype=REAL)[..., None] * ex, s0) + jnp.cross(sc * F0 * ex, S - s0)
                return {**z, "cavity": jnp.zeros_like(z["cavity"]), "spin": dS}
            coupling = twax.bath.Coupling(obs, response, name="linear spin(x)")
        if self.star or self.linear:
            thermal = twax.Bath(coupling, self.density(), T=self.T, rwa=False,
                                  omega_max=omega_max, n_omega=n_omega)
        if not (self.classical or self.noiseless or self.noise_factor):
            return thermal
        # The (kernel, noise_spectrum) pair is twax's documented escape hatch from
        # FDT. The kernel DELEGATES to the thermal bath's own quadrature rather than
        # re-deriving anything, so the dissipation is not merely equivalent to the
        # production bath's, it is the same code path with the same nodes. Only the
        # noise differs.
        def kernel(tau):
            return twax.bath.retarded_kernel(tau, thermal, omega_max, n_omega)

        def noise_spectrum(omega):
            w = jnp.asarray(omega, dtype=REAL)
            # gamma is odd and 2T/w is odd, so the product is even -- the same parity
            # gamma*coth has, which is what makes it a legal two-sided spectrum. The
            # pole at w = 0 is the one coth has too (coth(x) -> 1/x), and the
            # quadrature nodes are midpoints that skip zero; the guard is for callers
            # that do not.
            safe = jnp.where(jnp.abs(w) < 1e-12, jnp.sign(w + 1e-30) * 1e-12, w)
            if self.classical or self.noiseless:
                base = twax.bath.gamma(w, thermal) * (2.0 * self.T / safe) * (0.0 if self.noiseless else 1.0)
            else:
                base = twax.bath.noise_psd(w, thermal)
            if self.noise_factor:
                lo, hi, c = self.noise_factor
                band = 0.5 * (jnp.tanh((jnp.abs(w) - lo) / 0.03) - jnp.tanh((jnp.abs(w) - hi) / 0.03))
                base = base * (1.0 - (1.0 - c) * band)
            return base

        return twax.Bath(
            coupling,
            kernel=kernel,
            noise_spectrum=noise_spectrum,
            T=self.T,
            rwa=False,
            omega_max=omega_max,
            n_omega=n_omega,
        )


# ---------------------------------------------------------------------------
# The observable, once
# ---------------------------------------------------------------------------


def observable(case: Case):
    r"""``A(z)``: the thing correlated, kicked, and plotted.

    ``2 S^x_tot / N = <sigma^x>`` for the spin bath, ``a + a^dag`` for the cavity
    one -- in each case the variable the bath couples to, which is the only choice
    for which ``chi''_A / S_A`` is a fluctuation--dissipation ratio at all.

    The overall normalisation is free: ``C`` and ``chi`` are both quadratic in
    ``A``, so it cancels from the ratio. It is fixed here only so the inset's
    ``<A>(t)`` is an intensive number in the spin case.
    """
    component, _ = PROBES[case.probe]
    if component is None:
        return lambda z: 2.0 * jnp.real(z["cavity"])
    if component == "y":
        return lambda z: 2.0 * jnp.imag(z["cavity"])
    scale = 2.0 / case.N
    return lambda z: scale * jnp.sum(z["spin"][..., component])


def label(case: Case) -> str:
    """LaTeX name of ``A``, for axis labels."""
    return PROBES[case.probe][1]


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------


def drift(case: Case, dt: float, t_kick: float, *, step: bool = False):
    r"""Closed equations of motion, plus the impulsive kick conjugate to ``A``.

    ::

        da/dt   = -i w a - i g_N S^x_tot         [+ i eps p(t)  for probe="cavity"]
        dS/dt   = B x S,   B = (2 g_N Re a, 0, Delta)
                                  [- (2 eps p(t) / N) e_probe  for a spin probe]

    with ``p(t)`` the unit-area rectangle of `KICK_STEPS` steps starting at
    ``t_kick``. Each extra term is ``H_pert = -eps p(t) A`` for that case's own
    ``A`` -- ``e_probe`` is ``e_x`` or ``e_z`` to match `PROBES` -- which is what
    makes the measured difference a Kubo response to ``A`` and not to something
    merely proportional to it. No damping appears here: the bath supplies its own,
    together with the noise that must accompany it.

    Args:
        case: Parameters.
        dt: Integrator step; sets the pulse height.
        t_kick: When the pulse starts.

    Returns:
        ``(t, z, eps) -> dz/dt``. ``eps`` is the traced ``args``, so the kicked
        and reference runs are one compilation.
    """
    w, Delta, gN, N = case.w, case.Delta, case.gN, case.N
    width = KICK_STEPS * dt
    height = 1.0 / width
    # Half-step margins: the indicator must be true at exactly the grid points
    # t_kick .. t_kick + (KICK_STEPS-1) dt and false at t_kick + KICK_STEPS dt.
    lo, hi = t_kick - 0.5 * dt, t_kick + width - 0.5 * dt
    if step:
        # Field switched on at t_kick and HELD. The difference in <A> is then the
        # integrated response chi(t, t_p) = INT_{t_p}^{t} R(t,s) ds directly, with
        # no transform and no deconvolution -- there is no pulse shape to divide
        # out, so `pulse_transform` plays no part in the parametric plot. This is
        # the response the FDT relates to C(t, t_p) in the time domain, and it is
        # a different measurement from the impulse used for chi''(w), not a
        # reprocessing of it.
        height, hi = 1.0, jnp.inf
    # The kick is conjugate to what is MEASURED, not to what the bath touches.
    component, _ = PROBES[case.probe]
    quadrature = component in (None, "y")
    e_probe = None if quadrature else jnp.eye(3, dtype=REAL)[component]
    # H_pert = -eps p(t) A with da/dt = -i dH/da*. For A = a + a* that is +i eps;
    # for A = -i(a - a*) it is -eps. The two quadratures are kicked along
    # perpendicular directions in the complex plane, which is the whole point.
    push = (-1.0 + 0j) if component == "y" else 1j

    def precession(t, z, eps):
        pulse = eps * jnp.where((t > lo) & (t < hi), height, 0.0)
        a, spins = z["cavity"], z["spin"]
        Sx_tot = jnp.sum(spins[..., 0])
        field = jnp.stack([
            2.0 * gN * jnp.real(a),
            jnp.zeros((), dtype=REAL),
            jnp.asarray(Delta, dtype=REAL),
        ])
        da = -1j * w * a - 1j * gN * Sx_tot
        if e_probe is None:
            da = da + push * pulse
        else:
            field = field - (2.0 / N) * pulse * e_probe
        return {"cavity": da, "spin": jnp.broadcast_to(field, spins.shape)}

    def f(t, z, eps):
        dz = precession(t, z, eps)
        return {**dz, "spin": jnp.cross(dz["spin"], z["spin"])}

    # The precession field itself (and the cavity velocity), for the rotation stepper of twax.solve (App. D).
    # The linearized equations below do not rotate the spin; run.py integrates them with Heun.
    f.field = precession

    if case.linear:
        S0, a0 = mf_point(case)
        z0 = {"cavity": jnp.asarray(a0, dtype=jnp.complex128 if REAL == jnp.float64 else jnp.complex64),
              "spin": jnp.asarray(S0, dtype=REAL)[None]}
        full = f

        def f(t, z, eps):                                    # f(z0) + J (z - z0), pulse kept at z0
            dz = jax.tree.map(lambda x, y: x - y.reshape(x.shape), z, z0)
            z0b = jax.tree.map(lambda x, y: y.reshape(x.shape), z, z0)
            return jax.tree.map(jnp.add, full(t, z0b, eps), jax.jvp(lambda zz: full(t, zz, 0.0), (z0b,), (dz,))[1])
    return f


def bath_static(case: Case, mem_time: float) -> float:
    """INT_0^mem_time Sigma^R(tau) dtau of the spin bath, with the same grid as ``F0`` in `Case.bath`."""
    plain = case.at(linear=False, star=False)
    b, om = plain.bath(mem_time), 30.0 * case.omega_c
    tau = jnp.arange(0.0, mem_time, 0.01)
    return float(jnp.trapezoid(twax.bath.retarded_kernel(tau, b, om, int(max(20_000, 100.0 * om * mem_time))), tau))


def mf_point(case: Case):
    """Superradiant mean-field minimum: collective spin S0 (length N/2) and cavity alpha0."""
    cos = 2.0 * case.Delta / (2.0 * case.g**2 / case.w + case.bath_static)
    sin = (1.0 - cos**2) ** 0.5
    return (0.5 * case.N * sin, 0.0, -0.5 * case.N * cos), -0.5 * case.g * case.N**0.5 / case.w * sin


def initial_state(key: jax.Array, case: Case, n_traj: int, *, displace: bool = True) -> dict:
    r"""Collective spin on the equator along ``+x``, cavity in the state that sustains.

    Continuous (Gaussian Wigner) sampling, and **one** spin of length ``N/2``
    rather than ``N`` of length ``1/2``. Every atom feels the same field here --
    the cavity coupling and the bath are both collective -- so the totals close
    among themselves, and a sum of ``N`` Gaussian tangent-plane samples has
    exactly the moments of the single long spin. `results_A/dicke.py`
    documents the reduction and the check behind it; the consequence here is that
    ``N`` is free, which is what lets the broken phase be pushed out of the
    hopping regime at no cost.

    Starting along ``+x`` is not neutral in the superradiant phase: ``x`` is the
    Z2 order-parameter axis, so this picks a side. On its own that is not enough,
    and the measurement that showed it is worth recording. With the cavity in
    *vacuum* the state carries the whole coupling energy, and at ``g = 2 g_c`` the
    transient is violent enough to scatter trajectories over the Z2 barrier into
    the other well: the ensemble came out split, ``<a_x> = -0.7`` against a
    per-trajectory ``|a_x| ~ 16``, and the connected ``C(0) = 296`` was almost
    entirely the *inter-well* variance. That is the failure the reference
    implementation met and fought with sign folds and post-selection; no estimator
    can undo it, because the two wells really are both populated.

    ``displace`` removes it at the source. The cavity is started in the coherent
    state its own equation would relax to at fixed spin,

        alpha_0 = -g_N S^x_tot / w = -g sqrt(N) / (2 w),

    so the initial condition sits *in* one well instead of above the barrier
    between them. It is still a product state and still a quench -- the spins are
    polarised along ``x``, which is nowhere near the thermal state, and the panels
    show them relaxing -- but the energy released is now the spin's alone. This
    also mildly gentles the normal phase, where ``alpha_0`` is small and the state
    it displaces to is close to vacuum anyway.

    `hop_fraction` then reports what is left, and at ``N = 64`` it is nothing.

    Args:
        key: PRNG key, split between the two sectors.
        case: Parameters.
        n_traj: Trajectories.
        displace: Start the cavity at ``alpha_0`` rather than in vacuum. Default
            True. ``False`` reproduces the split-ensemble failure above.
    """
    cavity_key, spin_key = jax.random.split(key)
    along_x = jnp.array([[1.0, 0.0, 0.0]], dtype=REAL)
    alpha0 = -0.5 * case.g * case.N**0.5 / case.w if displace else 0.0
    if case.mf_start and case.g > case.g_crit:
        cos = case.w * case.Delta / case.g**2
        sin = (1.0 - cos**2) ** 0.5
        along_x = jnp.array([[sin, 0.0, -cos]], dtype=REAL)
        alpha0 = alpha0 * sin
    return {
        "cavity": twax.boson_continuous(cavity_key, n_traj, alpha0),
        "spin": twax.spin_continuous(spin_key, n_traj, along_x, spin=0.5 * case.N),
    }


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------


def hop_fraction(states, case: Case) -> float:
    r"""Fraction of trajectories sitting in the *minority* Z2 well over the window.

    The single number that says whether the broken-phase panel is a measurement.
    ``0`` means the whole ensemble is in one well, so the connected correlator is
    measuring intra-well fluctuations -- which is what an FDR is a statement
    about. Anything appreciable means ``S`` is carrying inter-well variance at
    zero frequency with no counterpart in ``chi``, and the low-``w`` end is
    reporting the splitting rather than the state.

    Each trajectory is assigned to a well by the *sign of its time-averaged* order
    parameter, not by a sign change: an ensemble that splits during the quench and
    then stays put never changes sign, so a hopping test alone calls it clean.
    That is exactly the failure `initial_state` documents, and it read ``0.000``
    on the sign-change test while the ensemble was in fact half in each well.

    Reported, never corrected for. Post-selecting on it is the estimator choice
    that made the reference implementation's treatments disagree with each other;
    the fix belongs in the initial condition and in ``N``, not here.

    **Always measured on the order parameter ``S^x_tot``, never on the probe.**
    An earlier version used ``observable(case)``, which follows ``probe`` -- and
    with ``probe="sy"`` that is a quantity whose time average is zero by symmetry
    in *both* wells, so the test returned ~0.5 whatever the ensemble was doing.
    It reported 0.453 on runs whose Z2 state was entirely unknown. The Z2 sector
    is a property of the state, so the diagnostic has to name the operator that
    labels it rather than inherit whatever is being probed.
    """
    order = lambda z: jnp.sum(z["spin"][..., 0])
    a = np.asarray(jax.vmap(jax.vmap(order))(states))
    side = np.sign(np.mean(a, axis=0))
    return float(min(np.mean(side > 0), np.mean(side < 0)))


def regularize(corr, eta: float, taper_frac: float = 0.5):
    r"""``C(tau) -> C(tau) e^{-(eta tau)^2/2} * Tukey(tau)``, before the transform.

    A record of finite length ``tau_max`` is a box in time and therefore a sinc in
    frequency, whose sidelobes go negative and put ``chi''`` below zero where it
    cannot be. Both factors here suppress that, and both must be applied to ``C``
    and ``chi`` *identically* or their ratio is no longer an FDR -- which is why
    this is one function called on both rather than an option on each transform.

    ``eta`` is a resolution, not a fudge: it broadens every feature by ``eta``, so
    it must be small against the linewidths and large against ``1/tau_max``. The
    two non-stationary curves are measured over a short window (they must be --
    an aging state observed for longer than its aging time is not a state) and so
    need a larger ``eta`` than the equilibrium curve. Both are reported per curve.

    **The regulator is GAUSSIAN, and the exponential it replaced was the largest
    systematic in both figures.** ``e^{-eta tau}`` transforms to a *Lorentzian*
    kernel, whose tails fall only as ``1/dw^2``, so it carries weight from the
    spectral peak -- which sits at a different ``tanh(w/2T)`` -- into every
    frequency where ``S`` is small. That is not a small effect: it produced an
    additive error in ``chi''`` of ``b = -0.175 eta`` and a uniform offset
    ``a = -eta``, both linear in ``eta`` to a few percent over a 12x range, and it
    accounted for the whole of what used to be reported as two separate puzzles --
    the antiresonance dip and the high-frequency fall-off.

    A Gaussian has the same nominal width and tails that die as
    ``exp(-dw^2/2 eta^2)``. Measured on the ``g = 0`` control, where the answer is
    exactly ``tanh``, at ``eta = 3e-3``:

        kernel        offset a    floor b     rms dev   chi'' < 0
        Lorentzian     -0.0034    -5.4e-4      0.0087       0%
        Gaussian       -0.0003    +9.1e-5      0.0042       0%

    and at the normal phase's antiresonance the deviation goes from ``-0.180`` to
    ``-0.014``, becoming ``eta``-independent as it must once the tails stop
    contributing. The Tukey taper, not the exponential, is what keeps ``chi''``
    from going negative -- it still does, at 0% either way.

    One thing to know about the change: an exponential window commutes with the
    pulse deconvolution exactly (it shifts the transform variable), a Gaussian does
    not. It does not matter here, because ``p~`` varies on the scale
    ``1/(KICK_STEPS dt) ~ 10`` while ``eta ~ 3e-3`` -- and if it did matter the
    ``g = 0`` control would have got worse instead of twice better.

    Ruled out as sources of that floor before the regulator was found, each by
    measurement rather than argument: the lag grid (``d_tau`` 0.2 -> 0.1 moved
    ``b`` by 4%), the integrator step (``dt`` 0.02 -> 0.01 left ``b`` alone and cut
    only the ``O(dt)`` part of ``a``), the kick width (``KICK_STEPS`` 5 -> 2, 2%),
    the ensemble size (16k vs 40k), the Tukey fraction (0.25/0.5/1.0) and the
    record length.

    Args:
        corr: A `twax.reduce.Correlation`.
        eta: Exponential regulator.
        taper_frac: Fraction of the record over which the Tukey window falls to
            zero at the far end. Default 0.5.

    Returns:
        A `twax.reduce.Correlation` on the same lags.
    """
    tau = corr.lags
    x = jnp.clip((tau - (1.0 - taper_frac) * tau[-1]) / (taper_frac * tau[-1]), 0.0, 1.0)
    window = 0.5 * (1.0 + jnp.cos(jnp.pi * x))
    return corr._replace(
        values=corr.values * jnp.exp(-0.5 * (eta * tau) ** 2) * window)


def pulse_transform(omega, dt: float):
    r"""``p~(w)``, the transform of the unit-area kick the integrator really applied.

    Heun evaluates the drift at both ends of each step and averages, so the
    indicator of `KICK_STEPS` steps is *trapezoid*-weighted: it ramps up over one
    step, sits flat for ``KICK_STEPS - 1``, and ramps down over one. That is a
    rectangle of width ``KICK_STEPS dt`` convolved with one of width ``dt``, so

        p~(w) = e^{i w (K-1) dt / 2} sinc(w K dt / 2) sinc(w dt / 2)

    with the centroid ``(K-1) dt / 2`` past the nominal kick time.
    """
    x = np.asarray(omega, dtype=float)
    sinc = lambda y: np.sinc(y / np.pi)          # np.sinc is the normalised one
    return (np.exp(1j * x * (KICK_STEPS - 1) * dt / 2)
            * sinc(x * KICK_STEPS * dt / 2) * sinc(x * dt / 2))


def spectra(corr, chi_t, omega, *, eta: float, dt: float):
    r"""``S(w)`` and ``chi''(w)`` from the two time-domain objects, one regulator.

    ``A`` is real in both cases, so ``chi''`` is the odd absorptive part
    ``Im INT_0^inf e^{i w tau} chi(tau) d tau`` -- `twax.reduce.susceptibility`'s
    ``rwa=False`` branch. Taking the RWA one instead gives a dispersive curve that
    passes through zero at resonance, and the ratio diverges exactly where it
    should be cleanest.

    The connected correlator is the right one even in the normal phase (``<A>``
    rings through zero rather than sitting at it), and the only possible one in
    the broken phase, where ``<A>`` is the order parameter.

    **The kick is deconvolved, and this is not a refinement.** The measured
    response is ``chi * p``, not ``chi``: the pulse has width ``KICK_STEPS dt``, so
    its transform carries a phase ``w (K-1) dt / 2``, and taking ``Im`` of the
    product rotates a slice of the *reactive* ``chi'`` into ``chi''``,

        chi''_measured  ~  chi'' + (w (K-1) dt / 2) chi' .

    Off resonance ``chi'`` is far larger than ``chi''``, so the contamination is
    not small: measured on the exactly-solvable ``g = 0`` cavity (a linear
    oscillator in a thermal sub-Ohmic bath, where TWA is exact and the ratio must
    be ``tanh(w/2T)`` identically), it put the ratio 9-17% *above* ``tanh`` through
    the mid band, then dragged it *below* above resonance where ``chi'`` changes
    sign, and sent it to -16 in the far tail. It looks exactly like a physical
    breakdown of the FDR, and it survives every check on ``eta``, the taper, the
    lag window, the waiting time and the initial temperature -- all of which were
    run before the cause was found.

    Dividing by ``p~`` is exact, not a correction: ``p`` is known in closed form
    and ``chi`` is causal, so the one-sided transform factorises. Restoring it puts
    the ``g = 0`` ratio on ``tanh`` to within Monte-Carlo noise from ``w = 0.02``
    to ``w = 1.4``, and keeps it at 0.8-1.0 out to ``w = 3`` where ``S`` has fallen
    three decades below its peak.

    Args:
        corr: Connected ``C(tau)``.
        chi_t: Measured response ``(chi * p)(tau)``, lags from the nominal kick.
        omega: Frequency grid.
        eta: Regulator, applied to both (see `regularize`).
        dt: Integrator step, needed for ``p~``.

    Returns:
        ``(S, chi'')`` as numpy arrays on ``omega``.
    """
    from twax import reduce as red

    S = red.spectrum(regularize(corr, eta), omega)
    smoothed = regularize(chi_t, eta)
    # Both parts of the same causal transform, so the phase can be undone.
    real = red.susceptibility(smoothed, omega, rwa=True).values
    imag = red.susceptibility(smoothed, omega, rwa=False).values
    causal = np.asarray(real) + 1j * np.asarray(imag)
    return np.asarray(S.values), np.imag(causal / pulse_transform(omega, dt))
