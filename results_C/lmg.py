r"""LMG model, bath and NM-TWA equations of motion (`lmg.Case`, `lmg.Drift`).

The model of Sec. III C, with the paper's U written ``J`` (``J = 1``):

    H(t) = -(2J/N) (S^z)^2 - 2 [Delta_s + Delta cos(Omega t)] S^x,

``Delta_s`` the static field (`Case.Delta_s`), ``Delta`` the drive amplitude
(`Case.Delta`, the paper's Delta_d). With twax's convention ``H = h . S =>
dS/dt = h x S`` the closed equation of motion of the collective spin (one classical
spin of length N/2) is

    dS/dt = S x B,     B = ( 2 [Delta_s + Delta cos(Omega t)],  0,  (4J/N) S^z ).

The bath is Ohmic, non-RWA, on ``S^axis/sqrt(N)`` with ``axis = "x"`` in the paper
(`Case.bath`), and its coupling ``alpha`` is fixed by matching ``pi J(omega_0)`` at
``Delta = 0.5`` (`run.structured`, `matched_alpha`), which gives the paper's
gamma = 0.026 at omega_c = 5.

Only `Case` (with ``axis="x"``, ``Delta_s``), `Case.bath`, `Drift` (``gamma = 0``,
no kick), `fixed_point`, `initial_state` and `observables` are used for the paper.
The co-moving dissipator, the response kick, ``classical``/``cl_band`` and the
y-axis coupling are from earlier analyses that the paper does not use.
"""
from __future__ import annotations

import os

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

import twax
from twax import REAL

# Pulse width in integrator steps, for the response kick (not used in the paper):
# the area is exactly `eps` under Heun for any width.
KICK_STEPS = 5


@dataclass(frozen=True)
class Case:
    """One point's worth of parameters.

    Attributes:
        N: Atom number. Free, thanks to the collective reduction. Sets the
            semiclassical parameter and nothing else about the cost.
        J: Ising coupling, the unit of everything.
        Delta: Drive amplitude. Must be below ``J`` for a ferromagnetic fixed
            point to exist at all. In the paper's runs it is the drive amplitude
            Delta_d = 0.3 J, set past this check by `delta_scan.case_at`.
        Omega: Drive frequency. Swept in the paper.
        T: Bath temperature.
        alpha: Bath coupling. Set by `matched_alpha` in the two-arm comparison
            rather than by hand, so leave it at the default and let `bath` match.
        omega_c: Bath cutoff. The one knob that separates the Markovian arm
            (``omega_c >> omega_0``) from the structured one (``omega_c ~
            omega_0``).
        s: Bath exponent. Ohmic, ``s = 1``, for both arms: the contrast is meant
            to be the cutoff alone.
        axis: Spin component the bath couples to. ``"x"``, the quadrature along the
            drive, since 2026-11-14 (author); ``"y"`` was the earlier choice.
    """

    N: int = 64
    J: float = 1.0
    Delta: float = 0.5
    Omega: float = 0.9
    T: float = 0.4
    alpha: float = 0.02
    omega_c: float = 20.0
    s: float = 1.0
    axis: str = "x"
    # The control of results_B/dicke_fdr.py: the same kernel, but the noise in its
    # classical limit, coth(w/2T) -> 2T/w, i.e. without the zero-point part.
    classical: bool = False
    # Diagnostic only: classical noise for lo <= |w| < hi, quantum outside.
    cl_band: tuple = ()
    # Static transverse field: field 2 (Delta_s + Delta cos Omega t). The paper uses
    # Delta_s = 0, J/2 and J (delta_scan.py, environment variable DS).
    Delta_s: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.Delta < self.J:
            raise ValueError(
                f"need 0 <= Delta < J for a ferromagnetic fixed point, got "
                f"Delta={self.Delta}, J={self.J}. At Delta >= J equation (2) of "
                "the mean-field equations have no ordered solution."
            )

    @property
    def spin(self) -> float:
        """``s = N/2``, the length of the one collective spin."""
        return 0.5 * self.N

    @property
    def omega_0(self) -> float:
        """The linear magnon gap ``2 sqrt(J^2 - Delta^2)``. See `magnon`."""
        return magnon(self.J, self.Delta)

    def at(self, **kw) -> "Case":
        """A copy with fields replaced."""
        return replace(self, **kw)

    def density(self):
        """``J_bath(w) = alpha w_c^{1-s} w^s e^{-w/w_c}``."""
        return twax.ohmic(self.alpha, s=self.s, omega_c=self.omega_c)

    def bath(self, mem_time: float) -> twax.Bath:
        """The one bath, non-RWA, on ``S^axis``.

        Non-RWA because ``A = S^x`` is a real observable: the noise is real and
        its spectrum is ``gamma(w) coth(w/2T)``.

        Args:
            mem_time: Longest lag the convolution will read. Only sizes the
                frequency quadrature -- the midpoint rule needs
                ``domega * mem_time << 1``.

        Returns:
            A `twax.Bath`.
        """
        omega_max = 40.0 * max(self.omega_c, 1.0)
        if "LMG_WMAX" in os.environ:   # cap for current twax, which rejects omega_max > pi/dt
            omega_max = min(omega_max, float(os.environ["LMG_WMAX"]))
        n_omega = int(max(20_000, NODES_PER * omega_max * mem_time))
        coupling = twax.bath.spin(self.axis, None, collective=True, scale=self.N**-0.5)
        thermal = twax.Bath(coupling, self.density(), T=self.T, rwa=False,
                            omega_max=omega_max, n_omega=n_omega)
        if not (self.classical or self.cl_band):
            return thermal

        def kernel(tau):
            return twax.bath.retarded_kernel(tau, thermal, omega_max, n_omega)

        def noise_spectrum(omega):
            w = jnp.asarray(omega, dtype=REAL)
            safe = jnp.where(jnp.abs(w) < 1e-12, jnp.sign(w + 1e-30) * 1e-12, w)
            cl = 2.0 * self.T / safe
            if self.cl_band:
                lo, hi = self.cl_band
                band = (jnp.abs(w) >= lo) & (jnp.abs(w) < hi)
                cl = jnp.where(band, cl, twax.bath.coth_factor(safe, self.T))
            return twax.bath.gamma(w, thermal) * cl

        return twax.Bath(coupling, kernel=kernel, noise_spectrum=noise_spectrum,
                         T=self.T, rwa=False, omega_max=omega_max, n_omega=n_omega)


NODES_PER = 100.0   # quadrature nodes per unit of omega_max * mem_time (flank_numerics.py doubles it)


def magnon(J: float, Delta: float) -> float:
    r"""``omega_0 = 2 sqrt(J^2 - Delta^2)``, the linear magnon gap.

    From linearising ``dS/dt = S x B`` about ``n_0``: in the basis
    ``e_1 = y_hat``, ``e_2 = n_0 x y_hat`` the fluctuation obeys
    ``a' = 2J(1 - s^2) b``, ``b' = -2J a`` with ``s = Delta/J``, so
    ``omega_0 = 2J sqrt(1 - s^2)``.

    At ``Delta/J = 0.5`` this is ``1.732 J``, and the parametric tongue that
    destroys the order sits at half of it, ``0.866 J``.
    """
    return 2.0 * float(np.sqrt(J**2 - Delta**2))


def fixed_point(J: float, Delta: float) -> np.ndarray:
    """``n_0 = (Delta/J, 0, sqrt(1 - Delta^2/J^2))``, the ordered mean-field direction.

    The mean-field ferromagnetic ground state in the static field ``Delta``. All
    runs of the paper start along ``fixed_point(J, 0.5)`` (`delta_scan.py`).
    """
    s = Delta / J
    return np.array([s, 0.0, np.sqrt(1.0 - s**2)])


def matched_alpha(case: Case, omega_c: float) -> float:
    r"""``alpha`` at cutoff ``omega_c`` giving the same ``gamma(omega_0)`` as ``case``.

    ``gamma(w) = 2 pi J_bath(w)`` for the non-RWA bath, and ``J_bath`` is linear in
    ``alpha``, so the match is exact and closed-form:

        alpha' = alpha * (w_c^{1-s} e^{-w_0/w_c}) / (w_c'^{1-s} e^{-w_0/w_c'}).

    This is what makes the Markovian and structured arms comparable at all; see
    the module docstring.
    """
    w0 = case.omega_0
    weight = lambda wc: wc ** (1.0 - case.s) * np.exp(-w0 / wc)
    return float(case.alpha * weight(case.omega_c) / weight(omega_c))


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------


def initial_state(key: jax.Array, case: Case, n_traj: int) -> jax.Array:
    """Spin coherent state of length ``N/2`` along ``n_0``, continuously sampled.

    Shape ``(n_traj, 1, 3)``: one site, because of the collective reduction. The
    state is the bare array, not a dict -- there is only one sector -- so every
    ``sector`` argument here is ``None``.
    """
    n0 = jnp.asarray(fixed_point(case.J, case.Delta), dtype=REAL)[None, :]
    return twax.spin_continuous(key, n_traj, n0, spin=case.spin)


@dataclass(frozen=True)
class Drift:
    """Closed LMG equation of motion, plus the co-moving dissipator and the kick.

    A frozen dataclass rather than a closure so that it hashes by value: `solve`
    takes the drift as a *static* argument, so two runs with equal parameters share
    one compilation, and a sweep does not recompile per point.

    ::

        dS/dt = S x B  +  gamma [ (S.n) S_perp - |S_perp|^2 n ],
        B = ( 2 [Delta_s + Delta cos(Omega t)],  eps p(t),  (4J/N) S^z )

    The paper uses ``gamma = 0`` and no kick, so ``B`` reduces to the field of the
    module docstring. The kick (along ``y``, ``H_pert = -eps p(t) S^y``) and the
    co-moving dissipator are from earlier analyses.

    Attributes:
        case: Parameters.
        gamma: Co-moving Lindblad rate. Default 0.0, i.e. closed. The trajectory
            drift is zero at ``gamma != 0`` too whenever ``n`` happens to be the
            trajectory's own direction -- which is the point.
        n_times: Time grid of the ``n(t)`` table, or ``None`` for ``n = S/|S|``
            per trajectory (the mean-field/self-consistent-at-one-trajectory
            choice, which is identically inert).
        n_dirs: ``(n_times.size, 3)`` table of the ensemble-averaged direction.
            Interpolated linearly in ``t`` and renormalised. Held as a tuple of
            tuples so the dataclass stays hashable.
        t_kick: Start of the response pulse. Default ``inf``, i.e. no kick.
        dt: Integrator step, needed for the pulse height. Default 0.0.
    """

    case: Case
    gamma: float = 0.0
    # "spin" refers the jump operator to n = S/|S| (inert at mean field);
    # "field" refers it to B/|B| (not inert). See `field_axis`.
    axis: str = "spin"
    n_times: tuple[float, ...] | None = None
    n_dirs: tuple[tuple[float, float, float], ...] | None = None
    t_kick: float = float("inf")
    dt: float = 0.0

    def __post_init__(self) -> None:
        if (self.n_times is None) != (self.n_dirs is None):
            raise ValueError("n_times and n_dirs come as a pair")
        if self.n_times is not None and len(self.n_times) != len(self.n_dirs):
            raise ValueError(
                f"n table mismatch: {len(self.n_times)} times, {len(self.n_dirs)} "
                "directions"
            )

    def _precession(self, t, z, args=None):
        """``-B``, the field about which the spin turns: ``dS/dt = (-B) x S``."""
        c = self.case
        Sz = z[..., 2]
        drive = 2.0 * (c.Delta_s + c.Delta * jnp.cos(c.Omega * t))
        kick = self._pulse(t)
        B = jnp.stack([
            jnp.broadcast_to(drive, Sz.shape),
            jnp.broadcast_to(kick, Sz.shape),
            (4.0 * c.J / c.N) * Sz,
        ], axis=-1)
        return -B

    @property
    def field(self):
        """The precession field for the rotation stepper of `twax.solve` (App. D).

        ``None`` with the co-moving dissipator, which is not a precession.
        """
        return None if self.gamma else self._precession

    def __call__(self, t, z, args):
        dz = jnp.cross(self._precession(t, z), z)
        if self.gamma:
            dz = dz + self._dissipator(t, z)
        return dz

    def _pulse(self, t):
        """Unit-area rectangle of `KICK_STEPS` steps starting at ``t_kick``."""
        if not np.isfinite(self.t_kick):
            return jnp.zeros((), dtype=REAL)
        width = KICK_STEPS * self.dt
        lo, hi = self.t_kick - 0.5 * self.dt, self.t_kick + width - 0.5 * self.dt
        return jnp.where((t > lo) & (t < hi), 1.0 / width, 0.0)

    def _axis(self, t, z):
        """``n(t)``: the tabulated ensemble direction, or the trajectory's own."""
        if self.n_times is None:
            return z / jnp.linalg.norm(z, axis=-1, keepdims=True)
        ts = jnp.asarray(self.n_times, dtype=REAL)
        table = jnp.asarray(self.n_dirs, dtype=REAL)
        n = jnp.stack([jnp.interp(t, ts, table[:, k]) for k in range(3)])
        n = n / jnp.linalg.norm(n)
        return jnp.broadcast_to(n, z.shape)

    def field_axis(self, t, z):
        r"""``B/|B|``, the instantaneous effective field direction.

        The other axis a jump operator can be referred to, and the one that is not
        inert. ``S^-_n`` along the spin's OWN direction does nothing at mean field
        because a coherent state has no component transverse to itself; along the
        FIELD it does, because the spin precesses about ``B`` and therefore always
        has one. It is also the semiclassical form of the adiabatic construction:
        the instantaneous eigenstates of a spin in a field are quantised along that
        field. Note that ``S^-_{B}`` drives the spin to ``-B``, the energy
        MAXIMUM (``B = -dH/dS``); ``axis="antifield"`` lowers the energy.

        ``B = (2 Delta cos(Omega t), 0, (4J/N) S^z)`` in the library's convention
        (see the module docstring), so it is state dependent through ``S^z`` and is
        evaluated per trajectory rather than from an ensemble mean -- which is what
        keeps this construction explicit where the co-moving one is implicit.
        """
        sz = z[..., 2:3]
        bx = jnp.full_like(sz, 2.0 * (self.case.Delta_s
                                      + self.case.Delta * jnp.cos(self.case.Omega * t)))
        b = jnp.concatenate([bx, jnp.zeros_like(sz), (4.0 * self.case.J /
                                                      self.case.N) * sz], axis=-1)
        return b / jnp.linalg.norm(b, axis=-1, keepdims=True)

    def _dissipator(self, t, z):
        r"""``gamma [ (S.n) S_perp - |S_perp|^2 n ]``, the mean field of ``D[S^-_n]``.

        Reduces to the textbook collective-decay equations ``dS_x/dt = gamma S_x
        S_z`` etc. at ``n = z_hat``, and to **exactly zero** at ``n = S/|S|``.
        ``axis="field"`` refers it to ``B/|B|`` instead; see `field_axis`. Since the
        dissipator drives ``S`` to ``-n`` and the energy minimum is ``S || B``, "field"
        and "spin" pump toward the energy maximum; "antifield" and "antispin" use
        ``-n`` and pump toward the field and the order.
        """
        n = self.field_axis(t, z) if self.axis in ("field", "antifield") else self._axis(t, z)
        if self.axis.startswith("anti"):    # lower TOWARD the field/order: D[S^-_n] drives to -n
            n = -n
        parallel = jnp.sum(z * n, axis=-1, keepdims=True)
        perp = z - parallel * n
        return self.gamma * (parallel * perp
                             - jnp.sum(perp**2, axis=-1, keepdims=True) * n)


def _sz_squared(z):
    r"""``(S^z)^2`` for ONE phase-space point, so the ensemble average is
    ``<(S^z)^2>``.

    A module-level function and not a lambda: `twax.observe.Energy` is a frozen
    dataclass holding the callable, so it hashes by that object's identity, and a
    fresh lambda per call would defeat the static-argument cache and recompile
    every point of a sweep.
    """
    return jnp.sum(z[..., 2]) ** 2


def observables():
    """``S^x``, ``S^y``, ``S^z``, ``(S^z)^2`` and ``|S|``, in spin-length units.

    Named observables rather than lambdas, so a sweep reuses one compilation.
    ``|S|`` is conserved by the equations of motion and by every dissipator here
    (all three are rotations or lie in the tangent plane), so it is a free
    correctness monitor.

    ``Szz`` is the ensemble SECOND moment, and it exists because the first moment
    cannot be compared with a Lindblad steady state. Those states are Z2-symmetric
    mixtures of the two wells where ``<sigma^z>`` vanishes identically, while a TWA
    ensemble started in one well stays there; ``sqrt(<(sigma^z)^2>)`` is the
    well-agnostic quantity both can report. Taken as a TIME SERIES it also removes
    the need to read the trajectory cloud at the end of a run -- a single snapshot
    of a driven system lands at whatever drive phase the run stops on, which is
    worth 0.08 in the ordered regime.
    """
    return {
        "Sx": twax.observe.spin("x", None, collective=True),
        "Sy": twax.observe.spin("y", None, collective=True),
        "Sz": twax.observe.spin("z", None, collective=True),
        "Szz": twax.observe.energy(_sz_squared),
        "len": twax.observe.spin_length(None),
    }


def energy(case: Case):
    r"""``H/N`` for a *single* phase-space point, at ``Omega = 0``.

    ``E = [-(2J/N)(S^z)^2 - 2 Delta S^x] / N``. Only conserved when the drive is
    static; a conservation test at ``Omega = 0``. Not used in the paper.
    """
    def H(z):
        Sx = jnp.sum(z[..., 0])
        Sz = jnp.sum(z[..., 2])
        return (-(2.0 * case.J / case.N) * Sz**2 - 2.0 * case.Delta * Sx) / case.N

    return twax.observe.energy(H)


def mean_field(case: Case, t_max: float, dt: float, gamma: float = 0.0,
               n_table: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The ``N -> infinity`` trajectory: one Heun run of the same drift, no noise.

    The unit spin ``sigma = 2S/N``, integrated with the identical drift object the
    ensemble runs use -- so a discrepancy between this and a large-``N`` TWA run is
    physics (or a bug in the sampler), never two different equations of motion.

    Args:
        case: Parameters.
        t_max: Run length.
        dt: Step.
        gamma: Co-moving Lindblad rate.
        n_table: ``(times, dirs)`` for the co-moving axis, or ``None``.

    Returns:
        ``(t, sigma)`` with ``sigma`` of shape ``(n_t, 3)``.
    """
    n_times, n_dirs = (None, None) if n_table is None else (
        tuple(float(x) for x in n_table[0]),
        tuple(tuple(float(v) for v in row) for row in n_table[1]),
    )
    f = Drift(case, gamma=gamma, n_times=n_times, n_dirs=n_dirs)
    n_steps = int(round(t_max / dt))
    z = jnp.asarray(fixed_point(case.J, case.Delta) * case.spin, dtype=REAL)[None, :]

    def step(state, i):
        t = i * dt
        k1 = f(t, state, None)
        k2 = f(t + dt, state + dt * k1, None)
        nxt = state + 0.5 * dt * (k1 + k2)
        return nxt, nxt

    _, path = jax.lax.scan(step, z, jnp.arange(n_steps))
    sigma = np.concatenate([np.asarray(z)[None], np.asarray(path)])[:, 0, :] / case.spin
    return np.arange(n_steps + 1) * dt, sigma
