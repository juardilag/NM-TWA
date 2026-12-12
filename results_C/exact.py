r"""Collective-spin (multiplet of dimension N + 1) quantum references for the driven LMG.

    H(t) = -(2J/N) Jz^2 - 2 [Delta_s + Delta cos(Omega t)] Jx,    j = N/2

Used for the paper: `_ops`, `hamiltonian`, `initial` (the spin coherent state along
`lmg.fixed_point`), `_bath_spectrum` (the Ohmic bath correlation spectrum, with
the coupling fixed by ``pi J(omega_0) = gamma_w0`` at the case's ``Delta``),
`floquet_lindblad` (secular Floquet-Lindblad equation, the Lindblad arm of
Fig. 5) and `lamb_shift` (used by `check_secular_artefact.py` for the Redfield
equation). `closed`, `lindblad`, `thermal`, `floquet_redfield` and the adiabatic
functions are from earlier analyses and are not used in the paper.
"""
from __future__ import annotations

import numpy as np
import qutip as qt

from lmg import Case, fixed_point


def _ops(case: Case):
    """``(j, Jx, Jy, Jz)`` for the maximal multiplet, ``j = N/2``."""
    j = 0.5 * case.N
    return j, qt.jmat(j, "x"), qt.jmat(j, "y"), qt.jmat(j, "z")


def hamiltonian(case: Case):
    """``H(t)`` as a `QobjEvo`: static Ising part plus the oscillating drive."""
    _, Jx, _, Jz = _ops(case)
    Omega = case.Omega
    return qt.QobjEvo([
        -(2.0 * case.J / case.N) * Jz * Jz - 2.0 * case.Delta_s * Jx,
        [-2.0 * case.Delta * Jx, lambda t: np.cos(Omega * t)],
    ])


def initial(case: Case):
    """Spin coherent state along ``n_0``, the same state `lmg.initial_state` samples.

    ``qt.spin_coherent`` takes polar angles, and ``n_0`` lies in the ``x-z`` plane,
    so ``phi = 0`` and ``theta = arccos(n_z)``.
    """
    j, *_ = _ops(case)
    n0 = fixed_point(case.J, case.Delta)
    return qt.spin_coherent(j, float(np.arccos(n0[2])), 0.0)


def _frame(dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""A smooth orthonormal ``(u, v)`` transverse to each ``n``, by parallel transport.

    Recomputing ``u = normalize(ref x n)`` at every time is *not* smooth: it flips
    sign wherever ``n`` crosses ``ref``, and at resonance ``n`` sweeps the whole
    sphere, so it crosses. A sign flip in ``u`` is a sign flip in ``L``, which the
    master equation would integrate as a real physical discontinuity.

    Transport instead: carry ``u`` forward, project out the new ``n``, renormalise.
    The residual gauge freedom -- a slow rotation of ``(u, v)`` about ``n`` -- does
    not matter, because ``D[J^-_n]`` is invariant under it: a phase on ``J^-`` drops
    out of ``L rho L^dag``.

    Args:
        dirs: ``(n_t, 3)`` unit vectors.

    Returns:
        ``(u, v)``, each ``(n_t, 3)``, with ``u x v = n``.
    """
    n = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    u = np.empty_like(n)
    seed = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(seed, n[0])) > 0.9:
        seed = np.array([1.0, 0.0, 0.0])
    u[0] = seed - np.dot(seed, n[0]) * n[0]
    u[0] /= np.linalg.norm(u[0])
    for i in range(1, len(n)):
        w = u[i - 1] - np.dot(u[i - 1], n[i]) * n[i]
        norm = np.linalg.norm(w)
        # Degenerate only if n turned by ~90 degrees in one step, i.e. the table
        # is too coarse to define a frame at all. Refuse rather than renormalise
        # noise into a direction.
        if norm < 1e-8:
            raise ValueError(
                f"n(t) turned too fast to transport a frame at index {i}: the "
                "table needs a finer time grid."
            )
        u[i] = w / norm
    return u, np.cross(n, u)


def lindblad(case: Case, gamma: float, times: np.ndarray, n_table=None,
             comoving: bool = True):
    r"""Exact master equation with ``L = sqrt(gamma) J^-_{n(t)}``.

    Args:
        case: Parameters.
        gamma: Jump rate. Enters as ``sqrt(gamma) J^-``, so the collective decay it
            produces is ``~ gamma N`` -- the same normalisation
            `lmg.Drift._dissipator` uses, which is what makes the two comparable.
        times: Times to report at. Also the grid the coefficients are splined on,
            so it must resolve ``n(t)``.
        n_table: ``(t, dirs)`` from the mean-field run, required when
            ``comoving``. ``dirs`` is interpolated onto ``times``.
        comoving: True for the co-moving ``n(t) = <S>/|<S>|``; False for the
            fixed-frame ``L = sqrt(gamma) J^-`` along ``z``.

    Returns:
        ``(times, sigma)`` with ``sigma`` of shape ``(n_t, 3)``, the intensive
        ``2<J>/N``.

    Raises:
        ValueError: If ``comoving`` and no ``n_table`` was given.
    """
    j, Jx, Jy, Jz = _ops(case)
    ops = [Jx, Jy, Jz]
    if not comoving:
        c_ops = [np.sqrt(gamma) * (Jx - 1j * Jy)]
    else:
        if n_table is None:
            raise ValueError("the co-moving jump operator needs n(t)")
        t_tab, dirs = n_table
        n = np.stack([np.interp(times, t_tab, dirs[:, k]) for k in range(3)], axis=1)
        u, v = _frame(n)
        coeff = u - 1j * v                       # (n_t, 3)
        c_ops = [qt.QobjEvo(
            [[np.sqrt(gamma) * ops[a],
              qt.coefficient(coeff[:, a], tlist=times, order=3)]
             for a in range(3)])]

    res = qt.mesolve(hamiltonian(case), initial(case), times, c_ops=c_ops,
                     e_ops=[Jx, Jy, Jz],
                     options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 200_000})
    return times, np.stack(res.expect, axis=1) / j


def closed(case: Case, times: np.ndarray):
    """Exact unitary dynamics. Same return convention as `lindblad`."""
    j, Jx, Jy, Jz = _ops(case)
    res = qt.sesolve(hamiltonian(case), initial(case), times, e_ops=[Jx, Jy, Jz],
                     options={"atol": 1e-12, "rtol": 1e-10, "nsteps": 200_000})
    return times, np.stack(res.expect, axis=1) / j


def thermal(case: Case, T: float | None = None) -> np.ndarray:
    r"""``sigma`` in the Gibbs state of the *undriven* LMG, ``exp(-H_0/T)/Z``.

    ``H_0 = -(2J/N) Jz^2 - 2 Delta Jx``, i.e. ``H`` at ``cos Omega t -> 1``: the
    static Hamiltonian whose ground state is the initial condition. This is the
    state a thermal bath must produce at ``Omega = 0``, and the target of the
    calibration gate.

    Note ``<sigma^z> = 0`` by the Z2 symmetry of ``H_0`` in the ordered phase: the
    Gibbs state is an equal mixture of both wells. The gate is therefore stated on
    ``<sigma^x>`` and on ``<(sigma^z)^2>``, never on ``<sigma^z>``, which says
    nothing.

    Args:
        case: Parameters.
        T: Temperature. Default ``case.T``.

    Returns:
        ``[<sigma^x>, <sigma^y>, sqrt(<(sigma^z)^2>)]``.
    """
    j, Jx, Jy, Jz = _ops(case)
    H0 = -(2.0 * case.J / case.N) * Jz * Jz - 2.0 * case.Delta * Jx
    rho = (-H0 / (T if T is not None else case.T)).expm()
    rho = rho / rho.tr()
    return np.array([
        float(np.real(qt.expect(Jx, rho))) / j,
        float(np.real(qt.expect(Jy, rho))) / j,
        float(np.sqrt(np.real(qt.expect(Jz * Jz, rho)))) / j,
    ])


# ---------------------------------------------------------------------------
# Floquet-Lindblad
# ---------------------------------------------------------------------------


def _bath_spectrum(case: Case, gamma_w0: float):
    r"""``C(w) = 2 gamma(w) / (1 - e^{-w/T})``, the bath correlation spectrum.

    Same bath as the NM-TWA arm and the same conventions: ``gamma(w) = pi sgn(w)
    J(|w|)`` for the non-RWA coupling (`twax.bath`), Ohmic with ``case.omega_c``,
    and ``alpha`` fixed so that ``gamma(omega_0) = gamma_w0`` exactly. Without that
    last step this arm differs from the others in coupling strength and any
    difference at ``Omega != 0`` is uninterpretable -- the same matching
    `lmg.matched_alpha` does for the two field arms.

    ``C`` obeys detailed balance, ``C(-w)/C(w) = e^{-w/T}``, which is what makes
    the ``Omega -> 0`` limit of the rate equation the Gibbs state.
    """
    w0, wc, s, T = case.omega_0, case.omega_c, case.s, case.T
    alpha = gamma_w0 / (np.pi * wc ** (1.0 - s) * w0**s * np.exp(-w0 / wc))

    def C(w: np.ndarray) -> np.ndarray:
        # C(0) = 2 pi J'(0) T is finite (pure dephasing). Evaluated at exactly w = 0 it used to
        # return 0 (0/0 guarded the wrong way; fixed 2026-12-11), so w = 0 is nudged.
        w = np.asarray(w, dtype=float)
        w = np.where(np.abs(w) < 1e-9, 1e-9, w)
        g = np.pi * np.sign(w) * alpha * wc ** (1.0 - s) * np.abs(w) ** s \
            * np.exp(-np.abs(w) / wc)
        # 1 - e^{-x} cancels at |x| -> 0 and overflows at x << 0; clipping the
        # exponent is harmless because the Bose factor has already saturated by
        # then, and the |x| -> 0 branch is the classical limit C -> 2 g T / w.
        x = np.clip(w / T, -500.0, 500.0)
        small = np.abs(x) < 1e-8
        denom = -np.expm1(-np.where(small, 1.0, x))
        return np.where(small, 2.0 * g * T / np.where(w == 0.0, 1.0, w), 2.0 * g / denom)

    return C


def floquet_lindblad(case: Case, gamma_w0: float, kmax: int = 6, nT: int = 128,
                     signed: bool = False, sectors: bool = False):
    r"""Secular Floquet-Lindblad steady state of the driven LMG.

    The jump operators a driven system actually has. The Lindblad derivation needs
    eigenoperators of the *free* evolution; under a drive those are not
    eigenoperators of ``H(t)`` at any instant but the Floquet transition operators

        A_{ab}^{(k)} = X_{ab}^{(k)} |a><b|,
        X_{ab}^{(k)} = (1/T_d) int_0^{T_d} dt e^{i k Omega t} <u_a(t)| A |u_b(t)>,   A = S^axis/sqrt(N),

    one per pair of Floquet states and per sideband ``k``, each at its own
    frequency ``Delta_{ba} + k Omega`` with ``Delta_{ba} = eps_b - eps_a``
    [Grifoni & Hanggi, Phys. Rep. 304, 229 (1998); Blumel et al., PRA 44, 4521
    (1991)]. No axis is chosen by hand and nothing is referred to the ensemble
    mean: the drive is in the basis, not in the dissipator.

    Under the secular approximation the populations in that basis close among
    themselves,

        dp_a/dt = sum_b [ W_{ab} p_b - W_{ba} p_a ],
        W_{ab} = sum_k |X_{ab}^{(k)}|^2 C(Delta_{ba} + k Omega),

    a classical master equation of size ``N + 1`` whose null vector is the steady
    state. That is the object this returns.

    Two costs are structural and worth stating: ``X`` needs the *full* Floquet
    spectrum of the ``N+1``-dimensional multiplet, so the construction does not
    survive to sizes where a phase-space method is needed at all; and the secular
    step assumes the quasienergy gaps are resolved, which fails exactly where the
    quasienergies collide -- at the edges of the parametric tongue.

    Args:
        case: Parameters. ``case.Omega`` must be nonzero.
        gamma_w0: The matched damping of the undriven magnon, ``gamma(omega_0)``.
        kmax: Sidebands kept, ``|k| <= kmax``. Convergence in this is a check, not
            a default to trust.
        nT: Time samples per drive period for the Fourier integral of ``X``.

    Returns:
        ``(eps, p, sigma)``: quasienergies, steady-state populations, and
        ``[<sigma^x>, <sigma^y>, sqrt(<(sigma^z)^2>)]`` period-averaged in that
        state. ``<sigma^z>`` itself is zero by the Z2 symmetry, as in `thermal`,
        so the order parameter is reported as the root mean square.

    Raises:
        ValueError: If ``case.Omega`` is zero.
    """
    if case.Omega == 0.0:
        raise ValueError("Floquet needs a period; use `thermal` at Omega = 0")

    j, Jx, Jy, Jz = _ops(case)
    Td = 2.0 * np.pi / case.Omega
    if sectors:
        # 2026-12-11: Floquet basis built in each parity sector of P = exp(-i pi J^x).
        # Diagonalising the full one-period map mixes the members of a degenerate
        # doublet (Delta_s = 0), so a Floquet state then has no definite parity.
        fb = _SectorFloquet(case, Td)
    else:
        fb = qt.FloquetBasis(hamiltonian(case), Td)
    eps = np.asarray(fb.e_quasi, dtype=float)
    d = eps.size

    ts = np.arange(nT) * (Td / nT)
    A = {"x": Jx, "y": Jy}[case.axis].full() / np.sqrt(case.N)   # S^axis/sqrt(N), as in lmg.Drift
    obs = [q.full() for q in (Jx, Jy, Jz * Jz, Jz)]
    # <u_a(t)|A|u_b(t)> and the diagonal observables, on one pass over the period.
    mel = np.empty((nT, d, d), dtype=complex)
    diag = np.zeros((4, d))
    for i, t in enumerate(ts):
        U = fb.mode(t, data=True).to_array()          # columns are |u_a(t)>
        mel[i] = U.conj().T @ A @ U
        for o, M in enumerate(obs):
            diag[o] += np.real(np.einsum("ia,ij,ja->a", U.conj(), M, U))
    diag /= nT

    ks = np.arange(-kmax, kmax + 1)
    X = np.einsum("ki,iab->kab", np.exp(1j * np.outer(ks, case.Omega * ts)), mel) / nT

    C = _bath_spectrum(case, gamma_w0)
    delta = eps[None, :] - eps[:, None]               # delta[a,b] = eps_b - eps_a
    W = np.einsum("kab,kab->ab", np.abs(X) ** 2,
                  C(delta[None, :, :] + ks[:, None, None] * case.Omega))
    np.fill_diagonal(W, 0.0)

    gen = W - np.diag(W.sum(axis=0))
    # The bath never mixes the parity sectors of P = exp(-i pi J^x), so `gen` has one
    # null vector per sector. Take each sector's steady state and weight it by the
    # sector weight of the initial state (2026-12-04 fix: a single eigenvector of the
    # two-dimensional null space was an arbitrary, machine-dependent mixture).
    P = _parity(case)
    U0 = fb.mode(0.0, data=True).to_array()
    par = fb.par if sectors else np.real(np.einsum("ia,ij,ja->a", U0.conj(), P, U0)) > 0
    psi0 = initial(case).full().ravel()
    w_even = float(np.real(psi0.conj() @ (np.eye(d) + P) @ psi0) / 2)
    p = np.zeros(d)
    for sec, w in ((par, w_even), (~par, 1.0 - w_even)):
        vals, vecs = np.linalg.eig(gen[np.ix_(sec, sec)])
        q = np.abs(np.real(vecs[:, np.argmin(np.abs(vals))]))
        p[sec] = w * q / q.sum()

    sx, sy, szz, sz = (diag @ p)
    sig = np.array([sx / j, sy / j, np.sqrt(szz) / j])
    # signed=True also returns the signed <sigma^z> (numbers.py, the parity claim).
    return (eps, p, sig, sz / j) if signed else (eps, p, sig)


class _SectorFloquet:
    """Floquet states of ``H(t)`` found separately in the two parity sectors.

    ``H(t)`` and the coupling ``J^x`` commute with ``P``, so in the ``J^x``
    eigenbasis ``H(t)`` is block diagonal (even and odd ``m``). Each block gets its
    own `qt.FloquetBasis`; the modes are mapped back to the ``J^z`` basis. Same
    interface as the parts of `qt.FloquetBasis` that `floquet_lindblad` uses.
    """

    class _Arr:
        def __init__(self, a):
            self._a = a

        def to_array(self):
            return self._a

    def __init__(self, case: Case, Td: float):
        _, Jx, _, Jz = _ops(case)
        m, V = np.linalg.eigh(Jx.full())
        m = np.round(m).astype(int)
        H0 = (-(2.0 * case.J / case.N) * Jz * Jz - 2.0 * case.Delta_s * Jx).full()
        H1 = (-2.0 * case.Delta * Jx).full()
        Om = case.Omega
        self._blocks, eps, par = [], [], []
        for even in (True, False):
            Vs = V[:, (m % 2 == 0) == even]
            h0 = qt.Qobj(Vs.conj().T @ H0 @ Vs)
            h1 = qt.Qobj(Vs.conj().T @ H1 @ Vs)
            fb = qt.FloquetBasis(qt.QobjEvo([h0, [h1, lambda t: np.cos(Om * t)]]), Td)
            self._blocks.append((Vs, fb))
            eps.append(np.asarray(fb.e_quasi, dtype=float))
            par.append(np.full(Vs.shape[1], even))
        self.e_quasi = np.concatenate(eps)
        self.par = np.concatenate(par)

    def mode(self, t, data=True):
        return self._Arr(np.hstack([Vs @ fb.mode(t, data=True).to_array()
                                    for Vs, fb in self._blocks]))


def _parity(case: Case) -> np.ndarray:
    r"""``<P>`` for each column of an eigenbasis, ``P = exp(-i pi J^x)``.

    ``H(t)`` commutes with the rotation by ``pi`` about the drive axis at every
    ``t``: it sends ``J^z -> -J^z`` and leaves ``J^x``. That symmetry is why the
    spectrum comes in near-degenerate doublets in the ordered phase, one state per
    well, split only by tunnelling and therefore exponentially in ``N``.

    Every diagnostic below has to be resolved by it. A doublet's splitting is not
    a gap the dynamics has to be adiabatic with respect to -- the two members
    carry opposite parity, no parity-even operator connects them, and the order
    parameter reported here is ``<(sigma^z)^2>``, which cannot tell them apart.
    Left in, the doublets dominate every ratio and report a failure that is
    invisible in the observable.

    Returns:
        ``+-1`` per eigenvector, rounded; ``N`` even keeps ``j`` integral so the
        eigenvalues are real.
    """
    _, Jx, _, _ = _ops(case)
    return (-1j * np.pi * Jx).expm().full()


def _instantaneous(case: Case, t: float):
    """``(E, V)`` of ``H(t)``, eigenvalues ascending, columns of ``V`` the states."""
    _, Jx, _, Jz = _ops(case)
    H = (-(2.0 * case.J / case.N) * Jz * Jz
         - 2.0 * case.Delta * np.cos(case.Omega * t) * Jx)
    return np.linalg.eigh(H.full())


def adiabatic_lindblad(case: Case, gamma_w0: float, n_period: int = 400,
                       n_cycles: int = 60, report_last: float = 0.2):
    r"""Adiabatic (instantaneous-eigenbasis) secular master equation.

    The other Lindblad that is defensible here, and the one that covers the limit
    Floquet does not. Where the drive is slow against the system's own gaps the
    eigenoperators are those of ``H(t)`` taken as static, giving jump operators
    ``|a(t)><b(t)|`` at the instantaneous Bohr frequency ``E_b(t) - E_a(t)``, and
    the secular populations obey

        dp_a/dt = sum_b [ W_ab(t) p_b - W_ba(t) p_a ],
        W_ab(t) = |<a(t)| S^y |b(t)>|^2 C(E_b(t) - E_a(t)).

    Its validity is the adiabatic condition, not weak coupling, and
    `validity_adiabatic` measures it rather than assuming it.

    Level ordering is the practical hazard: ``eigh`` sorts by energy, so at an
    avoided crossing the labels swap and a rate equation written in them would
    transport population across a gap for free. The integrator therefore carries
    ``p`` through the overlap matrix ``|<a(t+dt)|b(t)>|^2`` at each step -- exactly
    doubly stochastic between two orthonormal bases, so it conserves probability
    -- before applying the rates. That handles crossings and the Z2 doublets
    without any relabelling heuristic.

    Args:
        case: Parameters. ``case.Omega`` must be nonzero.
        gamma_w0: Matched ``gamma(omega_0)``, as for `floquet_lindblad`.
        n_period: Integration steps per drive period. Must resolve the fastest
            instantaneous gap, not just the drive.
        n_cycles: Drive periods integrated before reporting.
        report_last: Trailing fraction of the run to average over.

    Returns:
        ``(times, sigma_t, sigma, p)``: the grid, ``sqrt(<(sigma^z)^2>)`` along
        it, ``[<sigma^x>, <sigma^y>, sqrt(<(sigma^z)^2>)]`` averaged over the
        reporting window, and the final instantaneous-eigenbasis populations.
        ``p`` is what the entropy of panel (b) is built from: the rms alone
        cannot tell a dynamically disordered state from a maximally mixed one,
        because both give about ``1/sqrt(3)``.

    Raises:
        ValueError: If ``case.Omega`` is zero.
    """
    if case.Omega == 0.0:
        raise ValueError("no drive period; use `thermal` at Omega = 0")

    j, Jx, Jy, Jz = _ops(case)
    A = {"x": Jx, "y": Jy}[case.axis].full() / np.sqrt(case.N)   # S^axis/sqrt(N), as in lmg.Drift
    obs = [q.full() for q in (Jx, Jy, Jz * Jz)]
    C = _bath_spectrum(case, gamma_w0)

    Td = 2.0 * np.pi / case.Omega
    E, V = _instantaneous(case, 0.0)
    # The step is set by the fastest RATE, not by the drive: at small Omega the
    # period is long but the Bohr frequencies are not, and Td/n_period alone
    # integrates the rate equation unstably. Refine n_period until the explicit
    # step is comfortably inside the stability bound.
    W0 = np.abs(V.conj().T @ A @ V) ** 2 * C(E[None, :] - E[:, None])
    np.fill_diagonal(W0, 0.0)
    rate_max = float(W0.sum(axis=0).max())
    if rate_max > 0.0:
        n_period = max(n_period, int(np.ceil(10.0 * Td * rate_max)))
    dt = Td / n_period
    times = np.arange(n_period * n_cycles + 1) * dt

    # Same initial state as every other arm: the spin coherent state along n_0,
    # decomposed over the instantaneous eigenbasis at t = 0.
    psi0 = initial(case).full().ravel()
    p = np.abs(V.conj().T @ psi0) ** 2
    p /= p.sum()

    out = np.empty((times.size, 3))
    for i, t in enumerate(times):
        for o, M in enumerate(obs):
            out[i, o] = np.real(np.einsum("ia,ij,ja->a", V.conj(), M, V)) @ p
        if i == times.size - 1:
            break
        W = np.abs(V.conj().T @ A @ V) ** 2 * C(E[None, :] - E[:, None])
        np.fill_diagonal(W, 0.0)
        gen = W - np.diag(W.sum(axis=0))
        # Explicit step on the rate equation, then transport through the new basis.
        # dt * max|gen| must stay well under one; `n_period` is what buys that.
        p = p + dt * (gen @ p)
        E, Vn = _instantaneous(case, t + dt)
        p = (np.abs(Vn.conj().T @ V) ** 2) @ p
        p = np.clip(p, 0.0, None)
        p /= p.sum()
        V = Vn

    window = times >= times[-1] * (1.0 - report_last)
    sx, sy, szz = out[window].mean(axis=0)
    return (times, np.sqrt(out[:, 2]) / j,
            np.array([sx / j, sy / j, np.sqrt(szz) / j]), p)


def validity_adiabatic(case: Case, n_period: int = 64) -> float:
    r"""Worst-case adiabaticity over one drive period.

    ``nu = max_t max_{a != b} |<a|dH/dt|b>| / (E_a - E_b)^2``, the standard
    parameter: below one the instantaneous eigenbasis is the right basis to write
    jump operators in, above it the drive mixes the levels faster than the gap
    separates them and an instantaneous-eigenbasis Lindblad has no derivation.

    Degenerate pairs are excluded rather than regularised -- within a Z2 doublet
    ``dH/dt`` has no matrix element to leading order, and keeping them would
    report the splitting of the doublet instead of the failure of adiabaticity.
    """
    _, Jx, _, _ = _ops(case)
    dH = (2.0 * case.Delta * case.Omega) * Jx.full()   # d/dt of -2 Delta cos(Om t) Jx
    P = _parity(case)
    worst = 0.0
    for t in np.linspace(0.0, 2.0 * np.pi / case.Omega, n_period, endpoint=False):
        E, V = _instantaneous(case, t)
        pi_ = np.real(np.einsum("ia,ij,ja->a", V.conj(), P, V))
        same = np.abs(pi_[None, :] - pi_[:, None]) < 1.0    # same parity sector
        num = np.abs(V.conj().T @ dH @ V) * np.abs(np.sin(case.Omega * t))
        gap = E[None, :] - E[:, None]
        mask = same & (np.abs(gap) > 1e-9)
        worst = max(worst, float(np.max(num[mask] / gap[mask] ** 2)))
    return worst


def validity_floquet(case: Case, gamma_w0: float) -> float:
    r"""Worst-case secularity of the Floquet construction, ``gamma / min gap``.

    The secular step keeping only ``|a><b|`` at its own frequency needs the
    quasienergy differences resolved against the rates it induces. The zone has
    width ``Omega`` and holds ``N + 1`` quasienergies, so the typical spacing
    falls like ``Omega / N`` and this ratio grows without bound as the drive slows
    -- which is why `floquet_lindblad` has no ``Omega -> 0`` limit and the
    adiabatic construction is the one that covers that end.

    Returned as ``gamma(omega_0) / min_{a != b} |eps_a - eps_b|``; below one the
    secular approximation is safe, above it the neglected cross terms are larger
    than the terms kept.
    """
    fb = qt.FloquetBasis(hamiltonian(case), 2.0 * np.pi / case.Omega)
    eps = np.asarray(fb.e_quasi, dtype=float)
    U = fb.mode(0.0, data=True).to_array()
    pi_ = np.real(np.einsum("ia,ij,ja->a", U.conj(), _parity(case), U))
    worst = 0.0
    for sector in (+1.0, -1.0):
        e = np.sort(eps[np.abs(pi_ - sector) < 1.0])
        if e.size < 2:
            continue
        # Circular: the zone wraps, so the pair straddling the edge is a real
        # spacing.
        spacing = np.diff(np.concatenate([e, [e[0] + case.Omega]]))
        worst = max(worst, float(gamma_w0 / np.min(spacing[spacing > 1e-12])))
    return worst


def lamb_shift(case: Case, gamma_w0: float, omega: np.ndarray,
               cut: float = 400.0, n: int = 200_001) -> np.ndarray:
    r"""``S(w) = (1/2 pi) P int dw' C(w') / (w - w')``, the Lamb-shift kernel.

    The piece dropped from the first version of `floquet_lindblad`, and it is not
    optional: it is the REAL part of the bath self-energy, the same object whose
    frequency renormalisation the section measures as -0.052 J (memory) against
    -0.222 J (Markovian limit). A master equation built from rates alone carries
    the bare system frequencies and therefore cannot move a resonance at all.

    The principal value is taken by subtraction rather than by deforming a
    contour: with the singular part removed the integrand is regular at ``w' = w``
    (it tends to ``-C'(w)``), and the pole's own contribution is the closed-form
    logarithm of the truncation window,

        P int_{-W}^{W} dw'/(w - w') = ln |(w + W)/(w - W)| .

    Args:
        case: Parameters; supplies ``T``, ``omega_c`` and ``s``.
        gamma_w0: Matched ``gamma(omega_0)``, as everywhere else.
        omega: Frequencies to evaluate at, any shape.
        cut: Truncation ``W`` of the quadrature. Must be far above ``omega_c``,
            since the Ohmic density only dies on that scale.
        n: Quadrature points. Odd, so the grid is symmetric about zero.

    Returns:
        ``S(omega)``, same shape as ``omega``.
    """
    C = _bath_spectrum(case, gamma_w0)
    wp = np.linspace(-cut, cut, n)
    Cp = C(wp)
    shape = np.shape(omega)
    w = np.atleast_1d(np.asarray(omega, float)).ravel()
    out = np.empty(w.size)
    for i, wi in enumerate(w):
        d = wi - wp
        # The removable singularity: replace the one sample at w' = w by the
        # derivative limit rather than letting it divide by zero.
        num = Cp - C(np.array(wi))
        with np.errstate(divide="ignore", invalid="ignore"):
            integrand = np.where(np.abs(d) < 1e-12, 0.0, num / d)
        reg = np.trapezoid(integrand, wp)
        tail = C(np.array(wi)) * np.log(abs((wi + cut) / (wi - cut))) \
            if abs(abs(wi) - cut) > 1e-9 else 0.0
        out[i] = (reg + tail) / (2.0 * np.pi)
    return out.reshape(shape) if shape else float(out[0])


def floquet_redfield(case: Case, gamma_w0: float, kmax: int = 25, nT: int = 128,
                     sec_cutoff: float = 2.0, lamb: bool = True,
                     return_L: bool = False):
    r"""Floquet master equation retaining near-degenerate coherences, plus the Lamb shift.

    `floquet_lindblad` makes the FULL secular approximation: it keeps only the
    populations in the Floquet basis and drops every coherence. That is the
    textbook GKSL construction and it is exact when the quasienergy gaps are large
    against the rates they induce. Here they are not -- ``gap/gamma < 1`` across
    the whole drive-frequency range of interest -- so the dropped terms are not
    small, and the full-secular arm develops converged oscillations of +-0.1 at
    the tongue onset, where the folded spectrum is densest.

    This keeps a coherence ``|a><b|`` whenever its quasienergy splitting is within
    ``sec_cutoff * gamma`` of another transition's, i.e. whenever the phase
    mismatch the secular step would average away is not in fact fast compared to
    the dynamics. ``sec_cutoff -> 0`` reproduces `floquet_lindblad` exactly;
    ``sec_cutoff -> inf`` keeps every term and is the full Redfield tensor, which
    is no longer of Lindblad form and need not preserve positivity. The physical
    answer must be STABLE across a range of the cutoff, and that stability is a
    result to be checked rather than an assumption. (Not used in the paper; the
    Redfield arm there is `check_secular_artefact.steady`.)

    The Lamb shift enters as ``H_LS = sum_w S(w) A^dag(w) A(w)``, diagonal in the
    Floquet basis, so it shifts quasienergies without touching the populations. It
    therefore does nothing at all in the fully secular limit, and matters here only
    because it SPLITS the near-degeneracies whose coherences are being kept.

    Args:
        case: Parameters. ``case.Omega`` must be nonzero.
        gamma_w0: Matched ``gamma(omega_0)``.
        kmax: Sidebands retained.
        nT: Time samples per period for the Fourier integral of ``X``.
        sec_cutoff: Coherences are kept out to this multiple of ``gamma_w0`` in
            quasienergy splitting. 0 recovers the fully secular arm.
        lamb: Include the Lamb-shift renormalisation of the quasienergies.

    Returns:
        ``(eps, rho, sigma)``: quasienergies, the steady-state density matrix in
        the Floquet basis, and ``[<sigma^x>, <sigma^y>, sqrt(<(sigma^z)^2>)]``
        period-averaged in it.

    Raises:
        ValueError: If ``case.Omega`` is zero.
    """
    if case.Omega == 0.0:
        raise ValueError("Floquet needs a period; use `thermal` at Omega = 0")

    j, Jx, Jy, Jz = _ops(case)
    Td = 2.0 * np.pi / case.Omega
    fb = qt.FloquetBasis(hamiltonian(case), Td)
    eps = np.asarray(fb.e_quasi, dtype=float)
    d = eps.size

    ts = np.arange(nT) * (Td / nT)
    A = {"x": Jx, "y": Jy}[case.axis].full() / np.sqrt(case.N)   # S^axis/sqrt(N), as in lmg.Drift
    obs = [q.full() for q in (Jx, Jy, Jz, Jz * Jz)]
    mel = np.empty((nT, d, d), dtype=complex)
    ops = np.zeros((4, d, d), dtype=complex)
    for i, t in enumerate(ts):
        U = fb.mode(t, data=True).to_array()
        mel[i] = U.conj().T @ A @ U
        for o, M in enumerate(obs):
            ops[o] += U.conj().T @ M @ U
    ops /= nT

    ks = np.arange(-kmax, kmax + 1)
    X = np.einsum("ki,iab->kab", np.exp(1j * np.outer(ks, case.Omega * ts)),
                  mel) / nT
    C = _bath_spectrum(case, gamma_w0)
    delta = eps[None, :] - eps[:, None]
    freq = delta[None, :, :] + ks[:, None, None] * case.Omega
    rate = C(freq) * np.abs(X) ** 2                      # (k, a, b)

    e = eps.copy()
    if lamb:
        S = lamb_shift(case, gamma_w0, freq)
        # H_LS = sum S(w) A^dag(w) A(w): diagonal, shifting each quasienergy.
        e = eps + np.einsum("kab,kab->b", S, np.abs(X) ** 2)

    # Liouvillian on vec(rho), built in the Floquet basis. Rows/cols index (a,b).
    idx = lambda a, b: a * d + b
    L = np.zeros((d * d, d * d), dtype=complex)
    # Coherent part: quasienergy precession (Lamb-shifted).
    for a in range(d):
        for b in range(d):
            L[idx(a, b), idx(a, b)] += -1j * (e[a] - e[b])
    W = rate.sum(axis=0)                                 # total a<-b rate
    np.fill_diagonal(W, 0.0)
    # Population transfer, and the decay of every coherence.
    for a in range(d):
        for b in range(d):
            L[idx(a, a), idx(b, b)] += W[a, b]
        L[idx(a, a), idx(a, a)] -= W[:, a].sum()
    for a in range(d):
        for b in range(d):
            if a != b:
                L[idx(a, b), idx(a, b)] -= 0.5 * (W[:, a].sum() + W[:, b].sum())
    # The terms the full secular step drops. Derived, not guessed: with the
    # eigenoperator decomposition A(w) = sum_t X_t |a_t><b_t| over transitions
    # t = (a, b, k) of frequency w_t = e_b - e_a + k Omega, Born-Markov gives
    #
    #   rho' = ... + sum_{t,t'} Gamma(w_t) [ A_t rho A_t'^dag
    #                                        - A_t'^dag A_t rho ] + h.c.
    #
    # and the secular step keeps only w_t = w_t'. Here every pair within
    # `sec_cutoff * gamma` is kept, which is what restores the coherence-population
    # feeding at a near-degeneracy.
    tol = sec_cutoff * gamma_w0
    if sec_cutoff > 0.0:
        Gam = 0.5 * C(freq) + (1j * S if lamb else 0.0)
        # Prune: transitions carrying negligible weight cannot matter, and the
        # pair loop is quadratic in what survives.
        wgt = np.abs(X) ** 2
        keep = np.argwhere(wgt > 1e-8 * wgt.max())
        tk = np.array([f[0] for f in keep]); ta = np.array([f[1] for f in keep])
        tb = np.array([f[2] for f in keep])
        tw = freq[tk, ta, tb]; tX = X[tk, ta, tb]; tG = Gam[tk, ta, tb]
        order = np.argsort(tw)
        tk, ta, tb, tw, tX, tG = (v[order] for v in (tk, ta, tb, tw, tX, tG))
        lo = np.searchsorted(tw, tw - tol, side="left")
        hi = np.searchsorted(tw, tw + tol, side="right")
        M = np.zeros((d, d), dtype=complex)
        for i in range(tw.size):
            for jx in range(lo[i], hi[i]):
                if i == jx:
                    continue                      # already in the secular part
                c1 = tG[i] * tX[i] * np.conj(tX[jx])
                L[idx(ta[i], ta[jx]), idx(tb[i], tb[jx])] += c1
                L[idx(ta[jx], ta[i]), idx(tb[jx], tb[i])] += np.conj(c1)
                if ta[i] == ta[jx]:
                    M[tb[jx], tb[i]] += tG[i] * np.conj(tX[jx]) * tX[i]
        if M.any():
            eye = np.eye(d)
            L -= np.kron(M, eye) + np.kron(eye, np.conj(M))

    if return_L:
        # For `floquet_dynamics`: the generator itself, the period-averaged
        # observables in the Floquet basis, and the basis needed to place an
        # initial state into it.
        return L, ops, fb, j

    vals, vecs = np.linalg.eig(L)
    rho = vecs[:, np.argmin(np.abs(vals))].reshape(d, d)
    rho = rho / np.trace(rho)
    rho = 0.5 * (rho + rho.conj().T)
    sx, sy, sz, szz = [float(np.real(np.trace(ops[o] @ rho))) for o in range(4)]
    # <sigma^z> is reported but is zero to machine precision in ANY steady state
    # here: the Liouvillian commutes with the parity superoperator and its unique
    # fixed point lies in the parity-even sector. The order parameter lives in the
    # TRANSIENT, which is what `floquet_dynamics` is for.
    return e, rho, np.array([sx / j, sy / j, np.sqrt(max(szz, 0.0)) / j]), sz / j


def floquet_dynamics(case: Case, gamma_w0: float, times: np.ndarray,
                     kmax: int = 25, nT: int = 128, sec_cutoff: float = 2.0,
                     lamb: bool = True):
    r"""``<sigma^z>(t)`` and ``sqrt(<(sigma^z)^2>)(t)`` under the Floquet master equation.

    WHY THIS EXISTS. `floquet_lindblad` returns the steady-state POPULATIONS, and
    the order parameter is invisible there for a reason that is exact rather than
    approximate: ``P = exp(-i pi J^x)`` commutes with ``H(t)``, so Floquet states
    carry definite parity, ``sigma^z`` is parity-odd, and every diagonal element
    ``<u_a|sigma^z|u_a>`` vanishes (measured at 1e-12 or below). A description
    carrying populations alone therefore reports ``<sigma^z> = 0`` identically.

    That is a statement about the STEADY STATE, not about Lindblad. The full GKSL
    generator propagates coherences too -- they merely decouple from the
    populations under the secular approximation -- and ``<sigma^z>`` is built from
    exactly those off-diagonal ``rho_ab`` between opposite-parity Floquet states.
    They evolve, and they decay. So the order parameter has honest Lindblad
    dynamics; what it does not have is a nonzero fixed point, because the unique
    fixed point of a parity-covariant Liouvillian lies in the parity-even sector.

    This propagates the initial spin coherent state -- the SAME state the TWA
    samples -- under the same generator the steady-state arms use, and reports the
    decay. ``sec_cutoff=0`` makes it the secular (Lindblad) generator; the default
    keeps near-degenerate coherences (Redfield).

    Args:
        case: Parameters. ``case.Omega`` must be nonzero.
        gamma_w0: Matched ``gamma(omega_0)``.
        times: Times at which to report, in units of ``1/J``.
        kmax: Sidebands retained.
        nT: Time samples per period for the Fourier integral of ``X``.
        sec_cutoff: 0 for the secular/Lindblad generator, >0 to keep coherences.
        lamb: Include the Lamb shift.

    Returns:
        ``(times, sz, rms)``: the period-averaged order parameter and its root
        mean square against time, both in ``sigma`` units.
    """
    L, ops, fb, j = floquet_redfield(case, gamma_w0, kmax=kmax, nT=nT,
                                     sec_cutoff=sec_cutoff, lamb=lamb,
                                     return_L=True)
    d = ops.shape[1]
    # The TWA's initial condition, expressed in the Floquet basis at t = 0.
    psi = initial(case).full().ravel()
    U0 = fb.mode(0.0, data=True).to_array()
    c0 = U0.conj().T @ psi
    rho0 = np.outer(c0, c0.conj())

    vals, vecs = np.linalg.eig(L)
    coef = np.linalg.solve(vecs, rho0.reshape(-1))
    times = np.asarray(times, dtype=float)
    sz = np.empty(times.size)
    rms = np.empty(times.size)
    for i, t in enumerate(times):
        rho = (vecs @ (np.exp(vals * t) * coef)).reshape(d, d)
        rho = 0.5 * (rho + rho.conj().T)
        rho = rho / np.trace(rho).real
        sz[i] = float(np.real(np.trace(ops[2] @ rho))) / j
        rms[i] = np.sqrt(max(float(np.real(np.trace(ops[3] @ rho))), 0.0)) / j
    return times, sz, rms
