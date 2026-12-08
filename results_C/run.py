r"""NM-TWA runs of the driven LMG through keldax (`twa_run`).

Used for the paper (through `delta_scan.py`): `base_case`, `structured` (the
Ohmic bath with omega_c = 5 and its coupling matched at Delta = 0.5, i.e.
gamma = 0.026), `twa_run` with ``kind="bath"``, and the settings `DT` = 0.02 and
`MEM_TIME` = 30. The panel functions (`panel_*`, `merge_*`, `magnon_spectrum`,
`self_consistent_axis`, the ``--what`` command line) are from earlier analyses of
the model that the paper does not use, and their data are not shipped.
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

import keldax

import exact
from lmg import (
    Case, Drift, initial_state, matched_alpha, mean_field, observables,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# Drive frequencies of an earlier analysis (not used in the paper).
TRACES = (0.4, 0.8, 0.9)

# Production settings. dt is set by the fastest thing in the problem, the bath
# cutoff of the Markovian arm; 0.02 resolves omega_0 = 1.73 to 180 points per
# period and was checked against 0.01 (see README, convergence).
DT = 0.02
T_MAX = 200.0
MEM_TIME = 30.0
N_TRAJ = 40_000
# Peak memory is `keldax.bath.sample_noise`'s (BATCH, n_steps) complex128 array, so
# this is a ceiling on BATCH x n_steps and not on BATCH: 10k x 10k steps is
# 1.6 GiB and fits, the same batch at half the step size is 3.2 GiB and does not.
# Callers that lengthen a run or refine dt pass a smaller `batch` to `twa_run`.
BATCH = 10_000
SAVE_EVERY = 100

# Save stride for the SWEEP, finer than the module default. `twa_run`'s docstring
# warns that a panel reading the trace as a WAVEFORM must lower save_every, and
# says nothing about late-window means because a mean was assumed safe. It is not:
# a time average over a stroboscopically sampled oscillation is only an average if
# the sampling is incommensurate with it. At the default, the save interval is
# save_every*dt = 2.0, and the response component at 2*Omega aliases exactly when
# 2*Omega*2.0 = 2*pi*m, i.e. Omega = pi*m/2 = 1.571, 3.142, 4.712. The first sits
# inside the dead zone and is invisible; the other two put visible SPIKES in the
# wide sweep, which read as physics and are not. At 10 the interval is 0.2 and the
# Nyquist frequency is 15.7, clear of 2*Omega out to Omega = 7.9.
RES_SAVE_EVERY = 10

# Late window the order parameter is averaged over, as a fraction of the run.
# The transient at these couplings is ~1/gamma(omega_0) = 10 time units, so the
# last fifth of a 200-unit run is 30+ relaxation times past it.
LATE = 0.2


def base_case(**kw) -> Case:
    """The Markovian-arm case: Ohmic, cutoff far above every system frequency.

    Every field is a DEFAULT that ``kw`` may override, N included. It used to be a
    positional-style hardcode, and the moment the 1/N scan and the gap scan
    started passing ``N=`` both jobs died in three seconds with "got multiple
    values for keyword argument 'N'".
    """
    return Case(**{"N": 64, "alpha": 0.02, "omega_c": 20.0, "T": 0.4, **kw})


def structured(case: Case, omega_c: float = 1.0) -> Case:
    """The same case with a cutoff on the scale of ``omega_0``, ``alpha`` rematched.

    ``matched_alpha`` holds ``gamma(omega_0)`` fixed, so the two arms damp the
    undriven magnon identically and differ only away from ``omega_0``. See
    `lmg.matched_alpha` -- without this the comparison has no content.
    """
    return case.at(omega_c=omega_c, alpha=matched_alpha(case, omega_c))


def matched_s(case: Case, s_new: float) -> Case:
    r"""``case`` at bath exponent ``s_new``, with ``gamma(omega_0)`` held fixed.

    Changing ``s`` at fixed ``alpha`` changes the bath's STRENGTH and its SHAPE at
    once, so nothing a sweep found could be attributed to either. ``J_bath(w) =
    alpha w_c^{1-s} w^s e^{-w/w_c}`` is linear in ``alpha``, so the match is
    closed-form, exactly as `lmg.matched_alpha` does it for the cutoff:

        alpha' = J_bath(omega_0) / (w_c^{1-s'} omega_0^{s'} e^{-omega_0/w_c})

    With this the exponent is a pure SHAPE knob: every arm damps the undriven
    magnon identically and they differ only in how the weight is distributed away
    from ``omega_0`` -- sub-Ohmic piling it up below, super-Ohmic above.
    """
    w0, wc = case.omega_0, case.omega_c
    target = case.alpha * wc ** (1.0 - case.s) * w0 ** case.s * np.exp(-w0 / wc)
    alpha = target / (wc ** (1.0 - s_new) * w0 ** s_new * np.exp(-w0 / wc))
    return case.at(s=s_new, alpha=float(alpha))


def twa_run(case: Case, *, kind: str, n_traj: int = N_TRAJ, dt: float = DT,
            t_max: float = T_MAX, gamma: float = 0.0, n_table=None, seed: int = 2,
            save_every: int = SAVE_EVERY, batch: int = BATCH,
            save_states: bool = False, axis: str = "spin"):
    """One keldax run of the LMG, by one of the three dissipative treatments.

    Args:
        case: Parameters.
        kind: ``"closed"``, ``"comoving"`` (a co-moving ``L_-(t)``, as a
            deterministic mean-field drift), or ``"bath"`` (a real bath, Markovian
            or structured according to ``case.omega_c``).
        n_traj: Trajectories.
        dt: Step.
        t_max: Run length.
        gamma: Co-moving rate; ``kind="comoving"`` only.
        axis: Which direction the co-moving jump operator is referred to.
            ``"spin"`` is ``n = S/|S|``, which is inert at mean field;
            ``"field"`` is ``B/|B|``, which is not. See `lmg.Drift.field_axis`.
        n_table: ``(times, dirs)`` for the co-moving axis. ``None`` means each
            trajectory uses its own direction, which is the identically-inert
            case.
        seed: PRNG seed. The state and the noise get separate keys folded from it.
        save_every: Steps between saved points. The default `SAVE_EVERY` is set for
            *late-window averages*, where only the steady state matters. Any panel
            that reads the trace as a **waveform** must lower it: the saved grid's
            own Nyquist frequency is ``pi / (save_every dt)``, and at the default
            that is 1.57 against a magnon at ``omega_0 = 1.73``, i.e. the mode is
            aliased. Panels (a) and (f) pass their own value for that reason.
        save_states: Also return ``"cloud"``, the per-trajectory unit vectors at
            the FINAL save. That is the sampling on the sphere, which the mean
            throws away: a short mean can be a depolarised ensemble or a bimodal
            one and only the cloud tells them apart. Only the last slice is kept
            -- the full ``(n_saves, n_traj, 3)`` is ~77 MB at 4000 trajectories
            and nothing here reads the intermediate ones. Forces
            ``batch = n_traj``, since a batched solve has no single ensemble.
        batch: Trajectories in flight. Peak memory is the bath's colored-noise
            realisation, ``(batch, n_steps)`` complex128 -- so the ceiling is on
            ``batch x n_steps``, NOT on ``batch`` alone, and a caller that
            *lengthens* the run or *halves dt* must shrink this to compensate. At
            the module defaults it is 1.6 GiB; the same batch at ``dt = 0.01`` is
            3.2 GiB and does not fit, which is how the convergence gate found it.

    Returns:
        ``{"t", "sigma", "sem", "len", "seconds"}``; ``sigma`` is ``(n_t, 3)``,
        intensive.

    Raises:
        ValueError: On an unknown ``kind``.
    """
    if axis not in ("spin", "field", "antispin", "antifield"):
        raise ValueError(f"unknown axis {axis!r}")
    if kind not in ("closed", "comoving", "bath"):
        raise ValueError(f"unknown kind {kind!r}")
    n_steps = int(round(t_max / dt))
    n_steps -= n_steps % save_every
    tab = (None, None) if n_table is None else (
        tuple(float(x) for x in n_table[0]),
        tuple(tuple(float(v) for v in row) for row in n_table[1]),
    )
    drift = Drift(case, gamma=(gamma if kind == "comoving" else 0.0),
                  axis=axis, n_times=tab[0], n_dirs=tab[1])
    extra = {}
    if kind == "bath":
        extra = dict(baths=case.bath(MEM_TIME), key=jax.random.key(seed + 1),
                     mem_window=int(MEM_TIME / dt))
    started = time.time()
    res = keldax.solve(
        drift, initial_state(jax.random.key(seed), case, n_traj), dt, n_steps,
        save_every=save_every, observables=observables(),
        batch_size=(n_traj if save_states else batch), save_states=save_states,
        # |S| is conserved exactly by every equation of motion here and only
        # approximately by Heun, hence `project`. The memory history is kept in
        # double precision (keldax >= 0.9 defaults to float32).
        project=keldax.renormalize(None), mem_float32=False, **extra,
    )
    scale = case.spin
    stack = lambda field: np.stack(
        [np.asarray(getattr(res, field)[k]) for k in ("Sx", "Sy", "Sz")], axis=1) / scale
    out = {
        "t": np.asarray(res.times),
        "sigma": stack("expect"),
        "sem": stack("sem"),
        "len": np.asarray(res.expect["len"]) / scale,
        # <(sigma^z)^2> against time. Divided by scale^2, being a second moment.
        "szz": np.asarray(res.expect["Szz"]) / scale ** 2,
        # Monte-Carlo error on the same, for the sampling FLOOR the convergence
        # insets shade: an rms deviation that has fallen inside this is not a
        # measurement of the method, it is the trajectory count.
        "sem_szz": np.asarray(res.sem["Szz"]) / scale ** 2,
        "seconds": time.time() - started,
    }
    if save_states:
        # (n_saves, n_traj, n_spins, 3); keldax keeps a spin axis even for one
        # collective spin, and it is length 1. Assert rather than reshape: an
        # earlier version guessed the layout and silently built a 3-d "mean".
        st = np.asarray(res.states)
        assert st.ndim == 4 and st.shape[2] == 1 and st.shape[3] == 3, \
            f"unexpected states shape {st.shape}"
        last = st[-1, :, 0, :]
        out["cloud"] = last / np.linalg.norm(last, axis=-1, keepdims=True)
    return out


def order_parameter(run: dict) -> tuple[float, float]:
    """``(<sigma^z>, standard error)`` over the late window. See `LATE`.

    The order parameter of the ferromagnet, and what "the order is lost" means:
    off resonance the spin librates about ``n_0`` and this stays near ``n_0^z``;
    inside the tongue it wanders and the average collapses.
    """
    k = max(1, int(LATE * len(run["t"])))
    late = run["sigma"][-k:, 2]
    return float(late.mean()), float(late.std() / np.sqrt(k))


def self_consistent_axis(case: Case, gamma: float, *, passes: int = 3, **kw):
    r"""``n(t) = <S>/|<S>|``, iterated to self-consistency.

    The co-moving jump operator is defined by the *ensemble-averaged* direction,
    so it is an implicit equation: ``n`` determines the dynamics which determines
    ``n``. Pass 0 uses the closed run, and each further pass rebuilds ``n`` from
    the previous one's mean spin.

    This makes the co-moving axis self-consistent. A one-pass calculation
    would be measuring the response to *some* prescribed axis, not to the system's
    own; the convergence of ``n`` across passes is reported so the distinction is
    visible rather than asserted.

    ``gamma`` is **positional and required, and that is deliberate.** It used to
    ride in through ``**kw``, where omitting it fell back to `twa_run`'s default of
    ``0.0`` -- so every pass ran a *closed* system, the axis never moved, and the
    function reported ``|dn| = [0, 0, 0]``. That reads as "converged on the first
    pass", which is exactly what a working self-consistency loop looks like, so the
    bug produced a plausible result rather than an error. A rate of zero is now
    refused outright.

    Args:
        case: Parameters.
        gamma: Co-moving Lindblad rate. Must be non-zero.
        passes: Iterations after the closed seed. Default 3.
        **kw: Forwarded to `twa_run`.

    Returns:
        ``(times, dirs, drift_per_pass, run)`` -- the max change in ``n`` between
        successive passes, one number per pass, plus the final pass's `twa_run`
        result. The trace is returned rather than discarded because panel (a) needs
        a *TWA* curve: without it the panel is mean field and exact master
        equations only, and the phase-space method the figure exists to support
        appears nowhere in it.

    Raises:
        ValueError: If ``gamma`` is zero, which would silently measure a closed
            system.
    """
    if not gamma:
        raise ValueError(
            "self_consistent_axis needs a non-zero gamma: at gamma = 0 the "
            "dissipator is switched off, every pass is a closed run, and the "
            "reported |dn| is identically zero -- which looks like convergence."
        )
    run = twa_run(case, kind="closed", **kw)
    times, unit = run["t"], lambda s: s / np.linalg.norm(s, axis=1, keepdims=True)
    n = unit(run["sigma"])
    drifts = []
    for _ in range(passes):
        run = twa_run(case, kind="comoving", gamma=gamma, n_table=(times, n), **kw)
        new = unit(run["sigma"])
        drifts.append(float(np.abs(new - n).max()))
        n = new
    return times, n, drifts, run


# ---------------------------------------------------------------------------
# Panel (a): the phenomenon, and the method against exact
# ---------------------------------------------------------------------------


def panel_trace(n_traj: int = N_TRAJ) -> dict:
    """TWA, exact quantum, and mean field for each of `TRACES`.

    The comparison the rest of the figure rests on. Mean field predicts the spin
    reaching the far pole at ``Omega = 0.9``; the exact ``N = 64`` dynamics does
    not, because the collective spin dephases as the trajectory spreads. TWA is
    the method that has to get *that* right, and this panel measures how well.
    """
    out = {}
    ts = np.arange(0.0, T_MAX + 1e-9, 0.05)
    for Omega in TRACES:
        case = base_case(Omega=Omega)
        # save_every=5 -> Nyquist 31.4 on the saved grid, against omega_0 = 1.73.
        # The default 100 aliases the magnon; this panel is read as a waveform.
        run = twa_run(case, kind="closed", n_traj=n_traj, save_every=5)
        _, ex = exact.closed(case, ts)
        _, mf = mean_field(case, T_MAX, DT / 4)
        tag = f"{Omega:g}"
        out[f"t_{tag}"] = run["t"]
        out[f"twa_{tag}"] = run["sigma"]
        out[f"sem_{tag}"] = run["sem"]
        out[f"t_exact_{tag}"] = ts
        out[f"exact_{tag}"] = ex
        out[f"mf_{tag}"] = mf[:: max(1, len(mf) // 4000)]
        out[f"t_mf_{tag}"] = np.arange(len(mf))[:: max(1, len(mf) // 4000)] * DT / 4
        print(f"  trace Omega={Omega}: TWA {run['seconds']:.0f}s, "
              f"max|TWA-exact| = "
              f"{np.abs(run['sigma'][:, 2] - np.interp(run['t'], ts, ex[:, 2])).max():.4f}",
              flush=True)
    out["Omegas"] = np.array(TRACES)
    return out


# ---------------------------------------------------------------------------
# Panel (b): the co-moving Lindblad
# ---------------------------------------------------------------------------

GAMMAS = (1e-3, 1e-2, 1e-1, 1.0)
N_SCAN = (16, 32, 64, 128, 256)


def panel_comoving(Omega: float = 0.0, n_traj: int = N_TRAJ) -> dict:
    r"""Two failures of ``L_-(t) = sqrt(gamma) S^-_{n(t)}``, and both are measured.

    **Run at ``Omega = 0`` by default, and that is the point.** A co-moving
    Lindblad approach is expected to work at best for small ``Omega``, so the
    damaging place to test it is not at resonance but at no drive at all, where the
    correct answer is known exactly: a bath at temperature ``T`` must take the
    undriven LMG to the Gibbs state of ``H_0``, which `exact.thermal` computes by
    diagonalisation. Nothing here is a matter of interpretation.

    **Mean field: identically inert.** ``gamma`` sweeps four decades and the
    trajectory does not move, because ``n = S/|S|`` leaves no transverse component
    to damp: ``dS/dt|_diss = gamma[(S.n) S_perp - |S_perp|^2 n]`` vanishes term by
    term. An algebraic identity (`lmg.Drift._dissipator`); the sweep shows it holds
    numerically too, to the integrator's own precision.

    **Beyond mean field: it anti-thermalises.** The exact master equation with the
    same jump operator does move, and it moves the wrong way. A lowering operator
    along the instantaneous *mean* direction pumps the state towards ``-n``, and
    ``n`` then follows, so the system is dragged towards the antipode of wherever it
    currently is. At ``Omega = 0`` this inverts the magnetisation -- ``<sigma^x>``
    goes from the Gibbs value ``+0.51`` to ``-0.50`` -- so the dissipator relaxes
    the system towards the *highest*-energy state. The fixed-frame ``L = sqrt(gamma)
    S^-`` at the same ``gamma``, run alongside, lands near the Gibbs energy instead:
    the pathology belongs to the co-moving frame and not to the coupling.

    **It is not a finite-``N`` artifact, and the ``N`` scan is here because that was
    the first hypothesis.** If the effect came from the spread of the state about
    its own mean it would shrink as ``N`` grows, since the tangent-plane width is
    ``sqrt(N/2)`` against a spin of length ``N/2``. Measured, it does the opposite:
    ``max|d sigma^z|`` runs 0.51, 0.73, 0.89, 1.16, 1.39 over ``N = 16 ... 256`` at
    ``gamma = 0.01``. That is the signature of a runaway whose rate grows with the
    collective enhancement ``gamma N``, not of a sampling artifact -- so the
    construction fails worse in exactly the limit where mean field, and its
    identically-zero dissipator, is supposed to become exact. The two failures are
    the same failure seen from two ends.

    Returns:
        ``gamma``/``N`` sweeps for both the exact master equation and TWA, the Gibbs
        target, and the self-consistency drift of ``n``.
    """
    out = {"gammas": np.array(GAMMAS), "Ns": np.array(N_SCAN), "Omega": Omega}
    # Long enough to reach a steady state at gamma N ~ 1: the collective rate is
    # gamma N/2, so gamma = 1e-3 at N = 64 relaxes on ~30 time units.
    t_max = 200.0 if Omega == 0.0 else 60.0
    ts = np.arange(0.0, t_max + 1e-9, 0.05)
    case = base_case(Omega=Omega)
    out["gibbs"] = exact.thermal(case)
    print(f"  comoving: Gibbs target sigma_x = {out['gibbs'][0]:.4f}, "
          f"sqrt<sz^2> = {out['gibbs'][2]:.4f}", flush=True)

    # -- mean field, four decades of gamma, n = S/|S| per trajectory
    mf = []
    for g in (0.0,) + GAMMAS:
        _, sigma = mean_field(case, t_max, DT / 4, gamma=g)
        mf.append(sigma[:: max(1, len(sigma) // 2000)])
    out["mf_t"] = np.arange(len(sigma))[:: max(1, len(sigma) // 2000)] * DT / 4
    out["mf_sigma"] = np.stack(mf)                       # (1 + n_gamma, n_t, 3)
    inert = np.abs(out["mf_sigma"][1:] - out["mf_sigma"][:1]).max()
    print(f"  comoving mean field: max|d sigma| over gamma in "
          f"[{GAMMAS[0]}, {GAMMAS[-1]}] = {inert:.3e}", flush=True)
    out["mf_inert"] = inert

    # -- exact master equation, same gammas, n(t) from the exact closed run
    _, s0 = exact.closed(case, ts)
    n0 = s0 / np.linalg.norm(s0, axis=1, keepdims=True)
    out["ex_t"], out["ex_closed"] = ts, s0
    # -- exact master equation vs the fixed-frame one, at each gamma. Reported as
    # the LATE-window mean, because the claim is about the state it relaxes to and
    # not about the transient: at Omega = 0 the Gibbs value is the benchmark.
    late = lambda s: s[-max(1, int(LATE * len(s))):].mean(axis=0)
    ex, fixed = [], []
    for g in GAMMAS:
        _, s = exact.lindblad(case, g, ts, n_table=(ts, n0), comoving=True)
        _, sf = exact.lindblad(case, g, ts, comoving=False)
        ex.append(s)
        fixed.append(sf)
        print(f"  comoving exact ME gamma={g:g}: late sigma_x = {late(s)[0]: .4f} "
              f"| fixed frame {late(sf)[0]: .4f} | Gibbs {out['gibbs'][0]: .4f}",
              flush=True)
    out["ex_sigma"] = np.stack(ex)
    out["ex_fixed"] = np.stack(fixed)
    out["ex_late"] = np.stack([late(s) for s in ex])
    out["ex_fixed_late"] = np.stack([late(s) for s in fixed])

    # -- N scan. Tests the hypothesis that the effect above is a finite-N sampling
    # artifact; it is not, and the docstring records what it does instead.
    dev = []
    for N in N_SCAN:
        c = case.at(N=N)
        _, sc = exact.closed(c, ts)
        nc = sc / np.linalg.norm(sc, axis=1, keepdims=True)
        _, sg = exact.lindblad(c, 1e-2, ts, n_table=(ts, nc), comoving=True)
        dev.append(float(np.abs(sg[:, 2] - sc[:, 2]).max()))
        print(f"  comoving N={N}: max|dSz| = {dev[-1]:.4f}", flush=True)
    out["N_dev"] = np.array(dev)

    # -- TWA with the self-consistent ensemble axis
    # gamma = 0.1 matches the exact-ME curve plotted in (d), so the two are
    # statements about the same dissipator at the same rate.
    times, n, drifts, sc_run = self_consistent_axis(
        case, 0.1, n_traj=n_traj, t_max=t_max)
    out["sc_t"], out["sc_n"], out["sc_drift"] = times, n, np.array(drifts)
    out["sc_gamma"] = 0.1
    # The TWA traces themselves. `sc_n` is a unit vector, so it cannot stand in
    # for <sigma^x>: the ensemble mean shortens as the trajectories dephase, and
    # the direction deliberately divides that out.
    out["twa_t"] = sc_run["t"]
    out["twa_comoving"] = sc_run["sigma"]
    out["twa_comoving_sem"] = sc_run["sem"]

    # -- and the NM-TWA arm, same Omega, same T,
    # against the same exact Gibbs state. This is the *positive* half of the
    # claim, and until it was added panel (a) carried only the failures.
    nm = twa_run(structured(case), kind="bath", n_traj=n_traj, t_max=t_max)
    out["twa_nm"] = nm["sigma"]
    out["twa_nm_sem"] = nm["sem"]
    k = max(1, int(LATE * len(nm["t"])))
    late_x = float(nm["sigma"][-k:, 0].mean())
    print(f"  comoving NM-TWA: late <sigma^x> = {late_x:.4f} vs Gibbs "
          f"{out['gibbs'][0]:.4f}  (deviation {late_x - out['gibbs'][0]:+.4f})",
          flush=True)
    print(f"  comoving TWA self-consistency: |dn| per pass = "
          f"{np.array2string(np.array(drifts), precision=3)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Panel (c): the resonance curve
# ---------------------------------------------------------------------------


def omega_grid(lo: float = 0.0, hi: float = 5.0, n: int = 31) -> np.ndarray:
    """Drive frequencies, from the undriven limit to well past the magnon.

    0 to 5, not 0.5 to 2. The old window was cut to the two features the tongue
    argument needs -- ``omega_0/2 = 0.866`` and ``omega_0 = 1.732`` -- which begs
    the question at both ends. BELOW 0.5 is the adiabatic side, where the drive is
    slow against the gap and the order is expected to survive; that limit has to be
    shown rather than asserted, and it is the region where a steady state with
    non-zero magnetisation lives. ABOVE 2 is the fast-drive side, where the
    ordinate was still climbing when the old grid ran out, so the panel ended
    mid-feature.
    """
    return np.linspace(lo, hi, n)


def panel_resonance(n_traj: int = N_TRAJ, n_omega: int = 31,
                    chunk: int | None = None, chunks: int = 1,
                    N: int = 64, arms: tuple[str, ...] = (),
                    lo: float | None = None, hi: float | None = None) -> dict:
    """Late-window ``<sigma^z>`` against ``Omega``, for the four treatments.

    The headline. ``closed`` sets the tongue positions; ``comoving`` must fall on
    top of it, because that dissipator does nothing; ``markov`` and ``nm`` carry
    the same ``gamma(omega_0)`` by construction (`structured`) and therefore differ
    only through what the bath does *away* from ``omega_0`` -- which under resonant
    driving is where the system's response lives.
    """
    # lo/hi override the full 0-5 span. The CONVERGENCE study needs a fine grid
    # where the answer is sensitive and none at all where it is not: the tongue
    # edge moves by 9 % between N = 64 and N = 256 and everything else moves by
    # less than the line width, so it runs [0.5, 1.3] at step 0.005 rather than
    # [0, 5] at 0.0417, which would locate the edge no better than the shift it
    # is trying to measure.
    Omegas = omega_grid(n=n_omega) if (lo is None and hi is None) else \
        omega_grid(lo=(0.0 if lo is None else lo),
                   hi=(5.0 if hi is None else hi), n=n_omega)
    # Chunked so the sweep can run as an array. RESOLUTION AND SMOOTHNESS ARE NOT
    # THE SAME KNOB: at 20000 trajectories the per-point error is 0.004-0.014, so
    # quadrupling the number of frequencies at fixed statistics draws a denser
    # line with the SAME scatter, which reads as a rougher curve, not a smoother
    # one. A smooth high-resolution sweep needs both, and both together are ~15 h
    # in series -- hence the array. Interleaved, not sliced in blocks, so a
    # preempted task leaves a grid that is merely sparser rather than a curve with
    # a hole in the middle of the tongue.
    if chunk is not None:
        Omegas = Omegas[chunk::chunks]
    out = {"Omegas": Omegas, "omega_0": base_case().omega_0, "N": N}
    # ARMS. Default is all five. The 1/N study needs only the three that carry the
    # claim -- the two baths and the closed reference -- and skipping the two
    # co-moving arms is most of the cost, `comoving_sc` alone being four runs per
    # frequency.
    for arm in (arms or ("closed", "comoving", "comoving_sc", "markov", "nm")):
        vals, errs, drifts = [], [], []
        for Omega in Omegas:
            case = base_case(Omega=float(Omega), N=N)
            if arm == "nm":
                case = structured(case)
            if arm == "comoving":
                run = twa_run(case, kind="comoving", gamma=0.1, n_traj=n_traj,
                              save_every=RES_SAVE_EVERY)
            elif arm == "comoving_sc":
                # The ensemble-mean axis, iterated. Four runs per frequency rather
                # than one, which is what doubles this sweep's cost.
                _, _, drift, run = self_consistent_axis(case, 0.1, n_traj=n_traj)
                drifts.append(drift)
            elif arm == "closed":
                run = twa_run(case, kind="closed", n_traj=n_traj,
                              save_every=RES_SAVE_EVERY)
            else:
                run = twa_run(case, kind="bath", n_traj=n_traj,
                              save_every=RES_SAVE_EVERY)
            m, e = order_parameter(run)
            vals.append(m)
            errs.append(e)
        out[f"{arm}"] = np.array(vals)
        out[f"{arm}_sem"] = np.array(errs)
        if drifts:
            # Whether n(t) settled. A large residual drift is not a failed run: it
            # is the point that the ensemble axis and the trajectory axes
            # are different objects.
            out["comoving_sc_drift"] = np.array(drifts)
        print(f"  resonance {arm}: done", flush=True)
    return out


# ---------------------------------------------------------------------------
# Panel (c), inset: the memory time is inert undriven and decisive when driven
# ---------------------------------------------------------------------------

CUTOFFS = (1.0, 2.0, 5.0, 10.0, 20.0)
MEMORY_OMEGAS = (0.0, 0.6, 0.8, 1.0)


def panel_memory(n_traj: int = N_TRAJ) -> dict:
    r"""Order parameter against bath cutoff ``omega_c``, at several ``Omega``.

    **This is the control that makes panel (c) a measurement rather than a
    comparison of two different baths**, and it earns its place by being able to
    fail. Sweeping ``omega_c`` from ``omega_0`` up to ``12 omega_0`` walks the bath
    from one with memory to its own Markovian limit -- smoothly, which is what
    keldax uses in place of a Markovian non-RWA bath, since for
    a real coupling the instantaneous limit of ``Sigma^R`` is a static shift rather
    than friction. ``alpha`` is rematched at every point (`structured`), so
    ``gamma(omega_0)`` is constant along the sweep and the cutoff is not a
    disguised coupling knob.

    The prediction, and the whole content of the figure:

    * At ``Omega = 0`` the curve is **flat**. The steady state is the Gibbs state of
      ``H_0``, which depends on ``T`` and on nothing else about the bath, so every
      cutoff must give the same answer. If it did not, ``omega_c`` would be
      changing the coupling strength and panel (c) would mean nothing.
    * At ``Omega != 0`` it is **not flat**, and the spread grows with ``Omega``.
      The driven steady state is not a Gibbs state, the response lives at the
      Floquet sidebands ``omega_0 +- n Omega``, and a description that keeps only
      ``gamma(omega_0)`` -- which is all a Lindblad equation keeps -- cannot see
      them.

    So the Markovian limit is exact for small ``Omega`` and fails progressively as the drive turns on, with
    the failure calibrated against a curve that is provably flat at ``Omega = 0``.
    """
    out = {"cutoffs": np.array(CUTOFFS), "Omegas": np.array(MEMORY_OMEGAS)}
    grid = np.empty((len(MEMORY_OMEGAS), len(CUTOFFS)))
    err = np.empty_like(grid)
    for i, Omega in enumerate(MEMORY_OMEGAS):
        for j, omega_c in enumerate(CUTOFFS):
            case = structured(base_case(Omega=float(Omega)), float(omega_c))
            grid[i, j], err[i, j] = order_parameter(
                twa_run(case, kind="bath", n_traj=n_traj))
        span = grid[i].max() - grid[i].min()
        print(f"  memory Omega={Omega}: <sz> = "
              f"{np.array2string(grid[i], precision=4)}  spread {span:.4f}",
              flush=True)
    out["sz"], out["sem"] = grid, err
    out["gibbs"] = exact.thermal(base_case())
    return out


# ---------------------------------------------------------------------------
# Panel (d): the magnon peak
# ---------------------------------------------------------------------------


def magnon_spectrum(case: Case, *, n_traj: int, t_max: float, dt: float = DT,
                    save_every: int = 40, late: float = 0.6,
                    max_lag_frac: float = 0.25, batch: int = 1_000,
                    omega: np.ndarray | None = None):
    r"""``S(nu)`` of ``sigma^y`` in the driven steady state, from the CONNECTED correlator.

    The magnon spectrum, measured from saved ensembles: the
    ensemble is saved, `keldax.reduce.correlation` builds the origin-averaged
    two-time function over the late window, and `keldax.reduce.spectrum` transforms
    it on whatever frequency grid is asked for.

    **``connected=True`` is what makes this a measurement of the mode rather than
    of the drive**, and the first version of this panel got it wrong. A driven
    trace carries two very different things: the *coherent* response at the drive
    harmonics ``n Omega``, which is phase-locked and lives entirely in ``<A>``, and
    the *incoherent* magnon, which lives in the fluctuations about it. A
    periodogram of the trajectory mean sees only the former, so its argmax tracked
    ``Omega`` and ``2 Omega`` -- with the search band ``omega_0 (1 +- 0.6)``
    containing both -- and returned a curve that looked like a renormalised gap and
    was in fact the second harmonic of the drive. Subtracting ``<A(t+tau)><A(t)>``
    removes those lines by construction, rather than by notching frequencies out
    afterwards.

    Two further things the first version got wrong, both worth stating because both
    produce plausible numbers:

    * **Resolution.** It took a plain ``np.fft`` of the saved trace, so the
      candidate frequencies were quantised to that record's bin spacing -- 0.157
      over a 40-unit window, against a peak at 1.73 whose shift is a few percent.
      Every reported "peak" was one of a dozen bin values. `keldax.reduce.spectrum`
      evaluates the transform directly on the requested grid, so there is no bin
      spacing at all; the resolution is set by the lag record and the linewidth,
      and the peak is refined below the grid by a parabolic fit (`_refine`).
    * **Aliasing.** At the default ``save_every = 100`` the saved grid's Nyquist
      frequency is 1.57, *below* ``omega_0 = 1.73``, so the mode was folded. Here
      ``save_every = 10`` puts it at 15.7.

    Args:
        case: Parameters.
        n_traj: Trajectories. Lower than elsewhere: this run keeps the whole
            ensemble at every saved step.
        t_max: Run length. Must be long enough that the late window is both
            stationary and long enough to resolve the linewidth.
        dt: Step.
        save_every: Steps between saved ensembles. 20 puts the saved grid's
            Nyquist frequency at 7.85, comfortably above ``omega_0 = 1.73``; see
            above on why the default 100 elsewhere would alias it.
        late: Fraction of the run treated as the stationary window.
        max_lag_frac: Longest lag as a fraction of that window. Bounds the
            frequency resolution; see the comment at the call.
        batch: Trajectories in flight. Small, and deliberately not `BATCH`: the
            colored-noise realisation is ``(batch, n_steps)`` complex and is the
            largest allocation in this run, so this is the knob that decides
            whether it fits. See the comment at the call.
        omega: Frequency grid. Default a fine grid over ``[0.4, 3.0]``.

    Returns:
        ``(omega, S, peak, width)`` -- the spectrum, the refined peak position, and
        the half-power width, with ``peak`` and ``width`` NaN when no interior
        maximum exists.
    """
    from dataclasses import replace as _replace

    n_steps = int(round(t_max / dt))
    n_steps -= n_steps % save_every
    drift = Drift(case)
    extra = {}
    if case.alpha:
        extra = dict(baths=case.bath(MEM_TIME), key=jax.random.key(3),
                     mem_window=int(MEM_TIME / dt))
    res = keldax.solve(
        drift, initial_state(jax.random.key(2), case, n_traj), dt, n_steps,
        save_every=save_every, observables=observables(), save_states=True,
        batch_size=batch, project=keldax.renormalize(None), mem_float32=False, **extra,
    )
    # Keep only the stationary tail. `correlation` averages over every origin it
    # is given, so handing it the transient would average a relaxing state
    # together with the steady one -- the estimator cannot know the difference.
    keep = int(late * len(res.times))
    trimmed = _replace(
        res,
        times=res.times[-keep:],
        states=jax.tree.map(lambda leaf: leaf[-keep:], res.states),
        expect=jax.tree.map(lambda leaf: leaf[-keep:], res.expect),
        sem=jax.tree.map(lambda leaf: leaf[-keep:], res.sem),
    )
    # Two lag/window knobs, and the reason for each. `correlation` builds a
    # (lags x origins x n_traj) intermediate, so ``max_lag_frac`` bounds both the
    # frequency resolution and that array; a quarter of the window gives a lag
    # record of ``max_lag_frac x late x t_max`` = 90 time units here, a resolution
    # of 0.07 against a linewidth of ~0.1 -- so the linewidth, not the record, is
    # what limits the peak, which is the right place for the limit to sit.
    # ``save_every = 40`` puts the saved grid's Nyquist at pi / 0.8 = 3.93, above
    # both ``omega_0 = 1.73`` and the top of the search band at 2.51.
    #
    # The allocation that actually breaks this run is NOT either of those, and two
    # OOMs were spent blaming the correlator before the arithmetic was checked. It
    # is the *colored noise*: `keldax.bath.sample_noise` builds the whole
    # ``(batch, n_steps)`` realisation by FFT, which at 4000 trajectories x 30000
    # steps is 1.79 GiB of complex128 -- matching the reported 1.81 GiB request to
    # three digits. It surfaces as ``Failed to create cuFFT batched plan`` from
    # inside `reduce.spectrum`, which is doubly misleading: the transform there is
    # a blocked outer product with no FFT in it at all, and it is merely where the
    # lazy graph gets forced. Hence ``batch`` below, small and separate from the
    # module-level `BATCH`: peak memory follows the batch, not ``n_traj``.
    corr = keldax.reduce.correlation(
        trimmed, keldax.observe.spin("y", None, collective=True),
        connected=True, max_lag=int(max_lag_frac * keep))
    if omega is None:
        omega = np.arange(0.4, 3.0, 0.005)
    # Hann: the correlator is cut off mid-decay at these couplings (the linewidth
    # is ~gamma = 0.1, so the record holds only a few e-foldings), and an
    # unwindowed box rings hard enough to put S below zero.
    S = np.asarray(keldax.reduce.spectrum(corr, jnp.asarray(omega),
                                        window="hann").values)
    peak, width = _refine(np.asarray(omega), S, case.omega_0)
    return np.asarray(omega), S, peak, width


def _refine(omega: np.ndarray, S: np.ndarray, omega_0: float,
            band: float = 0.45) -> tuple[float, float]:
    r"""Parabolic-refined argmax of ``S`` within ``omega_0 (1 +- band)``, and its width.

    The grid is fine but finite, so the peak is located by fitting a parabola to
    the maximum and its two neighbours -- which recovers the extremum to well below
    the grid spacing and, unlike a bare argmax, does not quantise the answer.

    An *edge* maximum is not a peak: it means the mode has been damped out of the
    band rather than shifted within it, and the honest report is NaN. The width is
    the half-power full width, measured by walking out from the peak.

    Args:
        omega: Frequency grid, ascending and uniform.
        S: Spectrum on that grid.
        omega_0: Bare gap, the centre of the search band.
        band: Fractional half-width of the search band. 0.45, so the band is
            ``[0.95, 2.51]`` at ``omega_0 = 1.73``.

    Returns:
        ``(peak, width)``, both NaN if there is no interior maximum.
    """
    sel = np.flatnonzero((omega > omega_0 * (1.0 - band))
                         & (omega < omega_0 * (1.0 + band)))
    if sel.size < 5:
        return float("nan"), float("nan")
    lo, hi = sel[0], sel[-1]
    i = lo + int(np.argmax(S[lo:hi + 1]))
    if i in (lo, hi):
        return float("nan"), float("nan")
    y0, y1, y2 = S[i - 1], S[i], S[i + 1]
    denom = y0 - 2.0 * y1 + y2
    step = 0.0 if denom == 0 else 0.5 * (y0 - y2) / denom
    peak = float(omega[i] + step * (omega[1] - omega[0]))
    half = 0.5 * y1
    left = i
    while left > lo and S[left] > half:
        left -= 1
    right = i
    while right < hi and S[right] > half:
        right += 1
    return peak, float(omega[right] - omega[left])


def panel_spectrum(n_traj: int = 4_000, t_max: float = 600.0,
                   N: int = 64, res_tag: str | None = None) -> dict:
    r"""Panel (f): the LAMB SHIFT, and the collapse that identifies it as the mechanism.

    This panel was rebuilt after the ``Omega = 0`` calibration failed, and the
    failure is the result. Measured undriven, where the bare gap is
    ``omega_0 = 1.7321`` exactly:

        closed  (no bath)      1.732      shift    0
        memory  (omega_c = 1)  1.679      shift  -0.053
        Markov  (omega_c = 20) 1.510      shift  -0.222

    The two bath arms carry the *same* ``gamma(omega_0)`` by construction
    (`structured`), so they are matched in the dissipative part of ``Sigma^R`` --
    but nothing matched the **reactive** part, and keldax keeps the
    Lamb shift as physical with no counter-term. A broad-cutoff bath integrates
    ``J`` over a much wider band in the principal-value sense, so it softens the
    mode four times as hard.

    **In a resonantly driven system a wrong gap is not a small error, because the
    parametric tongue sits at half of it.** That is what panel (e) is actually
    showing, and the collapse proves it: taking each arm's order-parameter curve
    from panel (e) and locating the tongue edge (where it crosses 0.5),

        arm      omega_mag(0)   edge     edge / (omega_mag(0)/2)
        closed      1.7321      0.8243        0.9518
        Markov      1.5102      0.6678        0.8844
        memory      1.6794      0.7491        0.8921

    the two bath arms agree to **0.9%** once each is scaled by its own gap. So the
    whole order-parameter discrepancy of panel (e) is the reactive shift relocating
    the tongue, and there is **no resolvable sideband contribution at these
    parameters**. That is a negative result about the explanation this figure
    originally offered for F4, and it is reported as one: the Markovian treatment
    fails here by getting the magnon frequency wrong, not by being blind to
    ``omega_0 +- n Omega``.

    **Only the three undriven gaps are computed here, not a sweep over ``Omega``.**
    An earlier version measured the peak at nine drive frequencies as well, at 27
    extra ``save_states`` runs; it was cut once the collapse above showed that the
    static gaps plus panel (e)'s existing curves already carry the whole result.
    The drive-dependence of the gap on top of its static shift is a real question
    and it is left to the follow-up that matches ``Re Sigma^R`` between the arms,
    where it would be separable.

    Returns:
        The undriven gap and linewidth per arm, and the tongue-edge collapse
        computed from panel (e)'s cache.
    """
    out = {"omega_0": base_case().omega_0}

    # -- the undriven gap per arm: three numbers, and the panel's substance
    # N is a parameter, not the default 64. The rescaled tongue edge
    # Omega_edge/(omega_mag/2) is the panel's whole claim, and reading it with an
    # N = 64 gap against an N = 256 edge mixes two sizes: the gap has its own 1/N
    # drift (the TWA magnon approaches its mean-field value from below), so the
    # ratio has to be formed size by size or its convergence is an artefact of the
    # mismatch. `res_tag` picks the matching resonance file.
    arms = {"closed": base_case(Omega=0.0, N=N).at(alpha=0.0),
            "markov": base_case(Omega=0.0, N=N),
            "nm": structured(base_case(Omega=0.0, N=N))}
    out["N"] = N
    for arm, case in arms.items():
        _, _, peak, width = magnon_spectrum(case, n_traj=n_traj, t_max=t_max)
        out[f"{arm}_gap"], out[f"{arm}_gapwidth"] = peak, width
        print(f"  spectrum {arm}: omega_mag(0) = {peak:.4f} +- {width / 2:.4f} "
              f"(bare {out['omega_0']:.4f}, shift {peak - out['omega_0']:+.4f})",
              flush=True)

    # -- the collapse, computed from panel (e)'s cache: free, and the whole point
    res = os.path.join(DATA, f"resonance_{res_tag}.npz" if res_tag
                       else "resonance.npz")
    if os.path.exists(res):
        r = np.load(res)
        out["res_Omegas"] = r["Omegas"]
        for arm in arms:
            gap = out[f"{arm}_gap"]
            out[f"{arm}_curve"] = r[arm]
            out[f"{arm}_edge"] = tongue_edge(r["Omegas"], r[arm])
            out[f"{arm}_ratio"] = out[f"{arm}_edge"] / (0.5 * gap)
            print(f"  spectrum {arm}: tongue edge {out[f'{arm}_edge']:.4f}, "
                  f"edge/(gap/2) = {out[f'{arm}_ratio']:.4f}", flush=True)
        spread = abs(out["markov_ratio"] - out["nm_ratio"])
        out["collapse"] = spread
        print(f"  spectrum: the two bath arms collapse to {spread:.4f} "
              f"({100 * spread / out['nm_ratio']:.1f}%) once scaled by their own "
              f"gap -- the mechanism is the Lamb shift, not the sidebands",
              flush=True)
    else:
        print("  spectrum: no resonance.npz, skipping the collapse", flush=True)
    return out


def tongue_edge(Omegas: np.ndarray, values: np.ndarray,
                level: float = 0.5) -> float:
    """``Omega`` at which the order parameter first falls through ``level``.

    Linear interpolation on the first descending crossing scanning upward in
    ``Omega``. The edge of the parametric tongue, and the quantity that collapses
    when each arm is scaled by its own gap (see `panel_spectrum`).

    Returns:
        The crossing, or NaN if the curve never falls through ``level``.
    """
    for i in range(len(Omegas) - 1):
        if values[i] >= level > values[i + 1]:
            frac = (values[i] - level) / (values[i] - values[i + 1])
            return float(Omegas[i] + frac * (Omegas[i + 1] - Omegas[i]))
    return float("nan")


# ---------------------------------------------------------------------------
# The bracket: both Lindblad shortcuts against the kernel, in real time
# ---------------------------------------------------------------------------

# The shoulder of the tongue, where the three treatments are furthest apart, plus
# one frequency below it and one above. Read off `resonance.npz`: at 0.8 the
# closed system keeps 0.639, the co-moving Lindblad 0.640, the memory kernel
# 0.194 and the Markovian limit 0.004. Below the tongue every arm agrees; above
# it the ordering REVERSES and the memory bath restores order the closed system
# has lost (0.356 against 0.030 at 1.75), which is why 1.75 is here and the
# subharmonic 0.866 is not -- there the drive has already destroyed the order by
# itself and no bath can be blamed for it.
BRACKET_OMEGAS = (0.4, 0.8, 1.75)


def panel_bracket(n_traj: int = N_TRAJ) -> dict:
    r"""Full ``sigma(t)`` for every treatment, at each of `BRACKET_OMEGAS`.

    WHY A TRACE PANEL. The sweep reports one number per frequency, a late-window
    average, and a reader cannot see from it whether an arm lost its order
    promptly, slowly, or never had it. It also cannot show the central fact of
    this section, which is that the two standard Lindblad shortcuts fail in
    OPPOSITE directions and bracket the kernel between them:

        closed 0.639  ~  co-moving 0.640  >  memory 0.194  >  Markovian 0.004

    The co-moving jump operator keeps order the bath should remove; the Markovian
    limit of the same bath removes order the drive leaves intact.

    WHAT IS EXACT AND WHAT IS NOT. ``ex_closed`` and ``ex_comoving`` are the
    density matrix on the collective multiplet -- dimension ``N + 1 = 65``, so
    ``sesolve`` costs 0.4 s and ``mesolve`` 20 s, cheaper than the trajectories.
    They are here because the co-moving dissipator is *identically inert* at mean
    field (`eq:inert`) and therefore inert in TWA as well, so a trajectory run
    cannot show what it does to a quantum state: only the exact solution can, and
    it inverts. The memory arm has no exact counterpart by construction -- a
    non-Markovian Hermitian bath is not a Lindblad equation -- which is the whole
    reason the method exists.

    The co-moving axis ``n(t)`` is taken from the mean-field trajectory, which is
    the charitable choice: it hands that dissipator the axis it would have if it
    worked.
    """
    out = {"Omegas": np.array(BRACKET_OMEGAS)}
    ts = np.arange(0.0, T_MAX + 1e-9, 0.05)
    for Omega in BRACKET_OMEGAS:
        tag = f"{Omega:g}"
        case = base_case(Omega=Omega)
        # save_every=5 -> Nyquist 31.4 against omega_0 = 1.73. The default aliases
        # the magnon, and these panels are read as waveforms.
        # TWO co-moving arms, because they are two different dissipators and the
        # second is the one that can do anything. `comoving` gives every trajectory its own axis, which is the
        # identically-inert case of `eq:inert`. `comoving_sc` builds n(t) from the
        # ENSEMBLE-AVERAGED spin, iterated to self-consistency -- the
        # "direction of the trajectory-averaged spin, which does not necessarily
        # match the direction of spin at the level of trajectories". Reporting only
        # the first answers the easy question.
        _, _, sc_drift, sc_run = self_consistent_axis(
            case, 0.1, n_traj=n_traj, save_every=5)
        arms = {
            "closed": twa_run(case, kind="closed", n_traj=n_traj, save_every=5),
            "comoving": twa_run(case, kind="comoving", gamma=0.1, n_traj=n_traj,
                                save_every=5),
            "comoving_sc": sc_run,
            "markov": twa_run(case, kind="bath", n_traj=n_traj, save_every=5),
            "nm": twa_run(structured(case), kind="bath", n_traj=n_traj,
                          save_every=5),
        }
        out[f"sc_drift_{tag}"] = np.array(sc_drift)
        for name, run in arms.items():
            out[f"t_{tag}"] = run["t"]
            out[f"{name}_{tag}"] = run["sigma"]
            out[f"{name}_sem_{tag}"] = run["sem"]
        mf_t, mf = mean_field(case, T_MAX, DT / 4)
        dirs = mf / np.linalg.norm(mf, axis=1, keepdims=True)
        _, ex_cl = exact.closed(case, ts)
        _, ex_cm = exact.lindblad(case, 0.1, ts, n_table=(mf_t, dirs),
                                  comoving=True)
        out[f"t_exact_{tag}"] = ts
        out[f"ex_closed_{tag}"] = ex_cl
        out[f"ex_comoving_{tag}"] = ex_cm
        late = slice(len(run["sigma"]) * 4 // 5, None)
        print(f"  bracket Omega={Omega}: "
              + "  ".join(f"{k} {v['sigma'][late, 2].mean():+.3f}"
                          for k, v in arms.items())
              + f"  | exact co-moving sz {ex_cm[len(ex_cm) * 4 // 5:, 2].mean():+.3f}",
              flush=True)
    return out


def merge_resonance(tag: str | None = None) -> dict:
    """Concatenate one sweep's chunks into one file, sorted in ``Omega``.

    Reports what is missing rather than silently drawing a sparser curve: a
    preempted array task is the expected failure on the scavenger queue, and a
    sweep with a gap in it must not reach the figure unannounced.
    """
    # Anchored on the chunk index so that a tagged sweep (resonance_N32_3.npz)
    # and the untagged one do not merge into each other.
    stem = f"resonance_{tag}" if tag else "resonance"
    parts = sorted(glob.glob(os.path.join(DATA, f"{stem}_[0-9]*.npz")))
    if not parts:
        raise FileNotFoundError(f"no {stem}_[0-9]*.npz to merge")
    loaded = [np.load(p) for p in parts]
    out = {"omega_0": loaded[0]["omega_0"]}
    if "N" in loaded[0].files:
        out["N"] = loaded[0]["N"]
    order = np.argsort(np.concatenate([d["Omegas"] for d in loaded]))
    for key in loaded[0].files:
        if key in ("omega_0", "N"):
            continue
        out[key] = np.concatenate([d[key] for d in loaded])[order]
    n, lo, hi = len(out["Omegas"]), out["Omegas"][0], out["Omegas"][-1]
    step = np.diff(out["Omegas"])
    print(f"  merged {len(parts)} chunks -> {n} points on [{lo:g}, {hi:g}], "
          f"step {step.min():.4f}-{step.max():.4f}")
    if step.max() > 1.5 * step.min():
        print(f"  WARNING: uneven grid, a chunk is missing (largest gap "
              f"{step.max():.4f} against {step.min():.4f})")
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

# --- the (Omega, omega_c) map -------------------------------------------------
# Omega on the wide sweep's own span, coarser: 121 points at step 0.0417 against
# the 1-d sweep's 401 at 0.0125. A map is read for the SHAPE of a boundary, and a
# boundary located to 0.04 in Omega is located to better than the width of the
# line drawn on it; the 1-d cut keeps the fine grid for the two edges that are
# quoted as numbers.
MAP_N_OMEGA = 121
# Cutoff, log-spaced. The two ends are the paper's two bath arms exactly: the
# BOTTOM EDGE IS THE MEMORY ARM (omega_c = 1) and the TOP EDGE IS THE MARKOVIAN
# ARM (omega_c = 20 = 12 omega_0, which `panel_memory` established is converged to
# its instantaneous limit). The two curves an earlier figure drew as separate arms
# are the two horizontal cuts bounding this surface, which is the argument for
# drawing it.
#
# WHY IT STOPS AT 1 AND NOT LOWER. The control is `structured`, which rematches
# alpha so that gamma(omega_0) is constant along the axis -- and that match is
# EXPONENTIALLY expensive below omega_0, because J(omega_0) carries
# exp(-omega_0/omega_c). Measured: the matched alpha is 0.092 at omega_c = 1.08
# (4.6x the reference 0.02), 0.16 at 0.80, 0.87 at 0.45 and 18.7 at 0.25 -- 936x,
# and far outside the weak coupling the kernel is derived for. A first grid ran to
# 0.25 and its bottom row failed this panel's own falsification test: <sigma^z> at
# Omega = 0 came back 0.000 against 0.85 everywhere else, when it MUST be flat
# there (the undriven steady state is the Gibbs state of H_0 and knows nothing
# about the bath's shape). That is not memory physics, it is a bath 900 times too
# strong. The axis therefore ends where the rematch is still weak coupling.
MAP_CUTOFFS = tuple(float(x) for x in np.geomspace(1.0, 20.0, 16))


def panel_map(n_traj: int = N_TRAJ, chunk: int | None = None, chunks: int = 1,
              n_omega: int = MAP_N_OMEGA, N: int = 64,
              lo: float | None = None, hi: float | None = None,
              n_cut: int | None = None, s: float = 1.0,
              t_max: float = T_MAX) -> dict:
    r"""Late-window ``<sigma^z>`` over ``(Omega, omega_c)``: the phase diagram.

    ``alpha`` is rematched at every cutoff (`structured`), so ``gamma(omega_0)``
    is constant over the whole map and ``omega_c`` is a MEMORY knob rather than a
    disguised coupling knob -- the same control `panel_memory` uses, applied to a
    surface instead of four cuts.

    WHAT THE MAP CAN SHOW THAT THE CUTS CANNOT. The two bath arms of the earlier figure are
    two values of one parameter, and drawn as two curves they invite the reading
    that Markovian and non-Markovian are two kinds of physics. They are two ends
    of a continuous axis, and the questions worth asking are about how the surface
    moves along it: whether the tongue edge tracks ``omega_mag(omega_c)/2``
    continuously (the Lamb-shift mechanism, which would make the boundary a curve
    with a predicted shape rather than two points), and whether the high-``Omega``
    region where the bath holds MORE order than the closed system survives all the
    way to the Markovian edge or is a memory effect.

    Chunked over ``Omega`` like `panel_resonance`, interleaved for the same
    reason: a preempted task leaves a sparser map, not a hole.

    ``lo``/``hi`` narrow the drive axis, the same override `panel_resonance`
    carries and for the same reason: at fixed cost, resolution is worth spending
    where the boundary is. Everything above ``Omega = 2.5`` is flat to the line
    width at every cutoff, so a grid over [0, 5] spends half its points on the
    part of the map with no structure in it.
    """
    Omegas = omega_grid(n=n_omega) if (lo is None and hi is None) else \
        omega_grid(lo=(0.0 if lo is None else lo),
                   hi=(5.0 if hi is None else hi), n=n_omega)
    if chunk is not None:
        Omegas = Omegas[chunk::chunks]
    # THE CUTOFF AXIS IS THE COARSE ONE. `MAP_CUTOFFS` holds 16 values, and at
    # that count the drawn map bands visibly in the vertical: the boundary is a
    # smooth curve in (Omega, omega_c) and 16 rows render it as a staircase.
    # Resolution on this axis is worth more than on Omega, where 181 points
    # already resolve an edge that moves by 0.1 over the whole range.
    cut = (np.array(MAP_CUTOFFS) if n_cut is None
           else np.geomspace(MAP_CUTOFFS[0], MAP_CUTOFFS[-1], n_cut))
    grid = np.empty((len(Omegas), len(cut)))
    err = np.empty_like(grid)
    rms = np.empty_like(grid)
    prev = np.empty_like(grid)
    for i, Omega in enumerate(Omegas):
        for j, omega_c in enumerate(cut):
            # ORDER MATTERS. Rematch the cutoff FIRST, at the reference
            # exponent, then rematch the exponent at that cutoff: both steps hold
            # gamma(omega_0) fixed, so the product does too, and the only thing
            # that varies over the whole surface is the bath's shape.
            case = structured(base_case(Omega=float(Omega), N=N), float(omega_c))
            if s != 1.0:
                case = matched_s(case, s)
            run = twa_run(case, kind="bath", n_traj=n_traj, t_max=t_max,
                          save_every=RES_SAVE_EVERY)
            grid[i, j], err[i, j] = order_parameter(run)
            # The rms alongside the mean, from the SAME trajectories. It costs
            # nothing and it is the observable the three-method figure reports,
            # so the two figures can be checked against each other without
            # rerunning this surface. See `make_mapcheck`.
            k = max(1, int(LATE * len(run["t"])))
            rms[i, j] = float(np.sqrt(run["szz"][-k:].mean()))
            # Steady-state guard: the same average over the PREVIOUS window. If
            # these differ the late window is not a fixed point and the reported
            # number depends on t_max. Saved, not asserted -- the figure script
            # reports the worst drift.
            prev[i, j] = float(run["sigma"][-2 * k:-k, 2].mean())
        print(f"  map Omega={Omega:.4f}: "
              + " ".join(f"{v:+.3f}" for v in grid[i]), flush=True)
    # The closed reference along the same Omega grid, so the map can be read as a
    # DIFFERENCE from the bath-free case as well as in absolute terms. One extra
    # run per Omega against sixteen, i.e. 6 % more for the thing every question
    # above is really asking.
    closed = np.array([order_parameter(
        twa_run(base_case(Omega=float(Om), N=N).at(alpha=0.0), kind="closed",
                n_traj=n_traj, t_max=t_max,
                save_every=RES_SAVE_EVERY))[0] for Om in Omegas])
    return {"Omegas": Omegas, "cutoffs": cut, "sz": grid, "sem": err,
            "rms": rms, "sz_prev": prev, "t_max": t_max,
            "closed": closed, "omega_0": base_case().omega_0, "N": N, "s": s}


def merge_map(tag: str | None = None) -> dict:
    """Concatenate the map's chunks, sorted in ``Omega``. See `merge_resonance`."""
    stem = f"map_{tag}" if tag else "map"
    parts = sorted(glob.glob(os.path.join(DATA, f"{stem}_[0-9]*.npz")))
    if not parts:
        raise FileNotFoundError(f"no {stem}_[0-9]*.npz to merge")
    loaded = [np.load(p) for p in parts]
    Om = np.concatenate([d["Omegas"] for d in loaded])
    order = np.argsort(Om)
    out = {"Omegas": Om[order], "cutoffs": loaded[0]["cutoffs"],
           "omega_0": loaded[0]["omega_0"]}
    if "N" in loaded[0].files:
        out["N"] = loaded[0]["N"]
    for key in ("sz", "sem", "rms", "sz_prev"):
        out[key] = np.concatenate([d[key] for d in loaded])[order]
    out["closed"] = np.concatenate([d["closed"] for d in loaded])[order]
    step = np.diff(out["Omegas"])
    print(f"  merged {len(parts)} chunks -> {len(out['Omegas'])} x "
          f"{len(out['cutoffs'])} grid on [{out['Omegas'][0]:g}, "
          f"{out['Omegas'][-1]:g}], step {step.min():.4f}-{step.max():.4f}")
    return out


PANELS = {
    "trace": panel_trace,
    "bracket": panel_bracket,
    "comoving": panel_comoving,
    "memory": panel_memory,
    "resonance": panel_resonance,
    "spectrum": panel_spectrum,
    "map": panel_map,
}


def data_path(what: str) -> str:
    return os.path.join(DATA, f"{what}.npz")


def save(what: str, payload: dict) -> str:
    """Write ``data/<what>.npz`` atomically, and refuse a non-finite result.

    A run that produced NaN must not land on disk: the plotting script would draw
    a gap and the gap would look like physics. `magnon_peak` returns NaN
    *deliberately* for a mode that has no peak, so that one key is exempt by name
    rather than by pattern.
    """
    os.makedirs(DATA, exist_ok=True)
    # Panel (f) reports NaN *deliberately* for a drive frequency at which the
    # magnon has no identifiable peak, and the weight of a missing peak is missing
    # too -- hence both the position and the `_weight` keys are exempt, by name.
    allowed = {"closed", "markov", "nm", "closed_width", "markov_width",
               "nm_width", "closed_gap", "markov_gap", "nm_gap",
               "closed_gapwidth", "markov_gapwidth", "nm_gapwidth"}
    bad = [k for k, v in payload.items()
           if isinstance(v, np.ndarray) and v.dtype.kind == "f"
           and not np.all(np.isfinite(v))
           and not (what == "spectrum" and k in allowed)]
    if bad:
        raise SystemExit(f"NON-FINITE in {what}: {bad}. Nothing written.")
    path = data_path(what)
    # The suffix must already be `.npz`: `np.savez` APPENDS `.npz` to any name
    # that lacks it, so a temporary called `<path>.tmp` is silently written as
    # `<path>.tmp.npz` and the `os.replace` below fails with FileNotFoundError --
    # after the whole sweep has been computed. That cost one 25-minute run.
    tmp = path + ".tmp.npz"
    np.savez(tmp, **payload)
    os.replace(tmp, path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--what",
                    choices=list(PANELS) + ["all", "resonance-merge", "map-merge"],
                    required=True)
    ap.add_argument("--n-traj", type=int, default=N_TRAJ)
    ap.add_argument("--n-omega", type=int, default=None,
                    help="points in the Omega sweep of panels (c) and (d)")
    ap.add_argument("--chunk", type=int, default=None,
                    help="resonance only: this task's interleaved slice of the "
                         "Omega grid, written to resonance_<chunk>.npz")
    ap.add_argument("--chunks", type=int, default=1)
    # Atom number, for the 1/N study. Free for a collective spin: the state is one
    # vector of length N/2 whatever N is, so the cost does not move with it.
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--arms", default=None,
                    help="comma-separated subset of "
                         "closed,comoving,comoving_sc,markov,nm")
    ap.add_argument("--n-cut", type=int, default=None, dest="n_cut",
                    help="cutoff-axis resolution for --what map (default 16)")
    ap.add_argument("--omega-lo", type=float, default=None,
                    help="sweep lower limit; default 0")
    ap.add_argument("--omega-hi", type=float, default=None,
                    help="sweep upper limit; default 5")
    ap.add_argument("--s", type=float, default=1.0, dest="s_exp",
                    help="bath exponent; alpha is rematched so gamma(omega_0) "
                         "is unchanged, so this is a pure shape knob")
    ap.add_argument("--tag", default=None, help="output suffix, e.g. N32")
    ap.add_argument("--t-max", type=float, default=None, dest="t_max",
                    help="run length; the map's default 200 is NOT a steady "
                         "state at every (Omega, omega_c) -- see make_mapcheck")
    args = ap.parse_args()

    if args.what == "resonance-merge":
        print("[resonance-merge]", flush=True)
        stem = f"resonance_{args.tag}" if args.tag else "resonance"
        print(f"  -> {save(stem, merge_resonance(args.tag))}", flush=True)
        return
    if args.what == "map-merge":
        print("[map-merge]", flush=True)
        stem = f"map_{args.tag}" if args.tag else "map"
        print(f"  -> {save(stem, merge_map(args.tag))}", flush=True)
        return

    wanted = list(PANELS) if args.what == "all" else [args.what]
    for what in wanted:
        print(f"[{what}]", flush=True)
        kw = {"n_traj": args.n_traj}
        if what == "spectrum":
            kw["N"] = args.N
            if args.tag:
                kw["res_tag"] = args.tag
        if what == "map":
            if args.n_omega is not None:
                kw["n_omega"] = args.n_omega
            if args.chunk is not None:
                kw["chunk"], kw["chunks"] = args.chunk, args.chunks
            kw["N"] = args.N
            if args.omega_lo is not None:
                kw["lo"] = args.omega_lo
            if args.omega_hi is not None:
                kw["hi"] = args.omega_hi
            if args.n_cut is not None:
                kw["n_cut"] = args.n_cut
            kw["s"] = args.s_exp
            if args.t_max is not None:
                kw["t_max"] = args.t_max
        if what == "resonance":
            if args.n_omega is not None:
                kw["n_omega"] = args.n_omega
            if args.chunk is not None:
                kw["chunk"], kw["chunks"] = args.chunk, args.chunks
            kw["N"] = args.N
            if args.omega_lo is not None:
                kw["lo"] = args.omega_lo
            if args.omega_hi is not None:
                kw["hi"] = args.omega_hi
            if args.arms:
                kw["arms"] = tuple(a.strip() for a in args.arms.split(","))
        started = time.time()
        name = what
        if what in ("resonance", "spectrum", "map"):
            if args.tag:
                name = f"{name}_{args.tag}"
        if what in ("resonance", "map"):
            if args.chunk is not None:
                name = f"{name}_{args.chunk}"
        path = save(name, PANELS[what](**kw))
        print(f"  -> {path}  ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
