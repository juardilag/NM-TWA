r"""Driver: one waiting time -> ``S(w)``, ``chi''(w)``, and the trace ``<A>(t)``.

Everything expensive happens here, in batches, because the two-time estimator
needs the *ensemble* and not just its mean. `twax.solve` will batch internally,
but it concatenates the states afterwards, which is precisely what does not fit:
a 650-unit run saved every 0.2 units is 3250 snapshots, and at 4x10^5
trajectories that is 400 GB of ensemble no matter how it is scheduled. So the
batching is done here, one solve pair at a time, and each batch is reduced to its
correlator before the next one starts.

Three things have to be right about that reduction, and each is a way to get a
plausible wrong answer:

* **The kicked and reference runs share a PRNG key.** ``chi`` is their difference,
  which is a small number; with independent noise it is a difference of two large
  noisy numbers and the estimator needs orders of magnitude more trajectories.
* **The connected subtraction uses the global mean, not the batch mean.**
  Subtracting each batch's own ``<A>`` would remove a piece of the very
  fluctuation being measured, biasing ``C`` low by ``1/batch``. So the raw
  correlator and the mean trace are accumulated separately and the subtraction
  happens once, at the end.
* **``C`` and ``chi`` are truncated to the same longest lag and regularised with
  the same ``eta``.** They are two transforms of two finite records; give them
  different windows and their ratio stops being an FDR and starts being a
  statement about the two windows.

Origins are averaged only over the window *after* the kick. Before it the state
is a different state -- that is the whole point of a waiting time -- and letting
`twax.reduce.correlation` average over the full record would silently mix them.

Run:  python run.py --help
"""
from __future__ import annotations

import argparse
import inspect
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

import twax
from twax import reduce as red

import dicke_fdr as m
from dicke_fdr import PROBES, Case

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# 0.01, halved. This is the fix for what looked like a non-thermal steady state in
# the ordered phase, and it was the largest remaining error after the regulator.
# Fitting T_eff to the ordered equilibrium curve -- one parameter, and the FDR holds
# at the wrong temperature rather than failing:
#
#   run                     T_eff    excess   mean dev   chi2/pt
#   dt 0.02, mem 60, N 64   0.6358   +6.0%    -0.0174     1.18
#   mem_time 150            0.6415   +6.9%    -0.0181     0.94   <- not the kernel
#   N = 128                 0.6309   +5.1%    -0.0158     1.00   <- weak 1/N part
#   N = 256                 0.6203   +3.4%    -0.0102     0.62
#   dt 0.01                 0.5974   -0.4%    +0.0004     0.19   <- it was the step
#
# It is integrator energy drift, so it accumulates with RUN LENGTH: T_eff = 0.611,
# 0.614, 0.637 at t_p = 80, 250, 3000, and the normal phase's short runs never showed
# it (0.6001 at t_p = 150). That is also why every earlier check missed it -- they
# were all run at t_p <= 150 where the drift is below the noise.
DT = 0.01
# 60 time units. The sub-Ohmic kernel is power-law, ``tau^{-3/2}`` at s = 1/2, so
# it never fully decays; what makes the truncation harmless is that the remaining
# tail is slowly varying, and its Fourier weight sits at w ~ 1/tau_cut = 0.017,
# below the plotted band. Checked by convergence (tau_mem = 150, App. D).
MEM_TIME = 60.0
# Lag resolution of the correlator, in time units. Nyquist pi/0.2 = 15.7, far
# above the w <= 4 asked for; the cost of a finer grid is the ensemble that has
# to be held, so this is set by the bandwidth needed and nothing else.
D_TAU = 0.2
W_MAX = 4.0
N_W = 200
# Longest lag, as a fraction of the measurement window. The textbook choice is
# 0.5, because a lag L is averaged over only `n - L` time origins and the far end
# of the record is correspondingly noisy. 0.8 is taken here instead, deliberately
# buying resolution with error bar: the lowest frequency a record of length
# tau_max can resolve is 2 pi * 3 / tau_max (three cycles), so 0.5 -> 0.8 moves
# the aging curves' floor from w = 0.38 down to 0.24 and the equilibrium curves'
# from 0.075 to 0.047. The cost is visible rather than hidden -- the longest lags
# rest on 20% of the origins, and the per-batch error bars show it.
TAU_FRAC = 0.8


def geom_omega(n=N_W, lo=0.01, hi=W_MAX):
    """Geometric frequency grid: the panels are log in ``w``, so sample that way."""
    return np.geomspace(lo, hi, n)


def measure(
    case: Case,
    *,
    t_pulse: float,
    post_window: float,
    n_traj: int,
    batch: int,
    eta: float,
    eps: float,
    tau_max: float | None = None,
    dt: float = DT,
    mem_time: float = MEM_TIME,
    d_tau: float = D_TAU,
    seed: int = 0,
    anchored: bool = False,
    omega=None,
    verbose: bool = True,
) -> dict:
    r"""Run one waiting time and reduce it.

    Args:
        case: Model parameters, including which of the two places the bath is.
        t_pulse: Waiting time ``t_p``. The kick starts here and the measurement
            window runs from here to the end.
        post_window: Length of that window.
        n_traj: Total trajectories.
        batch: Trajectories per solve pair. Set by device memory: the ensemble
            held is ``batch * (t_pulse + post_window) / d_tau * 5`` doubles.
        eta: Transform regulator (see `dicke_fdr.regularize`).
        eps: Kick amplitude. Response is linear in it, which is a claim to check
            by halving (`tsw_T030_tp4800_eps025`).
        tau_max: Longest lag used for both ``C`` and ``chi``. Default ``None``,
            meaning half the window, the usual choice for an origin-averaged
            correlator (the longest lags see the fewest origins).
        dt: Integrator step.
        mem_time: Memory-window length in time units.
        d_tau: Spacing of the saved lag grid.
        seed: PRNG seed. Batches get ``fold_in`` keys off it.
        anchored: Measure ``C(tau) = <A(t_p + tau) A(t_p)>`` at the single origin
            ``t_p`` instead of averaging over every origin in the window. Default
            False.

            **This is what lets an aging curve reach low frequency.** With origin
            averaging, the only way to resolve small ``w`` is a long window, and a
            long window on a young state averages ``C`` over ages ``t_p`` to
            ``t_p + W`` -- so the curve stops describing the state at ``t_p`` and
            the label is a lie. Anchoring fixes the age by construction, so
            ``tau_max`` can be as long as the run without smearing anything, and
            the record reaches ``w ~ 2 pi * 3 / tau_max`` as usual. It is also the
            standard two-time object of aging dynamics, ``C(t_w + tau, t_w)``.

            It additionally removes the inconsistency that was breaking these
            curves outright: ``chi`` is *already* anchored at the kick, so
            origin-averaging ``C`` paired two different constructions, and their
            ratio broke the stationarity bound. Anchored, both sides describe the
            same state at the same age.

            The cost is variance. Origin averaging buys roughly
            ``window / correlation_time`` independent estimates per trajectory --
            about 25 here -- so the error bar grows by ~5x at matched statistics.
            That is a visible cost, not a hidden one: the bars are plotted.
        omega: Frequency grid. Default `geom_omega`.
        verbose: Print progress per batch.

    Returns:
        A dict of numpy arrays, ready for ``np.savez``.
    """
    omega = geom_omega() if omega is None else np.asarray(omega)
    save_every = int(round(d_tau / dt))
    n_steps = int(round((t_pulse + post_window) / dt / save_every)) * save_every
    i_kick = int(round(t_pulse / dt / save_every))
    tau_max = TAU_FRAC * post_window if tau_max is None else tau_max
    max_lag = int(round(tau_max / d_tau))

    bath = case.bath(mem_time)
    f = m.drift(case, dt, t_kick=i_kick * save_every * dt)
    A = m.observable(case)
    solve_kw = dict(
        dt=dt, n_steps=n_steps, baths=bath, mem_window=int(round(mem_time / dt)),
        save_every=save_every, observables={"A": A}, project=None if case.linear else twax.renormalize("spin"),
        mem_float32=False,   # double-precision memory history, as the data were made
    )
    # Linearized spins do not rotate: keep the Heun step (the only one in older twax).
    if case.linear and "stepper" in inspect.signature(twax.solve).parameters:
        solve_kw["stepper"] = "heun"

    n_batch = int(np.ceil(n_traj / batch))
    per_batch_C, per_batch_chi, weights = [], [], []
    mean_ref = np.zeros(n_steps // save_every + 1)
    mean_kick = np.zeros(n_steps // save_every + 1)
    sq_ref = np.zeros(n_steps // save_every + 1)   # <A^2>(t): relaxation of the fluctuations
    hops, done, t0 = 0.0, 0, time.time()

    for b in range(n_batch):
        size = min(batch, n_traj - done)
        state_key, noise_key = jax.random.split(jax.random.fold_in(
            jax.random.PRNGKey(seed), b))
        z0 = m.initial_state(state_key, case, size)

        ref = twax.solve(f, z0, args=0.0, key=noise_key, save_states=True, **solve_kw)
        kick = twax.solve(f, z0, args=eps, key=noise_key, **solve_kw)

        window = jax.tree.map(lambda leaf: leaf[i_kick:], ref.states)
        sliced = red.Result(times=ref.times[i_kick:], states=window, n_traj=size)
        c = red.correlation(sliced, A, max_lag=max_lag,
                            origin=0 if anchored else None)
        values = np.asarray(jnp.real(c.values))

        per_batch_C.append(values)
        per_batch_chi.append(np.asarray(kick.expect["A"] - ref.expect["A"])
                             [i_kick : i_kick + max_lag + 1] / eps)
        weights.append(size)
        mean_ref += size * np.asarray(ref.expect["A"])
        sq_ref += np.asarray(jnp.sum(jax.vmap(jax.vmap(A))(ref.states) ** 2, axis=1))
        mean_kick += size * np.asarray(kick.expect["A"])
        hops += size * m.hop_fraction(window, case)
        done += size
        if verbose:
            print(f"    batch {b + 1}/{n_batch}  n={done}  "
                  f"hop={hops / done:.4f}  {time.time() - t0:.0f}s", flush=True)

    weights = np.asarray(weights, dtype=float)
    per_batch_C = np.asarray(per_batch_C)
    per_batch_chi = np.asarray(per_batch_chi)
    raw = weights @ per_batch_C / done
    raw_sem = np.sqrt(weights @ (per_batch_C - raw) ** 2 / done / max(n_batch - 1, 1))
    mean_ref /= done
    mean_kick /= done
    var_ref = sq_ref / done - mean_ref**2

    # Connected, with the GLOBAL mean and matching whatever origin convention
    # `correlation` used -- see the module docstring on why this is not per batch.
    tail = mean_ref[i_kick:]
    disconnected = (tail[: max_lag + 1] * tail[0] if anchored else np.array([
        np.mean(tail[lag:] * tail[: len(tail) - lag]) for lag in range(max_lag + 1)]))
    lags = d_tau * np.arange(max_lag + 1)

    corr = red.Correlation(lags=jnp.asarray(lags), values=jnp.asarray(raw - disconnected),
                           sem=jnp.asarray(raw_sem))
    chi_t = red.Correlation(
        lags=jnp.asarray(lags),
        values=jnp.asarray((mean_kick - mean_ref)[i_kick : i_kick + max_lag + 1] / eps),
        sem=None)

    S, chi2 = m.spectra(corr, chi_t, jnp.asarray(omega), eta=eta, dt=dt)

    # Error bar on the RATIO, from the spread of the same estimator over batches.
    # Not a nicety: the broken-phase spin panel has a healthy S and a chi'' at the
    # noise floor, so the ratio scatters wildly around zero. Without a bar that
    # reads as a failed measurement; with one it reads as what it is, a ratio
    # consistent with zero -- fluctuation with no dissipation to balance it.
    # Batches are independent (their own state and noise keys), so their spread is
    # the honest uncertainty, and taking it on the ratio rather than propagating
    # from S and chi'' keeps their strong correlation.
    ratios = []
    for c_b, x_b in zip(per_batch_C, per_batch_chi):
        S_b, chi_b = m.spectra(corr._replace(values=jnp.asarray(c_b - disconnected)),
                               chi_t._replace(values=jnp.asarray(x_b)),
                               jnp.asarray(omega), eta=eta, dt=dt)
        ratios.append(chi_b / S_b)
    ratios = np.asarray(ratios)
    ratio_sem = np.std(ratios, axis=0, ddof=1) / np.sqrt(n_batch) if n_batch > 1 \
        else np.full_like(S, np.nan)

    times = dt * save_every * np.arange(len(mean_ref))
    return dict(
        omega=omega, S=S, chi2=chi2, ratio=chi2 / S, ratio_sem=ratio_sem,
        lags=lags, C=np.asarray(corr.values), C_sem=raw_sem,
        chi_t=np.asarray(chi_t.values),
        times=times, A_mean=mean_ref, A_kick=mean_kick, A_var=var_ref,
        t_pulse=t_pulse, window=post_window, eta=eta, eps=eps, tau_max=tau_max,
        # The two PROPAGATION knobs, stored because a reader of the file cannot
        # otherwise recover them, and one of them is needed to re-transform it:
        # `spectra` divides out the kick's own transform p~(w, dt), so a file run
        # at dt/2 re-analysed at the default dt is deconvolved with the wrong
        # pulse width and picks up a slice of chi'. Absent from every file written
        # before this line existed, so readers must default rather than require.
        dt=dt, mem_time=mem_time,
        n_traj=done, hop=hops / done, T=case.T, g=case.g, N=case.N,
        where=case.where, probe=case.probe, axis=case.axis, s=case.s, alpha=case.alpha,
        omega_c=case.omega_c,
    )


# ---------------------------------------------------------------------------
# What the two figures are made of
# ---------------------------------------------------------------------------

# Waiting times per phase: two non-stationary and one equilibrated (only
# "equilibrium" is used for the paper, with --t-p set on the command line). The short window is what an aging
# state demands -- observed for longer than its own aging time, a non-stationary
# state stops being a state -- and it is paid for with a coarser `eta`.
# Both recipes now use the SAME 500-unit window and the same regulator, so every
# curve in a panel is transformed identically and reaches the same w = 0.047.
# What differs is the correlator's origin convention, and it differs because the
# states differ:
#
#   AGING (anchored)  C(tau) = <A(t_p + tau) A(t_p)>, one origin. The only
#       construction whose age is fixed, hence the only one a long window does not
#       corrupt -- and the one that pairs correctly with the kick-anchored chi.
#       Precise at low w, noisy at high w (no averaging for fast components).
#   EQUILIBRIUM       origin-averaged. A stationary state has no age to smear, so
#       the averaging is free precision: ~24x smaller error bars, measured.
#
# Verified consistent where they overlap: 0.286 vs 0.271 at w = 0.4, 0.557 vs
# 0.544 at w = 0.8, on the same run.
SHORT = dict(post_window=100.0, eta=0.02)
LONG = dict(post_window=500.0, eta=3e-3)

# TESTED DEAD END, recorded so it is not re-derived: SHORT with
# ``post_window=500, eta=3e-3, anchored=True``.
#
# The aim was to give the aging curves the equilibrium curves' low-frequency
# reach. Anchoring is the right tool for it -- it fixes the age by construction,
# so a long window cannot smear the waiting time, and it pairs correctly with the
# kick-anchored chi (bound violations went to 0%, and the curves did reach
# w = 0.047, agreeing with the origin-averaged estimate in the overlap).
#
# It nevertheless makes the figure worse, because it answers a question that has
# no answer. C(t_p + tau, t_p) fixes ONE time argument; the lag still runs out to
# tau = 400, so the low-frequency content is dominated by late times at which the
# system has already relaxed. Measured, cavity normal phase, mean |ratio - tanh|:
#
#     t_p =            3      50     150
#     origin-averaged  0.086  0.059  0.013     <- a legible aging sequence
#     anchored         0.170  0.018  0.013     <- t_p = 50 now equals equilibrium
#
# and in the broken phase all three curves collapsed onto each other. The aging
# separation, which is the point of the panel, disappears.
#
# The honest statement is that a young state has no low-frequency FDR to measure:
# resolving w takes a time ~1/w, during which the state stops being young. So the
# aging curves keep the short window and stop at w ~ 0.24, and that floor is
# physics rather than a limitation of the estimator.

# Waiting times, MEASURED rather than chosen. A longer run without the pulse gave the trace
# to t = 6000 and reports how far <A> still is from its asymptote; the
# "equilibrium" entry below is the first time that gap is inside the Monte-Carlo
# noise. Reading it off the eye instead is how a curve gets labelled equilibrium
# while sitting 37% away from it -- which is exactly what happened here.
#
#   cavity bath, g=2:  a_inf = -16.05, and <a_x> is off by
#       t = 100   200   450   900   1500   2500   5500
#         142%   92%   37%   8.4%   0.9%   1.1%   0.2%
#   spin bath, g=2:   inside 5% from t = 100 onwards -- the broken phase barely
#         moves when the bath cannot relax it (see the README), so its
#         equilibrium comes far earlier, not later.
#
# Hence the two figures do not share the superradiant column. The normal phase
# rings down within ~50 in both and needs none of this.
#
# The earliest superradiant time is 20 rather than 15: at 15 the ratio broke the
# quantum bound |chi''| <= S in several bands, which is the estimator's aging
# inconsistency showing rather than the state -- C is averaged over time origins
# across the window while chi is anchored at the kick, so once the window is many
# times the waiting time the two describe different states.
TIMES = {
    # TWO waiting times, not three. On the Gaussian regulator the middle curve is
    # no longer distinguishable from equilibrium -- separation 0.010 at t_p = 50
    # against 0.170 at t_p = 3 -- and the normal phase relaxes inside 5% of its
    # asymptote by t = 57, so there is no room for a third. Cutting the lag window in
    # half does not bring the t_p = 50 aging back (+0.0033 -> +0.0063), which is what
    # says the state has genuinely relaxed rather than been averaged over.
    #
    # Scanned rather than assumed -- separation from the equilibrium curve:
    #   t_p    1      3      10     20     50
    #        0.876  0.170  0.054  0.047  0.010
    # t_p = 1 separates five times more than 3 and is useless for it: at +0.61 from
    # tanh it is not a curve near the prediction, it leaves the panel. t_p = 3 is the
    # other extreme of usable -- it sits inside the first ringing lobe, and its noise
    # is a property of the state, not the ensemble size (sem 0.018 against 0.007 at
    # t_p = 10, from origin variance across a violently non-stationary state).
    #
    # 3 and 20, at 120k trajectories. The approach here is OSCILLATORY -- <a_x> rings
    # through zero until t ~ 30 -- so the deviation is not monotone in t_p and each
    # candidate had to be measured. Separation from the equilibrium curve, over the
    # measured band [0.24, 1.2]:
    #
    #   t_p      1      2      3      5      7     10     20     50
    #   sep   0.394  0.181  0.063  0.069  0.013  0.012  0.006  0.006
    #   dev  +0.092 -0.007 -0.048 +0.006 -0.003 -0.003 -0.001 -0.002
    #   max r  17.7   12.3   1.30   9.35   1.15   1.10   1.75   0.95
    #
    # 1 and 5 are unusable for the same reason, and it is not noise: at +0.6 and +0.35
    # from tanh they are not curves near the prediction, and t_p = 5 keeps sem = 0.043
    # even at 120k, so the scatter is the state's, not the ensemble's. 10 and 20 are
    # TWO curves, because the third would be noise dressed as evolution. Measured over
    # the well-conditioned band [0.24, 0.95] -- the antiresonance is excluded, and it
    # has to be: t_p = 20's whole apparent separation (0.052 over the full band) lives
    # at w ~ Delta where S is 0.3% of peak, and outside that region it is 0.0063
    # against its own error bar of 0.0030.
    #
    # Reading the table: t_p = 2 and 5 have LARGE separation with ~zero mean deviation,
    # which means they oscillate around tanh with amplitude ~0.18 rather than sitting
    # below it -- the ringing imprinted on the spectrum -- and their ratio reaches 9-12
    # somewhere in band. Only t_p = 3 has a coherent offset (-0.048) and stays on scale
    # (1.30). 7, 10, 20 and 50 are all relaxed: the separation saturates at 0.006.
    #
    # So the FDR here thermalises by t ~ 7, well before <a_x> does (t ~ 57), and there
    # is no room for an intermediate curve. The young curve's noise is bought down with
    # trajectories instead -- sem 0.018 at 40k, 0.010 at 120k -- which does not change
    # which state is measured, as moving t_p would.
    ("cavity", "normal"): (3.0, 150.0),
    # The equilibrium point sits at 3000, not the 1500 where that run
    # first put it. 1500 is already within 0.9% of the asymptote, so the ratio
    # does not move -- but a sub-Ohmic bath approaches algebraically, and at 1500
    # the inset trace still has visible slope on a log axis. 3000 buys nothing
    # numerically and everything for the claim the panel is making.
    # 80 and 250, chosen by scanning rather than by eye, and NOT by moving the
    # young curve toward the quench. The ordered phase's <a_x> falls into the
    # well until t ~ 80, so the state gets FURTHER from thermal as it goes --
    # separation from the equilibrium curve, mean |dr| over the plotted band:
    #
    #   t_p    5     10     20     30     50     80    120  |  200    300    450
    #        0.048  0.054  0.059  0.066  0.073  0.080  0.079 | 0.051  0.029  0.020
    #
    # The maximum is at the bottom of the plunge, and t_p = 5 -- the intuitive
    # "as young as possible" -- is the *worst* of them. 250 then splits the
    # remaining gap to equilibrium about evenly.
    #
    # The young curve is also nearly blind to t_p on its own: with the standard
    # 100-unit origin window its effective age is set by the WINDOW, not by t_p
    # (t_p = 5 and 20 differ by 0.008). Halving the window to 50 does raise the
    # separation ~0.007, but takes the record's reach from w = 0.236 to 0.471 and
    # so deletes the lower half of the band. Not worth it.
    # TWO curves. At dt = 0.01 all three waiting times are thermal at the bath
    # temperature -- T_eff = 0.6025 / 0.6038 / 0.5992 with chi2/pt 0.10 / 0.33 / 0.17
    # -- so a third curve adds a third line on top of the same prediction. 80 and 3000
    # are the two that make the point: at t_p = 80 the order parameter is 147% from
    # its final value (<a_x> = -39.9 against -16.2, near the bottom of an excursion
    # reaching -40.4 at t = 62) and the ratio is already thermal.
    #
    # The whole scan, at dt = 0.01 and the standard 100-unit window, is thermal:
    #   t_p       2       5      10      20      40      80     250    3000
    #   T_eff  0.5965  0.5895  0.5959  0.5992  0.6022  0.6025  0.6038  0.5992
    # Pinning the age with a 20-unit window instead does NOT resolve anything: it
    # forces eta = 0.125, and the t_p = 3000 control -- known thermal -- then reads
    # T_eff = 0.6679, so the window alone manufactures +11%. Age resolution and
    # frequency resolution are conjugate here and the record cannot afford both.
    ("cavity", "superradiant"): (80.0, 3000.0),
    # Matched to the a_x panels, so the conjugate-quadrature check compares the same
    # states rather than a different pair of waiting times.
    ("cavity_y", "normal"): (3.0, 150.0),
    ("cavity_y", "superradiant"): (80.0, 3000.0),
    # Two, like the cavity figures. The middle curve was dropped there because on the
    # Gaussian regulator it stopped being distinguishable from equilibrium -- the
    # separation it appeared to have was the regulator's error, which scales with eta
    # and so hit the short-window curves ~8x harder than the equilibrium one. The
    # same argument applies here until measured otherwise, and the spin runs in flight
    # still write all three labels, so a middle curve can be restored from cache if
    # the numbers turn out to support one.
    ("spin", "normal"): (3.0, 150.0),
    ("spin", "superradiant"): (20.0, 450.0),
    # Matched to the cavity figure, so the comparison is the same states.
    ("cavity_sx", "normal"): (3.0, 150.0),
    ("cavity_sx", "superradiant"): (80.0, 3000.0),
}
GS = {"normal": 0.4, "superradiant": 2.0}


def _aging(where: str, t_p: float) -> dict:
    r"""Measurement recipe for a non-stationary curve at waiting time ``t_p``.

    The cavity probe tolerates the standard 100-unit window. The **spin** probe
    does not, and `aging_scan.py` is where that was measured: ``<sigma^y>`` rings
    violently until ``t ~ 100``, so origins spread across a 100-unit window at
    ``t_p = 50`` sample genuinely different states and the ratio goes *negative*
    below ``w ~ 0.5``. Matching the window to the waiting time keeps every origin
    inside one state, and the same scan shows it works:

        t_p  window   unphysical   r(0.3)      (tanh = 0.245)
         50     100        0.8%    -0.223      <- origins span the ringing
         50      50        0.0%    +0.065      <- a clean aging curve

    The price is frequency reach -- a 50-unit window resolves only ``w > 0.47`` --
    which is the same trade the aging curves make everywhere, just harder here.
    ``eta`` is a resolution and cannot outrun the record, so it scales with the
    window rather than being a constant.
    """
    window = 100.0 if where.startswith("cavity") else max(50.0, t_p)
    return dict(post_window=window, eta=max(3e-3, 2.5 / window))


# Two or three waiting times per panel, and two is now the honest default for the
# cavity. The three-curve ladder both panels used to show was substantially the
# Lorentzian regulator: its error is -0.175 eta, the aging curves run at eta = 0.025
# against the equilibrium curve's 0.003, so every short-window curve was displaced
# downward ~8x more than the equilibrium one -- in proportion to its regulator, not
# its age. On the Gaussian the middle curve is no longer distinguishable from
# equilibrium (normal phase: mean deviation +0.0033 against +0.0010), so drawing it
# would be claiming a separation the data does not have.
LABELS = {2: ("early", "equilibrium"), 3: ("early", "mid", "equilibrium")}


def phase_spec(where: str, phase: str) -> dict:
    """``g`` and the ``(label, t_p, measurement)`` triples for one panel."""
    ts = TIMES[(where, phase)]
    return dict(g=GS[phase],
                times=[(lab, t, LONG if lab == "equilibrium" else _aging(where, t))
                       for lab, t in zip(LABELS[len(ts)], ts)])

# The two figures, and the one line that separates them. Everything else --
# ``alpha``, ``N``, ``T``, the exponent, the waiting times, the estimator -- is
# deliberately shared, because the comparison is only legible if the bath
# placement is the sole difference.
#
# ``eps`` differs only because the two probes carry different units, not because
# one needed more pushing.
FIGURES = {
    "cavity": dict(where="cavity", probe="cavity", eps=0.2),
    # BACK TO sigma^x, after the cavity figure showed that what looked like a probe
    # failure was mostly two estimator bugs. The old rejection of sigma^x in the
    # broken phase (bands scattered between -5 and +8) was measured with the
    # Lorentzian regulator and dt = 0.02, i.e. with an additive chi'' error of
    # -0.175 eta and a 6% temperature drift -- and sigma^x is exactly the observable
    # those hurt most, because its response is suppressed.
    #
    # The suppression is real but finite, and worth stating: in the ordered phase the
    # spin tilts to Sz/S = -(g_c/g)^2 = -0.25, so it is 14 degrees off the x axis. A
    # field along x therefore exerts a torque proportional to that tilt rather than
    # zero -- roughly 4x weaker than a transverse kick, not absent. Whether that is
    # enough is now a measurement rather than an inference.
    "spin": dict(where="spin", probe="sx", axis="x", eps=0.5),
    # Same bath -- still on a_x -- but probed on the CONJUGATE quadrature. In the
    # broken phase a_x is the order parameter: <a_x> = -16, so every response is
    # a 0.1% difference on a huge background, and it is the slow direction
    # (relaxation 906 against 57). <a_y> = 0 by symmetry and relaxes fast.
    # Measured side by side at g = 2: INT R dtau came out 18.97 on a_x, where
    # the true value is ~3 and repeated runs scatter by +-20, against 2.06 on
    # a_y. The FDR is a property of the state, not of the operator the bath
    # touches, so both must satisfy it -- but only one of them is measurable.
    "cavity_y": dict(where="cavity", probe="cavity_y", eps=0.2),
    # The CAVITY bath, probed on the SPIN. The bath touches a_x only; the spin is
    # relaxed indirectly, through the coupling. This separates the two reasons the
    # spin-bath broken phase has no curve:
    #
    #   * if it was the LONGITUDINAL bath (a bath on S^x cannot relax an order
    #     parameter along x -- it dephases but conserves S^x), then swapping in a
    #     bath that demonstrably relaxes everything should produce a curve;
    #   * if it was SPECTRAL WEIGHT (the spin's precession gap opens to
    #     |B_eff| = sqrt(Delta^2 + (g<a_x>/sqrt N)^2) = 4.1, outside the window
    #     where tanh and w/2T differ at all), then the bath is irrelevant and this
    #     run has no curve either -- because the gap is a property of H, not of
    #     the dissipator.
    #
    # A thermal bath on ONE operator must thermalise the whole coupled system, so
    # the FDR has to hold for sigma^x here whether or not it is measurable.
    "cavity_sx": dict(where="cavity", probe="sx", eps=0.5),
}


def data_path(where: str, phase: str) -> str:
    return os.path.join(DATA, f"fdr_{where}_{phase}.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--where", choices=list(FIGURES), required=True)
    ap.add_argument("--phase", choices=list(GS), required=True)
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--n-traj", type=int, default=40_000)
    ap.add_argument("--batch", type=int, default=2_000)
    ap.add_argument("--only", action="append", default=None,
                    help="rerun only these waiting-time labels, merging into the cache")
    # Override the aging window from `_aging`. The reach of an aging curve is set
    # by the record length, not the ensemble size, so this is the only knob that
    # moves its low-frequency end -- at the risk `_aging` exists to avoid, of
    # averaging origins across a state that is still changing. Priced in
    # `cavity_window_scan.py`; --out keeps the result out of the figure's cache.
    ap.add_argument("--window", type=float, default=None)
    ap.add_argument("--out", default=None, help="write here instead of data_path")
    # Lag resolution. The default 0.2 is set by nothing in the plotted band --
    # Nyquist there is pi/0.2 = 15.7 against a w <= 1.6 panel -- and it is
    # ruinous for the long windows the low-frequency curves need: window 1500
    # gives 6000 lags over 7500 origins, ~25x the work of a standard run, and the
    # origin-averaged correlator is O(lags x origins). At d_tau = 1.0 Nyquist is
    # still 3.14, comfortably above the band, and the cost drops ~25x.
    ap.add_argument("--d-tau", type=float, default=D_TAU)
    # Integrator step, for convergence tests. A deviation from tanh that shrinks
    # with dt is the estimator's; one that does not is the state's. Costs linearly
    # in run time, so it is a test knob rather than a production setting.
    ap.add_argument("--dt", type=float, default=DT)
    # Memory-kernel truncation. The bath is sub-Ohmic, so the kernel decays only
    # as a power law and truncating it leaves a residual force -- a candidate for
    # the additive chi'' floor, and testable the same way as dt.
    ap.add_argument("--mem-time", type=float, default=MEM_TIME, dest="mem_time")
    # Physical parameters, for the scans that ask whether the FIGURE's parameters
    # are the right ones -- not for production, where they come from `Case`.
    #
    # alpha: more damping broadens the antiresonance zero, which lifts S at w =
    #   Delta and so shrinks the one deviation that is largest in the normal panel.
    # T: the panels test tanh(w/2T) against w/2T, and those separate only for
    #   w > 2T. At T = 0.6 that boundary sits at the top of the band.
    # Probe override, for comparing observables on the same bath and state. `where`
    # still selects the figure (and so the TIMES row and the bath placement); this
    # changes only what is correlated and kicked.
    ap.add_argument("--probe", choices=list(PROBES), default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--temp", type=float, default=None)
    # The bath cutoff is the knob that decides whether the superradiant gap is
    # COUPLED to the bath at all. At the default w_c = 1 the gap sits at
    # w_+ = 4.08, so J(w_+) = 0.0034 against J(1) = 0.0368 -- the mode the FDR
    # is tested on is 10.8x more weakly damped than the band, purely from the
    # e^{-w/w_c} cutoff. That is why it takes t_p ~ 12000 to settle.
    ap.add_argument("--omega-c", type=float, default=None, dest="omega_c")
    # The bath EXPONENT: s < 1 sub-Ohmic, 1 Ohmic, > 1 super-Ohmic. Every run in
    # the project so far is s = 1/2, so "does the result depend on the bath type"
    # has never actually been asked.
    ap.add_argument("--s", type=float, default=None, dest="s_exp")
    # Kick amplitude, overriding the per-figure default. chi'' is a difference of
    # two ensemble means, so its signal-to-noise grows linearly with eps while the
    # nonlinearity costs only second order -- the cheapest way to tighten the
    # high-frequency bars, where chi'' noise still contributes. Measured at g = 2,
    # eps 0.2 -> 1.2 (6x): ratio shifts 0.0013-0.0022 across the band (i.e. inside
    # the error bars) while the [1.2, 1.5) bar improves 0.0191 -> 0.0117. It does
    # nothing at low frequency, where the ratio's noise is entirely S-driven and
    # eps cannot touch it.
    ap.add_argument("--eps", type=float, default=None)
    # Waiting time of the selected label, for scanning it without editing TIMES.
    # Pair with --only and --out: with neither, this overwrites a figure curve
    # with data whose t_p no longer matches the table it was read from.
    ap.add_argument("--t-p", type=float, default=None, dest="t_p")
    # Repeating a measurement with a different seed is the only direct test of
    # whether `ratio_sem` is honest. The batch-to-batch spread it reports is blind
    # to anything shared by every batch, so a systematic common to the whole
    # ensemble -- the subtracted mean, above all -- does not enter it.
    ap.add_argument("--seed", type=int, default=0)
    # Coupling, overriding the phase default. Used to ask whether the ordered
    # phase can be moved so its resonance lands in the plotted band; the answer
    # measured was no -- w_spin = g^2/w tracks the polariton, not the bare
    # precession, and lowering g slides weight BELOW the band instead.
    ap.add_argument("--g", type=float, default=None)
    # Measure C at the single origin t_p instead of averaging origins, so that C
    # and chi'' share one construction (chi'' is anchored at the kick either way).
    # Documented as a dead end for AGING curves -- it collapses their separation --
    # but that objection is about non-stationary states, not about this: at the
    # superradiant resonance S and chi'' peak 0.13 apart, and the origin conventions
    # are the one difference between them that could do that.
    ap.add_argument("--anchored", action="store_true")
    # Upper end of the transform grid. The default 4.0 was set when the plotted
    # band stopped at 2, and it is WRONG for the ordered phase: the superradiant
    # spin resonance is at w_+ = 4.008, i.e. exactly at the last grid point, and
    # S(w) is still rising where the grid stops -- the peak was being sampled on
    # its flank, at the boundary where a regularised transform is least reliable
    # and where S and chi'' need not be biased equally. Any run that cares about
    # a resonance must put the grid edge well past it.
    ap.add_argument("--w-max", type=float, default=W_MAX, dest="w_max")
    # Longest lag used for both C and chi''. Default None = TAU_FRAC * window.
    # Worth setting explicitly whenever a run only needs HIGH frequencies: the
    # low-frequency reach is what the long lags buy, and they are also the noisy
    # ones (a lag L is averaged over window/d_tau - L origins). Cutting tau_max
    # from 400 to 80 in a 500-unit window takes the origin count at the longest
    # lag from 500 to 2100 -- a 2.05x smaller error bar for free -- at the cost of
    # a floor at w ~ 0.24 and eta ~ 0.03, both irrelevant to a peak at w = 4 whose
    # FWHM is 0.21.
    ap.add_argument("--tau-max", type=float, default=None, dest="tau_max")
    # Transform regulator, overriding the ``max(3e-3, 2.5/tau_max)`` rule. That
    # rule's FLOOR is the reason the superradiant quasi-elastic line has never been
    # resolved: the order parameter relaxes on ~906 time units, so its Rayleigh line
    # has HWHM 1/906 = 0.0011, and no production run has ever measured it with a
    # kernel narrower than 3e-3. Resolving it needs eta ~ 5e-4 AND a record long
    # enough to support it (a regulator finer than pi/tau_max buys nothing but
    # ringing), so this flag is only correct in company with a large --tau-max.
    ap.add_argument("--eta", type=float, default=None)
    # THE CONTROL. Same dissipation, classical noise: S_xi = gamma (2T/w) in place of
    # gamma coth(w/2T). See `Case.classical` for why the figure needs it. Verified at
    # construction rather than trusted -- the ratio S_cl/S_q reproduces
    # (2T/w)/coth(w/2T) to every digit, and Sigma^R comes back bit-identical.
    ap.add_argument("--classical", action="store_true")
    # AD HOC (see Case.noise_factor): w_lo w_hi c, noise times c in that band.
    ap.add_argument("--noiseless", action="store_true")   # same kernel, no bath noise
    ap.add_argument("--mf-start", action="store_true", dest="mf_start")
    ap.add_argument("--star", action="store_true")     # TEST: collective star (Case.star)
    ap.add_argument("--linear", action="store_true")   # TEST: linearised NM-TWA (Case.linear)
    ap.add_argument("--noise-factor", type=float, nargs=3, default=(), dest="noise_factor")
    args = ap.parse_args()

    spec = phase_spec(args.where, args.phase)
    figure = dict(FIGURES[args.where])
    if args.probe is not None:
        figure["probe"] = args.probe
    eps = args.eps if args.eps is not None else figure.pop("eps")
    figure.pop("eps", None)
    extra = {k: v for k, v in (("alpha", args.alpha), ("T", args.temp),
                              ("omega_c", args.omega_c), ("s", args.s_exp))
             if v is not None}
    g_val = args.g if args.g is not None else spec["g"]
    case = Case(N=args.N, g=g_val, classical=args.classical,
                noise_factor=tuple(args.noise_factor),
                mf_start=args.mf_start, noiseless=args.noiseless, star=args.star, linear=args.linear, **figure, **extra)
    if case.linear:
        case = case.at(bath_static=m.bath_static(case, args.mem_time))
        print(f'bath_static = {case.bath_static:.4f}, mean field S/N = {[float(x) / case.N for x in m.mf_point(case)[0]]}')
    path = args.out or data_path(args.where, args.phase)
    os.makedirs(DATA, exist_ok=True)
    out = dict(np.load(path, allow_pickle=True)) if os.path.exists(path) else {}

    for lab, t_p, meas in spec["times"]:
        if args.only and lab not in args.only:
            continue
        # Applies to EVERY label, equilibrium included. An earlier revision
        # excluded equilibrium -- it was added for the aging-window experiment,
        # where only the young curves were in question -- and that silently turned
        # `--only equilibrium --window 1500` into a plain rerun of the standard
        # curve. It exited 0 and wrote plausible data; the giveaway was tau_max
        # still reading 400. The equilibrium curve is now the main user of this
        # flag: it is stationary, so a long lag window still describes one state,
        # and window 1500 takes tau_max to 1200 and the record down to w = 0.016.
        if args.t_p is not None:
            t_p = args.t_p
        if args.window is not None:
            meas = dict(post_window=args.window,
                        eta=max(3e-3, 2.5 / args.window))
        if args.tau_max is not None:
            meas = dict(meas, tau_max=args.tau_max,
                        eta=max(3e-3, 2.5 / args.tau_max))
        if args.eta is not None:
            meas = dict(meas, eta=args.eta)
        # After the overrides, not before: an earlier revision printed the value
        # --window had computed, so a run transforming at eta = 5e-4 logged 0.003.
        print(f"[{args.where}/{args.phase}] {lab}: t_p={t_p} {meas}", flush=True)
        d = measure(case, t_pulse=t_p, n_traj=args.n_traj, batch=args.batch,
                    eps=eps, d_tau=args.d_tau, dt=args.dt,
                    mem_time=args.mem_time, seed=args.seed,
                    anchored=args.anchored,
                    omega=geom_omega(hi=args.w_max), **meas)
        # A runaway must not be written out. The cavity bath goes UNSTABLE above
        # a cutoff -- at w_c = 2, g = 0.4 the correlator reaches 1e78 by t_p = 300
        # and NaN by 1200 -- and it does so silently: the run completes, ``hop``
        # reads 0.0000, and the npz looks like every other one until its spectra
        # come back NaN. The spin bath cannot do this (|S| is conserved); an
        # unbounded quadrature can. Refuse to save rather than ship a file that
        # has to be caught downstream.
        big = float(np.max(np.abs(np.nan_to_num(d["C"], nan=np.inf))))
        if not np.all(np.isfinite(d["C"])) or big > 1e6:
            raise SystemExit(
                f"DIVERGED [{args.where}/{args.phase} w_c={case.omega_c} "
                f"alpha={case.alpha} g={case.g}] max|C| = {big:.3g}, "
                f"finite = {np.mean(np.isfinite(d['C'])):.3f}. Nothing written.")
        out.update({f"{k}_{lab}": v for k, v in d.items()})
        np.savez(path, **out)
        # Verify the ARTIFACT, not the array. One run (ucavs seed 404) passed the
        # in-memory check above and still landed on disk as all-NaN, mechanism
        # unidentified -- so the file is reloaded and checked, which is immune to
        # whatever happened in between. A bad file is deleted rather than left for
        # a plotting script to trip over three hours later.
        chk = np.load(path)
        soft = [k for k in chk.files if k.split("_")[0] in ("ratio", "C")
                and "sem" in k]
        bad = [k for k in chk.files
               if chk[k].dtype.kind == "f" and k not in soft
               and not np.all(np.isfinite(chk[k]))]
        weak = [k for k in soft if not np.all(np.isfinite(chk[k]))]
        if weak:
            print(f"  note: non-finite {weak} (single-batch run has no "
                  f"batch-to-batch spread)", flush=True)
        if bad:
            os.remove(path)
            raise SystemExit(
                f"NON-FINITE ON DISK [{args.where}/{args.phase} "
                f"w_c={case.omega_c} alpha={case.alpha} g={case.g} "
                f"seed={args.seed}] in {bad}. Removed {path}.")
        print(f"  -> {path}  hop={d['hop']:.4f}", flush=True)


if __name__ == "__main__":
    main()
