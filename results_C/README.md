# results_C: driven Lipkin–Meshkov–Glick model (Sec. III C, App. C)

This folder covers the driven Lipkin–Meshkov–Glick (LMG) model of Sec. III C. It
reproduces:

- Fig. 5 (`fig:methods`): the order parameter √⟨(σ̂^z)²⟩ against the drive frequency Ω
  at the critical static field Δ_s = U, from NM-TWA, HEOM (the exact reference), the
  Redfield equation and the secular Floquet–Lindblad equation;
- The static-field table of the root README (Convergence; Table I, `tab:lmg`, in earlier drafts of the paper): Δ_s = 0, U/2 and U. The figure at Δ_s = U/2 (`figure_crit_app`,
  formerly `fig:lmgsub`) is still drawn but is no longer in the paper;
- the numbers of Sec. III C and App. C (`app:lmg`), and the Fig. 5 entry of
  [Convergence](../README.md#convergence), formerly the appendix `app:checks`.

Model: H = −(2U/N)(S^z)² − 2[Δ_s + Δ_d cos Ωt] S^x, with Δ_d = 0.3U and N = 64. The bath
is Ohmic, J(ω) = γ ω e^{−ω/ω_c}, coupled to S^x/√N, with γ = 0.026, ω_c = 5U and
T = 0.4U. The code writes U as `J` (J = 1), and the drive amplitude Δ_d as `D`,
`eps` or `Case.Delta`. The paper's J(ω) is only the spectral density.

## Reproduce from the saved data

From this folder, in the environment of the [root README](../README.md#environment):

```bash
PYTHONPATH=.:.. python figure_crit.py    # figures/figure_crit.{pdf,png}, figure_crit_app.{pdf,png}; prints the errors of the static-field table (1 s)
PYTHONPATH=.:.. python paper_numbers.py  # all numbers below, labelled by paper item (a few s)
PYTHONPATH=.:.. python crit_levels.py    # level spacings and thermal plateau quoted in app:lmg (1 s)
```

`paper_numbers.py` prints:

- the three rows of the static-field table: growing-mode counts (none), the number of HEOM
  frequencies, and the median (largest) relative differences;
- the Redfield checks: largest rate of a mode, and the drive frequencies where the
  periodic state is not positive;
- the N = 32 against N = 64 comparison, and the absence of growing modes at both sizes;
- the run-length, hierarchy-depth and spin-sampling checks of `app:checks`;
- the shared bath coupling and the NM-TWA settings of Table `tab:settings`.

`crit_levels.py` prints:

- the frequency of the transition from the lowest level to the second excited one at
  Δ = 0.7, 1.0 and 1.3U, quoted in app:lmg as 1.2U to 2.7U;
- the order parameter of the undriven spin in its thermal state at Δ_s = U, 0.287,
  against the plateau of Fig. 5 (HEOM 0.294 at 8U).

## Files

| File | Role |
|---|---|
| `figure_crit.py` | draws Fig. 5 and the same figure at Δ_s = U/2. `stats(ds)` computes the the static-field table quantities |
| `paper_numbers.py` | prints the numbers of the paper items listed above. It reuses `figure_crit.py` |
| `delta_scan.py` | **production script**: NM-TWA (`twa`, `twad`), HEOM (`heom`), and the Lindblad equation (`lindblad`). Its `cpu` arm is the earlier time integration of the Redfield equation, replaced by `redfield.py` |
| `redfield.py` | **production script** of the Redfield equation: periodic state and one-period multipliers, one parity sector at a time |
| `redfield_check/` | `tcl2.py`, an independent time-domain Redfield equation, and `check2.py`, its comparison with `redfield.py` at N = 16 |
| `crit_levels.py` | spectrum of the undriven spin and the thermal plateau (app:lmg) |
| `lmg.py` | model, bath and NM-TWA equations of motion (`Case`, `Drift`) |
| `run.py` | NM-TWA runs through twax (`twa_run`), bath matching (`structured`), dt and τ_mem |
| `exact.py` | Floquet basis, initial state, bath spectrum, secular Floquet–Lindblad equation |
| `check_secular_artefact.py` | Floquet Redfield equation integrated in time to its periodic state (`floquet`, `steady`) |
| `heom_flank.py` | exponential fit of the bath correlation function for HEOM (`bath_terms`) |
| `axis_x.py` | run length in whole drive periods (`_periods`), Floquet resolution (`_floquet_res`) |
| `make_final.py` | shared constants: `GAMMA`, `OMEGA_C`, `LATE` |
| `ccr_*.sbatch` | the cluster jobs that produced the data (see below) |

`lmg.py`, `run.py`, `exact.py`, `check_secular_artefact.py`, `heom_flank.py`, `axis_x.py`
and `make_final.py` are the modules the data were produced with. They are kept unchanged
in substance so that the production runs can be repeated exactly. They also contain
functions from earlier analyses of the model that the paper does not use. Each module
docstring says which parts the paper uses.

## Data

All files are in `data/delta_scan/`. Each `.npy` holds one point, named
`<arm>_N<N>_S<Δ_s>_D<Δ_d>_W<Ω>.npy`.

| Files | Content | Made by | Read by | Paper |
|---|---|---|---|---|
| `crit_T3200/heom_N64_S{0.00,0.50,1.00}_D0.30_W*.npy` (32, 28, 34) | HEOM order parameter over the last fifth of a 3200/U run, and the relative fit error of C(τ) | `ccr_crit4`, `ccr_crit5`, `ccr_crit6`, `ccr_crit7` (Δ_s = U), `ccr_sub` (U/2), `ccr_zero`, `ccr_zero_edge` (0) | `figure_crit.py`, `paper_numbers.py` | Fig. 5, the static-field table |
| `crit_T3200/twa_N64_S*_D0.30_W*.npy` (128, 128, 108) | NM-TWA order parameter (same window), number of trajectories | same jobs | same | same |
| `crit_T3200/twad_N64_S1.00_D0.30_W{1.6,2.3,3.45,3.5,3.55,3.8}.npy` | NM-TWA with dTWA sampling of N spins 1/2 | `ccr_crit6` task 12 | `paper_numbers.py` | `app:checks` |
| `crit_T3200/{heom,twa}_N32_S1.00_D0.30_W*.npy` (39 each) | the same at N = 32 | `ccr_crit3` (tasks 13–25) | `paper_numbers.py` | `app:lmg`, Sec. III C (error halves from N = 32 to 64) |
| `crit_T6400/{heom,twa}_N64_S1.00_D0.30_W{0.4,1.6,3.0,3.8}.npy` | run of 6400/U | `ccr_crit_conv` tasks 0–3 | `paper_numbers.py` | `app:checks` |
| `crit_L4/heom_N64_S1.00_D0.30_W3.000.npy` | HEOM at depth 4 | `ccr_crit_conv` task 4 | `paper_numbers.py` | `app:checks` |
| `redfield_N64_S*_D0.30_W*.npy` (69 each) | Redfield: order parameter of the periodic state, its smallest eigenvalue, NaN (unused), order parameter over the last fifth of a 3200/U run | `DS=<Δ_s> python redfield.py 64 Ω...` | `figure_crit.py`, `paper_numbers.py` | Fig. 5, the static-field table |
| `margin_N64_S*_D0.30_W*.npy` (69 each) | largest modulus of the one-period Redfield multipliers, other than the two stationary ones, and its rate ln\|μ\|/T_d | same | same | app:lmg (no growing mode) |
| `lindblad_N64_S*_D0.30_W*.npy` (69 each) | secular Floquet–Lindblad order parameter | `DS=<Δ_s> python delta_scan.py lindblad 64 0.3 Ω...` | same | Fig. 5, the static-field table |
| `{redfield,margin}_N32_S1.00_D0.30_W*.npy` (39 each) | the same at N = 32 | `DS=1.0 python redfield.py 32 Ω...` | `paper_numbers.py` (`margin`) | `app:lmg` (no growing mode at N = 32 either) |

The Redfield, multiplier and Lindblad grids are 0.05, 0.1 to 6 in steps of 0.1, and 6.25
to 8 in steps of 0.25 (69 points). HEOM is on a coarser grid. NM-TWA is on a finer one.

## How the runs were made

The `ccr_*.sbatch` files are the jobs as they were run on our Slurm cluster. Their
account, partition, environment (`source ~/envs/fdr/bin/activate`) and twax checkout
(`PYTHONPATH=$HOME/keldax_lmgx/src`) are site-specific. Replace them with your own
environment and a pip-installed twax.

The GPU jobs call `delta_scan.py` from a heredoc. They set `DS` (Δ_s), the output
folder `d.OUT` and the run length `d.T_CRIT` (3200, or 6400 for the run-length check),
and run one or a few drive frequencies per array task. The `ccr_*_cpu` jobs ran `python
delta_scan.py cpu 64 0.3 W...`; their Redfield and Lindblad output was replaced on
2026-12-11 (see the end of this file). From the command line, `DS=1.0 python
delta_scan.py twa 64 0.3 3.0` repeats a production point into `crit_T3200/`. An
existing file is skipped, so move it away first.

The NM-TWA data were produced with twax 71a7cca (rotation step, 2026-12-14; `ccr_rot_fig5.sbatch`,
batches of 500). Since twax 0.9.0 keeps the
memory history in single precision by default, `run.py` now passes `mem_float32=False`
to `twax.solve`. This restores the double precision the paper states. At N = 8 the
two settings differ by about 1e-7 relative.

## Parameter exploration before the production settings

Before the production settings were fixed, the static field, the drive amplitude Δ_d
and the size were explored, mostly at N = 32:

- Δ_d from 0.5U to 2U without a static field;
- Δ_d = 0.05, 0.1, 0.2 and 0.3U at Δ_s = U;
- N = 16 at a few frequencies.

These runs are not shipped. The production settings are Δ_s = 0, U/2 and U, with
Δ_d = 0.3U and N = 64. The paper shows Δ_s = U (Fig. 5); the other
two are in the static-field table of the root README.

## What the figures and the table do with the data

- **Growing modes.** No Redfield multiplier other than the stationary ones exceeds one
  in modulus beyond numerical precision (rates at most 1.2e-14 U), at any of the 69
  frequencies and three static fields. `figure_crit.py` would shade a frequency with a
  rate above 1e-3 U; with these data nothing is shaded.
- **Positivity.** At Δ_s = U and fast drives (3.6U, 3.7U and from 4.2U) the periodic
  state of the Redfield equation has small negative eigenvalues, below −1e-3 (down to
  −0.023). These
  points are drawn and counted in the static-field table; the caption of Fig. 5 says so.
  `paper_numbers.py` lists them.
- **Two periodic states.** The Hamiltonian and the coupling operator conserve the parity
  exp(−iπS^x), so each master equation has one periodic state per parity sector. All
  methods start from the spin coherent state along m = (1/2, 0, √3/2), which weights the two
  sectors equally up to corrections exponentially small in N, and the order parameter is
  that of the equal mixture. Coherences between the sectors do not contribute to it, because
  it conserves the parity.
- **Marker thinning.** For legibility, the HEOM markers are drawn every 0.4U up to 6U,
  every 1U above, plus 0.1, 1.5, 3.4, 4.5 and 5.5U. The Redfield markers are drawn
  between them. All computed points enter the printed errors and the static-field table.
- **Errors.** The errors are taken at the HEOM frequencies. At Δ_s = 0 the Lindblad
  and Redfield grids miss two of them, 0.95 and 1.05U.
- **Statistical errors.** The standard error of the NM-TWA order parameter was not
  saved: `delta_scan.twa` stores only the value and the number of trajectories (4000).
  All frequencies use the same seed. The only shipped evidence for the caption
  statement that the statistical errors are below the line width is the dTWA
  runs with a different initial sampling (six frequencies), which differ by at most 0.007.

## 2026-12-04: Lindblad arm rerun (parity bug)
`exact.floquet_lindblad` now builds one steady state per parity sector of exp(-i pi S^x) and weights them by the initial state (equal weights for the start along fixed_point(J, 0.5)). Before, it took a single eigenvector of the two-dimensional null space, an arbitrary mixture that changed between machines. All 207 points of `data/delta_scan/lindblad_N64_S*` were recomputed (`DS=<S> python delta_scan.py lindblad 64 0.3 W...`).

## 2026-12-11: Lindblad arm rerun (Floquet states per parity sector)

At Δ_s = 0 the Floquet states of the two parity sectors of exp(-i pi S^x) are degenerate in pairs, and diagonalising the full one-period map returned arbitrary mixtures of them, so the sector split of the 12-04 fix was applied to states without a definite parity (the saved Δ_s = 0 values jumped between about 0.72 and 0.99 on the plateau above 3U, and changed between calls). `exact.floquet_lindblad(..., sectors=True)` now finds the Floquet states in each sector separately (`_SectorFloquet`), and `delta_scan.py lindblad` uses it. All 207 points of `data/delta_scan/lindblad_N64_S*` were recomputed (`DS=<S> python delta_scan.py lindblad 64 0.3 W...`, about 1 s per point on a CPU). Δ_s = 0: 37 points change (largest 0.28), the curve is now smooth; Δ_s = U/2: change < 1e-3; Δ_s = U: three points change by up to 6e-3 (0.1, 0.7, 3.6U). Table I, row Δ_s = 0, Lindblad: 1.5 (28) -> 0.3 (10); the other rows are unchanged.

## 2026-12-11: Redfield equation recomputed (C(0))

`exact._bath_spectrum` returned C(0) = 0 at exactly zero frequency instead of the finite limit 2πJ'(0)T, which removed the pure dephasing from the Redfield equation. The growing modes reported by earlier versions of this folder were an artefact of that error. `redfield.py` uses the corrected value, and all Redfield and multiplier files (N = 64 at the three static fields, N = 32 at Δ_s = U) were recomputed with it. The scripts that analysed the growing modes (`growmode.py`, `approx_check.py`, `check_quasienergy_gaps.py`) were removed; they remain in the git history.
