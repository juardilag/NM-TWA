# results_C: driven Lipkin–Meshkov–Glick model (Sec. III C, App. C)

This folder covers the driven Lipkin–Meshkov–Glick (LMG) model of Sec. III C. It
reproduces:

- Fig. 5 (`fig:methods`): the order parameter √⟨(σ̂^z)²⟩ against the drive frequency Ω
  at the critical static field Δ_s = U, from NM-TWA, HEOM (the exact reference), the
  Redfield equation and the secular Floquet–Lindblad equation;
- the appendix figure `fig:lmgsub` (the same at Δ_s = U/2) and Table `tab:lmg` (Δ_s = 0,
  U/2 and U);
- the numbers of Sec. III C and App. C (`app:lmg`), and the Fig. 5 paragraph of the
  convergence appendix (`app:checks`).

Model: H = −(2U/N)(S^z)² − 2[Δ_s + Δ_d cos Ωt] S^x, with Δ_d = 0.3U and N = 64. The bath
is Ohmic, J(ω) = γ ω e^{−ω/ω_c}, coupled to S^x/√N, with γ = 0.026, ω_c = 5U and
T = 0.4U. The code writes U as `J` (J = 1), and the drive amplitude Δ_d as `D`,
`eps` or `Case.Delta`. The paper's J(ω) is only the spectral density.

## Reproduce from the saved data

From this folder, in the environment of the [root README](../README.md#environment):

```bash
PYTHONPATH=.:.. python figure_crit.py    # figures/figure_crit.{pdf,png}, figure_crit_app.{pdf,png}; prints tab:lmg errors (1 s)
PYTHONPATH=.:.. python paper_numbers.py  # all numbers below, labelled by paper item (a few s)
PYTHONPATH=.:.. python crit_levels.py    # level spacings and thermal plateau quoted in app:lmg (1 s)
```

`paper_numbers.py` prints:

- the three rows of `tab:lmg`: growing-mode counts, the number of HEOM frequencies, the
  number of positive Redfield points, and the median (largest) relative differences;
- the Redfield criteria: growth rates, points that reached the 3000-period cap,
  points dropped as non-positive, and NaN points;
- the N = 32 against N = 64 comparison and the N = 32 growing-frequency overlap;
- the run-length, hierarchy-depth and spin-sampling checks of `app:checks`;
- the shared bath coupling and the NM-TWA settings of Table `tab:settings`.

`crit_levels.py` prints:

- the frequency of the transition from the lowest level to the second excited one at
  Δ = 0.7, 1.0 and 1.3U, quoted in app:lmg as 1.2U to 2.7U;
- the order parameter of the undriven spin in its thermal state at Δ_s = U, 0.287,
  against the plateau of Fig. 5 (HEOM 0.294 at 8U);
- the largest Redfield growth rate at the unshaded frequencies, at most 1.0e-4U.

## Files

| File | Role |
|---|---|
| `figure_crit.py` | draws Fig. 5 and `fig:lmgsub`. `stats(ds)` computes the `tab:lmg` quantities |
| `paper_numbers.py` | prints the numbers of the paper items listed above. It reuses `figure_crit.py` |
| `delta_scan.py` | **production script**: NM-TWA (`twa`, `twad`), HEOM (`heom`), and the Redfield equation, its one-period multipliers and the Lindblad equation (`cpu`). See its docstring |
| `crit_levels.py` | spectrum of the undriven spin and the thermal plateau (app:lmg) |
| `approx_check.py` | bath correlation time, and Redfield growth and decay rates against the coupling (app:lmg). Results below |
| `growmode.py` | structure of the growing Redfield mode in the Floquet basis (app:lmg). Results below |
| `lmg.py` | model, bath and NM-TWA equations of motion (`Case`, `Drift`) |
| `run.py` | NM-TWA runs through keldax (`twa_run`), bath matching (`structured`), dt and τ_mem |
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
| `crit_T3200/heom_N64_S{0.00,0.50,1.00}_D0.30_W*.npy` (32, 28, 34) | HEOM order parameter over the last fifth of a 3200/U run, and the relative fit error of C(τ) | `ccr_crit4`, `ccr_crit5`, `ccr_crit6`, `ccr_crit7` (Δ_s = U), `ccr_sub` (U/2), `ccr_zero`, `ccr_zero_edge` (0) | `figure_crit.py`, `paper_numbers.py` | Fig. 5, `fig:lmgsub`, `tab:lmg` |
| `crit_T3200/twa_N64_S*_D0.30_W*.npy` (128, 128, 108) | NM-TWA order parameter (same window), number of trajectories | same jobs | same | same |
| `crit_T3200/twad_N64_S1.00_D0.30_W{1.6,2.3,3.8}.npy` | NM-TWA with dTWA sampling of N spins 1/2 | `ccr_crit6` task 12 | `paper_numbers.py` | `app:checks` |
| `crit_T3200/{heom,twa}_N32_S1.00_D0.30_W*.npy` (39 each) | the same at N = 32 | `ccr_crit3` (tasks 13–25) | `paper_numbers.py` | `app:lmg`, Sec. III C (error halves from N = 32 to 64) |
| `crit_T6400/{heom,twa}_N64_S1.00_D0.30_W{0.4,1.6,3.0,3.8}.npy` | run of 6400/U | `ccr_crit_conv` tasks 0–3 | `paper_numbers.py` | `app:checks` |
| `crit_L4/heom_N64_S1.00_D0.30_W3.000.npy` | HEOM at depth 4 | `ccr_crit_conv` task 4 | `paper_numbers.py` | `app:checks` |
| `redfield_N64_S*_D0.30_W*.npy` (69 each) | Redfield: period-averaged order parameter, smallest eigenvalue of the period-averaged state, number of periods | `ccr_crit5_cpu`, `ccr_crit6_cpu`, `ccr_crit7_cpu` (U), `ccr_sub_cpu` (U/2), `ccr_zero_cpu` (0) | `figure_crit.py`, `paper_numbers.py` | Fig. 5, `fig:lmgsub`, `tab:lmg` |
| `margin_N64_S*_D0.30_W*.npy` (69 each) | largest modulus of the one-period Redfield multipliers, other than the two stationary ones, and its rate ln\|μ\|/T_d | same | same | shading, growing-mode counts |
| `lindblad_N64_S*_D0.30_W*.npy` (69 each) | secular Floquet–Lindblad order parameter | same | same | Fig. 5, `fig:lmgsub`, `tab:lmg` |
| `margin_N32_S1.00_D0.30_W*.npy` (39) | one-period multipliers at N = 32 | `ccr_crit2_cpu` (task 3, ε = 0.3) | `paper_numbers.py` | `app:lmg` (N = 32 grows wherever N = 64 does, 35 of 39) |

The Redfield, multiplier and Lindblad grids are 0.05, 0.1 to 6 in steps of 0.1, and 6.25
to 8 in steps of 0.25 (69 points). HEOM is on a coarser grid. NM-TWA is on a finer one.

## How the runs were made

The `ccr_*.sbatch` files are the jobs as they were run on our Slurm cluster. Their
account, partition, environment (`source ~/envs/fdr/bin/activate`) and keldax checkout
(`PYTHONPATH=$HOME/keldax_lmgx/src`) are site-specific. Replace them with your own
environment and a pip-installed keldax.

The GPU jobs call `delta_scan.py` from a heredoc. They set `DS` (Δ_s), the output
folder `d.OUT` and the run length `d.T_CRIT` (3200, or 6400 for the run-length check),
and run one or a few drive frequencies per array task. The CPU jobs run `python
delta_scan.py cpu 64 0.3 W...` with `DS` set. From the command line, `DS=1.0 python
delta_scan.py twa 64 0.3 3.0` repeats a production point into `crit_T3200/`. An
existing file is skipped, so move it away first.

The data were produced with an earlier keldax version. Since keldax 0.9.0 keeps the
memory history in single precision by default, `run.py` now passes `mem_float32=False`
to `keldax.solve`. This restores the double precision the paper states. At N = 8 the
two settings differ by about 1e-7 relative.

## Parameter exploration before the production settings

Before the production settings were fixed, the static field, the drive amplitude Δ_d
and the size were explored, mostly at N = 32:

- Δ_d from 0.5U to 2U without a static field;
- Δ_d = 0.05, 0.1, 0.2 and 0.3U at Δ_s = U;
- N = 16 at a few frequencies.

These runs are not shipped. The production settings are Δ_s = 0, U/2 and U, with
Δ_d = 0.3U and N = 64. The paper shows all three static fields of this production
scan: Δ_s = U in Fig. 5, U/2 in `fig:lmgsub`, and all three in `tab:lmg`.

## What the figures and the table do with the data

- **Shading.** A drive frequency is shaded when the rate ln|μ|/T_d of its largest
  non-stationary Redfield multiplier exceeds 1e-3 U. At the unshaded frequencies the
  largest rate is at most 1.0e-4 U. At Δ_s = U/2, Ω = 2.5U it is 1.0001e-4 U.
- **Positivity.** The Redfield equation is used (drawn, and counted in `tab:lmg`) only
  where it has no growing mode and its periodic state is positive. Positive means a
  smallest eigenvalue of the period-averaged density matrix above −1e-3. This
  tolerance admits values down to −4e-4 (`paper_numbers.py` lists them).
  - At Δ_s = U/2 three unshaded frequencies are dropped, 3.0, 3.2 and 3.3U (smallest
    eigenvalue −1.0e-3, −4.4e-2 and −1.8e-3). These are neither drawn nor shaded in
    `fig:lmgsub`.
- **NaN Redfield points.** Where the time integration fails (overflow of a growing
  mode), the point is saved as NaN: 6 points at U/2 and 13 at U. All are at growing
  frequencies, so they are shaded.
- **Period cap.** The Redfield equation stops when its state is periodic to 1e-8 or
  after 3000 periods. The unshaded points that reached the cap are listed by
  `paper_numbers.py`:
  - at Δ_s = U, 6.5U and above;
  - at Δ_s = U/2, 3.5U and most frequencies above 4.2U;
  - at Δ_s = 0, several frequencies between 0.3 and 3U.

  No longer integration was run for the new scan.
- **Marker thinning.** For legibility, the HEOM markers are drawn every 0.4U up to 6U,
  every 1U above, plus 0.1, 1.5, 3.4, 4.5 and 5.5U. The Redfield markers are drawn
  between them. All computed points enter the printed errors and `tab:lmg`.
- **Errors.** The errors are taken at the HEOM frequencies. At Δ_s = 0 the Lindblad
  and Redfield grids miss two of them, 0.95 and 1.05U, which `tab:lmg` notes.
- **Statistical errors.** The standard error of the NM-TWA order parameter was not
  saved: `delta_scan.twa` stores only the value and the number of trajectories (4000).
  All frequencies use the same seed. The only shipped evidence for the caption
  statement that the statistical errors are below the line width is the three dTWA
  runs (a different initial sampling), which differ by at most 0.0014.
- **Lindblad sensitivity.** In an earlier version of this analysis (no static field,
  N = 32), the secular Floquet–Lindblad result changed between machines near
  quasienergy degeneracies, by up to 0.12. The Lindblad
  arm here was computed on the cluster CPU nodes and was not recomputed on a second
  machine. Its largest differences from HEOM (`tab:lmg`) may contain part of this
  sensitivity.

## Results of approx_check.py and growmode.py (app:lmg)

These scripts print their results and save nothing. The values below are as recorded
when they were run at N = 32 and Δ_d = 0.3U (each run takes tens of CPU-minutes):

```bash
PYTHONPATH=.:.. python approx_check.py bath
DS=1.0 PYTHONPATH=.:.. python approx_check.py 32 3.0 1 0.5 0.25
DS=0.5 PYTHONPATH=.:.. python approx_check.py 32 1.5 1 0.5 0.25
DS=1.0 PYTHONPATH=.:.. python growmode.py 32 3.0
DS=1.0 PYTHONPATH=.:.. python growmode.py 32 1.5
```

- **Bath correlation.** Its mean time is 0.30/U, and |C(τ)| falls below 1% of C(0)
  after 1.4/U.
- **Relaxation of the Redfield propagator.** Its relaxation times range from 90/U to
  6000/U, and its median decay rate is a few hundredths of U.
- **Coupling scan.** At Δ_s = U, Ω = 3U, the growth rate is 6.3e-2, 2.9e-2 and
  1.2e-2 U at γ, γ/2 and γ/4. At γ/4 it still exceeds the median decay rate. At
  Δ_s = U/2, Ω = 1.5U a mode grows at γ/2 and γ/4 but not at γ.
- **Structure of the growing mode.** At Ω = 1.5U and 3U it lies in coherences between
  Floquet states. At 3U its two leading coherences differ in frequency by about 2.5
  median decay rates. The parity-diagonal blocks also have a growing mode at both
  frequencies.

## 2026-12-04: Lindblad arm rerun (parity bug)
`exact.floquet_lindblad` now builds one steady state per parity sector of exp(-i pi S^x) and weights them by the initial state (equal weights for the start along fixed_point(J, 0.5)). Before, it took a single eigenvector of the two-dimensional null space, an arbitrary mixture that changed between machines (the "Lindblad sensitivity" noted above). All 207 points of `data/delta_scan/lindblad_N64_S*` were recomputed (`DS=<S> python delta_scan.py lindblad 64 0.3 W...`); the old files are in `data/delta_scan/old_lindblad_parity_bug/`.

## 2026-12-04: quasienergy near-degeneracies vs Redfield growth (referee check)

`check_quasienergy_gaps.py DS` (output in `data/qegap/`) builds the Floquet basis of the delta_scan cases (N = 64, D = 0.3U), the Floquet-Pauli rates and the periodic populations (they reproduce the saved Lindblad order parameter), and prints per drive frequency the smallest folded quasienergy difference among populated Floquet states (p > 1e-3, same parity sector) over the median decay rate, the number of populated states and the Redfield growth rate from `margin_*`. Result: near-degeneracies do not track the growing modes (at Delta_s = U growth persists above 4U where the gaps are 6-640 rates; at U/2 near-degeneracies occur where Redfield is stable). The drive populates 8-33 Floquet states at U against about 4 at Delta_s = 0. III C no longer argues from "rates comparable to the spacings near the critical point".
