# results_A: Figs. 2 and 3, Sec. III A and III B 1

This folder reproduces

- **Fig. 2** (`fig:rabi`) and Sec. III A (`sec:dicke_cavity`): the Dicke model with
  Markovian cavity loss, simulated by NM-TWA with the cavity integrated out and
  compared with the exact Lindblad solution. Panel (a): N = 30 atoms, ω_z = ω₀.
  Panel (b): one atom (quantum Rabi model), ω_z = 0.4 ω₀, with discrete sampling,
  and both parts of the star-product correction (trajectory and ensemble part,
  `keldax.spin_identity`, App. A 3). κ = ω₀ in both.
- **Fig. 3** (`fig:exponents`) and Sec. III B 1 (`sec:dicke_spinbath`): the
  steady-state photon number in the normal phase against δ = 1 − g/g_c, from NM-TWA
  at N = 10⁸ and from the exact N → ∞ solution, and the fitted exponent ν against
  the bath exponent s (inset). It also covers the T = 2 ω_z case quoted in the text
  but not plotted.
- The **Fig. 2 and Fig. 3 rows of Table II** (`tab:settings`) and the Fig. 2 and
  Fig. 3 checks of **App. D 2** (`app:checks`), plus the noise-period rule of
  `app:integration`.

## Reproduce from the shipped data

From this folder, in the environment of the [root README](../README.md#environment).
Each command takes seconds on a CPU; no GPU is needed.

```bash
PYTHONPATH=.:.. python figure_2.py           # figures/figure_2.pdf and .png
PYTHONPATH=.:.. python figure_3.py           # figures/figure_3.pdf and .png
PYTHONPATH=.:.. python paper_numbers.py      # numbers of Sec. III A, III B 1, Table II, App. D
PYTHONPATH=.:.. python dt_check.py --report  # time-step check of Fig. 2 (App. D)
```

`paper_numbers.py` prints one block per item, each headed by its paper label:

- the Fig. 2 settings and the largest deviation from the exact solution per curve;
- the exponent of each exact line, both as a fit over 10⁻⁶ ≤ δ ≤ 10⁻⁴ (0.609 for
  both baths at T = 0) and as the local slope between the two smallest δ (0.590),
  against 2 − 1/s = 0.571;
- the deviation of each NM-TWA point at N = 10⁸ from the exact line, as a relative
  deviation and in standard errors. Every point is within about one standard
  error;
- the inset slopes of NM-TWA and of the exact solution, fitted in the same window
  2 × 10⁻³ ≤ δ ≤ 2 × 10⁻²;
- the App. D checks described under [Data](#data).

`dt_check.py --report` prints, per Fig. 2 curve, the largest change of ⟨σ^x⟩ when dt
is halved from 0.01 to 0.005: at most 0.010 for one atom and 3.1 × 10⁻³ for N = 30.
That is below the deviation that remains for one atom (App. D). Its second column
divides by the combined standard error. Both runs share their random keys, and
the standard error is tiny at early times, so that column is not a significance
test.

## How the figures are made, and what to know when reading them

- **Fig. 2, memory.** The memory integral runs over the whole history of each run
  (20/ω₀ for N = 30, 30/ω₀ for one atom), with no cutoff τ_mem. The kernel decays
  as e^{−κτ}.
- **Fig. 3, exact markers.** The exact solution is computed at 24 values of δ from
  0.3 to 10⁻⁶ (`exact_*.npy`). The open circles are drawn at 10 positions between
  10⁻³ and 0.3 by log-log interpolation of those 24 values. They are not separate
  evaluations at the drawn δ.
- **Fig. 3, deepest points.** At the two smallest δ (2.3 × 10⁻³ and 10⁻³) of the three
  cases with the atomic bath, a memory cutoff of 300/ω_z truncates the kernel before
  the soft mode relaxes. At T = 2 ω_z, N = 10⁸, δ = 10⁻³, dt = 0.02 the photon number
  is:

  | τ_mem | photon number |
  |---|---|
  | 300/ω_z | 179 ± 13 |
  | 1000/ω_z | 205 ± 14 |
  | 3000/ω_z | 210 ± 15 |
  | exact | 217 |

  Neither more quadrature nodes nor a run twice as long changes this (177 ± 12
  both).

  These points were therefore rerun at dt = 0.01/ω_z and τ_mem = 1000/ω_z, as
  stated in App. D 2. `figure_3.py` and `paper_numbers.py` use that rerun wherever it
  exists (`DEEP` in `figure_3.py`).
- **Inset time step.** dt = 0.02 under-resolves the bath as s → 2: the slope at
  s = 2 is 0.85, 0.98 and 1.02 at dt = 0.02, 0.01 and 0.005, against the exact 1.04.
  The inset therefore uses dt = 0.005/ω_z (App. D 2).
- **Precision.** keldax ≥ 0.9 stores the memory history in single precision by
  default. The scripts here pass `mem_float32=False`, so runs are in double
  precision as stated in the paper.

## Files

| File | Role |
|---|---|
| `figure_2.py` | draws Fig. 2. `--point I` computes curve I of `--list` (NM-TWA and exact), `--compute` all missing ones |
| `figure_3.py` | draws Fig. 3. Computes the exact lines if they are missing (minutes on a CPU). `--point I` and `--inset-point I` compute one NM-TWA point; `--list` lists them. `--recompute` recomputes only the exact-solution files |
| `paper_numbers.py` | prints the numbers listed above |
| `dt_check.py` | time-step check of Fig. 2 (`--point I`, `--report`) |
| `rabi.py`, `rabi_run.py` | Dicke/Rabi model with the cavity integrated out, and one NM-TWA run of it (Fig. 2) |
| `rabi_exact.py` | exact Lindblad solution of atoms plus cavity in the permutation-symmetric sector (qutip), independent of `rabi.py` |
| `dicke.py`, `dicke_run.py` | Dicke model with photon loss and the atomic bath, and the NM-TWA steady-state photon number (Fig. 3) |
| `dicke_exact.py` | exact N → ∞ steady state of the linearized (Holstein–Primakoff) equations, a frequency integral with no trajectories |
| `fig3_deep_point_check.py` | reruns the T = 2 ω_z, N = 10⁸, δ = 10⁻³ point with one setting changed (`--variant I`, `--list`) |
| `sx_branch_check.py` | Sec. III A: above g_c the trajectories settle in two states of opposite σˣ (8000 trajectories, one GPU, 1 min; prints, saves nothing) |
| `ccr_*.sbatch` | the cluster jobs that made the data (see below) |
| `figures/` | `figure_2.pdf` and `figure_3.pdf` as included in the paper, and PNG copies |

Parameter names: the paper's ω₀ is `w` in `rabi.py` and `Delta` (cavity frequency)
in `dicke.py`. The paper's ω_z is `Delta` in `rabi.py` and `omega_z` in `dicke.py`.
The bath cutoff ω_c is `omega_M`.

## Data

All files are in `data/`. Each `.npy` holds:

- Fig. 2 NM-TWA: (t, mean, standard error);
- Fig. 2 exact: (t, value);
- Fig. 3 NM-TWA: (photon number, standard error).

Fig. 2 curves are named by tag and coupling g: tag `c` is panel (a) (N = 30) and
tag `a` is panel (b) (one atom). The tags are prefixes kept from an earlier panel
order.

Fig. 3 cases:

| Case | κ | γ | T | ν |
|---|---|---|---|---|
| `both_T0` | 0.5 | 0.1 | 0 | 2 − 1/s |
| `both_T2` | 0.5 | 0.1 | 2 ω_z | 1, not plotted |
| `markov` | 0.5 | 0 | 0 | 1 |
| `no_loss` | 10⁻⁴ | 0.1 | 0 | 0 |

`d00` to `d07` index the eight δ from 0.3 to 10⁻³.

| Files | Content | Made by | Read by | Paper use |
|---|---|---|---|---|
| `twax_c_g*.npy`, `twax_a_g*_idt.npy` | Fig. 2 NM-TWA curves, 1.2 × 10⁵ trajectories, dt = 0.01; panel (b) with both parts of the star-product correction (`_idt`). `twax_a_g0.6.npy` (trajectory part only) is the sample curve of Fig. 1(c), read by `../method/figure_1.py` | `figure_2.py --point I` (`ccr_fig2.sbatch`) | `figure_2.py`, `paper_numbers.py`, `dt_check.py` | Fig. 2, Sec. III A, Table II |
| `exact_{c,a}_g*.npy`, `exact_a_g*_idt.npy` (same curves) | Fig. 2 exact curves, photon cutoff converged to 10⁻⁴ | the same | the same | Fig. 2 |
| `dtcheck_{c,a}_g*.npy`, `dtcheck_a_g*_idt.npy` | Fig. 2 curves at dt = 0.005 | `dt_check.py --point I` (`ccr_dtcheck.sbatch`) | `dt_check.py --report` | App. D, Fig. 2 time step |
| `exact_{both_T0,both_T2,markov,no_loss}.npy`, `nu_window_of_s.npy`, `nu_of_s.npy` | exact lines, exact inset slopes (2 × 10⁻³ to 2 × 10⁻² window) and asymptotic slopes | `figure_3.py` (when missing) | `figure_3.py`, `paper_numbers.py` | Fig. 3, Sec. III B 1 |
| `twa_<case>_N1e+08_d0?.npy` | NM-TWA at N = 10⁸, 400 trajectories, dt = 0.02, τ_mem = 300 | `figure_3.py --point I` (`ccr_fig3.sbatch`) | `figure_3.py`, `paper_numbers.py` | Fig. 3, Sec. III B 1, Table II |
| `twa_{both_T0,both_T2,no_loss}_N1e+08_d0{6,7}_dt0.01_mem1000.npy` | the two smallest δ rerun at dt = 0.01, τ_mem = 1000, used in place of the above. `paper_numbers.py` prints both, with the exact value | `ccr_fig3_deep.sbatch` | `figure_3.py`, `paper_numbers.py` | Fig. 3, App. D 2 |
| `twa_inset_s*_d0?_dt0.005.npy` | inset points, 11 values of s × 4 δ, dt = 0.005 | `figure_3.py --inset-point I --dt 0.005` (`ccr_fig3_dt.sbatch`) | `figure_3.py`, `paper_numbers.py` | Fig. 3 inset, App. D 2 |
| `twa_inset_s*_d0?.npy`, `twa_inset_s*_d0?_dt0.01.npy` | the same at dt = 0.02 and 0.01 | `ccr_fig3_inset.sbatch`, `ccr_fig3_dt.sbatch` | `paper_numbers.py` | App. D: choice of the inset time step |
| `twa_<case>_N1e+08_d0?_dt0.01.npy` | the main-panel points at dt = 0.01, same τ_mem (26 points) | `ccr_fig3_main_dt.sbatch` | `paper_numbers.py` | App. D: halving dt moves them by ≤ 0.4 standard errors |
| `deepcheck_both_T2_N1e+08_d07_*.npy` | the T = 2, δ = 10⁻³ point with τ_mem = 1000, 3000 (with 3 × 10⁵ nodes), 3 × 10⁵ nodes, or a run of 30/δ | `fig3_deep_point_check.py --variant I` (`ccr_fig3_deepcheck.sbatch`) | `paper_numbers.py` | App. D: the memory cutoff must grow as δ → 0 |
| `padcheck/*_mem1000.npy`, `padcheck/*_mem1000_pad4.npy` | the six deepest rerun points with the noise period 1× and 4× the run (`KELDAX_NOISE_PAD`), same keys | `ccr_fig3_pad.sbatch` | `paper_numbers.py` | `app:integration`: lengthening the noise period changes them by ≤ 6 %, ≤ 0.4 standard errors |

### Library version

The data were made with earlier versions of keldax, partly under its former name
`twax`:

- Fig. 2 panel (b) (tag `a`): August–September 2026;
- Fig. 2 panel (a) (tag `c`) and most Fig. 3 points: October 2026;
- `padcheck`: November 2026.

The current keldax reproduces them statistically, not bit for bit. For example, the
pad-1 files in `data/padcheck` repeat the six deepest Fig. 3 points with the same
keys and settings under a newer keldax. They differ from the shipped
`*_dt0.01_mem1000.npy` by up to 0.7 standard errors (12.56 ± 0.94 against
12.00 ± 0.87 at T = 0, δ = 10⁻³).

## Rerunning the simulations

Read the cluster notes in the [root README](../README.md#rerunning-the-simulations)
first. The job scripts are kept as the record of what ran. They contain our
cluster's account, partition, QOS and node exclusions, and `cd` to our checkouts and
put a keldax source tree on `PYTHONPATH`. Replace these with your own and a
pip-installed keldax.

Every job asks for one GPU and caches each point in its own file, so an interrupted
array repeats only the missing points. Any single point can also be run locally,
for example `PYTHONPATH=.:.. python figure_2.py --point 0`.

| Job | Array | Notes |
|---|---|---|
| `ccr_fig2.sbatch` | 0–2, 6–11 as shipped | Fig. 2 curves. The one-atom curves (indices 3–5, tag `a`) come from an earlier run of this job with array 0–5. Use 0–5 to make all six. The exact reference runs on the CPU (qutip) |
| `ccr_dtcheck.sbatch` | 0–5 | |
| `ccr_fig3.sbatch` | 0–63 | indices 0–7, 16–23, 32–39 and 48–55 are N = 10⁴, which is not used. The N = 10⁸ points are 8–15, 24–31, 40–47 and 56–63 |
| `ccr_fig3_deep.sbatch` | 0–11 | reruns at dt = 0.01, τ_mem = 1000 |
| `ccr_fig3_inset.sbatch` | 0–23 | inset at dt = 0.02. Widen to 0–43 for all points |
| `ccr_fig3_dt.sbatch` | 0–91 | inset at dt = 0.01 and 0.005 (tasks 0–87). Tasks 88–91, two thermal points at both steps, are not used |
| `ccr_fig3_main_dt.sbatch` | 0–25 | |
| `ccr_fig3_deepcheck.sbatch` | 0–3 | |
| `ccr_fig3_pad.sbatch` | 0–11 | |
