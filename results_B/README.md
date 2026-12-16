# results_B: Sec. III B 2 and Fig. 4

This folder reproduces Fig. 4 (`fig:fdr`), the ratio χ''_O/S_O of the absorptive part of
the response to the fluctuation spectrum in the Dicke model with a sub-Ohmic bath, and
the numbers of Sec. III B 2 (`sec:thermalization`) and of the Fig. 4 settings in
the root README, with its checks of the time step and the memory cutoff.

## Reproduce from the saved data

From this folder, in the environment of the [root README](../README.md#environment):

```bash
PYTHONPATH=.:.. python figure_4.py        # figures/figure_4D.pdf, the file main.tex includes (10 s)
PYTHONPATH=.:.. python paper_numbers.py   # numbers of Sec. III B 2 and of the checks (30 s)
PYTHONPATH=.:.. python support.py         # linearized a_x runs against tanh(ω/2T)
```

Each line of `paper_numbers.py` starts with the label of the part of `main.tex` or of the root
README it supports.

## Files

| File | Role |
|---|---|
| `figure_4.py` | draws Fig. 4 |
| `paper_numbers.py` | prints the numbers of the section and of the checks |
| `support.py` | compares the superradiant ratios with tanh(ω/2T) in the linearized and the full runs |
| `fdr_spectra.py` | spectra, the ratio χ''/S with its standard error across seeds |
| `dicke_fdr.py` | model, baths, pulse, and the transform of C(τ) and χ(τ) |
| `run.py` | production runs (`python run.py --help`) |
| `ccr_*.sbatch` | cluster jobs, as they were run (see below) |

## How the ratio is read

Fig. 4 is at N = 512, with g = 0.4 ω₀ (normal) or 1.2 ω₀ (superradiant), eight seeds
(`_s101` to `_s808`) and 1000 to 4000 trajectories per seed (files `f6_*`, and `f8_*` for σ^x in the
superradiant phase, whose longer correlation window τ_max = 400/ω₀ resolves the upper-polariton peak).
The checks `f7_*` repeat the superradiant cells with dt = 0.005/ω₀ or τ_mem = 150/ω₀.

All cells are at T = 0.3 ω₀, γ = 0.1, s = 1/2 and ω_c = 2 ω₀, with the bath on the atoms,
dt = 0.01/ω₀ and τ_mem = 60/ω₀ unless noted.

- Data floors. `fdr_spectra.series` keeps only frequencies where the seed-averaged S_O is
  above 2 % of its maximum (normal phase) or 5 % (superradiant cells), and drops every
  frequency where a single seed has S_O ≤ 0.
- Windows. The normal-phase cells are read over ω = 0.18–2 ω₀. The superradiant cells are
  read only around their polariton: in Fig. 4 a_x over ω = 0.6–1.4 ω₀ and σ^x over
  1.6–3.4 ω₀ (ω₋ = 0.81 ω₀, ω₊ = 1.86 ω₀).
- Fig. 4(b) draws a subset of these points: nine per normal-phase cell and three across
  each superradiant peak. The printed statistics use all of them.
- Error bars are the standard error across the seeds.

## Data

All in `data/` except the last row, which is in `data_support/`. Those in `data/` were made by `ccr_rot_fig4.sbatch` with twax 71a7cca (rotation step), which repeats the cells,
seeds and settings of the earlier jobs given below. FN = `paper_numbers.py`, F4 = `figure_4.py`.

| Files | Content | First made by | Read by | Used for |
|---|---|---|---|---|
| `f6_{ax,sx}_n_N512_*`, `f6_{ax,sx}_s_g1.2_N512_*` | a_x and σ^x, N = 512, normal (g = 0.4, t_w = 1200) and superradiant (g = 1.2, mean-field start, t_w = 4800) | `ccr_fdr6.sbatch` | F4, FN | Fig. 4 (`f6_sx_s_*`: checks only) |
| `f7_{ax,sx}_{dt0005,mem150}_*` | the superradiant cells `f6_*_s_*` with dt = 0.005/ω₀ or τ_mem = 150/ω₀ | `ccr_fdr7.sbatch` | FN | Convergence in the root README |
| `f8_sx_tau400_*` | as `f6_sx_s_g1.2_N512_*`, with τ_max = 400/ω₀ | `ccr_fdr8.sbatch` | F4, FN | Fig. 4 |
| `data_support/f10_ax_lin_*` | a_x, superradiant cell of Fig. 4 (g = 1.2, N = 512), equations linearized about the mean-field state with the static bath force included | `ccr_support_mf.sbatch` | `support.py` | Sec. III B 2: with the linearized equations the a_x ratio follows tanh(ω/2T), which supports attributing the deviations in Fig. 4(b) mainly to the truncation |

All runs keep the memory history in double precision (`mem_float32=False`). Earlier exploratory runs at
N = 128 (bath on the cavity, temperature scan, waiting times, linearized equations), made with the Heun
step, were removed on 2026-12-15. They are in the git history up to commit 479c783.

## Rerunning the simulations

Read the cluster notes in the [root README](../README.md#rerunning-the-simulations)
first. The `ccr_*.sbatch` files are the jobs as they were run on our cluster: their
Slurm account and partition, the virtual environment `~/envs/fdr` and the library
checkouts they put on `PYTHONPATH` are ours. Replace them with your own and with the installed twax.
Each job asks for one GPU per task, runs in the folder it is submitted from and writes to `data/`.
`ccr_fdr4.sbatch` and `ccr_fdr5.sbatch` are scans of N whose output is not shipped, since the paper does
not use it.
