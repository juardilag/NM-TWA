# results_B: Sec. III B 2 and Fig. 4

This folder reproduces Fig. 4 (`fig:fdr`), the ratio χ''_O/S_O of the absorptive part of
the response to the fluctuation spectrum in the Dicke model with a sub-Ohmic bath, and
the numbers of Sec. III B 2 (`sec:thermalization`) and of the Fig. 4 settings in
App. D (`app:checks`). It also holds further checks: time step, memory cutoff, N and pulse, waiting
times and initial states at the lower polariton, the classical-noise and linearized
runs, the temperature scan, the bath on the cavity, and the drift of the
superradiant order parameter.

## Reproduce from the saved data

From this folder, in the environment of the [root README](../README.md#environment):

```bash
PYTHONPATH=.:.. python figure_4.py        # figures/figure_4D.pdf, the file main.tex includes (10 s)
PYTHONPATH=.:.. python paper_numbers.py   # numbers of Sec. III B 2 and of App. D (30 s)
```

Each line of `paper_numbers.py` starts with the label of the part of `main.tex` it
supports (`sec:thermalization`, `fig:fdr`, `app:checks`, `tab:settings`). The paper uses the
`f6_*` and `f8_*` files. The N = 128 runs (superradiant phase at g = 2 ω₀, temperature scan, waiting times,
classical noise, linearized equations, bath on the cavity) are further checks that the paper
does not quote.

## Files

| File | Role |
|---|---|
| `figure_4.py` | draws Fig. 4 |
| `paper_numbers.py` | prints the numbers of the section and of App. D |
| `fdr_spectra.py` | spectra, the ratio χ''/S with its standard error across seeds, the temperature scan |
| `dicke_fdr.py` | model, baths, pulse, and the transform of C(τ) and χ(τ) |
| `run.py` | production runs (`python run.py --help`) |
| `relaxation.py` | long runs of ⟨a_x⟩(t) without the pulse (drift of the order parameter) |
| `ccr_*.sbatch` | cluster jobs, as they were run (see below) |

## How the ratio is read

Fig. 4 is at N = 512, with g = 0.4 ω₀ (normal) or 1.2 ω₀ (superradiant), eight seeds
(`_s101` to `_s808`) and 1000 to 4000 trajectories per seed (files `f6_*`, and `f8_*` for σ^x in the
superradiant phase, whose longer correlation window τ_max = 400/ω₀ resolves the upper-polariton peak). The other cells,
which `paper_numbers.py` reads, are at N = 128 and g = 0.4 ω₀ or 2.0 ω₀.

All cells are at T = 0.3 ω₀ (except the temperature scan), γ = 0.1 and s = 1/2, with ω_c = 2 ω₀ for the bath on the atoms
and ω_c = ω₀ for the bath on the cavity. Each N = 128 data family has four seeds (`_s101` to
`_s404`) of 8000 trajectories, dt = 0.01/ω₀ and τ_mem = 60/ω₀ unless noted.

- Data floors. `fdr_spectra.series` keeps only frequencies where the seed-averaged S_O is
  above 2 % of its maximum (normal phase) or 5 % (superradiant cells), and drops every
  frequency where a single seed has S_O ≤ 0.
- Windows. The normal-phase cells are read over ω = 0.18–2 ω₀. The superradiant cells are
  read only around their polariton: in Fig. 4 a_x over ω = 0.6–1.4 ω₀ and σ^x over
  1.6–3.4 ω₀ (ω₋ = 0.81 ω₀, ω₊ = 1.86 ω₀), and at g = 2 ω₀ in `paper_numbers.py` a_x at the peak
  in 0.8–2.6 ω₀ and σ^x in 3.4–5.2 ω₀ (ω₊ = 4.31 ω₀).
- Fig. 4(b) draws a subset of these points: nine per normal-phase cell and three across
  each superradiant peak. The printed statistics use all of them.
- Error bars are the standard error across the seeds.

## Data

All in `data/`. "Made by" is the `run.py` command (one per seed, `--seed 101` to `404`,
`--n-traj 8000 --only equilibrium`, and a `--batch` that fits the GPU) or the job file.
FN = `paper_numbers.py`, F4 = `figure_4.py`.

| Files | Content | Made by | Read by | Used for |
|---|---|---|---|---|
| `f6_{ax,sx}_n_N512_*`, `f6_{ax,sx}_s_g1.2_N512_*` | atomic bath, a_x and σ^x, N = 512, normal (g = 0.4, t_w = 1200) and superradiant (g = 1.2, mean-field start, t_w = 4800) | `ccr_fdr6.sbatch` | F4, FN | Fig. 4 (`f6_sx_s_*`: checks only) |
| `f8_sx_tau400_*` | as `f6_sx_s_g1.2_N512_*`, with τ_max = 400/ω₀ | `ccr_fdr8.sbatch` | F4, FN | Fig. 4 |
| `t030_uspcn_*`, `t030_uspnn_*` | atomic bath, a_x and σ^x, normal phase, t_w = 1200 | `--where spin --probe {cavity,sx} --phase normal --N 128 --temp 0.30 --omega-c 2 --eps {0.2,0.5} --t-p 1200 --window 500 --tau-max 400 --w-max 3` | FN | checks at N = 128 |
| `t030_uspcs_tp4800_*` | atomic bath, a_x, superradiant, t_w = 4800 | `--where spin --probe cavity --phase superradiant --N 128 --temp 0.30 --omega-c 2 --eps 0.2 --w-max 3 --tau-max 400 --window 500 --t-p 4800` | FN | excess at the lower polariton |
| `t030_uspcs_tp{19200,38400}_*` | the same after t_w = 19200 and 38400 | as above with `--t-p TP` | FN | eightfold waiting time |
| `tsw_T030_tp4800_*` | atomic bath, σ^x, superradiant, t_w = 4800 | `--where spin --probe sx --phase superradiant --temp 0.30 --omega-c 2 --N 128 --eps 0.5 --window 500 --tau-max 80 --d-tau 0.2 --w-max 8 --t-p 4800` | FN | σ^x at ω₊, g = 2 |
| `tsw_T{120,0849,0424,0212,015}_tp4800_*`, `nscan_N128_*` | the same at T = 1.2, 0.8485, 0.4243, 0.2121, 0.15 and 0.6 ω₀ | as `tsw_T030` with `--temp T`; the three intermediate T by `ccr_tsweep.sbatch`. `nscan_N128` has 4000 trajectories per seed | FN | temperature scan, ω₊/2T = 1.8–14.4 |
| `c030_{base,dt0005,mem150,N256}_*` | the σ^x at ω₊, g = 2 cell rerun with the current library, and with dt = 0.005, τ_mem = 150, N = 256 | `ccr_conv030.sbatch` (tasks 0–15) | FN | dt, τ_mem and N checks |
| `tsw_T030_tp4800_eps025_*` | the σ^x at ω₊, g = 2 cell with the pulse strength halved to 0.25 | `ccr_converge.sbatch` (tasks 4–7) | FN | pulse check |
| `d_mf_*`, `d_mf_tp19200_*`, `d2_mf_tp38400_*` | a_x, superradiant, started at the mean-field minimum (`--mf-start`), t_w = 4800, 19200, 38400. `d2_mf_tp38400` has only two seeds (s202, s303) | `ccr_diag.sbatch`, `ccr_diag2.sbatch` | FN | second initial state |
| `leak_cl_*`, `d2_cl_tp{19200,38400}_*` | a_x, superradiant, classical noise (`--classical`), t_w = 4800, 19200, 38400 | `ccr_leak.sbatch`, `ccr_diag2.sbatch` | FN | classical noise |
| `f3_lin_tp4800_*` | a_x, superradiant, equations linearized about the mean-field state (`--linear --mf-start`) | `ccr_fdr3.sbatch` | FN | linearized equations |
| `t030_ucavn_*`, `t030_ucsxn_*` | bath on the cavity, a_x and σ^x, normal phase | `--where cavity` / `--where cavity_sx --probe sx`, `--phase normal`, rest as `t030_uspcn` with `--omega-c 1` | FN | normal phase, both baths |
| `t030_ucavs_*`, `t030_ucavs_dt0005_*`, `t030_ucavs_dt00025_*` | bath on the cavity, a_x, superradiant, t_w = 4800, at dt = 0.01, 0.005, 0.0025 | `--where cavity --phase superradiant --N 128 --temp 0.30 --t-p 4800 --window 500 --tau-max 400 --w-max 3`; `ccr_ucavs_dt.sbatch`; `ccr_converge.sbatch` (tasks 0–3) | FN | cavity bath, lower polariton; drift of ⟨a_x⟩ |
| `t030_ucsxs_tp4800_*`, `t030_ucsxs_tp4800_dt0005_*` | bath on the cavity, σ^x, superradiant, at dt = 0.01 and 0.005 | `--where cavity_sx --probe sx --phase superradiant --temp 0.30 --omega-c 1 --N 128 --eps 0.5 --w-max 8 --tau-max 80 --t-p 4800`; `ccr_ucsxs_dt.sbatch` | FN | cavity bath, upper polariton; drift of ⟨σ^x⟩ |
| `relaxnn60_superradiant*_s707.npz` | ⟨a_x⟩(t), bath on the cavity, superradiant, without noise, 500 trajectories to t = 8000, dt = 0.00125–0.02 | `ccr_relaxmem.sbatch` (task 4), `ccr_relaxdt.sbatch`, `ccr_converge.sbatch` (tasks 12–13) | FN | the drift is an integration error |
| `relaxmem{60.0001,150,600}_superradiant_s707.npz`, `relaxcl60_superradiant_s707.npz` | the same at dt = 0.01 with noise, τ_mem = 60, 150, 600, and with classical noise | `ccr_relaxmem.sbatch` | FN | the drift does not depend on τ_mem or the noise |

`paper_numbers.py` prints |⟨a_x⟩| or |⟨σ^x⟩| of these runs at several times, so the
drift at each dt can be compared with the text.

Library versions. The Fig. 4 cells (`f6_*`, `f8_*`) and their checks `f7_*` were made with twax 71a7cca
(rotation step, `ccr_rot_fig4.sbatch`). Every other file is a Heun run. The temperature scan, `t030_*` and the `relax*` runs
were made with earlier versions of twax. The checks `c030_*`, `d_*`, `d2_*`, `f3_*`,
`leak_cl` and `t030_ucsxs_tp4800_dt0005` were made later, while the library was called
keldax. The later rerun `c030_base` gives 1.005 ± 0.006 for the cell whose production run
(`tsw_T030_tp4800`) gives 1.002 ± 0.004. All runs keep the memory history in double
precision (`mem_float32=False` in the current code). Files made before `run.py` recorded
`dt`, `mem_time` and `omega_c` were run at dt = 0.01, τ_mem = 60 and the ω_c above.

## Rerunning the simulations

Read the cluster notes in the [root README](../README.md#rerunning-the-simulations)
first. The `ccr_*.sbatch` files are the jobs as they were run on our cluster: their
Slurm account and partition, the virtual environment `~/envs/fdr` and the library
checkouts they put on `PYTHONPATH` (`$HOME/twax_f3dt`, `$HOME/keldax_conv030/src`,
`$HOME/keldax_rev`) are ours. Replace them with your own and with the installed twax.
Some jobs have array tasks whose outputs are not shipped, since the paper does not use
them. Each job asks for one GPU per task, runs in the folder it is submitted from
(except `ccr_ucsxs_dt.sbatch`, which changes to a fixed path) and writes to `data/`.
A production cell takes about 15 min (normal phase) to 1 h (t_w = 4800) on one GPU, and
proportionally longer at longer waiting times.

| Job | Array | Output used |
|---|---|---|
| `ccr_tsweep.sbatch` | 0–11 | `tsw_T{0849,0424,0212}_tp4800_*` |
| `ccr_conv030.sbatch` | 0–23 | `c030_*` (tasks 0–15) |
| `ccr_converge.sbatch` | 0–13 | `t030_ucavs_dt00025_*`, `tsw_T030_tp4800_eps025_*`, `relaxnn60_superradiant_dt{0.0025,0.00125}_s707` |
| `ccr_diag.sbatch` | 0–35 | `d_mf_*`, `d_mf_tp19200_*` |
| `ccr_diag2.sbatch` | 0–19 | `d2_cl_tp{19200,38400}_*`, `d2_mf_tp38400_*` |
| `ccr_leak.sbatch` | 0–23 | `leak_cl_*` |
| `ccr_fdr3.sbatch` | 0–27 | `f3_lin_tp4800_*` |
| `ccr_ucavs_dt.sbatch` | 0–3 | `t030_ucavs_dt0005_*` |
| `ccr_ucsxs_dt.sbatch` | 0–3 | `t030_ucsxs_tp4800_dt0005_*` |
| `ccr_relaxmem.sbatch` | 0–4 | `relaxmem*`, `relaxcl60*`, `relaxnn60_superradiant_s707` |
| `ccr_relaxdt.sbatch` | 0–1 | `relaxnn60_superradiant_dt{0.005,0.02}_s707` |
