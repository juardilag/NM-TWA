# A TWA solver of open quantum many-body dynamics beyond Lindblad paradigm

Code, data and figures of the paper *A TWA solver of open quantum many-body dynamics
beyond Lindblad paradigm*, arXiv:XXXX.XXXXX.

We introduce a non-Markovian truncated Wigner approximation (NM-TWA) for driven quantum
systems coupled to baths with memory. The bath consists of harmonic modes in a Gaussian
state and couples linearly to the system, so it can be integrated out exactly, and the
semiclassical approximation is applied to the system alone. Each trajectory then obeys a
generalized Langevin equation, in which the bath enters through a memory kernel and a
colored noise. Since the number of equations grows linearly with the number of system
degrees of freedom and the trajectories evolve independently, the simulations run
efficiently on graphics processing units (GPUs).

We test the method on the dissipative Dicke model and on a Lipkin–Meshkov–Glick (LMG)
model driven periodically across its critical point. In the Dicke model, NM-TWA agrees
with the exact polarization dynamics of thirty atoms and with the exact photon number
near the superradiant transition. With a thermal bath on the atoms, the spectra follow
the quantum fluctuation–dissipation relation, with small deviations around the lower
polariton of the superradiant phase. In the driven LMG model, NM-TWA follows the
numerically exact solution of the hierarchical equations of motion (HEOM) over the whole
range of drive frequencies, including those where the Lindblad equation departs from it,
and the typical difference decreases as the number of spins grows.

## Folder map

Every figure, table and quoted number of the paper is reproduced by the folder listed
here. Figure and table numbers are those of the compiled paper, with the LaTeX label
in parentheses.

| Folder | Paper items |
|---|---|
| [`method/`](method/) | Fig. 1 (`fig:protocol`), Sec. II |
| [`results_A/`](results_A/) | Fig. 2 (`fig:rabi`), Sec. III A (`sec:dicke_cavity`); Fig. 3 (`fig:exponents`), Sec. III B 1; their entries in [Convergence](#convergence) |
| [`results_B/`](results_B/) | Fig. 4 (`fig:fdr`), Sec. III B 2 (`sec:thermalization`); its entry in [Convergence](#convergence) |
| [`results_C/`](results_C/) | Fig. 5 (`fig:methods`), Sec. III C; App. C (`app:lmg`) and the comparison at two lower static fields; its entry in [Convergence](#convergence) |
| [`app_spin/`](app_spin/) | test of the star-product correction for a lowering operator, not used in the paper |
| [`app_cavity/`](app_cavity/) | Fig. 6 (`fig:persp`), App. B (`app:cavity`); the batch-size check in [Convergence](#convergence) |
| [`app_performance/`](app_performance/) | Fig. 7 (`fig:cost`), App. D 2 (`app:cost`) |

The rest of App. A is a derivation and has no code. Values that support a statement of the
paper without being quoted in it are printed by the folder's `paper_numbers.py` and
listed in its README.

Each folder holds the scripts, the saved data (`data/`, and `data_*` campaign folders
in `app_performance/`) and the figures (`figures/`). The figure and number scripts read
only saved data, so every result can be checked without running a simulation. Each
folder README lists, for every data file, the command or cluster job that made it and
the script that reads it.

## Environment

This repository holds the scripts, data and figures of the paper, without the manuscript. The
simulations use [twax](https://github.com/juardilag/twax), the NM-TWA library, which is
developed separately and released after the paper. Install the version used for the
paper:

```bash
conda env create -f environment.yml
conda activate nm-twa
pip install "twax @ git+https://github.com/juardilag/twax.git@71a7cca"
```

App. D 1 of the paper states the noise synthesis, the integrator and the memory sum,
and the twax repository documents their implementation. The integrator is of second order
for the deterministic part of the equations: a spin rotates about its field (the rotation step,
default since twax 71a7cca). The NM-TWA data of every figure were produced with this version.
The batch-size check (`app_cavity/batch_check.py`), which no figure shows, was made with an earlier
version and the Heun step. Some cluster scripts (`ccr_*.sbatch`) keep the former name of the library, `keldax`. The
scripts pass `mem_float32=False`, so the memory history is kept in double precision as
in the paper, whereas twax stores it in single precision by default.

[`environment.yml`](environment.yml) pins the versions used for the paper and installs
the CPU build of JAX, which is enough for everything in the quick start. The production
runs need an NVIDIA GPU, and the file says how to install the CUDA build.

Scripts are run from inside their folder with

```bash
PYTHONPATH=.:.. python <script>.py
```

`.` makes the folder's own modules importable, and `..` the shared figure style
[`prxstyle.py`](prxstyle.py). Several folders have modules with the same name (`run.py`,
`exact.py`, `rabi.py`), so do not put two section folders on the path at once.

## Quick start: all figures and numbers from the shipped data

```bash
for d in method results_A results_B results_C app_cavity app_performance; do
  (cd $d && for f in figure_*.py; do PYTHONPATH=.:.. python $f; done)
done
for d in results_A results_B results_C app_cavity app_performance; do
  (cd $d && PYTHONPATH=.:.. python paper_numbers.py)
done
(cd results_A && PYTHONPATH=.:.. python dt_check.py --report)
(cd app_cavity && PYTHONPATH=.:.. python batch_check.py --report)
(cd app_spin && PYTHONPATH=.:.. python lowering.py --report)
```

The first loop overwrites `figures/figure_*.pdf` (and some `.png`) in place. The
regenerated figures are identical to the shipped ones (up to sub-pixel text placement
with other matplotlib versions). The second prints, folder by
folder, the numbers the paper quotes, each labelled with the paper item (LaTeX label)
it supports.

## Convergence

This section records the numerical settings and the convergence checks behind each figure,
to which the data availability statement of the paper refers.

| Fig. | trajectories | dt | τ_mem | ω_max | nodes |
|---|---|---|---|---|---|
| 2 | 1.2×10⁵ | 0.01/ω₀ | whole run | 200 κ | 2×10⁵ |
| 3 | 400 | 0.02/ω_z | 300/ω_z | 20 ω_z | 10⁵ |
| 4 | ≤ 8×4000 | 0.01/ω₀ | 60/ω₀ | 30 ω_c | 100 ω_max τ_mem |
| 5 | 4000 | 0.02/U | 30/U | 150 U | 4.5×10⁵ |

The columns give the number of trajectories, the time step dt, the memory cutoff τ_mem,
the frequency ceiling ω_max and the number of nodes of the midpoint quadrature of the
frequency integrals. Fig. 6(a) uses the settings of Fig. 2(b); Fig. 6(b) uses 6×10⁴
trajectories with the same dt, up to g = 2.8 ω₀ (the converged range at this dt; see
`app_cavity/README.md`). The runs at the lower static fields use the settings of Fig. 5. Exceptions are stated below, and the settings of
Fig. 7 in [`app_performance/README.md`](app_performance/README.md).

Where an exact solution exists, its difference from NM-TWA bounds the combined error of
these settings and of the truncation.

- **Figs. 2 and 6.** The exact solution is that of the master equation of Sec. III A. The
  memory kernel of the cavity is known in closed form, so ω_max = 200 κ (= 200 ω₀ here)
  cuts only the spectrum of its noise. The
  moment shift of the star-product correction couples the trajectories of a batch, which
  makes the standard errors of these figures, computed as if the trajectories were
  independent, up to a fifth too small, but runs with batches of 4000 to 16000
  trajectories agree with batches of 8000 within about two standard errors at every time
  (`app_cavity/batch_check.py --report`). Halving the time step changes the curves of
  Fig. 2 by at most 0.01 (`results_A/dt_check.py --report`).
  Without the correction, the runs of Fig. 6(a) with the cavity integrated out and with the
  cavity propagated differ by at most 0.012, 0.009 and 0.007 at g = 0.6, 1.2 and 1.8 ω₀
  (largest of 301 times), at most three combined standard errors, as expected for the
  largest of 300 points (`app_cavity/paper_numbers.py`).
- **Fig. 3.** The reference is the N → ∞ solution of Sec. III B 1, with J_γ(ω) cut at the
  same ω_max. We use dt = 0.01/ω_z and τ_mem = 1000/ω_z at the two smallest δ with the
  atomic bath and at T = 2 ω_z, and dt = 0.005/ω_z for the inset (`results_A/paper_numbers.py`).
- **Fig. 4.** No exact solution is available for the spectra, so we halved the time step
  and lengthened the memory cutoff until the results no longer changed, as Sec. II
  prescribes. The spectra are measured after a waiting time of 1200/ω₀ in the normal
  phase and of 4800/ω₀ in the superradiant phase. Their error bars are the standard error
  across eight independent runs. For the superradiant cells at N = 512, g = 1.2 ω₀
  (job 27110552, `results_B/ccr_fdr7.sbatch`, data `results_B/data/f7_*`), halving dt to
  0.005/ω₀ and lengthening τ_mem to 150/ω₀ keep the ratio at both polariton peaks within
  1.5 standard errors (a_x at ω₋: 0.848 ± 0.007, 0.840 ± 0.007, 0.849 ± 0.006;
  σˣ at ω₋: 0.846 ± 0.005, 0.849 ± 0.002, 0.853 ± 0.003; σˣ at ω₊: 0.9953, 0.9933,
  0.9949 ± 0.002; 8 runs each) and leave the tilt of the a_x ratio across ω₋
  unchanged, so that tilt is not numerical. These checks of σˣ use a correlation window
  of 80/ω₀. Fig. 4 draws the superradiant σˣ from runs with a window of 400/ω₀ (`f8_*`),
  which resolves the width of its upper peak and gives 0.854 ± 0.003 at ω₋ and
  1.005 ± 0.004 at ω₊.
- **Fig. 5 and lower static fields.** The reference is the HEOM solution, which is exact for the fitted
  bath correlation function once the hierarchy is converged. We fit the correlation
  function of Sec. III C at lags up to 12/U by four exponentials, with a largest error of
  5×10⁻³ relative to its maximum, and truncate the hierarchy of auxiliary density
  matrices at depth three. Both NM-TWA and HEOM are averaged over the last fifth of a run
  of 3200/U, which leaves out the transients. Raising the depth to four at Ω = 3U, or
  doubling the run length at four drive frequencies, changes the HEOM solution by less
  than 1.5%. The change is largest at the maximum near 3U, where the longer run halves
  the difference between NM-TWA and HEOM.

  The paper shows the critical static field Δ_s = U. We also computed Δ_s = 0 and U/2. The
  table gives the median and, in parentheses, the largest relative difference of the order
  parameter from the HEOM solution, in percent, at N = 64 and Δ_d = 0.3U, with the bath of
  Fig. 5.

  | Δ_s | Redfield | Lindblad | NM-TWA | HEOM frequencies |
  |---|---|---|---|---|
  | 0 | < 0.1 (0.2) | 0.3 (10) | < 0.1 (11) | 32 |
  | U/2 | < 0.1 (0.3) | 3.5 (13) | 0.1 (4) | 28 |
  | U | 0.4 (5.8) | 8 (50) | 1.8 (8) | 34 |

  The differences are taken at the drive frequencies between 0.05U and 8U at which HEOM was
  computed. At Δ_s = 0 the master equations were computed at 30 of them (0.95U and 1.05U are
  missing). Below the critical field the Redfield equation agrees with HEOM to a fraction of
  a percent. The largest difference of NM-TWA, at Δ_s = 0, lies near Ω = U, where the order
  parameter falls steeply, and exceeds its largest one at the critical field. The median
  difference of the Lindblad equation grows as Δ_s approaches U.

  The checks behind Fig. 5 and this table, at N = 64 and Δ_s = U unless stated.
  `python results_C/paper_numbers.py` prints these numbers from the shipped data
  (block `app:checks`, and `app:lmg` for the N = 32 row).

  | Check | Result | Data (`results_C/data/delta_scan/`) | Job / script |
  |---|---|---|---|
  | Run length 3200/U → 6400/U, HEOM | Ω = 0.4, 1.6, 3, 3.8 U: +0.01%, −0.01%, +1.4%, +0.2% | `crit_T6400/heom_*` | `ccr_crit_conv.sbatch` tasks 0–3 |
  | Run length 3200/U → 6400/U, \|NM-TWA − HEOM\| | same Ω: 0.015→0.016, 0.034→0.033, 0.015→0.009, 0.024→0.030 | `crit_T6400/twa_*` | same |
  | HEOM depth 3 → 4 at Ω = 3U | 0.6865 → 0.6853 (change 1.3×10⁻³; \|NM-TWA − HEOM\| = 0.015) | `crit_L4/heom_N64_S1.00_D0.30_W3.000.npy` | `ccr_crit_conv.sbatch` task 4 |
  | Fit of C(τ) by four exponentials | largest error 4.5×10⁻³ of its maximum, lags ≤ 12/U | stored in each HEOM file | `delta_scan.py` |
  | Spin sampling: N spins 1/2 (dTWA) vs Gaussian collective | Ω = 1.6, 2.3, 3.8 U: +0.0013, +0.0004, −0.0004 | `crit_T3200/twad_*` | `ccr_crit6.sbatch` task 12 |
  | Statistical error of NM-TWA (4000 trajectories, one seed for all Ω) | the dTWA runs are independent of the production runs. They differ by at most 0.0013 at Ω = 1.6, 2.3, 3.8 U and by 0.003, 0.006, 0.005 at Ω = 3.45, 3.5, 3.55 U, where the curve is steepest, so the standard error stays below the width of the NM-TWA line of Fig. 5 (about 0.009 on its axis). With one seed the statistical errors are correlated along Ω | the same, and `twad_*_W3.{450,500,550}` | `delta_scan.py` |
  | Redfield equation in its periodic state → over the same run as HEOM (last fifth of 3200/U) | largest difference from HEOM 5.8% → 5.5%, median 0.4% both; unchanged at Δ_s = 0 and U/2 | `redfield_N64_*` (entries 1 and 4) | `redfield.py` |
  | System size N = 32 → 64, \|NM-TWA − HEOM\|/HEOM | median 3.6% → 2.2%, largest 15% → 8.2% (26 common Ω); on the steep fall above the maximum the N = 32 runs are too short for this comparison, so the paper makes it only below the maximum | `crit_T3200/{heom,twa}_N32_*` | `ccr_crit3.sbatch` tasks 13–25 |
  | Floquet master equations: harmonics and RK4 steps per period | K_max 400 → 600 and 4096 → 16384 steps move Redfield at Ω = 0.01U by < 10⁻⁴ | — | `axis_x._floquet_res` |
  | Floquet Redfield (`redfield.py`) vs an independent time-domain Redfield | N = 16, run 400/U, Ω = 0.6–8U: within 0.04% | `redfield_check/check2_N16.log` | `redfield_check/tcl2.py`, `check2.py` |

## Rerunning the simulations

The data were produced partly on a workstation (NVIDIA GeForce RTX 5070, AMD Ryzen 7
9700X) and partly on a Slurm cluster (NVIDIA H100, A100 and L40S GPUs, Intel Xeon CPU
nodes). The `ccr_*.sbatch` files are the cluster jobs as they were run, kept as the
record of how each data file was made. They are site-specific and must be edited
before use:

- `#SBATCH --account`, `--partition`, `--qos`, `--constraint`, `--exclude` and the GPU
  names in `--gres` (for example `gpu:nvidia_h100:1`) refer to that cluster.
- They activate a virtual environment with `source ~/envs/fdr/bin/activate`. Replace
  this with `conda activate nm-twa`.
- Most run in the directory they are submitted from (`cd "$SLURM_SUBMIT_DIR"`), so
  submit them from their folder. Some put a checkout of the library (`$HOME/twax_*`,
  `$HOME/keldax_*`) on `PYTHONPATH` and print where it is imported from; with twax
  installed by pip, drop these lines.

Jobs on preemptible partitions were requeued, and the array jobs cache their output
per point, so a preempted task repeats only itself.

## Conventions

- Units are those of each figure's caption: the cavity frequency ω₀ in Figs. 2, 4, 6
  and 7, the atomic frequency ω_z in Fig. 3, and the LMG coupling U in Fig. 5.
- The bath cutoff that the paper calls ω_c is `omega_M` in the code of `results_A/`.
- The bath strength that the paper calls γ is `alpha` (`--alpha`) in the code of
  `results_B/` and `results_C/`.
- The LMG coupling that the paper calls U is `J` in the code of `results_C/`. There, the
  paper's J(ω) is only the spectral density.
- The waiting time t_w of Sec. III B 2 is `t_p` (`--t-p`). `--tau-max` is the longest
  lag of the measured correlation and response, not the memory cutoff τ_mem
  (`--mem-time`).

## How to cite

```bibtex
@article{NMTWA,
  title   = {A TWA solver of open quantum many-body dynamics beyond Lindblad paradigm},
  author  = {...},
  journal = {arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

The repository is licensed under the Apache License 2.0, see [`LICENSE`](LICENSE).
twax has its own license, given in its repository.
