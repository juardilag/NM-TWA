# app_performance: Fig. 7 and the Performance appendix

This folder reproduces Fig. 7 (`fig:cost`) and the numbers behind the Performance
subsection of the appendix "Numerical implementation" (`app:cost`). The benchmark is
NM-TWA for the Dicke model of Sec. III A with the cavity integrated out
(ω₀ = ω_z = κ = 1, g = 1, N = 64 unless varied, t_max = 20, dt = 0.01,
τ_mem = 12/κ unless varied, double precision), against the exact Lindblad solution
computed with QuTiP.

## Reproduce from the saved data

From this folder, in the environment of the [root README](../README.md#environment):

```bash
PYTHONPATH=.:.. python figure_7.py       # figures/figure_7.pdf, Fig. 7 of the paper (a few s)
PYTHONPATH=.:.. python paper_numbers.py  # the numbers behind the Performance appendix
```

## How the timings are taken

- Each timing in the data is the median over the repeats of one job, after one
  warm-up call that compiles the run and is not timed (`bench.py`, `_timed`).
  Compilation is therefore not included in any time quoted in the paper.
- A point of Fig. 7 is the mean over independent jobs (five for NM-TWA, five or ten for
  the exact solution), and its error bar is the sample standard deviation over jobs
  (`rep_stats.py`).
- The exact solution runs on 8 threads of the host CPU of the H100 node (Intel Xeon
  Platinum 8468), or on the H100 through qutip-jax. Its photon cutoff n_c is the
  smallest of the candidates whose curve agrees within 10⁻⁴ with the next one
  (`exact.converged_ncut`): n_c = 16 up to N = 40, 24 for N = 48 to 64, 36 for
  N = 96 to 144 (printed by `paper_numbers.py`). The cutoff search is not timed.
- In Fig. 7(b) the separate spins run in one batch of 10⁵ trajectories up to
  N = 2048, in batches of 2.5 × 10⁴ at N = 4096 (`ext`) and as ten calls of 10⁴ at
  N = 8192 (`ext3`), because the initial states alone would not fit in device memory.
  Each extension repeats the last size of the previous series: `ext` agrees with it
  within 1 %, and `ext3`, with its smaller batches, takes 8 % longer. A run of separate
  spins whose largest size differs by more than 5 % from the median of the five runs with
  the same settings is left out (`figure_7.OUTLIER_TOL`). This removes two runs, both
  about twice as slow as their repeats: job 27146925 of the series up to N = 2048 (128 s
  against 64 s at N = 2048) and job 27146947 of `ext` (262 s against 128 s at N = 4096).
  The jobs share 8-GPU nodes; we did not establish why they were slower.
  `paper_numbers.py` prints the runs it drops.
- The run-length series uses batches of 2.5 × 10⁴ trajectories, so its times are
  slightly longer than those of one batch of 10⁵.

## Results behind the Performance appendix

The appendix gives the scalings; the numbers are here, as printed by `paper_numbers.py`.

- **Throughput, Fig. 7(a).** One H100 advances a collective spin by about 10⁹ trajectory
  steps per second once it is fully used. The rate rises up to about 2 × 10⁵ trajectories
  and then stays constant.
- **Memory, Fig. 7(c).** Keeping the whole history (τ_mem = 20/κ) instead of the shortest
  cutoff lowers the rate by 2.3 on the H100, 2.1 on the A100 and 2.6 on the L40S. The memory
  sum is evaluated in blocks of consecutive steps, whose older history is one matrix
  product; this form was chosen after profiling with NVIDIA Nsight Systems.
- **Exact Lindblad solution, Fig. 7(b).** At N = 64 it takes thousands of times longer than
  NM-TWA on the 8 CPU threads (1404 s against 0.23 s) and about eighty times longer on the
  H100 (18 s). The dimension of the permutation-symmetric sector is (N + 1) n_c.
- **CPU.** On one core of an Intel Xeon Gold 6230 the same NM-TWA code is about 600 times
  slower than on one H100, and as twenty independent single-core processes on one socket
  about 36 times slower.
- **Star-product correction.** The runs of Fig. 7 do not use it. The shift of the
  trajectories is solved iteratively for a whole batch after each time step and makes a
  run about eight to ten times longer (one atom, 6 × 10⁴ trajectories in batches of 8000,
  `seconds` in `app_cavity/star_scan_identity.json`). Subtracting from the memory term
  costs nothing measurable.
- **Individual baths.** `bench_individual.py` times N separate spins with one bath each
  against a common bath. On a CPU the time grows no faster than N up to N = 512
  (`data_individual/cpu_smoke/bench_individual.json`, 100 trajectories).
- **Floquet Redfield equation of Sec. III C.** The one-period map has (N + 1)⁴ entries.
  Building it from (N + 1)² basis matrices over the M time steps of a period costs a time
  proportional to M (N + 1)⁵, and its diagonalization one proportional to (N + 1)⁶, which
  dominates once N + 1 exceeds M. Integrating the equation in time avoids the
  diagonalization, but each step still costs at least of order (N + 1)³ operations.

## Files

| File | Role |
|---|---|
| `figure_7.py` | draws Fig. 7 |
| `window.py` | reads the memory-cutoff runs of Fig. 7(c) |
| `paper_numbers.py` | prints the numbers behind the appendix |
| `rep_stats.py` | mean and standard deviation over the jobs of a campaign |
| `bench.py` | benchmark driver: `--arm device`, `window`, `twa` (size sweeps), `exact`, `scaling`. Settings through `BENCH_*` and `SCALE_*` environment variables |
| `run.py`, `rabi.py` | the benchmarked NM-TWA run (twax) |
| `exact.py` | the exact Lindblad solution (QuTiP, optionally qutip-jax on a GPU) |
| `ccr_rep_common.sh` | sourced by the jobs: one directory per job, and a header with node, CPU, GPU and JAX version |
| `ccr_v2.sbatch`, `_submit_v2.sh`, `_submit_v2_text.sh` | the NM-TWA runs (all of `data_*_v2/`) |
| `ccr_rep2_h100.sbatch`, `ccr_ext_h100.sbatch`, `ccr_exact_cpu.sbatch`, `ccr_exact_gpu.sbatch` | the exact runs (`data_rep2/`, `data_n1e5/`) |

## Data

Each campaign directory holds one subdirectory per job, `<kind>_<node>_<job id>`.

| Directory, kind | Jobs | Made by | Used for |
|---|---|---|---|
| `data_rep2_v2/h100` | 5 | `ccr_v2.sbatch` `PART=ladder` | Fig. 7(a): 10³ to 4 × 10⁵ trajectories in one batch, 10⁶ and 2 × 10⁶ in batches of 10⁵ |
| `data_n1e5_v2/h100s` | 5 + 5 | `PART=twa`, `PART=runlen` | Fig. 7(b) NM-TWA up to N = 2048 for separate spins; run length |
| `data_n1e5_v2/h100x`, `h100z` | 5 each | `PART=ext`, `PART=ext3` | Fig. 7(b) separate spins at N = 4096 and 8192 |
| `data_n1e5_v2/h100`, `a100`, `l40s` | 5 each | `PART=n1e5` | 10⁵ trajectories on each GPU |
| `data_n1e5_v2/cpu` | 5 | `PART=cpu1` | one core of an Intel Xeon Gold 6230 |
| `data_n1e5_v2/cpu20p` | 5 | `PART=cpu20p` | 20 pinned single-core processes of 5 × 10³ trajectories on one socket |
| `data_n1e5_v2/cpu20` | 2 | `PART=cpu20` | one process on the 20 cores of a socket (supplementary) |
| `data_window_v2/h100`, `a100`, `l40s` | 5 each | `PART=window` | Fig. 7(c) |
| `data_rep2/h100` | 10 | `ccr_rep2_h100.sbatch` | Fig. 7(b) exact solution on the CPU up to N = 24 (`bench_exact.npz`) |
| `data_rep2/ext` | 10 | `ccr_ext_h100.sbatch` | exact solution at N = 28, 32 (`bench_exact_ext.npz`) |
| `data_n1e5/exactcpu` | 5 per N | `ccr_exact_cpu.sbatch` | exact solution on the CPU at N = 40 to 64 |
| `data_n1e5/exactgpu` | 5 + 5 | `ccr_exact_gpu.sbatch` | exact solution on the H100 up to N = 128, and N = 144 |

The NM-TWA data were taken on 2026-11-28; the exact data in October 2026 with the same
`bench.py` settings. The exact solution does not use twax, so the change of twax
between the two campaigns does not affect it. The `data_rep2/ext` jobs also wrote an
NM-TWA file (`bench_persite_gpu_ext.npz`) that is not used; it is kept because
`figure_7.py` reads only jobs that completed both arms.

## Rerunning the benchmarks

Read the cluster notes in the [root README](../README.md#rerunning-the-simulations)
first. Timings depend on the hardware, so a rerun reproduces the ratios and the shape of
Fig. 7, not the absolute times, unless it uses the same devices: NVIDIA H100 80GB HBM3
(SXM) on 8-GPU nodes with an Intel Xeon Platinum 8468 host, NVIDIA A100-PCIE-40GB,
NVIDIA L40S, and exclusive Intel Xeon Gold 6230 nodes for the CPU. The job scripts
record how the runs were made on our cluster (account, partitions, and the Python
environment `~/envs/fdr`, with qutip-jax and diffrax in `~/qjlib` for the GPU exact
runs); adapt these lines to your cluster.

| Script | What it submits or runs | Time limit per job |
|---|---|---|
| `_submit_v2.sh` | five jobs each of `ccr_v2.sbatch` with `PART=ladder`, `twa`, `ext`, `ext3` on the H100, and `window` on the H100, A100 and L40S | 2 h |
| `_submit_v2_text.sh` | five jobs each of `runlen` (H100), `n1e5` (H100, A100, L40S), `cpu1`, `cpu20p`, and two of `cpu20` | 2-6 h |
| `ccr_rep2_h100.sbatch`, `ccr_ext_h100.sbatch` | one H100 node each; submit ten times | 2.5 h, 3 h |
| `ccr_exact_cpu.sbatch` | one N per job: `sbatch --export=ALL,N=40 ccr_exact_cpu.sbatch`, five per N | 10 h |
| `ccr_exact_gpu.sbatch` | five jobs, and five more with `SIZES=144 SFX=_gpuN144` | 12 h |

Each job writes to a new `<campaign>/<kind>_<node>_<job id>/` directory, so reruns add
jobs rather than overwrite them, and `rep_stats.py` averages over all jobs present. A
single benchmark also runs on any machine, for example
`BENCH_NTRAJ=1000 BENCH_DATA=test PYTHONPATH=.:.. python bench.py --arm device --tag test`.
