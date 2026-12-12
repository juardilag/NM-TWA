# app_cavity: App. B, Fig. 6

This folder reproduces Fig. 6 (`fig:persp`) and the numbers of App. B (`app:cavity`):
the quantum Rabi model (one atom, ω_z = 0.4 ω₀, κ = ω₀) simulated by NM-TWA with the
cavity propagated together with the atom, with the cavity integrated out, and with the
cavity integrated out plus the star-product correction (memory term minus its part
along S^x(t), plus the moment shift `twax.spin_identity`; Sec. III A), against the exact
Lindblad solution, at
g = 0.6, 1.2 and 1.8 ω₀, and the scan of the deviation over 13 couplings.

## Reproduce from the saved data

From this folder, in the environment of the [root README](../README.md#environment):

```bash
PYTHONPATH=.:.. python figure_6.py        # figures/figure_6.pdf (1 s)
PYTHONPATH=.:.. python paper_numbers.py   # numbers of App. B and the Fig. 6 caption (1 s)
```

`paper_numbers.py` prints the largest deviation of each Fig. 6 curve from the exact
solution and the factor by which the correction reduces it, the agreement between the
cavity propagated and integrated out, the coupling scan behind the statements that the
deviation with both parts stays below 0.006 up to 0.8 ω₀, just below g_c = 0.89 ω₀, and below the
deviation without the correction up to 3.2 ω₀ (see the general coupling scan below).

## Files

| File | Role |
|---|---|
| `figure_6.py` | draws Fig. 6. `--compute` first computes the missing curves |
| `paper_numbers.py` | prints the numbers of the appendix |
| `rabi.py`, `run.py` | model and NM-TWA with the cavity propagated or integrated out |
| `exact.py` | exact Lindblad reference (qutip), converged in the photon-number cutoff |
| `star_scan.py` | coupling scan |
| `batch_check.py` | independent batches of 1000 to 16000 trajectories: true against drawn standard error, agreement between batch sizes (App. D 2). `--report` prints from `data/batch_check.npz`; without it, simulates on one GPU (about an hour) |
| `ccr_starscan_identity.sbatch` | cluster job for the coupling scan (`star_scan_identity.json`) |

## Data

The file names start with `twax_`, the name of the library.

| File | Content | Made by | Read by |
|---|---|---|---|
| `data/twax_star_g{0.6,1.2,1.8}_{explicit,memory_plain,memory_star}.npy` | Fig. 6, NM-TWA with the cavity propagated (not drawn, used for the agreement), integrated out (dashed), and integrated out with the trajectory part of the correction alone (not drawn since 2026-12-11). (t, mean, standard error), 1.2 × 10⁵ trajectories | `figure_6.py --compute` (one GPU, minutes) | `figure_6.py`, `paper_numbers.py` |
| `data/exact_star_g{0.6,1.2,1.8}.npy` | Fig. 6, exact solution | `figure_6.py --compute` (qutip on a CPU, minutes) | the same |
| `data/twax_star_g{0.6,1.2,1.8}_memory_staridt.npy` | Fig. 6, integrated out with the correction and the identity, solid lines | `figure_6.py --compute` | `figure_6.py`, `paper_numbers.py` |
| `star_scan_identity.json` | largest and rms deviation from the exact solution at 13 couplings g = 0.2 to 3.0 ω₀ (0.22 to 3.35 g_c), 6 × 10⁴ trajectories, for the forms cavity propagated, integrated out, integrated out with the trajectory part of the correction (`star`), with the ensemble part (`identity`) and with both (`star_identity`) | `ccr_starscan_identity.sbatch` (`star_scan.py --part engines`), one GPU, 12 min | `paper_numbers.py` |

Settings: dt = 0.01/ω₀, frequency ceiling 200 κ with 2 × 10⁵ quadrature nodes, memory
history in double precision. With the cavity integrated out the memory integral runs
over the whole history of the run (t ≤ 30/ω₀); no memory cutoff is applied. The kernel
decays as e^{-κτ}.

## Rerunning the simulations

`figure_6.py --compute` runs locally and computes only the files that are missing, so
delete a file to recompute it. For the coupling scan, read the cluster notes in the
[root README](../README.md#rerunning-the-simulations), then submit
`sbatch ccr_starscan_identity.sbatch` from this folder, or run its `star_scan.py` command on any
machine with a GPU. The job's Slurm account and partition and the virtual environment
`~/envs/fdr` are those of our cluster; replace them with your own.

[`../app_performance/`](../app_performance/) benchmarks the same model with its own
copies of `rabi.py` and `exact.py`.

## Note

At T = 0 the variance of the noise that the cavity produces on the atoms (`rabi.py`) is
the fraction (2/π) arctan(ω₀/κ) of that of the noise of Eq. (`eq:cavnoise`) in
Sec. III A, which tends to 1 for κ ≪ ω₀ and is 1/2 at κ = ω₀. The noise is synthesized
from its stationary correlation without sampling the initial cavity amplitude
separately, because the vacuum is the stationary state of the damped cavity.

## General coupling scan (App. B, last paragraph)

`ccr_starscan_general.sbatch` (job 27020559, 2026-12-05) runs `star_scan.py` for five
(kappa, omega_z) = (1, 0.4), (0.5, 0.4), (2, 0.4; dt = 0.005), (1, 0.2), (1, 0.8) omega_0,
15 couplings up to 5 omega_0, 60000 trajectories. Output: `data/star_general/star_scan_general_k*_w*.json`
(max and rms deviation of <sigma^x>(t) from the exact solution for plain, star, identity, star_identity).
The trajectory part alone first exceeds plain at 2.57, 2.27, 2.82, 2.60, 3.10 g_c (same order of cases); both parts
first exceed plain at 3.72, 3.05, never, 4.69, 3.08 g_c, so they stay below plain up to at least 2.5 g_c in every case.
Fig. 6(b) plots the (1, 0.4) case: both parts <= 0.0052 for g <= 0.8 omega_0, plain 0.123 at 0.8. `data/star_general/k*_w*.json` (no prefix) are earlier local runs at 20000 trajectories.

## Strong-coupling time step (App. B, Fig. 6(b))

Above about 3 omega_0 the uncorrected and propagated-cavity runs are not converged at dt = 0.01
(plain 0.137 at 5 omega_0 falls to 0.014 at dt = 0.0025); the corrected run is. Runs at g = 2.2-5.0:
`star_scan_fine_k1.0_w0.4.json` (dt 0.01), `star_scan_dt0.005{a,b}_*`, `star_scan_dt0.0025_*` (local, 60000
trajectories) and `star_scan_dt0.00125_g*_*` (`ccr_starscan_dt.sbatch`, job 27122429; agrees with dt 0.0025
within about 0.01). `star_scan_converged_k1.0_w0.4.json` merges the general scan (dt 0.01) for g <= 2.8 with
dt 0.0025 for g >= 3.2. Fig. 6(b) draws it up to g = 2.8 omega_0 (3.1 g_c, author 2026-12-11), where every point
has the settings of Fig. 2(b); the crossing near 3.2 omega_0 (3.6 g_c), quoted in App. B as "in further runs
with a smaller time step", comes from the same file. `paper_numbers.py` prints both.
