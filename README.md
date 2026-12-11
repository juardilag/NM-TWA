# Solving non-Markovian open quantum dynamics with phase space methods

Code, data and figures of the paper *Solving non-Markovian open quantum dynamics with
phase space methods*, arXiv:XXXX.XXXXX.

We introduce a non-Markovian truncated Wigner approximation (NM-TWA), a four-step
recipe in which a bath in a Gaussian state, with a coupling linear in its operators, is
integrated out exactly and only the system is treated semiclassically, so that each
trajectory obeys a generalized Langevin equation with a memory kernel and a colored
noise. In the dissipative Dicke model, NM-TWA matches the exact solution for thirty
atoms and the exact photon number near the superradiant transition, and in the cases
tested the polaritons obey the quantum fluctuation–dissipation relation unless the
bath damps them only weakly. For a Lipkin–Meshkov–Glick (LMG) model driven across its
critical point, NM-TWA needs no Floquet basis and follows a numerically exact solution
(hierarchical equations of motion), with an error that shrinks for larger numbers of
spins, also where the Redfield equation is unstable. Since the trajectories
are independent and their cost grows at most about linearly with the number of atoms,
NM-TWA runs efficiently on graphics processing units (GPUs).

## Folder map

Every figure, table and quoted number of the paper is reproduced by the folder listed
here. Figure and table numbers are those of the compiled paper, with the LaTeX label
in parentheses.

| Folder | Paper items |
|---|---|
| [`method/`](method/) | Fig. 1 (`fig:protocol`), Sec. II |
| [`results_A/`](results_A/) | Fig. 2 (`fig:rabi`), Sec. III A (`sec:dicke_cavity`); Fig. 3 (`fig:exponents`), Sec. III B 1; their paragraphs of App. D 2 (`app:checks`) and rows of Table II (`tab:settings`) |
| [`results_B/`](results_B/) | Fig. 4 (`fig:fdr`), Sec. III B 2 (`sec:thermalization`); its paragraph of App. D 2 and row of Table II |
| [`results_C/`](results_C/) | Fig. 5 (`fig:methods`), Sec. III C; App. C (`app:lmg`) with Fig. 7 (`fig:lmgsub`) and Table I (`tab:lmg`); its paragraph of App. D 2 and row of Table II |
| [`app_spin/`](app_spin/) | the lowering-operator statement of App. A 3 (`app:spin`), not shown in the paper |
| [`app_cavity/`](app_cavity/) | Fig. 6 (`fig:persp`), App. B (`app:cavity`); the batch-size check of App. D 2 |
| [`app_performance/`](app_performance/) | Fig. 8 (`fig:cost`), App. D 3 (`app:cost`) |

The rest of App. A is a derivation and has no code. Values that support a statement of the
paper without being quoted in it are printed by the folder's `paper_numbers.py` and
listed in its README.

Each folder holds the scripts, the saved data (`data/`, and `data_*` campaign folders
in `app_performance/`) and the figures (`figures/`). The figure and number scripts read
only saved data, so every result can be checked without running a simulation. Each
folder README lists, for every data file, the command or cluster job that made it and
the script that reads it.

## Environment

This repository holds the scripts, data and figures of the paper; the manuscript is not included. The
simulations use [twax](https://github.com/juardilag/keldax), the NM-TWA library, which is
developed separately and released after the paper. Install the version used for the
paper:

```bash
conda env create -f environment.yml
conda activate nm-twa
pip install "twax @ git+https://github.com/juardilag/keldax.git@28168b6"
```

App. D 1 of the paper states the noise synthesis, the integrator and the memory sum,
and the twax repository documents their implementation. Most data were produced with
earlier versions of the library, some of them while it was called `keldax`; the cluster
scripts (`ccr_*.sbatch`) keep that name. The current version gives the same results
within the statistical errors (each folder README says how this was checked). The
scripts pass `mem_float32=False`, so the memory history is kept in double precision as
in the paper; the default of twax stores it in single precision.

[`environment.yml`](environment.yml) pins the versions used for the paper and installs
the CPU build of JAX, which is enough for everything in the quick start. The production
runs need an NVIDIA GPU; the file says how to install the CUDA build.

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

The first loop overwrites `figures/figure_*.pdf` (and some `.png`) in place; the
regenerated figures are identical to the shipped ones (up to sub-pixel text placement
with other matplotlib versions). The second prints, folder by
folder, the numbers the paper quotes, each labelled with the paper item (LaTeX label)
it supports.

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
  and 8, the atomic frequency ω_z in Fig. 3, and the LMG coupling U in Figs. 5 and 7.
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
  title   = {Solving non-Markovian open quantum dynamics with phase space methods},
  author  = {...},
  journal = {arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

The repository is licensed under the Apache License 2.0, see [`LICENSE`](LICENSE).
twax has its own license, given in its repository.
