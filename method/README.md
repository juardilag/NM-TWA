# method: Sec. II, Fig. 1

This folder draws Fig. 1 (`fig:protocol`), the schematic of the NM-TWA protocol of
Sec. II (`sec:method`): (a) the system and its bath, (b) the generalized Langevin
equation with its memory kernel and colored noise, (c) the sampling of the initial
state and the average over trajectories. The figure is drawn from code, except the
averaged curve of panel (c), which is the one-atom NM-TWA curve at g = 0.6 ω₀
(trajectory part of the star-product correction only) read from
`../results_A/data/twax_a_g0.6.npy`.

## Reproduce

From this folder, in the environment of the [root README](../README.md#environment):

```bash
PYTHONPATH=.:.. python figure_1.py   # writes figures/figure_1.pdf, about 2 s on a CPU
```

## Files

| File | Role |
|---|---|
| `figure_1.py` | draws Fig. 1 |
| `figures/figure_1.pdf` | Fig. 1 as included in the paper |
