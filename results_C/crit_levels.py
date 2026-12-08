"""Numbers behind the III C curve explanation and the app:lmg shading threshold (2026-11-27):
the frequency of the transition from the lowest level to the second excited one (same parity,
which S^x conserves) over the fields that the drive sweeps, Delta = U -/+ 0.3U; the thermal
order parameter of the undriven spin at Delta = U, T = 0.4U (bare Gibbs state, no bath);
the largest Redfield growth rate at the unshaded drive frequencies of each static field.

    python crit_levels.py
"""
import glob
import re

import numpy as np

N, T = 64, 0.4
j = N / 2
m = np.arange(j, -j - 1, -1)
Jz = np.diag(m)
jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1)
Jx = (jp + jp.T) / 2


def spectrum(D):
    return np.linalg.eigh(-(2.0 / N) * Jz @ Jz - 2 * D * Jx)


for D in (0.7, 1.0, 1.3):
    E, _ = spectrum(D)
    print(f"Delta = {D}U: E2 - E0 = {E[2] - E[0]:.3f}U, gap E1 - E0 = {E[1] - E[0]:.3f}U")
    pop = np.exp(-(E - E[0]) / T) > 0.01 * 1.0     # levels with Boltzmann weight > 1%
    nn = np.flatnonzero(pop[:-2])
    print(f"   n -> n+2 of populated levels: {(E[nn + 2] - E[nn]).min():.2f}U to "
          f"{(E[nn + 2] - E[nn]).max():.2f}U; "
          f"whole spectrum {E[-1] - E[0]:.0f}U")
lo = hi = None                          # populated n -> n+2 over the whole sweep 0.7U-1.3U
for D in np.linspace(0.7, 1.3, 61):
    E, _ = spectrum(D)
    nn = np.flatnonzero(np.exp(-(E[:-2] - E[0]) / T) > 0.01)
    w = E[nn + 2] - E[nn]
    lo, hi = min(w.min(), lo or 1e9), max(w.max(), hi or 0)
print(f"sweep 0.7U-1.3U: populated n -> n+2 from {lo:.2f}U to {hi:.2f}U (III C: 'about 0.7U and 3U')")
E, V = spectrum(1.0)
p = np.exp(-(E - E[0]) / T)
p /= p.sum()
sz2 = (V.T @ ((2 * Jz / N) @ (2 * Jz / N)) @ V).diagonal()
print(f"thermal order parameter at Delta = U, T = {T}U, N = {N}: {np.sqrt(p @ sz2):.3f}")
for ds in (0.0, 0.5, 1.0):
    r = [np.load(q)[1] for q in glob.glob(f"data/delta_scan/margin_N64_S{ds:.2f}_D0.30_W*.npy")]
    r = np.array([x for x in r if np.isfinite(x)])
    print(f"Delta_s = {ds}: largest growth rate at unshaded frequencies {r[r <= 1e-3].max():.1e}U")
