"""Numbers of Sec. III C, fig:methods, fig:lmgsub, tab:lmg, app:lmg and the fig:methods
paragraph of app:checks, from the shipped data in data/delta_scan/.

    PYTHONPATH=.:.. python paper_numbers.py

Relative differences are (method - HEOM)/HEOM of sqrt<(sigma^z)^2>. The app:lmg numbers
on the Redfield propagator at N = 32 (decay rates, coupling scan, growing-mode structure)
come from approx_check.py and growmode.py, which save nothing; see README.md.
"""
import os

import numpy as np

import figure_crit as F

EPS = F.EPS


def p(label, text, value):
    print(f"{label:<14} {text:<66s} {value}")


def pct(d):
    a = 100 * np.abs([x for _, x in d])
    return f"{np.median(a):.1f} ({np.max(a):.1f})"


def values(arm, ds, sub="", n=64):
    w, v = F._load(arm, EPS, ds, sub, n)
    return {round(float(x), 3): y for x, y in zip(w, v)}


print("== tab:lmg (N = 64, Delta_d = 0.3U): median (largest) |relative difference| from HEOM, %")
S = {}
for ds in (0.0, 0.5, 1.0):
    s = S[ds] = F.stats(ds, verbose=False)
    p("tab:lmg", f"Delta_s={ds:g}U: growing-mode frequencies / total",
      f"{len(s['grow'])} / {s['n_freq']}")
    p("tab:lmg", f"Delta_s={ds:g}U: HEOM frequencies; Redfield positive and not growing there",
      f"{s['n_heom']}; {len(s['redfield'])}")
    p("tab:lmg", f"Delta_s={ds:g}U: Redfield | Lindblad | NM-TWA",
      f"{pct(s['redfield'])} | {pct(s['lindblad'])} | {pct(s['twa'])}")
    p("tab:lmg", f"Delta_s={ds:g}U: Lindblad / NM-TWA computed at HEOM frequencies",
      f"{len(s['lindblad'])} / {len(s['twa'])} of {s['n_heom']}")

print("== Redfield criteria (fig:methods, fig:lmgsub, app:lmg, app:checks)")
for ds in (0.0, 0.5, 1.0):
    wm, mm = F._load("margin", EPS, ds)
    r = np.array([m[1] for m in mm])
    p("app:lmg", f"Delta_s={ds:g}U: largest rate of a growing mode; largest rate at unshaded",
      f"{np.nanmax(r):.2e}U; {np.nanmax(r[r <= 1e-3]):.2e}U")
    p("app:lmg", f"Delta_s={ds:g}U: rates in (1e-4, 1e-3]U", str(int(((r > 1e-4) & (r <= 1e-3)).sum())))
for ds in (0.0, 0.5, 1.0):
    s = S[ds]
    p("app:checks", f"Delta_s={ds:g}U: unshaded points at the 3000-period cap",
      " ".join(f"{w:g}" for w in s["capped"]) or "none")
    p("fig:methods", f"Delta_s={ds:g}U: unshaded points dropped, min eigenvalue <= -1e-3",
      " ".join(f"{w:g}({e:+.1e})" for w, e in s["dropped"]) or "none")
    p("fig:methods", f"Delta_s={ds:g}U: Redfield NaN (solver failed), all at growing frequencies",
      (" ".join(f"{w:g}" for w in s["nan_redfield"]) or "none")
      + f"  [{bool(np.isin(s['nan_redfield'], s['grow']).all())}]")
    vr = values("redfield", ds)
    neg = [(w, v[1]) for w, v in vr.items() if np.isfinite(v[1]) and -1e-3 < v[1] < 0
           and w not in set(np.round(s["grow"], 3))]
    p("tab:lmg", f"Delta_s={ds:g}U: counted positive with -1e-3 < min eigenvalue < 0",
      f"{len(neg)} (most negative {min([e for _, e in neg], default=0):+.1e})")

print("== System size (Sec. III C, app:lmg): NM-TWA vs HEOM at Delta_s = U, run 3200/U")
h32, t32 = values("heom", 1.0, "crit_T3200", 32), values("twa", 1.0, "crit_T3200", 32)
h64, t64 = values("heom", 1.0, "crit_T3200", 64), values("twa", 1.0, "crit_T3200", 64)
com = sorted(set(h32) & set(t32) & set(h64) & set(t64))
p("app:lmg", "drive frequencies computed at both N = 32 and 64", str(len(com)))
for n, h, t in ((32, h32, t32), (64, h64, t64)):
    e = 100 * np.abs([(t[w][0] - h[w][0]) / h[w][0] for w in com])
    p("app:lmg", f"N={n}: median, largest |relative difference|, %", f"{np.median(e):.1f}, {e.max():.1f}")
wmax = max(com, key=lambda w: h64[w][0])
below = [w for w in com if w < wmax]
for n, h, t in ((32, h32, t32), (64, h64, t64)):
    e = 100 * np.abs([(t[w][0] - h[w][0]) / h[w][0] for w in below])
    p("Sec. III C", f"N={n}, below the HEOM maximum (Omega < {wmax:g}U, {len(below)} freq.): median, largest %",
      f"{np.median(e):.1f}, {e.max():.1f}")
m32, m64 = values("margin", 1.0, "", 32), values("margin", 1.0)
c = sorted(set(m32) & set(m64))
g64 = [w for w in c if m64[w][1] > 1e-3]
p("app:lmg", "Redfield grows at N=64 / of those also at N=32 / at N=32 only",
  f"{len(g64)} / {sum(m32[w][1] > 1e-3 for w in g64)} / {sum(m32[w][1] > 1e-3 and m64[w][1] <= 1e-3 for w in c)}"
  f" (of {len(c)} common frequencies)")

print("== app:checks (fig:methods, N = 64, Delta_s = U)")
for w in (0.4, 1.6, 3.0, 3.8):
    a, b = values("heom", 1.0, "crit_T3200")[w][0], values("heom", 1.0, "crit_T6400")[w][0]
    x, y = values("twa", 1.0, "crit_T3200")[w][0], values("twa", 1.0, "crit_T6400")[w][0]
    p("app:checks", f"Omega={w:g}U run 3200 -> 6400: HEOM; NM-TWA; |NM-TWA - HEOM|",
      f"{a:.5f}->{b:.5f} ({100 * (b - a) / a:+.2f}%); {x:.5f}->{y:.5f}; {abs(x - a):.4f}->{abs(y - b):.4f}")
l3, l4 = values("heom", 1.0, "crit_T3200")[3.0][0], values("heom", 1.0, "crit_L4")[3.0][0]
p("app:checks", "Omega=3U HEOM depth 3 -> 4; |NM-TWA - HEOM| at depth 3",
  f"{l3:.5f} -> {l4:.5f} ({l4 - l3:+.5f}); {abs(t64[3.0][0] - l3):.4f}")
td = values("twad", 1.0, "crit_T3200")
p("app:checks", "dTWA (N spins 1/2) - Gaussian collective sampling, NM-TWA",
  ", ".join(f"{w:g}U: {td[w][0] - t64[w][0]:+.4f}" for w in sorted(td)))
p("app:checks", "HEOM fit error (4 exponentials), relative",
  ", ".join(f"{e:.1e}" for e in sorted({x for s in S.values() for x in s["heom_fit_err"]})))
p("app:checks", "NM-TWA trajectories per point", f"{int(t64[3.0][1])}")

print("== Bath (Sec. III C): one Ohmic coupling for all methods")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import run as R                                      # noqa: E402
from make_final import GAMMA, OMEGA_C                # noqa: E402
w0 = 2 * np.sqrt(1 - 0.5**2)
p("Sec. III C", "gamma: master equations / HEOM (pi J(omega_0) = GAMMA at Delta = U/2)",
  f"{GAMMA / (np.pi * w0 * np.exp(-w0 / OMEGA_C)):.6f}")
p("Sec. III C", "gamma: NM-TWA (run.structured, omega_c = 5)",
  f"{R.structured(R.base_case(axis='x'), OMEGA_C).alpha:.6f}")
os.environ.setdefault("LMG_WMAX", "150")            # as delta_scan.twa sets it
_b = R.structured(R.base_case(axis="x"), OMEGA_C).bath(R.MEM_TIME)
p("tab:settings", "NM-TWA dt, tau_mem; omega_max, nodes", f"{R.DT}, {R.MEM_TIME}; {_b.omega_max:g}, {_b.n_omega}")
