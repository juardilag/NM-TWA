"""Numbers behind App. B (app:cavity) and the Fig. 6 caption (fig:persp), from data/ and star_scan_identity.json
(the coupling scan).

Run: PYTHONPATH=.:.. python paper_numbers.py
"""
import json
import os

import numpy as np

from figure_6 import CELLS, GS, N_TRAJ, DT, PANEL, load, name

HERE = os.path.dirname(os.path.abspath(__file__))


def maxdev(cell, g):
    tw, ref = load(f"twax_{name(cell, g)}"), load(f"exact_star_g{g:.1f}")
    assert np.allclose(tw[0], ref[0])
    return np.max(np.abs(tw[1] - ref[1]))


print("== Fig. 6 data (1.2e5 traj), max |dev| of <sigma^x> over the whole run ==")
dev = {}
for g in GS:
    for c in CELLS:
        dev[g, c["label"]] = d = maxdev(c, g)
        sem = load(f"twax_{name(c, g)}")[2].max()
        print(f"  g={g} {c['label']:30s} max {d:.4f}  (max sem {sem:.4f})")
kept, out, corr, cidt = (c["label"] for c in CELLS)
for g in GS:
    print(f"[app:cavity] deviation falls with the correction, g={g}: propagated/corrected = "
          f"{dev[g, kept] / dev[g, corr]:.2f}, integrated out/corrected = {dev[g, out] / dev[g, corr]:.2f}, "
          f"corrected/(corrected + identity) = {dev[g, corr] / dev[g, cidt]:.2f}")
for g in GS:
    a, b = load(f"twax_{name(CELLS[0], g)}"), load(f"twax_{name(CELLS[1], g)}")
    with np.errstate(invalid="ignore"):
        z = np.max((np.abs(a[1] - b[1]) / np.hypot(a[2], b[2]))[1:])  # t=0 has sem 0
    print(f"[app:cavity] propagated vs integrated out, max |diff|/combined sem (g={g}): {z:.2f} "
          "(about 3 expected for the max of 300 points)")
    print(f"[app:cavity] propagated vs integrated out (g={g}): "
          f"max|diff| {np.max(np.abs(load(f'twax_{name(CELLS[0], g)}')[1] - load(f'twax_{name(CELLS[1], g)}')[1])):.4f}")

scan = json.load(open(os.path.join(HERE, "star_scan_identity.json")))
rows = scan["engines"]
print(f"\n== g scan, star_scan_identity.json ({scan['traj']:.0e} traj) ==")
print("   g  g/gc   prop.  int.out  corr   prop/corr  corr/int.out  identity  corr+identity")
for r in rows:
    print(f"  {r['g']:.1f} {r['g_over_gc']:.2f}  {r['explicit'][0]:.4f} "
          f"{r['plain'][0]:.4f}  {r['star'][0]:.4f}  {r['explicit'][0] / r['star'][0]:6.2f}"
          f"  {r['star'][0] / r['plain'][0]:.2f}        {r['identity'][0]:.4f}  {r['star_identity'][0]:.4f}")
r18 = next(r for r in rows if r["g"] == 1.8)
print(f"[app:cavity] scan at g=1.8: propagated {r18['explicit'][0]:.2f}, integrated out {r18['plain'][0]:.2f}, "
      f"corrected {r18['star'][0]:.2f}")
red = [r["explicit"][0] / r["star"][0] for r in rows]
peak = int(np.argmax(red))
below = [r["g_over_gc"] for r in rows if r["star"][0] < 0.02]
print(f"[app:cavity] corrected deviation below 0.02 at g/gc = {np.round(below, 2)} "
      f"(text: grows beyond about w0)")
print(f"[app:cavity] reduction propagated/corrected peaks at g/gc={rows[peak]['g_over_gc']:.2f}")
q = [r["star"][0] / r["plain"][0] for r in rows]
k = next(i for i, v in enumerate(q) if v > 1)
x0, x1 = rows[k - 1]["g_over_gc"], rows[k]["g_over_gc"]
cross = x0 + (1 - q[k - 1]) / (q[k] - q[k - 1]) * (x1 - x0)
print(f"[app:cavity] correction increases the deviation (corrected > integrated out) between g/gc={x0:.2f} and "
      f"{x1:.2f}, linear crossing {cross:.2f}, g = {cross * rows[k]['g'] / x1:.2f} w0 (text: above about 2.3 w0)")

si = [r["star_identity"][0] for r in rows]
print(f"[app:cavity] corrected + identity below 0.02 at g/gc = {np.round([r['g_over_gc'] for r in rows if r['star_identity'][0] < 0.02], 2)}")
print(f"[app:cavity] corrected + identity / integrated out, max over g = {max(a / r['plain'][0] for a, r in zip(si, rows)):.2f} "
      "(text: at most about a third up to 3 w0)")
print(f"[app:cavity] corrected / (corrected + identity), rms: " + " ".join(f"{r['g']:.1f}:{r['star'][1] / r['star_identity'][1]:.1f}" for r in rows))
print(f"[app:cavity] identity alone below corrected + identity at g/gc = "
      f"{np.round([r['g_over_gc'] for r in rows if r['identity'][0] < r['star_identity'][0]], 2)}")
print(f"[app:cavity] run time per scan run: " + str({k: round(v, 1) for k, v in rows[-1]['seconds'].items()}))

from rabi import Rabi  # noqa: E402
print(f"\n[app:cavity, fig:persp] g_c = {Rabi(N=1, w=1.0, Delta=PANEL['Delta'], g=1.0, kappa=1.0).g_crit:.2f} "
      f"(text 0.89); traj {N_TRAJ:.1e}; dt {DT}; ncut candidates {PANEL['ncut']}")


# Fig. 6(b) is drawn from data/star_general/star_scan_general_k1.0_w0.4.json (figure_6.py);
# the other star_general files are the (kappa, omega_z) scan behind the last sentence of App. B.
import glob
print("\n== Fig. 6(b) and the (kappa, omega_z) scan, data/star_general/ ==")
def _cross(g, d):
    """First coupling where d = (deviation) - (deviation without correction) turns positive, linear interpolation."""
    for k in range(1, len(g)):
        if d[k - 1] <= 0 < d[k]:
            return g[k - 1] + (g[k] - g[k - 1]) * (-d[k - 1]) / (d[k] - d[k - 1])
    return None
for f in sorted(glob.glob(os.path.join(HERE, "data", "star_general", "star_scan_general_*.json"))):
    rows = json.load(open(f))["engines"]
    g = np.array([r["g"] for r in rows]); gc = g[0] / rows[0]["g_over_gc"]
    P, S, B = (np.array([r[k][0] for r in rows]) for k in ("plain", "star", "star_identity"))
    tag = os.path.basename(f)[18:-5]
    cs, cb = _cross(g, S - P), _cross(g, B - P)
    print(f"[app:cavity] {tag}: g_c = {gc:.3f}; trajectory part alone above uncorrected from "
          f"{cs / gc:.2f} g_c; both parts above uncorrected "
          + (f"from {cb / gc:.2f} g_c" if cb else f"nowhere up to {g.max() / gc:.2f} g_c (at g=0.2 all three are within noise)"))
    if tag == "k1.0_w0.4":
        print("   g     uncorrected  trajectory part  both parts")
        for a, x, y, z in zip(g, P, S, B):
            print(f"  {a:4.1f}   {x:.4f}       {y:.4f}           {z:.4f}")

# --- Fig. 6(b) and App. B: converged scan (dt 0.01 for g <= 2.8, dt 0.0025 above) ------------
rows = json.load(open(os.path.join(HERE, "data", "star_general", "star_scan_converged_k1.0_w0.4.json")))["engines"]
g = np.array([r["g"] for r in rows]); gc = g[0] / rows[0]["g_over_gc"]
P, B = (np.array([r[k][0] for r in rows]) for k in ("plain", "star_identity"))
cb = _cross(g, B - P)
print(f"[app:cavity, fig:persp] converged: both parts below uncorrected at all g <= 2.8 (drawn): "
      f"{bool(np.all(B[g <= 2.8] < P[g <= 2.8]))}; first above at g = {cb:.2f} omega_0 = {cb / gc:.2f} g_c")
print("   g     uncorrected  both parts   (converged)")
for a, x, z in zip(g, P, B):
    print(f"  {a:4.1f}   {x:.4f}       {z:.4f}")
