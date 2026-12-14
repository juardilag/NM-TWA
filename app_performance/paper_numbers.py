"""Every number the Performance appendix (app:cost) and the caption of fig:cost quote.

Timings are the mean and sample standard deviation over independent runs (one Slurm
job each, rep_stats.py); a run's value is the median of its repeats after one warm-up
call that compiles the run (bench.py). Data: data_rep2_v2/, data_n1e5_v2/,
data_window_v2/ for NM-TWA (ccr_v2.sbatch), data_rep2/ and data_n1e5/ for the exact
Lindblad solution.

Run: PYTHONPATH=.:.. python paper_numbers.py
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

import figure_7 as f7
import window as fw
import rep_stats as rs

HERE = os.path.dirname(os.path.abspath(__file__))
H100 = "NVIDIA H100 80GB HBM3"

# ---------------------------------------------------------------- devices at 1e5 trajectories
print("== 1e5 trajectories, N = 64, one batch (data_n1e5_v2/)")
rows = defaultdict(list)
for tag in ("n1e5", "cpu_1core_n1e5", "cpu_socket_n1e5"):
    for p in glob.glob(os.path.join(HERE, "data_n1e5_v2", "*", f"bench_device_{tag}.json")):
        with open(p) as fh:
            r = json.load(fh)
        rows[r["device"] if r["platform"] == "gpu" else tag].append(r)
t = {}
for k, runs in sorted(rows.items(), key=lambda kv: kv[1][0]["t_med"]):
    assert all(r["n_traj"] == 100_000 and r["steps"] == 2000 for r in runs)
    t[k] = rs.stat([r["t_med"] for r in runs])
    print(f"  {k:40s} t = {rs.pm(t[k])} s  n = {t[k][2]}  ({runs[0].get('cpu_model', '')[:30]})")
one = t["cpu_1core_n1e5"]
print(f"  H100 over one core: x{one[0] / t[H100][0]:.0f}")
print(f"  one process on the 20 cores of a socket: x{one[0] / t['cpu_socket_n1e5'][0]:.1f} over one core, "
      f"H100 over it x{t['cpu_socket_n1e5'][0] / t[H100][0]:.0f}")

rs.REP = os.path.join(HERE, "data_n1e5_v2")
w = []
for d in rs.jobs("cpu20p"):
    ts = [rs._json(p)["t_med"] for p in glob.glob(os.path.join(d, "bench_scale_cpu20p_strong_G20_r*.json"))]
    assert len(ts) == 20, d
    w.append(max(ts))                          # the run ends with its slowest process
p = rs.stat(w)
print(f"  20 single-core processes of 5e3 trajectories: {rs.pm(p, 1)} s (n={p[2]}), "
      f"H100 over it x{p[0] / t[H100][0]:.0f}")

# ---------------------------------------------------------------- run length
print("\n== run length, 1e5 trajectories in batches of 2.5e4 (data_n1e5_v2/h100s_*)")
key = lambda r: r["_job"]
rl = {}
for T in (20, 50, 100, 200):
    a = sorted(rs.device_runs("h100s", f"T{T}_M12", H100), key=key)
    b = sorted(rs.device_runs("h100s", f"T{T}_M{T}", H100), key=key)
    rl[T] = (a, b)
    print(f"  t_max {T:3d}: cutoff 12/kappa {rs.pm(rs.time_stat(a))} s, "
          f"whole history {rs.pm(rs.time_stat(b))} s  n={len(a)}")
for i, lab in ((0, "cutoff 12/kappa"), (1, "whole history")):
    f = [y["t_med"] / x["t_med"] for x, y in zip(rl[20][i], rl[200][i])]
    print(f"  tenfold run, {lab}: x{rs.pm(rs.stat(f), 1)}")
f = [y["t_med"] / x["t_med"] for x, y in zip(*rl[200])]
print(f"  t_max 200: whole history over cutoff x{rs.pm(rs.stat(f), 2)}")

# ---------------------------------------------------------------- fig:cost (a)
n, m, s, batched = f7.throughput()
print("\n== (a) throughput on one H100 (data_rep2_v2/)")
for ni, mi, si, bi in zip(n, m, s, batched):
    print(f"  {ni:8d} traj{' (batches of 1e5)' if bi else ''}: {mi:.2e} +- {si:.1e} steps/s")

# ---------------------------------------------------------------- fig:cost (b), as figure_7.py draws it
print("\n== (b) NM-TWA at 1e5 trajectories (data_n1e5_v2/)")
for name, exts in (("collective_gpu", ()), ("persite_gpu", f7.N1E5_EXT["persite_gpu"])):
    N, a = f7.n1e5_arrays("h100s", name)
    if name.startswith("persite"):
        ok = f7.not_slowed(a)
        print(f"  {name}: {int((~ok).sum())} of {len(a)} runs dropped (slower by x"
              f"{np.round(a[~ok, -1] / np.median(a[:, -1]), 2).tolist()})")
        a = a[ok]
    N, mean = list(N), list(a.mean(0))
    for kind, suf in exts:
        Ne, te = f7.n1e5_arrays(kind, name + suf)
        ok = f7.not_slowed(te)
        print(f"  {name}{suf}: {int((~ok).sum())} of {len(te)} runs dropped (slower by x"
              f"{np.round(te[~ok, -1] / np.median(te[:, -1]), 2).tolist()}); overlap N={int(Ne[0])} "
              f"x{te[ok, 0].mean() / mean[-1]:.3f}")
        new = Ne > max(N)
        N += Ne[new].tolist()
        mean += te[ok].mean(0)[new].tolist()
    print(f"  {name}: " + ", ".join(f"{k}: {v:.2f}" for k, v in zip(N, mean)) + " s")
    if name == "collective_gpu":
        print(f"  spread over N: max/min - 1 = {100 * (max(mean) / min(mean) - 1):.1f} %")

print("\n== (b) exact Lindblad solution: cavity states n_c = dim / (N + 1)")
nc = {}
for path in (glob.glob(os.path.join(HERE, "data_rep2", "*", "bench_exact*.npz"))
             + glob.glob(os.path.join(HERE, "data_n1e5", "exact*", "bench_exact*.npz"))):
    z = np.load(path, allow_pickle=True)
    for k, d in zip(z["N"], z["dim"]):
        nc[int(k)] = int(d) // (int(k) + 1)
print("  " + ", ".join(f"N={k}: {v}" for k, v in sorted(nc.items())))
for kind, nm in (("exactcpu", "exact_cpuN64"), ("exactgpu", "exact_gpu*"), ("exactgpu", "exact_gpuN144")):
    print(f"  {kind} {nm}: " + ", ".join(f"N={int(a)}: {b:.1f}+-{c:.1f} s" for a, b, c in zip(*f7.per_size(kind, nm))))

# ---------------------------------------------------------------- fig:cost (c)
print("\n== (c) throughput against the memory cutoff (data_window_v2/)")
for k in ("h100", "a100", "l40s"):
    mt, th, _ = fw.runs(k)
    print(f"  {k}: {len(th)} runs, {th[:, 0].mean():.3g} steps/s at {mt[0]}/kappa, "
          f"{th[:, -1].mean():.3g} at {mt[-1]}/kappa (whole history), fall x{th[:, 0].mean() / th[:, -1].mean():.1f}")
