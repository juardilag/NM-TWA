r"""Statistics over the independent runs of a benchmark campaign.

Every timing is the mean over independent runs (one Slurm job each), with the sample
standard deviation over those runs as its error. A run's value is the median of its
in-run repeats after one warm-up call (bench.py); the spread between nodes of one class
is larger than the spread inside a run, so the runs, not the repeats, are the sample.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.join(HERE, "data_rep2")


def stat(values):
    """(mean, sample standard deviation, n); the deviation is 0 for a single run."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)


def pm(s, digits=2):
    """'mean ± std' with the deviation to ``digits`` decimals (mean to the same)."""
    return f"{s[0]:.{digits}f} ± {s[1]:.{digits}f}"


HBM3 = "NVIDIA H100 80GB HBM3"      # the SXM H100 of the 8-GPU nodes


def job_device(d):
    """The GPU (or CPU) a job ran on, from its device runs or, failing that, its npz metadata."""
    for p in sorted(glob.glob(os.path.join(d, "bench_device_*.json"))):
        r = _json(p)
        return r["device"] if r["platform"] == "gpu" else r.get("cpu_model", "")
    for p in sorted(glob.glob(os.path.join(d, "bench_*.npz"))):
        z = np.load(p, allow_pickle=True)
        if "meta" in z:
            return json.loads(str(z["meta"])).get("device", "")
    return ""


def jobs(kind, device=None):
    out = sorted(glob.glob(os.path.join(REP, f"{kind}_*")))
    return [d for d in out if device is None or job_device(d) == device]


def _json(path):
    with open(path) as fh:
        return json.load(fh)


def device_runs(kind, tag, device=None):
    """One bench_device json per job of this kind, as a list of dicts (job dir added)."""
    out = []
    for d in jobs(kind, device):
        p = os.path.join(d, f"bench_device_{tag}.json")
        if os.path.exists(p):
            r = _json(p)
            r["_job"] = os.path.basename(d)
            out.append(r)
    return out


def time_stat(runs):
    return stat([r["t_med"] for r in runs])


def throughput_stat(runs):
    return stat([r["traj_steps_per_s"] for r in runs])


def arrays_across_jobs(kind, name, field, device=None):
    """Stack ``field`` of bench_<name>.npz over jobs; returns (N, array [jobs, N])."""
    stacks, ns = [], None
    for d in jobs(kind, device):
        p = os.path.join(d, f"bench_{name}.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            if ns is None:
                ns = z["N"]
            if len(z["N"]) == len(ns) and (z["N"] == ns).all():
                stacks.append(z[field])
    return (ns, np.array(stacks)) if stacks else (None, None)
