"""Throughput against the memory cutoff tau_mem on the H100, A100 and L40S: reads the runs of
Fig. 7(c) (ccr_v2.sbatch). Used by figure_7.py and paper_numbers.py, which set DATA."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

DATA = os.path.join(HERE, "data_window")


def runs(kind):
    """(tau_mem, steps per s [runs, cutoffs], Markovian reference [runs])."""
    rows, ref, mt = [], [], None
    for p in sorted(glob.glob(os.path.join(DATA, f"{kind}_*", f"bench_window_gpu_{kind}.npz"))):
        z = np.load(p)
        m = json.loads(str(z["meta"]))
        steps = m["n_traj"] * round(m["t_max"] / m["dt"])
        if mt is None:
            mt = z["mem_time"]
        if len(z["mem_time"]) != len(mt):          # stopped early (out of memory)
            continue
        rows.append(steps / z["t_med"])
        ref.append(steps / json.loads(str(z["markov"]))["t_med"])
    return mt, np.array(rows), np.array(ref)
