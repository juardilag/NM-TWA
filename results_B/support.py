"""Where the deviations of the superradiant a_x ratio in Fig. 4(b) come from.

Linearized runs about the corrected mean-field point (f10_*_lin) and full runs at
N = 128, 512 and 1024: ratio / tanh(omega/2T) at the peak of S and over the band.
The runs come from ccr_support.sbatch (f9_*) and ccr_support_mf.sbatch (f10_*). Their output goes
in data_support/. Only f10_ax_lin_* (7 MB), on which the statement of Sec. III B 2 rests, is shipped;
the rows whose files are missing are skipped.
"""
import numpy as np
import fdr_spectra as fs
import glob
import os
HERE = os.path.dirname(os.path.abspath(__file__))
SUP = os.path.join(HERE, "data_support")
MAIN = fs.DATA
for name, d, pat, win in [
    ("ax lin", SUP, "f10_ax_lin_s*", (.4, 1.4)), ("ax N128", SUP, "f9_ax_N128_s*", (.4, 1.4)),
    ("ax N512", MAIN, "f6_ax_s_g1.2_N512_s*", (.4, 1.4)), ("ax N1024", SUP, "f9_ax_N1024_s*", (.4, 1.4)),
    ("sx lin", SUP, "f10_sx_lin_s*", (1.2, 3.4)), ("sx N512", MAIN, "f6_sx_s_g1.2_N512_s*", (1.2, 3.4))]:
    if not glob.glob(os.path.join(d, pat + ".npz")):
        print(f"{name:9s} data not shipped, skipped")
        continue
    fs.DATA = d
    w = np.linspace(*win, 201)
    S, X, T = fs.per_seed(pat, w)
    n = len(S); m = S.mean(0); i = m.argmax(); t = np.tanh(w / (2 * T[0]))
    R = S * 0 + X / S
    q = R.mean(0) / t - 1; e = R.std(0, ddof=1) / np.sqrt(n) / t
    b = m > 0.1 * m.max()
    print(f"{name:9s} seeds {n} peak w={w[i]:.3f} ratio/tanh-1 = {100*q[i]:+.1f} +- {100*e[i]:.1f} % | "
          f"band S>0.1max w {w[b].min():.2f}-{w[b].max():.2f}: {100*q[b].min():+.1f} to {100*q[b].max():+.1f} %, "
          f"rms {100*np.sqrt((q[b]**2).mean()):.1f} %, max |dev|/SE {np.abs(q[b]/e[b]).max():.1f}, "
          f"integral X/S*tanh: {100*(X.mean(0)[b].sum()/(m*t)[b].sum()-1):+.1f} %")
    print("          ", " ".join(f"{w[k]:.2f}:{100*q[k]:+.1f}({100*e[k]:.1f})" for k in range(0, 201, 12) if b[k]))
