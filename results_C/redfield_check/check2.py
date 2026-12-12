"""TCL2 (lab frame) against ../redfield.py, same N, start, run length and window."""
from tcl2 import *
sys.path.insert(0, ".."); import redfield as R
N, TM = int(sys.argv[1]), float(sys.argv[2]); R.T_RUN = TM
G = R.GAMMA/(np.pi*np.sqrt(3)*np.exp(-np.sqrt(3)/5.)); c, nu, err = fit(lambda w: G*w*np.exp(-w/5.), .4, 8)
print("gamma %.5f fit %.0e" % (G, err), flush=True)
for W in map(float, sys.argv[3:]):
    t0 = time.time(); v, me, tr = tcl2(N, W, c, nu, TM); t1 = time.time(); p, pe, run, rate = R.redfield(N, W)
    print(f"N={N} W={W}: TCL2 {v:.5f} mineig {me:+.1e} | redfield.py run {run:.5f} ({100*(v/run-1):+.2f}%) periodic {p:.5f} mineig {pe:+.1e} | {t1-t0:.0f}/{time.time()-t1:.0f}s", flush=True)
