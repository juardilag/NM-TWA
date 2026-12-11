r"""Spin one-half coupled through its lowering operator to a Lorentzian bath, App. A 3 (app:spin).

Backs the sentence that the trajectories with the ensemble part of the star-product correction
follow the exact decay as long as the atom does not reabsorb its emission.

Model: H = omega_S S^z + omega_0 a^dag a + g (S^+ a + S^- a^dag), photon loss kappa (amplitude),
T = 0, omega_S = omega_0 = kappa. NM-TWA integrates the cavity out:
    Sigma^R(tau) = i g^2 exp[-(kappa + i omega_0) tau],  A = S^-.
Exact reference: the Lindblad equation of atom and cavity (qutip).

    PYTHONPATH=.:.. python lowering.py            # simulate (one GPU), writes data/lowering.npz
    PYTHONPATH=.:.. python lowering.py --report   # print from the saved data
"""
import argparse
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lowering.npz")
GS = (0.25, 0.5, 1.0, 2.0)                  # g / kappa
STARTS = ("z", "x")
N_TRAJ, BATCH, T_MAX, KAPPA, W = 32_000, 8_000, 20.0, 1.0, 1.0
TIMES = np.linspace(0, T_MAX, 201)


def exact(g, start, n_cut=10):
    import qutip as qt
    a = qt.tensor(qt.qeye(2), qt.destroy(n_cut))
    sm = qt.tensor(qt.sigmam(), qt.qeye(n_cut))
    sz, sx = (qt.tensor(o, qt.qeye(n_cut)) for o in (qt.sigmaz(), qt.sigmax()))
    H = W / 2 * sz + W * a.dag() * a + g * (sm.dag() * a + sm * a.dag())
    up, down = qt.basis(2, 0), qt.basis(2, 1)
    psi = up if start == "z" else (up + down).unit()
    r = qt.mesolve(H, qt.tensor(psi, qt.basis(n_cut, 0)), TIMES, [np.sqrt(2 * KAPPA) * a], e_ops=[sz, sx])
    return np.array([np.real(e) for e in r.expect])


def twa(g, start, corrected):
    import jax.numpy as jnp
    import twax as tw
    S = tw.spin("s")
    bath = tw.Bath(kernel=lambda t: 1j * g**2 * jnp.exp(-(KAPPA + 1j * W) * t),
                   noise_spectrum=lambda w: g**2 * KAPPA / ((w - W)**2 + KAPPA**2),
                   T=0.0, rwa=True, omega_max=100.0, n_omega=100_000)
    opt = {"project": tw.spin_identity("s")} if corrected else {}
    r = tw.twasolve(W * S.z, {S: tw.spin_coherent(start)}, TIMES, baths=[(S.minus, bath)], star=False,
                    n_traj=N_TRAJ, seed=0, batch_size=BATCH, e_ops={"z": 2 * S.z, "x": 2 * S.x}, **opt)
    return np.array([r.expect["z"], r.expect["x"], r.sem["z"]])


def compute():
    import jax
    assert jax.devices()[0].platform == "gpu"
    out = {"times": TIMES}
    for s in STARTS:
        for g in GS:
            out[f"{s}_g{g}_exact"] = exact(g, s)
            for tag, c in (("plain", False), ("ensemble", True)):
                out[f"{s}_g{g}_{tag}"] = twa(g, s, c)
            print(s, g, "done", flush=True)
    np.savez_compressed(OUT, **out)


def report():
    d = np.load(OUT)
    print("== app:spin: lowering operator, Lorentzian bath: max |NM-TWA - exact| over the run")
    for s in STARTS:
        for g in GS:
            e, p, c = (d[f"{s}_g{g}_{t}"] for t in ("exact", "plain", "ensemble"))
            rise = (e[0] - np.minimum.accumulate(e[0])).max()
            print(f"start +{s}, g = {g:4} kappa: <sigma^z> uncorrected {np.abs(p[0] - e[0]).max():.3f}, "
                  f"ensemble part {np.abs(c[0] - e[0]).max():.3f} (se {c[2].max():.3f}); "
                  f"<sigma^x> {np.abs(p[1] - e[1]).max():.3f}, {np.abs(c[1] - e[1]).max():.3f}; "
                  f"exact revival of <sigma^z> (reabsorption) {rise:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    if not ap.parse_args().report:
        compute()
    report()
