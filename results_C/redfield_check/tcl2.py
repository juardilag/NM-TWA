"""Second, independent Redfield for the driven LMG, with HEOM and NM-TWA for the same bath J(w).

Time-dependent Redfield (TCL2) in the lab frame, no Floquet states and no C(w):
    drho/dt = -i[H,rho] - [A, L rho - rho L^dag],  L(t) = int_0^t ds C(s) U(t,t-s) A U(t,t-s)^dag.
With C(s) = sum_k c_k exp(-nu_k s), L = sum_k L_k and dL_k/dt = -i[H,L_k] - nu_k L_k + c_k A.
At long times this is the Floquet Redfield equation of ../redfield.py.
H = -(2/N) Sz^2 - 2[DS + D cos(W t)] Sx, A = Sx/sqrt(N), start = coherent state along (1/2,0,sqrt3/2).
"""
import os, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
assert jax.default_backend() == "gpu" or os.environ.get("JAX_PLATFORMS") == "cpu"   # CPU only for the laptop timing
from twax import heom as H

def spin(N):
    j = N/2; m = j - np.arange(N+1)
    Sp = np.diag(np.sqrt(j*(j+1) - m[1:]*(m[1:]+1)), 1)
    Sx = (Sp+Sp.T)/2; Sy = (Sp-Sp.T)/2j
    e, V = np.linalg.eigh(Sx*.5 + np.diag(m)*np.sqrt(3)/2)
    psi = V[:, -1]                                # largest projection on (1/2,0,sqrt3/2)
    return Sx, np.diag(m), np.outer(psi, psi.conj())

def bath_corr(J, T, t, wmax=400., n=400_001):
    """C(t) on a grid, log + linear nodes so that a sub-Ohmic J*coth is resolved at w -> 0."""
    w = np.unique(np.concatenate([np.geomspace(1e-10, 1e-2, 4000), np.linspace(1e-2, wmax, n)]))
    q = np.zeros_like(w); d = np.diff(w); q[1:] += d/2; q[:-1] += d/2
    f = J(w)*q; c = f/np.tanh(w/(2*T)); out = []
    for s in np.array_split(t, max(1, len(t)//8)):
        ph = np.outer(s, w); out.append(np.cos(ph)@c - 1j*(np.sin(ph)@f))
    return np.concatenate(out)

def fit(J, T, K, tmax=12., dt=.02):
    t = np.arange(0, tmax, dt)
    return H.fit_exponentials(bath_corr(J, T, t), dt, K)

def times(W, TM, dt=.01):
    Td = 2*np.pi/W; nper = int(np.ceil(TM/Td)); n = int(round(nper*Td/dt)); d = nper*Td/n
    snap = max(1, int(min(.25, Td/40)/d)); return n - n % snap, d, snap, nper*Td, max(1, nper//5)*Td

def late(rec, d, snap, tend, tl):
    t = np.arange(len(rec))*snap*d; return float(np.sqrt(max(np.mean(rec[t > tend-tl]), 0)))

def tcl2(N, W, c, nu, TM, DS=1., D=.3, dt=.01, full=False):
    Sx, Sz, rho = spin(N); A = jnp.asarray(Sx/np.sqrt(N), complex); X = jnp.asarray(Sx, complex)
    H0 = jnp.asarray(-(2/N)*Sz@Sz, complex); O = jnp.asarray((2*Sz/N)@(2*Sz/N))
    n, d, snap, tend, tl = times(W, TM, dt); c, nu = jnp.asarray(c), jnp.asarray(nu)
    def rhs(t, y):
        h = H0 - 2*(DS + D*jnp.cos(W*t))*X; r, L = y[0], y[1:]
        Lt = L.sum(0); K = Lt@r - r@Lt.conj().T
        dr = -1j*(h@r - r@h) - (A@K - K@A)
        return jnp.concatenate([dr[None], -1j*(h@L - L@h) - nu[:, None, None]*L + c[:, None, None]*A])
    def step(y, i):
        t = i*d; k1 = rhs(t, y); k2 = rhs(t+d/2, y+d/2*k1); k3 = rhs(t+d/2, y+d/2*k2); k4 = rhs(t+d, y+d*k3)
        return y + d/6*(k1+2*k2+2*k3+k4), None
    def block(y, b):
        y, _ = jax.lax.scan(step, y, b*snap + jnp.arange(snap)); return y, jnp.trace(O@y[0]).real
    y0 = jnp.concatenate([jnp.asarray(rho, complex)[None], jnp.zeros((len(c), N+1, N+1), complex)])
    y, rec = jax.jit(lambda y: jax.lax.scan(block, y, jnp.arange(n//snap)))(y0)
    rec = np.r_[float(np.trace(np.asarray(O)@rho).real), np.asarray(rec)]; r = np.asarray(y[0])
    out = late(rec, d, snap, tend, tl), np.linalg.eigvalsh((r+r.conj().T)/2)[0], abs(np.trace(r)-1)
    return out + (rec,) if full else out

def heom(N, W, c, nu, TM, L, DS=1., D=.3, dt=.01, full=False, dtype=jnp.complex128):
    Sx, Sz, rho = spin(N); n, d, snap, tend, tl = times(W, TM, dt); c, ct, nu = H.hierarchy_terms(c, nu)
    f = H.make_solver(A=Sx/np.sqrt(N), sp=Sx, H0=-(2/N)*Sz@Sz, K=len(nu), L=L, dt=d, nsteps=n, snap=snap,
                      obs=(2*Sz/N)@(2*Sz/N), dtype=dtype)
    th = .5*d*np.arange(2*n+1)
    rec = np.asarray(f(np.array([2*(DS + D*np.cos(W*th))]), c[None], ct[None], nu[None], rho)).real[0]
    v = late(rec, d, snap, tend, tl); return (v, rec) if full else v
