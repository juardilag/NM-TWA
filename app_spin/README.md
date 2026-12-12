# app_spin: lowering operator (no longer in the paper)

The appendix "Spins one-half" (`app:spin`) was removed on 2026-12-11, so nothing in the
paper rests on this folder now. It backed one sentence of that appendix: for
an atom that emits into a Lorentzian bath through its lowering operator, the trajectories
with the ensemble part of the star-product correction (`twax.spin_identity`) follow the
exact decay as long as the atom does not reabsorb its emission.

```bash
PYTHONPATH=.:.. python lowering.py --report   # from data/lowering.npz (1 s)
PYTHONPATH=.:.. python lowering.py            # rerun, one GPU, minutes
```

`data/lowering.npz` holds <sigma^z>(t) and <sigma^x>(t) at g = 0.25, 0.5, 1 and 2 kappa,
from the excited state and from +x, for NM-TWA without (`plain`) and with (`ensemble`) the
correction (third row: standard error of <sigma^z>) and for the exact Lindblad solution of
atom and cavity (`exact`). 3.2 x 10^4 trajectories, dt as chosen by `twax.twasolve`.
