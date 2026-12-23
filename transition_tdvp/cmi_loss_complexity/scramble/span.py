"""Independent dense replay of the zero-loss failure and its exterior intervention."""

import numpy as np
from .physics import SEEDS, sequence, ref, br, unfold, reduced, core


def diagnose():
    # Rebuild V=0 using the physical Liouvillian rather than the dimer reference.
    a = ref.bath_layer(ref.physical(7, 0.0, 0.2), 0.5)
    flip = np.arange(128) ^ 24
    b = (1 - br.A) * a + br.A * a[np.ix_(flip, flip)]
    x, z = ref.root(a), ref.root(b)
    for seed in SEEDS:
        it = sequence("uncoupled", "change", seed)
        next(it)
        g = np.kron(np.eye(32), next(it)[0][1])
        for depth, h in enumerate((np.eye(128), g)):
            y, t = [unfold(h @ m @ h.conj().T, 7, 1, 4) for m in (x, z)]
            p, q = [reduced(h @ m @ h.conj().T, 7, range(6)) for m in (a, b)]
            gate = core.fit(p, q, 1, 4)
            basis = gate.basis

            def outside(v):
                return np.linalg.norm(v - basis @ (basis.conj().T @ v))

            e = gate.act(y[None])[0] - t
            err = np.linalg.norm(e)
            missing = outside(t - y)
            active = np.linalg.norm(basis.conj().T @ e)
            assert abs(err**2 - active**2 - missing**2) < 1e-12
            yield dict(
                seed=seed,
                d=depth,
                rank=len(gate.rotation),
                training=gate.residual,
                outside=outside(y),
                missing=missing,
                active=active,
                error=err,
            )
