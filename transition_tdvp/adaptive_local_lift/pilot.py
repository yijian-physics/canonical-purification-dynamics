from ..dynamical_markov import lift as l, reference as ref
from ..dynamical_markov.spatial_reference import chain_distance
from ..scaling_adaptive_siip import prefix
from factor_tdvp.tangent_solver import matrix
import numpy as np, time


def compare(n, V, w, r, cap, new=None, end=0.2, dt=0.05):
    run = l.Lift(n, w, r, cap) if new is None else new
    elapsed = 0.0
    for t, h, mark in l.grid([v for v in (0.001, 0.01, 0.2) if v <= end], dt):
        for phase in [0, 1] if mark else [0]:
            t0 = time.perf_counter()
            state = run if not phase else run.duplicate()
            for op in l.reconstruct(n, t) if phase else l.strang(n, V, h):
                state.step(op)
            elapsed += time.perf_counter() - t0
            if mark:
                v = (
                    np.linalg.norm(matrix(state.y) - ref.root(ref.rho(n, V, t, bool(phase))))
                    if n <= 9
                    else chain_distance(state.y.tensors, prefix.reference(n, t, (n // 2) * phase))
                )
                print(
                    n,
                    w,
                    r,
                    cap,
                    t,
                    phase,
                    round(v, 7),
                    round(elapsed, 4),
                    state.y.bond_dimension(),
                    state.bill()["max_width"],
                    state.bill()["max_fit"],
                    flush=True,
                )


if __name__ == "__main__":
    for n in (7, 9, 17):
        for w, r in [(3, 4), (3, 5), (4, 5), (4, 6), (5, 6), (5, 7), (6, 7), (6, 8)]:
            if r < n:
                compare(n, 0.5, w, r, 8 if n > 9 else 16, end=0.01 if n > 9 else 0.2)
