"""Independent physical Schmidt and ambient Sylvester diagnostics at small sizes."""

import csv
import numpy as np
from .driver import HERE, ref, model
from . import tune
from ..physical import direct
from ..physical.measure import root
from ...adaptive_spatial_siip.diagnostic import paired
from ...compact_siip import ranked, adaptive
from ...compact_siip.tiles import Rails
from ...dynamical_markov.reference import rho


def rank(x):
    x = x / np.linalg.norm(x)

    def required(k):
        d = np.linalg.svd(x.reshape(4**k, -1), compute_uv=False)
        return int(np.count_nonzero(np.cumsum(d[::-1] ** 2) >= 0.01**2))

    return max(required(k) for k in range(1, x.ndim))


def derivative(a, v):
    n = len(a).bit_length() - 1
    H, x = direct.generator(n, v)
    return -1j * ((H @ a) - (H @ a.T).T) + 0.15 * sum(a[m[:, None], m] - a for m in x)


def exact(a, v):
    y = root(a)
    d = derivative(a, v)
    s, q = np.linalg.eigh(y)
    b = q.conj().T @ d @ q
    den = s[:, None] + s
    vel = q @ np.divide(b, den, out=np.zeros_like(b), where=den > 1e-10) @ q.conj().T
    return y, vel, np.linalg.norm(y @ vel + vel @ y - d) / np.linalg.norm(d)


def one(n, v, t, screened):
    a = rho(n, v, 0.0)
    if screened:
        for op in direct.initialize(n, True):
            a = direct.apply(a, op)
        for u, h, _ in direct.grid([k for k in direct.TIMES if k <= t], 0.025):
            a = direct.segment(a, v, h)
            for op in direct.schedule(n, v, h, True)[-2 * n :]:
                a = direct.apply(a, op)
    else:
        a = rho(n, v, t)
    z, d, res = exact(a, v)
    # First actual bath at this checkpoint, including half-mix and after-critical p.
    idx = np.arange(len(a)) ^ (5 << (n - 3))
    p = -np.expm1(-t)
    b = root((1 - p) * a + p * a[idx[:, None], idx])
    record = dict(
        n=n,
        v=v,
        t=t,
        screen=screened,
        root_rank=rank(paired(z, n)),
        velocity_rank=rank(paired(d, n)),
        update_rank=rank(paired(b - z, n)),
        relative_ambient=res,
        velocity_norm=np.linalg.norm(d),
        update_norm=np.linalg.norm(b - z),
    )
    if screened:
        # Quantify the difference between an internal projected residual and
        # the ambient residual on a controlled approximate incoming train.
        from factor_tdvp.tangent_solver import matrix_to_mpo

        u, _ = adaptive.round_root(matrix_to_mpo(z, n), 80, relative_tol=tune.policy().tol)
        y = ref.matrix(u.tensors)
        sol = ranked.Runner(tune.policy(), None)
        sol.tiles = True
        sol.source = Rails(list(model.generator(n, *model.terms(n, v))))
        q = sol.force(u)
        velocity = ref.matrix(q.tensors)
        source = derivative(y @ y, v)
        defect = np.linalg.norm(y @ velocity + velocity @ y - source) / np.linalg.norm(source)
        entry = sol.info["details"][-1]
        record.update(
            working=u.bond_dimension(),
            work_velocity=q.bond_dimension(),
            projected=entry["rel"],
            ambient=defect,
            iteration=entry["iterations"],
            root_error=np.linalg.norm(y - z),
            relative_trajectory_velocity=np.linalg.norm(velocity - d) / np.linalg.norm(d),
        )
    return record


if __name__ == "__main__":
    records = []
    for v in [0.5, 1.4]:
        for t in [0.2, 0.5, 1.2, 2.0]:
            for case in [True, False]:
                records.append(one(7, v, t, case))
                print(records[-1], flush=True)
    with (HERE / "diagnostic.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)
