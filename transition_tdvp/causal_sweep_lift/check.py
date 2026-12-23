"""Offline error attribution on old preparations, never used for evolution."""

from .pilot import *
from ..predictor_drift_lift.mesh import m, act


def quality(n, v, t, h, j):
    p = m.ref.rho(n, v, t)
    u = m.ref.root(p)
    op = next(op for op in m.lift.strang(n, v, h) if op.kind == "mix" and op.j == j)
    z = m.ref.root(m.exact_op(p, op))
    from factor_tdvp.tangent_solver import matrix_to_mpo

    a = Pilot(n, y=matrix_to_mpo(u, n))
    y = a.y
    y.move_center(j)
    w = min(n - 1, 6)
    l = old.start(n, j, op.width, w)
    x = old.block(y, l, w)
    f = y.tensors[0].reshape(4, -1).T if l else y.tensors[-1].reshape(-1, 4)
    G = moment(f)
    g = np.eye(4)[[3, 2, 1, 0]]
    K = [base.embed(a, j - l, w) for a in [np.sqrt(1 - op.arg) * np.eye(4), np.sqrt(op.arg) * g]]
    pred, _ = estimate(x, w, K, 1, 1)
    unfold = lambda b: m.unfold(b, n, l, w)
    truth = unfold(z) @ adj(f)
    assert norm(rows(x, 0, w) @ f - unfold(u)) < 1e-8
    print(n, v, t, h, j, "opt", m.optimum(unfold(u), unfold(z)), "motion", norm(z - u))
    for k in (0, 1, 3, 6, 12, 25, 50):
        a, err = refine(x, w, K, pred, G, k, 0.85, 0.002, 0.38)
        gate = base.compact(rows(x, 0, w), rows(a, 0, w))
        print(
            k,
            "%.4g %.4g %.4g %.4g"
            % (norm(rows(a, 0, w) - truth), norm(act(u, n, l, w, gate) - z), err, gate.residual),
        )


if __name__ == "__main__":
    for n in (5, 7):
        for j in [0, n // 2 - 1]:
            quality(n, 4, 1.0, 0.025, j)
