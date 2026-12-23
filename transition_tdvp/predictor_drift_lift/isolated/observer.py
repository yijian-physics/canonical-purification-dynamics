"""Offline comparison in one common exterior frame for seven-site 6/6 gates."""

from time import perf_counter as now
import numpy as np
from ...adaptive_support_bond_lift.solver import (
    Adaptive,
    propose as published,
    adj,
    old,
    norm,
    rows,
    base,
)
from .baseline import old as refcode


def cosine(a, b):
    size = norm(a) * norm(b)
    return float(np.vdot(a, b).real / size) if size > 1e-25 else None


def compare(ref, y, j, ops, revised):
    """Hold the exterior bases fixed across target constructions.

    Each target is expanded onto the full spectator index, retaining the exact
    component missing from the numerical spectator. Do not normalize predictions.
    The polar using exact target columns is an observer-only lower bound check.
    """
    tic = now()
    assert ref.n == len(y) == 7 and j == 2
    l, w = 0, 6
    assert old.start(len(y), j, 2, w) == l
    ctl = Adaptive(len(y), y=y)
    ctl.y.move_center(j)
    F = np.eye(4)[::-1] if ops is None else np.kron(ops[j], ops[j + 1])
    q = refcode.Q
    K = [np.sqrt(1 - q) * np.eye(4), np.sqrt(q) * F]
    V = ctl.y.tensors[-1][:, :, 0]
    X, Y, Z = ref.rows(l, w)
    A = rows(old.block(ctl.y, l, w), 0, w)
    assert norm(A @ V - Y) < 1e-9
    assert norm(V @ adj(V) - np.eye(len(V))) < 1e-9
    want = Z @ adj(V)
    oracle = base.compact(A, want)
    known = oracle.act(A[None])[0] @ V
    complement = norm(Z - want @ V)
    data = dict(
        shape=list(V.shape),
        response=conditioning(old.block(ctl.y, l, w), w, [base.embed(g, j - l, w) for g in K]),
        gauge=norm(A @ V - Y),
        exterior=complement,
        isometry=norm(V @ adj(V) - np.eye(len(V))),
        best=norm(known - Z),
        optimal_residual=oracle.residual,
        optimal_exact=norm(oracle.act(X[None])[0] - Z),
        optimal_defect=old.defect(oracle),
    )
    for name, fit in [("adaptive", published), ("joint", revised)]:
        start = now()
        incoming, g, predicted, logs = fit(ctl.y, j, 2, K, l, w, l, w)
        fit_s = now() - start
        assert norm(rows(incoming, 0, w) - A) < 1e-10
        T = rows(predicted, 0, w)
        expanded = T @ V
        out = g.act(A[None])[0] @ V
        exact = g.act(X[None])[0]
        Q = g.basis
        outside = Z - Q @ (adj(Q) @ Z)
        inside = adj(Q) @ (exact - Z)
        missed = (Z - X) - Q @ (adj(Q) @ (Z - X))
        err = exact - Z
        # The sign of the interferent matters. Out minus Z equals the
        # fit residual plus the error of the predicted target.
        cross = 2 * np.vdot(out - expanded, expanded - Z).real
        data[name] = dict(
            training=norm(out - expanded),
            outside=norm(outside),
            missed=norm(missed),
            inside=norm(inside),
            target=norm(expanded - Z),
            projected=norm(T - want),
            pre=norm(err),
            numerical=norm(out - Z),
            excess=norm(err) - ref.windows["6"]["d"],
            cross=cross,
            predicted_motion=norm(expanded - Y),
            cosine=cosine(expanded - Y, Z - X),
            action_cosine=cosine(exact - X, Z - X),
            outside_input=norm(X - Q @ (adj(Q) @ X)),
            span=Q.shape[1],
            rank=len(g.rotation),
            training_log=g.residual,
            defect=old.defect(g),
            norm=norm(T),
            fit_s=fit_s,
        )
    data["seconds"] = now() - tic
    return data


def conditioning(block, w, ops):
    """Response-only perturbations in the same eigenbasis.

    Compare the supported solution to a perturbed denominator and to a
    tenfold support-tolerance change. Neither candidate becomes a gate.
    """
    from ...context_corrected_lift.predict import matrices, frame

    b = matrices(block, w)
    a = (b @ adj(b)).sum(0)
    c = sum(g @ a @ adj(g) for g in ops)
    s, u = np.linalg.eigh((c + adj(c)) * 0.5)
    h = frame(a)
    rhs = sum(g @ (h @ b + b @ h) @ adj(g) for g in ops)
    v = adj(u) @ rhs @ u

    def supported(rt, ridge):
        z = np.sqrt(np.where(s > rt * s[-1], s, 0.0))
        den = z[:, None] + z
        return np.divide(v, np.where(den > 0, den + ridge * z[-1], np.inf)), den

    raw, d = supported(2e-14, 0.0)
    eta, _ = supported(2e-14, 1e-8)
    strict, _ = supported(2e-13, 0.0)
    return dict(
        relative_ridge=1e-8,
        regularized_shift=norm(raw - eta),
        threshold_shift=norm(raw - strict),
        near_null=norm(raw * (d < d.max() * 5e-6)),
        null_rhs=norm(v * (d == 0)),
        condition=np.sqrt(s[-1] / s[s > s[-1] * 2e-14][0]),
        sylvester_condition=d.max() / d[d > 0].min(),
        support=int((s > s[-1] * 2e-14).sum()),
        strict_support=int((s > s[-1] * 2e-13).sum()),
    )
