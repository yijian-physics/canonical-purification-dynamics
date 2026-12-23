"""Six-site matched prediction evaluated offline on the actual occupied columns."""

import numpy as np
from ...adaptive_support_bond_lift import solver as published
from .baseline import obs, old

norm = np.linalg.norm


def exterior(y, l, w):
    left = right = np.ones((1, 1))
    for a in y.tensors[:l]:
        left = (left @ a.reshape(len(a), -1)).reshape(-1, a.shape[-1])
    for a in y.tensors[l + w :][::-1]:
        right = (a.reshape(-1, a.shape[-1]) @ right).reshape(len(a), -1)
    Q = np.kron(left.T, right)
    assert norm(Q @ Q.conj().T - np.eye(len(Q))) < 1e-10
    return Q


def matched(frame):
    from .. import solver as candidate

    start = old.tick()
    n, j = len(frame.raw), frame.j
    assert n in (7, 9)
    c = published.Adaptive(n, y=frame.raw)
    c.y.move_center(j)
    w, l = 6, j - 2
    Q = exterior(c.y, l, w)
    X, Z = obs.exact_pair(frame, w)
    K = [np.sqrt(1 - old.br.A) * np.eye(4), np.sqrt(old.br.A) * np.eye(4)[::-1]]
    # The Q basis is orthonormal. A reference component outside it remains
    # in the norm. A true target fit is performed only in this observer.
    Zproj = Z @ Q.conj().T
    incoming = published.rows(published.old.block(c.y, l, w), 0, w)
    # No production rank threshold or polar regularizer in this oracle.
    A, B = np.hsplit(np.linalg.qr(np.hstack((incoming, Zproj)), mode="r"), 2)
    u, _, v = np.linalg.svd(B @ A.conj().T, full_matrices=False)
    oracle = u @ v
    reference = np.hypot(norm(oracle @ A - B), norm(Z - Zproj @ Q))
    geo = frame.geometry(w)
    assert abs(geo["optimum"] - reference) < 2e-7
    detail = dict(
        w=w,
        r=w,
        left=l,
        geometry=geo,
        projection=norm(Z - Zproj @ Q),
        oracle=reference,
        defect=norm(oracle.conj().T @ oracle - np.eye(len(oracle))),
        input_error=norm(incoming @ Q - X),
        exterior_cols=len(Q),
    )
    for name, proposal in [("adaptive", published.propose), ("joint", candidate.propose)]:
        x, g, t, q = proposal(c.y, j, 2, K, l, w, l, w)
        pred = published.rows(t, 0, w)
        train = norm(g.act(incoming[None])[0] - pred)
        delta = pred @ Q - Z
        pre = g.act(X[None])[0] - Z
        basis = g.basis
        out = Z - basis @ (basis.conj().T @ Z)
        out_action = pre - basis @ (basis.conj().T @ pre)
        assert norm(published.rows(x, 0, w) - incoming) < 1e-10
        # The same local tier rule at the first physical step.
        allowance = min(0.0005, max(c.p.cut, 0.1 * (0.01 - g.residual)))
        cores, cuts, size = published.split(g.act(x), w, c.p.cap, c.p.cut, allowance)
        approx = cores[0]
        for t0 in cores[1:]:
            approx = approx.reshape(-1, len(t0)) @ t0.reshape(len(t0), -1)
        result = published.rows(approx.reshape(x.shape), 0, w)
        detail[name] = dict(
            training=train,
            target_error=norm(delta),
            outside=norm(out),
            outside_action=norm(out_action),
            inside_action=norm(basis.conj().T @ pre),
            numerical_pre=norm(g.act(incoming[None])[0] @ Q - Z),
            true_pre=norm(pre),
            excess=norm(pre) - geo["optimum"],
            post=norm(result @ Q - Z),
            cut_displacement=norm(result - g.act(incoming[None])[0]),
            discarded=sum(c["discard"] ** 2 for c in cuts),
            retained_norm=size,
            split=max(c["rank"] for c in cuts),
            rank=len(g.rotation),
            defect=published.old.defect(g),
            queries=q,
        )
    detail.update(observer_s=old.tick() - start, rss=old.rss())
    return detail


def unembed(cores, iso):
    edge = cores[8]
    for c in cores[9:]:
        edge = edge.reshape(-1, len(c)) @ c.reshape(len(c), -1)
    mat = np.stack([obs.tn.to_matrix(v, 4) for v in edge.reshape(len(cores[8]), -1)])
    small = iso.conj().T @ mat @ iso
    return list(cores[:8]) + [small.reshape(-1, 4, 1)], norm(mat - iso @ small @ iso.conj().T)


def check_conversion(frame, o):
    if frame.n != 9:
        return None
    raw = frame.raw
    goal = o.goal
    values = {}
    for name, y, z in [("input", raw, frame.x[0]), ("goal", goal, frame.z)]:
        remain = 0.0
        if len(y) == 12:
            y, remain = unembed(y, frame.q)
        dist = norm(obs.matrix(obs.tt(y)) - z)
        assert dist + remain < 1e-10, (dist, remain)
        values[name] = dict(error=dist, tail=remain)
    return values
