"""Connected two-site Galerkin TDVP. Propagation uses physical MPO contractions."""

from collections import Counter
from itertools import combinations, combinations_with_replacement
from math import factorial
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, minres
from factor_tdvp.tangent_solver import tn
from cp_accuracy_refinement import hermitian_round
from ..coherent_long_time import tdvp
from ..coherent_long_time.spin import physical_basis
from ..spcg_galerkin_scaling.projected_solver import Problem
from .spin import TIMES


def shift_sum(vector, flips):
    out = {}
    for word, value in vector.items():
        for flip in flips:
            k = word ^ flip
            out[k] = out.get(k, 0.0) + value
    return out


def opening_sparse(n, h, order):
    """Truncate jump count plus twice no-jump series order in the local Kraus amplitude.

    Occupied rows of the opening factor contain at most order physical flips.
    All overlaps and the principal-root calculation use this small opening subspace.
    """
    words = [
        sum(1 << i for i in w)
        for k in range(min(order, n) + 1)
        for w in combinations(range(n), k)
    ]
    address = {word: i for i, word in enumerate(words)}
    jumps = [(1,)] + [(1 << i, 1 << (i + 1)) for i in range(n - 1)] + [(1 << (n - 1),)]
    pairs = [(1 << i) | (1 << (i + 1)) for i in range(n - 1)]
    columns = []
    for m in range(order + 1):
        for labels in combinations_with_replacement(range(n + 1), m):
            v = {0: 1.0}
            for label in labels:
                v = shift_sum(v, jumps[label])
            weight = (
                np.exp(-n * h)
                * h ** (0.5 * m)
                / np.sqrt(np.prod([factorial(v) for v in Counter(labels).values()]))
            )
            col = np.zeros(len(words))
            power = 1.0
            for k in range((order - m) // 2 + 1):
                for word, amp in v.items():
                    col[address[word]] += power * weight * amp
                v = shift_sum(v, pairs)
                power *= -h / (k + 1)
            columns.append(col)
    v = np.asarray(columns).T
    u, s, _ = np.linalg.svd(v, full_matrices=False)
    x = (u * s) @ u.T
    return words, x


def sparse_mpo(n, words, x, cap):
    """TT-SVD of a sparse paired physical coefficient table, without a 4**n vector."""
    if n > 32:
        raise ValueError("sparse interleaving supports up to 32 physical sites")
    codes = np.array(
        [sum(((w >> j) & 1) << (2 * j) for j in range(n)) for w in words],
        dtype=np.uint64,
    )
    keys = ((codes[:, None] << 1) + codes[None, :]).ravel()
    a = x.reshape(1, -1)
    cores = []
    discarded = 0.0
    for pos in reversed(range(n)):
        local = (keys >> (2 * pos)).astype(int)
        ids, suffix = np.unique(keys & ((1 << (2 * pos)) - 1), return_inverse=True)
        d = a.shape[0]
        block = np.zeros((d, 4, len(ids)))
        block[:, local, suffix] = a
        block = block.reshape(4 * d, -1)
        if pos:
            u, s, vh = np.linalg.svd(block, full_matrices=False)
            rank = min(cap, len(s))
            discarded += np.sum(s[rank:] ** 2)
            cores.append(u[:, :rank].reshape(d, 4, rank))
            keys = ids
            a = s[:rank, None] * vh[:rank]
        else:
            cores.append(block.reshape(d, 4, 1))
    out = tn.MPS(n, max_bond=cap)
    out.tensors = list(physical_basis(cores))
    return hermitian_round(out, cap, normalize=True), float(np.sqrt(discarded))


def native_open(n, h, order, cap):
    words, x = opening_sparse(n, h, order)
    out, cut = sparse_mpo(n, words, x, cap)
    return out, dict(
        opening_subspace=len(words),
        opening_trace=float(np.sum(x * x)),
        opening_tt_tail=cut,
        opening_jump_order=order,
    )


def velocity(x, cap, maxiter, shift, rtol, prior=None):
    """Shifted Hermitian Galerkin system in the two-site isometric MPS tangent."""
    raw = tdvp.generator(tdvp.multiply(x, x))
    rhs = hermitian_round(raw, max(12, 2 * cap))
    p = Problem(x, rhs, "none", 1e-12)
    # Project the untruncated Lindblad source, even though a short MPO
    # initialized the frame. The diagonal shift is recorded as solve bias.
    b = p.space.encode(raw)
    size = np.linalg.norm(b)
    scale = tdvp.scaled_length(x.n)
    offset = shift / scale
    action = lambda v: p.apply(v) + offset * v
    apply = LinearOperator((len(b), len(b)), dtype=float, matvec=action)
    v0 = p.space.encode(prior) if prior is not None else None
    iterations = [0]

    def count(_):
        iterations[0] += 1

    v, code = minres(apply, b, x0=v0, rtol=rtol, maxiter=maxiter, callback=count)
    err = float(np.linalg.norm(p.apply(v) - b))
    f = p.space.decode(v)
    f = hermitian_round(tn.add(f, x, beta=-tn.overlap(x, f).real), max(12, 2 * cap))
    return f, dict(
        iterations=iterations[0],
        projected_residual=err,
        source_norm=float(size),
        shift=offset,
        code=int(code),
        dimension=len(b),
    )


def native_evolve(
    n,
    cap,
    mesh=1.0,
    stop=8.0,
    opening=2**-10,
    order=3,
    maxiter=24,
    shift=0.005,
    rtol=0.0001,
    budget=150.0,
    rk=2,
    plateau=False,
    balancing=False,
):
    x = tdvp.initial(n)
    start = perf_counter()
    states = {0.0: x}
    rows = [dict(kind="vacuum", t=0.0, bond=1)]
    x, o = native_open(n, opening, order, cap)
    t = opening
    states[t] = x
    rows.append(dict(kind="opening", t=t, bond=x.bond_dimension(), **o))
    prior = None
    for target in sorted({stop, *(t for t in TIMES if opening < t <= stop)}):
        while t < target - 1e-14:
            if perf_counter() - start > budget:
                rows.append(dict(kind="censored", t=t, reason="wall_budget"))
                states[t] = x
                return states, rows
            h = min((np.sqrt(t) + mesh * 0.038) ** 2 - t, mesh * 0.14)
            if plateau:
                # Distance to the full stationary diagonal manifold is computed
                # from the current numerical MPO. No stationary root is inserted.
                diagonal = tdvp.apply_diagonal(
                    x, [np.array([1.0, 0.0, 0.0, 1.0]).reshape(1, 4, 1)] * n
                )
                off = tn.distance(x, diagonal)
                if off < 1e-7:
                    h = max(h, 2.0)
                elif off < 1e-4:
                    h = max(h, 0.5)
            h = min(h, target - t)
            end = t + h
            s = np.sqrt(t)
            ds = np.sqrt(end) - s
            mid = s + 0.5 * ds
            dt = mid * mid - t
            f, first = velocity(x, cap, maxiter, shift, rtol, prior)
            g = tn.add(f, tdvp.generator(x), beta=-1)
            xm = hermitian_round(
                tdvp.channel(tn.add(x, g, beta=ds * s), dt), cap, normalize=True
            )
            fm, second = velocity(xm, cap, maxiter, shift, rtol, f)
            gm = tn.add(fm, tdvp.generator(xm), beta=-1)
            if rk == 4:
                x3 = hermitian_round(
                    tn.add(tdvp.channel(x, dt), gm, beta=mid * ds), cap, normalize=True
                )
                f3, third = velocity(x3, cap, maxiter, shift, rtol, fm)
                g3 = tn.add(f3, tdvp.generator(x3), beta=-1.0)
                x4 = hermitian_round(
                    tn.add(
                        tdvp.channel(x, h), tdvp.channel(g3, h - dt), beta=2 * mid * ds
                    ),
                    cap,
                    normalize=True,
                )
                f4, fourth = velocity(x4, cap, maxiter, shift, rtol, f3)
                g4 = tn.add(f4, tdvp.generator(x4), beta=-1.0)
                # Sequential working-bond sums avoid a large direct-sum compression.
                z = tdvp.cut(
                    tdvp.channel(tn.add(x, g, beta=ds * s / 3), h), max(16, 3 * cap)
                )
                z = tdvp.cut(
                    tn.add(z, tdvp.channel(gm, h - dt), beta=2 * ds * mid / 3),
                    max(16, 3 * cap),
                )
                z = tdvp.cut(
                    tn.add(z, tdvp.channel(g3, h - dt), beta=2 * ds * mid / 3),
                    max(16, 3 * cap),
                )
                new = hermitian_round(
                    tn.add(z, g4, beta=ds * (s + ds) / 3), cap, normalize=True
                )
                extra = {"third": third, "fourth": fourth}
            elif rk == 2:
                new = hermitian_round(
                    tn.add(
                        tdvp.channel(x, h), tdvp.channel(gm, h - dt), beta=2 * mid * ds
                    ),
                    cap,
                    normalize=True,
                )
                extra = {}
            else:
                raise ValueError("RK order must be 2 or 4")
            if balancing:
                from .spin_balance import balance

                new, extra["balance"] = balance(new, cap)
            if not np.isfinite(tn.norm(new)):
                raise ArithmeticError("nonfinite spatial root")
            prior = fm
            t = end
            x = new
            rows.append(
                dict(
                    kind="tdvp",
                    t=t,
                    h=h,
                    bond=x.bond_dimension(),
                    first=first,
                    midpoint=second,
                    **extra,
                    seconds=perf_counter() - start,
                )
            )
        states[target] = x
    return states, rows
