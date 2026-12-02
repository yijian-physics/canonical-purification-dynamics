"""Materialize a positive Gaussian root on the paired physical-site MPO lattice.

Project its exact left Schmidt spaces at each cut, then contract adjacent
Slater determinants. No exponentially large physical tensor is constructed.
"""

import numpy as np
from scipy.linalg import qr, solve
from factor_tdvp.tangent_solver import tn
from .pump import basis_rows


def _configurations(a, b, cap):
    """Highest joint probabilities and exact-arithmetic discarded mass via pruning."""
    configs = np.empty((1, 0), dtype=bool)
    weights = np.ones(1)
    loss = 0.0
    for p, q in zip(a, b):
        m = len(weights)
        split = np.r_[q * weights, p * weights]
        take = np.argsort(-split, kind="stable")[:cap]
        take = take[split[take] > 0]
        if len(take) < len(split):
            dropped = np.ones(len(split), dtype=bool)
            dropped[take] = False
            loss += np.sum(split[dropped])
        configs = np.column_stack((configs[take % m], take >= m))
        weights = split[take]
    return configs, loss


def cut_minorities(orbitals):
    """Small Schmidt probabilities from the cross-cut block of the Slater projector.

    The singular values of C_LR are sqrt(p*(1-p)). This avoids estimating
    a very small hole probability by a nearly degenerate occupied eigenbasis.
    Particle-hole interchange of any local Schmidt mode preserves its weights.
    """
    n = orbitals.shape[1]
    probabilities = []
    for stop in range(1, n):
        size = 2 * stop
        cross = orbitals[:size] @ orbitals[size:].T
        singular = np.linalg.svd(cross, compute_uv=False)
        squared = np.minimum(singular**2, 0.25)
        probabilities.append(2 * squared / (1 + np.sqrt(1 - 4 * squared)))
    return probabilities


def cut_lower_bound(probabilities, cap):
    """Necessary rank lower bound in signed Frobenius norm, in binary64."""
    largest_tail = 0.0
    for minority in probabilities:
        weights = np.ones(1)
        tail = 0.0
        for p in minority:
            split = np.r_[p * weights, (1 - p) * weights]
            if len(split) > cap:
                split.partition(len(split) - cap)
                tail += np.sum(split[:-cap])
                split = split[-cap:]
            weights = split
        largest_tail = max(largest_tail, tail)
    return float(np.sqrt(largest_tail))


def _minors(mat, rows, cols):
    """All Slater overlaps of a fixed number; eliminate common occupied orbitals."""
    dim = rows.shape[1]
    if dim == 0:
        return np.ones((len(rows), len(cols)))
    row0 = np.asarray(sorted(set.intersection(*(set(r) for r in rows))), int)
    col0 = np.asarray(sorted(set.intersection(*(set(c) for c in cols))), int)
    core_rank = min(len(row0), len(col0))
    multiplier = 1.0
    row_sign = np.ones(len(rows))
    col_sign = np.ones(len(cols))
    if core_rank >= 3:
        # Many fully occupied Schmidt orbitals occur in every configuration.
        # Pivot a shared well-conditioned minor before batching the small remainders.
        shared = mat[np.ix_(row0, col0)]
        _, _, pc = qr(shared, mode="economic", pivoting=True, check_finite=False)
        _, tr, pr = qr(
            shared[:, pc[:core_rank]].T,
            mode="economic",
            pivoting=True,
            check_finite=False,
        )
        core_rank = int(np.count_nonzero(np.abs(np.diag(tr)) > 0.05))
        ri = np.sort(row0[pr[:core_rank]])
        ci = np.sort(col0[pc[:core_rank]])
        pivot = mat[np.ix_(ri, ci)]
        if core_rank and np.linalg.cond(pivot) < 30:
            multiplier = np.linalg.det(pivot)
            mat = mat - mat[:, ci] @ solve(pivot, mat[ri], check_finite=False)

            def remainder(sets, common):
                hit = np.isin(sets, common)
                positions = np.where(hit)[1].reshape(len(sets), len(common))
                swaps = (positions - np.arange(len(common))).sum(axis=1)
                return sets[~hit].reshape(len(sets), dim - len(common)), 1.0 - 2.0 * (
                    swaps % 2
                )

            rows, row_sign = remainder(rows, ri)
            cols, col_sign = remainder(cols, ci)
    result = np.empty((len(rows), len(cols)))
    for i, row in enumerate(rows):
        minors = mat[row[:, None], cols[:, None, :]].reshape(
            len(cols), len(row), len(row)
        )
        result[i] = np.linalg.det(minors)
    return multiplier * row_sign[:, None] * result * col_sign


def _connect(prev_modes, prev_conf, modes, conf, site):
    """One physical core including the fermionic particle-hole basis sign."""
    old_size = 2 * site
    m = np.vstack((prev_modes.T @ modes[:old_size], modes[old_size:]))
    n0, n1 = prev_conf.sum(axis=1), conf.sum(axis=1)
    core = np.zeros((len(prev_conf), 4, len(conf)))
    for p in (0, 1):
        for bra in (0, 1):
            local = [old_size + k for k, bit in enumerate((p, 1 - bra)) if bit]
            for num in np.unique(n0):
                ir = np.flatnonzero(n0 == num)
                ic = np.flatnonzero(n1 == num + len(local))
                if not len(ic):
                    continue
                rows = np.array(
                    [np.r_[np.flatnonzero(prev_conf[j]), local] for j in ir], dtype=int
                )
                cols = np.array([np.flatnonzero(conf[j]) for j in ic], dtype=int)
                sign = -1 if (p * site + bra * (num + p + bra)) % 2 else 1
                core[ir[:, None], 2 * p + bra, ic] = sign * _minors(m, rows, cols)
    return core


def schmidt_mpo(root, cap=64):
    if not isinstance(cap, (int, np.integer)) or cap < 1:
        raise ValueError("positive integer bond cap required")
    n = len(root.empty)
    a, b = root.pairs()
    u = basis_rows(n, np.arange(n))
    # Right multiplication by U.T sets det of the physical orientation to +1.
    d, e = np.empty((2 * n, n)), np.empty((2 * n, n))
    d[::2], d[1::2] = (u * b) @ u.T, (u * a) @ u.T
    e[::2], e[1::2] = (u * a) @ u.T, -(u * b) @ u.T
    out = tn.MPS(n, max_bond=cap)
    prev_modes = np.empty((0, 0))
    prev_conf = np.empty((1, 0), bool)
    tails = []
    for stop in range(1, n + 1):
        sz = 2 * stop
        if stop == n:
            modes = d
            conf = np.ones((1, n), bool)
        else:
            occ, emp = d[:sz], e[:sz]
            # Diagonalizing C_a from just its almost-unit eigenvalues loses
            # very small hole probabilities; measure both marginal spectra.
            _, modes = np.linalg.eigh(occ @ occ.T)
            prob = np.sum((modes.T @ occ) ** 2, axis=1)
            empty = np.sum((modes.T @ emp) ** 2, axis=1)
            norm = prob + empty
            conf, tail = _configurations(prob / norm, empty / norm, cap)
            tails.append(float(tail))
        out.tensors[stop - 1] = _connect(prev_modes, prev_conf, modes, conf, stop - 1)
        prev_modes, prev_conf = modes, conf
    out.center = n - 1
    return out, dict(
        stored_bond=out.bond_dimension(),
        signed_export_upper=float(np.sqrt(sum(tails))),
        cut_lower=cut_lower_bound(cut_minorities(d), cap),
        projection_cut_estimate=float(np.sqrt(max(tails, default=0.0))),
        cut_discarded_mass=tails,
        bytes=sum(z.nbytes for z in out.tensors),
        arithmetic="Schmidt theorem, binary64 evaluation",
    )
