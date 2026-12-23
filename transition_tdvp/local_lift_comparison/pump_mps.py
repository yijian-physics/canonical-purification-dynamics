"""Replay pump angles on a capped MPS in interleaved fermionic mode order.

Each four-state site stores the occupations of (particle, reference hole).
This backend uses no Slater frame. Only the angle schedule is shared with
pump_gaussian. Use ordinary() before comparing to a canonical matrix root.
"""

import numpy as np
from factor_tdvp.tangent_solver import tn
from .pump_gaussian import layers


def vacuum(n, cap):
    """Each site is empty on the physical copy and occupied on the hole copy."""
    if not all(isinstance(x, (int, np.integer)) for x in (n, cap)) or n < 2 or cap < 1:
        raise ValueError("expected at least two sites and a positive integer bond cap")
    state = tn.MPS(n, max_bond=cap)
    local = np.array([0.0, 1.0, 0.0, 0.0]).reshape(1, 4, 1)
    state.tensors = [local.copy() for _ in range(n)]
    return state


def ordinary(state):
    """Exact bond-two phase conversion, with no SVD truncation.

    For ordinary bits (a,b) use occupations (a,1-b). Relative to replacing
    hole rows in the reference determinant, interleaved row order introduces
    the sign (-1)^sum_j[(a_j+b_j) number_of_earlier_holes]. The virtual
    parity bit counts those holes. The final parity is summed freely.
    """
    out = tn.MPS(state.n, max_bond=2 * state.max_bond)
    for j, core in enumerate(state.tensors):
        left, _, right = core.shape
        site = np.zeros((2, left, 4, 2, right), dtype=core.dtype)
        for a in (0, 1):
            for b in (0, 1):
                block = core[:, 2 * a + 1 - b]
                site[0, :, 2 * a + b, 1 - b] = block
                site[1, :, 2 * a + b, b] = (-1) ** (a + b) * block
        if j == 0:
            site = site[:1]
        if j == state.n - 1:
            site = site.sum(axis=3, keepdims=True)
        out.tensors[j] = site.reshape(-1, 4, site.shape[3] * right)
    out.center = state.n - 1
    out.move_center(0)
    return out


def _right_step(block):
    """Factor a site followed by the travelling mode. Keep its full QR rank."""
    a, local, _, b = block.shape
    q, r = np.linalg.qr(block.reshape(a * local, 2 * b))
    return q.reshape(a, local, -1), r.reshape(-1, 2, b)


def _left_step(block, cap):
    """Restore one spatial cut as the travelling mode moves to the left."""
    a, _, _, b = block.shape
    flat = block.reshape(2 * a, 4 * b)
    try:
        u, s, vh = np.linalg.svd(flat, full_matrices=False)
    except np.linalg.LinAlgError:
        from scipy.linalg import svd

        u, s, vh = svd(flat, full_matrices=False, lapack_driver="gesvd")
    k = max(1, min(cap, np.count_nonzero(s > 1e-13 * s[0])))
    loss = float(s[k:] @ s[k:])
    return (u[:, :k] * s[:k]).reshape(a, 2, k), vh[:k].reshape(k, 4, b), loss


def _turn(state, start, d, c, s):
    """Carry the left mode to its partner via fermionic swaps and back.

    The forward factors are exact isometries. On returning, the cut to the
    right of each restored site is already in its original spatial order,
    so each truncated SVD applies to a physical cut, never a reordered cut.
    """
    cores = state.tensors
    stop = start + abs(d)
    state.move_center(start)
    head = cores[start]
    first = head.reshape(head.shape[0], 2, 2, -1)
    if d > 0:  # Send P_start past its own H_start.
        first = first.swapaxes(1, 2)
        first[:, 1, 1] *= -1
    local, moving = _right_step(first)
    kept = [local]
    for j in range(start + 1, stop):
        core = cores[j]
        a, _, b = moving.shape
        block = (moving.reshape(2 * a, b) @ core.reshape(b, -1)).reshape(a, 2, 4, -1)
        block[:, 1, 1:3] *= -1  # fSWAP past the odd occupations 01 and 10
        local, moving = _right_step(block.swapaxes(1, 2))
        kept.append(local)

    end = cores[stop]
    a, _, b = moving.shape
    block = (moving.reshape(2 * a, b) @ end.reshape(b, -1)).reshape(a, 2, 2, 2, -1)
    if d > 0:
        # P_start, P_stop, H_stop. P_stop is the intervening JW parity.
        p, h = block[:, 1, :, 0], block[:, 0, :, 1]
        s = np.array([s, -s])[:, None]
    else:
        # H_start, P_stop, H_stop. The two active modes are adjacent.
        p, h = block[:, 0, 1], block[:, 1, 0]
    p[:], h[:] = c * p + s * h, c * h - s * p

    block = block.reshape(a, 2, 4, -1)
    lost = 0.0
    for j in range(stop, start, -1):
        moving, cores[j], loss = _left_step(block, state.max_bond)
        lost += loss
        q = kept.pop()
        a, local, b = q.shape
        block = (q.reshape(a * local, b) @ moving.reshape(b, -1)).reshape(a, local, 2, -1)
        if j > start + 1:
            block[:, 1:3, 1] *= -1
            block = block.swapaxes(1, 2)
    if d > 0:
        block[:, 1, 1] *= -1
        block = block.swapaxes(1, 2)
    cores[start] = block.reshape(a, 4, -1)
    return lost


def advance(state, gamma, t0, t1, radius, padding, substeps=1):
    """Apply all scheduled angles in place and normalize once per interval."""
    lost = 0.0
    turns = cuts = 0
    for d, theta in layers(state.n, gamma, t0, t1, radius, padding, substeps):
        turns += len(theta)
        cuts += abs(d) * len(theta)
        for start, (c, s) in enumerate(zip(np.cos(theta), np.sin(theta))):
            if d:
                lost += _turn(state, start, d, c, s)
            else:
                core = state.tensors[start]
                p, h = core[:, 2], core[:, 1]
                p[:], h[:] = c * p + s * h, c * h - s * p
    center = state.tensors[state.center]
    norm = float(np.linalg.norm(center))
    center /= norm
    return dict(
        gates=turns,
        cuts=cuts,
        discarded=lost,
        norm_before=norm,
        bond=state.bond_dimension(),
    )


def replay(n, gamma, cap, radius, padding, dt, horizon, substeps=1):
    """Run a connected trajectory. Bound signed distance after parity conversion."""
    from time import process_time
    from .pump import clocks
    from ..pump_scaling.representation import score

    x = vacuum(n, cap)
    t0 = 0.0
    cpu = observer = 0.0
    rows = [dict(t=t0, lower=0.0, upper=0.0, bond=1)]
    for t in clocks(horizon, dt):
        start = process_time()
        stats = advance(x, gamma, t0, t, radius, padding, substeps)
        cpu += process_time() - start
        start = process_time()
        y = ordinary(x)
        bounds = score(y, t, gamma, target=0.001, max_bond=128)
        observer += process_time() - start
        rows.append(dict(t=t, **stats, export_bond=y.bond_dimension(), **bounds))
        t0 = t
    summary = dict(
        n=n, gamma=gamma, cap=cap, radius=radius, padding=padding,
        dt=dt, horizon=horizon, substeps=substeps, cpu_s=cpu,
        observer_cpu_s=observer, peak_lower=max(r["lower"] for r in rows),
        peak_upper=max(r["upper"] for r in rows),
        worst_t=max(rows, key=lambda r: r["upper"])["t"],
        gates=sum(r.get("gates", 0) for r in rows),
        discarded=sum(r.get("discarded", 0) for r in rows),
    )
    return dict(summary=summary, rows=rows)


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("n", 64), ("cap", 24), ("radius", 5), ("padding", 2), ("substeps", 1)):
        parser.add_argument("--" + name, type=int, default=default)
    for name, default in (("gamma", 1.0), ("dt", 0.25), ("horizon", 8.0)):
        parser.add_argument("--" + name, type=float, default=default)
    parser.add_argument("--out", type=Path, required=True)
    settings = vars(parser.parse_args())
    path = settings.pop("out")
    data = replay(**settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    print(json.dumps(data["summary"]))


if __name__ == "__main__":
    main()
