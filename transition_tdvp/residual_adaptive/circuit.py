"""Offline circuit expressivity diagnostics, independent of physical schedule.

States use real coefficients in an orthonormal Hermitian operator basis.
In a joint exterior frame the last axis can be a spectator; the first w
axes are doubled spin sites. No 4**w by 4**w array is constructed.
"""

from dataclasses import dataclass
from time import perf_counter, process_time
import numpy as np

norm = np.linalg.norm


@dataclass
class Gate:
    j: int
    u: np.ndarray

    def apply(self, x, back=False):
        """Apply an orthogonal matrix to contiguous physical indices."""
        a = self.u.T if back else self.u
        y = x.reshape(4**self.j, len(a), -1)
        if y.shape[-1] < 12:
            return (
                (y.transpose(0, 2, 1).reshape(-1, len(a)) @ a.T)
                .reshape(y.shape[0], -1, len(a))
                .transpose(0, 2, 1)
                .reshape(x.shape)
            )
        return (a @ y).reshape(x.shape)

    def fit(self, x, y, ridge):
        """Increase real overlap with a proximal penalty around the old gate."""
        shape = (4**self.j, len(self.u), -1)
        a, b = x.reshape(shape), y.reshape(shape)
        if a.shape[-1] >= 64:
            gram = (b @ a.transpose(0, 2, 1)).sum(0)
        else:

            def unfold(z):
                return z.transpose(0, 2, 1).reshape(-1, len(self.u))

            gram = unfold(b).T @ unfold(a)
        u, _, vh = np.linalg.svd(gram + ridge * self.u)
        self.u = u @ vh


def apply(gates, x, back=False):
    for g in reversed(gates) if back else gates:
        x = g.apply(x, back)
    return x


def circuit(x, target, width, depths=(2, 4), rounds=1, size=3, ridge=1e-8):
    """Warm-start deeper brickwork layers and recycle both state environments.

    Keep x_i = G_{i-1} ... G_0 x and y_i = G_i^T ... G_last^T y.
    During the forward sweep remove the old G_i from y_i before fitting.
    On the reverse pass remove it from x_{i+1} instead. Thus no lists of
    intermediate states need to be stored and no TT rounding enters the fit.
    """
    assert 1 < size <= width and x.shape == target.shape
    assert x.shape[0] == 4**width and rounds >= 1
    gates = []
    prefix, pulled = x, target
    old_depth = updates = applications = 0
    work = cpu = 0
    previous = norm(x - target)
    for depth in depths:
        t0, c0 = perf_counter(), process_time()
        assert depth > old_depth
        for layer in range(old_depth, depth):
            # Cycle the first gate across all offsets before repeating.
            shift = layer % size
            ends = range(shift, width - size + 1, size)
            assert len(ends) > 0
            gates.extend(Gate(j, np.eye(4**size)) for j in ends)
        old_depth = depth
        for _ in range(rounds):
            for g in gates:
                pulled = g.apply(pulled)
                g.fit(prefix, pulled, ridge)
                prefix = g.apply(prefix)

            for g in reversed(gates):
                prefix = g.apply(prefix, True)
                g.fit(prefix, pulled, ridge)
                pulled = g.apply(pulled, True)
            applications += 4 * len(gates)
            updates += 2 * len(gates)
        # Audit a fresh application to the original state.
        z = apply(gates, x)
        applications += len(gates)
        unitarity = max(norm(g.u.T @ g.u - np.eye(len(g.u))) for g in gates)
        drift = abs(norm(x) - norm(z))
        fit = norm(z - target)
        assert drift < 2e-10 and unitarity < 2e-10
        assert fit <= previous + 2e-10 and norm(prefix - x) < 1e-9
        previous = fit
        cpu += process_time() - c0
        work += perf_counter() - t0
        span = max(g.j for g in gates) - min(g.j for g in gates) + size
        yield (
            z,
            dict(
                depth=depth,
                gate_size=size,
                gates=len(gates),
                span=span,
                rounds=rounds,
                updates=updates,
                applications=applications,
                fit=fit,
                unitarity=unitarity,
                drift=drift,
                seconds=work,
                cpu=cpu,
            ),
        )


def common(x, y):
    """Compress a shared exterior without rotating the physical sites."""
    if x.shape[1] == 1:
        return x, y, np.ones((1, 1)), 0.0
    a = np.concatenate([x, y])
    # SVD of the tall matrix's triangular factor is robust to zero sectors.
    r = np.linalg.qr(a, mode="r")
    _, s, vh = np.linalg.svd(r, full_matrices=False)
    k = max(1, int(np.count_nonzero(s > 1e-12)))
    q = vh[:k].T
    return x @ q, y @ q, q, norm(s[k:])


def optimum(x, y):
    """All-window Procrustes error. Use independent interior bases."""
    if len(x) > x.shape[1]:
        x, y = (np.linalg.qr(v, mode="r") for v in (x, y))
    u, _, vh = np.linalg.svd(y @ x.T, full_matrices=False)
    return norm((u @ vh) @ x - y)


def truncate(z, n, budget, cap):
    """Round a full real paired state into a TT. Last site can include a spectator."""
    start, c0 = perf_counter(), process_time()
    tail = budget**2 / (n - 1)
    a = z.reshape(4, -1)
    bases = []
    discarded = 0.0
    for _ in range(n - 1):
        transpose = a.shape[1] < a.shape[0]
        gram = a.T @ a if transpose else a @ a.T
        s, u = np.linalg.eigh(gram)
        k = min(cap, max(1, int(np.count_nonzero(np.cumsum(s.clip(min=0)) > tail))))
        v = u[:, : -k - 1 : -1].copy()
        if transpose:
            v = (a @ v) / np.sqrt(s[: -k - 1 : -1])
        bases.append(v)
        discarded += s[:-k].clip(min=0).sum()
        a = (v.T @ a).reshape(4 * k, -1)
    length = norm(a)
    a /= length
    for v in reversed(bases):
        a = v @ a.reshape(v.shape[1], -1)
    a = a.reshape(z.shape)
    displacement = norm(a - z)
    assert abs(norm(a) - 1) < 2e-9
    assert abs(displacement**2 - discarded - (1.0 - length) ** 2) < 1.0e-9
    return a, dict(
        cap=cap,
        cut=budget,
        chi=max(v.shape[1] for v in bases),
        compression=displacement,
        discard=discarded,
        split_seconds=perf_counter() - start,
        split_cpu=process_time() - c0,
    )


def peel(x, width, size):
    """Successively rotate leading left Schmidt vectors toward prefix |0>.

    Do not truncate. The branch with a zero prefix guides the next gate,
    but every gate is applied to the entire state, including all tails.
    """
    gates = []
    for j in range(width - size):
        a = x.reshape(4**j, 4**size, -1)[0]
        if a.shape[1] <= len(a) // 4:
            u, _ = np.linalg.qr(a, mode="complete")
        else:
            _, u = np.linalg.eigh(a @ a.T)
            u = u[:, ::-1]
        g = Gate(j, u.T.copy())
        x = g.apply(x)
        gates.append(g)
    return x, gates


def schmidt(x, target, width, sizes=(3, 4, 5)):
    """Matched disentanglers and a central polar gate, all orthogonal."""
    for size in sizes:
        t0, c0 = perf_counter(), process_time()
        a, front = peel(x, width, size)
        b, back = peel(target, width, size)
        mid = Gate(width - size, np.eye(4**size))
        mid.fit(a, b, 1.0e-12)
        gates = front + [mid] + [Gate(g.j, g.u.T) for g in reversed(back)]
        z = apply(gates, x)
        unitarity = max(norm(g.u.T @ g.u - np.eye(len(g.u))) for g in gates)
        drift = abs(norm(z) - norm(x))
        assert unitarity < 2.0e-10 and drift < 2.0e-10
        depth = len(gates)
        yield (
            z,
            dict(
                depth=depth,
                gate_size=size,
                gates=depth,
                span=width,
                rounds=0,
                updates=depth,
                applications=2 * depth - 1,
                fit=norm(z - target),
                unitarity=unitarity,
                drift=drift,
                seconds=perf_counter() - t0,
                cpu=process_time() - c0,
            ),
        )
