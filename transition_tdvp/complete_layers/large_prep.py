"""Imaginary-time construction on even rings. This module has no solver calls."""

import sys
from time import perf_counter

import numpy as np
from scipy.linalg import qr, svd

from .common import DATA, bond, file, matrix, read, save, sha

_H = np.kron(np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2), np.eye(2))
_Z = np.array([1.0, 1.0, -1.0, -1.0])


def inner(a, b):
    x = np.ones((1, 1))
    for l, r in zip(a, b):
        x = l.reshape(-1, l.shape[-1]).T @ (x @ r.reshape(len(r), -1)).reshape(-1, r.shape[-1])
    return float(x.item())


def join(a, b, ca, cb):
    x = [np.concatenate((ca * a[0], cb * b[0]), axis=2)]
    for u, v in zip(a[1:-1], b[1:-1]):
        z = np.zeros((len(u) + len(v), 4, u.shape[2] + v.shape[2]))
        z[: len(u), :, : u.shape[-1]] = u
        z[len(u) :, :, u.shape[-1] :] = v
        x.append(z)
    return x + [np.concatenate((a[-1], b[-1]), axis=0)]


def compress(x, tol):
    # Right isometries, then a Schmidt sweep without a fixed rank cap.
    x = list(x)
    for i in reversed(range(1, len(x))):
        t = x[i]
        q, r = qr(t.reshape(len(t), -1).T, mode="economic", check_finite=False)
        x[i] = q.T.reshape(-1, 4, t.shape[2])
        x[i - 1] = x[i - 1] @ r.T
    y = np.linalg.norm(x[0])
    goal = (y * tol) ** 2 / (len(x) - 1)
    lost = 0.0
    for i in range(len(x) - 1):
        t = x[i]
        u, s, v = svd(t.reshape(-1, t.shape[2]), full_matrices=False, check_finite=False)
        k = max(1, len(s) - int(np.sum(np.cumsum(s[::-1] ** 2) <= goal)))
        x[i] = u[:, :k].reshape(len(t), 4, -1).copy()
        x[i + 1] = ((s[:k, None] * v[:k]) @ x[i + 1].reshape(len(x[i + 1]), -1)).reshape(k, 4, -1)
        lost += s[k:] @ s[k:]
    return x, float(np.sqrt(lost) / y)


def transfer(x, t, wrap):
    # Rotate the row spins to X eigenstates.  Each MPO retains the two
    # bits needed for the upcoming interactions, or the first pair at the seam.
    n = len(x)
    z = []
    for i, v in enumerate(x):
        dl, dr = min(4, 2**i), (1 if i + 1 == n else min(4, 2 ** (i + 1)))
        table = np.zeros((dl, 4, dr))
        for h in range(dl):
            for bit in range(2):
                s = 1 - 2 * bit
                if wrap:
                    j = 2 * h + bit if i < 2 else h
                    a, b = 1 - 2 * (h // 2), 1 - 2 * (h % 2)
                    val = 0.2 * a if i == n - 2 else (a + 0.2 * b if i == n - 1 else 0.0)
                else:
                    j = (2 * h + bit) % 4
                    a, b = 1 - 2 * (h // 2), 1 - 2 * (h % 2)
                    val = (b if i >= 1 else 0.0) + (0.2 * a if i >= 2 else 0.0)
                table[h, 2 * bit : 2 * bit + 2, j % dr] = np.exp(t * s * val)
        z.append(np.einsum("apb,ipj->aipbj", v, table).reshape(len(v) * dl, 4, -1))
    return z


def imaginary(n, steps, tol, order=4):
    # Symmetric high-order compositions of onsite and commuting XX exponentials.
    if n < 4 or n % 2 or steps <= 0 or order not in (4, 6):
        raise ValueError("invalid ring or resolution")
    v = np.eye(2).reshape(1, 4, 1)
    x = [v] * n
    c = 1 / (4 - 4 ** (1 / 3))
    d = 1 / (4 - 4 ** (1 / 5))
    unit = (c, c, 1 - 4 * c, c, c)
    if order == 6:
        unit = [q * s for q in (d, d, 1 - 4 * d, d, d) for s in unit]
    lost = 0.0
    for h in [s / (2 * steps) for s in unit] * steps:
        z = np.exp(0.35 * h / 2 * _Z)
        x = [_H @ (v * z[None, :, None]) for v in x]
        for wrap in (False, True):
            x, tail = compress(transfer(x, 0.5 * h, wrap), tol)
            lost += tail
        x = [(_H @ v) * z[None, :, None] for v in x]
    return x, lost


def bias(y, eta, tol):
    if not eta:
        return y
    a, b = np.sqrt(1 + eta), np.sqrt(1 - eta)
    return compress(join(y, [x * _Z[None, :, None] for x in y], (a + b) * 0.5, (a - b) * 0.5), tol)[
        0
    ]


def normalized(y):
    t = inner(y, y)
    return [y[0] / np.sqrt(t)] + y[1:], t


def gap(y, z):
    diff = join(y, z, 1.0, -1.0)
    for i in range(len(diff) - 1):
        q, r = qr(diff[i].reshape(-1, diff[i].shape[2]), mode="economic", check_finite=False)
        diff[i + 1] = (r @ diff[i + 1].reshape(len(diff[i + 1]), -1)).reshape(len(r), 4, -1)
    return float(np.linalg.norm(diff[-1]))


def onsite(x):
    return [g * _Z[None, :, None] for g in x]


def transpose(x):
    return [t[:, [0, 2, 1, 3], :] for t in x]


def field(n):
    return [np.diag(np.exp([0.175, -0.175])).reshape(1, 4, 1)] * n


def canonical(x, eta, tol):
    a = bias(x, eta, tol)
    # Check Z separately by contracting unbiased products against parity.
    predicted = inner(x, x) + eta * inner(x, onsite(x))
    z, norm = normalized(a)
    assert abs(norm / predicted - 1) < 1.0e-8
    return z, norm, predicted


LEVELS = ((4, 2, 1e-6), (4, 3, 3e-7), (6, 1, 1e-7))
FINAL = 1.0e-5


def prepare(n, store):
    from .ref import target as exact

    start = perf_counter()
    data = {}
    prev = {}
    for suffix, eta in (("00", 0.0), ("01", 0.9)):
        y, norm, indep = canonical(field(n), eta, 1.0e-12)
        expected = (2 * np.cosh(0.35)) ** n * (1 + eta * np.tanh(0.35) ** n)
        assert abs(norm / expected - 1) < 1.0e-12
        data[suffix] = dict(
            bond=bond(y), error=2e-12, partition=norm, partition_direct=expected, levels=[]
        )
        prev[suffix] = y
    for order, steps, tol in LEVELS:
        x, tail = imaginary(n, steps, tol, order)
        for suffix, eta in (("10", 0.0), ("11", 0.9)):
            y, norm, indep = canonical(x, eta, tol)
            record = data.setdefault(suffix, dict(levels=[]))
            levels = record["levels"]
            trace = dict(
                order=order,
                steps=steps,
                tol=tol,
                round_sum=tail,
                bond=bond(y),
                partition=norm,
                partition_direct=indep,
            )
            if n <= 10:
                v = read(DATA / "refs" / f"A{n}-{suffix}.json.gz")
                trace["exact_error"] = float(np.linalg.norm(matrix(y) - exact(f"A{n}-{suffix}", 0)))
                trace["partition_rel"] = abs(norm / v["checks"]["partition"] - 1)
            if levels:
                trace["root_change"] = gap(y, prev[suffix])
                trace["partition_change"] = abs(norm / levels[-1]["partition"] - 1)
            levels.append(trace)
            prev[suffix] = y
        print(
            "thermal",
            n,
            order,
            steps,
            "χ",
            bond(y),
            "elapsed",
            round(perf_counter() - start, 2),
            flush=True,
        )
    for suffix, y in prev.items():
        c = f"A{n}-{suffix}"
        info = data[suffix]
        if suffix[0] == "1":
            fine = info["levels"][-1]
            assert fine["root_change"] < 2.0e-5 and fine["partition_change"] < 3.0e-5
            z, _ = compress(join(y, transpose(y), 0.5, 0.5), FINAL)
            z, _ = normalized(z)
            delta = gap(z, y)
            estimate = delta + 2 * fine["root_change"] + 2.0e-7
            assert estimate < 1.0e-4
            info.update(
                partition=fine["partition"],
                partition_direct=fine["partition_direct"],
                bond=bond(z),
                error=estimate,
                compression=delta,
                error_type="fine output shift plus twice adjacent root gap and 2e-7",
            )
        else:
            z = y
        info.update(norm_error=abs(inner(z, z) - 1.0), hermiticity=gap(z, transpose(z)))
        assert info["norm_error"] < 1.0e-10 and info["hermiticity"] < 1.0e-9
        if n <= 10:
            info["exact_error"] = float(np.linalg.norm(matrix(z) - exact(c, 0)))
            assert info["exact_error"] < info["error"]
        if store:
            f = file(c)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, *z)
            file("B" + c[1:]).write_bytes(f.read_bytes())
            info["digest"] = sha(f)
        print(
            c,
            info["bond"],
            info["error"],
            info["hermiticity"],
            round(perf_counter() - start, 2),
            flush=True,
        )
    return data


def metadata(n):
    return DATA / (("prep" if n >= 16 else "large_prep") + str(n) + ".json")


if __name__ == "__main__":
    for value in sys.argv[1:] or (8, 10, 16, 24, 32):
        k = int(value)
        save(metadata(k), prepare(k, k >= 16))
