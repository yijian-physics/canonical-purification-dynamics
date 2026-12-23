"""Physical observer. Neither solver imports any parity or reference routine."""

import os, re, sys, time, math
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy import sparse
from ..multilayer_scaling.config import save, read as read

HOME = Path(__file__).resolve().parent
DATA = Path(os.environ.get("LAYERS_OUT", HOME / "data"))
WORK = Path(os.environ["LAYERS_WORK"]) if "LAYERS_WORK" in os.environ else None
P = 0.25
TH = np.pi / 12
DEPTH = 20
ALLOWANCE = 2e-7
LRADIUS = 1e-9
X = np.array([[0.0, 1.0], [1.0, 0.0]])
I = np.eye(2)
Z = np.diag([1.0, -1.0])
F = np.cos(TH) * np.kron(X, I) + np.sin(TH) * np.kron(Z, X)
norm = np.linalg.norm


def parse(case):
    kind, n, j, e = re.fullmatch(r"([AB])(\d+)-([01])([01])", case).groups()
    return kind, int(n), 0.5 * int(j), 0.9 * int(e)


def record(case):
    return DATA / "refs" / f"{case}.json.gz"


def scratch(case, m):
    assert WORK is not None, "Set LAYERS_WORK to a scratch directory."
    return WORK / "roots" / case / f"{m}.npy"


def layer(kind, n, l):
    return range(n) if kind == "A" else range((l + 1) % 2, n, 2)


def cases(n):
    return [f"{k}{n}-{a}{b}" for a in range(2) for b in range(2) for k in "AB"]


def sites(n, start, w):
    return tuple((start + i) % n for i in range(w))


def windows(kind, n, j):
    t = 1 if kind == "A" else 2
    labels = {f"L{w}": sites(n, j - (w - t + 1) // 2, w) for w in range(3, 7)}
    labels.update(L5r=sites(n, j - (5 - t) // 2, 5))
    return labels


@lru_cache(None)
def basis(n):
    words = np.arange(1 << n, dtype=np.int64)
    signs = 1 - 2 * ((words[:, None] >> np.arange(n - 1, -1, -1)) & 1)
    parity = signs.prod(axis=1)
    return signs, parity, tuple(np.flatnonzero(parity == p) for p in (1, -1))


def diagonalize(x):
    # Exact diagonal inputs have the computational basis as their eigenvectors.
    if np.count_nonzero(x) == np.count_nonzero(x.diagonal()):
        return x.diagonal(), None
    return eigh(x, check_finite=False, driver="evd")


def lift_diagonal(v, e):
    return np.diag(e) if v is None else (v * e) @ v.T


def prepare(n, J, eta):
    signs, parity, idx = basis(n)
    words = np.arange(1 << n)
    k = np.diag(-0.35 * signs.sum(axis=1))
    mask = lambda j: 1 << (n - 1 - j % n)
    for j in range(n):
        for r, u in ((1, J), (2, 0.2 * J)):
            k[words, words ^ mask(j) ^ mask(j + r)] -= u
    comm = np.sqrt(8.0) * norm(k[np.ix_(*idx)])
    assert comm == 0.0 and norm(k - k.T) == 0.0
    root = np.zeros_like(k)
    for rows in idx:
        ix = np.ix_(rows, rows)
        e, v = diagonalize(k[ix])
        root[ix] = np.sqrt(1 + eta * parity[rows[0]]) * lift_diagonal(v, np.exp(-e * 0.5))
    scale = norm(root)
    root /= scale
    return root, dict(commutator_KP=comm, partition=scale**2)


def write_matrix(case, m, y):
    f = scratch(case, m)
    f.parent.mkdir(exist_ok=True, parents=True)
    n = parse(case)[1]
    if m == 0:
        data = y
        err = 0.0
    elif n <= 10 or y.ndim == 1:
        data = y.astype(np.float32)
        err = float(norm(y - data))
    else:
        idx = basis(n)[2]
        r, c = triangle(n)
        data = np.empty((2, len(r)), np.float32)
        delta = 0.0
        for k, rows in enumerate(idx):
            z = y[k] if y.ndim == 3 else y[np.ix_(rows, rows)]
            tmp = z.astype(np.float32)
            delta += norm(z - tmp) ** 2
            data[k] = tmp[r, c]
        err = float(np.sqrt(delta) + norm(y - y.swapaxes(-2, -1)))
    tmp = f.with_suffix(f".{os.getpid()}.part")
    with tmp.open("wb") as h:
        np.save(h, data)
    tmp.replace(f)
    return err


@lru_cache(None)
def triangle(n):
    i, j = np.triu_indices(1 << (n - 1))
    return i.astype(np.int32), j.astype(np.int32)


def target(case, m):
    n = parse(case)[1]
    u = np.load(scratch(case, m), allow_pickle=False)
    if u.ndim == 1:
        return np.diag(u.astype(np.float64))
    if m == 0 or n <= 10:
        return u.astype(np.float64, copy=False)
    r, c = triangle(n)
    y = np.zeros((1 << n, 1 << n))
    for w, rows in zip(u, basis(n)[2]):
        x, z = rows[r], rows[c]
        y[x, z] = w
        y[z, x] = w
    return y


def inputs(n):
    for a, b in ("00", "01", "10", "11"):
        y, _ = prepare(n, 0.5 * int(a), 0.9 * int(b))
        for k in "AB":
            case = f"{k}{n}-{a}{b}"
            write_matrix(case, 0, y)
            print(case, "prepared", flush=True)


@lru_cache(192)
def flip(kind, n, j):
    d = 1 << n
    x = np.arange(d)
    a = 1 << (n - 1 - j)
    f = sparse.csr_matrix((np.ones(d), (x, x ^ a)), shape=(d, d))
    if kind == "B":
        b = 1 << (n - 1 - (j + 1) % n)
        f = np.cos(TH) * f + np.sin(TH) * sparse.csr_matrix(
            (1 - 2 * ((x & a) > 0), (x, x ^ b)), shape=(d, d)
        )
    return f


def channel(kind, n, j, x, p=P):
    f = flip(kind, n, j)
    if x.ndim == 3 and kind == "B":
        # Compute the coherent jump before squaring. Each output sector
        # receives its jump term from the opposite input sector.
        idx = basis(n)[2]
        y = (1 - p) * x
        for k in range(2):
            t = f[idx[k]][:, idx[1 - k]]
            y[k] += p * (t @ (t @ x[1 - k]).T).T
        return y
    if x.ndim == 3:
        # Each parity block is ordered by the first n-1 bits. X sends one
        # block into the other, flipping the corresponding bit on both legs.
        assert kind == "A"
        q = np.arange(x.shape[-1]) ^ ((1 << (n - 1 - j)) >> 1)
        y = (1 - p) * x
        for k in range(2):
            y[k] += p * x[1 - k][np.ix_(q, q)]
        return y
    if x.ndim == 1:
        assert kind == "A"
        return (1 - p) * x + p * (f @ x)
    return (1 - p) * x + p * (f @ (f @ x).T).T


@lru_cache(160)
def _split(n, region):
    outer = tuple(i for i in range(n) if i not in region)

    def setup(indices):
        s = np.arange(2 ** len(indices))
        offsets = np.zeros_like(s)
        for a, j in enumerate(indices):
            offsets |= ((s >> (len(indices) - 1 - a)) & 1) << (n - 1 - j)
        return offsets

    return setup(outer)[:, None] + setup(region)[None, :]


def marginal(x, n, region):
    base = _split(n, tuple(region))
    if x.ndim == 3:
        p = (basis(n)[1][base] < 0).astype(int)
        b = base >> 1
        tmp = x[p[:, :, None], b[:, :, None], b[:, None, :]]
        tmp *= p[:, :, None] == p[:, None, :]
        return tmp.sum(axis=0)
    if x.ndim == 1:
        return np.diag(x[base].sum(axis=0))
    return x[base[:, :, None], base[:, None, :]].sum(axis=0)


def entropy_eigs(e):
    assert np.min(e) > -1e-12
    p = e[e > 0]
    return float(-p @ np.log(p))


def entropy(x):
    return entropy_eigs(np.linalg.eigvalsh(x))


@lru_cache(64)
def reflection(n, k, j):
    """Symmetric and antisymmetric orbits under i ↦ (j−i) mod n."""
    words = basis(n)[2][k]
    reflected = np.zeros_like(words)
    for i in range(n):
        reflected |= ((words >> (n - 1 - i)) & 1) << (n - 1 - (j - i) % n)
    idx = reflected >> 1
    assert np.all(words[idx] == reflected)
    a = np.flatnonzero(words < reflected)
    b = idx[a]
    fixed = np.flatnonzero(words == reflected)
    assert np.all(idx[idx] == np.arange(len(words)))
    p = len(fixed)
    d = len(a)
    c = np.arange(p, p + d)
    w = np.full(d, np.sqrt(0.5))
    trans = sparse.csr_matrix(
        (
            np.r_[np.ones(p), w, w, w, -w],
            (np.r_[np.arange(p), c, c, c + d, c + d], np.r_[fixed, a, b, a, b]),
        ),
        shape=(len(words),) * 2,
    )
    return trans, p + d


def reflected_root(op, n, k, j):
    transform, h = reflection(n, k, j)
    folded = transform @ (transform @ op).T
    off = norm(folded[h:, :h])
    assert off < 1e-11
    root = np.zeros_like(folded)
    minimum = 1.0
    entropy_sum = 0.0
    for index in (slice(h), slice(h, None)):
        values, v = diagonalize(folded[index, index])
        root[index, index] = lift_diagonal(v, np.sqrt(np.maximum(values, 0.0)))
        minimum = min(minimum, float(values.min()))
        entropy_sum += entropy_eigs(values)
    return transform.T @ (transform.T @ root).T, minimum, entropy_sum, off


def root_stats(x, n, y0, j=None):
    signs, parity, blocks = basis(n)
    if x.ndim == 1:
        y = np.sqrt(x)
        return y, dict(
            z=(x @ signs).tolist(),
            parity=float(x @ parity),
            omitted=float(norm(y - y0)),
            entropy=entropy_eigs(x),
            min_eigenvalue=float(x.min()),
            hermiticity=0.0,
            trace_error=float(abs(x.sum() - 1)),
            root_residual=float(norm(y**2 - x)),
        )
    if x.ndim == 3:
        diag = np.empty(len(signs))
        for i, rows in enumerate(blocks):
            diag[rows] = x[i].diagonal()
        tr = diag.sum()
    else:
        diag = x.diagonal()
        tr = x.trace()
    assert abs(tr - 1.0) < 1e-10
    y = np.zeros_like(x)
    H = 0.0
    mine = 1.0
    delta = 0.0
    fold_gap = 0.0
    for k, rows in enumerate(blocks):
        ix = k if x.ndim == 3 else np.ix_(rows, rows)
        op = x[ix]
        if x.ndim == 3 and j is not None:
            z, least, H0, gap = reflected_root(op, n, k, j)
            fold_gap = max(fold_gap, gap)
            y[ix] = z
            H += H0
            mine = min(mine, least)
            delta += norm(z @ z - op) ** 2
            continue
        values, v = diagonalize(op)
        mine = min(mine, float(values.min()))
        H += entropy_eigs(values)
        z = lift_diagonal(v, np.sqrt(np.maximum(values, 0)))
        y[ix] = z
        delta += (
            norm(z @ z - op) ** 2 if v is not None else norm(z.diagonal() ** 2 - op.diagonal()) ** 2
        )
    off = 0.0 if x.ndim == 3 else norm(x[np.ix_(*blocks)])
    err = math.sqrt(delta + 2.0 * off**2)
    assert off == 0 and err < 1e-11 and mine > 0
    return y, dict(
        **(dict(reflection_gap=fold_gap) if x.ndim == 3 else {}),
        z=(diag @ signs).tolist(),
        parity=float(diag @ parity),
        omitted=float(norm(y - y0)),
        entropy=H,
        min_eigenvalue=mine,
        hermiticity=float(norm(x - x.swapaxes(-2, -1))),
        trace_error=float(abs(tr - 1)),
        root_residual=err,
    )


def checks(kind):
    h = X if kind == "A" else F
    q = Z if kind == "A" else np.kron(Z, Z)
    u = np.eye(len(h))
    ks = [np.sqrt(1 - P) * u, np.sqrt(P) * h]
    choi = sum(np.outer(x.ravel(), x.ravel()) for x in ks)
    jx = np.kron(np.kron(Z, I), I)
    hxzx = np.kron(np.kron(X, Z), X)

    def hit(j, x):
        return channel(kind, 3, j, x)

    d = hit(0, hit(1, jx)) - hit(1, hit(0, jx))
    coeff = np.vdot(hxzx, d).real / 8.0
    out = dict(
        hermiticity=norm(h - h.T),
        involution=norm(h @ h - u),
        anticommutator=norm(q @ h + h @ q),
        trace_preserving=norm(sum(k.T @ k for k in ks) - u),
        choi_min=float(np.linalg.eigvalsh(choi).min()),
        commutator_xzx=float(coeff),
    )
    assert max(abs(x) for k, x in out.items() if k != "commutator_xzx") < 1e-12
    assert abs(coeff - (-1 / 64 if kind == "B" else 0)) < 1e-12
    return out


def counts(rows, key):
    x = np.array([r[key] for r in rows])
    return dict(
        maximum=float(x.max()),
        minimum=float(x.min()),
        small=int(sum(x <= 1e-4)),
        intermediate=int(sum((x > 1e-4) & (x < 0.1))),
        large=int(sum(x >= 0.1)),
    )


def run(case, depth=DEPTH):
    start = time.perf_counter()
    kind, n, J, eta = parse(case)
    labels = tuple(windows(kind, n, 0))
    stats = checks(kind)
    y0, prep = prepare(n, J, eta)
    write_matrix(case, 0, y0)
    if n > 10 and kind == "A" and np.count_nonzero(y0) == np.count_nonzero(y0.diagonal()):
        y0 = y0.diagonal().copy()
        x0 = y0**2
    elif n > 10 and (kind == "A" or J > 0.0):
        y0 = np.stack([y0[np.ix_(z, z)] for z in basis(n)[2]])
        x0 = y0 @ y0
    else:
        x0 = y0 @ y0
    x = x0
    deltay, t = root_stats(x, n, y0, n - 1 if kind == "A" else None)
    deltay = float(norm(deltay - y0))
    assert deltay < 1e-10
    records = [
        dict(m=0, layer=0, j=None, cast=0.0, radius=ALLOWANCE, omit_radius=2 * ALLOWANCE, **t)
    ]
    p0 = t["parity"]
    max_marginal_gap = 0.0
    modes = []
    for l in range(1, depth + 1):
        last = len(records)
        for j in layer(kind, n, l):
            xn = channel(kind, n, j, x)
            y, t = root_stats(xn, n, y0, j if kind == "A" else None)
            loss = {}
            gain = t["entropy"] - records[-1]["entropy"]
            for key, w in windows(kind, n, j).items():
                before = marginal(x, n, w)
                after = marginal(xn, n, w)
                # Independently check support and the action on each cyclic window.
                test = channel(kind, len(w), w.index(j), before)
                max_marginal_gap = max(max_marginal_gap, float(norm(after - test)))
                loss[key] = gain - (entropy(after) - entropy(before))
            assert min(loss.values()) >= -LRADIUS
            m = len(records)
            gap = float(abs(t["parity"] - p0 * (1 - 2 * P) ** m))
            assert gap < 1e-11 and max_marginal_gap < 1e-11
            cast = write_matrix(case, m, y)
            records.append(
                dict(
                    m=m,
                    layer=l,
                    j=j,
                    **t,
                    **loss,
                    gain=gain,
                    cast=cast,
                    radius=ALLOWANCE + cast,
                    omit_radius=2 * ALLOWANCE,
                    parity_error=gap,
                )
            )
            x = xn
            del y
        block = records[last:]
        modes.append(
            dict(
                layer=l,
                first=last,
                last=len(records) - 1,
                **{label: counts(block, label) for label in labels},
            )
        )
        if l == 2:
            reversed_state = x0
            for ell in (2, 1):
                for j in layer(kind, n, ell):
                    reversed_state = channel(kind, n, j, reversed_state)
            stats["reverse"] = float(norm(x - reversed_state))
            assert stats["reverse"] < 1e-12 if kind == "A" else stats["reverse"] > 1e-10
            del reversed_state
        if kind == "A" and l in (1, 6, 10, 20):
            control = x0
            for j in range(n):
                control = channel(kind, n, j, control, (1 - (1 - 2 * P) ** l) * 0.5)
            modes[-1]["effective_gap"] = float(norm(control - x))
            assert modes[-1]["effective_gap"] < 1e-11
            del control
        obs = dict(
            case=case,
            n=n,
            model=kind,
            J=J,
            eta=eta,
            p=P,
            theta=TH if kind == "B" else None,
            rows=records,
            layers=modes,
            depth=l,
            status="complete" if l == DEPTH else "partial",
            checks=dict(**stats, **prep, marginal_gap=max_marginal_gap, initial_gap=deltay),
            loss_radius=LRADIUS,
        )
        save(record(case), obs)
        print(case, l, len(records) - 1, round(time.perf_counter() - start, 2), flush=True)
    return obs


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "inputs":
        for n in args:
            inputs(int(n))
    elif action == "run":
        for case in args:
            run(case)
    else:
        raise ValueError(action)
