"""Independent large-ring observers. Do not import from an evolution routine."""

import sys
from functools import lru_cache
from math import comb

import numpy as np

from .common import DATA, cases, file, load, matrix, parse, read, save, sha
from .large_prep import gap, inner, join, metadata, onsite
from .ref import ALLOWANCE, DEPTH, LRADIUS, counts, windows

MU = np.tanh(0.35)
Z = np.diag([1.0, -1.0])
X = np.array([[0.0, 1.0], [1.0, 0.0]])
PROB = 0.25
THETA = np.pi / 12


def ref_path(case):
    return DATA / "large" / (case + ".json.gz")


@lru_cache(None)
def _pop(k):
    """Advance the positive and the parity-weighted spin probabilities one map at a time."""
    if not k:
        p = np.array([1 + MU, 1 - MU]) * 0.5
        return np.stack((p, p * np.diag(Z)))
    u = _pop(k - 1)
    return (1 - PROB) * u + PROB * u[:, ::-1]


@lru_cache(None)
def _counts(n, k):
    u = _pop(k)
    i = np.arange(n + 1)
    return u[:, [0]] ** (n - i) * u[:, [1]] ** i


@lru_cache(None)
def _degen(n):
    return np.asarray([comb(n, j) for j in range(n + 1)], float)


def _weights(n, eta, a, b, ka, kb):
    """One probability per computational string indexed by the two Hamming weights."""
    ua, va = _counts(a, ka)
    ub, vb = _counts(b, kb)
    p = (np.outer(ua, ub) + eta * MU ** (n - a - b) * np.outer(va, vb)) / (1 + eta * MU**n)
    return p, np.outer(_degen(a), _degen(b))


def _law(n, eta, m, selected=None):
    k, l = divmod(m, n)
    a, b = (l, n - l)
    if selected is not None:
        a = sum(i < l for i in selected)
        b = len(selected) - a
    return _weights(n, eta, a, b, k + 1, k)


def _entropy(p, d):
    x = d * p
    assert abs(x.sum() - 1) < 1.0e-11 and p.min() > 0
    return -float(np.sum(x * np.log(p)))


def _counter(length):
    out = []
    for i in range(length):
        x = np.zeros((i + 1, 4, i + 2))
        r = np.arange(i + 1)
        x[r, 0, r] = 1.0
        x[r, 3, r + 1] = 1.0
        out.append(x)
    return out


def _diag_root(n, eta, m):
    k, l = divmod(m, n)
    if eta == 0.0:
        return [np.diag(np.sqrt(_pop(k + (i < l))[0])).reshape(1, 4, 1) for i in range(n)]
    left = _counter(l)
    right = [x.transpose(2, 1, 0) for x in reversed(_counter(n - l))]
    c = np.sqrt(_law(n, eta, m)[0])
    right[0] = (c @ right[0].reshape(c.shape[1], -1)).reshape(c.shape[0], 4, -1)
    return left + right


@lru_cache(None)
def _pair(acted):
    """Direct local involution on a pair. Used only for the first disjoint matching."""
    p = np.diag(_pop(0)[0])
    q = np.kron(p, p)
    if acted:
        f = np.cos(THETA) * np.kron(X, np.eye(2)) + np.sin(THETA) * np.kron(Z, X)
        q = (1 - PROB) * q + PROB * f @ q @ f.T
    w, v = np.linalg.eigh(q)
    y = (v * np.sqrt(w)) @ v.T
    assert np.linalg.norm(y @ y - q) < 1.0e-13 and w.min() > 0
    a = y.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u, s, v = np.linalg.svd(a, full_matrices=False)
    return ((u.reshape(1, 4, 4), (s[:, None] * v).reshape(4, 4, 1)), q, y, w)


def _conditional(n, w, eta, sign, acted):
    """Unnormalized active pair conditional on the visible exterior parity."""
    p = np.diag(_pop(0)[0])
    parity = np.kron(Z, Z)
    q = np.kron(p, p)
    q = (q + eta * sign * MU ** (n - w) * (parity @ q)) / (1 + eta * MU**n)
    if acted:
        f = np.cos(THETA) * np.kron(X, np.eye(2)) + np.sin(THETA) * np.kron(Z, X)
        q = (1 - PROB) * q + PROB * f @ q @ f.T
    d, v = np.linalg.eigh(q)
    assert d.min() > 0
    return (v * np.sqrt(d)) @ v.T, q, d


def _weighted_blocks(n, w, eta, acted):
    counts = _counts(w - 2, 0)[0]
    for i, s in enumerate((1, -1)):
        y, q, d = _conditional(n, w, eta, s, acted)
        yield y, q, d, counts[i::2], _degen(w - 2)[i::2], s


def _block_entropy(n, w, eta, acted):
    entropy = norm = 0.0
    for _, q, d, r, g, _ in _weighted_blocks(n, w, eta, acted):
        entropy += _entropy_unscaled(r, d, g)
        norm += float(g @ r) * q.trace()
    assert abs(norm - 1.0) < 1.0e-12
    return float(entropy)


def _entropy_unscaled(r, d, g):
    p = np.outer(r, d)
    return -float(g @ np.sum(p * np.log(p), axis=1))


def _two_site(a):
    u, s, v = np.linalg.svd(
        a.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4), full_matrices=False
    )
    return [u.reshape(1, 4, 4), (s[:, None] * v).reshape(4, 4, 1)]


def _biased_root(n, eta):
    yp, ym = (_conditional(n, n, eta, s, True)[0] for s in (1, -1))
    rest = [np.diag(np.sqrt(_pop(0)[0])).reshape(1, 4, 1)] * (n - 2)
    return join(_two_site(yp + ym) + rest, _two_site(yp - ym) + onsite(rest), 0.5, 0.5)


def _biased_first(n, eta):
    initial = _diag_stats(n, eta, 0)
    row0 = dict(m=0, layer=0, j=None, **initial, radius=ALLOWANCE, omit_radius=2 * ALLOWANCE)
    h = _block_entropy(n, n, eta, True)
    assert abs(_block_entropy(n, n, eta, False) - row0["entropy"]) < 1.0e-12
    z = np.zeros(2)
    parity = distance = 0.0
    for y, q, _, r, g, s in _weighted_blocks(n, n, eta, True):
        weight = float(g @ r)
        parity += s * weight * np.trace(q @ np.kron(Z, Z))
        z += weight * np.array(
            [np.trace(q @ t) for t in (np.kron(Z, np.eye(2)), np.kron(np.eye(2), Z))]
        )
        distance += weight * np.linalg.norm(y - _conditional(n, n, eta, s, False)[0]) ** 2
    gain = h - row0["entropy"]
    losses = {}
    for label, window in windows("B", n, 0).items():
        w = len(window)
        losses[label] = gain - (_block_entropy(n, w, eta, True) - _block_entropy(n, w, eta, False))
        assert losses[label] >= -LRADIUS
    err = abs(parity - (1 - 2 * PROB) * row0["parity"])
    assert err < 1.0e-12
    row1 = dict(
        m=1,
        layer=1,
        j=0,
        entropy=h,
        gain=gain,
        parity=parity,
        parity_error=err,
        z=z.tolist() + row0["z"][2:],
        omitted=float(np.sqrt(distance)),
        radius=ALLOWANCE,
        omit_radius=2 * ALLOWANCE,
        **losses,
    )
    return [row0, row1]


def target(case, m):
    kind, n, J, eta = parse(case)
    if m < 0 or m > n * DEPTH:
        raise IndexError(m)
    if kind == "A" and J == 0.0:
        return _diag_root(n, eta, m)
    if kind == "B" and J == 0.0 and eta == 0.0 and m <= n // 2:
        return [x.copy() for j in range(n // 2) for x in _pair(j < m)[0]]
    if kind == "B" and J == 0 and eta > 0 and m == 1:
        return _biased_root(n, eta)
    if m == 0:
        if J == 0.0:
            return _diag_root(n, eta, 0)
        assert sha(file(case)) == read(metadata(n))[case[-2:]]["digest"]
        return load(file(case))
    raise IndexError((case, m))


def _diag_stats(n, eta, m):
    k, l = divmod(m, n)
    p, d = _law(n, eta, m)
    p0, _ = _weights(n, eta, l, n - l, 0, 0)
    a, b = np.indices(p.shape)
    # Means and parity are taken from the observed probability table.
    parity = float(np.sum(p * d * (-1.0) ** (a + b)))
    z = [float(np.sum(p * d * (1 - 2 * a / l)))] * l if l else []
    z += [float(np.sum(p * d * (1 - 2 * b / (n - l))))] * (n - l)
    omitted = np.sqrt(np.sum(d * (np.sqrt(p) - np.sqrt(p0)) ** 2))
    return dict(z=z, parity=parity, entropy=_entropy(p, d), omitted=float(omitted))


def _pair_stats(n, m):
    a = n // 2 - m
    _, q, t, w = _pair(False)
    _, b, y, v = _pair(True)
    z_ops = (np.kron(Z, np.eye(2)), np.kron(np.eye(2), Z))

    def means(x):
        return [float(np.trace(x @ op)) for op in z_ops]

    pp = np.kron(Z, Z)
    return dict(
        z=means(b) * m + means(q) * a,
        parity=float(np.trace(q @ pp) ** a * np.trace(b @ pp) ** m),
        entropy=-float(a * (w @ np.log(w)) + m * (v @ np.log(v))),
        omitted=float(np.sqrt(max(0.0, 2 - 2 * np.vdot(y, t).real ** m))),
    )


def _initial(c):
    info = read(metadata(parse(c)[1]))[c[-2:]]
    y = target(c, 0)
    z = []
    for j, t in enumerate(y):
        v = list(y)
        v[j] = onsite([t])[0]
        z.append(inner(y, v))
    return dict(
        m=0,
        j=None,
        layer=0,
        z=z,
        parity=inner(y, onsite(y)),
        omitted=0.0,
        radius=info["error"],
        omit_radius=0.0,
        prepared=True,
    )


def observe(c):
    kind, n, J, eta = parse(c)
    labels = tuple(windows(kind, n, 0))
    payload = dict(
        case=c,
        n=n,
        model=kind,
        J=J,
        eta=eta,
        p=PROB,
        theta=THETA if kind == "B" else None,
        loss_radius=LRADIUS,
    )
    if kind == "B" and J == 0 and eta > 0:
        return dict(**payload, status="partial", depth=0, rows=_biased_first(n, eta), layers=[])
    if J > 0:
        return dict(**payload, status="ungraded", depth=0, rows=[_initial(c)], layers=[])
    step = n if kind == "A" else n // 2
    depth = DEPTH if kind == "A" else 1
    rows = []
    layers = []
    for m in range(depth * step + 1):
        j = None if m == 0 else ((m - 1) % step) * (n // step)
        stats = _diag_stats(n, eta, m) if kind == "A" else _pair_stats(n, m)
        row = dict(
            m=m,
            j=j,
            layer=(m + step - 1) // step,
            **stats,
            radius=ALLOWANCE,
            omit_radius=2 * ALLOWANCE,
        )
        if m > 0:
            row["gain"] = stats["entropy"] - rows[-1]["entropy"]
            row["parity_error"] = abs(row["parity"] - (1 - 2 * PROB) ** m * rows[0]["parity"])
            assert row["parity_error"] < 1e-12
            for key, w in windows(kind, n, j).items():
                if kind == "A":
                    a = _entropy(*_law(n, eta, m - 1, w))
                    b = _entropy(*_law(n, eta, m, w))
                else:
                    a, b = (_entropy(_pair(hit)[3], 1.0) for hit in (False, True))
                row[key] = row["gain"] - (b - a)
                assert row[key] >= -LRADIUS
        rows.append(row)
        if m and m % step == 0:
            summary = {key: counts(rows[-step:], key) for key in labels}
            layers.append(dict(layer=m // step, first=m + 1 - step, last=m, **summary))
    return dict(
        **payload,
        rows=rows,
        layers=layers,
        depth=depth,
        status="complete" if depth == DEPTH else "partial",
    )


def cross():
    """Validate all analytical maps on separate exact physical trajectories."""
    from .ref import target as exact

    report = {}
    for n in (8, 10):
        for c in (f"A{n}-00", f"A{n}-01", f"B{n}-00", f"B{n}-01"):
            tested = observe(c)
            reference = read(DATA / "refs" / (c + ".json.gz"))["rows"]
            largest = dict(root=0.0, z=0.0, parity=0.0, omitted=0.0, entropy=0.0, loss=0.0)
            for out in tested["rows"]:
                m = out["m"]
                row = reference[m]
                root = matrix(target(c, m))
                largest["root"] = max(largest["root"], float(np.linalg.norm(root - exact(c, m))))
                for key in ("parity", "z", "omitted", "entropy"):
                    largest[key] = max(
                        largest[key], float(np.max(abs(np.subtract(out[key], row[key]))))
                    )
                if m:
                    largest["loss"] = max(
                        largest["loss"], *[abs(row[k] - out[k]) for k in windows(c[0], n, out["j"])]
                    )
            assert (
                largest["root"] < ALLOWANCE
                and max(v for k, v in largest.items() if k != "root") < LRADIUS
            )
            report[c] = dict(**largest, outputs=len(tested["rows"]) - 1)
            print(c, report[c], flush=True)
    return report


def main(generate):
    summary = DATA / "large" / "validation.json"
    if generate:
        save(summary, cross())
    comparison = read(summary)
    assert sum(x["outputs"] for x in comparison.values()) == 731
    for probe in comparison.values():
        assert probe["root"] < ALLOWANCE
        assert all(probe[k] < LRADIUS for k in ("loss", "parity", "z", "omitted", "entropy"))
    # Test the periodic interaction closure directly on all basis words of an 8-spin ring.
    from .large_prep import transfer

    n = 8
    digits = np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)
    spins = 1 - 2 * (digits % 2)
    t = 0.127
    energies = np.sum(
        spins * (np.roll(spins, -1, axis=1) + 0.2 * np.roll(spins, -2, axis=1)), axis=1
    )
    tensor = [np.eye(2).reshape(1, 4, 1)] * n
    direct = matrix(transfer(transfer(tensor, t, False), t, True))
    assert np.max(abs(direct - np.diag(np.exp(t * energies)))) < 1e-12
    for n in (8, 10, 16, 24, 32):
        data = read(metadata(n))
        for suffix, x in data.items():
            assert x["error"] < 1e-4 and x["norm_error"] < 1.0e-10 and x["hermiticity"] < 1e-9
            assert abs(x["partition"] / x["partition_direct"] - 1.0) < 1.0e-8
            if n <= 10:
                assert x["exact_error"] <= x["error"]
            if suffix[0] == "1":
                a, b, c = x["levels"]
                assert (
                    c["root_change"] < b["root_change"]
                    and c["partition_change"] < b["partition_change"]
                )
                assert all(
                    abs(v["partition"] / v["partition_direct"] - 1.0) < 1.0e-8 for v in x["levels"]
                )
                assert c["partition_change"] < 3.0e-5 and c["root_change"] < 2.0e-5
                if n <= 10:
                    assert c["exact_error"] < 1.0e-6 and c["partition_rel"] < 1.0e-6
        if n <= 10:
            continue
        for case in cases(n):
            f = ref_path(case)
            if generate:
                save(f, observe(case))
            records = read(f)
            if len(records["rows"]) > 1:
                obs = observe(case)
                assert records == obs
                for m in {0, 1, min(n // 2, len(records["rows"]) - 1), len(records["rows"]) - 1}:
                    y = target(case, m)
                    assert abs(inner(y, y) - 1) < 1.0e-11
                    assert abs(inner(y, onsite(y)) - records["rows"][m]["parity"]) < 1.0e-10
            else:
                assert records["rows"][0]["radius"] == data[case[-2:]]["error"]
                assert len(records["rows"]) == 1 and records["status"] == "ungraded"
            if generate:
                assert sha(file(case)) == data[case[-2:]]["digest"]
                assert gap(target(case, 0), load(file(case))) < 1.0e-9
        print("Checked", n, "spin inputs and available tensor references", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] == ["generate"])
