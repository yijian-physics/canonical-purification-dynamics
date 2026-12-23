"""Independent first-map support diagnostic on the product and parity-biased rings."""

import csv
import sys
from functools import lru_cache
from itertools import product

import numpy as np

from . import lift, optima
from .common import DATA, bond, channel, parse, read
from .large import (
    ALLOWANCE,
    MU,
    PROB,
    _counts,
    _degen,
    _entropy_unscaled,
    _pop,
    ref_path,
    target,
)
from .large_prep import bias, field, gap, normalized
from .spatial import apply_gate

OUT = DATA / "large_windows.csv"


@lru_cache(None)
def active(c, w, parity, acted):
    model, n, j, eta = parse(c)
    assert j == 0.0
    a = 1 if model == "A" else 2
    q = np.diag(_pop(0)[0])
    z = np.diag([1.0, -1.0])
    if a == 2:
        q, z = np.kron(q, q), np.kron(z, z)
    x = (q + eta * parity * MU ** (n - w) * (z @ q)) / (1 + eta * MU**n)
    if acted:
        f = channel(model)
        x = (1 - PROB) * x + PROB * f @ x @ f.T
    d, v = np.linalg.eigh(x)
    assert min(d) > 0
    return (v * np.sqrt(d)) @ v.T, d


def entropy(c, w, acted):
    a = 1 if c[0] == "A" else 2
    r = _counts(w - a, 0)[0]
    return sum(
        _entropy_unscaled(r[i::2], active(c, w, s, acted)[1], _degen(w - a)[i::2])
        for i, s in enumerate((1, -1))
    )


def branch(t, s):
    return np.sqrt((1 + s * MU**t) * 0.5)


def coordinates(c, w, acted):
    """The occupied spectator bases within and outside the window are orthonormal."""
    n = parse(c)[1]
    a = 1 if c[0] == "A" else 2
    return np.column_stack(
        [
            np.concatenate(
                [
                    active(c, n, v * u, acted)[0].ravel() * branch(w - a, u) * branch(n - w, v)
                    for u in (1, -1)
                ]
            )
            for v in (1, -1)
        ]
    )


def full_rows(c, w, before, acted):
    """Expand the selected doubled window only. Keep the two exterior basis vectors."""
    n = parse(c)[1]
    a = 1 if c[0] == "A" else 2
    out = np.zeros((4**w, 2))
    prob = _pop(0)[0]
    for spectator in product((0, 1), repeat=w - a):
        u = (-1) ** sum(spectator)
        amp = np.sqrt(np.prod([prob[t] for t in spectator]))

        def symbols(bits):
            return [np.eye(4)[3 * i] for i in bits]

        for k, v in enumerate((1, -1)):
            z = active(c, n, v * u, acted)[0]
            y = (
                z.reshape((2,) * (2 * a))
                .transpose(*[q for j in range(a) for q in (j, j + a)])
                .ravel()
            )
            piece = np.ones(1)
            for x in symbols(spectator[:before]) + [y] + symbols(spectator[before:]):
                piece = np.kron(piece, x)
            out[:, k] += piece * (amp * branch(n - w, v))
    return out


def fit(c, w, before):
    model, n, _, eta = parse(c)
    a = 1 if model == "A" else 2
    y = normalized(bias(field(n), eta, 1.0e-13))[0]
    win, g, info = lift.predict(y, tuple(range(a)), channel(model), PROB, w, before)
    source, dest = [full_rows(c, w, before, acted) for acted in (False, True)]
    pre = float(np.linalg.norm(g(source) - dest))
    z, meta = apply_gate(y, win, g, 0.0007)
    uncut, tiny = apply_gate(y, win, g, 1.0e-11)
    displacement = gap(uncut, z)
    exact = target(c, 1)
    err = gap(z, exact)
    assert abs(gap(uncut, exact) - pre) < 1e-9 and tiny["movement_bound"] < 1.0e-9
    assert displacement <= meta["movement_bound"] + 1.0e-9
    return dict(
        pre=pre,
        post=err,
        compression=displacement,
        chi=bond(z),
        swaps=meta["swaps"],
        swap_discard=meta["swap_discard"],
        unitarity=info["unitarity"],
        fit=info["fit"],
        conversion=gap(y, target(c, 0)),
    )


def values(c, w):
    n = parse(c)[1]
    gain = entropy(c, n, True) - entropy(c, n, False)
    loss = gain - (entropy(c, w, True) - entropy(c, w, False))
    x, y = [coordinates(c, w, b) for b in (False, True)]
    assert max(abs(np.linalg.norm(t) - 1) for t in (x, y)) < 1.0e-12
    return loss, optima.optimum(x, y)


def records():
    for n in (16, 24, 32):
        for model, bit in product("AB", "01"):
            c = f"{model}{n}-0{bit}"
            a = 1 if model == "A" else 2
            eta = parse(c)[3]
            for w in range(a, n):
                loss, opt = values(c, w)
                for before in range(w - a + 1):
                    extra = fit(c, w, before) if optima.fixed(a, w, before) else {}
                    yield dict(
                        case=c,
                        model=model,
                        n=n,
                        J=0.0,
                        eta=eta,
                        p=PROB,
                        layer=1,
                        m=1,
                        j=0,
                        width=w,
                        before=before,
                        after=w - a - before,
                        left=(-before) % n,
                        omitted=n - 1 - before if w == n - 1 else "",
                        L=loss,
                        optimum=opt,
                        radius=2 * ALLOWANCE,
                        **extra,
                    )


def check():
    with OUT.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == sum(2 * (n - 1) ** 2 for n in (16, 24, 32))
    numfits = 0
    for n in (16, 24, 32):
        for model, bit in product("AB", "01"):
            c = f"{model}{n}-0{bit}"
            a = 1 if model == "A" else 2
            rs = [r for r in rows if r["case"] == c]
            info = read(ref_path(c))["rows"][1]
            assert {int(r["omitted"]) for r in rs if r["omitted"]} == set(range(a, n))
            for w in range(a, n):
                matches = [r for r in rs if int(r["width"]) == w]
                assert {int(r["before"]) for r in matches} == set(range(w - a + 1))
                loss, opt = values(c, w)
                if 3 <= w <= 6:
                    assert abs(info[f"L{w}"] - loss) < 1.0e-9
                for r in matches:
                    assert (
                        abs(loss - float(r["L"])) < 1.0e-9
                        and abs(opt - float(r["optimum"])) < 1.0e-9
                    )
                    assert bool(r["pre"]) == optima.fixed(a, w, int(r["before"]))
                    if r["pre"]:
                        numfits += 1
                        assert float(r["pre"]) + 1.0e-9 >= opt and float(r["conversion"]) < 1.0e-9
                        assert (
                            abs(float(r["post"]) - float(r["pre"]))
                            <= float(r["compression"]) + 1.0e-9
                        )
                        assert float(r["unitarity"]) < 1.0e-10
    # Cross-check the isometry reduction against direct unrestricted polar fits.
    n = 8
    from .common import matrix

    for model, bit in product("AB", "01"):
        c = f"{model}{n}-0{bit}"
        a = 1 if model == "A" else 2
        y, z = [matrix(target(c, i)) for i in (0, 1)]
        for w in range(a, n):
            sites = optima.region(n, -(w - a) // 2, w)
            direct = optima.optimum(optima.unfold(y, sites, n), optima.unfold(z, sites, n))
            assert abs(direct - values(c, w)[1]) < 1e-9
    print("Large first-map windows", len(rows), "placements", numfits, "exact-input fits")


if __name__ == "__main__":
    if "generate" in sys.argv:
        optima.write(OUT, records())
    check()
