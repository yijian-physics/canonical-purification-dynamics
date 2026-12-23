"""Offline cross-checks for the interacting undriven observer."""

import json
import math

import numpy as np

from ..dynamical_markov import reference as spin
from ..rank_controlled_siip.reference import basis
from ..study_b_prepared_siip.large import geometry
from ..unified_four_regimes.independent import entropy
from . import compact, driven
from .config import DEPTH, HERE, OUT, WEAK, save, split

norm = np.linalg.norm


def dense(x):
    """No TT truncation. Used only on short chains."""
    return geometry.marginal(basis.to_physical(x), 0, 2 * x.ndim + 1)


def test_signed_score():
    obs = compact.Observer(9, 0.5, 0.01)
    a = obs.export()
    y = dense(obs.root)
    rng = np.random.default_rng(20261221)
    r = [1, 3, 7, 5, 6, 4, 3, 3, 2, 1]
    random = [
        rng.normal(size=(i, 4, j)) + 1j * rng.normal(size=(i, 4, j)) for i, j in zip(r, r[1:])
    ]
    random[0] /= norm(driven.matrix(random))
    for mpo in [a, [-a[0]] + a[1:], [2.5j * a[0]] + a[1:], random]:
        direct = norm(driven.matrix(mpo) - y)
        assert abs(obs.score(mpo)[0] - direct) < 1e-9
    assert obs.score([-a[0]] + a[1:])[0] > 1.99


def test_idempotence():
    obs = compact.Observer(9, 0.5, math.log(2))
    for j in range(0, 8, 2):
        obs.step(j, 0.5)
    rho = dense(obs.x)
    assert norm(spin.bath_layer(rho, 0.5) - rho) < 1e-12
    root = obs.root.copy()
    for j in range(0, 8, 2):
        assert not any(obs.step(j, 0.5).values())
    assert np.array_equal(root, obs.root)


def composition():
    """Sequential maps versus one direct full-spin channel per cell at the target."""
    rows = []
    for target in [WEAK, 0.49]:
        ideal = spin.bath_layer(spin.rho(9, 0.5, 0.01), target)
        for depth in DEPTH:
            obs = compact.Observer(9, 0.5, 0.01)
            q = split(target, depth)
            for _ in range(depth):
                for j in range(0, 8, 2):
                    obs.step(j, q)
            gap = float(norm(dense(obs.x) - ideal))
            assert gap < 1e-11
            rows.append({"target": target, "depth": depth, "q": q, "density_gap": gap})
    return rows


def explicit_cmi(rho, j, w):
    sites = {j, j + 2}
    left = min(max(0, j - (w - 3) // 2), 9 - w)
    window = set(range(left, left + w))
    return (
        entropy(rho, window)
        + entropy(rho, set(range(9)) - sites)
        - entropy(rho, window - sites)
        - entropy(rho, set(range(9)))
    )


def check(n, t):
    v = 0.5
    cold = t == 0.01
    q = WEAK if cold else 0.5
    obs = compact.Observer(n, v, t)
    x = basis.density(obs.m, t, v)
    cheb = float(norm(x - obs.x))
    assert cheb < 1e-11
    archive = HERE.parent / f"study_b_prepared_siip/large/data/n{n}v0.5k{1 if cold else 6}.json"
    old = json.loads(archive.read_text())["maps"] if archive.exists() else None
    source = obs.export()
    gap, radius = obs.score(source)
    assert gap <= sum(obs.export_info.values()) + 2e-6
    out = {
        "n": n,
        "t": t,
        "q": q,
        "initial_chebyshev_gap": cheb,
        "initial_distance": gap,
        "export": obs.export_info,
        "density_tt_gap": obs.cut,
    }
    roots, cmi, scores, explicit, archived, err = [], [], [], [], [], []
    radii = [radius]
    if n <= 11:
        sector = driven.Observer(n, v, t)
        roots.append(float(norm(dense(obs.root)[sector.ix] - sector.root)))
        scores.append(abs(gap - sector.score(source)[0]))
    for j in range(0, n - 2, 2):
        if n == 9:
            before = dense(obs.x)
        data = obs.step(j, q)
        radii.append(obs.radius)
        for w in range(3, 7):
            err.append(data[f"e{w}"])
            if old and w in (4, 6):
                archived.append(abs(data[f"L{w}"] - old[j // 2][f"L{w}"]))
        if n <= 11:
            ref = sector.step(j, q)
            assert abs(data["change"] - ref["change"]) < 1e-11
            assert norm(dense(obs.x)[sector.ix] - sector.rho) < 1e-11
            roots.append(float(norm(dense(obs.root)[sector.ix] - sector.root)))
            scores.append(abs(obs.score(source)[0] - sector.score(source)[0]))
            cmi.extend(abs(data[f"L{w}"] - ref[f"L{w}"]) for w in range(3, 7))
        if n == 9:
            after = dense(obs.x)
            for w in range(3, 7):
                loss = explicit_cmi(before, j, w) - explicit_cmi(after, j, w)
                explicit.append(abs(loss - data[f"L{w}"]))
    final = basis.bath(x, [q] * obs.m)
    out.update(
        final_density_gap=float(norm(final - obs.x)),
        final_root_gap=float(norm(basis.principal(final) - obs.root)),
        max_radius=max(radii),
        max_cmi_radius=max(err),
    )
    assert out["final_density_gap"] < 1e-11 and out["final_root_gap"] < 2e-6
    assert max(radii) < 2e-6 and max(err) < 1e-6
    for key, values, tol in [
        ("sector_root", roots, 2e-6),
        ("sector_score", scores, 2e-6),
        ("sector_loss", cmi, 1e-10),
        ("explicit_cmi", explicit, 1e-10),
        ("study_b_loss", archived, 1e-10),
    ]:
        if values:
            out[f"max_{key}_gap"] = max(values)
            assert max(values) < tol
    return out


def main():
    assert __debug__
    test_signed_score()
    test_idempotence()
    pairs = []
    for n in (9, 11, 13):
        for t in (0.01, math.log(2)):
            row = check(n, t)
            pairs.append(row)
            print(row, flush=True)
    output = {
        "signed_score": True,
        "idempotence": True,
        "checks": pairs,
        "composition": composition(),
    }
    save(OUT / "compact_checks.json", output)


if __name__ == "__main__":
    main()
