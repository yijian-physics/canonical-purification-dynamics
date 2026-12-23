"""Offline checks of both undriven long-chain observers."""

import numpy as np

from ..adaptive_spatial_siip.crossing_reference import matrix
from ..dynamical_markov import reference as ref
from ..dynamical_markov.spatial_reference import chain_distance
from ..rank_controlled_siip.reference import basis
from ..unified_four_regimes.independent import entropy, spectrum
from .config import OUT, WEAK, save, split
from .extended import EarlyObserver, Observer, _join

norm = np.linalg.norm


def test_zero_and_half():
    for obs in (Observer(9, 0.0, ref.TC), EarlyObserver(9, 0.5, 0.01, block=2)):
        assert not any(obs.step(0, 0).values())
        for j in range(0, 8, 2):
            obs.step(j, 0.5)
        for j in range(0, 8, 2):
            assert not any(obs.step(j, 0.5).values())


def test_signed_score():
    for obs in (Observer(15, 0.0, 0.01), EarlyObserver(15, 0.5, 0.01)):
        y = obs.export()
        e, d = obs.score(y)
        assert e + d + 2e-6 < 0.01
        assert obs.score([-y[0]] + y[1:])[0] > 1.99
        y[0] *= 2j
        assert abs(obs.score(y)[0] - np.sqrt(5)) < 1e-4
        assert obs.score(obs.export()) == (e, d)


def _target(obs):
    return obs.y if isinstance(obs, Observer) else basis.embed(_join(obs.roots))


def dense(v, t, block):
    # Use the full physical sparse generator, even for V=0. At V=.5 deliberately
    # cut inside a nine-spin system, including adjacent cuts for block=1.
    n = 9
    obs = Observer(n, v, t) if v == 0 else EarlyObserver(n, v, t, block)
    rho = ref.physical(n, v, t)
    q = WEAK if t == 0.01 else 0.5
    y = obs.export()
    diff, cmis, changes = [], [], []
    vec = getattr(obs, "delta", 0.0)
    a, h = spectrum(rho)

    def check():
        e, d = obs.score(y)
        diff.append(float(norm(matrix(_target(obs)) - a)))
        assert diff[-1] < d + 2e-6
        assert abs(e - norm(matrix(y) - a)) < d + 2e-6

    check()
    for j in range(0, 8, 2):
        out = obs.step(j, q)
        bits = np.arange(512) ^ (5 << (6 - j))
        b = (1 - q) * rho + q * rho[np.ix_(bits, bits)]
        a, hn = spectrum(b)
        check()
        changes.append(abs(float(norm(b - rho)) - out["change"]))
        assert changes[-1] < 4 * q * vec + 1e-10
        sites = {j, j + 2}
        env = set(range(n)) - sites
        e0, e1 = entropy(rho, env), entropy(b, env)
        for w in range(3, 7):
            left = min(max(0, j - (w - 3) // 2), n - w)
            window = set(range(left, left + w))
            before = entropy(rho, window) + e0 - entropy(rho, window - sites) - h
            after = entropy(b, window) + e1 - entropy(b, window - sites) - hn
            cmis.append(abs(before - after - out[f"L{w}"]))
            assert cmis[-1] < out[f"e{w}"] + 1e-12
        rho, h = b, hn
    return {
        "n": n,
        "v": v,
        "t": t,
        "block": block,
        "max_root_gap": max(diff),
        "max_cmi_gap": max(cmis),
        "max_change_gap": max(changes),
        "vector_radius": vec,
    }


def overlap(n):
    """Compare with a coupled Chebyshev propagator and dense independent root."""
    obs = EarlyObserver(n, 0.5, 0.01)
    m = n // 2
    all_cells = basis.density(m, 0.01, 0.5)
    rows = []
    prev = 0
    for r in [0, 1, 2, 5]:
        for _ in range(r - prev):
            for j in range(0, n - 2, 2):
                obs.step(j, WEAK)
        x = basis.bath(all_cells, [(1 - (1 - 2 * WEAK) ** r) / 2] * m)
        # Complete contraction of the block root TT in Hilbert-Schmidt coordinates.
        z = np.ones((1, 1))
        for c in _join(obs.roots):
            z = (z @ c.reshape(len(c), -1)).reshape(-1, c.shape[-1])
        gap = float(norm(z.reshape(x.shape) - basis.principal(x)))
        _, rad = obs.score(obs.export())
        assert gap < rad
        rows.append({"n": n, "layers": r, "root_gap": gap, "radius": rad})
        prev = r
    return rows


def long_check(n):
    obs = EarlyObserver(n, 0.5, 0.01)
    smaller = EarlyObserver(n, 0.5, 0.01, block=3)
    y = obs.export()
    e, d = obs.score(y)
    assert e + d + 2e-6 < 0.01
    losses, uppers = [], []
    for j in range(0, n - 2, 2):
        a, b = obs.step(j, WEAK), smaller.step(j, WEAK)
        uppers.append(a["L4"] + a["e4"])
        for w in range(3, 7):
            losses.append(abs(a[f"L{w}"] - b[f"L{w}"]))
            assert losses[-1] < a[f"e{w}"] + b[f"e{w}"]
    gap, rad = obs.score(_target(smaller))
    both = rad + smaller.score(y)[1]
    assert gap < both
    assert max(uppers) < 1e-4
    return {
        "n": n,
        "input_error": e,
        "input_radius": d,
        "vector_radius": obs.delta,
        "max_L4_upper": max(uppers),
        "block3_vs_4_loss_gap": max(losses),
        "block3_vs_4_final_gap": gap,
        "combined_radius": both,
    }


def composition():
    rows = []
    for t in (0.01, ref.TC):
        for target in (WEAK, 0.49):
            obs = Observer(65, 0.0, t)
            short = Observer(65, 0.0, t)
            for j in range(0, 64, 2):
                short.step(j, target)
            q = split(target, 5)
            for _ in range(5):
                for j in range(0, 64, 2):
                    obs.step(j, q)
            gap = chain_distance(obs.y, short.y)
            assert gap < 1e-10
            rows.append({"n": 65, "t": t, "target": target, "q": q, "depth": 5, "root_gap": gap})
    return rows


def main():
    assert __debug__
    test_zero_and_half()
    test_signed_score()
    results = {
        "idempotence": True,
        "signed": True,
        "dense": [],
        "coupled": [],
        "large": [],
        "endpoint": composition(),
    }
    for args in ((0.0, 0.01, None), (0.0, ref.TC, None), (0.5, 0.01, 1), (0.5, 0.01, 2)):
        results["dense"].append(dense(*args))
        print(results["dense"][-1], flush=True)
    for n in (11, 13):
        rows = overlap(n)
        results["coupled"].extend(rows)
        print(rows, flush=True)
    for n in (15, 17, 25, 33, 65):
        results["large"].append(long_check(n))
        print(results["large"][-1], flush=True)
    save(OUT / "extended_checks.json", results)


if __name__ == "__main__":
    main()
