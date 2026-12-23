"""Small independent checks for the S120 small-loss experiment."""

import numpy as np

from . import s120


def test_preparation_and_every_proper_marginal():
    n = 6
    terms = s120.spin.terms(n, 0)
    times = np.arange(len(terms)) * 0.03125
    fair, biased = [
        s120.marginal(n, prep, terms, times, 0, n) for prep in ("fair", "biased")
    ]
    assert np.linalg.norm(biased - fair) > 0.03
    for j in range(n):
        keep = np.delete(np.arange(n), j)
        np.testing.assert_allclose(
            s120.reduced(biased, n, keep), s120.reduced(fair, n, keep), atol=1e-14
        )
    for start in (0, 2):
        exact = s120.reduced(biased, n, range(start, start + 4))
        local = s120.marginal(n, "biased", terms, times, start, 4)
        np.testing.assert_allclose(exact, local, atol=1e-14)


def test_quantum_polar_and_full_exterior_procrustes():
    n = 6
    terms = s120.spin.terms(n, 0)
    times = np.full(len(terms), 0.125)
    term = terms[1]
    p = s120.marginal(n, "biased", terms, times, 0, 4)
    gate = s120.fit_gate(p, 0, 4, 0, 4, term, 0.125, "polar")
    assert gate.residual < 1e-12
    for rotation in gate.rotation:
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(16), atol=1e-13)
    full = s120.marginal(n, "biased", terms, times, 0, n)
    post = s120.spin.channel(0.125, term, n)(full, 0)
    a, b = [
        s120.unfold(s120.root_entropy(rho)[0], n, 0, 4) for rho in (full, post)
    ]
    u, _, vt = np.linalg.svd(b @ a.T)
    direct = np.linalg.norm(u @ vt @ a - b)
    np.testing.assert_allclose(s120.optimum(a, b), direct, atol=1e-12)
    assert direct <= np.linalg.norm(gate.act(a[None])[0] - b) + 1e-13


def test_ordinary_cmi_and_loss_comparison():
    n = 6
    terms = s120.spin.terms(n, 0)
    h = 0.125
    constant = np.log(2) + 0.25 * np.log(0.25) + 0.75 * np.log(0.75)
    for idx, term in enumerate(terms):
        rows = [
            s120.one(n, prep, h, h, term, [(4, 4, "polar")], prefix=True)[0]
            for prep in ("fair", "biased")
        ]
        fair, biased = rows
        assert biased["cmi"] >= constant - 1e-13
        assert biased["cmi_post"] >= constant - 1e-13
        assert 0.5 * fair["loss"] - 1e-13 <= biased["loss"]
        assert biased["loss"] <= 1.5 * fair["loss"] + 1e-13
        assert biased["local"] ** 2 <= 1.5 * fair["local"] ** 2 + 1e-13

        # Explicitly build the entire split prefix and recompute all four entropies.
        state = s120.initial(n, "biased")
        for jump in terms:
            state = s120.spin.channel(h, jump, n)(state, 0)
        for jump in terms[:idx]:
            state = s120.spin.channel(h, jump, n)(state, 0)
        start, size, _ = term
        window = set(range(biased["left"], biased["left"] + 4))
        rest = set(range(n)) - set(range(start, start + size))
        for key in ("cmi", "cmi_post"):
            def entropy(region):
                return s120.entropy(s120.reduced(state, n, sorted(region)))

            cmi = entropy(window) + entropy(rest) - entropy(rest & window)
            cmi -= s120.entropy(state)
            np.testing.assert_allclose(cmi, biased[key], atol=1e-13)
            state = s120.spin.channel(h, term, n)(state, 0)


def test_connected_root_is_moving():
    final = s120.evolution(6, "biased", 4, 4, count=3)[-1]
    assert final["motion"] > 0.1
    assert final["error"] < 0.01
    assert final["gates"] == 21
