"""Independent dense sign, complexity, support and audit regressions."""

import json
import numpy as np
import pytest

from . import run as sim
from .audit import validate


def test_complexity_against_dense_spectra():
    rng = np.random.default_rng(5743)
    z = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    v = sim.tn.to_interleaved(z / np.linalg.norm(z), 4)
    target = []
    for k in range(1, 4):
        s = np.linalg.svd(v.reshape(4**k, -1), compute_uv=False)
        p = s**2
        ranks = [
            next(i for i in range(1, len(p) + 1) if p[i:].sum() <= eps**2)
            for eps in [1.0e-2, 1.0e-6]
        ]
        target.append([*ranks, -p @ np.log(p)])
    scores = sim.complexity(sim.matrix_to_mpo(z, 4).tensors)
    np.testing.assert_allclose(scores, np.max(target, axis=0), atol=1.0e-11)


def test_dense_join_and_signed_guard():
    rng = np.random.default_rng(193)
    x = np.zeros((8, 4), complex)
    x[[0, 3, 5, 6]] = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = x @ x.conj().T / np.linalg.norm(x) ** 2
    root = sim.ref.root(rho)
    exact = sim.matrix_to_mpo(root, 3).tensors
    z = sim._target(exact, sim.bridge.S)
    incoming = np.kron(rho, rho)
    y = sim.ref.root(sim.bridge.channel(incoming, 3))
    np.testing.assert_allclose(sim.matrix(sim.tt(z)), y, atol=1.0e-8)
    z[0] = -z[0]
    scored = sim.score([(0.0, exact * 2), (sim.bridge.S, z)], exact, 4.0e-6)
    assert scored["upper"] == pytest.approx(2.000004, abs=1.0e-10)
    assert scored["first"] == sim.bridge.S


@pytest.mark.parametrize("p", [0.0, 0.50])
def test_cold_certificate_and_common_input(p):
    a, x, y, _ = sim.prepare(5, 2, 0.01, p)
    assert np.linalg.norm(sim.matrix(sim.tt(y)) - np.kron(x, x)) < 1.0e-8
    field, exact, _ = sim.reference(a, x, y, 5)
    h = sim.digest([(0.0, y)])
    for arm in sim.KEYS:
        path, info, gate, _, policy, _ = sim.solve(arm, y)
        assert h == sim.digest([(0.0, y)]) == sim.digest([path[0]])
        assert policy == sim.hashed(sim.policy(arm))
        r = sim.score(path, exact, 4.0e-6)
        if arm == "V2":
            assert (r["upper"] < 0.01) == (p == 0)
            active = sim.fresh_gate(x, a, 5, info, gate)
            assert abs(r["last"] - active["before_cut"]) <= info["displacement"] + 1.0e-7
        else:
            assert info["backend"] == "orbit" and r["upper"] < 0.01
            assert field["loss4"] == pytest.approx(
                sim.bridge.ENT if p else 0.00000515869, abs=1.0e-8
            )


def test_rejected_query_is_audited():
    r = sim.load_rows(sim.DATA / "grid.csv.gz")[0]
    assert r["arm"] == "V2" and r["w"] == "2" and r["r"] == "6"
    queries = json.loads(r["queries"])
    queries[-1]["r"] = 7
    r["queries"] = json.dumps(queries)
    with pytest.raises(AssertionError):
        validate(r, 0, "V2", -1, sim.manifest())
