import numpy as np
import pytest
from factor_tdvp.tangent_solver import tn, matrix, matrix_to_mpo
from ..dynamical_markov.lift import Op
from ..local_lift_comparison import core
from ..cmi_loss_lift.s120 import reduced, unfold
from .solver import Adaptive, Policy, fit, physical, block, marginal, defect


def state(n, k):
    rng = np.random.default_rng(k)
    a = rng.normal(size=(2**n, k)) + 1j * rng.normal(size=(2**n, k))
    y = a @ a.conj().T
    return y / np.linalg.norm(y)


@pytest.mark.parametrize("k", [1, 3, 128])
def test_contraction_and_gate(k):
    n = 7
    y = state(n, k)
    run = Adaptive(n, Policy(cap=128, cut=0), matrix_to_mpo(y, n, 128))
    for start, r in [(0, 3), (2, 3), (2, 4), (4, 3), (1, 5)]:
        run.y.move_center(start + 1)
        a = physical(run.y, start, r)
        target = reduced(y @ y, n, range(start, start + r))
        np.testing.assert_allclose(a, target, atol=3e-13)
        np.testing.assert_allclose(
            marginal(block(run.y, start, r), r, True), target.conj(), atol=3e-13
        )
    for j in [2, 0, 4]:
        before = matrix(run.y)
        i, w, g, cut = run.step(Op("mix", j, 3, 0.15))
        q = run.history[-1]
        assert len(q["queries"]) >= 2 and q["r"] < n
        assert all(
            q["off"] <= k["off"] <= k["left"]
            and k["left"] + k["w"] <= k["off"] + k["r"] <= q["off"] + q["r"]
            for k in q["queries"]
        )
        np.testing.assert_allclose(
            unfold(matrix(run.y), n, i, w), g.act(unfold(before, n, i, w)[None])[0], atol=2e-12
        )
        assert q["post"] == pytest.approx(q["check"], abs=2e-12)


def test_complex_rotation_and_cut():
    y = state(5, 6)
    run = Adaptive(5, Policy(cap=3), matrix_to_mpo(y, 5, 16))
    u = np.linalg.qr(state(2, 4))[0]
    a = np.kron(np.kron(np.eye(2), u), np.eye(4))
    run.coherent(1, 2, u)
    assert np.linalg.norm(matrix(run.y) - a @ y @ a.conj().T) == pytest.approx(
        run.history[-1]["displacement"], abs=2e-12
    )
    with pytest.raises(ArithmeticError):
        run.coherent(1, 2, u * 2)
    with pytest.raises(ValueError):
        run.update(0, 5, lambda x, j: x)


def test_locality_same_marginal():
    x = Adaptive(12)
    y = Adaptive(12)
    y.coherent(11, 1, np.array([[0.0, 1.0], [1.0, 0.0]]))
    for op in (Op("mix", 2, 2, 0.01), Op("mix", 3, 2, 0.004)):
        _, _, a, _ = x.step(op)
        _, _, b, _ = y.step(op)
        np.testing.assert_allclose(a.rotation, b.rotation, atol=1e-12)
    assert x.bill()["max_fit"] <= 6


def test_fast_fit():
    a = state(4, 16)
    b = state(4, 15)
    u, *_ = fit(a @ a, b @ b, 1, 2)
    v = core.fit(a @ a, b @ b, 1, 2)
    assert defect(u) < 1e-10
    assert u.residual == pytest.approx(v.residual, abs=1e-10)
