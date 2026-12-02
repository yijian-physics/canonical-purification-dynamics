import numpy as np
import pytest
from scipy.linalg import expm
from factor_tdvp.tangent_solver import matrix_to_mpo, tn
from ..coherent import make_fermion
from ..vacuum_spatial_tdvp.spin import energy
from . import control, sector_channel, spin_enclosure, spin


def positive_root(q):
    e, u = np.linalg.eigh((q + q.conj().T) / 2)
    return (u * np.sqrt(np.maximum(0.0, e))) @ u.conj().T


@pytest.mark.parametrize(
    "model,holes", [("pump", False), ("pump", True), ("spin", False)]
)
def test_sector_interval_on_arbitrary_complex_input(model, holes):
    rng = np.random.default_rng(892)
    n = 4
    dim = 2**n
    h = 0.014
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    a /= np.linalg.norm(a)
    q = a @ a.conj().T
    if model == "pump":
        chain = make_fermion(n)
        unit = np.eye(dim**2)
        L = np.column_stack([chain.rhs(col.reshape(dim, dim)).ravel() for col in unit])
        result = (expm(h * L) @ q.ravel()).reshape(dim, dim)
    else:
        result = np.exp(-h * energy(n)) * q
    x = matrix_to_mpo(a, n, 16)
    oracle = positive_root(result)
    for y in (oracle, -oracle, 0.65 * a):
        stored = matrix_to_mpo(y, n, 16)
        v = sector_channel.local(
            model, x, stored, h, degree=2, size_limit=11, holes=holes
        )
        err = np.linalg.norm(y - oracle)
        assert v["lower"] <= err + 1e-8 and err <= v["upper"] + 1e-8
        if model == "spin":
            for cap in (2, 8):
                v = spin_enclosure.local(x, stored, h, block_limit=cap)
                assert v["lower"] <= err + 1e-8 and err <= v["upper"] + 1e-8


def test_checked_path_and_reject_rollback():
    cfg = spin.Config(n=3, cap=4, work=8, opening=0.0001, window=2, target=0.0004)
    roots = list(
        control.evolve("spin", cfg, cfg.target, control.Control(0.02, blocks=(4,)))
    )
    assert roots[-1][0] == cfg.target and all(
        r["upper"] <= 0.02 for _, _, r in roots if r["accepted"]
    )
    reject = list(
        control.evolve(
            "spin", cfg, cfg.target, control.Control(1e-13, blocks=(1,), retries=1)
        )
    )
    assert (
        reject[-1][0] == 0
        and reject[-1][2]["stopped"]
        and reject[-1][1] is reject[0][1]
    )


def test_bounded_shell_and_wrong_sign():
    words, k = sector_channel.sectors(128, 6, 32)
    assert words.shape == (1, 128) and k == 0
    x = spin.initial(spin.Config(n=3))
    neg = tn.add(x, x, alpha=0.0, beta=-1.0)
    row = spin_enclosure.local(x, neg, 1e-6, block_limit=4)
    assert row["lower"] > 1.99


@pytest.mark.parametrize("holes", [True, False])
def test_restricted_pump_keeps_boundary_loss(holes):
    n = 4
    words, k = sector_channel.sectors(n, 2, 11, holes)
    ids = words @ (2 ** np.arange(n - 1, -1, -1))
    u = np.random.default_rng(405).normal(size=(16, 9))
    v = np.random.default_rng(406).normal(size=(16, 9))
    q = (u + 1j * v) @ (u + 1j * v).conj().T
    q /= np.trace(q)
    block = q[np.ix_(ids, ids)]
    if holes:
        small = np.zeros_like(q)
        small[np.ix_(ids, ids)] = block
        q = small
    rhs = make_fermion(n).rhs(q)[np.ix_(ids, ids)]
    actual, _ = sector_channel.pump_channel(block, n, k, holes, 0.01, 1)
    np.testing.assert_allclose(actual, block + 0.01 * rhs, atol=6e-14)


def test_stationary_interval_and_wrong_sign():
    from ..vacuum_spatial_tdvp.observers import _dense_root

    for t in (0.001, 1.0, 8.0):
        target = _dense_root("s120", 4, t)
        for candidate in (target, -target):
            obj = matrix_to_mpo(candidate, 4, 16)
            row = spin_enclosure.stationary(obj, t)
            distance = np.linalg.norm(candidate - target)
            assert row["lower"] - 2e-14 <= distance <= row["upper"] + 2e-14
            if t == 8.0:
                assert row["radius"] < 1e-11


def test_invalid_stationary_interval_cannot_authorize_a_step(monkeypatch):
    monkeypatch.setattr(
        spin_enclosure, "stationary", lambda *_: {"lower": 0.1, "upper": 0.0}
    )
    with pytest.raises(ArithmeticError, match="invalid signed-error interval"):
        control.trial("spin", [], None, 1.0, control.Control(stationary=True))
