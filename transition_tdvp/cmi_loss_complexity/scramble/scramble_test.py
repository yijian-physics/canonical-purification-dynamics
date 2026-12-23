import numpy as np
from .physics import CASES, br, conjugate, make, sequence, haar, tn
from .extend import Exterior
from .run import swap, cuts, trials, tt
from .span import diagnose


def test_gate_location_and_complex_basis():
    rng = np.random.default_rng(1721)
    x = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    gate = haar(rng)
    full = np.kron(np.kron(np.eye(2), gate), np.eye(2))
    np.testing.assert_allclose(conjugate(x, 1, gate), full @ x @ full.conj().T, atol=1e-12)
    for c in CASES:
        f = make(c)
        for mode in ("change", "preserve"):
            regs = [set(range(f.j, f.j + 2)), set(range(f.n // 2 - f.w // 2, f.n // 2 + f.w // 2))]
            for layer in sequence(c, mode, 930):
                used = set()
                for i, u in layer:
                    pair = {i, i + 1}
                    assert not pair & (regs[0] | used)
                    assert len(pair & regs[1]) in (0, 2)
                    if mode == "preserve":
                        assert pair.isdisjoint(range(f.n // 2 - f.r // 2, f.n // 2 + f.r // 2))
                    used.update(pair)


def test_spectators_and_geometry():
    a, b = swap()
    assert abs(a["loss"] - b["loss"]) < 1e-12
    assert abs(a["optimum"] - 6.063e-5) < 1e-8
    assert abs(a["fitted"] - 0.00064085) < 1e-7 and abs(b["fitted"] - 0.02281858) < 1e-7


def test_zero_loss_extension():
    a, b, *_ = diagnose()
    assert a["missing"] > 0.115 and a["active"] < 1e-8
    assert b["outside"] < 1e-10 and b["rank"] == 16


def test_cuts_and_exterior():
    f = Exterior()
    rng = np.random.default_rng(4202)
    for k in range(4):
        f.layer(rng, k)
    assert f.export() < 1e-11
    assert f.window_error < 1e-10
    summary = list(cuts(f.raw, "input"))
    assert all(abs(r["norm"] - 1) < 1e-11 for r in summary)
    assert max(r["r001"] for r in summary) > 4
    _, _, stats = trials("v2", f.raw, 2)
    assert stats["query_r"] == 6 and stats["w"] == 4
    assert f.geometry(4)["optimum"] < 1e-7


def test_bridge_against_dense_reference():
    f = make("bridge_low", 0)
    f.export()
    z = tt(f.target(br.S)).dense()
    out = tn.to_matrix(z, 10)
    x = np.kron(*f.x)
    idx = np.arange(1024) ^ 48
    expected = br.WEIGHTS[0] * x + br.WEIGHTS[1] * x[np.ix_(idx, idx)]
    assert np.linalg.norm(expected - out) < 1e-11
    assert abs(f.geometry(4)["optimum"] - br.optimum(f.x[0], 5, 2, check=True)) < 1e-8
