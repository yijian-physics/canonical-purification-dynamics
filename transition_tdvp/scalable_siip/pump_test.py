"""Native pump rank opening, projected linear solve and stored-root path tests."""

from itertools import islice

import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix, tn
from transition_tdvp.coherent import make_fermion
from transition_tdvp.scalable_siip.pump import (
    Config,
    evolve,
    force,
    prepare,
    reduced_step,
    step,
)
from transition_tdvp.spcg_galerkin_scaling.charge_frame import make_space
from transition_tdvp.spcg_galerkin_scaling.projected_solver import columns
from transition_tdvp.vacuum_spatial_tdvp.observers import score


def test_opening_charge_includes_final_cut_and_positive_branch():
    model = make_fermion(6)
    for cap in (4, 16):
        c = Config(n=6, cap=cap, work=16)
        x, report = prepare(c, 0.007)
        actual = np.linalg.norm(matrix(x) - model.reference_root(0.007))
        assert actual <= report["opening_signed_upper"] + 4e-13
        assert report["gates"] <= 6 * 5 // 2
        assert x.bond_dimension() <= cap


def test_singular_krylov_projection_and_postcut_receipt():
    c = Config(
        n=3,
        cap=4,
        work=16,
        predictor=False,
        trust=None,
        damp=0,
        iterations=32,
        rtol=1e-9,
    )
    x, _report = prepare(c, 0.3)
    force_mpo, info = force(x, c)
    a = matrix(x)
    y = matrix(force_mpo)
    source = make_fermion(c.n).rhs(a @ a)
    columns_b = columns(make_space(x))
    projected = (columns_b.conj().T @ (a @ y + y @ a - source).ravel()).real
    assert np.isclose(np.linalg.norm(projected), info["stored_residual"], atol=5e-13)
    assert info["krylov_residual"] < 1e-8 * info["projected_rhs"]
    assert abs(np.vdot(a, y)) < 1e-10


def test_trust_reduced_least_squares_and_shrinkage():
    d = np.diag([3.0, 1.0, 0.1])
    b = np.array([1.0, 2.0, 3.0])
    y, active = reduced_step(list(d.T), b, 0.02, 0.7)
    assert active and np.isclose(np.linalg.norm(y), 0.7)
    # First-order condition is parallel with the optimally active ball normal.
    grad = d.T @ (d @ y - b) + 0.02**2 * y
    np.testing.assert_allclose(grad, np.dot(grad, y) / np.dot(y, y) * y, atol=1e-12)
    z, active = reduced_step(list(d.T), b, 0.02, None)
    assert not active
    np.testing.assert_allclose(d.T @ (d @ z - b) + 0.02**2 * z, 0, atol=1e-12)


def test_no_dense_conversion_on_opening_force_or_retraction(monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("expanded Hilbert-space object in production")

    monkeypatch.setattr(tn.MPS, "dense", forbid)
    c = Config(n=12, cap=3, work=4, iterations=1, order=2)
    rows = list(islice(evolve(c, [0.0011]), 3))
    assert [record["kind"] for _, _, record in rows] == ["vacuum", "opening", "smooth"]
    assert rows[-1][0] == 0.0011
    assert rows[-1][1].bond_dimension() <= 3
    n = c.n
    for stage in rows[-1][2]["stages"]:
        assert stage["dimension"] <= 16 * n * c.cap**2
        assert stage["decoded_bond"] <= 6 * c.cap
        assert stage["stored_force_bond"] <= c.work


def test_standalone_proposal_is_transactional():
    c = Config(n=3, cap=4, work=8, order=2)
    t, x, _ = list(islice(evolve(c, [0.0011]), 2))[-1]
    initial = matrix(x).copy()
    a, receipt = step(c, t, x, 0.0001)
    np.testing.assert_allclose(matrix(x), initial, atol=1e-15)
    assert score("pump", 0.0011, a)["signed_upper"] < 1e-6
    assert len(receipt["stages"]) == 2
    with pytest.raises(ValueError):
        step(c, 0, x, 0.0001)


def test_noncommuting_gaussian_channel_and_slater_distance():
    from scipy.integrate import solve_ivp

    from transition_tdvp.scalable_siip.pump import gaussian_train
    from transition_tdvp.scalable_siip.pump_certificate import (
        Gaussian,
        propagate,
        signed_distance,
    )

    rng = np.random.default_rng(91041)
    modes, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    probs = np.array([0.31, 0.72, 0.94])
    witness = Gaussian(modes, np.sqrt(probs), np.sqrt(1 - probs))
    next_witness = propagate(witness, 0.17)

    def root(g):
        x, _ = gaussian_train(g.modes, g.p, g.q, 16)
        return matrix(x)

    x, y = root(witness), root(next_witness)
    model = make_fermion(3)
    rho = (
        solve_ivp(
            lambda t, v: model.rhs(v.reshape(8, 8)).ravel(),
            [0.0, 0.17],
            (x @ x).ravel(),
            atol=3e-14,
            rtol=2e-12,
        )
        .y[:, -1]
        .reshape(8, 8)
    )
    np.testing.assert_allclose(y @ y, rho, atol=2e-12)
    assert signed_distance(witness, next_witness) == pytest.approx(
        np.linalg.norm(x - y), abs=1e-12
    )


def test_gaussian_witness_signed_bound_and_refusal_leave_ledger_unchanged():
    from transition_tdvp.scalable_siip.pump_certificate import Ledger, guarded

    c = Config(n=3, cap=4, work=8)
    x, _ = prepare(c, 0.001)
    old = Ledger.vacuum(c.n)
    _good, receipt = old.propose(0.001, x, 8)
    _bad, flipped = old.propose(0.001, tn.scale(x, -1.0), 8)
    assert old.t == 0 and old.increments == 0
    assert receipt["signed_upper"] < 1e-11 and flipped["signed_upper"] > 1.9999999
    steps = list(
        guarded(
            Config(n=4, cap=2, work=4), [0.001], target=1e-10, witness_work=4, retries=1
        )
    )
    assert len(steps) == 3 and all(t == 0 and y is None for t, y, _ in steps[1:])
    assert all(not r["accepted"] and r["before_ledger"] == 0.0 for _, _, r in steps[1:])


def test_window_reuses_only_a_previously_measured_anchor(monkeypatch):
    from transition_tdvp.scalable_siip.pump_certificate import guarded

    def forbid(*args, **kwargs):
        pytest.fail("expanded Hilbert-space object in guarded production")

    monkeypatch.setattr(tn.MPS, "dense", forbid)
    c = Config(n=10, cap=5, work=6, order=2, iterations=2)
    points = list(
        guarded(
            c, [0.001, 0.00115, 0.0013, 0.0015], 0.1, witness_work=8, anchor_span=0.0004
        )
    )
    assert all(x is not None for _, x, _ in points)
    records = [r for _, _, r in points[1:]]
    assert [r["witness_refreshed"] for r in records] == [True, False, False, True]
    assert [r["anchor_time"] for r in records] == [0.001, 0.001, 0.001, 0.0015]
    assert all(r["signed_upper"] <= 0.1 for r in records)


def test_hybrid_original_projected_source_is_covered():
    from dataclasses import replace

    c = Config(n=4, cap=8, work=16, rtol=1e-6)
    x, _ = prepare(c, 0.2)
    direct, _ = force(x, c)
    approx, log = force(x, replace(c, source_mode="hybrid"))
    assert log["source_method"] == "bounded MPO"
    assert log["source_abs_radius"] < 1e-12
    assert tn.distance(direct, approx) < 1e-9


def test_local_gate_retry_preserves_discard_allowance(monkeypatch):
    from transition_tdvp.scalable_siip.pump import paired_gate

    rng = np.random.default_rng(783)
    gate = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    a = tn.vacuum(4)
    b = tn.vacuum(4)
    a.max_bond = b.max_bond = 2
    a.apply_gate(1, 2, gate)

    def reject(*args, **kwargs):
        raise np.linalg.LinAlgError("local divide-and-conquer driver failed")

    monkeypatch.setattr(np.linalg, "svd", reject)
    paired_gate(b, 1, gate)
    np.testing.assert_allclose(matrix(a), matrix(b), atol=2e-13)
    np.testing.assert_allclose(a.discarded_weights, b.discarded_weights, atol=3e-14)


def test_schmidt_witness_bound_for_a_fitted_nondiagonal_gaussian():
    from transition_tdvp.scalable_siip.pump import gaussian_train
    from transition_tdvp.scalable_siip.pump_certificate import Gaussian, schmidt_witness

    rng = np.random.default_rng(417)
    u, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    p = np.array([0.05, 0.19, 0.53, 0.82, 0.97])
    g = Gaussian(u, np.sqrt(p), np.sqrt(1 - p))
    exact, _ = gaussian_train(g.modes, g.p, g.q, 64)
    for bond in (2, 7, 16):
        result, allowance = schmidt_witness(g, bond)
        assert result.bond_dimension() <= bond
        assert tn.distance(exact, result) <= allowance + 3e-12
    assert tn.distance(exact, result) < 3e-12
