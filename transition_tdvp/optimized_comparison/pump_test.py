"""Targeted pump checks for the newer force source, loss split and strict rollback."""

import numpy as np
from scipy.linalg import expm
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from ..coherent import make_fermion
from ..vacuum_spatial_tdvp.pump_spatial import opening
from .pump import Settings, evolve, physical_source
from .pump_split import hole_energy, loss, propagate
from .pump_strict import Ledger


def test_true_source_and_truncation_allowance():
    rng = np.random.default_rng(73)
    b = rng.normal(size=(16, 16))
    a = b @ b.T
    a /= np.linalg.norm(a)
    x = matrix_to_mpo(a, 4)
    for cap in (4, 16):
        rhs, r = physical_source(x, cap)
        difference = np.linalg.norm(matrix(rhs) - make_fermion(4).rhs(a @ a))
        assert difference < r["source_fro_radius"] + 2e-13
        if cap == 16:
            assert difference < 2e-13


def test_strang_loss_is_spatial_loss_and_refines():
    n = 4
    x = opening(n, 0.001, 16)
    a = matrix(x)
    model = make_fermion(n)
    operator = sum(d.toarray() for _, d in model._jumps)
    np.testing.assert_allclose(matrix(hole_energy(n)), operator, atol=2e-14)
    np.testing.assert_allclose(
        matrix(loss(x, 16)), -0.25 * (operator @ a + a @ operator), atol=2e-14
    )
    before = []
    for h in (0.25, 0.125, 0.0625):
        e = expm(-h * operator / 4)
        before.append(np.linalg.norm(matrix(propagate(x, h, 16)) - e @ a @ e))
    assert before[0] > 6 * before[1] and before[1] > 6 * before[2]


def test_strict_rejection_preserves_stored_ledger_and_factor():
    n = 2
    x = tn.vacuum(n)
    c = Ledger(n, 1e-14, "active", 4)
    retained = c.factor
    assert not c.propose(0.0, x, 0.001, x, "opening", [])
    assert c.ledger.time == 0 and c.absolute == 0 and c.factor is retained


def test_both_physical_backend_paths_start_from_vacuum_and_open_once():
    for arm in ("S-PCG", "S-II-P"):
        c = Settings(
            arm=arm,
            n=2,
            cap=4,
            work=4,
            mesh=0.08,
            stop=0.002,
            iterations=3,
            full_source=True,
        )
        rows = list(evolve(c, [0.0, 0.001, 0.002]))
        assert [q["kind"] for _, _, q in rows].count("opening") == 1
        assert rows[0][0] == 0.0 and rows[-1][0] == 0.002
        assert all(len(q["stages"]) == 4 for _, _, q in rows[2:])
        for t, x, q in rows:
            assert np.linalg.norm(matrix(x) - make_fermion(2).reference_root(t)) < 2e-5


def test_resumed_assisted_path_and_positive_shift():
    cfg = Settings(arm="S-PCG", n=2, cap=4, work=4, stop=0.01, positive_shift=True)
    full = list(evolve(cfg, [0.001, 0.01]))
    t, x, receipt = full[3]
    resumed = list(
        evolve(cfg, [0.001, 0.01], resume=(t, x, receipt["cap"], receipt["step"]))
    )
    assert tn.distance(full[-1][1], resumed[-1][1]) < 1e-13
    assert all(s["force"]["positive_range"] for _, _, r in full for s in r["stages"])


def test_relative_defect_requires_a_nonzero_source_lower_bound():
    from .pump_runs import defect_summary

    def stage(radius):
        return {
            "source_fro_radius": radius,
            "force": {
                "source_norm": 1.0,
                "full_residual": 0.1,
                "shift": 1e-8,
                "curvature_failure": False,
            },
        }

    good = defect_summary([stage(0.2)])
    assert np.isclose(good["max_full_relative_upper"], 0.3 / 0.8)
    uncertain = defect_summary([stage(0.2), stage(2.0)])
    assert (
        uncertain["max_full_relative_upper"] is None
        and uncertain["unresolved_relative_stages"] == 1
    )


def test_native_updates_do_not_read_independent_observers(monkeypatch):
    from .. import coherent
    from ..vacuum_spatial_tdvp import observers
    from ..coherent_long_time.pump import PumpRoot

    def forbidden(*args, **kwargs):
        raise AssertionError("independent trajectory read inside physical update")

    monkeypatch.setattr(coherent.OpenFermionChain, "reference_root", forbidden)
    monkeypatch.setattr(observers, "score", forbidden)
    monkeypatch.setattr(observers, "_dense_root", forbidden)
    monkeypatch.setattr(PumpRoot, "advance", forbidden)
    for arm in ("S-PCG", "S-II-P"):
        cfg = Settings(n=2, arm=arm, cap=4, work=4, stop=0.002, split=True)
        assert list(evolve(cfg, [0.002]))[-1][0] == 0.002
