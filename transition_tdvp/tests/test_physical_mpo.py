import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from transition_tdvp.physical_mpo import MPOCheckpoint, davidson_interval
from transition_tdvp.physical_mpo_check import check, one_walker
from transition_tdvp.swssb import SWSSBModel


def test_root_only_walker_with_dense_paths_disabled(monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError("Dense evolution or export")

    monkeypatch.setattr(tn.MPS, "dense", forbid)
    monkeypatch.setattr(SWSSBModel, "rhs", forbid)
    monkeypatch.setattr(SWSSBModel, "reference", forbid)
    coarse, fine = check(), check(dt=.125)
    assert coarse["status"] == "accepted" and coarse["reached"] == coarse["dt"]
    assert coarse["force_status"] == ["converged", "converged"]
    assert 0 < fine["cp_error"] < .2 * coarse["cp_error"]


def test_unresolved_force_keeps_entire_checkpoint():
    ket = matrix_to_mpo(np.diag([1., 0.]), 1)
    checkpoint = MPOCheckpoint(0., ket, ket)
    def gain(rho):
        return matrix_to_mpo(np.diag([-1., 1.])*matrix(rho)[0, 0], 1)
    final, info = davidson_interval(checkpoint, gain, .01, 1)
    assert final is checkpoint and info["status"] == "force_unresolved"
    assert info["force"][0]["residual_abs"] > .9


def test_midpoint_opening_restarts_from_original_root():
    initial = matrix_to_mpo(np.diag([1., 0.]), 1)
    checkpoint = MPOCheckpoint(.2, initial, initial)
    calls = []
    def open_second_half(start, generator, dt, chi, stage, time):
        calls.append(time)
        if time == start.time:
            return None
        # An externally scheduled jump switches on at the midpoint.
        p = -np.expm1(-dt/2)
        weights = np.array([1.-p, p])
        assert start is checkpoint
        return (matrix_to_mpo(np.diag(np.sqrt(weights)), 1),
                matrix_to_mpo(np.diag(weights**.25), 1), {"probability": p})
    result, info = davidson_interval(checkpoint, lambda rho: tn.scale(rho, 0), .1, 1,
                                     opening=open_second_half)
    assert info["status"] == "opening" and calls == [.2, .25]
    np.testing.assert_allclose(matrix(result.witness)**2, matrix(result.root), atol=1e-15)


def test_witness_is_advisory_on_smooth_steps():
    p = np.array([.2, .3, .5])
    initial = MPOCheckpoint(0., one_walker(np.sqrt(p)), one_walker(p*0))
    final, audit = davidson_interval(initial, lambda rho: tn.scale(rho, 0.), .1, 4,
                                     witness_updates=0)
    assert audit["status"] == "accepted" and final.time == .1
    assert not audit["positivity_within_tolerance"]
    assert tn.distance(final.root, initial.root) < 1e-12


def test_projected_interval_checks_opening_and_then_uses_two_tangent_solves():
    from transition_tdvp.physical_mpo import finite_chain_opening, projected_interval

    class Pump:
        jump = np.array([[0., 0.], [1., 0.]])

        def rhs(self, rho):
            value = self.jump.T @ self.jump
            return self.jump @ rho @ self.jump.T - (value @ rho + rho @ value) / 2

    pump = Pump()
    x = tn.vacuum(1)
    checkpoint = MPOCheckpoint(.2, x, x)
    def rhs(rho):
        return matrix_to_mpo(pump.rhs(matrix(rho)), 1)

    options = dict(opening=finite_chain_opening(pump), rtol=1e-9)
    opened, first = projected_interval(checkpoint, rhs, .02, 1, **options)
    assert first["status"] == "opening" and first["opening"]["old_witness_ties"] == 1
    final, second = projected_interval(opened, rhs, .001, 1, **options)
    assert second["status"] == "accepted" and len(second["force"]) == 2
    assert second["witness"]["updates"] >= 1
    exact = np.diag(np.sqrt([np.exp(-.021), -np.expm1(-.021)]))
    np.testing.assert_allclose(matrix(final.root), exact, atol=2e-6)


def test_projected_interval_at_32_sites_with_dense_export_disabled(monkeypatch):
    from transition_tdvp.physical_mpo import projected_interval
    from factor_tdvp.tangent_solver import mpo

    def forbid(*args, **kwargs):
        raise AssertionError("exponential export")

    monkeypatch.setattr(tn.MPS, "dense", forbid)
    n = 32
    def product(first):
        value = tn.vacuum(n)
        value.tensors[0] = np.diag(first).reshape(1, 4, 1)
        return value

    x = product(np.sqrt([.6, .4]))
    h = product(np.power([.6, .4], .25))
    def flip_first(square):
        # A flip on the first site preserves the two-dimensional support.
        core = square.tensors[0]
        flipped = tn.scale(square, 1.)
        flipped.tensors[0] = np.einsum("st,atr->asr", np.kron(mpo.X, mpo.X), core)
        return tn.add(flipped, square, beta=-1.)

    checked = []
    def invariant_support(checkpoint, rhs, dt, chi, stage, time):
        checked.append(time)
        return None

    final, info = projected_interval(MPOCheckpoint(0., x, h), flip_first, .01, 2,
                                     rtol=1e-8, opening=invariant_support)
    assert info["status"] == "accepted" and checked == [0., .005]
    assert info["witness"]["updates"] >= 1
    p = .5 + .1*np.exp(-.02)
    assert tn.distance(final.root, product(np.sqrt([p, 1-p]))) < 1e-6
