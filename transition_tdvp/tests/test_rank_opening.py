import json

import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from transition_tdvp.coherent import make_fermion, make_s120
from transition_tdvp.rank_opening import branch_scores, opening_probe, opening_step, select_opening_signs


class DrivenSpin:
    """Hamiltonian rotation takes |0> outside itself before dephasing can mix it."""
    h = np.array([[0., 1j], [-1j, 0.]])
    z = np.diag([1., -1.])

    def __init__(self, dephase):
        self.dephase = dephase

    def rhs(self, square):
        return -1j*(self.h @ square - square @ self.h) + self.dephase*(self.z @ square @ self.z-square)


def test_mixed_signs_and_old_witness_tie():
    u = np.array([[1.,1j],[1j,1.]]) / np.sqrt(2.)
    trial = np.array([-.6, -.8])
    old_h = np.outer(u[:, 0], u[:, 0].conj()) * np.sqrt(.6)
    selected, ties = select_opening_signs(trial, u, old_h, 1e-14)
    np.testing.assert_allclose(selected, [.6, .8])
    np.testing.assert_equal(ties, [False, True])
    h = old_h + np.outer(u[:, 1], u[:, 1].conj()) * np.sqrt(.8)
    signed = np.array([.6,-.8])
    selected, ties = select_opening_signs(signed, u, h, 1e-14)
    np.testing.assert_allclose(selected, [.6,.8])
    assert not np.any(ties)
    gap = branch_scores(signed**2, u, h)[1]
    dist = np.linalg.norm((u*signed)@u.conj().T - h@h.conj().T)
    np.testing.assert_allclose(dist**2, gap)


def test_delayed_noise_after_support_rotation():
    x = tn.vacuum(1)
    assert not opening_probe(DrivenSpin(0), x, dt=.1)['trigger']
    model = DrivenSpin(.8)
    assert not opening_probe(model, x)['trigger']
    event = opening_probe(model, x, dt=.1)
    assert event['reason'] == 'delayed' and event['trigger']
    assert event['delayed_root_tail'] > .01
    x1, _, audit = opening_step(model, x, None, .1, 1, probe=event)
    assert audit['rank_finite_channel'] == 2 and np.linalg.eigvalsh(matrix(x1))[0] > .01


def test_later_opening_uses_stored_root_and_kraus_factors():
    class Loss:
        def rhs(self, a):
            j = np.array([[0., 1.], [0., 0.]])
            n = j.T @ j
            return j @ a @ j.T - .5*(n@a+a@n)

        def opening_kraus(self, dt):
            return (np.diag([1., np.exp(-dt/2)]),
                    np.array([[0., np.sqrt(-np.expm1(-dt))], [0., 0.]]))

    # The first generator closes on the one-dimensional support. A switched
    # channel opens it later. No model.initial_density or oracle is available.
    x = matrix_to_mpo(np.diag([0.,1.]), 1)
    stationary = DrivenSpin(0.)
    stationary.h = np.diag([.2,1.])
    assert not opening_probe(stationary, x, dt=.1)['trigger']
    switched = Loss()
    p = opening_probe(switched, x, dt=.04)
    assert p['reason'] == 'first_order' and p['trigger']
    new_x, h, audit = opening_step(switched, x, x, .04, 1, probe=p)
    ref = np.sqrt([-np.expm1(-.04), np.exp(-.04)])
    np.testing.assert_allclose(matrix(new_x), np.diag(ref), atol=1e-13)
    assert audit['old_witness_ties'] == 1 and audit['principal_tie_fallback'] == 0
    assert audit['channel_backend'] == 'kraus_svd' and matrix(h)[0,0] > 0.
    np.testing.assert_allclose(audit['witness_distance'], np.linalg.norm(matrix(new_x)-matrix(h)@matrix(h)))
    json.dumps(audit, allow_nan=False)


def test_higher_order_opening_seeds_the_monitor_after_choosing_the_branch():
    x = tn.vacuum(3)
    m = make_fermion(3)
    new_x, new_h, audit = opening_step(m,x,x,.005,4)
    assert audit['old_witness_ties'] == 3
    assert audit['principal_tie_fallback'] == 1
    assert audit['witness_support_fill'] == 1
    assert np.linalg.matrix_rank(matrix(new_h), tol=1e-9) == 4
    np.testing.assert_allclose(matrix(new_x), m.reference_root(.005), atol=1e-12)


def test_compression_audits_actual_stored_sign_and_witness():
    m = make_s120(4)
    x = tn.vacuum(4)
    y, h, audit = opening_step(m,x,x,.02,1)
    root, factor = matrix(y), matrix(h)
    assert audit['stored_root_move'] > 1e-3
    np.testing.assert_allclose(audit['witness_distance'], np.linalg.norm(root - factor@factor.conj().T))
    np.testing.assert_allclose(audit['stored_negative_norm'], np.linalg.norm(np.minimum(np.linalg.eigvalsh(root),0.)), atol=1e-13)


def test_confirmation_from_accepted_root_for_trial_only_opening():
    from transition_tdvp.rank_opening import confirm_opening

    m = make_fermion(3)
    accepted = matrix_to_mpo(m.reference_root(.3), 3)
    confirmed = confirm_opening(m, accepted, .1)
    assert not confirmed['confirmed']
    assert confirmed['rank_before'] == confirmed['rank_after_resolved'] == 4
    # A displaced intermediate stage leaves the physical invariant support,
    # creating an apparent first-order opening for the same generator.
    rng = np.random.default_rng(124)
    q, _ = np.linalg.qr(rng.standard_normal((8,8)))
    trial = matrix_to_mpo(q @ matrix(accepted) @ q.T, 3)
    assert opening_probe(m, trial)['trigger']


def test_confirmation_uses_kraus_root_scale_and_separate_rank_tolerance():
    from transition_tdvp.rank_opening import confirm_opening

    class Tiny:
        def rhs(self, a):
            jump = np.array([[0.,0.],[1e-11,0.]])
            q = jump.T @ jump
            return jump @ a @ jump.T - .5*(q@a+a@q)

        def opening_kraus(self, dt):
            p = 1e-22 * dt
            return [np.diag([np.sqrt(1-p), 1.]), np.array([[0.,0.],[np.sqrt(p),0.]])]
    root = tn.vacuum(1)
    assert opening_probe(Tiny(),root,dt=1.)["trigger"]
    details = confirm_opening(Tiny(),root,1.)
    assert details['confirmed']
    np.testing.assert_allclose(details['resolved_new_root_tail'],1e-11,atol=1e-24)
    assert not confirm_opening(Tiny(),root,1.,rank_rtol=1e-8)['confirmed']


def test_repeated_weak_but_resolved_opening_is_retained_below_solver_rtol():
    from transition_tdvp.evolution import Settings, evolve
    rate = 2.5e-5

    class Pump:
        n = 1
        initial_density = np.diag([1.,0.])

        def rhs(self, rho):
            jump = np.array([[0.,0.],[1.,0.]])
            number = jump.T @ jump
            return rate * (jump @ rho @ jump.T - .5 * (number @ rho + rho @ number))

        def mpo_rhs(self, rho):
            return matrix_to_mpo(self.rhs(matrix(rho)), 1)

    for method in ("A", "I", "II"):
        x, history = evolve(Pump(), np.linspace(0., 1., 101),
                            Settings(method, 1, rtol=.001, witness_steps=0))
        assert history[0]["opening"]["rank_after"] == 2
        new_weight = matrix(x)[1, 1].real
        assert abs(new_weight - np.sqrt(-np.expm1(-rate))) < .0002
