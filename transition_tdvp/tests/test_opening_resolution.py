"""Physical rank decisions when a previously occupied tiny mode is unresolved in rho."""
import numpy as np

from factor_tdvp.tangent_solver import matrix_to_mpo, tn
from transition_tdvp.rank_opening import confirm_opening, opening_probe


class WeakModePump:
    def __init__(self, jump, hamiltonian):
        self.jump = jump
        self.number = jump.conj().T @ jump
        self.hamiltonian = hamiltonian

    def rhs(self, rho):
        return (-1j*(self.hamiltonian @ rho - rho @ self.hamiltonian)
                + self.jump @ rho @ self.jump.conj().T
                - .5*(self.number @ rho + rho @ self.number))


def test_resolved_newborn_even_with_a_preexisting_tiny_level():
    # The root resolves 1e-9 on the old support. The generic finite-density
    # action cannot separately resolve its population 1e-18. A large new
    # population appears at a different index and still requires a bridge.
    x = matrix_to_mpo(np.diag([1.,1e-9,0.,0.]), 2)
    jump = np.zeros((4,4))
    jump[2,0] = 1.
    model = WeakModePump(jump, np.zeros((4,4)))
    assert opening_probe(model, x, dt=.04)['trigger']
    evidence = confirm_opening(model, x, .04)
    assert evidence['confirmed']
    assert evidence['rank_before'] == 2 and evidence['rank_before_resolved'] == 1
    assert evidence['rank_after_resolved'] == 2


def test_weak_old_level_can_grow_and_rotate_without_creating_a_new_mode():
    # Factor A undergoes pumping and has positive initial weight in both
    # modes. Factor B only rotates its initially pure state. The channel
    # preserves total rank two exactly, including while its support rotates.
    # A threshold applied to density eigenvalues alone counts 1 -> 2.
    x = matrix_to_mpo(np.diag([1.,0.,1e-9,0.]), 2)
    jump = np.kron([[0.,0.],[1.,0.]], np.eye(2))
    hamiltonian = np.kron(np.eye(2), [[0.,-1j],[1j,0.]])
    for rotation in (0., 1.):
        model = WeakModePump(jump, rotation * hamiltonian)
        evidence = confirm_opening(model, x, .04)
        assert evidence['rank_before_resolved'] == 1 and evidence['rank_after_resolved'] == 2
        assert not evidence['confirmed']


def test_weak_rate_resolved_over_long_interval_without_kraus_provider():
    model = WeakModePump(np.array([[0., 0.], [1.e-7, 0.]]), np.zeros((2, 2)))
    x, duration = tn.vacuum(1), 1.e6
    assert not opening_probe(model, x)["trigger"]
    assert opening_probe(model, x, dt=duration)["trigger"]
    assert confirm_opening(model, x, duration)["confirmed"]
