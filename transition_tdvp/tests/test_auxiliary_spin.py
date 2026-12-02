import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from transition_tdvp.auxiliary_spin import make_auxiliary_spin


@pytest.mark.parametrize("n", [6, 8])
def test_spin_mapping_preserves_complete_cell_cmi_and_local_dynamics(n):
    model = make_auxiliary_spin(n)
    np.testing.assert_allclose(model.reference(0), model.initial_density, atol=1e-15)
    t, dt = .13, 1e-6
    rho = model.reference(t)
    root = model.reference_root(t)
    np.testing.assert_allclose(root @ root, rho, atol=2e-15)
    derivative = (model.reference(t+dt)-model.reference(t-dt)) / (2*dt)
    np.testing.assert_allclose(derivative, model.rhs(rho), atol=2e-10)
    spin = model.observables(rho)["cmi"]
    fermion = model.fermions.observables(model.fermions.reference(t))["cmi"]
    assert spin.keys() == fermion.keys() == {str(b) for b in range(1, n//2-1)}
    for b in spin:
        assert spin[b] > 1e-4
        np.testing.assert_allclose(spin[b], fermion[b], atol=1e-13)


def test_triplet_jump_mpo_acts_on_arbitrary_input():
    n = 6
    model = make_auxiliary_spin(n)
    rng = np.random.default_rng(123)
    local = [rng.normal(size=(2,2)) + 1j*rng.normal(size=(2,2)) for _ in range(n)]
    a = local[0]
    for site in local[1:]:
        a = np.kron(a, site)
    np.testing.assert_allclose(matrix(model.mpo_rhs(matrix_to_mpo(a,n))), model.rhs(a),
                               atol=2e-12)
