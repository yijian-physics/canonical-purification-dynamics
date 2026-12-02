import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, mpo
from transition_tdvp.method_a import _product_weight, method_a_step, preconditioned_force


def test_same_product_preconditioner_and_restarted_solver_as_original_mpo():
    rng = np.random.default_rng(42)
    g = rng.normal(size=(8,8)) + 1j*rng.normal(size=(8,8))
    x = g @ g.conj().T + 3*np.eye(8)
    x /= np.linalg.norm(x)
    wanted = g + g.conj().T
    rhs = x @ wanted + wanted @ x
    root = matrix_to_mpo(x, 3)
    rhs_mpo = matrix_to_mpo(rhs, 3)
    weight = _product_weight(root)
    assert np.linalg.norm(weight - np.eye(8)) > .1
    direct = weight @ rhs @ weight
    old = mpo.apply_preconditioner(rhs_mpo, mpo.product_preconditioner(root), 16)
    np.testing.assert_allclose(direct, matrix(old), atol=2e-13)
    finite, audit = preconditioned_force(root, rhs, rtol=1e-10, maxiter=120)
    reference, evidence = mpo.pcg_force(root, rhs_mpo, chi=16, precondition=True,
                                         tolerance=1e-10, maxiter=120)
    assert evidence["converged"] and audit["status"] == "converged"
    assert audit["iterations"] == evidence["iterations"]
    np.testing.assert_allclose(matrix(finite), matrix(reference), atol=3e-10)
    np.testing.assert_allclose(matrix(finite), wanted, atol=1e-9)


def test_kernel_forcing_flag_preserves_minimum_norm_on_compatible_sector():
    x = np.diag([.6, .8, 0., 0.])
    rhs = np.diag([.12, .32, .5, 0.])
    force, audit = preconditioned_force(matrix_to_mpo(x,2), rhs, rtol=1e-10)
    assert audit["status"] == "incompatible_kernel"
    np.testing.assert_allclose(matrix(force), np.diag([.1,.2,0.,0.]), atol=1e-12)
    np.testing.assert_allclose(audit["residual_abs"], .5)
    np.testing.assert_allclose(audit["null_forcing"], .5)


def test_preconditioned_method_a_recomputes_each_rhs_from_hermitian_stage():
    class Model:
        def rhs(self, rho):
            np.testing.assert_allclose(rho, stages[-1] @ stages[-1], atol=1e-13)
            z = np.kron(np.diag([1.,-1.]),np.eye(2))
            return z @ rho @ z-rho

    root = np.eye(4) + .2*np.kron(np.array([[0,1.],[1.,0.]]),np.eye(2))
    root /= np.linalg.norm(root)
    stages = []
    end, audits = method_a_step(Model(),matrix_to_mpo(root,2),.05,4,
                                on_stage=lambda elapsed, x: stages.append(matrix(x)))
    assert len(stages) == len(audits) == 2
    assert all(r["status"] == "converged" for r in audits)
    assert np.linalg.norm(stages[0]-stages[1]) > 1e-4
    np.testing.assert_allclose(matrix(end),matrix(end).conj().T, atol=1e-13)
