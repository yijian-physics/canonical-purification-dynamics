import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from transition_tdvp.coherent import (
    centered_cmis, entropy, infinite_fermion_entropy, initial_cmi_slope, make_fermion,
    make_s120, spin_interval_xbasis,
)


@pytest.mark.parametrize("make_model", [make_fermion, make_s120])
@pytest.mark.parametrize("n", [1, 3, 4])
def test_lindblad_matches_analytic_trajectory_and_mpo(make_model, n):
    model = make_model(n)
    np.testing.assert_allclose(model.reference(0), model.initial_density, atol=2e-15)
    t, dt = .17, 1e-6
    rho = model.reference(t)
    np.testing.assert_allclose(np.trace(rho), 1., atol=2e-15)
    assert np.linalg.eigvalsh(rho)[0] >= -1e-14
    np.testing.assert_allclose((model.reference(t + dt) - model.reference(t - dt))/(2*dt),
                               model.rhs(rho), atol=2e-10)
    rng = np.random.default_rng(814)
    arbitrary = rng.normal(size=rho.shape) + 1j*rng.normal(size=rho.shape)
    np.testing.assert_allclose(matrix(model.mpo_rhs(matrix_to_mpo(arbitrary, n))),
                               model.rhs(arbitrary), atol=2e-12)


def test_s120_interval_restriction_and_response():
    t, n = 1e-5, 4
    centered = centered_cmis(make_s120(n).reference(t), n)
    for b in (1, 2):
        intervals = [entropy(spin_interval_xbasis(length, t)) for length in (b, b+1, b+2)]
        np.testing.assert_allclose(centered[str(b)], 2*intervals[1]-intervals[0]-intervals[2], atol=2e-13)
        np.testing.assert_allclose(centered[str(b)]/t, initial_cmi_slope(b), rtol=2e-3)


def test_fermion_dark_mode_and_bulk_cmi_tail():
    n = 4
    model = make_fermion(n)
    rho = model.reference(.2)
    root = model.reference_root(.2)
    np.testing.assert_allclose(root @ root, rho, atol=5e-16)
    assert np.count_nonzero(np.linalg.eigvalsh(rho) > 1e-12) == 2**(n-1)
    b, t = 12, .001
    cmi = 2*infinite_fermion_entropy(b+1,t)-infinite_fermion_entropy(b,t)-infinite_fermion_entropy(b+2,t)
    np.testing.assert_allclose(cmi/t, initial_cmi_slope(b), rtol=.001)
