import numpy as np

from transition_tdvp.benchmarks import get_model
from transition_tdvp.davidson import davidson_force
from transition_tdvp.evolution import Settings, evolve, advance_root, matrix, psd_root, matrix_to_mpo


def test_davidson_diagonal_and_complex_singular_gauge():
    x = np.diag([1., .6, .2])
    rng = np.random.default_rng(213)
    f = rng.normal(size=(3,3)) + 1j*rng.normal(size=(3,3))
    f += f.conj().T.copy()
    result, info = davidson_force(x, x@f + f@x, rtol=1e-11)
    assert info['iterations'] == 1 and info['status'] == 'converged'
    np.testing.assert_allclose(result, f, atol=2e-12)
    q, _ = np.linalg.qr(rng.normal(size=(3,3)) + 1j*rng.normal(size=(3,3)))
    x = (q * [1., .2, 0.]) @ q.conj().T
    k = np.outer(q[:, -1], q[:, -1].conj())
    result, info = davidson_force(x, x@f + f@x + .01*k, rtol=1e-10)
    assert info['status'] == 'incompatible_kernel'
    np.testing.assert_allclose(info['null_forcing'], .01, atol=2e-12)
    np.testing.assert_allclose(result, f-k@f@k, atol=1e-9)


def test_both_monitoring_fits_leave_entire_trajectory_invariant():
    m = get_model('s120', 3, None)
    for method in ('I','II'):
        settings = dict(method=method, chi=4, rtol=1e-6, maxiter=35)
        a, _ = evolve(m, [.02,.03,.04], Settings(**settings, witness_steps=0))
        b, history = evolve(m, [.02,.03,.04], Settings(**settings, witness_steps=3))
        np.testing.assert_allclose(matrix(a), matrix(b), atol=2e-13)
        negative = np.linalg.norm(np.minimum(np.linalg.eigvalsh(matrix(b)), 0))
        assert negative <= history[-1]['witness']['witness_distance'] + 1e-11


def test_each_smooth_stage_derives_density_from_its_root(monkeypatch):
    from transition_tdvp import evolution
    spin_x = np.array([[0., 1.], [1., 0.]])

    class Model:
        n = 1
        def __init__(self):
            self.arguments = []

        def rhs(self, rho):
            self.arguments.append(rho.copy())
            return spin_x @ rho @ spin_x - rho

    model = Model()
    x = matrix_to_mpo(psd_root(np.diag([.8, .2])), 1)
    h = matrix_to_mpo(psd_root(matrix(x)), 1)
    stage_roots = []
    original = evolution.davidson_force
    def record(root, source, **options):
        stage_roots.append(root.copy())
        return original(root, source, **options)
    monkeypatch.setattr(evolution, 'davidson_force', record)
    out, _, audit = advance_root(model, x, h, .05, Settings('I', 1))
    assert len(audit['solves']) == len(stage_roots) == len(model.arguments) == 2
    assert np.linalg.norm(matrix(out) - matrix(x)) > 1e-3
    for root, rho in zip(stage_roots, model.arguments):
        np.testing.assert_allclose(rho, root @ root, atol=1e-14)
    assert all(s['preconditioned'] for s in audit['witness']['linear_solves'])


def test_rank_opens_after_a_smooth_interval_under_a_switched_generator():
    class Decay:
        n = 1
        def __init__(self, rate):
            self.rate = rate
        def rhs(self, rho):
            j = np.array([[0., 1.], [0., 0.]])
            p = j.T @ j
            return self.rate * (j @ rho @ j.T - (p @ rho + rho @ p)/2)
        def mpo_rhs(self, rho):
            return matrix_to_mpo(self.rhs(matrix(rho)), 1)

    pure = np.diag([0., 1.])
    for method in ('A','I','II'):
        cfg = Settings(method, 1)
        x = matrix_to_mpo(pure, 1)
        h = x if method != 'A' else None
        x, h, first = advance_root(Decay(0.), x, h, .1, cfg)
        assert 'opening' not in first
        x, h, second = advance_root(Decay(1.), x, h, .1, cfg)
        assert second['detected_at'] == 'start'
        assert second['opening']['rank_before'] == 1 and second['opening']['rank_after'] == 2
        np.testing.assert_allclose(matrix(x), np.diag(np.sqrt([-np.expm1(-.1),np.exp(-.1)])), atol=2e-12)
        if h is not None:
            assert np.linalg.norm(matrix(h)[0]) > 0.


def test_rank_opening_bridge_consumes_one_interval_only():
    for name in ('fermion','s120'):
        m = get_model(name, 3, None)
        for method in ('A','I','II'):
            cfg = Settings(method, 4)
            x, history = evolve(m, [0.,.005], cfg)
            assert len(history) == 1 and history[0]['detected_at'] == 'start'
            assert history[0]['null_forcing'] > 1 and history[0]['solves'] == []
            np.testing.assert_allclose(matrix(x), psd_root(m.reference(.005)), atol=1e-8)
