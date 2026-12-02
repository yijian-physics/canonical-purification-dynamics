from dataclasses import replace
import numpy as np
from factor_tdvp.tangent_solver import tn, matrix_to_mpo, matrix
from ..unified_siip.solver import SolverConfig
from ..offcritical_siip.pump_study import dense_root
from ..offcritical_siip.pump_test import dense_rhs
from .adapter import Adapter
from .numerics import Correction


def test_fast_full_projected_equation_against_dense_source():
    a = Adapter(n=3, gamma=1.0, predictor=False, mode="gmres")
    x = matrix_to_mpo(dense_root(3, 0.2, 1.0), 3, 4)
    f, r = a.force(x, 0.2, 4, 8, SolverConfig(iterations=80, rtol=1e-10, restart=80))
    X, F = matrix(x), matrix(f)
    source = dense_rhs(3, 1.0, X @ X)
    assert np.linalg.norm(X @ F + F @ X - source) / np.linalg.norm(source) < 1e-8


def test_unused_source_elision_preserves_predictor_force(monkeypatch):
    a = Adapter(
        n=4, gamma=1.0, correction=Correction(iterations=0), skip_unused_source=False
    )
    x, _ = a.open(0.01, 16, 24)
    old, r = a.force(x, 0.01, 16, 24, SolverConfig())
    from . import adapter

    def prohibited(*args):
        raise AssertionError("unused physical source evaluated")

    monkeypatch.setattr(adapter.physical, "projected_rhs", prohibited)
    new, z = replace(a, skip_unused_source=True).force(x, 0.01, 16, 24, SolverConfig())
    assert tn.distance(old, new) < 1e-12
    assert z["matvecs"] == 0 and z["converged"] is None


def test_unsupported_or_ignored_controls_rejected():
    import pytest

    for kwargs in (
        dict(state_tol=1),
        dict(force_tol=float("nan")),
        dict(fast=False, state_tol=1e-5),
        dict(fast=False, force_tol=1e-5),
        dict(direct_round=False, force_tol=1e-5),
        dict(metric="product"),
        dict(predictor=False, correction=Correction(iterations=0)),
    ):
        with pytest.raises(ValueError):
            Adapter(n=4, **kwargs)
