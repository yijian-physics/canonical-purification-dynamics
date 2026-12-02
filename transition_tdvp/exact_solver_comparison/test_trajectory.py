from dataclasses import replace
import numpy as np
from transition_tdvp.evolution import Settings, evolve
from transition_tdvp.benchmarks import get_model
from transition_tdvp.swssb_relaxation import UniformOddStart
from factor_tdvp.tangent_solver import matrix
from .trajectory import Case, trajectory
from .diagnostics import Scorer


def test_instrumented_base_methods_match_production():
    model=UniformOddStart(4,.44)
    for label,method in (("A0","A"),("I","I"),("II","II")):
        case=Case("swssb",label,4,4,2,.1,alpha=.44)
        x,_=evolve(model,case.grid(),Settings(method,4))
        endpoint=list(trajectory(case))[-1]["metrics"]
        ref=Scorer(model,4).score(.1,matrix(x))
        np.testing.assert_allclose(endpoint["cp_error"],ref["cp_error"],atol=2e-13)
        np.testing.assert_allclose(endpoint["density_trace_error"],ref["density_trace_error"],atol=2e-13)


def test_passive_fit_leaves_physical_trajectory_unchanged():
    case=Case("swssb","E0",4,4,2,.2,alpha=.44)
    off=list(trajectory(case))
    on=list(trajectory(replace(case,arm="E0-passive")))
    for a,b in zip(off,on):
        np.testing.assert_allclose(a["metrics"]["cp_error"],b["metrics"]["cp_error"],atol=1e-14)
        assert a["metrics"]["witness_distance"] is None
        assert b["metrics"]["witness_distance"] is not None


def test_exact_force_does_not_replace_opening():
    case=Case("fermion","E0",3,4,1,.001)
    bridged=list(trajectory(case))[-1]
    unbridged=list(trajectory(replace(case,bridge=False)))[-1]
    assert bridged["opening"]["rank_before"]==1
    assert bridged["metrics"]["cp_error"] < 1e-10
    assert unbridged["stages"][0]["force"]["status"]=="incompatible_kernel"
    assert unbridged["metrics"]["cp_error"]>.01


def test_physical_target_only_instantiated_for_hybrid(monkeypatch):
    from . import references
    def forbidden(*args):
        raise AssertionError("Independent physical target accessed")
    monkeypatch.setattr(references,"IndependentDensity",forbidden)
    for arm in ("Aw","Ew","Ep","EII","A0","I","II"):
        check=list(trajectory(Case("swssb",arm,4,4,1,.01,alpha=.44)))
        assert np.isfinite(check[-1]["metrics"]["cp_error"])
