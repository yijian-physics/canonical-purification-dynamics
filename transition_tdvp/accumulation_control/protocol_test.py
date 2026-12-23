"""Independent small-system checks on physical operations and solver boundaries."""

import ast
import numpy as np
import pytest
from . import external, worker, design
from .economy import OPTS, origin
from .grade import diagnostics
from ..multilayer_scaling.worker import driver, load, digest, rotate
from ..multilayer_scaling.driven import matrix
from factor_tdvp.tangent_solver import matrix_to_mpo


@pytest.mark.parametrize("key", ["mixed-weak", "mixed-active"])
def test_external(key):
    a = external.initial()
    assert np.linalg.eigvalsh(a).min() > 1e-8
    y = load(design.inputs(design.JOBS[key]))
    assert np.linalg.norm(matrix(y) @ matrix(y) - a) < 1e-10
    assert diagnostics(y)["skew"] < 1e-6
    for e in design.schedule(design.JOBS[key]):
        j, q = e["j"], e["q"]
        op = worker.operation(j, e["op"])
        K = [np.kron(np.eye(2**j), np.kron(u, np.eye(2 ** (5 - j)))) for u in worker.channel(op, q)]
        assert np.linalg.norm(sum(g.conj().T @ g for g in K) - np.eye(len(a))) < 1e-12
        b = sum(g @ a @ g.conj().T for g in K)
        assert np.linalg.norm(b - external.change(a, j, q)) < 1e-12
        a = b
    x = external.initial()
    f = lambda a: external.change(a, 0, 0.055)
    g = lambda a: external.change(a, 1, 0.055 * 1.37)
    assert np.linalg.norm(f(g(x)) - g(f(x))) > 1e-3


def test_rotation_dense():
    a = external.Mixed().root
    y = matrix_to_mpo(a, 7).tensors
    u = np.diag(np.exp([-1j * np.pi / 8, 1j * np.pi / 8]))
    R = u
    for _ in range(3):
        R = np.kron(R, np.kron(np.eye(2), u))
    z, _, _ = rotate(y, None)
    assert np.linalg.norm(matrix(z) - R @ a @ R.conj().T) < 1e-12


def test_plan():
    for k, j in design.JOBS.items():
        events = list(design.schedule(j))
        assert len(events) == j["M"] + (j["depth"] - 1 if j["kind"] == "driven" else 0)
        assert len([e for e in events if e["j"] >= 0]) == j["M"]
        for e in events:
            if e["j"] >= 0:
                u, flip = driver.exposure(e["q"])
                assert not flip and abs(e["q"] + 0.5 * np.expm1(-2 * u)) < 1.0e-14
        if j["target"]:
            Q = np.array([[1 - j["q"], j["q"]], [j["q"], 1 - j["q"]]])
            assert abs(np.linalg.matrix_power(Q, j["depth"])[0, 1] - j["target"]) < 1e-14


@pytest.mark.parametrize("module", ["lift", "siip"])
def test_no_reference_import(module):
    tree = ast.parse((design.HERE / (module + ".py")).read_text())
    blocked = {
        "grade",
        "external",
        "prepare",
        "compact",
        "extended",
        "driven",
        "design",
        "reference",
        "restarts",
        "tables",
        "oracle",
        "inputs",
        "read",
        "score",
    }
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            assert not set((n.module or "").split(".")) & blocked
            assert not {a.name for a in n.names} & blocked
        if isinstance(n, ast.Import):
            assert not {p for a in n.names for p in a.name.split(".")} & blocked
        if isinstance(n, ast.Name):
            assert n.id not in {"JOBS", "CASES", "open", "load", "read", "observer"}


def test_shared_large_exposure():
    job = design.JOBS["r11b"]
    assert origin("r11b", job) == "r11b"
    y = load(design.inputs(job))
    e = next(design.schedule(job))
    hashes = []
    for arm, opts in [("siip", {}), ("projected", {}), ("projected", OPTS)]:
        c, start = worker.setup(y, arm, job["M"], opts)
        z, detail, backend = worker.advance(arm, c, start, e, 240)
        assert backend == "midpoint" and detail["status"] == "complete"
        hashes.append(digest(z))
    assert len(set(hashes)) == 1
