"""Deterministic scoring, independent observer and provenance regressions."""

from copy import deepcopy
from types import SimpleNamespace
import gzip, json
import numpy as np
import pytest
from . import campaign, audit
from .baseline import src


def test_holdouts_disjoint():
    tasks = list(campaign.inventory())
    old = {(r[0], r[1], r[2], r[3]) for r, seed in tasks[:758]}
    new = list(campaign.fresh())
    assert tasks[758:] == new and len(new) == 72
    assert not old.intersection({r[:4] for r, seed in new})
    assert sum(seed is None for _, seed in new) == 36


def test_grade_all_checkpoints_and_guard():
    m = dict(
        trace=[[0.0, 0.0], [0.05, 0.009999], [0.125, 0.001]],
        status="complete",
        rss=220.0,
        seconds=4.0,
    )
    assert audit.grade(m, 4.0, 2.0e-6)[0] == "uncertain"
    m["trace"][1][1] = 0.0101
    assert audit.grade(m, 4.0, 2.0e-6)[0] == "loss"
    m["trace"][1][1] = 0.009
    assert audit.grade(m, 4.0, 2.0e-6)[0] == "pass"
    assert audit.grade(m, 3.99999, 2.0e-6)[0] == "time"
    m["status"] = "budget"
    assert audit.grade(m, 8.0, 2.0e-6)[0] == "time"
    m["trace"].append([0.05, 0.001])
    with pytest.raises(AssertionError):
        audit.grade(m, 8.0, 2.0e-6)


def test_streaming_bridge_in_complex_basis():
    gen = np.random.default_rng(1208)
    n = 4
    size = (2**n,) * 2

    def rnd():
        return gen.normal(size=size) + 1j * gen.normal(size=size)

    x = rnd()
    x = x / np.linalg.norm(x)
    y = x + 1.0e-5 * rnd()
    ref = SimpleNamespace(
        n=n * 2, x=x, yn=y, inputs=dict(input_error=np.linalg.norm(np.kron(x, x) - np.kron(y, y)))
    )
    g = SimpleNamespace(act=lambda q: 1j * q[:, ::-1, :])
    for w in [2, 4, 6]:
        X, Y, Z = src.bridge_rows(x, y, n, w)
        errors = campaign.bridge(ref, g, w)
        np.testing.assert_allclose(
            [errors["pre"], errors["numerical"]],
            [np.linalg.norm(1j * a[::-1] - Z) for a in (X, Y)],
            atol=1.0e-12,
            rtol=1.0e-12,
        )


def test_record_integrity():
    with gzip.open(audit.CALLS, "rt") as data:
        r = json.loads(next(data))
    assert r["adaptive_source"] == campaign.source()
    m = r["methods"]["joint"]
    audit.validate_gate(m, "joint", r)
    altered = deepcopy(m)
    altered["trials"][0]["r"] = 9
    with pytest.raises(AssertionError):
        audit.validate_gate(altered, "joint", r)
    altered = deepcopy(m)
    altered["cuts"][0]["discard"] = 0.9
    with pytest.raises(AssertionError):
        audit.validate_gate(altered, "joint", r)
    altered = deepcopy(m)
    altered["trials"][0]["defect"] = 1.0e-6
    with pytest.raises(AssertionError):
        audit.validate_gate(altered, "joint", r)
