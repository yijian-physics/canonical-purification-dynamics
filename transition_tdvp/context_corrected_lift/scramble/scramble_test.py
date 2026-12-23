"""Small observer regressions and intervention checks on calibration only."""

from copy import deepcopy

import numpy as np
import pytest

from .observer import frames, Observe, FRESH, jobs, sequence_for, exact_pair, common_rows
from .run import HERE, read, trials
from .audit import verdict, check_queries, check_fit


def test_design():
    plans = list(jobs())
    assert len(set(plans)) == 72
    for group, name, mode, seed in plans:
        if group == "fresh":
            assert seed in FRESH
        if mode == "preserve":
            bound = (
                (4, 12)
                if name.startswith("bridge")
                else (1, 7)
                if name == "interacting"
                else (0, 6)
            )
            for layer in sequence_for(name, mode, seed):
                for i, _ in layer:
                    assert i + 1 < bound[0] or i >= bound[1]


def test_identity_extension_and_doubled_rows():
    base = {}
    for f, d, *_ in frames("uncoupled", "change", 109):
        observer = Observe(f, base)
        observer.initial()
        path, g, r = trials("v2", f.raw, f.j)
        r.update(observer.fit(r, g), steps=observer.score(path))
        check_fit(dict(W=4, loss=0), r)
        if not d:
            assert r["span"] == 8 and r["training"] < 1.0e-10
            assert abs(r["outside"] - np.sqrt(0.5)) < 1.0e-10 and r["missing"] > 0.115
        else:
            assert r["span"] == 16 and r["true_pre"] < 2.0e-7
            # Common QR rows preserve all cross terms, including complex phases.
            x, z = exact_pair(f, 4)
            h, k = common_rows(f.raw, observer.goal, 1, 4)
            np.testing.assert_allclose(np.vdot(x, z), np.vdot(h, k), atol=1.0e-12)
            break


def test_spectator_permutation():
    original = []
    base = {}
    for f, d, *_ in frames("swap_low", "change", 0):
        o = Observe(f, base)
        state = o.initial()
        assert state["geometry_drift"] < 1.0e-7
        path, g, r = trials("6/8", f.raw, f.j)
        q = o.fit(r, g)
        original.append((q["true_pre"], q["missing"]))
    assert original[0][0] < 0.001 and original[1][0] > 0.02 and original[1][1] > 0.02


def test_guard_and_union_fail_closed():
    sample = next(read(HERE / "baseline.jsonl.gz"))
    a = next(row for row in sample["arms"] if row["arm"] == "v2")
    verdict(sample, a)
    check_queries(sample, a)
    broken = deepcopy(a)
    broken["steps"][-1][1] = 0.01 - sample["margin"]
    broken.update(upper=0.01, decision="pass")
    with pytest.raises(AssertionError):
        verdict(sample, broken)
    broken = deepcopy(a)
    broken["entry"]["queries"][0]["r"] = sample["n"]
    with pytest.raises(AssertionError):
        check_queries(sample, broken)
