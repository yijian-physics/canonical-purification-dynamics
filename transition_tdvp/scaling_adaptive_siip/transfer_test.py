"""Adversarial checks on a new tiny replay. No archived data are required."""

from copy import deepcopy

import pytest

from ..adaptive_spatial_siip import transfer_runs as run
from ..compact_siip import adaptive
from .transfer import measured
from .transfer_audit import verify_trace


@pytest.fixture(scope="module")
def fresh():
    idx = 3
    case = run.direct_grid()[idx]
    data = measured(run, adaptive, case, adaptive.Policy())
    spec = run.predeclared()["direct"][idx]
    return spec, data


def test_positive_and_negative_submission(fresh):
    spec, data = fresh
    verify_trace(spec, data["rows"], data["info"], data["submitted"])
    y, t, _, _ = run.initial(spec["family"], spec["prep"])
    y[0] = -y[0]
    result = run.scores(spec["family"], spec["prep"], [(t[0], y)])
    assert result[0]["error"] > 1.99


@pytest.mark.parametrize("failure", ["truncated", "missing_clock", "score", "backend", "input"])
def test_reject_inconsistent_replay(fresh, failure):
    spec, record = deepcopy(fresh)
    rows, info, submitted = record["rows"], record["info"], record["submitted"]
    if failure == "truncated":
        rows.pop()
    if failure == "missing_clock":
        rows[-2]["checkpoint"] ^= 1
    if failure == "score":
        rows[-1]["upper"] = 0.0
    if failure == "backend":
        info.update(tile_calls=0, sweep_calls=0, local_calls=0)
    if failure == "input":
        submitted["error"] += 1.0e-5
    with pytest.raises(AssertionError):
        verify_trace(spec, rows, info, submitted)
