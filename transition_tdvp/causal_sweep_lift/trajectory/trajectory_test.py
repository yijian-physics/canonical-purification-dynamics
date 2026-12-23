"""Small checks of mesh choice, guards, resource accounting and paired bounds."""

import pytest
from . import audit
from .schedules import ceiling, old, setup
from .baseline import DATA, jobs


def test_ceiling_from_gate_angles():
    Op = old.lift.Op
    assert ceiling([]) == 0.025
    assert ceiling([Op("mix", 0, 1, 0.5)]) == 0.025
    assert ceiling([Op("rotation", 1, 1, -20.0), Op("unitary", 0, 2, 3.0)]) == 0.0125
    assert [setup(n, v, True)[0] for n, v in old.CASES] == [0.025] * 6 + [0.015625, 0.0078125]
    assert all(setup(n, v, False)[0] == 0.05 for n, v in old.CASES)


def test_baseline_subset_is_exact():
    tasks = list(jobs())
    assert len(tasks) == len(set(tasks)) == 2 * len(old.CASES)
    for phase, k, filename in tasks:
        i, a, method = list(old.jobs(phase))[k]
        assert method == "own" and a in ("joint", "ranked")
        assert filename == f"{i}-{a}-own.json.gz"


def test_bound_needs_both_incoming_error_and_cut():
    r = dict(
        j=1,
        d=2,
        w=4,
        left=0,
        best4=0.022,
        best=0.022,
        cut_distance=0.001,
        before=0.009,
        error=0.012,
    )
    assert audit.bound([r], 5)["no_pair"]
    r.update(cut_distance=0.0031, error=0.00999)
    assert not audit.bound([r], 5)["no_pair"]
    r.update(cut_distance=0.0001, before=0.008)
    with pytest.raises(AssertionError):
        audit.bound([r], 5)


def test_no_credit_after_an_earlier_loss():
    job = audit.read(DATA, 0, "joint")
    item = job["branches"][0]
    rec = audit.branch(job, item)
    assert rec["status"] == "pass"
    # A split-prefix failure can be hidden at all common clocks.
    row = next(r for r in job["A"] if r["op"] == "mix")
    row["error"] = 0.0101
    rec = audit.branch(job, item)
    assert (rec["status"], rec["first"]) == ("loss", "A")
    assert rec["common_peak"] < audit.LIMIT


def test_missing_probes_stay_in_budget_failures():
    job = audit.read(DATA, 0, "joint")
    trial = job["branches"][0]
    trial.update(status="B stop", bt=31.0)
    trial.pop("probe")
    trial["B"][-1]["layer_status"] = "budget"
    grade = audit.branch(job, trial)
    assert (grade["status"], grade["stop"]) == ("budget", "B")


def test_counterfeit_preparation_is_rejected():
    job = audit.read(DATA, 0, "ranked")
    trial = job["branches"][0]
    trial["probe"]["digest"] = "0000"
    with pytest.raises(AssertionError):
        audit.branch(job, trial)


def test_regauge_error_or_reordering_is_rejected():
    job = audit.read(DATA, 6, "joint_refined")
    audit.long_validate(job)
    job["A"][1]["defect"] = 0.1
    with pytest.raises(AssertionError):
        audit.long_validate(job)
    job["A"][1]["defect"] = 0
    job["A"][1]["idx"] = 1
    with pytest.raises(AssertionError):
        audit.long_validate(job)


def test_margin_is_strict():
    assert (
        audit.assess([("A", [dict(op="A", error=0.01 - audit.GUARD)])])["status"] == "inconclusive"
    )
    assert (
        audit.assess([("A", [dict(op="A", error=0.01 - audit.GUARD - 1e-12)])])["status"] == "pass"
    )


def test_error_decomposition_catches_compensation():
    # The second unitary exactly cancels the previous signed error.
    rows = [
        dict(error=0.0),
        dict(op="mix", defect=0.0, before=0.0, actual=0.002, before_cut=0.002, error=0.002),
        dict(op="z", defect=0.0, before=0.002, actual=0.002, before_cut=0.0, error=0.0),
    ]
    d = audit.checks.decomposition(rows)
    assert d["split_final_error"] == 0 and d["coherent_cross"] == pytest.approx(-8e-6)
    rows[2]["before"] = 0
    with pytest.raises(AssertionError):
        audit.checks.decomposition(rows)


@pytest.mark.parametrize("n", [5, 7])
def test_maximal_proper_windows_cover_alternatives(n):
    from .feasibility import maximal

    for j in range(n):
        for d in range(1, min(n - j, n - 1) + 1):
            valid = maximal(n, j, d)
            assert valid
            for start in range(j + 1):
                for end in range(j + d, n + 1):
                    if end - start == n:
                        continue
                    assert any(l <= start and end <= l + n - 1 for l in valid)


def test_spectral_data_matches_actual_bath():
    cert = audit.feasibility.load()
    job = audit.read(DATA, 2, "joint_refined")
    b = next(r for r in job["branches"] if r["t"] == 2 and r["p"] == 0.5)
    score = audit.branch(job, b)
    audit.any_interval(job, b, score, cert)
    assert score["any_no_pair"] and score["any_excess"] > 0.02
    cert[5, 4.0, 2.0, 0.5][0] = (0, 3, 0.0, 0.0)
    with pytest.raises(AssertionError):
        audit.any_interval(job, b, score, cert)
