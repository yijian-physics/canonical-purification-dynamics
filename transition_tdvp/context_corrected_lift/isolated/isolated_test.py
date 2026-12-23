"""Checks of the observer, gauge, branch geometry and score boundaries."""

import numpy as np
from .campaign import old, run
from .inputs import diagnostic, prepare, Observer, inventory, bridge_rows, join


def test_grid():
    cases = list(inventory())
    assert len(cases) == 722 == len(set(cases))
    assert [seed for _, seed in cases if seed is not None] == list(range(812340, 812388))
    assert sum(r[-1] == "main" for r, _ in cases) == 576


def test_bridge_moments():
    # A small direct two-copy check of the common exterior observer.
    n, k = 3, 2
    rho = np.diag(np.arange(1, 9) / 36).astype(complex)
    x = old.ref.root(rho)
    y = x + 0.0001 * np.eye(len(x))
    X, Y, Z = bridge_rows(x, y, n, 2 * k)
    a = np.kron(x, x)
    b = np.kron(y, y)
    t = join.bridge.WEIGHTS[0] * a + join.bridge.WEIGHTS[1] * old.flip(a, n - 1, 2)
    exact = np.vstack([old.unfold(c, 2 * n, n - k, 2 * k) for c in (a, b, t)])
    compressed = np.vstack([X, Y, Z])
    assert np.linalg.norm(exact @ exact.conj().T - compressed @ compressed.conj().T) < 1.0e-12


def test_rotation_and_missed_displacement():
    row = 7, 0.0, 0.2, 0.5, "main"
    for seed in (None, 123):
        y, j, ops, _, refs = prepare(row, seed)
        ref = Observer(row, j, ops, y, refs)
        path, m, g, f = run("V2", y, j, ops)
        metrics = diagnostic(ref, y, m, g, f, True)
        q = metrics["old_span"]
        assert q["span"] == 8
        assert abs(q["outside"] - 0.5**0.5) < 1.0e-9
        assert abs(q["missed"] - 0.115352931) < 1.0e-8
        assert abs(q["external"] - q["missed"]) < 1.0e-9
        assert abs(ref.path(path)[0][1] - metrics["pre"]) < 1.0e-8
        assert abs(ref.windows["4"]["L"]) < 1.0e-10


def test_arbitrary_probe_and_cutoff():
    row = 5, 0.25, 0.2, 0.3, "main"
    scores = []
    for seed in (None, 123):
        y, j, ops, _, refs = prepare(row, seed)
        ref = Observer(row, j, ops, y, refs)
        path, m, g, f = run("combined", y, j, ops)
        assert m["defect"] < 1.0e-8 and m["r"] == 4
        assert m["split_rank"] <= 32
        scores.append(ref.path(path)[0][1])
    assert max(scores) - min(scores) < 1.0e-7


def test_strict_prefix_budget():
    from .audit import grade
    import pytest

    row = dict(
        trace=[[0.0, 0.0], [0.0625, 0.009998], [0.125, 0.0001]],
        seconds=4.0,
        rss=90.0,
        status="complete",
    )
    assert grade(row, 4, 2.0e-6)[0] == "uncertain"
    row["trace"][1][1] = 0.009997
    assert grade(row, 4, 2.0e-6)[0] == "pass"
    row["trace"][1][1] = 0.011
    assert grade(row, 4, 2.0e-6)[0] == "loss"
    row["seconds"] = 4.001
    assert grade(row, 4, 2.0e-6)[0] == "time"
    row["trace"][1][0] = 0.126
    with pytest.raises(AssertionError):
        grade(row, 4, 2.0e-6)


def test_wide_observer_reduction():
    from .smaller_observer import rows

    # Orthogonal coordinate systems can differ, but their joint weighted moments agree.
    x = np.diag(np.arange(16) / 32.0)
    y = x + np.eye(16) * 1.0e-8
    a, b = (np.vstack(f(x, y, 4, 2)) for f in (rows, bridge_rows))
    assert np.linalg.norm(a @ a.conj().T - b @ b.conj().T) < 1.0e-12


def test_large_motion_failure_literal():
    from .audit import assess, read

    row = next(m for m in read() if tuple(m["row"]) == (7, 0.0, 0.2, 0.5, "main"))
    assert assess(row, "V2")["status"] == "loss"
    assert assess(row, "combined")["status"] == "pass"
