"""Tests independent of any temporary raw bank or host performance."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from . import bank as b
from . import run
from .profile import velocity


def test_crossing_join_square_root():
    raw, x, a, q, meta = b.compile_one("bridge", 5, 0, 0)
    assert q is None and meta["bath_p"] == 0.5
    local = b.amplitude(x, 5)[0]
    y = run.dense(run._target(local, b.EXPOSURE))
    density = np.kron(a, a)
    mask = 3 << 4
    result = (1 - b.PROB) * density + b.PROB * b.flip(density, mask)
    assert b.norm(y - b.ref.root(result)) < 1e-7
    assert b.norm(y @ y - result) < 1e-10
    assert run.density_error(run._target(local, b.EXPOSURE), a, q, meta)["density"] < 1e-10


def test_assembly_charged_and_off():
    raw, *_ = b.compile_one("bridge", 5, 0, 0)
    saved = b.digest(raw)
    timeline = iter((0.0, 0.01, 0.02, 0.03))

    def standin(y, op, u, *, policy, seconds):
        assert seconds == run.BUDGET - 0.02 and len(y) == 10 and u == 0.125
        assert tuple(op) == (4, 5)
        assert b.digest(y[:5]) == b.digest(y[5:]) == saved
        assert all(
            not np.shares_memory(y[i], y[i + 5]) and not np.shares_memory(y[i], raw[i])
            for i in range(5)
        )
        assert run.ranked.old.orbit(y, op, u, policy.join) is None
        y[0] = y[0] * -1
        return [(0.0, y)], dict(backend="input", status="budget")

    original = run.ranked.old.orbit
    with (
        patch.object(run, "now", lambda: next(timeline)),
        patch.object(run.ranked, "expose", standin),
    ):
        _, info = run.timed(raw, 10, 4, "stock-off")
    assert info["assembly"] == 0.01 and info["seconds"] == 0.03 and info["orbit_blocks"] == 1
    assert run.ranked.old.orbit is original and b.digest(raw) == saved


def test_bank_immutable(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "META", tmp_path)
    monkeypatch.setattr(b, "BANK", tmp_path)
    b.build("join5", "bridge", 5, 0, 0)
    raw, meta = b.read("join5")
    with pytest.raises(ValueError):
        raw[0][0, 0, 0] = 0
    copied = [x.copy() for x in raw]
    copied[0][0, 0, 0] += 1e-10
    assert b.digest(copied) != meta["digest"]
    np.savez(tmp_path / "join5.npz", *copied)
    with pytest.raises(AssertionError):
        b.read("join5")


def test_sign_and_full_input():
    raw, _, _, _, meta = b.compile_one("strong", 7, 120197, 0)
    true = [x.copy() for x in raw]
    true[-1] *= -1
    row = {**meta, "guard": b.GUARD, "digest": b.digest(raw)}
    result = run.observe("strong-120197-0", [(0.0, raw), (b.EXPOSURE, true)], row)
    assert result["peak"] > 1.8 and result["first_fail"] == b.EXPOSURE


def test_embedded_window_and_velocity():
    _, _, a, q, _ = b.compile_one("high", 7, 120215, 8)
    m = b.flip(a, 3 << 3)
    isometry = np.kron(np.eye(64), q)
    extended = isometry @ a @ isometry.conj().T
    assert b.norm(b.window8(a, q) - b.reduced(extended, 11, range(8))) < 1e-10
    for w in (4, 6):
        keep = range(1, 5) if w == 4 else range(6)
        assert b.norm(b.reduced(extended, 11, keep) - b.reduced(a, 7, keep)) < 1e-10
    rho = (1 - b.PROB) * a + b.PROB * m
    delta = (1 - 2 * b.PROB) * (m - a)
    d, err = velocity(rho, delta, b.ref.root(rho))
    assert err < 1e-9 and b.norm(d - d.conj().T) < 1e-10
    h = 1e-5
    assert b.norm(d - (b.ref.root(rho + h * delta) - b.ref.root(rho - h * delta)) / (2 * h)) < 1e-7


def test_distinct_arms():
    assert len(set(run.jobs())) == len(list(run.jobs()))
    assert len(list(b.names())) == 35
    for s in b.names():
        meta = json.loads((b.META / (s[0] + ".json")).read_text())
        if s[1] == "bridge":
            assert all(abs(g["loss"] - b.bridge.ENT) < 2e-10 for g in meta["geom"])
            assert meta["guard"] == 2 * b.GUARD
        elif s[1] == "high":
            assert meta["geom"][0]["loss"] > 0.1
        elif s[1] == "low":
            assert meta["geom"][0]["loss"] < 0.0001


def test_legacy_exterior_matches_original():
    for seed, depth in [(120215, 0), (120215, 8), (120216, 8), (120217, 8)]:
        original = b.Exterior()
        rng = np.random.default_rng(seed)
        for i in range(depth):
            original.layer(rng, i)
        original.export()
        y, *_ = b.compile_one("legacy", 7, seed, depth)
        assert run.chain_distance(original.raw, y) < 1e-10


def test_projected_off_no_orbit():
    raw, *_ = b.compile_one("bridge", 5, 0, 0)
    saved = b.digest(raw)
    path, info = run.timed(raw, 10, 4, "new-off")
    assert info["backend"] == "midpoint"
    assert info["orbit_blocks"] == 0 and info["disabled"]
    assert path[-1][0] == b.EXPOSURE and info["calls"][0]["matvecs"] > 0
    assert b.digest(raw) == saved
