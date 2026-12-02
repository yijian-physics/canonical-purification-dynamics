"""Independent checks for the odd diagonal adapter and its projected force."""

import numpy as np
from ..root_only_certified.ring_observer import vector
from ..root_only_certified.ring_solver import Frame
from ..scalable_siip.ring import Config as Previous, step
from ..swssb import swssb_generator
from .ring import Adapter
from .solver import SolverConfig


def test_ring_projected_equation_against_explicit_frame():
    model = Adapter(6, 0.3, metric="identity", warm=False)
    x, _, _ = step(
        model.initial(),
        None,
        0.15,
        Previous(n=6, alpha=0.3, cap=4, work=8, target=0, certificate_order=0),
    )
    frame = Frame(x)
    B = np.column_stack([vector(frame.decode(e)) for e in np.eye(frame.dimension)])
    root = vector(x)
    rhs = swssb_generator(6, 0.3) @ (root * root)
    K = 2 * B.T @ (root[:, None] * B)
    v = np.linalg.solve(K, B.T @ rhs)
    v -= (B.T @ root) @ v * (B.T @ root)
    force, receipt = model.force(
        x, 0.15, 4, 16, SolverConfig(iterations=80, rtol=1e-10, restart=80), None
    )
    assert np.linalg.norm(vector(force) - B @ v) < 3e-8
    assert receipt["dimension"] == frame.dimension


def test_retraction_reports_normalized_compression_and_retains_parity():
    model = Adapter(6, 0.44)
    x, _, _ = step(
        model.initial(),
        None,
        0.2,
        Previous(n=6, cap=8, work=16, target=0, certificate_order=0),
    )
    y, error = model.retract(model.scale(x, 3.0), 2)
    direct = np.linalg.norm(vector(x) / model.norm(x) - vector(y))
    assert abs(error - direct) < 1e-12
    weights = (
        np.unpackbits(np.arange(64, dtype=">u8").view("u1")).reshape(-1, 64).sum(axis=1)
    )
    assert np.linalg.norm(vector(y)[weights % 2 == 0]) < 1e-14


def test_sign_probe_catches_opposite_branch():
    model = Adapter(16, 0.44)
    good = model.positivity(model.initial())
    bad = model.positivity(model.scale(model.initial(), -1.0))
    assert good["negative"] < 1e-12
    assert bad["negative"] > 1 - 1e-12
