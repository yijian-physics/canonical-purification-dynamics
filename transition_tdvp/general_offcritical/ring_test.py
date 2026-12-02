"""Independent finite-ring checks of the production Sylvester path."""

import numpy as np
from ..root_only_certified.ring_observer import vector
from ..root_only_certified.ring_solver import Frame
from ..scalable_siip.ring import Config, step
from ..swssb import swssb_generator
from ..unified_siip.solver import SolverConfig
from .ring import Adapter


def test_ring_force_against_dense_projected_sylvester():
    model = Adapter(6, 0.15)
    x, _, _ = step(
        model.initial(),
        None,
        0.15,
        Config(n=6, alpha=0.15, cap=4, work=8, target=0, certificate_order=0),
    )
    frame = Frame(x)
    basis = np.column_stack([vector(frame.decode(e)) for e in np.eye(frame.dimension)])
    root = vector(x)
    coords = np.linalg.solve(
        2 * basis.T @ (root[:, None] * basis),
        basis.T @ (swssb_generator(6, 0.15) @ (root**2)),
    )
    radial = basis.T @ root
    force, info = model.force(
        x, 0.15, 4, 16, SolverConfig(iterations=100, rtol=1e-9), None
    )
    np.testing.assert_allclose(
        vector(force), basis @ (coords - radial * (coords @ radial)), atol=4e-9
    )
    assert info["converged"]
    rounded, cut = model.retract(x, 2)
    assert (
        abs(np.linalg.norm(vector(rounded) - root / np.linalg.norm(root)) - cut) < 1e-12
    )
