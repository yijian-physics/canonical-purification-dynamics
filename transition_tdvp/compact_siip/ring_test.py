"""Check the parity contraction against an independently built tangent matrix."""

import numpy as np

from ..general_offcritical.ring import Adapter as Previous
from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_observer import vector
from ..root_only_certified.ring_solver import Frame
from ..scalable_siip.ring_channel import generator, relative_root
from ..scalable_siip.ring_fused import project, symmetric_square
from ..unified_siip.adaptive import Config, evolve
from .ring import compact_generator
from .ring_action import ChargeAction
from .ring_round import rounded


def test_charge_projected_action_and_rounding():
    model = Previous(7, 0.44)
    cfg = Config(opening=0, cap=6, max_cap=6, adaptive_bond=False, atol=1e-3)
    _, state, rec = list(evolve(model, 0.08, cfg))[-1]
    assert rec["accepted"]
    for root in (model.initial(), state):
        frame = Frame(root)
        scaled = relative_root(root)
        basis = np.column_stack(
            [vector(frame.decode(v)) for v in np.eye(frame.dimension)]
        )
        exact = 2 * basis.T @ (vector(scaled)[:, None] * basis)
        apply = ChargeAction(frame, scaled)
        for seed in (12, 13):
            v = np.random.default_rng(seed).normal(size=frame.dimension)
            np.testing.assert_allclose(apply(v), exact @ v, atol=2e-13)
        square = symmetric_square(root)
        np.testing.assert_allclose(
            project(frame, compact_generator(7, 0.44), square),
            project(frame, generator(7, 0.44), square),
            atol=2e-13,
        )
        root1, err1 = rounded(square, 5)
        root2, err2 = tt.rounded(square, 5)
        np.testing.assert_allclose(vector(root1), vector(root2), atol=2e-13)
        np.testing.assert_allclose(err1, err2, atol=2e-13)


def test_batched_reference_generator():
    from ..spcg_galerkin_scaling.ring_reference import model_source
    from .ring_reference import model

    _, counts, _, gen = model(8, 0.44, batch_size=3)
    expected, _, _ = model_source(8, 0.44, "uniform")
    np.testing.assert_allclose(gen.toarray(), expected.toarray(), atol=3e-15)
    assert counts.sum() == 2**7
