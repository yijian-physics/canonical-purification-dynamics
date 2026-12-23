"""Regression of the tiled central projection against direct physical amplitudes."""

import numpy as np
import pytest
from .stream import _RotatedWindow, _schmidt
from .tensor import ConditionalRing, _parities
from .lift import apply_rotations, event, rotations


def test_streamed_rows_charge_singular_values_and_projection_loss():
    state = ConditionalRing(12, 12, "pairs", "natural")
    state.step(0.3, 0.21, 1)
    start, left, right = 1, 2, 3
    width = left + 3 + right
    p = state.marginal(start, width)
    u = rotations(p, event(0.3, 0.17), left, right)
    block = state._block(start, start + width)
    direct = apply_rotations(block, u, left, right).reshape(
        len(block) * (1 << left), -1
    )
    matrix = _RotatedWindow(state.tensors[start : start + width], left, u)
    out = np.zeros_like(direct)
    for i, a in matrix.tiles():
        out[i] = a
    np.testing.assert_allclose(out, direct, atol=4e-15)
    rq = (state.q[start][:, None] ^ _parities(1 << left)).ravel()
    cq = (_parities(8 << right)[:, None] ^ state.q[start + width]).ravel()
    a, b, q, outside, drop, passes = _schmidt(
        matrix, rq, cq, 3, np.random.default_rng(1331)
    )
    assert passes in (2, 4)
    resid = np.linalg.norm(direct - a @ b) ** 2
    floor = np.sum(np.linalg.svd(direct, compute_uv=False)[3:] ** 2)
    assert resid == pytest.approx(outside + drop, abs=5e-13)
    assert resid < floor + 1e-10
    assert np.all(a[rq[:, None] != q[None, :]] == 0)


@pytest.mark.parametrize("prep", ("pairs", "uniform"))
def test_untruncated_stream_agrees_with_moving_cut_at_every_step(prep):
    a = ConditionalRing(8, 16, prep, "stream", 2)
    b = ConditionalRing(8, 16, prep, "moving")
    for _ in range(3):
        a.step(0.05, 0.125, 2)
        b.step(0.05, 0.125, 2)
        assert a.order == b.order
        np.testing.assert_allclose(a.dense(), b.dense(), atol=7e-13)
    assert a.seam_cut < 1e-22
    assert a.stream_passes > 0


def test_temporary_seam_bonds_return_to_regular_cap():
    a = ConditionalRing(12, 4, "pairs", "moving", 2)
    a.step(0.05, 0.25, 1)
    assert 0 < a.seam_round <= a.seam_cut
    assert a.bond_dimension() <= 4
    assert abs(np.linalg.norm(a.dense()) - 1) < 4e-14


def test_factored_actions_match_full_matrix_for_asymmetric_buffers_and_bonds():
    from .stream import _ContractedWindow

    rng = np.random.default_rng(198)
    # Mixed virtual sizes and non-symmetric random coefficients exercise both
    # the orientation of the physical indices and the transpose action.
    ranks = [3, 4, 5, 6, 4, 6, 7, 5, 2, 4]
    cores = [rng.normal(size=(a, 2, b)) for a, b in zip(ranks, ranks[1:])]
    turn = rng.normal(size=(64, 8, 8))
    model = _ContractedWindow(cores, 4, turn)
    explicit = np.zeros((model.rows, model.cols))
    for idx, a in model.tiles():
        explicit[idx] = a
    r = rng.normal(size=(model.cols, 7))
    l = rng.normal(size=(model.rows, 5))
    np.testing.assert_allclose(
        model.right_action(r), explicit @ r, rtol=1e-12, atol=2e-10
    )
    np.testing.assert_allclose(
        model.left_action(l), l.T @ explicit, rtol=1e-12, atol=2e-10
    )


def test_checkpoint_continues_signed_gauge_and_random_stream(tmp_path):
    from .asymmetric_scaling import _checkpoint, _resume

    x = ConditionalRing(8, 8, "pairs", "stream", 2)
    x.step(0.05, 0.125, 2)
    path = tmp_path / "check.npz"
    _checkpoint(x, path)
    y = ConditionalRing(8, 8, "pairs", "stream", 2)
    _resume(y, path)
    assert x.order == y.order and x.center == y.center
    for a, b in zip(x.q, y.q):
        np.testing.assert_array_equal(a, b)
    assert x._stream_rng.bit_generator.state == y._stream_rng.bit_generator.state
    x.step(0.05, 0.1, 2)
    y.step(0.05, 0.1, 2)
    np.testing.assert_array_equal(x.dense(), y.dense())
