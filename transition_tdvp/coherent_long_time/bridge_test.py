"""Checks of the bridge's branch bound, generator ledger and score separation."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo

from . import tdvp
from .bridge import opening, step_lower
from .bridge_block import block_gap
from .tdvp_run import score


@pytest.mark.parametrize("n,width", [(4, 1), (5, 2), (5, 3)])
def test_block_bound_for_indefinite_hermitian_mpo(n, width):
    rng = np.random.default_rng(n + width)
    d = 2**n
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    a = (a + a.conj().T) / 2
    x = matrix_to_mpo(a, n)
    assert block_gap(x, width) <= np.sqrt(d) * np.linalg.eigvalsh(a)[0] + 5e-10
    assert block_gap(x, n) == pytest.approx(
        np.sqrt(d) * np.linalg.eigvalsh(a)[0], abs=2e-10
    )


def test_bridge_gap_and_density_ledger_on_small_chain():
    c = tdvp.Run(n=6, start=0.8, stop=1.2, chi=4, work=8, h=0.1)
    rows = []
    states = []
    tdvp.drive(
        c,
        rows.append,
        lambda t, x: states.append((t, x)),
        opening_fn=opening,
        step_sign=step_lower,
    )
    assert rows[-1]["kind"] == "completed"
    checkpoints = [r for r in rows if r["kind"] in ("opening", "accepted")]
    for (t, x), r in zip(states, checkpoints):
        assert r["lower"] <= np.sqrt(2**c.n) * np.linalg.eigvalsh(matrix(x))[0] + 1e-10
        assert score(c.n, t, x)["cp"] <= r["cp_bound"] + 1e-10
