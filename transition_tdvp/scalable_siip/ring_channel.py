"""Fixed-width physical generator for the periodic odd-sector population algebra."""

from functools import lru_cache

import numpy as np

from ..root_only_certified import ring_tt as tt
from ..spcg_galerkin_scaling.tensor_channel import _term
from ..swssb import ABSORB, SCRAMBLE


SYMBOL = np.array([0, 1, 1, 0])
IDENTITY = np.array([1.0, 0.0, 0.0, 1.0])


def join_operators(x, y):
    # tt.add specializes the physical dimension to two. Here it is four.
    cores = [np.concatenate((x.a[0], y.a[0]), axis=2)]
    for a, b in zip(x.a[1:-1], y.a[1:-1]):
        core = np.zeros((len(a) + len(b), 4, a.shape[-1] + b.shape[-1]))
        core[: len(a), :, : a.shape[-1]] = a
        core[len(a) :, :, a.shape[-1] :] = b
        cores.append(core)
    cores.append(np.concatenate((x.a[-1], y.a[-1]), axis=0))
    charge = [x.q[0]] + [np.r_[a, b] for a, b in zip(x.q[1:-1], y.q[1:-1])] + [x.q[-1]]
    return tt.Train(cores, charge)


@lru_cache(maxsize=8)
def generator(n, alpha):
    """Interior event automaton plus the three terms crossing the physical cut."""
    if n < 3 or not 0 <= alpha <= 1:
        raise ValueError("The ring requires at least three sites and a rate in [0, 1].")
    return event_operator(n, 1 - alpha, alpha, 1.0, SCRAMBLE)


def event_operator(n, absorb_rate, scramble_rate, loss_rate, scramble_table):
    # Index a paired local symbol as 2 * output + input.
    absorb = ABSORB.reshape((2,) * 4).transpose(0, 2, 1, 3).reshape(4, 4)
    scramble = (
        scramble_table.reshape((2,) * 6).transpose(0, 3, 1, 4, 2, 5).reshape(4, 4, 4)
    )
    tile = np.zeros((10, 4, 10))
    tile[0, :, 0] = tile[9, :, 9] = IDENTITY
    tile[0, :, 9] = (
        -loss_rate * IDENTITY
    )  # -n I after summing over the unique start site
    tile[0, :, 1:5] = np.eye(4)
    tile[1:5, :, 9] = absorb_rate * absorb
    tile[1:5, :, 5:9] = scramble_rate * scramble
    tile[5:9, :, 9] = np.eye(4)
    q = np.r_[0, SYMBOL, SYMBOL, 0]
    zero = np.zeros(1, dtype=int)
    op = tt.Train(
        [tile[:1]] + [tile] * (n - 2) + [tile[:, :, 9:]],
        [zero] + [q] * (n - 1) + [zero],
    )
    for sites, kernel, rate in (
        ([n - 1, 0], ABSORB, absorb_rate),
        ([n - 2, n - 1, 0], scramble_table, scramble_rate),
        ([n - 1, 0, 1], scramble_table, scramble_rate),
    ):
        if rate == 0:
            continue
        cores = _term(n, sites, kernel).tensors
        labels = [zero] + [zero if a.shape[-1] == 1 else SYMBOL for a in cores]
        op = join_operators(op, tt.scale(tt.Train(cores, labels), rate))
    return op


def apply(op, density):
    cores = []
    for a, b in zip(op.a, density.a):
        w = a.reshape(len(a), 2, 2, -1)
        core = np.einsum("loir,aib->laorb", w, b, optimize=True)
        cores.append(core.reshape(len(a) * len(b), 2, -1))
    q = [(a[:, None] ^ b).ravel() for a, b in zip(op.q, density.q)]
    return tt.Train(cores, q)


def relative_root(x):
    """Multiply the amplitudes by sqrt(2**(n-1)) without forming that scalar."""
    return tt.Train([x.a[0]] + [np.sqrt(2.0) * a for a in x.a[1:]], x.q)


def scaled_square(x):
    return tt.had(relative_root(x), x)


def source(x, alpha, work, compress=True):
    op = generator(x.n, alpha)
    rho, lost = tt.rounded(scaled_square(x), work)
    raw = apply(op, rho)
    b, discarded = tt.rounded(raw, work) if compress else (raw, 0.0)
    # The column-stochastic average event C has spectral norm <= a+(1-a)sqrt(2).
    c = alpha + (1 - alpha) * np.sqrt(2.0)
    allowance = x.n * (1 + c) * lost + discarded
    return b, float(allowance), max(raw.bond, op.bond)
