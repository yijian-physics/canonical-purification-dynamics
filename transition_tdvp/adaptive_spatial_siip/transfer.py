"""Physical inputs, generators and scoring for six direct spatial transfer cases.

No classical or mode-space state enters a candidate force. Legacy charts are
used only once to supply exactly the prescribed input and again for scoring.
"""

from time import perf_counter

import numpy as np
from factor_tdvp.tangent_solver import matrix, tn

from ..dynamical_markov.legacy import transfer as legacy
from ..general_offcritical.pump import pump_generator
from ..general_offcritical.spin import generator_cores
from ..loss_siip import ring, spin
from ..pump_scaling.kernels import round_root
from ..swssb_tables import ABSORB, SCRAMBLE

CASES = tuple(legacy.CASES)


def mpo(y):
    x = tn.MPS(len(y), max_bond=max(a.shape[-1] for a in y))
    x.tensors = list(y)
    x.center = x.n - 1
    return x


def _contract(a):
    """Export for small reference calculations only."""
    return matrix(mpo(a))


def project_diagonal(a):
    z = np.zeros((len(a), 4, a.shape[-1]), complex)
    z[:, ::3, :] = a
    return z


def events(n, alpha=0.8):
    """Physical CP reset on every periodic triple, including both seam terms.

    The output and input words are measured in the physical computational
    basis. Spectators see the full identity superoperator, preserving their
    coherences. The -n I part damps coherences of the active words.
    """
    if n < 3:
        raise ValueError("at least three sites")
    transition = (1 - alpha) * np.kron(ABSORB, np.eye(2)) + alpha * SCRAMBLE
    g = transition.reshape((2,) * 6).transpose(0, 3, 1, 4, 2, 5).reshape(4, 4, 4)
    basis = np.zeros((4, 4, 4))
    for i in range(4):
        basis[i, 3 * (i // 2), 3 * (i % 2)] = 1.0
    identity = np.eye(4).ravel()
    emit = basis.reshape(4, 16)
    bulk = np.zeros((10, 16, 10))
    bulk[0, :, 0] = bulk[-1, :, -1] = identity
    bulk[0, :, -1] = -identity
    bulk[0, :, 1:5] = emit.T
    bulk[1:5, :, 5:9] = np.einsum("abc,bj->ajc", g, emit)
    bulk[5:9, :, -1] = emit
    ops = ring.Train([bulk[:1]] + [bulk] * (n - 2) + [bulk[:, :, -1:]])
    idle = np.eye(4)[:, None, :] * identity[None, :, None]
    for i, order in ((1, (1, 2, 0)), (n - 2, (2, 0, 1))):
        word = [emit.T[None]] + [idle] * (n - 2) + [emit[:, :, None]]
        word[i] = np.einsum("abc,bj->ajc", g.transpose(order), emit)
        ops = ring.add(ops, ring.Train(word))
    train, _ = ring.rounded(ops, ops.bond)
    return [c.reshape(len(c), 4, 4, -1) for c in train.a]


def physical_generator(name, n, gamma=0.0):
    if name == "SWSSB":
        return events(n)
    if name == "S120":
        return [w.copy() for w in generator_cores(n, gamma)]
    if name == "pump":
        return [w.copy() for w in pump_generator(n, gamma)]
    raise ValueError(name)


def initial(name, prep):
    """Exactly the prescribed six-site clocks and input, including the vacuum opening."""
    tick = perf_counter()
    model, export, times = legacy.load(name, prep)
    raw = model.initial()
    prepare = perf_counter() - tick
    tick = perf_counter()
    if name == "SWSSB":
        y = [project_diagonal(a) for a in raw.a]
    elif name == "S120":
        y = [a.copy() for a in raw.tensors]
    else:
        # The positive clock and first-order angle opening are part of the
        # supplied benchmark inputs. Neither angle is propagated here.
        x = spin.supplied(export(raw), 6, 64)
        y = round_root(x, 64, relative_tol=1.0e-13)[0].tensors
    conversion = perf_counter() - tick
    tick = perf_counter()
    gen = physical_generator(name, 6)
    generator_time = perf_counter() - tick
    tick = perf_counter()
    conversion_error = np.linalg.norm(_contract(y) - export(raw))
    return (
        y,
        list(times),
        gen,
        dict(
            prepare_s=prepare,
            conversion_s=conversion,
            generator_s=generator_time,
            conversion_error=float(conversion_error),
            observer_s=perf_counter() - tick,
        ),
    )


def direct(name, prep):
    return initial(name, prep)[:3]


def dense_score(y, goal):
    a = _contract(y)
    negative = np.linalg.eigvalsh((a + a.conj().T) / 2)
    return dict(
        error=np.linalg.norm(a - goal),
        norm_drift=abs(np.linalg.norm(a) - 1),
        skew=np.linalg.norm(a - a.conj().T),
        negative=np.linalg.norm(negative[negative < 0.0]),
    )


def scores(name, prep, states):
    refs = legacy.reference(name, prep, [t for t, _ in states])
    return [dict(t=t, **dense_score(y, goal)) for (t, y), goal in zip(states, refs)]
