"""Offline check of the orthogonal-branches simplification. Never used in a fit."""

import json, threading
from pathlib import Path
import numpy as np
from .solver import Context, old, embed, norm
from .predict import rows, adj
from .isolated.inputs import bridge_rows
from ..cmi_loss_complexity import interior as m
from ..cmi_loss_complexity.joins import run as join


def direct(y):
    n = len(y)
    j = n // 2 - 1
    l = j - 1
    state = Context(n, y=y)
    state.y.move_center(j)
    X = rows(old.block(state.y, l, 4), 0, 4)
    M = X @ adj(X)
    D = old.lift_basis(embed(np.kron(m.ref.X, m.ref.X), 1, 4), 4)
    C = np.sqrt(1 - m.Q) * np.eye(len(D)) + np.sqrt(m.Q) * D
    h = C @ M
    formats = []
    for shift in (0.0, 1.0e-14, 1.0e-12, 1.0e-10):
        u, s, v = np.linalg.svd(h + shift * np.eye(len(D)), full_matrices=False)
        U = u @ v
        formats.append((shift, U, norm(adj(U) @ U - np.eye(len(U)))))
    return C, formats, norm(X), np.trace(D @ M).real


def experiments():
    n = 5
    j = 1
    for sign in (1.0, -1.0):
        for eps in [0.0, 1e-9, 1e-6, 0.02] if sign > 0 else [0.0]:
            # X has a second nonzero eigenvector, and an independently varied
            # leakage into the flip of |00000>. The sign changes only the amplitude.
            x = np.zeros((32, 32))
            x[0, 0], x[1, 1], x[12, 12] = np.sqrt(1 - 0.04**2 - eps**2), sign * 0.04, eps
            rho = x @ adj(x)
            b = m.flip(rho, j, 2)
            y = m.matrix_to_mpo(x, n).tensors
            z = m.ref.root((1 - m.Q) * rho + m.Q * b)
            yield (
                "synthetic",
                eps,
                y,
                m.unfold(x, n, 0, 4),
                m.unfold(z, n, 0, 4),
                min(np.linalg.eigvalsh(x)),
                norm(rho @ b),
            )
    for p in (0.0, 0.5):
        n = 7
        rho = m.ref.bath_layer(m.ref.rho(n, 0.25, 0.2), p)
        b = m.flip(rho, 2, 2)
        x, z = m.ref.root(rho), m.ref.root((1 - m.Q) * rho + m.Q * b)
        yield (
            "interior",
            p,
            m.matrix_to_mpo(x, n).tensors,
            m.unfold(x, n, 1, 4),
            m.unfold(z, n, 1, 4),
            min(np.linalg.eigvalsh(x)),
            norm(rho @ b),
        )
    for p in (0.0, 0.5):
        rho, x, y, _ = join.prepare(5, 2.0, 0.01, p)
        X, _, Z = bridge_rows(x, x, 5, 4)
        f = np.arange(32)
        orth = np.prod([norm(rho @ rho[np.ix_(f ^ k, f ^ k)]) for k in (1, 16)])
        yield "bridge", p, y, X, Z, min(np.linalg.eigvalsh(x)), orth


def records():
    for case, p, y, X, Z, minimum, orth in experiments():
        C, us, size, signed = direct(y)
        assert abs(size - norm(X)) < 1e-8
        _, _, g, _ = Context(len(y), y=y).step(m.Op("mix", len(y) // 2 - 1, 2, m.Q))
        for shift, U, defect in us:
            yield dict(
                case=case,
                parameter=p,
                minimum=minimum,
                overlap=signed,
                orthogonality=orth,
                shift=shift,
                defect=defect,
                formula=norm(C @ X - Z),
                polar=norm(U @ X - Z),
                stability=norm((U - us[0][1]) @ X),
                combined=norm(g.act(X[None])[0] - Z),
                optimum=m.optimum(X, Z),
            )


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    values = list(records())
    for r in values[::4]:
        print(r)
    Path(__file__).with_suffix(".json").write_text(json.dumps(values, indent=1) + "\n")
