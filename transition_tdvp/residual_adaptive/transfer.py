"""Held-out full-rank transfer path. This module only prepares inputs and grades results."""

from functools import reduce

import numpy as np
from scipy.linalg import expm

from ..multilayer_scaling.driven import LOSS_RADIUS, ROOT_RADIUS, WIDTHS
from ..multilayer_scaling.driven_test import (
    conditional_information,
    full_map,
    full_spectrum,
)
from ..noncommuting_drive.protocol import decode, encode
from .observe import z


def _schedule():
    """Nonuniform product, changed bath order and a pulse that breaks spin parity."""
    eye = np.eye(2)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    zmat = np.diag([1.0, -1.0])

    def kron(*factors):
        return reduce(np.kron, factors)

    rho = kron(
        *[
            (eye + 0.32 * np.cos(t) * x + 0.29 * np.sin(t) * y + 0.48 * zmat) / 2
            for t in np.arange(7) * 0.87
        ]
    )
    h = 0.46 * kron(y, x, zmat) - 0.33 * kron(x, zmat, eye) + 0.27 * kron(eye, y, x)
    g = expm(-1j * h)
    assert np.linalg.norm(g.conj().T @ g - np.eye(8)) < 1e-13
    events = []
    k = 0
    for l, sites in enumerate(((4, 0, 2), (2, 4, 0), (0, 4, 2)), 1):
        for j in sites:
            k += 1
            events.append(
                {"event": len(events) + 1, "op": "bath", "j": j, "q": 0.02, "layer": l, "k": k}
            )
        if l < 3:
            events.append(
                {
                    "event": len(events) + 1,
                    "op": "kick",
                    "j": 2 * l - 1,
                    "U": encode(g),
                    "layer": l,
                    "k": k,
                }
            )
    return rho, events


def transfer():
    """Return (initial root, event list, roots including input, event rows)."""
    n = 7
    a, events = _schedule()
    assert np.linalg.eigvalsh(a)[0] > 0
    y, h = full_spectrum(a)
    sigma = y.copy()
    roots = [y]
    rows = []
    for e in events:
        j = e["j"]
        kick = e["op"] == "kick"
        pair = n // 2 - 1 if kick else j
        before = conditional_information(a, h, n, pair)
        if kick:
            u = np.kron(np.eye(1 << j), np.kron(decode(e["U"]), np.eye(1 << (n - 3 - j))))

            def step(x, u=u):
                return u @ x @ u.conj().T

            b = step(a)
            sigma = step(sigma)
        else:
            b = full_map(a, n, j, e["q"])
        root, h1 = full_spectrum(b)
        after = conditional_information(b, h1, n, pair)
        row = {k: v for k, v in e.items() if k != "U"}
        row.update(
            partition_j=pair,
            omitted=float(np.linalg.norm(root - sigma)),
            omit_radius=2 * ROOT_RADIUS,
            z=z(root),
            z_omitted=z(sigma),
            entropy=h1,
            entropy_gain=h1 - h,
            root_residual=float(np.linalg.norm(root @ root - b)),
            min_eigenvalue=float(np.linalg.eigvalsh(b)[0]),
        )
        row["z_signal"] = float(np.linalg.norm(np.subtract(row["z"], row["z_omitted"])))
        assert (
            row["min_eigenvalue"] > 0
            and row["root_residual"] < 1e-12
            and abs(np.trace(b) - 1) < 1e-12
        )
        if kick:
            row["root_covariance"] = float(np.linalg.norm(root - step(roots[-1])))
            assert row["root_covariance"] < ROOT_RADIUS
            delta = step(full_map(a, n, 2, 0.02)) - full_map(b, n, 2, 0.02)
            row["commutator_norm"] = float(np.linalg.norm(delta))
            assert row["commutator_norm"] > 1e-10
        for w in WIDTHS:
            row[f"cmi_before{w}"] = before[w]
            row[f"cmi_after{w}"] = after[w]
            row[f"L{w}"] = before[w] - after[w]
            row[f"e{w}"] = LOSS_RADIUS
            assert kick or row[f"L{w}"] >= -LOSS_RADIUS
        a, h = b, h1
        rows.append(row)
        roots.append(root)
    return y, events, roots, rows
