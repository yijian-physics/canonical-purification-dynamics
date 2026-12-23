"""Fresh held-out sequences and isometric exterior checks. No solver code."""

import numpy as np
from scipy.linalg import svd
from unittest.mock import patch

from .baseline import obs, old
from ...cmi_loss_complexity.scramble.extend import embed

SEEDS = (512950, 512951, 512952)
MATCH = (0.01, 0.0, 3.25)
MODES = (
    ("early", "change"),
    ("extended", "preserve"),
    ("bridge_low", "change"),
    ("far7", "preserve"),
    ("far9", "preserve"),
    ("matched", "preserve"),
    ("matched", "change"),
    ("interacting", "preserve"),
    ("interacting", "change"),
)


def jobs():
    for seed in SEEDS:
        for name, mode in MODES:
            yield "new", name, mode, seed


def sequence(name, mode, seed):
    if name.startswith("far"):
        hi = 11 if name == "far7" else 12
        rng = np.random.default_rng([seed, hi, 20261220])
        yield []
        for d in range(16):
            yield [(j, obs.haar(rng)) for j in range(8 + d % 2, hi - 1, 2)]
    else:
        yield from obs.sequence_for("interacting" if name == "matched" else name, mode, seed)


class FarNine(obs.Interior9):
    """Keep the spectator register as a 16 by 2 isometry for reference contractions."""

    def __init__(self):
        super().__init__()
        self.iso = np.eye(16, dtype=complex)[:, [0, 8]]
        self.base = self.x[0]

    def export(self):
        self.q, r = np.linalg.qr(self.iso)
        tr = np.kron(np.eye(256), r)
        self.x = [tr @ self.base @ tr.conj().T]
        err = super().export()
        self.raw, tail = embed(self.raw, self.q)
        assert tail < 1.0e-10
        return err + tail

    def target(self, u):
        if not u:
            return self.raw
        y, tail = embed(super().target(u), self.q)
        assert tail < 1.0e-10
        return y


def frames(name, mode, seed):
    if name == "matched":
        with patch.object(obs, "INTERACTION", MATCH):
            yield from obs.frames("interacting", mode, seed)
        return
    if not name.startswith("far"):
        yield from obs.frames(name, mode, seed)
        return
    start = old.tick()
    f = obs.Exterior() if name == "far7" else FarNine()
    origin = f.n - 1
    charged = old.tick() - start
    sites = []
    for d, layer in enumerate(sequence(name, mode, seed)):
        start = old.tick()
        for i, gate in layer:
            assert i >= 8
            f.iso = np.einsum("ij,ajb->aib", gate, f.iso.reshape(2 ** (i - origin), 4, -1)).reshape(
                -1, 2
            )
            sites.append(i)
        assert np.linalg.norm(f.iso.conj().T @ f.iso - np.eye(2)) < 1.0e-11
        charged += old.tick() - start
        if d in obs.DEPTHS:
            start = old.tick()
            err = f.export()
            yield f, d, sites.copy(), charged + old.tick() - start - f.observation, err


def initial(o):
    try:
        return o.initial()
    except np.linalg.LinAlgError:

        def cuts(raw):
            y = obs.tt(raw)
            y.move_center(0)
            result = []
            for i in range(y.n - 1):
                a = y.tensors[i]
                m = a.reshape(-1, a.shape[-1])
                assert np.isfinite(m).all()
                u, s, v = svd(m, full_matrices=False, lapack_driver="gesvd")
                assert np.linalg.norm((u * s) @ v - m) < 1.0e-10
                y.tensors[i + 1] = np.tensordot(s[:, None] * v, y.tensors[i + 1], axes=(1, 0))
                result.append(s.tolist())
            return result

        with patch.object(obs, "svs", cuts):
            return dict(**o.initial(), observer_gesvd=True)
