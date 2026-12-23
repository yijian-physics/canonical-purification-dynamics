"""Exact preparation, diagnostics and commuting frame changes for Test B."""

import json
from time import perf_counter
from hashlib import sha256
from pathlib import Path
from dataclasses import asdict
import numpy as np
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from ...adaptive_local_lift import local, refined, solver
from ...compact_siip import ranked
from ...dynamical_markov import reference as ref, bridge as br
from ...cmi_loss_lift.s120 import reduced, unfold
from ...dynamical_markov.lift_prefix import optimum
from ...local_lift_comparison import core

HERE = Path(__file__).resolve().parent
CASES = {
    "strong": (0.5, 0.15, 2.0, 0),
    "uncoupled": (0.2, 0.5, 0.0, 0),
    "early": (0.01, 0.0, 4.0, 0),
    "bridge_low": (0.001, -np.expm1(-0.001), 0.5, 3),
    "bridge_high": (0.5, 0.5, 4.0, 3),
}
DEPTHS = (0, 1, 2, 4, 8, 16)
SEEDS = range(120197, 120202)
SWAP = np.eye(4)[[0, 2, 1, 3]]


def sources():
    import importlib

    modules = (
        ranked,
        importlib.import_module("transition_tdvp.compact_siip.orbit"),
        local,
        solver,
        refined,
    )
    paths = [Path(md.__file__) for md in modules]
    names = [p.name for p in paths]
    result = {name: sha256(p.read_bytes()).hexdigest() for name, p in zip(names, paths)}
    for md in ranked, local:
        result[md.__name__] = sha256(
            json.dumps(asdict(md.Policy()), sort_keys=True).encode()
        ).hexdigest()
    assert list(result.values()) == [
        "020c2f07e49dbdfab7bde9bacf4476aa4db5bb9dcebe8de2f6d5f070da113a9f",
        "8ec50454f2bacd172e864c2df7667563fb348354af2504a0b5f92cac07cf5665",
        "57fb926e416a0ce718fe9a5d2bb285bf3b55d2a900d4e7874e5bcb86e26f4188",
        "0ebe4ec27ee0b1d10059e52632c6b4eb11e5e79ef7e0a79e1bec6252cb785773",
        "5a220cf3ee08be07ce2db47edccc9745d2d25f2e7361c0f774e0890519b916bc",
        "a8240628c0a1ee9dc8dfc158887f305a89c70b467f4c053034f946cddb030cc4",
        "94a1019b1f5cee4f16e559e5b39c577cef5ccdc3ac55b8b8f60e74ca54ff602f",
    ]
    return result


def haar(rng):
    q, r = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    return q * (r.diagonal() / abs(r.diagonal()))


def sequence(case, mode, seed):
    # Each connected component starts at its leftmost site.
    parts = (
        {
            "preserve": [(0, 3), (13, 16)],
            "change": [(0, 5), (5, 7), (9, 11), (11, 16)],
        }[mode]
        if CASES[case][3]
        else ([(5, 7)] if mode == "change" else [])
    )
    rng = np.random.default_rng([seed, list(CASES).index(case), int(mode == "change")])
    yield []
    for d in range(max(DEPTHS)):
        yield [(i, haar(rng)) for lo, hi in parts for i in range(lo + d % 2, hi - 1, 2)]


def conjugate(y, index, gate):
    x = np.einsum("ij,ajb->aib", gate, y.reshape(2**index, 4, -1)).reshape(y.shape)
    x = np.einsum("ij,ajb->aib", gate.conj(), x.T.reshape(2**index, 4, -1))
    return x.reshape(y.shape).T


def local_flip(y, mask):
    f = np.arange(len(y)) ^ mask
    return y[np.ix_(f, f)]


def bridge_factors(half, k, side):
    n = len(half).bit_length() - 1
    a = unfold(half, n, n - k if side == 0 else 0, k)
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    mask = 3 if side == 0 else (3 << (2 * k - 2))
    keep = s > 1e-13
    left = u[:, keep]
    return left, left[np.arange(len(u)) ^ mask], s[keep]


def bridge_opt(parts):
    # Compress both halves on the common exterior basis of X and F X.
    (a, c, s), (b, d, t) = parts
    A, C = np.hsplit(np.linalg.qr(np.hstack((a, c)), mode="r"), 2)
    B, D = np.hsplit(np.linalg.qr(np.hstack((b, d)), mode="r"), 2)
    weight = np.kron(s, t)
    f, g = br.WEIGHTS
    value = np.linalg.svd(
        (f * np.kron(A, B) + g * np.kron(C, D)) * weight**2, compute_uv=False
    ).sum()
    return np.sqrt(max(0.0, 2 - 2 * value))


def make(case, spectators=None):
    t, p, v, pad = CASES[case]
    if not pad:
        return Frame([ref.root(ref.bath_layer(ref.rho(7, v, t), p))])
    x = ref.root(ref.bath_layer(ref.rho(5, v, t), p))
    z = np.zeros((2 ** (pad if spectators is None else spectators),) * 2)
    z[0, 0] = 1
    return Frame([np.kron(z, x), np.kron(x, z)])


class Frame:
    def __init__(self, blocks):
        self.x = blocks
        self.h = len(blocks[0]).bit_length() - 1
        self.n = self.h * len(blocks)
        self.j = self.n // 2 - 1
        self.w = 4 if self.n == 7 else 6
        self.r = self.w + 2

    def rotate(self, layer):
        for i, gate in layer:
            assert np.linalg.norm(gate.conj().T @ gate - np.eye(4)) < 1e-12
            h, j = divmod(i, self.h)
            assert j < self.h - 1
            self.x[h] = conjugate(self.x[h], j, gate)

    def export(self):
        factors = [matrix_to_mpo(a, self.h) for a in self.x]
        gap = sum(np.linalg.norm(matrix(y) - a) for a, y in zip(self.x, factors))
        assert gap < 1e-10
        self.raw = [a for f in factors for a in f.tensors]
        stamp = perf_counter()
        self.dens = [a @ a.conj().T for a in self.x]
        self.mask = 3 << (self.n - self.j - 2)
        self.rho = self.dens[0]
        self.cache = {}
        if self.n == 7:
            self.output = (1 - br.A) * self.rho + br.A * local_flip(self.rho, self.mask)
            self.z = ref.root(self.output)
        else:
            for i, y in enumerate(self.x):
                x = local_flip(y, 1 if i == 0 else 1 << (self.h - 1))
                assert np.linalg.norm(x @ y) < 1e-11
        self.observation = perf_counter() - stamp
        return gap

    def target(self, u):
        if u == 0:
            return self.raw
        q = -0.5 * np.expm1(-2 * u)
        if self.n == 7:
            z = (
                self.z
                if u == br.S
                else ref.root((1 - q) * self.rho + q * local_flip(self.rho, self.mask))
            )
            return matrix_to_mpo(z, self.n).tensors
        out = self.raw.copy()
        a, b = out[self.j : self.j + 2]
        out[self.j] = np.concatenate([np.sqrt(1 - q) * a, np.sqrt(q) * a[:, ::-1, :]], axis=2)
        out[self.j + 1] = np.concatenate([b, b[:, ::-1, :]], axis=0)
        return out

    def window(self, w):
        off = self.n // 2 - w // 2
        if self.n == 7:
            return reduced(self.rho, self.n, range(off, off + w))
        k = w // 2
        return np.kron(
            reduced(self.dens[0], self.h, range(self.h - k, self.h)),
            reduced(self.dens[1], self.h, range(w - k)),
        )

    def geometry(self, w):
        if w in self.cache:
            return self.cache[w]
        k = w // 2
        left = self.n // 2 - k
        a = self.window(w)
        b = br.channel(a, k)
        buf = [i for i in range(w) if i not in (k - 1, k)]
        if self.n == 7:
            ent = ref.entropy(self.rho)
            be = ref.entropy(reduced(self.rho, 7, [0, 1, 4, 5, 6]))
            diff = ref.entropy(self.output) - ent
            best = optimum(unfold(self.x[0], 7, left, w), unfold(self.z, 7, left, w))
        else:
            be = sum(
                ref.entropy(reduced(z, self.h, range(i, i + self.h - 1)))
                for i, z in enumerate(self.dens)
            )
            ent = sum(map(ref.entropy, self.dens))
            diff = br.ENT
            best = bridge_opt(self.factors(w))
        ci = ref.entropy(a) + be - ent - ref.entropy(reduced(a, w, buf))
        co = ref.entropy(b) + be - ent - diff - ref.entropy(reduced(b, w, buf))
        loss = diff - ref.entropy(b) + ref.entropy(a)
        assert (
            abs(ci - co - loss) < 1e-9 and best <= np.sqrt(max(0, -2 * np.expm1(-loss / 2))) + 2e-7
        )
        self.cache[w] = dict(ci=ci, co=co, loss=loss, optimum=best)
        return self.cache[w]

    def factors(self, w):
        return [bridge_factors(a, w // 2, i) for i, a in enumerate(self.x)]

    def apply(self, gate, w):
        if self.n == 7:
            m = self.n // 2 - w // 2
            a, b = [unfold(y, 7, m, w) for y in (self.x[0], self.z)]
        else:
            (u, v, s), (x, y, t) = self.factors(w)
            a = np.kron(u * s, x * t)
            b = br.WEIGHTS[0] * a + br.WEIGHTS[1] * np.kron(v * s, y * t)
        return np.linalg.norm(gate.act(a[None])[0] - b)

    def fresh(self, w, r):
        a = self.window(r)
        g = core.fit(a, br.channel(a, r - r // 2), (r - w) // 2, w)
        return self.apply(g, w)

    def spectra(self):
        # On a bridge the output branches are orthogonal on both halves.
        ev = [np.linalg.eigvalsh(a) for a in self.dens]
        if self.n == 7:
            return [ev[0], np.linalg.eigvalsh(self.output)]
        joint = np.kron(*ev)
        post = np.kron(joint, [1 - br.A, br.A])
        post = np.sort(post)[-len(joint) :]
        return [np.sort(joint), post]
