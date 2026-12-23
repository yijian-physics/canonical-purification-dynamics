"""Functional tests independent of the precomputed curves."""

import unittest
from dataclasses import asdict

import numpy as np
from factor_tdvp.tangent_solver import matrix_to_mpo

from ..accumulation_control import lift
from ..accumulation_control.worker import operation
from ..multilayer_scaling.driven import matrix
from ..multilayer_scaling.worker import driver
from .adaptive import make
from .design import POLICIES, KICK, parent
from .projected import Grid, make as controller
from .worker import advance


class Kernels(unittest.TestCase):
    def test_same_input_same_truncation(self):
        rng = np.random.default_rng(341)
        n = 7
        x = rng.normal(size=(128, 128)) + 1j * rng.normal(size=(128, 128))
        r = x @ x.conj().T
        r /= np.linalg.norm(r)
        # The rank across cut 3 is generically 64. No symmetry assumptions.
        cores = matrix_to_mpo(r, n).tensors
        a = make(cores, dict(bath=1e-10))
        before = a.y.tensors
        self.assertLess(np.linalg.norm(matrix(before) - r), 1e-11)
        u = np.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))[0]
        e = dict(event=6, j=2, U=parent.encode(u), op="kick")
        full = np.kron(np.eye(4), np.kron(u, np.eye(4)))
        target = full @ r @ full.conj().T
        ranks = []
        for cut in [1e-10, KICK, 0.25]:
            z, info, _ = advance(make(cores, dict(bath=1e-10)), before, e, 30, cut)
            zz, ii, _ = advance(controller(POLICIES["published"]), before, e, 30, cut)
            got = [z[j].shape[-1] for j in (2, 3)]
            self.assertEqual(got, [zz[j].shape[-1] for j in (2, 3)])
            self.assertAlmostEqual(ii["discard"], info["discard"], places=11)
            self.assertLess(np.linalg.norm(matrix(z) - matrix(zz)), 1e-10)
            self.assertLessEqual(info["discard"], cut**2)
            self.assertAlmostEqual(
                np.linalg.norm(matrix(z) - target), info["displacement"], places=10
            )
            # Independently Schmidt-decompose across the left affected cut.
            paired = target.reshape((2,) * (2 * n)).transpose(
                [j for i in range(n) for j in (i, i + n)]
            )
            s = np.linalg.svd(paired.reshape(4**3, -1), compute_uv=False)
            self.assertLessEqual(np.linalg.norm(s[got[0] :]) ** 2, cut**2 / 2 + 1e-14)
            self.assertGreater(np.linalg.norm(s[got[0] - 1 :]) ** 2, cut**2 / 2)
            ranks.append(got[0])
        self.assertGreater(ranks[0], 32)
        self.assertGreater(ranks[0], ranks[-1])

    def test_published_choices(self):
        y = matrix_to_mpo(np.eye(32) / np.sqrt(32), 5).tensors
        a = make(y, dict(bath=0.001))
        b = lift.make(y, 25)
        for k in (
            "width",
            "m",
            "eps",
            "reg",
            "balanced",
            "grow",
            "feedback",
            "limit",
            "small",
            "horizon",
        ):
            self.assertEqual(getattr(a, k), getattr(b, k))
        for k, v in asdict(a.p).items():
            if k not in ("cap", "cut"):
                self.assertEqual(v, getattr(b.p, k))
        e = dict(event=1, op="bath", j=0, q=0.0)
        z, info, _ = advance(a, a.y.tensors, e, 20, KICK)
        self.assertEqual(info["discard"], 0.0)
        self.assertLess(np.linalg.norm(matrix(z) - matrix(y)), 1e-11)
        with self.assertRaises(ValueError):
            make(y, dict(bath=0.0))

    def test_projected_grid_with_published_settings(self):
        y = matrix_to_mpo(np.diag(np.linspace(0.1, 1.0, 32)), 5).tensors
        y[-1] /= np.linalg.norm(matrix(y))
        published = controller(POLICIES["published"])
        copy = Grid(25, budget="legacy", stopping="legacy")
        copy.settings = POLICIES["published"]
        for p, expected in [
            (2e-6, "complete"),
            (0.5, "unsafe numerical endpoint"),
            (0.5, "complete"),
        ]:
            if p == 0.5 and expected == "complete":
                y = matrix_to_mpo(np.diag([1.0] + [0.0] * 31), 5).tensors
            t = driver.exposure(p)[0]
            aa, first = published.expose(y, operation(0, "xx"), t)
            bb, second = copy.expose(y, operation(0, "xx"), t)
            self.assertEqual(first["status"], expected)
            for k in ("status", "backend", "orbit_allowed", "corrections", "matvecs"):
                self.assertEqual(first[k], second[k])
            self.assertLess(np.linalg.norm(matrix(aa[-1][1]) - matrix(bb[-1][1])), 1e-12)
