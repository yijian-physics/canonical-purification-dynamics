"""Small deterministic checks run without spin snapshots."""

import inspect, unittest
from unittest.mock import patch
import numpy as np
from . import engine as g
from .transfer import transfer
from ..adaptive_bond_scaling.design import design, hash_obj
from ..noncommuting_drive.protocol import encode
from ..multilayer_scaling.grade import assess
from .run import read, PLAN, schedule, jobs, tag


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def matrix(self, n):
        a = self.rng.standard_normal((2**n, 2**n, 2)) @ np.array([1.0, 1j])
        x = g.square(a)
        return x / g.norm(x)

    def test_basis(self):
        x = self.matrix(5)
        b = g.pauli(x, 5)
        np.testing.assert_allclose(g.physical(b), x, atol=1e-14)
        self.assertAlmostEqual(g.norm(b), g.norm(x))

    def test_canonical(self):
        x = self.matrix(5)
        z, m = g.schmidt(x, 5, 0.35)
        s = np.linalg.svd(g.pauli(x, 5).reshape(16, -1), compute_uv=False)
        self.assertLessEqual(m["discard"], 0.35**2)
        self.assertGreater(s[m["chi"] - 1] ** 2 + m["discard"], 0.35**2)
        self.assertAlmostEqual(g.norm(g.unpack(z, 5) - x) ** 2, 2 * (1 - np.sqrt(1 - m["discard"])))

    def test_support(self):
        x = g.pauli(self.matrix(5), 5)
        b = g.pauli(self.matrix(5), 5)
        for w, left in [(2, 1), (4, 1), (5, 0)]:
            z, m = g.fit(x, b, left, w)

            def flat(u):
                return np.moveaxis(u, range(left, left + w), range(w)).reshape(4**w, -1)

            np.testing.assert_allclose(flat(z).T @ flat(z), flat(x).T @ flat(x), atol=2e-13)
            self.assertLess(m["unitarity"], 1e-11)
            if w == 5:
                self.assertLess(g.norm(z - b), 1.0e-11)

    def test_frozen(self):
        p = read(PLAN)
        self.assertEqual(p["jobs"], list(map(tag, jobs())))
        for spec, h in p["specs"].items():
            c, d = spec.split("-")
            e = schedule(c, int(d))
            self.assertEqual(hash_obj(e), h["schedule"])
            if c.endswith("uniform") and d == "75":
                self.assertEqual(len(e), 374)
                self.assertEqual(h["baths"], 300)
                self.assertEqual(h["groups"], 374)

    def test_kick(self):
        u = np.linalg.qr(self.rng.normal(size=(8, 8)) + 1j * self.rng.normal(size=(8, 8)))[0]
        e = dict(op="kick", j=1, U=encode(u))
        x = self.matrix(5)
        a = np.kron(np.eye(2), np.kron(u, np.eye(2)))
        np.testing.assert_allclose(g.conjugate(5, e)(x), a @ x @ g.adj(a), atol=1e-14)
        self.assertIsNone(g.half(e))

    def test_schedule(self):
        merged = design("9dmerged")[-1]
        split = design("9dsplit")[-1]
        grouped = g.groups(split, "prefix")
        self.assertEqual(len(grouped), 24)
        self.assertEqual(len(g.groups(split, "raw")), 324)
        self.assertEqual(sum(map(len, grouped)), 324)
        for m, group, only in zip(merged, grouped, g.groups(split, "end")):
            self.assertEqual(group[-1:], only)
            _, e = group[-1]
            self.assertEqual(e["op"], m["op"])
            self.assertEqual(e["j"], m["j"])
            if m["op"] == "bath":
                self.assertAlmostEqual(e["q"], m["q"], 14)
                h = g.half(m)
                self.assertAlmostEqual(g.compose(h["q"], h["q"]), m["q"], 15)
            else:
                self.assertEqual(e["U"], m["U"])
        for i in [4, 17, 80, 163]:
            self.assertEqual(
                [p for group in grouped for p in group][:i],
                [p for group in g.groups(split[:i], "prefix") for p in group],
            )
        self.assertIsNone(g.half(dict(op="bath", q=0.7, j=0)))

    def test_feedback(self):
        x = self.matrix(5)
        s = g.Solver(x, "lift", 10)
        state = s.start
        for i, e in enumerate(
            [dict(op="bath", j=1, q=0.07), dict(op="kick", j=0, U=encode(np.eye(8)))], 1
        ):
            z, m = s.update(state, e, i)
            inp = g.unpack(state[0], 5)
            out = g.unpack(z[0], 5)
            d = g.square(inp) + g.unpack_defect(state[1])
            q = e.get("q", 1.0)
            target = (1 - q) * d + q * g.conjugate(5, e)(d)
            self.assertLess(
                g.norm(g.square(out) + g.unpack_defect(z[1]) - target),
                m["rounding"] + m.get("substep", {}).get("rounding", 0.0) + 1e-12,
            )
            state = z

    def test_projection(self):
        x = self.matrix(5)
        u, v = g.direction(x, self.matrix(5) * 0.002, "siip", 0.001)
        self.assertLess(v["active"], x.size)
        self.assertLess(g.norm(u - g.adj(u)), 1e-12)
        self.assertTrue(np.isfinite(u).all())

    def test_rollback(self):
        s = g.Solver(self.matrix(4), "siip", 12)
        a, b, c = (object() for _ in range(3))
        m = dict(reason="rejected", tol=0.0001, it=[], defect=1.0)
        for defect, expected in ((0.94, c), (0.97, a)):
            with patch.object(
                s,
                "proposal",
                side_effect=[
                    ((s.initial, a), m.copy()),
                    ((s.initial, b), m.copy()),
                    ((s.initial, c), dict(m, defect=defect)),
                ],
            ) as f:
                out, row = s.update(s.start, dict(op="bath", j=0, q=0.1), 1)
                self.assertIs(out[1], expected)
                self.assertEqual(f.call_count, 3)
                self.assertIs(f.call_args_list[1].args[0], s.start)
                self.assertIs(f.call_args_list[2].args[0][1], b)

    def test_transfer(self):
        y, e, roots, _ = transfer()
        for method in ("lift", "siip"):
            s = g.Solver(y, method, len(e))
            state = s.start
            for i, op in enumerate(e, 1):
                state, _ = s.update(state, op, i)
                self.assertLess(g.norm(roots[i] - g.unpack(state[0], 7)), 0.00999)
        self.assertEqual(assess(0.01, 0.0)["point"], "uncertain")
        self.assertGreater(g.norm(y - (-y)), 1.0)

    def test_separation(self):
        source = inspect.getsource(g)
        for name in (
            "observe",
            "design(",
            ".grade",
            "parity",
            "9d",
            "9b",
            "transfer(",
            "sqrtm(",
            ".load(",
            "open(",
        ):
            self.assertNotIn(name, source)


if __name__ == "__main__":
    unittest.main()
