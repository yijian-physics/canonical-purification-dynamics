"""Registered inputs and independent observers. This module never chooses a gate."""

from functools import reduce
from time import perf_counter as clock
import numpy as np

from .baseline import grid, old
from ...cmi_loss_complexity.joins import run as join

norm = np.linalg.norm


def held():
    for n in (5, 7):
        for v in (18.0, 42.0, 83.0, 0.7, 1.7):
            for t in (0.16, 1 / v) if v >= 18 else (0.008,):
                for p in (0.0, 0.45, 0.5):
                    yield n, v, t, p, "held"


def bridges():
    for half in (5, 7):
        for v in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0) if half == 5 else (0.0, 0.5, 2.0, 4.0):
            for p in (0.0, 0.5):
                yield 2 * half, v, 0.01, p, "join"


def inventory():
    yield from ((row, None) for row in grid())
    yield from ((row, None) for row in bridges())
    yield from ((row, 812340 + i) for i, row in enumerate(held()))


def digest(y):
    return old.sha(b"".join(c.tobytes() for c in y))


def rotation(seed, n, j):
    rng = np.random.default_rng(seed)

    def haar():
        z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, r = np.linalg.qr(z)
        return q * np.sign(r.diagonal().real)

    factors = [haar() for _ in range(n)]
    return reduce(np.kron, factors), {
        k: u @ old.ref.X @ u.conj().T for k, u in enumerate(factors) if k in (j, j + 1)
    }


def conjugate(q, x):
    return q @ x @ q.conj().T


def channel(f, j):
    def local(a, off):
        r = len(a).bit_length() - 1
        g = np.kron(np.kron(np.eye(2 ** (j - off)), f), np.eye(2 ** (r + off - j - 2)))
        return (1 - old.Q) * a + old.Q * conjugate(g, a)

    return local


def prepare(row, seed):
    n, v, t, p, kind = row
    j = n // 2 - 1
    tic = clock()
    frame = ops = None
    if kind == "join":
        a, x, y, _ = join.prepare(n // 2, v, t, p)
    else:
        a = old.ref.bath_layer(old.ref.rho(n, v, t), p)
        x = old.ref.root(a)
        if seed is not None:
            frame, ops = rotation(seed, n, j)
        y = old.matrix_to_mpo(x if frame is None else conjugate(frame, x), n).tensors
    return y, j, ops, clock() - tic, (a, x, frame)


def bridge_rows(x, y, n, w):
    """Common, isometric exterior columns from the *stacked* exact and exported halves."""
    k = w // 2
    x0, y0 = [join.bridge.unfold(m, n, k) for m in (x, y)]

    def compress(a, b):
        u, s, _ = np.linalg.svd(np.vstack((a, b)), full_matrices=False)
        return np.vsplit(u * s, 2)

    (a, b), (c, d) = [compress(*pair) for pair in zip(x0, y0)]
    X = np.kron(a, c)
    l, r = join.bridge.flip(k)
    s, t = join.bridge.WEIGHTS
    return X, np.kron(b, d), s * X + t * np.kron(a[l], c[r])


class Observer:
    def __init__(self, row, j, ops, y, refs, cached=None):
        n, v, t, p, kind = row
        self.join = kind == "join"
        self.n, self.j = n, j
        self.windows = {}
        self.training = {}
        a, x, frame = refs
        if self.join:
            h = n // 2
            m, self.exact, _ = join.reference(a, x, y, h)
            self.x, self.yn = x, old.matrix(old.tt(join.convert(x, h)))
            self.windows = {
                str(w): dict(
                    ci=m[f"ci{w}"],
                    co=m[f"co{w}"],
                    L=m[f"loss{w}"],
                    d=m[f"opt{w}"],
                    w=w,
                    left=h - w // 2,
                )
                for w in (2, 4, 6)
            }
            self.margin = 4e-6 + (2 * m["radius"] + m["radius"] ** 2) * sum(join.bridge.WEIGHTS)
            self.inputs = m
            return
        da = old.flip(a, j, 2) - a

        def target(u):
            z = old.ref.root(a - 0.5 * np.expm1(-2 * u) * da)
            return z if frame is None else conjugate(frame, z)

        self.target = target
        self.x = x if frame is None else conjugate(frame, x)
        self.a = a if frame is None else conjugate(frame, a)
        self.z = target(old.END)
        b = a + old.Q * da
        self.b = b if frame is None else conjugate(frame, b)
        self.yn = old.matrix(old.tt([c.copy() for c in y]))
        self.margin = old.GUARD
        self.inputs = dict(
            input_error=norm(self.yn - self.x),
            motion=norm(self.z - self.x),
            bond=max(c.shape[-1] for c in y),
            radius=0.0,
            overlap=np.vdot(x, old.flip(x, j, 2)).real,
        )
        assert self.inputs["input_error"] < 1.0e-10
        if ops is not None:
            probe = reduce(np.kron, list(ops.values()))
            assert norm(channel(probe, j)(self.a, 0) - self.b) < 1.0e-11
            assert norm(self.z @ self.z - self.b) < 1.0e-11
        if cached is not None:
            self.windows = cached["windows"].copy()
            assert abs(self.inputs["motion"] - cached["update"]["norm"]) < 1.0e-10
        for w in [4, 6] if n > 5 else [4]:
            self.observe(old.solver.start(n, j, 2, w), w)

    def observe(self, left, w):
        if str(w) not in self.windows:
            assert not self.join
            self.windows[str(w)] = old.geometry(
                self.a, self.b, self.x, self.z, self.n, self.j, left, w
            )
        assert self.windows[str(w)]["left"] == left

    def rows(self, left, w):
        self.observe(left, w)
        if self.join:
            return bridge_rows(self.x, self.yn, self.n // 2, w)
        return tuple(old.unfold(q, self.n, left, w) for q in (self.x, self.yn, self.z))

    def path(self, path):
        if self.join:
            return [[u, join.chain_distance(y, join._target(self.exact, u))] for u, y in path]
        return [
            [
                u,
                norm(
                    old.matrix(old.tt(y))
                    - (self.x if u == 0.0 else self.z if u == old.END else self.target(u))
                ),
            ]
            for u, y in path
        ]


def parts(basis, X, Z, err):
    """Project old span and its complement. The new gate need not fix the complement."""

    def split(t):
        u = basis.conj().T @ t
        return norm(u), norm(t - basis @ u)

    active, out = split(err)
    return dict(
        span=basis.shape[1],
        outside=split(X)[1],
        missed=split(Z - X)[1],
        active=active,
        external=out,
    )


def diagnostic(observer, inp, meta, g, f, legacy):
    l, w = meta["left"], meta["width"]
    X, Y, Z = observer.rows(l, w)
    err = g.act(X[None])[0] - Z
    numerical = norm(g.act(Y[None])[0] - Z)
    assert abs(norm(X - Y) - observer.inputs["input_error"]) < 2.0e-8
    off, r = meta["off"], meta["r"]
    key = (off, r, l, w)
    if key not in observer.training:
        y = old.local.Adaptive(len(inp), y=inp).y
        y.move_center(observer.j)
        rho = old.solver.physical(y, off, r)
        if f is None:
            sigma = (1 - old.Q) * rho + old.Q * old.flip(rho, observer.j - off, 2)
        else:
            sigma = channel(f, observer.j)(rho, off)
        observer.training[key] = old.solver.fit(rho, sigma, l - off, w)[0]
    prev = observer.training[key]
    span = dict(off=off, r=r, training=prev.residual, **parts(prev.basis, X, Z, err))
    selected = None
    if legacy and meta["chosen_r"] != r:
        q = next(q for q in meta["queries"] if q["w"] == w and q["r"] == meta["chosen_r"])
        selected = dict(off=q["off"], r=q["r"], training=g.residual, **parts(g.basis, X, Z, err))
    return dict(pre=norm(err), numerical=numerical, old_span=span, selected_span=selected)
