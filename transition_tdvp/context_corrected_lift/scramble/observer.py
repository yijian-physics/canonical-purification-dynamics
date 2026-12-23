"""Independent physical inputs, exact paired windows and signed errors for Test B."""

import numpy as np

from ...cmi_loss_complexity.scramble.physics import (
    CASES,
    DEPTHS,
    br,
    ref,
    Frame,
    make,
    haar,
    sequence,
    reduced,
    unfold,
    optimum,
    solver,
    tn,
    local_flip,
    matrix_to_mpo,
    matrix,
    SWAP,
)
from ...cmi_loss_complexity.scramble.extend import Exterior, EXTRA
from ...cmi_loss_complexity.scramble.audit import inventory
from ...cmi_loss_complexity.scramble.run import tick, tt, distance, spectra_error
from ...dynamical_markov.lift import flip

FRESH = (431901, 431902, 431903)
INTERACTION = (0.175, 0.12, 3.0)
GROUPS = tuple(dict.fromkeys((x, y) for x, y, _ in inventory()))


def jobs():
    for name, mode, seed in inventory():
        yield "primary", name, mode, seed
    for name, mode in (*GROUPS, ("interacting", "preserve"), ("interacting", "change")):
        for seed in FRESH:
            yield "fresh", name, mode, seed
    for which in ("swap_low", "swap_high"):
        yield "swap", which, "change", 0


def sequence_for(name, mode, seed):
    if name.startswith("swap_"):
        yield []
        yield [(0, SWAP), (10, SWAP), (1, SWAP), (9, SWAP)]
    elif name == "extended":
        # The extension uses Exterior.layer with this mask and its own stream.
        yield []
        for d in range(16):
            yield [(i, None) for i in range(6 + d % 2, 10, 2)]
    elif name == "interacting":
        rng = np.random.default_rng([seed, 9011, int(mode == "change")])
        parts = [(7, 9)] if mode == "preserve" else [(0, 2), (6, 9)]
        yield []
        for d in range(16):
            yield [(i, haar(rng)) for lo, hi in parts for i in range(lo + d % 2, hi - 1, 2)]
    else:
        yield from sequence(name, mode, seed)


class Interior9(Frame):
    """No spectators. Full physical 512 x 512 reference at every depth."""

    def __init__(self):
        t, p, v = INTERACTION
        super().__init__([ref.root(ref.bath_layer(ref.rho(9, v, t), p))])
        self.w, self.r = 4, 6

    def export(self):
        y = matrix_to_mpo(self.x[0], self.n)
        err = np.linalg.norm(matrix(y) - self.x[0])
        assert err < 1.0e-10
        self.raw = y.tensors
        start = tick()
        self.cache = {}
        self.mask = 3 << (self.n - self.j - 2)
        self.rho = self.x[0] @ self.x[0].conj().T
        self.output = (1 - br.A) * self.rho + br.A * local_flip(self.rho, self.mask)
        self.z = ref.root(self.output)
        self.observation = tick() - start
        return err

    def target(self, u):
        if not u:
            return self.raw
        q = -0.5 * np.expm1(-2 * u)
        z = (
            self.z
            if u == br.S
            else ref.root((1 - q) * self.rho + q * local_flip(self.rho, self.mask))
        )
        return matrix_to_mpo(z, self.n).tensors

    def spectra(self):
        return [np.linalg.eigvalsh(x) for x in (self.rho, self.output)]

    def window(self, w):
        off = self.j + 1 - w // 2
        return reduced(self.rho, self.n, range(off, off + w))

    def geometry(self, w):
        if w in self.cache:
            return self.cache[w]
        j = self.j
        be = [i for i in range(9) if i not in (j, j + 1)]
        k = j + 1 - w // 2
        a = range(k, k + w)
        b = [i for i in a if i in be]

        def cmi(rho):
            return (
                ref.entropy(reduced(rho, 9, a))
                + ref.entropy(reduced(rho, 9, be))
                - ref.entropy(rho)
                - ref.entropy(reduced(rho, 9, b))
            )

        ci, co = map(cmi, (self.rho, self.output))
        x, z = exact_pair(self, w)
        # At w=6 use the common exterior basis in optimum().
        best = (
            optimum(x, z)
            if x.shape[0] > 2 * x.shape[1]
            else np.sqrt(max(0.0, 2.0 - 2 * np.linalg.svd(z @ x.conj().T, compute_uv=False).sum()))
        )
        self.cache[w] = dict(ci=ci, co=co, loss=ci - co, optimum=best)
        return self.cache[w]


def frames(name, mode, seed):
    start = tick()
    if name == "extended":
        rng = np.random.default_rng(seed)
        frame = Exterior()
    elif name == "interacting":
        frame = Interior9()
    elif name.startswith("swap_"):
        frame = make(name.replace("swap_", "bridge_"), 1)
    else:
        frame = make(name)
    charged = tick() - start
    stream = sequence_for(name, mode, seed)
    sites = []
    for depth in range(2 if name.startswith("swap_") else 17):
        start = tick()
        layer = next(stream)
        sites.extend(i for i, _ in layer)
        if name == "extended":
            if depth:
                frame.layer(rng, depth - 1)
        else:
            frame.rotate(layer)
        charged += tick() - start
        if depth in DEPTHS:
            start = tick()
            err = frame.export()
            yield frame, depth, sites.copy(), charged + tick() - start - frame.observation, err


def exact_pair(frame, w):
    if len(frame.x) == 1:
        left = frame.j + 1 - w // 2
        return tuple(unfold(a, frame.n, left, w) for a in (frame.x[0], frame.z))
    (a, c, s), (b, d, t) = frame.factors(w)
    x = np.kron(a * s, b * t)
    z = br.WEIGHTS[0] * x + br.WEIGHTS[1] * np.kron(c * s, d * t)
    return x, z


def svs(raw):
    """Full spatial singular values, including tails."""
    y = tt(raw)
    y.move_center(0)
    result = []
    for i in range(y.n - 1):
        a = y.tensors[i]
        u, s, v = np.linalg.svd(a.reshape(-1, a.shape[-1]), full_matrices=False)
        y.tensors[i + 1] = np.tensordot(s[:, None] * v, y.tensors[i + 1], axes=(1, 0))
        result.append(s.tolist())
    return result


def common_rows(a, b, l, w):
    """QR on exterior direct sums retains a common isometric basis for pre-cut scoring."""

    def right(p, q):
        x = y = np.ones((1, 1))
        for u, v in zip(p[::-1], q[::-1]):
            h = np.concatenate((u @ x, v @ y), axis=0)
            qr = np.linalg.qr(h.reshape(len(h), -1).T, mode="r").T
            x, y = qr[: len(u)], qr[len(u) :]
        return x, y

    def reverse(raw):
        return [u.transpose(2, 1, 0) for u in raw[::-1]]

    idx = l + w
    L = right(reverse(a[:l]), reverse(b[:l]))
    R = right(a[idx:], b[idx:])
    for raw, x, y in zip((a, b), L, R):
        h = raw[idx - 1] @ y
        for z in raw[l : idx - 1][::-1]:
            h = (z @ h.reshape(len(h), -1)).reshape(len(z), -1)
        yield (x.T @ h.reshape(len(h), -1)).reshape(x.shape[1], 4**w, y.shape[1])


def marginal(raw, off, r):
    y = tt(raw)
    y.move_center(off)
    return solver.physical(y, off, r)


class Observe:
    def __init__(self, f, base):
        self.f = f
        self.base = base
        self.goal = f.target(br.S)
        self.cache = {}
        self.queries = {}
        self.pairs = {}
        self.rows = {}

    def initial(self):
        f = self.f
        g = f.geometry(f.w)
        spectra = f.spectra()
        motion = distance(tt(self.goal), tt(f.raw))
        if not self.base:
            self.base.update(raw=f.raw, geom=g, spectra=spectra, motion=motion)
        change = max(abs(g[k] - self.base["geom"][k]) for k in g)
        err = spectra_error(spectra, self.base["spectra"])
        delta = tn.add(tt(self.goal), tt(f.raw), beta=-1).tensors
        vals = dict(input=svs(f.raw), goal=svs(self.goal), update=svs(delta))
        return dict(
            **g,
            motion=motion,
            geometry_drift=change,
            spectra_error=err,
            motion_drift=abs(motion - self.base["motion"]),
            schmidt=vals,
            bond=max(a.shape[2] for a in f.raw),
            support4=f.geometry(4),
        )

    def score(self, path):
        return [
            (u, distance(tt(y), tt(self.goal if u == br.S else self.f.target(u)))) for u, y in path
        ]

    def fit(self, row, gate):
        w, l = row["w"], row["left"]
        assert l == self.f.j + 1 - w // 2 and w in (2, 4, 6)
        r, off = row["query_r"], row["query_lo"]
        if (off, r) not in self.queries:
            a = marginal(self.f.raw, off, r)
            err = np.linalg.norm(a - marginal(self.base["raw"], off, r))
            self.queries[off, r] = a, err
        a, drift = self.queries[off, r]
        if w not in self.pairs:
            self.pairs[w] = exact_pair(self.f, w)
            self.rows[w] = tuple(common_rows(self.f.raw, self.goal, l, w))
        x, z = self.pairs[w]
        # Use the old joint span on the same W and full charged interval.
        # A V2 proposal may have chosen a narrower context than its union.
        key = l, w, off, r
        if key not in self.cache:
            b = (1 - br.A) * a + br.A * flip(a, self.f.j - off, 2)
            old = solver.fit(a, b, l - off, w)[0]
            p = old.basis

            def outside(v):
                return np.linalg.norm(v - p @ (p.conj().T @ v))

            e = old.act(x[None])[0] - z
            inside = np.linalg.norm(p.conj().T @ e)
            lost = outside(z - x)
            self.cache[key] = (
                p,
                dict(
                    fit_drift=drift,
                    span=p.shape[1],
                    training=old.residual,
                    outside=outside(x),
                    missing=lost,
                    original=np.linalg.norm(e),
                    original_inside=inside,
                ),
            )
        p, detail = self.cache[key]
        e = gate.act(x[None])[0] - z
        h, k = self.rows[w]
        return dict(
            **detail,
            true_pre=np.linalg.norm(e),
            inside=np.linalg.norm(p.conj().T @ e),
            residual_outside=np.linalg.norm(e - p @ (p.conj().T @ e)),
            numerical_pre=np.linalg.norm(gate.act(h) - k),
            actual=self.f.geometry(w),
        )
