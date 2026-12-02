"""A positive spatial MPO for S120 with a replica-moment signed-root certificate."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import comb
import numpy as np
from scipy.linalg import eigh
from .replica import expectation, spectral_moments, sqrt_up


def mul(p, q):
    result = [F(0)] * (len(p) + len(q) - 1)
    for j, c in enumerate(p):
        for k, d in enumerate(q):
            result[j + k] += c * d
    return result


def hermite(nodes):
    """Positive upper interpolant of sqrt(x) at the squares of positive rational nodes."""
    if any(a <= 0 for a in nodes) or len(set(nodes)) != len(nodes):
        raise ValueError("distinct positive nodes required")
    deg = 2 * len(nodes)
    system = []
    for a in nodes:
        x = a * a
        system.append([x**j for j in range(deg)] + [a])
        system.append(
            [F(0)] + [j * x ** (j - 1) for j in range(1, deg)] + [1 / (2 * a)]
        )
    for j in range(deg):
        pivot = next(k for k in range(j, deg) if system[k][j])
        system[j], system[pivot] = system[pivot], system[j]
        row = [v / system[j][j] for v in system[j]]
        system[j] = row
        for k in range(deg):
            if k != j:
                c = system[k][j]
                system[k] = [a - c * b for a, b in zip(system[k], row)]
    return [row[-1] for row in system]


def center(p):
    """Coefficients in z=x-1."""
    a = [F(0)] * len(p)
    for j, v in enumerate(p):
        for k in range(j + 1):
            a[k] += comb(j, k) * v
    return a


@dataclass(frozen=True)
class MomentRoot:
    chart: object
    nodes: tuple
    coeff: tuple
    norm2: tuple
    bound: F

    @property
    def degree(self):
        return len(self.coeff) - 1

    @property
    def formal_bond(self):
        if self.chart.time == 0:
            return 1
        return sum(
            (1 if j == 0 else 2 ** (j + 1) - 1) for j, c in enumerate(self.coeff) if c
        )

    def cores(self, basis="z"):
        """Floating MPO readout; repeated bulk tensors share one allocation."""
        if basis not in ("z", "x"):
            raise ValueError("expected z or x basis")
        if self.chart.time == 0:
            a = np.array([1.0, 0.0, 0.0, 0.0]) if basis == "z" else np.full(4, 0.5)
            return [a.reshape(1, 4, 1)] * self.chart.n
        n = self.chart.n
        q = np.exp(-2 * float(self.chart.time))
        coeff = [float(c) for c in self.coeff]
        norm = np.sqrt(float(sum(self.norm2) / 2))
        layers = [(c, power_layer(j, q)) for j, c in enumerate(coeff) if c]

        def row(site):
            cores = []
            for c, (bulk, zero, edge) in layers:
                a = bulk
                if site == 0:
                    a = (c / norm) * a[zero : zero + 1]
                if site == n - 1:
                    a = a @ edge.reshape(-1, 1)
                cores.append(a)
            if n == 1:
                out = sum(cores)
            elif site == 0:
                out = np.concatenate(cores, axis=2)
            elif site == n - 1:
                out = np.concatenate(cores, axis=0)
            else:
                d = sum(b.shape[0] for b in cores)
                out = np.zeros((d, 4, d))
                p = 0
                for b in cores:
                    k = b.shape[0]
                    out[p : p + k, :, p : p + k] = b
                    p += k
            if basis == "z":
                u = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
                out = np.einsum("ij,ajb->aib", np.kron(u, u), out, optimize=True)
            return out / np.sqrt(2.0)

        if n == 1:
            return [row(0)]
        ends = [row(0), row(n - 1)]
        return ends[:1] + ([row(1)] * (n - 2) if n > 2 else []) + ends[1:]


def power_layer(j, q):
    if j == 0:
        return np.eye(2).reshape(1, 4, 1), 0, np.ones(1)
    w = np.array(list(product((0, 1), repeat=j + 1)))
    ds = w[:, :-1] - w[:, 1:]
    ids, symbol = np.unique(ds, axis=0, return_inverse=True)
    weight = q ** np.sum((ids[:, None, :] + ids[None, :, :]) ** 2, axis=-1)
    a = np.zeros((len(ids), 4, len(ids)))
    for unit, (l, r) in enumerate(w[:, [0, -1]]):
        z = symbol[unit]
        a[:, 2 * l + r, z] += weight[:, z]
    zero = int(np.flatnonzero((ids == 0).all(axis=1))[0])
    return a, zero, q ** np.sum(ids**2, axis=1)


def interpolated(chart, nodes, centered):
    nodes = tuple(F(a) for a in nodes)
    p = hermite(nodes)
    # p-L = p(0) prod(1-x/a_i^2)^2, where L interpolates sqrt(x) from below.
    w = [F(1)]
    for a in nodes:
        w = mul(w, [1 - 1 / (a * a), -1 / (a * a)])
    w2 = mul(w, w)
    _, err2 = expectation(mul(w2, w2), centered)
    pc = center(p)
    norm2 = expectation(mul(pc, pc), centered)
    norm2 = (max(F(1), norm2[0]), norm2[1])  # p >= sqrt, tr(B)/d = 1
    # Exact normalization of a vector with norm s>=1 reduces its distance
    # to a unit vector. An upper interpolation gap works even at rank opening.
    return MomentRoot(
        chart, nodes, tuple(p), norm2, min(sqrt_up(F(2)), p[0] * sqrt_up(max(err2, 0)))
    )


def candidate_nodes(centered, k):
    """Low-degree shapes selected by the generator-derived upper bound only."""
    if k == 1:
        return [(F(1),)]
    var = float(centered[2][1])
    spread = np.sqrt(max(0.0, var))
    # Distinct dyadic evaluation points keep the signed proof entirely rational.
    out = set()
    for fac in (0.4, 0.8, 1.2, 2.0, 3.0):
        for skew in (0.0, 0.5, 1.5):
            factors = np.linspace(-1, 1, k)
            roots = [np.sqrt(max(0.02, 1 + spread * fac * (b + skew))) for b in factors]
            nodes = tuple(F(max(1, round(float(x) * 4096)), 4096) for x in roots)
            if len(set(nodes)) == k:
                out.add(nodes)
    return sorted(out)


def gauss_nodes(weight, cm, order):
    """Numerical node proposal only. Rounded nodes are proved independently."""
    moments = []
    for j in range(2 * order):
        bounds = expectation([F(0)] * j + list(weight), cm)
        moments.append(float(sum(bounds) / 2))
    m = np.array(moments)
    if not np.isfinite(m).all() or m[0] <= 0:
        return ()
    scale = max(1e-20, max(abs(m[i] / m[0]) ** (1 / i) for i in range(1, len(m))))
    m = (m / m[0]) / scale ** np.arange(len(m))
    i = np.add.outer(np.arange(order), np.arange(order))
    try:
        values = 1 + scale * eigh(m[i + 1], m[i], eigvals_only=True)
    except (ValueError, np.linalg.LinAlgError):
        return ()
    roots = tuple(
        F(max(1, round(float(np.sqrt(max(0, v))) * 65536)), 65536) for v in values
    )
    return roots if len(set(roots)) == order else ()


def affinity_bound(trial, cm):
    """Lower polynomial for sqrt on the full positive half-line."""
    pc = center(trial.coeff)
    weight = mul([F(1), F(1)], pc)
    order = (len(cm) - len(pc)) // 2
    if order < 1:
        return trial
    ns = gauss_nodes(weight, cm, order)
    if not ns:
        return trial
    hi = hermite(ns)
    w = [F(1)]
    for a in ns:
        w = mul(w, [1 - 1 / (a * a), -1 / (a * a)])
    lower = center(hi) + [F(0)]
    for j, v in enumerate(mul(w, w)):
        lower[j] -= hi[0] * v
    dotlo, _ = expectation(mul(pc, lower), cm)
    if dotlo <= 0:
        return trial
    error2 = 2 * (1 - dotlo / sqrt_up(trial.norm2[1]))
    if error2 < 0:
        raise ArithmeticError("invalid affinity enclosure")
    from dataclasses import replace

    return replace(trial, bound=min(trial.bound, sqrt_up(error2)))


def taylor_readout(chart, cm, degree):
    z = [F(1)]
    for j in range(1, degree + 1):
        z.append(z[-1] * (F(3, 2) - j) / j)
    # Write the centered Taylor polynomial in B for the physical MPO reader.
    p = tuple(
        sum(z[j] * comb(j, k) * (-1) ** (j - k) for j in range(k, degree + 1))
        for k in range(degree + 1)
    )
    norm2 = expectation(mul(z, z), cm)
    return MomentRoot(
        chart, (), p, (max(F(1), norm2[0]), norm2[1]), all_later(chart, cm, degree)
    )


def choose(chart, target=0.001, max_nodes=2, bits=144):
    if target <= 0 or max_nodes not in (1, 2, 3):
        raise ValueError("invalid accuracy or degree")
    # Pure state is its own principal root, including its unoccupied kernel.
    if chart.time == 0:
        d = 1 << chart.n
        cm = [(F(1), F(1))]
        for j in range(1, 4 * max_nodes + 1):
            val = F((d - 1) ** j + (d - 1) * (-1) ** j, d)
            cm.append((val, val))
        return MomentRoot(chart, (), (F(0), F(1)), (F(d), F(d)), F(0)), cm
    _, cm = spectral_moments(chart, 4 * max_nodes, bits)
    stationary = taylor_readout(chart, cm, 0)
    from dataclasses import replace

    stationary = replace(stationary, bound=min(stationary.bound, sqrt_up(F(2))))
    # Node proposals use binary64. Outside its safe spectral range return a
    # normalized, explicitly unresolved PSD readout with a valid global bound.
    if cm[-1][1] > 10**180:
        return stationary, cm
    if stationary.bound <= F(str(target)):
        return stationary, cm
    candidates = [stationary]
    for k in range(1, max_nodes + 1):
        nodes = set(candidate_nodes(cm, k))
        for weight in ([F(1)], [F(1), F(1)]):
            ns = gauss_nodes(weight, cm, k)
            if ns:
                nodes.add(ns)
        group = [
            affinity_bound(interpolated(chart, ns, cm), cm) for ns in sorted(nodes)
        ]
        group.append(affinity_bound(taylor_readout(chart, cm, 2 * k - 1), cm))
        if not group:
            continue
        best = min(group, key=lambda r: r.bound)
        candidates.append(best)
        if best.bound <= F(str(target)):
            break
    return min(candidates, key=lambda r: r.bound), cm


def all_later(chart, cm, degree):
    """One fixed readout family for all future times. No sampling between times."""
    if degree not in (0, 1, 3, 5):
        raise ValueError("supported uniform degrees are 0,1,3,5")
    if degree == 0:
        return sqrt_up(cm[2][1])
    const = F(comb(2 * degree, degree), 4**degree)
    return const * sqrt_up(cm[2 * degree + 2][1])


def identity_lower(cm):
    """Certified signed distance of the maximally mixed root from the true root."""
    from math import isqrt

    p = [F(1), F(1, 2), -F(1, 8), F(1, 16)]
    _, hi = expectation(p, cm)
    delta = max(F(0), 2 * (1 - hi))
    scale = 1 << 128
    return F(isqrt(delta.numerator * scale**2 // delta.denominator), scale)
