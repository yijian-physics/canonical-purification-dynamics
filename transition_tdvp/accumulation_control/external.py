"""Independent full spin observer for a disordered, full-rank, noncommuting transfer test."""

from functools import reduce
import numpy as np
from scipy.linalg import expm, sqrtm
from factor_tdvp.tangent_solver import matrix_to_mpo
from ..multilayer_scaling.driven import matrix
from ..multilayer_scaling.worker import digest
from ..cmi_loss_lift.s120 import reduced
from ..adaptive_local_lift.solver import start
from .design import OUT, save

X = np.array([[0.0, 1.0], [1.0, 0.0]])
Z = np.diag([1.0, -1.0])
Y = 1j * X @ Z
P = (X, Y, Z)
N = 7
SEED = 871226


def embed(j, *pieces):
    return reduce(np.kron, [np.eye(2**j), *pieces, np.eye(2 ** (N - j - len(pieces)))])


def initial():
    rng = np.random.default_rng(SEED)
    h = sum(rng.normal() * embed(j, x) for x in P for j in range(N))
    h += sum(rng.normal() * 0.5 * embed(j, x, y) for x in P for y in P for j in range(N - 1))
    a = expm(-0.35 * h)
    return a / np.trace(a)


def entropy(a):
    x = np.linalg.eigvalsh(a)
    assert min(x) > 0
    return -float(x @ np.log(x))


def change(a, j, q):
    u = embed(j, X, Z) if j % 2 == 0 else embed(j, (X + Z) / np.sqrt(2), X)
    return a + q * (u @ a @ u - a)


class Mixed:
    def __init__(self):
        self.rho = initial()
        self.radius = 1e-9
        self.check()

    def check(self):
        a = self.rho
        assert np.linalg.norm(a - a.conj().T) < 1e-12 and abs(np.trace(a) - 1) < 1e-12
        x, u = np.linalg.eigh(a)
        assert min(x) > 1e-10
        self.root = (u * np.sqrt(x)) @ u.conj().T
        self.diff = float(np.linalg.norm(self.root - sqrtm(a)))
        assert self.diff < self.radius

    def score(self, y):
        return float(np.linalg.norm(matrix(y) - self.root)), self.radius

    def step(self, j, q):
        a = self.rho
        b = change(a, j, q)
        self.rho = b
        self.check()
        whole = entropy(b) - entropy(a)
        out = dict(change=float(np.linalg.norm(a - b)), root_check=self.diff)
        S = {j, j + 1}

        def H(x, sites):
            return entropy(reduced(x, N, sorted(sites)))

        for w in range(2, 7):
            l = start(N, j, 2, w)
            W = set(range(l, l + w))

            def cmi(x):
                return H(x, W) + H(x, set(range(N)) - S) - H(x, W - S) - entropy(x)

            loss = cmi(a) - cmi(b)
            assert abs(loss - (whole - H(b, W) + H(a, W))) < 1e-10
            out[f"L{w}"] = loss
            out[f"e{w}"] = 1e-10
        return out


def prepare():
    o = Mixed()
    a = o.rho
    delta = np.linalg.norm(
        change(change(a, 0, 0.055), 1, 0.055 * 1.37) - change(change(a, 1, 0.055 * 1.37), 0, 0.055)
    )
    assert delta > 1e-6
    y = matrix_to_mpo(o.root, N).tensors
    assert o.score(y)[0] < 1e-10
    p = OUT / "inputs/mixed.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, *y)
    info = dict(
        hash=digest(y),
        seed=SEED,
        min_eigenvalue=np.linalg.eigvalsh(a)[0],
        order_difference=delta,
        conversion=o.score(y)[0],
    )
    save(p.with_suffix(".json"), info)
    print(info)


if __name__ == "__main__":
    prepare()
