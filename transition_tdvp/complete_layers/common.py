"""Fixed physical experiment and portable I/O. Solver modules do not consume case names."""

import os, json, gzip, hashlib, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("LAYERS_OUT", HERE / "data"))
WORK = Path(os.environ.get("LAYERS_WORK", "/tmp/complete-layers"))


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def save(f, x):
    f.parent.mkdir(parents=True, exist_ok=True)
    a = json.dumps(
        x, default=lambda z: z.tolist(), allow_nan=False, indent=None if f.suffix == ".gz" else 2
    ).encode()
    tmp = f.with_name(f.name + f".{os.getpid()}.part")
    tmp.write_bytes(gzip.compress(a, 4, mtime=0) if f.suffix == ".gz" else a + b"\n")
    tmp.replace(f)


def read(f):
    a = f.read_bytes()
    return json.loads(gzip.decompress(a) if f.suffix == ".gz" else a)


def file(c):
    return WORK / "inputs" / (c + ".npz")


def load(f):
    with np.load(f, allow_pickle=False) as q:
        return [q[k] for k in q.files]


def parse(c):
    m, n, j, h = re.fullmatch("([AB])([0-9]+)-([01])([01])", c).groups()
    return m, int(n), float(j) * 0.5, float(h) * 0.9


def cases(n):
    return [f"{m}{n}-{k}" for k in ("00", "01", "10", "11") for m in "AB"]


def matrix(y):
    n = len(y)
    a = b = np.ones((1, 1))
    for g in y[: n // 2]:
        a = (a @ g.reshape(len(g), -1)).reshape(-1, g.shape[2])
    for g in reversed(y[n // 2 :]):
        b = (g.reshape(-1, g.shape[2]) @ b).reshape(len(g), -1)
    return (
        (a @ b)
        .reshape((2,) * (2 * n))
        .transpose(*range(0, 2 * n, 2), *range(1, 2 * n, 2))
        .reshape(2**n, -1)
    )


def bond(y):
    return max(t.shape[2] for t in y)


def schedule(n, arity, layers=20):
    assert n % 2 == 0 and arity in (1, 2)
    return [
        (l, tuple((i + j) % n for j in range(arity)))
        for l in range(1, layers + 1)
        for i in range((l - 1) % arity, n, arity)
    ]


def channel(model):
    x = np.array([[0.0, 1], [1, 0]])
    if model == "A":
        return x
    th = np.pi / 12
    return np.cos(th) * np.kron(x, np.eye(2)) + np.sin(th) * np.kron(np.diag([1.0, -1]), x)
