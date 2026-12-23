"""Offline common inputs and physical observers. No solver execution."""

import gzip, hashlib, json, os, time
from pathlib import Path
import numpy as np
from ..study_b_prepared_siip.bank import build as bank
from ..study_b_prepared_siip.bank.cores import restore
from ..interacting_scaling.probes.observe import digest, ref, model, start, reduced, initialize
from ..adaptive_spatial_siip.crossing_reference import matrix

HERE = Path(__file__).resolve().parent
N = 9
TC = float(model.TC)
CASES = {"a": (0.0, 0.01), "b": (0.0, TC), "c": (0.5, 0.01), "d": (0.5, TC)}
JS = (0, 2, 4, 6)
GUARD = 2e-6
norm = np.linalg.norm


def probability(t):
    return 0.5 if t == TC else float(-np.expm1(-t))


def read(f):
    return json.loads(Path(f).read_text())


def write(f, x):
    def scalar(a):
        if isinstance(a, np.ndarray):
            return a.tolist()
        if isinstance(a, np.generic):
            return a.item()
        raise TypeError(type(a))

    f = Path(f)
    f.parent.mkdir(exist_ok=True, parents=True)
    with f.open("x") as h:
        json.dump(x, h, indent=2, default=scalar, allow_nan=False)
        h.write("\n")


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def encode(y):
    assert all(a.dtype == np.dtype("<c16") for a in y)
    return gzip.compress(b"".join(a.tobytes() for a in y), compresslevel=3, mtime=0)


def decode(path, bonds):
    flat = np.frombuffer(gzip.decompress(path.read_bytes()), dtype="<c16")
    sizes = [1, *bonds, 1]
    offset = 0
    y = []
    for l, r in zip(sizes, sizes[1:]):
        end = offset + 4 * l * r
        y.append(flat[offset:end].reshape(l, 4, r).copy())
        offset = end
    assert offset == flat.size and len(y) == N
    return y


def load_input(case):
    row = read(HERE / "inputs.json")["states"][case]
    y = (
        restore(row["key"], row)
        if case == "d"
        else decode(HERE / "inputs" / (case + ".gz"), row["bonds"])
    )
    assert digest(y) == row["hash"]
    return y


def prepare():
    state = {}
    roots = {}
    archive = read(bank.INDEX)
    inputs = HERE / "inputs"
    inputs.mkdir(exist_ok=True)
    for label, (v, t) in CASES.items():
        tic = time.perf_counter()
        key = f"l9v{v:g}k{model.TIMES.index(t)}"
        rho = ref.rho(N, v, t)
        root = roots[label] = ref.root(rho)
        h = hashlib.sha256(rho.tobytes()).hexdigest()
        if v:
            row = archive[key]
            assert row["rho_hash"] == h
            if label == "d":
                y = restore(key, row)
            else:
                with np.load(bank.OUT / (key + ".npz"), allow_pickle=False) as f:
                    y = [f[f"y{i}"] for i in range(N)]
                    assert np.array_equal(f["rho"], rho)
            assert digest(y) == row["hash"]
        else:
            y = bank.matrix_to_mpo(root, N).tensors
        gap = norm(matrix(y) - root)
        assert gap < 1.0e-10
        if label != "d":
            with (inputs / (label + ".gz")).open("xb") as f:
                f.write(encode(y))
        state[label] = dict(
            v=v,
            t=t,
            p=probability(t),
            key=key,
            hash=digest(y),
            rho_hash=h,
            origin="Study B bank" if v else "reference.rho + matrix_to_mpo",
            bonds=[a.shape[2] for a in y[:-1]],
            reconstruction=gap,
            density_residual=norm(root @ root - rho),
            offline_wall=time.perf_counter() - tic,
        )
        print(label, state[label], flush=True)
    write(
        HERE / "inputs.json",
        dict(
            states=state,
            distances={pair: norm(roots[pair[0]] - roots[pair[1]]) for pair in ("ac", "bd")},
        ),
    )


def trajectory(case):
    v, t = CASES[case]
    a = ref.rho(N, v, t)
    yield a
    for j in JS:
        a = bank.channel(a, N, j, 3, probability(t))
        yield a


def geometry(a, b, j, width, left):
    W = set(range(left, left + width))
    S = {j, j + 2}
    assert S <= W <= set(range(N))

    def H(r, sites):
        return ref.entropy(reduced(r, N, sorted(sites)))

    def cmi(r):
        return H(r, W) + H(r, set(range(N)) - S) - H(r, W - S) - ref.entropy(r)

    before, after = cmi(a), cmi(b)
    gain = ref.entropy(b) - ref.entropy(a) - (H(b, W) - H(a, W))
    assert abs(before - after - gain) < 1e-10
    return dict(left=left, width=width, before=before, after=after, loss=before - after, gain=gain)


def measure():
    results = {}
    for label in CASES:
        densities = list(trajectory(label))
        m = []
        for j, a, b in zip(JS, densities, densities[1:]):
            m.append({str(w): geometry(a, b, j, w, start(N, j, 3, w)) for w in (3, 4, 5, 6)})
        results[label] = m
    return results


def check_inputs():
    index = read(HERE / "inputs.json")
    roots = {}
    for case, (v, t) in CASES.items():
        row = index["states"][case]
        assert (v, t, probability(t)) == (row["v"], row["t"], row["p"])
        if v:
            assert row["hash"] == read(bank.INDEX)[row["key"]]["hash"]
        y = load_input(case)
        x = matrix(y)
        a = ref.rho(N, v, t)
        root = roots[case] = ref.root(a)
        assert [q.shape[2] for q in y[:-1]] == row["bonds"]
        assert abs(norm(x) - 1) < 1e-10 and norm(x - x.conj().T) < 1.0e-10
        assert norm(x - root) < 1e-10 and norm(root @ root - a) < 1e-10
        assert abs(norm(x - root) - row["reconstruction"]) < 1e-10
    for pair in ("ac", "bd"):
        assert abs(index["distances"][pair] - norm(roots[pair[0]] - roots[pair[1]])) < 1e-10
    print("Root distances", index["distances"])


if __name__ == "__main__":
    initialize()
    if not (HERE / "inputs.json").exists():
        prepare()
    check_inputs()
    if not (HERE / "geometry.json").exists():
        write(HERE / "geometry.json", measure())
