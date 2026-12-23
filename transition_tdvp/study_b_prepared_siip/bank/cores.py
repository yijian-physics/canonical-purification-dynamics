"""Restore the exact measured virtual gauge for selected small inputs."""

from pathlib import Path
import gzip
import json
import numpy as np

from ...interacting_scaling.probes.observe import digest

HERE = Path(__file__).resolve().parent
FOLDER = HERE / "cores"


def frozen(key):
    return key.startswith(("s", "i")) or key.endswith(("k6", "0.5k5", "0.5k7"))


def restore(key, meta):
    raw = gzip.decompress((FOLDER / f"{key}.gz").read_bytes())
    a = np.frombuffer(raw, dtype="<c16")
    off = 0
    result = []
    bonds = [1, *meta["bonds"], 1]
    for m, n in zip(bonds, bonds[1:]):
        end = off + 4 * m * n
        result.append(a[off:end].reshape(m, 4, n).copy())
        off = end
    assert off == len(a) and digest(result) == meta["hash"]
    return result


def archive():
    from .build import INDEX, OUT, specs

    rows = json.loads(INDEX.read_text())
    FOLDER.mkdir(exist_ok=True)
    for key, _ in specs():
        if not frozen(key):
            continue
        meta = rows[key]
        with np.load(OUT / f"{key}.npz", allow_pickle=False) as f:
            cores = [f[f"y{i}"] for i in range(meta["n"])]
        assert digest(cores) == meta["hash"]
        assert all(a.dtype == np.dtype("<c16") for a in cores)
        dst = FOLDER / f"{key}.gz"
        if not dst.exists():
            with dst.open("xb") as f:
                f.write(gzip.compress(b"".join(a.tobytes() for a in cores), mtime=0))
        restore(key, meta)


if __name__ == "__main__":
    archive()
