"""Compare fresh small input exports with the original bank at the signed amplitude level."""

import argparse
from pathlib import Path
import json
import hashlib
from time import perf_counter, process_time
from .build import HERE, INDEX, OUT, dense, initialize, specs, digest, np, rss
from .cores import FOLDER


def read(path, meta):
    with np.load(path, allow_pickle=False) as obj:
        a = [obj[f"y{j}"] for j in range(meta["n"])]
        assert hashlib.sha256(obj["rho"].tobytes()).hexdigest() == meta["rho_hash"]
    return dense(a), digest(a)


def compare(folder, keys, data):
    start = perf_counter()
    cp = process_time()
    result = []
    for key in keys:
        x, h = read(OUT / f"{key}.npz", data[key])
        y, g = read(folder / f"{key}.npz", data[key])
        e = np.linalg.norm(x - y)
        assert e < 1e-10
        if (FOLDER / f"{key}.gz").is_file():
            assert h == data[key]["hash"]
        result.append(dict(key=key, hash=g, signed_difference=e, same_cores=h == g))
    return dict(rows=result, wall=perf_counter() - start, cpu=process_time() - cp, rss=rss())


def main():
    initialize()
    parser = argparse.ArgumentParser()
    parser.add_argument("other", type=Path)
    parser.add_argument("--initial", action="store_true")
    args = parser.parse_args()
    name = "first_replay" if args.initial else "replay"
    keys = ["s9v0.5"] if args.initial else list(dict(specs()))
    result = compare(args.other, keys, json.loads(INDEX.read_text()))
    rows = result["rows"]
    print(
        len(rows), max(r["signed_difference"] for r in rows), sum(not r["same_cores"] for r in rows)
    )
    path = HERE / f"{name}.json"
    if not path.exists():
        with path.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
