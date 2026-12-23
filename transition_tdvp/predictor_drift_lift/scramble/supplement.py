"""Additional process layouts for the TT-SVD reconstruction audit."""

from concurrent.futures import ThreadPoolExecutor
import json, subprocess, sys
from . import lineage as l


def run(args):
    n, keys = args
    packed = ",".join(map(str, keys)).ljust(90 + n)
    out = subprocess.check_output([sys.executable, "-Bu", "-m", l.__name__, packed])
    result = dict(padding=n, indices=keys, **json.loads(out))
    print(
        n,
        len(keys),
        result["rows"][0]["setup_digest"][:9],
        result["rows"][0]["target_digest"][:9],
        flush=True,
    )
    return result


def main():
    path = l.HERE / "lineage.json"
    data = json.loads(path.read_text())
    tasks = [(160, [i for i, q in l.gauges.relevant() if q[1] != "far9"])]
    tasks += [(n, [i for i, q in l.gauges.relevant() if q[1] == "far9"]) for n in (64, 96)]
    with ThreadPoolExecutor(2) as pool:
        data["runs"] += list(pool.map(run, tasks))
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(l.verify())


if __name__ == "__main__":
    main()
