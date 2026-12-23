"""Prospective schedule. Worker requests contain physical operations and numerical budgets only."""

from pathlib import Path
import os, math
from ..multilayer_scaling.config import COLUMNS, GRID, WEAK, DEPTH, split, save, read, sha
from ..multilayer_scaling.variants import VARIANTS

BASE = "c3b9121a1137c885770ad20343b0ae7fe0eccf57"
HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / "multilayer_scaling"
OUT = Path(os.environ.get("ACC_OUT", HERE))
TEMP = Path(os.environ.get("MULTI_SCRATCH", "/private/tmp/acc22"))
ARMS = ["lift", "siip", "depth", "local", "projected"]
DEV = ["s11c-5", "r11c", "r9d"]
RETEST = [k[5:] for k in VARIANTS if k.startswith("hold-")]
SERIAL = ["s11c-5", "s11c-20", "g11c-1", "r9a-one"]


def design():
    jobs = {}

    def add(key, n, c, q, d=5, kind="repeat", target=None):
        v, t = COLUMNS[c] if c else (None, None)
        m = n // 2 if c else n - 1
        jobs[key] = dict(
            n=n,
            v=v,
            t=t,
            case=c or "external",
            depth=d,
            m=m,
            M=m * d,
            kind=kind,
            q=q,
            target=target,
            source=f"{n}{c}" if c else "mixed",
            limit=420 if n >= 11 and c == "d" or n >= 33 else 240,
        )

    for n in [9, 11, 13]:
        for c in COLUMNS:
            q = WEAK if c in "ac" else 0.5
            name = f"{n}{c}"
            add("r" + name, n, c, q)
            add("r" + name + "-one", n, c, q, 1)
            if c in "ac":
                for d in [2, 5, 10, 20] if n < 13 else [5]:
                    add(f"s{name}-{d}", n, c, split(WEAK, d), d, "split", WEAK)
            if n == 9 and c in "bd":
                add(f"s{name}-5", n, c, split(WEAK, 5), 5, "split", WEAK)
            if n < 13:
                add(f"h{name}-5", n, c, split(0.49, 5), 5, "near", 0.49)
                add("z" + name, n, c, q, 5, "driven")
            if n == 11:
                for tag, p in [
                    ("g11" + c + "-0", 0.0001),
                    ("low11" + c + "-0", 0.00004),
                    ("low11" + c + "-1", 0.000002),
                ]:
                    add(tag, n, c, p, 5, "grid")
    for n in (9, 11, 13, 15, 17, 25, 33, 65):
        for c in "ca":
            add(f"g{n}{c}-1", n, c, 0.00025, 5, "length")
        if n > 13:
            add(f"r{n}b", n, "b", 0.5)
    add("h9d-20", 9, "d", split(0.49, 20), 20, "near", 0.49)
    add("shuffle9c", 9, "c", 0.0015, 7, "shuffle")
    add("shuffle11a", 11, "a", 0.0007, 7, "shuffle")
    add("shuffle9d", 9, "d", 0.018, 4, "shuffle")
    add("mixed-weak", 7, None, 0.0006, 5, "mixed")
    add("mixed-active", 7, None, 0.055, 4, "mixed")
    assert set(RETEST) <= set(jobs)
    return jobs


JOBS = design()


def schedule(job):
    k = 0
    for layer in range(1, job["depth"] + 1):
        if layer > 1 and job["kind"] == "driven":
            yield dict(layer=layer, index=0, k=k, j=-1, op="rotate", q=0.0)
        idx = list(range(job["m"]))
        if job["kind"] == "shuffle":
            if layer % 2 == 0:
                idx.reverse()
            idx = idx[layer % len(idx) :] + idx[: layer % len(idx)]
        for ix, h in enumerate(idx, 1):
            k += 1
            q = job["q"]
            op = "xx"
            if job["kind"] == "shuffle":
                q *= (1.45, 0.4, 0.85, 1.15, 0.7)[(2 * layer + ix) % 5]
            if job["kind"] == "mixed":
                op = "xz" if h % 2 == 0 else "tx"
                if h % 2:
                    q *= 1.37
            yield dict(
                layer=layer, index=ix, k=k, j=h if job["kind"] == "mixed" else 2 * h, op=op, q=q
            )


def inputs(j):
    return (OUT if j["source"] == "mixed" else CONTROL) / "inputs" / (j["source"] + ".npz")


def raw(key, m, r=1):
    return OUT / "runs" / f"{key}-{m}-{r}.gz"


def snapshot(key, m, i):
    return TEMP / "snap" / key / f"{m}{i}.npz"


def scored(key):
    return OUT / "scores" / (key + ".gz")


if __name__ == "__main__":
    save(
        OUT / "plan.json",
        dict(
            base=BASE,
            jobs=JOBS,
            development=DEV,
            regression=RETEST,
            serial=SERIAL,
            arms=ARMS,
            watchdog_mib=2048,
            observer_s=800,
        ),
    )
