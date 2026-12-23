"""Pre-specified protocols. No observations or grading inside the worker."""

from math import expm1, log1p, log
from pathlib import Path
import os, gzip, json, hashlib

BASE = "ad1bd7fd62f52c4400323cab267a8589b42c716e"
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("STUDY_OUT", HERE)).resolve()
TEMP = Path(os.environ.get("MULTI_SCRATCH", "/private/tmp/multilayer21"))
WEAK = -expm1(-0.01)
GRID = (0.0001, 0.00025, 0.0005, 0.001, 0.002, WEAK)
DEPTH = (1, 2, 5, 10, 20)
COLUMNS = {c: (float(c in "cd") * 0.5, log(2) if c in "bd" else 0.01) for c in "abcd"}
METHODS = ("lift", "siip")


def split(p, d):
    if not 0 < p < 0.5 or d < 1:
        raise ValueError("requires an interior probability and positive depth")
    return -0.5 * expm1(log1p(-2 * p) / d)


def effective(q, d):
    return (1 - (1 - 2 * q) ** d) / 2


def build():
    jobs = {}
    for n in [9, 11, 13, 15, 17, 25, 33, 65]:
        for c, (v, t) in COLUMNS.items():
            if c == "d" and n > 13:
                continue
            original = 0.5 if t > 0.1 else WEAK

            def add(letter, q, depth, tag="", target=None, reps=1, **kw):
                name = f"{letter}{n}{c}" + (f"-{tag}" if tag != "" else "")
                jobs[name] = dict(
                    n=n,
                    case=c,
                    v=v,
                    t=t,
                    channel=letter,
                    q=q,
                    target=target,
                    depth=depth,
                    drive=letter == "z",
                    reps=reps,
                    limit=480 if c == "d" and n >= 11 else 180,
                    source=f"{n}{c}",
                    **kw,
                )

            add(
                "r",
                original,
                20 if n <= 13 and (n == 9 or c != "d") else 5,
                reps=4 if n == 9 and c == "a" else 1,
            )
            if n > 11:
                continue
            add("z", original, 5)
            for letter, p in zip("sh", (WEAK, 0.49)):
                for depth in DEPTH:
                    if n == 11 and (depth > 5 and (letter == "h" or c == "d")):
                        continue
                    if depth == 1 and original == p:
                        continue  # r, layer 1
                    add(
                        letter,
                        split(p, depth),
                        depth,
                        depth,
                        p,
                        4 if n == 11 and c == "c" and depth == 5 and letter == "s" else 1,
                    )
            for i, q in enumerate(GRID):
                if q != original:
                    add("g", q, 5, i)
    for tag, tol in enumerate([0.0002, 0.000002, 0.0000002]):
        jobs["x11c-" + str(tag)] = dict(jobs["s11c-5"], source=f"x{tag}", tol=tol, reps=1)
    return jobs


JOBS = build()


def events(job):
    k = 0
    for layer in range(1, job["depth"] + 1):
        if layer > 1 and job["drive"]:
            yield dict(kind="rotate", layer=layer, index=0, k=k, j=-1)
        for ix, j in enumerate(range(0, job["n"] - 2, 2), 1):
            k += 1
            yield dict(kind="map", layer=layer, index=ix, k=k, j=j)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(
        obj,
        default=lambda x: x.tolist(),
        allow_nan=False,
        indent=None if path.suffix == ".gz" else 2,
    ).encode()
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.part")
    tmp.write_bytes(gzip.compress(raw, 3, mtime=0) if path.suffix == ".gz" else raw + b"\n")
    tmp.replace(path)


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rawlog(key, m, r=1):
    return OUT / "runs" / f"{key}-{m}-{r}.gz"


def snap(key, m, i):
    return TEMP / "snap" / key / f"{m}{i}.npz"
