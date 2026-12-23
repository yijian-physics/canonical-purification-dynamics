"""Replay identical gates and check the actual dominant-path offset, with the used partition."""

import gzip, json, threading
from time import perf_counter, process_time
import numpy as np
from .score import vector, group, compress, direct, make, drive, m
from .run import D
from ..ranked.witness import C


def inspect(z, partition):
    leak = max(np.linalg.norm(np.einsum("ps,lsr->lpr", C.conj(), a).imag) for a in z)
    b = []
    i = 0
    for l in partition:
        b.extend(group(z[i : i + l], l))
        i += l
    assert i == len(z)
    prod = phase = 1.0
    offset = 0.0
    least = 1.0
    for block in vector(b):
        main = block[0, :, :, 0]
        ph = np.trace(main) / abs(np.trace(main))
        phase *= ph
        h = main * ph.conjugate()
        h = (h + h.conj().T) * 0.5
        least = min(least, np.linalg.eigvalsh(h)[0])
        p = np.linalg.inv(h) @ main
        n = np.linalg.norm(p, 2)
        prod *= n
        offset = offset * n + np.linalg.norm(p - ph * np.eye(len(p)), 2)
    return leak, offset + abs(1 - prod), abs(phase - 1), least


def check():
    record = json.load(gzip.open(D / "main.json.gz"))
    start = perf_counter()
    c = process_time()
    replay = 0.0
    rows = iter(record["seq"])
    obs = []
    ctl = make(17, "new", record["options"])
    for t, h, _ in [(0.0, 0.0, False), *direct.grid(direct.TIMES, 0.025)]:
        for i, op in enumerate(
            direct.schedule(17, 0.5, h, True) if h else direct.initialize(17, True)
        ):
            row = next(rows)
            assert row["t"] == t and row["i"] == i
            a = perf_counter()
            drive(ctl, op)
            replay += perf_counter() - a
            after = ctl.history[-1]
            assert (
                row["stored"] == after["rank"] and abs(row["movement"] - after["movement"]) < 1e-10
            )
            if "cert" in row:
                result = row["cert"]
                z, cost = compress(ctl, 12 if 0.23 <= t <= 0.66 else 8)
                assert abs(result["cost"] - cost) < 1.0e-10
                obs.append(inspect(z, result["w"]))
    assert next(rows, None) is None
    x = np.asarray(obs)
    assert x[:, 0].max() < 1.0e-11 and x[:, 1].max() < 1.0e-8 and x[:, 3].min() > 0
    return dict(
        count=len(obs),
        wall=perf_counter() - start,
        replay=replay,
        cpu=process_time() - c,
        rss=m.rss(),
        gauge=x[:, 0].max(),
        offset=x[:, 1].max(),
        phase=x[:, 2].max(),
        minimum=x[:, 3].min(),
    )


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    r = check()
    print(r)
    with (D / "phase.json").open("x") as f:
        json.dump(r, f, indent=2)
        f.write("\n")
