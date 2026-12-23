"""Additional physical survey and its loss-only selection. No S-II-P inputs."""

import hashlib
import json
from .build import TC, ref, np, channel, gains, initialize, HERE, rss, perf_counter, process_time

PARAMETERS = (0.65, 1.1, 1.7)
TIMES = (0.01, 0.2, TC - 0.04, TC, TC + 0.04)


def selection(data):
    chosen = {}
    for v in PARAMETERS:
        rows = [r for r in data if r["v"] == v]
        hit = max((r for r in rows if r["L4"] >= 0.1), key=lambda r: r["L6"])
        low = max(
            (r for r in rows if r["L4"] <= 1e-4), key=lambda r: (r["t"], -abs(r["j"] - hit["j"]))
        )
        for prefix, r in (("h", hit), ("m", low)):
            chosen[f"{prefix}9v{v:g}"] = r
    return chosen


def run():
    initialize()
    t0 = perf_counter()
    cp = process_time()
    n = 9
    data = []
    for v in PARAMETERS:
        for t in TIMES:
            a = ref.rho(n, v, t)
            p = float(-np.expm1(-t))
            for j in range(0, n - 2, 2):
                b = channel(a, n, j, 3, p)
                data.append(dict(n=n, v=v, t=t, p=p, **gains(a, b, n, j, 3)))
                a = b
    summary = selection(data)
    print(json.dumps(summary, indent=2))
    with (HERE / "scan.json").open("x") as f:
        json.dump(
            dict(
                grid=data,
                chosen=summary,
                wall=perf_counter() - t0,
                cpu=process_time() - cp,
                rss=rss(),
            ),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    run()
