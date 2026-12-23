"""Observer-only small-case spatial ranks. No solver path is accessed."""

import argparse
import csv
import io
import json
from time import perf_counter, process_time
from ...cmi_loss_complexity.interior import stats, differential
from .build import HERE, INDEX, OUT, ref, initialize, rss, rotate, channel, holdout, specs, np


def profile(key, r):
    n, d, p = r["n"], r["d"], r["p"]
    theta = r.get("theta", 0.0)
    with np.load(OUT / f"{key}.npz", allow_pickle=False) as obj:
        rho = obj["rho"]
    y = ref.root(rho)
    incoming = stats(y, n)
    for event in r["maps"]:
        j = event["j"]
        # Physical derivative of rho at u=0 for the supplied conjugation.
        conjugated = rotate(channel(rotate(rho, -theta), n, j, d, 1.0), theta)
        drho = conjugated - rho
        next_rho = (1 - p) * rho + p * conjugated
        target = ref.root(next_rho)
        final = stats(target, n)
        update = stats(target - y, n)
        velocity = differential(rho, drho, n)
        yield dict(
            key=key,
            n=n,
            j=j,
            v=r["v"],
            t=r["t"],
            p=p,
            L4=event["L4"],
            L6=event["L6"],
            L8=event.get("L8", ""),
            input=incoming["rank"],
            target=final["rank"],
            update=update["rank"],
            velocity=velocity["rank"],
            norm_update=update["norm"],
            norm_velocity=velocity["norm"],
            supported_ratio=velocity["supported_ratio"],
            omitted=velocity["omitted"],
        )
        incoming = final
        rho = next_rho
        y = target


def main(blind):
    initialize()
    data = json.loads(INDEX.read_text())
    k = dict(holdout() if blind else specs())
    table = []
    tick = perf_counter()
    cp = process_time()
    for key in k:
        rows = list(profile(key, data[key]))
        table += rows
        print(key, len(rows), round(perf_counter() - tick, 2), flush=True)
    name = "rank_holdout" if blind else "rank"
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    path = HERE / f"{name}.csv"
    assert perf_counter() - tick < 600 and rss() < 2048
    if path.exists():
        saved = list(csv.DictReader(path.read_text().splitlines()))
        keys = ("key", "j", "input", "target", "update", "velocity")
        assert len(table) == len(saved)
        assert all(str(a[k]) == b[k] for a, b in zip(table, saved) for k in keys)
    else:
        path.write_text(stream.getvalue())
        measurements = dict(
            wall=perf_counter() - tick, cpu=process_time() - cp, rss=rss(), rows=len(table)
        )
        (HERE / f"{name}.json").write_text(json.dumps(measurements, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    main(parser.parse_args().holdout)
