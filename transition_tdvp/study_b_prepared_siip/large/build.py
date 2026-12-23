"""Create common inputs and observer targets with disjoint clocks."""

import hashlib
import json
import sys
from time import perf_counter as now
from time import process_time

import numpy as np

from ...interacting_scaling.probes.observe import initialize, rss
from . import BANK, HERE, basis, digest, model, name, probability, reference
from .core import taylor
from .geometry import gains


def build(n, v, t):
    key = name(n, v, t)
    out = BANK / key
    out.mkdir(parents=True, exist_ok=True)
    file = HERE / "data" / (key + ".json")
    file.parent.mkdir(exist_ok=True)
    if (
        file.exists()
        and all((out / f"{j}.npz").exists() for j in range(n // 2 + 1))
        and (out / "spin.npy").exists()
    ):
        return
    begin = now()
    cpu = process_time()
    m = n // 2
    p = probability(t)
    if n == 15:
        from .seven import propagate

        propagate(n, v, t)
        begin = now()
        cpu = process_time()
        y = np.load(out / "spin.npy", mmap_mode="r")
        meta = json.loads((out / "spin.json").read_text())
        spin = meta["propagation"]
        serial = meta["density_serialization"]
        spin_hash = meta["spin_hash"]
        assert hashlib.sha256(y.tobytes()).hexdigest() == spin_hash
    else:
        y, meta = taylor(m, v, t)
        spin = now() - begin
        st = now()
        np.save(out / "spin.npy", y)
        spin_hash = hashlib.sha256(y.tobytes()).hexdigest()
        serial = now() - st
    states = []
    maps = []
    # A pre-export stop must not change an already supplied input. A new
    # bank job may construct remaining endpoints, never rewriting these.
    if n == 15 and (out / "evolving.json").exists() and (out / "paused.json").exists():
        old = json.loads((out / "evolving.json").read_text())
        states, maps = old["states"], old["maps"]
        for j, stored in enumerate(states):
            with np.load(out / f"{j}.npz") as f:
                assert digest([f[f"arr_{i}"] for i in range(n)]) == stored["hash"]
        q = len(states) - 1
        prev = basis.bath(y, [p] * q + [0.0] * (m - q))
        meta["paused"] = json.loads((out / "paused.json").read_text())
    for k in range(len(states), m + 1):
        a = now()
        r = basis.bath(y, [p] * k + [0.0] * (m - k))
        z, info = reference(r, meta["density_rad"])
        info.update(done=k, hash=digest(z), bonds=[x.shape[-1] for x in z[:-1]], root=now() - a)
        path = out / f"{k}.npz"
        a = now()
        np.savez(path, *z)
        info.update(serialization=now() - a, size=path.stat().st_size)
        a = now()
        with np.load(path) as f:
            assert digest([f[f"arr_{j}"] for j in range(n)]) == info["hash"]
        info["load"] = now() - a
        states.append(info)
        if k:
            a = now()
            rec = gains(
                prev, meta["density_rad"], k - 1, p, info["entropy"] - states[-2]["entropy"]
            )
            rec["seconds"] = now() - a
            maps.append(rec)
        prev = r
        print(
            key,
            k,
            max(info["bonds"]),
            round(info["radius"], 8),
            round(now() - begin, 3),
            rss(),
            flush=True,
        )
        if n == 15 and not file.exists():
            partial = {**meta, "maps": maps, "states": states}
            tmp = out / "evolving.json.tmp"
            tmp.write_text(json.dumps(partial, indent=2))
            tmp.replace(out / "evolving.json")
        assert rss() < 2048
        if now() - begin + meta.get("wall", 0) > 600:
            if n != 15 or "paused" in meta:
                raise TimeoutError("bank generation exceeded limit")
            pause = dict(seconds=now() - begin, cpu=process_time() - cpu, rss=rss(), done=k)
            (out / "paused.json").write_text(json.dumps(pause))
            return build(n, v, t)
    meta.update(
        n=n,
        v=v,
        t=t,
        p=p,
        d=3,
        maps=maps,
        states=states,
        spin_hash=spin_hash,
        propagation=spin,
        density_serialization=serial,
        cpu=process_time() - cpu + meta.get("cpu", 0),
        wall=now() - begin + meta.get("wall", 0),
        rss=max(rss(), meta.get("rss", 0)),
    )
    if "paused" in meta:
        pause = meta["paused"]
        meta["wall"] += pause["seconds"]
        if pause["cpu"] is None:
            meta["cpu_excluding_paused"] = meta["cpu"]
            meta["cpu"] = None
        else:
            meta["cpu"] += pause["cpu"]
        meta["rss"] = max(meta["rss"], pause["rss"])
    if file.exists():
        old = json.loads(file.read_text())
        assert [s["hash"] for s in states] == [s["hash"] for s in old["states"]]
    else:
        file.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(key, maps[1], flush=True)


if __name__ == "__main__":
    initialize()
    n = int(sys.argv[1])
    v = float(sys.argv[2])
    for k in map(int, sys.argv[3:]):
        build(n, v, float(model.TIMES[k]))
