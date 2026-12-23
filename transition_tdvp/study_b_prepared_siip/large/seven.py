"""Seven-cell preparation in separately resumable stages."""

import hashlib
import json
from time import perf_counter as now
from time import process_time

import numpy as np

from ...interacting_scaling.probes.observe import initialize, rss
from . import BANK, TC, name, probability
from .core import taylor


def propagate(n, v, t):
    key = name(n, v, t)
    out = BANK / key
    out.mkdir(parents=True, exist_ok=True)
    if (out / "spin.json").exists():
        return
    begin = now()
    cpu = process_time()
    y, meta = taylor(n // 2, v, t)
    spin = now() - begin
    st = now()
    np.save(out / "spin.npy", y)
    spin_hash = hashlib.sha256(y.tobytes()).hexdigest()
    serial = now() - st
    meta.update(
        n=n,
        v=v,
        t=t,
        p=probability(t),
        d=3,
        maps=[],
        states=[],
        spin_hash=spin_hash,
        propagation=spin,
        density_serialization=serial,
        cpu=process_time() - cpu,
        wall=now() - begin,
        rss=rss(),
    )
    print(key, meta, flush=True)
    (out / "spin.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    initialize()
    propagate(15, 0.5, TC)
