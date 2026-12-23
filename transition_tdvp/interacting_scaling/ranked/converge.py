"""Record full screened physical outputs inline while separately charging I/O."""

from unittest.mock import patch
from dataclasses import replace
import gzip, json, sys
import numpy as np
from . import screen, tune
from .driver import HERE, check, sha, tick, cpu, protocol, ref


class Collect:
    def __init__(self, name, compare=False):
        self.name = name
        self.compare = compare
        self.index = 0
        self.distances = []
        self.observer = self.proc = 0.0

    def capture(self, result):
        path, status = result
        if status["status"] != "complete":
            return result
        a, b = tick(), cpu()
        file = HERE / "scratch" / self.name / f"{self.index}.npz"
        file.parent.mkdir(exist_ok=True, parents=True)
        _, y = path[-1]
        if self.compare:
            if file.exists():
                with np.load(file) as x:
                    z = [x[f"arr_{k}"] for k in range(len(y))]
                self.distances.append(float(ref.chain_distance(y, z)))
        else:
            assert not file.exists()
            np.savez(file, *y)
        self.observer += tick() - a
        self.proc += cpu() - b
        self.index += 1
        return result

    def evolve(self, *a, **kw):
        return self.capture(tune.evolve(*a, **kw))

    def expose(self, *a, **kw):
        return self.capture(tune.expose(*a, **kw))


def run(n, v, compare=False):
    name = f"s{n}v{v:g}"
    dest = HERE / "logs" / (("tight-" if compare else "tuned-") + name + ".json.gz")
    assert not dest.exists()
    c = Collect(name, compare)
    arm = "tight" if compare else "tuned"
    p = tune.policy()
    if compare:
        p = replace(
            p,
            cap=112,
            tol=p.tol / 2,
            rtol=p.rtol / 2,
            iterations=48,
            loose=p.loose / 2,
            curvature=p.curvature / 2,
        )
    spec = dict(n=n, v=v, arm=arm, limit=180)
    with patch.object(screen, "profile", lambda key: (c, p)):
        obj = screen.measure(**spec)
    obj.update(spec=spec, convergence=c.distances, extra_observer=c.observer)
    obj["observer"] += c.observer
    obj["wall"] -= c.observer
    obj["cpu"] -= c.proc
    obj["hashes"] = {k: sha(HERE / k) for k in ["screen.py", "driver.py", "tune.py", "converge.py"]}
    with dest.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(obj, allow_nan=False, default=lambda x: x.item()).encode(), mtime=0
            )
        )
    print(
        dest.name,
        obj["status"],
        obj["wall"],
        obj["observer"],
        obj["rss"],
        max(c.distances, default=None),
        flush=True,
    )


if __name__ == "__main__":
    check()
    run(int(sys.argv[1]), float(sys.argv[2]), bool(int(sys.argv[3])))
