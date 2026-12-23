"""Development and independent prefix checks on released spin clocks."""

from .solver import Lift
from ..predictor_drift_lift.mesh import m, norm
from time import perf_counter as tick
import sys, json, threading
from collections import Counter


def run(n, v, t, h, args):
    a = Lift(n)
    for k, z in args.items():
        setattr(a, k, z)
    times = sorted(set([u for u in [0.001, 0.01, 0.2, 0.5, 1.0] if u < t] + [t]))
    cost = 0.0
    rho = x = m.ref.rho(n, v, 0.0)
    counts = Counter()
    peak = 0.0
    for time, dt, last in m.lift.grid(times, h):
        for op in m.lift.strang(n, v, dt):
            start = tick()
            a.step(op)
            cost += tick() - start
            q = a.history[-1]
            log = q.get("feedback", {})
            if op.kind == "mix":
                counts["mix"] += 1
                counts["correlated"] += int(bool(q.get("moments")))
            counts["paid"] += int(q.get("composed", False))
            counts["maxage"] = max(counts["maxage"], log.get("age", 0))
            counts["maxsaved"] = max(counts["maxsaved"], log.get("saved", 0.0))
            rho = m.exact_op(rho, op)
            x = m.ref.root(rho) if op.kind == "mix" else m.exact_op(x, op)
            y = m.matrix(a.y.tensors)
            e = norm(y - x)
            peak = max(peak, e + 2e-6)
        cont = norm(y - m.ref.root(m.ref.rho(n, v, time)))
        peak = max(peak, cont + 2e-6)
        if last:
            print(
                json.dumps(
                    dict(
                        n=n,
                        v=v,
                        t=time,
                        h=h,
                        args=args,
                        cost=cost,
                        peak=peak,
                        cont=cont,
                        split=e,
                        counts=counts,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    for job in sys.argv[1:]:
        run(*json.loads(job))
