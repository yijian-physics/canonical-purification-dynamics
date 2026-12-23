"""Test cheap local stopping on old development inputs."""

from ..predictor_drift_lift.scramble import baseline as b, validate as v
from ..predictor_drift_lift.solver import Lift
from unittest.mock import patch
import threading, json, sys


class Check(Lift):
    def first(self, j, d):
        if "--wide" in sys.argv:
            # Offline comparison of the two fixed contexts in the old failures.
            return (6, 6) if len(self.y.tensors) > 9 else (6, 8)
        return super().first(j, d)

    def more(self, q):
        return None


if __name__ == "__main__":
    threading.Thread(target=b.old.watchdog, daemon=True).start()
    for name, mode, seed in [
        ("bridge_low", "preserve", 120201),
        ("bridge_low", "change", 120197),
        ("interacting", "change", 709381),
    ]:
        init = {}
        for f, d, ops, prep, err in b.frames(
            "primary" if seed < 200000 else "fresh", name, mode, seed
        ):
            if d not in [0, 4, 16]:
                continue
            o = b.obs.Observe(f, init)
            b.geom.initial(o)
            h = b.old.digest(f.raw)
            with patch("transition_tdvp.predictor_drift_lift.solver.Lift", Check):
                data = v.solve("joint", f.raw, f.j)
            r = b.score("joint", data, o, h, 0.0, prep, 2e-6 * len(f.x) + 2e-8 + err)
            print(
                json.dumps(
                    dict(
                        case=name,
                        mode=mode,
                        d=d,
                        seed=seed,
                        pre=r["true_pre"],
                        end=r["upper"],
                        time=r["cost"],
                        q=r["entry"]["queries"][0],
                        dims=[a.shape[-1] for a in f.raw],
                    ),
                    default=lambda a: a.item(),
                ),
                flush=True,
            )
