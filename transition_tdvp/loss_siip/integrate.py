"""Time integration for root charts exposing the physical S-II-P force."""

from dataclasses import dataclass
from time import perf_counter
import numpy as np

from ..unified_siip.solver import SolverConfig


@dataclass(frozen=True)
class Controls:
    cap: int = 12
    iterations: int = 32
    rtol: float = 1e-5
    subdivisions: int = 1
    curvature: float = 0.
    motion: float = .24
    fixed4: bool = False
    reuse: bool = True
    max_cap: int = 0
    cut_target: float = .002

    def __post_init__(self):
        if self.max_cap and (self.max_cap < self.cap or not self.curvature):
            raise ValueError("adaptive rank needs controlled RK4 and max_cap >= cap")
        if not np.isfinite(self.cut_target) or self.cut_target <= 0.:
            raise ValueError("invalid cut target")
        if self.fixed4 and self.curvature:
            raise ValueError("choose fixed RK4 or controlled RK4")
        if self.cap < 1 or self.subdivisions < 1:
            raise ValueError("expected positive cap and subdivisions")
        if (self.motion <= 0 or self.curvature < 0
                or not np.isfinite([self.motion, self.curvature]).all()):
            raise ValueError("invalid midpoint controller")


def evolve(model, times, cfg=Controls(), *, record=None):
    """Store signed roots for a downstream observer. No reference or loss input.

    Positive curvature tolerance selects motion-limited RK4. Otherwise the
    baseline is Ralston RK3 unless fixed4 is set. No step uses a loss label.
    A cap on MINRES limits work, so residual misses are reported separately.
    """
    if (len(times) < 2 or not np.all(np.isfinite(times)) or times[0] < 0
            or not np.all(np.diff(times) > 0)):
        raise ValueError("supply increasing nonnegative physical times")
    solver = SolverConfig(iterations=cfg.iterations, rtol=cfg.rtol)
    cap = cfg.cap
    stats, cuts = [], []
    tick = perf_counter()
    x = model.initial()
    setup = perf_counter() - tick
    tick = perf_counter()
    states = [(times[0], x)]
    prior = None

    def evaluate(y, time, warm):
        f, info = model.force(y, time, cap, 2*cap, solver, prior=warm if cfg.reuse else None)
        stats.append(info)
        return f

    def mix(y, *terms):
        for c, f in terms:
            y = model.add(y, f, c)
        z, cut = model.retract(y, cap)
        cuts.append(cut)
        return z

    rejected = 0
    trial = np.inf
    for t0, end in zip(times, times[1:]):
        t = t0
        for u in np.linspace(t0, end, cfg.subdivisions+1)[1:]:
            if cfg.curvature or cfg.fixed4:
                while t < u:
                    k1 = evaluate(x, t, prior)
                    h = u-t
                    if cfg.curvature:
                        speed = model.distance(k1, model.scale(k1, 0.))
                        # Tile the remainder, avoiding a short tail step.
                        target = min(trial, cfg.motion/max(speed, 1.e-30))
                        h /= max(1, int(np.ceil(h/target-1.e-10)))
                    while True:
                        if t+h == t or len(stats) > 10000:
                            raise ArithmeticError("step budget exhausted")
                        begin = len(cuts)
                        k2 = evaluate(mix(x, (h/2, k1)), t+h/2, k1)
                        k3 = evaluate(mix(x, (h/2, k2)), t+h/2, k2)
                        if cfg.fixed4:
                            break
                        defect = h*model.distance(k3, k2)/6
                        if not np.isfinite(defect):
                            raise ArithmeticError("nonfinite curvature")
                        ratio = (cfg.curvature/max(defect, 1.e-30))**(1/3)
                        trial = h*min(2., max(.2, .9*ratio))
                        if defect <= cfg.curvature:
                            break
                        rejected += 1
                        h = trial
                    k4 = evaluate(mix(x, (h, k3)), t+h, k3)
                    y = mix(x, (h/6, k1), (h/3, k2), (h/3, k3), (h/6, k4))
                    if cap < cfg.max_cap and max(cuts[begin:]) > cfg.cut_target:
                        # Retry at the same accepted root, rebuilding all stages.
                        cap = min(cfg.max_cap, (3*cap+1)//2)
                        trial = h
                        rejected += 1
                        continue
                    x = y
                    prior = k4
                    t = u if u-(t+h) < 1.e-14*max(abs(u), 1.) else t+h
                    states.append((t, x))
                    if record is not None:
                        record(t, perf_counter()-tick, len(stats), rejected)
                continue
            h = u-t
            k1 = evaluate(x, t, prior)
            k2 = evaluate(mix(x, (h/2, k1)), t+h/2, k1)
            k3 = evaluate(mix(x, (.75*h, k2)), t+.75*h, k2)
            x = mix(x, (2*h/9, k1), (h/3, k2), (4*h/9, k3))
            prior = k3
            states.append((u, x))
            if record is not None:
                record(u, perf_counter()-tick, len(stats), rejected)
            t = u

    return states, dict(
        seconds=perf_counter()-tick, setup=setup, steps=len(states)-1,
        forces=len(stats), matvecs=sum(s['matvecs'] for s in stats),
        maxdim=max(s['dimension'] for s in stats),
        maxres=max(s['relative_residual'] for s in stats),
        missed=sum(not s['converged'] for s in stats),
        rejects=rejected, maxcut=max(cuts), bond=max(model.bond(y) for _, y in states),
    )
