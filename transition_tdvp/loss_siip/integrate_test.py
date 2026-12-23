"""Controller tests independent of all physical inputs."""

from dataclasses import replace
import numpy as np
import pytest
from .integrate import Controls, evolve


class Decay:
    """One-coordinate y' = -8 y test with a simulated compression budget."""

    def __init__(self, min_cap=1):
        self.min_cap = min_cap
        self.calls = []

    def initial(self):
        return 1.

    def force(self, x, t, cap, work, solver_cfg, prior):
        self.calls.append((x, t, cap, work, prior))
        return -8*x, dict(matvecs=1, dimension=1, converged=True, relative_residual=0.)

    def retract(self, x, cap):
        return x, .01 if cap < self.min_cap else 0.

    add = staticmethod(lambda x, y, c: x+c*y)
    scale = staticmethod(lambda x, c: x*c)
    bond = staticmethod(lambda x: 1)
    distance = staticmethod(lambda x, y: abs(x-y))


def test_rank_retry_cold_starts_and_checkpoints():
    cfg = Controls(cap=2, max_cap=5, curvature=.001, reuse=False)
    model = Decay(min_cap=4)
    times = [0., .125, .33, .5]
    states, receipt = evolve(model, times, cfg)
    assert all(prior is None and work == 2*cap for x,t,cap,work,prior in model.calls)
    assert [(x, cap) for x,t,cap,_,_ in model.calls if t == 0.] == [(1.,2),(1.,3),(1.,5)]
    assert receipt["rejects"] >= 2
    assert receipt["forces"] == len(model.calls)
    assert set(times).issubset(t for t, _ in states)
    assert np.all(np.diff([t for t, _ in states]) > 0)
    assert max(abs(x-np.exp(-8*t)) for t,x in states) < .0003


def test_two_midpoint_guard_and_fixed_order():
    model = Decay()
    cfg = Controls(curvature=.001, motion=100.)
    states, info = evolve(model, [0., .125], cfg)
    assert info["rejects"] > 0
    assert info["forces"] == 4*info["steps"] + 2*info["rejects"]
    assert model.calls[1][1] == model.calls[2][1]
    assert abs(states[-1][1]-np.exp(-1)) < 1.e-4
    for fixed4, expected in [(False, 1/3), (True, 3/8)]:
        base = replace(cfg, curvature=0., fixed4=fixed4)
        states, _ = evolve(model, [0., .125], base)
        assert abs(states[-1][1]-expected) < 1.e-14


def test_invalid_grid_or_control():
    with pytest.raises(ValueError):
        evolve(Decay(), [1., 1.])
    with pytest.raises(ValueError):
        Controls(cap=3, max_cap=2, curvature=.001)
    with pytest.raises(ValueError):
        Controls(curvature=-1.)
    with pytest.raises(ValueError):
        Controls(curvature=.003, fixed4=True)
