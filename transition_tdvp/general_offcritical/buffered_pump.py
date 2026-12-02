"""Buffered physical jump contributions used to initialize a full projected solve."""

from functools import lru_cache
import numpy as np
from .local_response import LocalResponse
from .mpo import mpo_force
from .pump import Pump, projected_rhs
from dataclasses import dataclass


@lru_cache(maxsize=16)
def pump_terms(n, gamma, radius):
    terms = {}
    for j in range(n):
        for length, weight in [(1, gamma), (2, 1.0)]:
            if weight == 0 or j + length > n:
                continue
            start = max(0, j - radius)
            stop = min(n, j + length + radius)
            jump = np.zeros((2 ** (stop - start),) * 2)
            for k in range(j, j + length):
                op = np.ones((1, 1))
                for i in range(start, stop):
                    local = (
                        np.diag([1.0, -1.0])
                        if i < k
                        else np.array([[0.0, 0.0], [1.0, 0.0]])
                        if i == k
                        else np.eye(2)
                    )
                    op = np.kron(op, local)
                jump += op
            terms.setdefault((start, stop - start), []).append(
                (weight, jump, jump.T @ jump)
            )

    def dissipator(jumps):
        return lambda r: sum(
            w * (j @ r @ j.T - (jj @ r + r @ jj) / 2) for w, j, jj in jumps
        )

    return LocalResponse([(s, w, dissipator(js)) for (s, w), js in terms.items()])


@dataclass(frozen=True)
class BufferedPump(Pump):
    radius: int = 1

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        return mpo_force(
            x,
            work,
            solver_cfg,
            lambda x, s: projected_rhs(x, s, self.gamma),
            prior,
            seed_fn=pump_terms(self.n, self.gamma, self.radius),
        )


if __name__ == "__main__":
    from argparse import ArgumentParser
    from .pump_bench import run
    from ..unified_siip.adaptive import Config
    from .solver import SolverConfig

    p = ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--cap", type=int, default=12)
    p.add_argument("--radius", type=int, default=1)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--seconds", type=float, default=100.0)
    a = p.parse_args()
    c = Config(
        cap=a.cap,
        max_cap=a.cap,
        adaptive_bond=False,
        work_factor=2,
        opening=0.0001,
        atol=0.0005,
        reuse_endpoint_force=True,
        seconds=a.seconds,
        positivity_tol=0.01,
        solver=SolverConfig(iterations=a.iterations, rtol=1e-4),
    )
    run(
        f"buffer{a.radius}_n{a.n}_c{a.cap}_i{a.iterations}_t{a.T:g}",
        BufferedPump(n=a.n, radius=a.radius),
        c,
        a.T,
        0.01,
    )
