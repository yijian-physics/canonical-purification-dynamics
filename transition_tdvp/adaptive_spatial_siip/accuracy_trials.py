"""Numerical controls with independent physical references and no archived reads."""

from dataclasses import replace
from time import perf_counter
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply
from ..compact_siip.adaptive import Policy, evolve
from ..dynamical_markov.model import terms, TIMES, generator, spin
from ..dynamical_markov.reference import rho, root
from .crossing_reference import matrix, GUARD
from .crossing import save

OUT = Path(__file__).with_name("accuracy_data")


def holdout(n):
    rng = np.random.default_rng(7241)
    theta = rng.uniform(-np.pi, np.pi, n)
    U = [np.diag(np.exp([1j * r / 2, -1j * r / 2])) for r in theta]

    def change(rows):
        return [
            (
                float(c * rng.uniform(0.85, 1.15)),
                {i: U[i] @ a @ U[i].conj().T for i, a in ops.items()},
            )
            for c, ops in rows
        ]

    return tuple(map(change, terms(n, 0.5)))


def observe(n, H, L, times):
    # All spins and all matrix elements, in column order, outside the solver.
    h = sum(c * spin(n, op) for c, op in H)
    eye = sparse.eye(2**n, format="csr")
    g = -1j * (sparse.kron(eye, h) - sparse.kron(h.T, eye))
    for c, op in L:
        j = spin(n, op)
        jj = j.getH() @ j
        g += c * (
            sparse.kron(j.conjugate(), j) - 0.5 * (sparse.kron(eye, jj) + sparse.kron(jj.T, eye))
        )
    g = g.tocsr()
    x = np.zeros(4**n, complex)
    x[0] = 1.0
    t0 = 0.0
    for t in times:
        if t > t0:
            x = expm_multiply(g * (t - t0), x)
        a = x.reshape((2**n,) * 2, order="F")
        assert abs(np.trace(a) - 1) < 1e-10
        yield root(a)
        t0 = t


def grid():
    for n in (5, 7):
        for name, cfg in [
            ("v1", {}),
            ("cap4", dict(cap=4)),
            ("cap8", dict(cap=8)),
            ("trim", dict(tol=3.0e-4)),
            ("short", dict(iterations=12)),
            ("damped", dict(shift=1.0e-4)),
            ("tight", dict(curvature=2.5e-4, motion=0.12)),
        ]:
            yield n, name, replace(Policy(), **cfg), 0.2
    for cap in [20, 32, 48]:
        yield 7, "cap" + str(cap), Policy(cap=cap), 1.2
    yield 7, "rotated", Policy(), 1.2


def run():
    reports, rows = [], []
    for n, tag, p, end in grid():
        H, L = holdout(n) if tag == "rotated" else terms(n, 0.5)
        clocks = [0.0] + [t for t in TIMES if t <= end]
        states, work = evolve(
            None, clocks, generator(n, H, L), policy=p, strings=(H, L), seconds=180
        )
        tick = perf_counter()
        goals = (
            observe(n, H, L, [t for t, _ in states])
            if tag == "rotated"
            else (root(rho(n, 0.5, t)) for t, _ in states)
        )
        part = []
        for i, ((t, y), ref) in enumerate(zip(states, goals)):
            a = matrix(y)
            ev = np.linalg.eigvalsh((a + a.conj().T) / 2)
            part.append(
                dict(
                    n=n,
                    variant=tag,
                    t=t,
                    error=np.linalg.norm(a - ref),
                    rank=max(k.shape[-1] for k in y),
                    skew=np.linalg.norm(a - a.conj().T),
                    drift=abs(np.linalg.norm(a) - 1),
                    negative=np.linalg.norm(ev[ev < 0]),
                    common=int(t in clocks),
                    forces=0 if i == 0 else work["steps_log"][i - 1]["forces"],
                )
            )
        key = max(part, key=lambda x: x["error"])
        peak = key["error"]
        passed = work["status"] == "complete" and states[-1][0] == end and peak + GUARD < 0.01
        rows.extend(part)
        reports.append(
            dict(
                n=n,
                variant=tag,
                limit=end,
                peak=peak,
                peak_t=key["t"],
                common=max(x["error"] for x in part if x["common"]),
                final=part[-1]["error"],
                passed=passed,
                observer=perf_counter() - tick,
                **{k: v for k, v in work.items() if k != "steps_log"},
            )
        )
        print(n, tag, peak, work["max_rank"], work["seconds"], work["status"], flush=True)
        save(OUT / "grid.csv", reports)
        save(OUT / "steps.csv.gz", rows)


if __name__ == "__main__":
    run()
