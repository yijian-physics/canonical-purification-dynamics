"""S120 local-lift controls, existing S-II-P baseline and remote-pair audit."""
import argparse
from pathlib import Path
from time import process_time

import numpy as np
from factor_tdvp.tangent_solver import matrix, tn

from ..cmi_loss_lift import opening, s120
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from .spin import Adapter, cases, checkpoints, pair_initial, prepared, reference

OUT = Path(__file__).with_name("results")


def baseline(n, prep, t0, T):
    """Existing compact S-II-P, BS3(2) with endpoint reuse on a fixed grid."""
    lawson = t0 == 0.
    cap = 6
    model = Adapter(n, prep, t0, cap)
    model.lawson = lawson
    marks = checkpoints(t0, T)
    h = marks[1] - marks[0]
    cfg = Config(
        cap=cap, max_cap=cap, step=h, opening=0., positivity_tol=.01,
        adaptive_time=False, adaptive_bond=False, reuse_endpoint_force=True,
        solver=SolverConfig(iterations=8 if lawson else 32,
                            rtol=1e-4 if lawson else 1e-6),
    )
    it = evolve(model, T, cfg, checkpoints=marks, initial=model.initial(), start_time=t0)
    cpu = 0.
    calls = matvecs = steps = 0
    observed = []
    for _ in range(cfg.max_steps + 1):
        start = process_time()
        row = next(it, None)
        cpu += process_time() - start
        if row is None:
            break
        t, x, receipt = row
        for stage in receipt["stages"]:
            calls += int(not stage.get("reused", False))
            matvecs += stage["matvecs"]
        if receipt["accepted"]:
            steps += int(t > t0)
            if t in marks:
                observed.append(t)
                yield dict(
                    n=n, prep=prep, start=t0, t=t, lawson=int(lawson),
                    cap=cap, iterations=cfg.solver.iterations, rtol=cfg.solver.rtol,
                    dt=h, steps=steps, forces=calls, matvecs=matvecs,
                    bond=model.bond(x), error=model.error(x, t), cpu_s=cpu,
                )
    if observed != marks:
        raise ArithmeticError("missing S-II-P checkpoints")


def pair_information(c):
    """Mutual information in nats of two unbiased classical bits."""
    return .5 * ((1 + c) * np.log1p(c) + (1 - c) * np.log1p(-c))


def pair_first(n, width, h):
    """Dense cross-check of first-gate CMI and exact-input active optimum."""
    term = s120.spin.terms(n, 0.)[0]
    p = pair_initial(n)
    q = s120.spin.channel(h, term, n)(p, 0)
    x, hx = s120.root_entropy(p)
    y, hy = s120.root_entropy(q)
    cmi, loss = opening.information(p, hx, q, hy, n, 0, width, *term[:2])
    optimum = s120.optimum(s120.unfold(x, n, 0, width), s120.unfold(y, n, 0, width))
    return cmi, loss, optimum


def lift(n, prep, t0, T, width, audit=None):
    """Native TT lift. Exact physical window clocks. No intermediate restarts."""
    terms = s120.spin.terms(n, 0.)
    clocks = np.full(len(terms), t0)
    marks = checkpoints(t0, T)
    if prep == "polarized" and t0 == 0 and T >= .125:
        marks[1:1] = [.01, .02]
    cap = 16
    method = "polar" if prep in ("fair", "biased") else "procrustes"
    fit = width if method == "polar" else min(width + 2, n - 1)
    x0 = reference(n, prep, t0)
    if t0 or prep == "polarized":
        state = tn.from_dense(tn.to_interleaved(x0, n), n, cap)
    else:
        initial = prepared(n, prep)
        initial.tensors = [a.real for a in initial.tensors]
        state, _ = tn.compress(initial, cap, normalize=True)
    cpu = 0.
    gates = 0
    c = .8
    for k, t in enumerate(marks):
        if k:
            h = t - marks[k - 1]
            for i, term in enumerate(terms):
                start = process_time()
                left, _, m, _ = s120.windows(
                    n, "polarized" if prep == "pair" else prep, term, width, fit
                )
                if prep == "pair":
                    if fit >= n or t0 != 0.:
                        raise ValueError("expected proper windows from the pair preparation")
                    # Every proper contiguous marginal remains maximally mixed.
                    p = np.eye(2**fit) / 2**fit
                else:
                    p = s120.marginal(n, prep, terms, clocks, m, fit)
                gate = s120.fit_gate(p, left, width, m, fit, term, h, method)
                s120.core.apply(state, left, width, gate, cap)
                clocks[i] += h
                gates += 1
                cpu += process_time() - start
                if prep == "pair" and audit is not None:
                    j, size, rate = term
                    active = (j == 0 or j + size == n)
                    d = c * np.exp(-2 * rate * h) if active else c
                    best = 2 * np.sin(.25 * (np.arcsin(c) - np.arcsin(d)))
                    before, after = pair_information(c), pair_information(d)
                    if gates == 1:
                        np.testing.assert_allclose(
                            pair_first(n, width, h), [before, before - after, best],
                            atol=2e-11, rtol=0.,
                        )
                    audit.append(dict(
                        n=n, gate=gates, sweep=k, h=h, j=j, support=size,
                        width=width, fit=fit, cmi=before if active else 0.,
                        post=after if active else 0., loss=before - after,
                        best=best, fit_residual=gate.residual,
                        rotation_distance=np.linalg.norm(gate.rotation - np.eye(len(gate.rotation))),
                    ))
                    c = d
        ref = reference(n, prep, t)
        yield dict(
            n=n, prep=prep, start=t0, t=t, method=method, width=width, fit=fit,
            cap=cap, gates=gates, bond=state.bond_dimension(),
            error=np.linalg.norm(matrix(state) - ref),
            motion=np.linalg.norm(ref - x0), cpu_s=cpu,
        )


def lifts(audit):
    for n, prep, t0, T in cases() + [(10, "pair", 0., 1.)]:
        widths = (4, 6) if prep != "pair" else (6,)
        for w in widths:
            yield from lift(n, prep, t0, T, w, audit)


def polarized_lifts():
    """Additional continuation and quench on the shared controller's output grid."""
    for start, end in [(.125, .25), (0., 1.)]:
        for width in (4, 6):
            yield from lift(10, "polarized", start, end, width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = (row for case in cases() for row in baseline(*case))
    s120.save(rows, args.out / "spin_baseline.csv")
    audit = []
    s120.save(lifts(audit), args.out / "spin_lifts.csv")
    s120.save(iter(audit), args.out / "spin_pair.csv")
    s120.save(polarized_lifts(), args.out / "spin_late.csv")


if __name__ == "__main__":
    main()
