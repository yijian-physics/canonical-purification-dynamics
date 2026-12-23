"""Offline remote-loss geometry, joined physical MPO and matched bridge controls."""

from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import matrix_to_mpo

from ..dynamical_markov import bridge as base
from ..dynamical_markov.model import X
from ..dynamical_markov.reference import rho, root
from ..dynamical_markov.spatial_reference import chain_distance
from .crossing_reference import GUARD, matrix, metrics


def _target(half, u):
    """Observer only. Two orthogonal supports follow from the checked exact input."""
    k = len(half)
    ref = half + half
    a, b = ref[k - 1 : k + 1]
    v = np.kron(X, X)
    p = -0.5 * np.expm1(-2 * u)
    ref[k - 1] = np.concatenate([np.sqrt(1 - p) * a, np.sqrt(p) * (v @ a)], axis=2)
    ref[k] = np.concatenate([b, v @ b], axis=0)
    return ref


def run(n, V, t, half, prep_s, prep_upper, policy, repeats, seconds):
    """Only the prescribed isolated test receives an exact input."""
    from ..compact_siip.adaptive import expose

    tick = perf_counter()
    rr = rho(n, V, t, True)
    x = root(rr)
    base.gatecheck(x)
    ci, co, loss = base.losses(rr, n, 2)
    dmin = base.optimum(x, n, 2, check=True)
    exact = matrix_to_mpo(x, n).tensors
    obs_s = perf_counter() - tick
    records = []
    steps = []
    for mode in ("isolated", "own"):
        y = exact if mode == "isolated" else half
        inp = matrix(y)
        price = 0.0 if mode == "isolated" else prep_s
        before = 0.0 if mode == "isolated" else prep_upper
        for trial in range(repeats):
            order = ("candidate", "product", "lift")
            for method in order if trial % 2 == 0 else order[::-1]:
                tag = dict(n=n, V=V, t=t, method=method, mode=mode, trial=trial)
                rec = dict(
                    **tag,
                    width=4,
                    loss=loss,
                    in_cmi=ci,
                    out_cmi=co,
                    optimum=dmin,
                    geom_s=obs_s,
                    prep_s=price,
                    prep_upper=before,
                )
                start = perf_counter()
                if method == "candidate":
                    # All 2N sites enter expose, with a physical two-site generator only.
                    states, s = expose(
                        [a.copy() for a in y + y],
                        {n - 1: X, n: X},
                        base.S,
                        policy=policy,
                        seconds=seconds,
                    )
                    cost = perf_counter() - start
                    observer = perf_counter()
                    path = []
                    for i, (u, z) in enumerate(states):
                        d, sk = metrics(z)
                        err = chain_distance(z, _target(exact, u))
                        path.append(
                            dict(u=u, error=err, drift=d, skew=sk, bond=max(a.shape[-1] for a in z))
                        )
                    info = {k: v for k, v in s.items() if np.isscalar(v) and k != "seconds"}
                    rec.update(info, observer_s=perf_counter() - observer)
                elif method == "product":
                    old, path = base.siip(inp, x, n, policy.join)
                    cost = old["add_s"]
                    rec.update(
                        backend="product-block",
                        status="complete",
                        forces=old["forces"],
                        observer_s=perf_counter() - start - cost,
                    )
                else:
                    lift = base.fitted(inp, x, n, 2, 1)
                    cost = lift["fit_s"] + lift["apply_s"]
                    path = [dict(u=base.S, error=lift["error"], drift=lift["norm_drift"])]
                    rec.update(
                        backend="fitted",
                        status="complete",
                        forces=0,
                        observer_s=perf_counter() - start - cost,
                    )
                for j, r in enumerate(path):
                    steps.append(dict(**tag, idx=j, **r))
                peak = max(path, key=lambda r: r["error"])
                passed = (
                    rec["status"] == "complete"
                    and path[-1]["u"] == base.S
                    and before < 0.01
                    and peak["error"] + 2 * GUARD < 0.01
                )
                rec.update(
                    add_s=cost,
                    total_s=cost + price,
                    peak=peak["error"],
                    peak_u=peak["u"],
                    final=path[-1]["error"],
                    passed=passed,
                )
                records.append(rec)
    return records, steps
