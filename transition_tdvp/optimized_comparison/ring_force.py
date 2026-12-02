"""Native two-site odd-TT forces, with product and adjacent-block inverse metrics."""

from time import perf_counter
import numpy as np
from scipy.sparse.linalg import LinearOperator, minres

from ..root_only_certified.ring_solver import Frame, jacobi
from ..root_only_certified import ring_tt as tt
from .ring_cross import interpolate, SampledTrain, values


def pair_tables(x):
    """Two-site diagonal marginals of X², contracted with left and right environments."""
    right = [None] * (x.n + 1)
    right[-1] = np.ones((1, 1))
    for j in reversed(range(x.n)):
        a = x.a[j]
        right[j] = sum(a[:, s] @ right[j + 1] @ a[:, s].T for s in range(2))
    left = np.ones((1, 1))
    blocks = []
    for j in range(0, x.n - 1, 2):
        a, b = x.a[j : j + 2]
        entries = np.empty((2, 2))
        next_left = np.zeros_like(right[j + 2])
        for s in range(2):
            for t in range(2):
                core = a[:, s] @ b[:, t]
                term = core.T @ left @ core
                entries[s, t] = np.sum(right[j + 2] * term)
                next_left += term
        inverse = 1 / np.sqrt(np.maximum(entries, 1e-12))
        blocks.append(inverse / np.max(inverse))
        left = next_left
    return blocks


def pair_weight(y, tables):
    cores, charges = y.a.copy(), y.q.copy()
    for k, w in enumerate(tables):
        j = 2 * k
        a, b = y.a[j : j + 2]
        first = np.zeros((a.shape[0], 2, a.shape[-1], 2))
        for s in range(2):
            first[:, s, :, s] = a[:, s]
        cores[j] = first.reshape(a.shape[0], 2, -1)
        cores[j + 1] = (b[:, None, :, :] * w[None, :, :, None]).reshape(
            -1, 2, b.shape[-1]
        )
        charges[j + 1] = np.repeat(y.q[j + 1], 2)
    return tt.Train(cores, charges)


def conditional_weights(x, memory):
    """Inverse square-root Markov weight from overlapping local X² marginals."""
    suffix = [None] * (x.n + 1)
    suffix[x.n] = np.ones((1, 1))
    prefix = [np.ones((1, 1))]
    for j in reversed(range(x.n)):
        a = x.a[j]
        suffix[j] = sum(a[:, s] @ suffix[j + 1] @ a[:, s].T for s in range(2))
    for a in x.a:
        prefix.append(sum(a[:, s].T @ prefix[-1] @ a[:, s] for s in range(2)))
    weights = []
    for j in range(x.n):
        begin = max(0, j - memory)
        envs = [prefix[begin]]
        for core in x.a[begin : j + 1]:
            envs = [core[:, s].T @ env @ core[:, s] for env in envs for s in range(2)]
        mass = np.array([np.sum(env * suffix[j + 1]) for env in envs]).reshape(-1, 2)
        mass = np.maximum(mass, 1e-12)
        conditional = mass / mass.sum(axis=1, keepdims=True)
        w = 1 / np.sqrt(conditional)
        weights.append(w / w.max())
    return weights


def conditional_apply(y, weights):
    """Carry the preceding local bit history on a bounded auxiliary bond."""
    a = []
    charges = []
    for j, (v, w) in enumerate(zip(y.a, weights)):
        left, _, right = v.shape
        history = len(w)
        next_history = len(weights[j + 1]) if j + 1 < y.n else 1
        tile = np.zeros((left, history, 2, right, next_history))
        for h in range(history):
            for s in range(2):
                tile[:, h, s, :, (2 * h + s) % next_history] = w[h, s] * v[:, s, :]
        a.append(tile.reshape(left * history, 2, right * next_history))
        charges.append(np.repeat(y.q[j], history))
    return tt.Train(a, charges + [y.q[-1]])


def metric_actions(x, frame, metric):
    if metric == "product":
        weights = tt.weights(x)
        ops = [w.reshape(1, 2, 1) for w in weights]
        return lambda y: tt.weighted(y, weights), lambda z: frame.encode(
            frame.decode(z), ops
        )
    if metric == "pair":
        tables = pair_tables(x)
        apply = lambda y: pair_weight(y, tables)
        return apply, lambda z: frame.encode(apply(frame.decode(z)))
    if metric in ("chain1", "chain2"):
        weights = conditional_weights(x, int(metric[-1]))
        apply = lambda y: conditional_apply(y, weights)
        return apply, lambda z: frame.encode(apply(frame.decode(z)))
    if metric == "jacobi":
        inv = jacobi(frame)
        return None, lambda z: inv * z
    if metric == "identity":
        return lambda y: y, lambda z: z
    raise ValueError(metric)


def force(x, alpha, arm, work, metric, rtol, iterations, prior=None, refined=False):
    """Return the retracted force, ambient/coordinate warm-start train and residual audit."""
    start = perf_counter()
    lo, hi, _ = tt.positivity(x, visits=256)
    if lo <= 0 and refined:
        lo, hi, _ = tt.positivity(x, visits=2048)
    if lo <= 0:
        raise ArithmeticError("occupied_range_sign_unresolved")
    rhs, source_error, peak = tt.source(x, alpha, work)
    frame = Frame(x)
    b = frame.encode(rhs)
    cross_count = 0
    cross_seed = None
    metric_name = metric
    if metric in ("cross", "lowcross"):
        sample_train = (
            SampledTrain if refined else lambda y: lambda words: values(y, words)
        )
        x_samples = sample_train(x)

        def inverse(words):
            return 0.5 / x_samples(words)

        if metric == "cross" and arm == "A":
            # A finite work-rank approximation to the ambient unknown; acceptance
            # and all later corrections use the native unpreconditioned TT residual.
            rhs_samples = sample_train(rhs)
            cross_seed, cross_count = interpolate(
                x.n, work, lambda words: rhs_samples(words) * inverse(words)
            )
            metric_name = "product"
        else:
            # Restricted rank, independent of b. No ambient force is computed
            # for this Galerkin preconditioner or supplied as an initial value.
            approx, cross_count = interpolate(
                x.n, min(6, max(2, 2 ** (x.n // 2) - 2)), inverse
            )
            lo_metric, _, _ = tt.positivity(approx, visits=96)
            if lo_metric > 0:
                ambient_metric = lambda y: tt.had(approx, y)
                projected_metric = lambda z: frame.encode(frame.decode(z), approx.a)
            else:
                metric_name = "product"
    if metric_name not in ("cross", "lowcross"):
        ambient_metric, projected_metric = metric_actions(x, frame, metric_name)
    normb = tt.stable_norm(rhs)
    matvecs = 0

    def cut(y):
        nonlocal peak
        peak = max(peak, y.bond)
        return tt.rounded(y, work)[0]

    def apply(y):
        nonlocal matvecs
        matvecs += 1
        return tt.scale(tt.had(x, y), 2.0)

    def action(z):
        nonlocal matvecs
        matvecs += 1
        return 2 * frame.encode(frame.decode(z), x.a)

    solver = "PCG"
    k = 0
    if arm == "A":
        if ambient_metric is None:
            raise ValueError(
                "Jacobi in tangent coordinates is unavailable in ambient TT"
            )
        tol = max(1e-13, rtol * normb)
        if cross_seed is not None:
            prior = cross_seed
        y = tt.scale(x, 0.0) if prior is None else cut(prior)
        r = rhs if prior is None else cut(tt.add(rhs, apply(y), -1.0))
        p = None
        prev = 0.0
        for _ in range(iterations):
            if tt.stable_norm(r) <= tol:
                break
            z = cut(ambient_metric(r))
            rz = tt.dot(r, z)
            p = z if p is None else cut(tt.add(z, p, rz / prev))
            ap = cut(apply(p))
            curvature = tt.dot(p, ap)
            if min(curvature, rz) <= 0:
                solver = "compressed_PCG_curvature_stop"
                break
            step = rz / curvature
            y = cut(tt.add(y, p, step))
            r = cut(tt.add(r, ap, -step))
            prev = rz
            k += 1
            if k % 12 == 0:
                r = cut(tt.add(rhs, apply(y), -1.0))
                p = None
        raw_res = tt.stable_norm(tt.add(rhs, apply(y), -1.0))
        v = frame.encode(y)
        warm = y
    elif arm == "G":
        tol = max(1e-13, rtol * np.linalg.norm(b))
        v = np.zeros_like(b) if prior is None else frame.encode(prior)
        r = b.copy() if prior is None else b - action(v)
        p = None
        prev = 0.0
        for _ in range(iterations):
            if np.linalg.norm(r) <= tol:
                break
            z = projected_metric(r)
            rz = float(r @ z)
            p = z if p is None else z + rz / prev * p
            ap = action(p)
            curvature = float(p @ ap)
            if min(curvature, rz) <= 0:
                solver = "MINRES"
                op = LinearOperator((len(b), len(b)), matvec=action, dtype=float)

                def count(_):
                    nonlocal k
                    k += 1

                v, _ = minres(
                    op,
                    b,
                    x0=v,
                    rtol=rtol,
                    maxiter=max(1, iterations - k),
                    callback=count,
                )
                break
            step = rz / curvature
            v += step * p
            r -= step * ap
            prev = rz
            k += 1
            if k % 24 == 0:
                r = b - action(v)
                p = None
        raw_res = float(np.linalg.norm(b - action(v)))
        warm = None
    else:
        raise ValueError(arm)
    radial = float(frame.encode(x) @ v)
    used = cut(tt.add(frame.decode(v), x, -radial))
    defect = tt.add(rhs, apply(used), -1.0)
    peak = max(peak, defect.bond)
    audit = dict(
        solver=solver,
        metric_applied=metric_name,
        cross_samples=cross_count,
        iterations=k,
        matvecs=matvecs,
        work_peak=peak,
        stored_force_bond=used.bond,
        dim=frame.dimension,
        range_lower=lo,
        range_upper=hi,
        source_remainder=source_error,
        removed_source=0.0,
        radial=radial,
        resolved_residual=raw_res + source_error,
        ambient_before_projection=raw_res + source_error if arm == "A" else None,
        projected_after_cut=float(np.linalg.norm(frame.encode(defect))) + source_error,
        physical_after_cut=tt.stable_norm(defect) + source_error,
        goal=tol,
        elapsed=perf_counter() - start,
    )
    return used, (warm if warm is not None else used), audit
