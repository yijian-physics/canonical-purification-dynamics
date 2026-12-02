"""Two-site Hermitian TDVP forces using native spatial MPO and tangent coordinates."""

from copy import copy
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, minres, lsmr
from factor_tdvp.tangent_solver import tn, mpo
from cp_accuracy_refinement import hermitian_round
from ..root_only_certified.coherent_algebra import identity, multiply
from ..spcg_galerkin_scaling.projected_solver import Problem, _solver


def _scale(x, c):
    out = copy(x)
    out.tensors = list(x.tensors)
    out.tensors[0] = c * x.tensors[0]
    return out


def _metric(x, name):
    if name == "identity":
        return lambda a: a
    if name == "charge-spectrum":
        from .spin_metric import count_metric

        return count_metric(x)
    if name == "pair":
        from .force_metric import pair_maps, ambient_action

        maps = pair_maps(x)
        return lambda a: ambient_action(maps, a)
    if name != "product":
        raise ValueError("ambient metric must be identity or product")
    weights = mpo.product_preconditioner(x)
    ops = [np.kron(w, w.T) for w in weights]

    def apply(a):
        out = copy(a)
        out.tensors = [
            np.einsum("ij,ajb->aib", op, core) for op, core in zip(ops, a.tensors)
        ]
        return out

    return apply


class _Ambient:
    """Round Krylov vectors independently of the stored root and its tangent."""

    def __init__(self, x, rhs, work, shift):
        self.x, self.rhs, self.work, self.shift = x, rhs, work, shift
        self.calls = 0
        self.peak = rhs.bond_dimension()
        self.vector = 1
        self.roundings = 0
        self.max_discard = 0.0
        self.product_peak = 0

    def cut(self, a):
        self.peak = max(self.peak, a.bond_dimension())
        z, receipt = tn.compress(a, self.work, tolerance=1e-14)
        self.roundings += 1
        self.max_discard = max(self.max_discard, receipt["discarded_bound"])
        self.vector = max(self.vector, z.bond_dimension())
        return z

    def add(self, a, b, c):
        return self.cut(tn.add(a, b, beta=c))

    def raw(self, y):
        # The second term is (XY)† for Hermitian X,Y. All stored operator
        # sums, congruences and real Krylov scalars preserve Hermiticity up to rounding.
        z = multiply(self.x, y)
        self.product_peak = max(self.product_peak, z.bond_dimension())
        v = tn.add(z, mpo.adjoint(z))
        self.peak = max(self.peak, v.bond_dimension())
        return v

    def apply(self, y):
        self.calls += 1
        a = self.raw(y)
        if self.shift:
            a = tn.add(a, y, beta=self.shift)
        return self.cut(a)

    def residual(self, y):
        return self.add(self.rhs, self.apply(y), -1.0)

    def original_residual(self, y, source):
        raw = tn.add(self.raw(y), source, beta=-1.0)
        self.peak = max(self.peak, raw.bond_dimension())
        return tn.norm(raw)


def _cgls(m, y, bnorm, goal, budget):
    """Zero-start CGLS on a symmetric system selects the Euclidean pseudoinverse."""
    r = m.rhs
    s = m.apply(r)
    p = s
    gamma = tn.overlap(s, s).real
    normal_floor = max(
        3e-14 * (2 + abs(m.shift)) * bnorm,
        1e-5 * goal / max(bnorm, 1e-300) * np.sqrt(max(gamma, 0.0)),
    )
    history = []
    for k in range(budget):
        if gamma <= normal_floor**2:
            break
        q = m.apply(p)
        norm2 = tn.overlap(q, q).real
        if norm2 <= 0 or gamma <= 0:
            break
        alpha = gamma / norm2
        y = m.add(y, p, alpha)
        r = m.add(r, q, -alpha)
        err = tn.norm(r)
        history.append(float(err / max(bnorm, 1e-200)))
        if err <= goal:
            break
        s = m.apply(r)
        next_gamma = tn.overlap(s, s).real
        p = m.add(s, p, next_gamma / gamma)
        gamma = next_gamma
    return y, history


def _gcr(m, y, pre, bnorm, goal, budget, restart):
    """Right-preconditioned restarted generalized conjugate residual iteration.

    Minimize the residual over generated directions. Rounding can perturb
    conjugacy, so we replace the recurrence residual at restart boundaries.
    """
    r = m.residual(y)
    history = []
    retained = []
    for k in range(budget):
        if tn.norm(r) <= goal:
            break
        if k and k % restart == 0:
            retained = []
            r = m.residual(y)
        p = pre(r)
        v = m.apply(p)
        for old, image in retained:
            coeff = tn.overlap(image, v).real
            v = m.add(v, image, -coeff)
            p = m.add(p, old, -coeff)
        length = tn.norm(v)
        if length < 1e-300:
            break
        v, p = _scale(v, 1 / length), _scale(p, 1 / length)
        alpha = tn.overlap(v, r).real
        y = m.add(y, p, alpha)
        r = m.add(r, v, -alpha)
        retained.append((p, v))
        history.append(float(tn.norm(r) / max(bnorm, 1e-200)))
    return y, history


def solve_force(
    x,
    rhs,
    arm,
    *,
    work,
    force_cap=None,
    metric="product",
    maxiter=8,
    rtol=1e-6,
    shift=0.0,
    prior=None,
    trust=None,
    positive=False,
    compatible=False,
    restart=6,
    chart="native",
    range_check="tensor",
    range_policy="practical",
):
    """Return the physical velocity and quantitative audit on the incoming root.

    rhs is the full physical L(X²). shift is an absolute additive Sylvester
    shift. positive declares external evidence for a strictly positive working
    system; compatible declares a known invariant nonsingular range containing
    the prior/source and preserved by the metric. At an unverified, unshifted
    singular stage both arms use the zero-gauge least-squares fallback.
    """
    start = perf_counter()
    if range_policy not in ("practical", "conservative"):
        raise ValueError("unknown shifted-range policy")
    if chart not in ("auto", "native", "split") or range_check not in (
        "tensor",
        "spectrum",
    ):
        raise ValueError("unknown Krylov coordinates or range audit")
    if metric not in (
        "product",
        "identity",
        "jacobi",
        "pair",
        "local-spectrum",
        "charge-spectrum",
    ) or (arm == "S-PCG" and metric == "jacobi"):
        raise ValueError("Jacobi belongs to the projected frame")
    if arm not in ("S-PCG", "S-II-P") or x.n != rhs.n:
        raise ValueError("invalid arm or inconsistent chain lengths")
    if work < 1 or maxiter < 0 or shift < 0 or not 0 < rtol < 1 or restart < 1:
        raise ValueError("invalid work cap, Krylov budget, shift, restart or tolerance")
    if force_cap is None:
        force_cap = work
    if force_cap < 1 or (trust is not None and (trust < 0 or prior is None)):
        raise ValueError("invalid force cap or trust radius")
    # The tangent frame depends only on X. Encoding the unrounded physical
    # RHS once avoids repeated source projections/roundings in Galerkin.
    # One saturated two-site patch is sufficient for the union of all
    # adjacent variations to be complete. Test actual active Hermitian ranks.
    full_patch = False
    if (
        (chart == "split" or (chart == "auto" and metric == "local-spectrum"))
        and x.n <= 7
        and work >= 4 ** (x.n // 2)
        and metric in ("identity", "product", "local-spectrum")
    ):
        active = hermitian_round(x, x.bond_dimension())
        full_patch = any(
            active.tensors[j].shape[0] == 4**j
            and active.tensors[j + 1].shape[-1] == 4 ** (x.n - j - 2)
            for j in range(x.n - 1)
        )
    p = None if full_patch else Problem(x, x, "none", 1e-12)
    dimension = 4**x.n if full_patch else p.space.dimension
    size = tn.norm(rhs)
    b = None if full_patch else p.space.encode(rhs)
    psize = size if full_patch else np.linalg.norm(b)
    ambient = _Ambient(x, rhs, work, shift)
    auto = 0.0
    smallest_pair = None
    audited_invertible = None
    audit = None
    working_rhs, working_b = rhs, b
    if range_policy == "conservative" and range_check == "spectrum":
        from .force_range import audit as finite_audit

        audit = finite_audit(x, rhs, arm, p, dimension, shift)
        auto, smallest_pair, audited_invertible = (
            audit["minimum"],
            audit["smallest"],
            audit["invertible"],
        )
        working_rhs = audit["source"]
        if audit["coordinates"] is not None:
            working_b = audit["coordinates"]
        elif b is not None and working_rhs is not rhs:
            working_b = p.space.encode(working_rhs)
    elif not positive and range_check == "spectrum":
        if x.n > 8:
            raise ValueError(
                "finite current-root range audit is limited to eight sites"
            )
        from factor_tdvp.tangent_solver import matrix

        current = matrix(x)
        spectrum = np.linalg.eigvalsh((current + current.conj().T) / 2)
        auto = float(2 * spectrum[0] + shift)
        if arm == "S-PCG" or dimension == 4**x.n:
            sums = spectrum[:, None] + spectrum + shift
            smallest_pair = float(np.min(abs(sums)))
            audited_invertible = smallest_pair > 1e-12 * max(
                float(np.max(abs(sums))), 1e-300
            )
    elif not positive:
        d = 2.0**x.n
        center = mpo.trace(x).real / d
        radius = tn.norm(tn.add(x, identity(x.n), beta=-center))
        auto = 2 * (center - radius) + shift
    pos = bool(positive or auto > 1e-14)
    if audit is not None:
        pos = bool(auto > 1e-14 and audited_invertible is not False)
    uncertified_singular = not (
        pos
        or compatible
        or audited_invertible
        or (shift > 0 and audited_invertible is not False)
    )
    if range_policy == "conservative":
        # With an independent singularity finding, neither an additive shift
        # nor an unaudited user declaration supplies a minimum-norm gauge.
        uncertified_singular = not (pos or audited_invertible)
    assumed_shift = bool(
        range_policy == "practical"
        and shift > 0
        and not pos
        and not compatible
        and audited_invertible is None
    )
    name = "identity" if uncertified_singular else metric
    warm = prior is not None and not uncertified_singular
    goal = max(1e-14, rtol * (size if arm == "S-PCG" else psize))
    ambient_residual = None
    history = []
    breakdown = False
    initial = 0.0
    source_cut = 0.0
    trust_scale = 1.0
    calls_center = 0
    saturated = (
        chart in ("auto", "split")
        and metric != "charge-spectrum"
        and x.n <= 8
        and work >= 4 ** (x.n // 2)
        and (arm == "S-PCG" or (dimension == 4**x.n and metric != "jacobi"))
    )
    if metric == "local-spectrum" and (not saturated or x.n > 7):
        raise ValueError(
            "local-spectrum requires a saturated ambient chart or complete Galerkin frame at N<=7"
        )
    split = (
        saturated
        and (chart == "split" or metric == "local-spectrum")
        and x.n <= 7
        and name in ("identity", "product", "local-spectrum")
    )
    if saturated:
        from . import force_center

        y, center = force_center.solve(
            x,
            working_rhs,
            prior if warm else None,
            name,
            shift,
            goal,
            maxiter,
            pos,
            uncertified_singular,
            trust,
            split=split,
        )
        if arm == "S-PCG":
            ambient_residual = (
                float(center["residual"])
                if working_rhs is rhs
                else center["audit"](y, rhs)
            )
        v = None if full_patch else p.space.encode(y)
        calls_center = center["calls"]
        method = arm + "_" + center["method"]
        trust_scale, initial, count, breakdown = (
            center["trust_scale"],
            center["initial"],
            center["count"],
            center["breakdown"],
        )
        ambient.vector = 4 ** (x.n // 2)
        ambient.peak = max(ambient.peak, ambient.vector)
    elif arm == "S-PCG":
        bwork, discard = tn.compress(working_rhs, work, tolerance=1e-14)
        ambient.rhs = bwork
        source_cut = discard["discarded_bound"]
        y0 = ambient.cut(prior) if warm else _scale(x, 0.0)
        r0 = ambient.residual(y0) if warm else bwork
        initial = tn.norm(r0)
        count = 0
        y = y0
        method = (
            "ambient_pcg"
            if pos
            else ("ambient_cgls" if uncertified_singular else "ambient_gcr")
        )
        if initial > goal and maxiter:
            base = _metric(x, name)

            def pre(z):
                w = base(z)
                ambient.peak = max(ambient.peak, w.bond_dimension())
                if w.bond_dimension() > work:
                    return ambient.cut(w)
                return w

            if pos:
                y, receipt = mpo.restarted_pcg(
                    y0,
                    ambient.residual,
                    ambient.apply,
                    pre,
                    ambient.add,
                    tn.overlap,
                    tn.norm,
                    max(size, 1e-200),
                    goal / max(size, 1e-200),
                    maxiter,
                    restart_every=restart,
                )
                history = receipt["history"]
                count = receipt["iterations"]
                breakdown = receipt["curvature_failure"]
                if breakdown and count < maxiter:
                    y, h = _gcr(ambient, y, pre, size, goal, maxiter - count, restart)
                    count += len(h)
                    history = list(history) + h
                    method = "ambient_pcg_then_gcr"
            elif uncertified_singular:
                y, history = _cgls(ambient, y0, size, goal, maxiter)
                count = len(history)
            else:
                y, history = _gcr(ambient, y0, pre, size, goal, maxiter, restart)
                count = len(history)
        if warm and trust is not None:
            delta = tn.norm(tn.add(y, y0, beta=-1.0))
            trust_scale = min(1.0, trust * tn.norm(y0) / max(delta, 1e-300))
            if trust_scale < 1:
                y = ambient.cut(tn.add(y0, y, alpha=1 - trust_scale, beta=trust_scale))
        y = hermitian_round(y, work)
        ambient_residual = ambient.original_residual(y, rhs)
        v = p.space.encode(y)
    else:
        y0 = p.space.encode(prior) if warm else np.zeros_like(b)

        def action(z):
            out = p.apply(z)
            if shift:
                out += shift * z
            return out

        r = working_b - action(y0) if warm else working_b
        initial = float(np.linalg.norm(r))
        corr = np.zeros_like(b)
        count = 0
        method = (
            "projected_pcg"
            if pos
            else ("projected_lsmr" if uncertified_singular else "projected_minres")
        )
        if initial > goal and maxiter:
            if name == "charge-spectrum":
                from .spin_metric import count_ops
                from ..projected import _COORDS
                from galerkin_sylvester_tdvp.witness_anchor_preconditioner import (
                    encode_action,
                )

                ops = [
                    np.einsum(
                        "ps,asit,qi->apqt", _COORDS.conj(), a, _COORDS, optimize=True
                    )
                    for a in count_ops(x)
                ]
                frame = p.space.frame

                def pre(v):
                    z = frame.decode(p.space.lift(v))
                    return p.space.restrict(encode_action(frame, ops, z).real)
            elif name == "pair":
                from .force_metric import projected_action

                pre = projected_action(p)
            else:
                pre = p.metric(name)
            if pos:
                corr, count, flag = _solver(
                    action, r, pre, "pcg", goal / initial, 1e-16, maxiter
                )
                breakdown = flag == -1
            if not pos or (breakdown and count < maxiter):
                left = maxiter - count
                op = LinearOperator(
                    (len(b), len(b)), matvec=action, rmatvec=action, dtype=float
                )
                if uncertified_singular:
                    corr, flag, count, *_ = lsmr(
                        op,
                        r,
                        atol=1e-5 * goal / initial,
                        btol=0.5 * goal / initial,
                        conlim=0,
                        maxiter=left,
                    )
                else:
                    metric_op = (
                        LinearOperator(op.shape, matvec=pre, dtype=float)
                        if name != "identity"
                        else None
                    )
                    nr = [0]

                    def counted(_):
                        nr[0] += 1

                    residual = r - action(corr) if breakdown else r
                    z, _ = minres(
                        op,
                        residual,
                        M=metric_op,
                        rtol=min(0.1, 0.05 * goal / initial),
                        maxiter=left,
                        callback=counted,
                        check=False,
                    )
                    corr += z
                    count += nr[0]
                    if breakdown:
                        method = "projected_pcg_then_minres"
        if warm and trust is not None:
            trust_scale = min(
                1.0, trust * np.linalg.norm(y0) / max(np.linalg.norm(corr), 1e-300)
            )
        v = y0 + trust_scale * corr
    uncut = y if full_patch else p.space.decode(v)
    radial = tn.overlap(x, uncut).real
    stored = hermitian_round(tn.add(uncut, x, beta=-radial), force_cap)
    # Mandatory audit uses the final, Hermitian, rounded force and uncut RHS.
    if full_patch:
        full = projected = center["audit"](stored, None if working_rhs is rhs else rhs)
        calls_center += 1
    else:
        sr = ambient.raw(stored)
        raw = tn.add(sr, rhs, beta=-1.0)
        ambient.peak = max(ambient.peak, raw.bond_dimension())
        full = tn.norm(raw)
        # Force compression may leave B, hence apply S_X to stored directly.
        projected = float(np.linalg.norm(p.space.encode(sr) - b))
    decode_bond = 0 if full_patch else p.work_bond
    projected_calls = 0 if full_patch else p.matvecs
    primary = ambient_residual if arm == "S-PCG" else projected
    return stored, dict(
        method=method,
        status="resolved" if primary <= goal + 1e-13 * size else "inexact",
        source_norm=float(size),
        projected_source_norm=float(psize),
        ambient_residual=ambient_residual,
        projected_residual=projected,
        full_residual=float(full),
        original_tolerance=float(goal),
        initial_residual=float(initial),
        shift=float(shift),
        source_cut_bound=float(source_cut),
        requested_metric=metric,
        metric=name,
        chart=("split" if split else "saturated") if saturated else "native",
        range_check=range_check,
        iterations=int(count),
        matvecs=int(projected_calls + ambient.calls + calls_center),
        stored_force_bond=stored.bond_dimension(),
        work_bond=max(ambient.vector, decode_bond, stored.bond_dimension()),
        precompression_bond=max(
            ambient.peak, uncut.bond_dimension(), rhs.bond_dimension(), decode_bond
        ),
        raw_product_bond=ambient.product_peak,
        dimension=dimension,
        positive_range=pos,
        shift_lower_bound=float(auto) if not positive else None,
        minimum_pair_sum=smallest_pair,
        range_policy=range_policy,
        shift_assumed_invertible=assumed_shift,
        range_audit=None if audit is None else audit["geometry"],
        shifted_nullity=None if audit is None else audit["nullity"],
        null_source_norm=None if audit is None else audit["removed"],
        range_cutoff=None if audit is None else audit["threshold"],
        range_declaration_overridden=bool(
            audit is not None
            and audited_invertible is False
            and (positive or compatible)
        ),
        warm_used=warm,
        trust_scale=float(trust_scale),
        radial=float(radial),
        compression_calls=ambient.roundings,
        worst_krylov_cut=float(ambient.max_discard),
        curvature_failure=bool(breakdown),
        seconds=perf_counter() - start,
    )
