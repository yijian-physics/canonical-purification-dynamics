"""Matrix-product Galerkin root TDVP for S120 in a positive identity neighborhood.

All tensors are in the common eigenbasis of the local jump terms. The state
is the normalized Hermitian operator X, with no propagated density. Finite
channel evaluations start at the incoming root squared. They supply an
initial physical opening and a local numerical defect certificate.
"""

from dataclasses import dataclass
import copy
from math import comb
import numpy as np
from factor_tdvp.tangent_solver import tn
from cp_accuracy_refinement import hermitian_round
from ..root_only_certified.coherent_algebra import multiply, identity
from ..spcg_galerkin_scaling.projected_solver import Problem, _solver


DIFFERENCE = np.array([0.0, 2.0, -2.0, 0.0])
PREVIOUS = np.array([0.0, 2.0, -2.0])
CLASS = np.array([0, 1, 2, 0])


def scaled_length(n):
    return 2.0 ** (0.5 * n)


def apply_diagonal(state, cores):
    out = copy.copy(state)
    out.tensors = []
    for a, w in zip(state.tensors, cores):
        tile = np.einsum("asb,lsr->lasrb", a, w, optimize=True)
        out.tensors.append(
            tile.reshape(a.shape[0] * w.shape[0], 4, a.shape[2] * w.shape[2])
        )
    out.center = state.n - 1
    out.max_bond = out.bond_dimension()
    return out


def channel(state, h):
    """Exact Schur-multiplier MPO of exp(h L), including both boundary channels."""
    if h < 0:
        raise ValueError("forward interval required")
    cores = []
    for j in range(state.n):
        left = 1 if j == 0 else 3
        right = 1 if j == state.n - 1 else 3
        w = np.zeros((left, 4, right))
        for a in range(left):
            cost = (PREVIOUS[a] + DIFFERENCE) ** 2
            if j == state.n - 1:
                cost += DIFFERENCE**2
            w[a, np.arange(4), CLASS if right == 3 else np.zeros(4, int)] = np.exp(
                -0.5 * h * cost
            )
        cores.append(w)
    return apply_diagonal(state, cores)


def generator(state):
    """L(A)_{s,s'} = -(sum d_j^2 + sum d_j d_{j+1}) A_{s,s'}."""
    w = np.zeros((3, 4, 3))
    w[0, :, 0] = w[2, :, 2] = 1.0
    w[0, :, 1] = DIFFERENCE
    w[1, :, 2] = -DIFFERENCE
    w[0, :, 2] = -(DIFFERENCE**2)
    return apply_diagonal(
        state,
        [w[:1] if j == 0 else w for j in range(state.n - 1)]
        + [w[:1, :, 2:] if state.n == 1 else w[:, :, 2:]],
    )


def initial(n):
    x = tn.MPS(n, max_bond=1)
    x.tensors = [(0.5 * np.ones(4)).reshape(1, 4, 1) for _ in range(n)]
    return x


def true_scaled_gap(n, t):
    """Gershgorin lower bound for sqrt(2**n rho) for the physical vacuum run."""
    q = np.exp(-4 * t)
    # Sum nonempty mismatch runs directly to avoid subtracting one.
    remainder = sum(comb(n + 1, 2 * k) * q**k for k in range(1, (n + 1) // 2 + 1))
    return float(np.sqrt(max(0.0, 1.0 - remainder)))


def cut(z, cap):
    return tn.compress(z, cap, tolerance=2e-13)[0]


def _shift_gap(x, work, center, powers):
    """Lower bound on the scaled root using Schatten powers of E=sqrt(d)X-I.

    One rounding remainder per squaring is sufficient: if ||E_k||<=r_k,
    and E_k approximates E^(2^k) to operator tolerance e_k, then
    ||E^(2^(k+1))-E_k^2|| <= e_k(2r_k+e_k). A dropped Frobenius norm
    also bounds operator norm. A nonpositive result is inconclusive.
    """
    scale = scaled_length(x.n)
    e, rounding = tn.compress(
        tn.add(x, identity(x.n), alpha=scale / center, beta=-1.0), work, tolerance=1e-14
    )
    error = rounding["discarded_bound"]
    upper = tn.norm(e) + error
    best = upper
    for k in range(1, powers + 1):
        if best < 0.7:
            break
        raw = multiply(e, e)
        e, rounding = tn.compress(raw, work, tolerance=1e-14)
        error = error * (2 * upper + error) + rounding["discarded_bound"]
        upper = tn.norm(e)
        best = min(best, (upper + error) ** (1 / (2**k)))
        if not np.isfinite(best):
            break
    return center * (1 - best)


def pauli_gap(x, block=2):
    """Lower spectral bound on sqrt(d) X from its Pauli-string coefficients.

    Grouping by the first and last nonidentity block permits exact identity
    prefix and suffix contractions. Absolute values bound the intermediate
    virtual paths. No factor sqrt(d) appears because Pauli strings have unit
    operator norm in this scaling.
    """
    axes = np.array(
        [[1, 0, 0, 1], [0, 1, 1, 0], [0, -1j, 1j, 0], [1, 0, 0, -1]], complex
    ) / np.sqrt(2)
    blocks = []
    for j in range(0, x.n, block):
        a = np.einsum("ps,asb->apb", axes.conj(), x.tensors[j])
        for k in range(j + 1, min(x.n, j + block)):
            b = np.einsum("ps,asb->apb", axes.conj(), x.tensors[k])
            a = np.tensordot(a, b, axes=([-1], [0])).reshape(
                a.shape[0], -1, b.shape[-1]
            )
        blocks.append(a)
    rights = [np.ones(1, dtype=complex)]
    for a in reversed(blocks):
        rights.append(a[:, 0, :] @ rights[-1])
    rights.reverse()
    identity_coef = rights[0][0].real
    active = np.zeros(1)
    left = np.ones(1, dtype=complex)
    nonidentity = 0.0
    for j, a in enumerate(blocks):
        allowed = a[:, 1:, :]
        right = rights[j + 1]
        tail = allowed @ right
        single = np.tensordot(left, tail, axes=(0, 0))
        nonidentity += np.abs(single).sum() + active @ np.abs(tail).sum(axis=1)
        head = np.tensordot(left, allowed, axes=(0, 0))
        active = active @ np.abs(a).sum(axis=1) + np.abs(head).sum(axis=0)
        left = left @ a[:, 0, :]
    return float(identity_coef - nonidentity)


def sign(x, work, powers=3, pauli=True):
    if pauli:
        for b in (2, 3):
            lower = pauli_gap(x, b)
            if lower > 0.05:
                return lower
    bound = _shift_gap(x, work, 1.0, powers)
    if bound > 0:
        return bound
    for c in (1.5, 2.0, 3.0, 4.0, 6.0):
        bound = max(bound, _shift_gap(x, work, c, 4))
        if bound > 0:
            return bound
    return bound


def open_root(n, t, chi, work, degree=12, polynomial="binomial", pauli=True):
    """A single physical opening from the product initial state to t.

    Horner (binomial) or Clenshaw (Chebyshev) evaluation uses TT compression.
    Its actual algebraic error is measured against the same channel opening,
    independent of convergence of the polynomial in scalar arithmetic.
    """
    rho = channel(initial(n), t)
    I = identity(n)
    scale = scaled_length(n)
    if degree < 1 or polynomial not in ("binomial", "chebyshev"):
        raise ValueError(
            "choose a positive polynomial degree and binomial or chebyshev"
        )
    if polynomial == "chebyshev":
        q = np.exp(-4 * t)
        upper = 1 + sum(comb(n + 1, 2 * k) * q**k for k in range(1, (n + 1) // 2 + 1))
        mapped = cut(tn.add(rho, I, alpha=2 * scale**2 / upper, beta=-1.0), work)
        coeffs = np.polynomial.chebyshev.chebinterpolate(
            lambda z: np.sqrt(0.5 * upper * (1 + z)), degree
        )
        later = tn.scale(I, 0.0)
        last = tn.scale(I, coeffs[-1])
        for ck in coeffs[-2:0:-1]:
            cur = cut(
                tn.add(
                    tn.add(multiply(mapped, last), later, alpha=2.0, beta=-1.0),
                    I,
                    beta=ck,
                ),
                work,
            )
            later, last = last, cur
        p = cut(
            tn.add(tn.add(multiply(mapped, last), later, beta=-1.0), I, beta=coeffs[0]),
            work,
        )
        x = hermitian_round(tn.scale(p, 1 / scale), chi, normalize=True)
        return x, dict(
            lower=sign(x, work, pauli=pauli),
            seed_scaled_density=scale * tn.distance(multiply(x, x), rho),
            degree=degree,
            interval_upper=upper,
        )
    e = cut(tn.add(rho, I, alpha=scale**2, beta=-1.0), work)
    coeff = 1.0
    cs = [coeff]
    for j in range(1, degree + 1):
        coeff *= (1.5 - j) / j
        cs.append(coeff)
    p = tn.scale(I, cs[-1])
    for c in cs[-2::-1]:
        p = cut(tn.add(multiply(e, p), I, beta=c), work)
    x = hermitian_round(tn.scale(p, 1 / scale), chi, normalize=True)
    lo = sign(x, work, pauli=pauli)
    defect = scale * tn.distance(multiply(x, x), rho)
    return x, dict(lower=lo, seed_scaled_density=defect, degree=degree)


def velocity(
    x,
    width,
    work,
    rtol,
    exact_source=True,
    stable=True,
    pauli=True,
    *,
    certified_lower=None,
):
    """Solve the scaled two-site Galerkin Sylvester equation by identity CG.

    The identity scale centers K near one and sets an N-independent absolute
    tolerance. No tangent array with global physical indices is constructed.
    """
    scale = scaled_length(x.n)
    lo = sign(x, work, pauli=pauli) if certified_lower is None else certified_lower
    if not lo > 0:
        raise ArithmeticError("stored_sign_unresolved")
    # Form the untruncated source for its exact projection onto the frame.
    source = generator(multiply(x, x))
    if stable:
        b = hermitian_round(source, work)
        # Hermitian real-Pauli rounding is used only to initialize the frame.
        # For the exact-source arm its truncation has no effect on b or K.
        precision = {"discarded_bound": 0.0 if exact_source else tn.distance(b, source)}
    else:
        b, precision = tn.compress(source, work, tolerance=1e-14)
    p = Problem(x, b, "none", 1e-12)
    scalar = 0.5 * scale
    rhs = scalar * (p.space.encode(source) if exact_source else p.b)

    def apply(v):
        return scalar * p.apply(v)

    v, it, code = _solver(apply, rhs, lambda y: y, "pcg", rtol, 1e-13, 48)
    residual = np.linalg.norm(rhs - apply(v)) + (
        0.0 if exact_source else scalar * precision["discarded_bound"]
    )
    if code < 0 or residual > max(2e-12, 2 * rtol * np.linalg.norm(rhs)):
        raise ArithmeticError("galerkin_residual")
    k = p.space.decode(v)
    radial = float(tn.overlap(x, k).real)
    k, rounding = tn.compress(tn.add(k, x, beta=-radial), work, tolerance=2e-13)
    return k, dict(
        iterations=it,
        projected_scaled_residual=residual,
        lower=lo,
        h_forward_bound=width * residual / lo,
        velocity_cut=rounding["discarded_bound"],
        h_retracted_velocity_bound=width
        * (residual / lo + rounding["discarded_bound"]),
        force_norm=tn.norm(k),
        frame=p.space.dimension,
        source_bond=source.bond_dimension(),
        tangent_work=p.work_bond,
    )


@dataclass(frozen=True)
class Run:
    n: int = 6
    start: float = 1.5
    stop: float = 8.0
    chi: int = 6
    work: int = 16
    h: float = 0.1
    rtol: float = 1e-7
    budget: float = 150.0
    degree: int = 10
    integrator: str = "lawson"
    exact_source: bool = True
    stable: bool = True
    polynomial: str = "binomial"
    pauli: bool = True


def drive(c, record, root_yield=None, *, opening_fn=None, step_sign=None):
    """Fixed midpoint with substep rejection and a physical endpoint ledger."""
    from time import perf_counter

    if c.integrator not in ("lawson", "midpoint"):
        raise ValueError("unsupported integrator")
    if not (
        c.n >= 2
        and 0 < c.start <= c.stop
        and c.h > 0
        and c.chi >= 1
        and c.work >= c.chi
    ):
        raise ValueError("invalid continuation configuration")
    begin = perf_counter()
    scale = scaled_length(c.n)
    if opening_fn is None:
        opening_fn = open_root
    x, opening = opening_fn(
        c.n, c.start, c.chi, c.work, c.degree, c.polynomial, c.pauli
    )
    t = c.start
    trace = opening["seed_scaled_density"]
    incoming_lower = opening["lower"]

    def certificate(lo, time, ledger):
        gap = true_scaled_gap(c.n, time) + max(0.0, lo)
        return ledger / gap if gap > 0 else float("inf")

    if opening["lower"] <= 0:
        record(dict(kind="failed", t=0.0, reason="opening_sign", **opening))
        return None
    record(
        dict(
            kind="opening",
            t=t,
            cap=c.chi,
            bond=x.bond_dimension(),
            cp_bound=certificate(opening["lower"], t, trace),
            **opening,
        )
    )
    if root_yield:
        root_yield(t, x)
    stops = sorted(
        set(
            [
                s
                for s in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, c.stop)
                if t < s <= c.stop
            ]
        )
    )
    h = c.h
    attempts = 0
    for target in stops:
        while t < target:
            if perf_counter() - begin > c.budget:
                record(dict(kind="failed", t=t, reason="wall_budget"))
                return x
            width = min(h, target - t)
            if width < 1e-12:
                t = target
                break
            attempts += 1
            try:
                k, a = velocity(
                    x,
                    width * 0.5,
                    c.work,
                    c.rtol,
                    c.exact_source,
                    c.stable,
                    c.pauli,
                    certified_lower=incoming_lower if step_sign is not None else None,
                )
                if c.integrator == "lawson":
                    correction = tn.add(k, generator(x), beta=-1.0)
                    half = channel(tn.add(x, correction, beta=0.5 * width), 0.5 * width)
                else:
                    half = tn.add(x, k, beta=0.5 * width)
                mid = hermitian_round(half, c.chi, normalize=True)
                mid_lower = (
                    step_sign(mid, x, width * 0.5, incoming_lower, c)
                    if step_sign is not None
                    else None
                )
                k, b = velocity(
                    mid,
                    width,
                    c.work,
                    c.rtol,
                    c.exact_source,
                    c.stable,
                    c.pauli,
                    certified_lower=mid_lower,
                )
                if c.integrator == "lawson":
                    correction = channel(
                        tn.add(k, generator(mid), beta=-1.0), 0.5 * width
                    )
                    endpoint = tn.add(channel(x, width), correction, beta=width)
                else:
                    endpoint = tn.add(x, k, beta=width)
                trial = hermitian_round(endpoint, c.chi, normalize=True)
                lo = (
                    sign(trial, c.work, pauli=c.pauli)
                    if step_sign is None
                    else step_sign(trial, x, width, incoming_lower, c)
                )
                if lo <= 0:
                    raise ArithmeticError("endpoint_sign_unresolved")
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as err:
                record(dict(kind="rejected", t=t, width=width, reason=str(err)))
                h = width / 2
                if h < min(0.0005, c.h / 64):
                    record(dict(kind="failed", t=t, reason=str(err)))
                    return x
                continue
            s = perf_counter()
            # Since the channel is unital, Frobenius norm is contractive.
            # Endpoints are compared after the last normalization/truncation.
            inc = scale * tn.distance(
                multiply(trial, trial), channel(multiply(x, x), width)
            )
            trace += inc
            x = trial
            incoming_lower = lo
            t = min(t + width, target)
            record(
                dict(
                    kind="accepted",
                    t=t,
                    h=width,
                    bond=x.bond_dimension(),
                    a=a,
                    b=b,
                    cp_bound=certificate(lo, t, trace),
                    scaled_density_accum=trace,
                    increment=inc,
                    lower=lo,
                    certificate_seconds=perf_counter() - s,
                    elapsed=perf_counter() - begin,
                )
            )
            if root_yield:
                root_yield(t, x)
    record(dict(kind="completed", t=t, attempts=attempts))
    return x
