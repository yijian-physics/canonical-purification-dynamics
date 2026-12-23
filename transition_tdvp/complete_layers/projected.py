"""Spatial projected midpoint update with a local involution basis adapter."""

from time import perf_counter, process_time
import numpy as np

from ..study_b_prepared_siip.solver import Policy, expose


def rotation(F):
    """Return R with R (X x I) R† = F for a balanced Hermitian involution."""
    F = np.asarray(F)
    x = np.kron(np.array([[0.0, 1.0], [1.0, 0.0]]), np.eye(2))
    if (
        F.shape != (4, 4)
        or not np.isfinite(F).all()
        or np.linalg.norm(F - F.conj().T) > 1e-11
        or np.linalg.norm(F @ F - np.eye(4)) > 1e-11
        or abs(np.trace(F)) > 1e-11
    ):
        raise ValueError("need a balanced two-site Hermitian involution")
    # Polar intertwiner. At antipodal subspaces align the eigenspaces instead.
    u, s, vh = np.linalg.svd(np.eye(4) + F @ x)
    R = u @ vh
    if s[-1] < 1e-7 or np.linalg.norm(R @ x @ R.conj().T - F) > 1e-12:
        R = np.linalg.eigh(F)[1] @ np.linalg.eigh(x)[1].T
    if np.linalg.norm(R @ x @ R.conj().T - F) > 1e-11:
        raise ArithmeticError("intertwiner residual")
    return R


def paired(U):
    """Doubled conjugation on local symbols (physical, reference) in site order."""
    return np.kron(U, U.conj()).reshape((2,) * 8).transpose(0, 2, 1, 3, 4, 6, 5, 7).reshape(16, 16)


def update(y, sites, F, p, seconds=900.0, scale=1.0):
    """Take one physical channel, conjugating into the one-site basis when needed."""
    from .spatial import apply_gate

    t0 = perf_counter()
    sites = tuple(sites)
    if len(sites) not in (1, 2) or len(set(sites)) != len(sites) or not 0 < p < 0.5:
        raise ValueError("invalid support or probability")
    if min(sites) < 0 or max(sites) >= len(y):
        raise ValueError("site out of range")
    costs = []

    def apply(a, gate):
        t = perf_counter()
        cpu = process_time()
        z, m = apply_gate(a, sites, gate, 1e-6 * scale)
        costs.append(dict(m, wall=perf_counter() - t, cpu=process_time() - cpu))
        return z

    if len(sites) == 2:
        G = paired(rotation(F))
        a = apply(y, G.conj().T)
        op = np.array([[0.0, 1.0], [1.0, 0.0]])
    else:
        a = y
        op = np.asarray(F)
    exposure = -0.5 * np.log1p(-2 * p)
    remaining = None if seconds is None else max(0.0, seconds - (perf_counter() - t0))
    path, log = expose(
        a, {sites[0]: op}, exposure, policy=Policy(orbit=False, scale=scale), seconds=remaining
    )
    if log["status"] == "complete":
        if len(path) != 2 or path[-1][0] != exposure:
            raise ArithmeticError("incorrect finite endpoint")
        z = path[-1][1]
        if len(sites) == 2:
            z = apply(z, G)
    else:
        z = None
    attempts = [*log["attempts"], log]
    pre = log["pre_cuts"]
    comp = max(s["compression"] for s in attempts)
    pre_tail = max(sum(a["tails"]) for a in pre)
    prior = max(a["shift"] for a in pre)
    rotate_discard = sum(a["discard"] for a in costs)
    detail = [d for s in attempts for d in s["details"]]
    return z, dict(
        status=log["status"],
        iterations=sum(s["iterations"] for s in attempts),
        matvecs=sum(s["matvecs"] for s in attempts),
        solves=sum(s["solves"] for s in attempts),
        max_res=max(s["max_res"] for s in attempts),
        peak=max(
            [t.shape[-1] for t in y]
            + [s["work_rank"] for s in attempts]
            + [m["peak"] for m in costs]
        ),
        max_dim=max(s["max_dim"] for s in attempts),
        peak_rank=max(s["max_rank"] for s in attempts),
        retries=len(attempts) - 1,
        rank_retries=sum(s["rank_retries"] for s in attempts),
        active_cap=log["chosen_cap"],
        pre_tail=pre_tail,
        pre_shift=prior,
        compression=comp,
        rotate_discard=rotate_discard,
        movement=max([prior, comp] + [m["movement"] for m in costs]),
        discard=max(pre_tail, comp**2 * (1 - comp**2 / 4), rotate_discard),
        update_cut=max([d.get("update_cut", 0.0) for d in detail] or [0.0]),
        force_cut=max(s["force_cut"] for s in attempts),
        normal=max((m["normal"] for m in costs), key=abs, default=0.0),
        kernels=sorted({d["method"] for d in detail}),
        local_checks=log["local_checks"],
        rotation_cpu=sum(m["cpu"] for m in costs),
        rotation_wall=sum(m["wall"] for m in costs),
        **{
            k: sum(m[k] for m in costs)
            for k in ("routing_cpu", "routing_wall", "swaps", "swap_discard")
        },
    )
