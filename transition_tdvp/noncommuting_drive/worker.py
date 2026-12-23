"""One physical MPO and one chronological list of physical maps. No scoring."""

import os
import sys
import time
from pathlib import Path

import numpy as np
from ..accumulation_control import lift, siip
from ..accumulation_control.worker import operation, channel
from ..adaptive_local_lift.solver import block, lift_basis
from ..interacting_scaling.policy import stable_svd
from ..multilayer_scaling.config import read, save
from ..multilayer_scaling.worker import bonds, digest, driver, load, record, timed
from .protocol import decode, hash_obj, THREADS


def paired(y, j, U, cut, cap=None):
    """Canonicalize both sides, apply interleaved U x conj(U), split, normalize."""
    d = U.shape[0].bit_length() - 1
    if U.shape != (2**d, 2**d) or not 0 <= j <= len(y) - d:
        raise ValueError("Invalid gate support")
    state = siip.solver.old.tt(y)
    state.move_center(0)
    state.move_center(j)
    z = lift_basis(U, d) @ block(state, j, d)
    r = z.shape[-1]
    before = np.linalg.norm(z)
    dropped = []
    for i in range(j, j + d - 1):
        u, s, v = stable_svd(z.reshape(4 * len(z), -1))
        keep = max(1, int(np.count_nonzero(np.cumsum(s[::-1] ** 2) > cut**2 / (d - 1))))
        if cap is not None:
            keep = min(keep, cap)
        dropped.append(float(s[keep:] @ s[keep:]))
        state.tensors[i] = u[:, :keep].reshape(-1, 4, keep)
        z = s[:keep, None] * v[:keep]
    length = np.linalg.norm(z)
    assert abs(before**2 - length**2 - sum(dropped)) < 1e-8
    # Preserve any incoming normalization drift in the accurate update.
    scale = (1.0 if cap is not None else before) / length
    state.tensors[j + d - 1] = z.reshape(-1, 4, r) * scale
    return state.tensors, dict(
        discard=sum(dropped), tails=dropped, scale=scale, norm=before, cut=cut, cap=cap
    )


def setup(y, method, M, opts):
    if method == "lift":
        a = lift.make(y, M, **opts)
        assert a.balanced and a.grow and not a.feedback and (a.p.cap, a.p.cut) == (32, 3e-5)
        return a, a.y.tensors
    assert method == "siip"
    ctrl = siip.Controller(M, **opts)
    assert (ctrl.predictor, ctrl.stopping, ctrl.budget) == ("overlap", "legacy", "legacy")
    return ctrl, y


def advance(a, y, e, left, cut):
    j = e["j"]
    local = isinstance(a, lift.Lift)
    if e["op"] == "kick":
        U = decode(e["U"])
        if local:
            *_, lost = a.coherent(j, 3, U)
            return a.y.tensors, dict(a.history[-1], discard=lost), "coherent"
        a.rotated()
        z, info = paired(y, j, U, cut)
        return z, info, "paired"
    assert e["op"] == "bath"
    q = e["q"]
    op = operation(j, "xx")
    if local:
        *_, lost = a.channel(j, 3, channel(op, q))
        return a.y.tensors, dict(a.history[-1], discard=lost, work=a.work), "channel"
    end, flip = driver.exposure(q) if q else (0.0, False)
    assert not flip
    path, info = a.expose(y, op, end, seconds=left)
    info["exposures"] = [u for u, _ in path]
    assert info["orbit_allowed"] is False
    if info["status"] != "complete":
        return None, info, info.get("backend", "input")
    assert info["backend"] == ("midpoint" if q else "identity")
    assert len(path) == 1 + int(q > 0) and path[-1][0] == end
    return path[-1][1], info, info["backend"]


def run(spec):
    assert __debug__ and all(os.environ[k] == "1" for k in THREADS)
    method = spec["method"]
    dest = Path(spec["dest"])
    y = load(spec["input"])
    original = digest(y)
    assert original == spec["digest"] and hash_obj(spec["events"]) == spec["schedule_sha256"]
    started = time.time_ns()
    (a, z), cost = timed(lambda: setup(y, method, spec["M"], spec["opts"]))
    assert digest(y) == original
    out = dict(
        method=method,
        input=original,
        schedule_sha256=spec["schedule_sha256"],
        opts=spec["opts"],
        M=spec["M"],
        initial=bonds(y),
        start_ns=started,
        threads={k: os.environ[k] for k in THREADS},
        stop="interrupted",
        calls=[],
    )
    y = z

    def store(i):
        record(y, Path(spec["snapshots"]) / f"{i}.npz")
        save(dest, out)

    out.update(setup=cost, entered=digest(y), converted=bonds(y))
    wall, cpu = cost["wall"], cost["cpu"]
    store(0)
    for e in spec["events"]:
        prev = digest(y)
        assert prev == (out["calls"][-1]["output"] if out["calls"] else out["entered"])
        (z, info, backend), cost = timed(
            lambda: advance(a, y, e, max(0.0, spec["limit"] - wall), spec["cut"])
        )
        wall += cost["wall"]
        cpu += cost["cpu"]
        assert digest(y) == prev
        row = dict(
            **{k: v for k, v in e.items() if k != "U"},
            input=prev,
            backend=backend,
            **cost,
            elapsed=wall,
            cpu_sum=cpu,
            info=info,
        )
        out["calls"].append(row)
        if z is None or wall > spec["limit"] or not all(np.all(np.isfinite(x)) for x in z):
            out["stop"] = (
                info["status"] if z is None else "budget" if wall > spec["limit"] else "nonfinite"
            )
            break
        y = z
        row.update(output=digest(y), bonds=bonds(y))
        store(e["event"])
    else:
        out["stop"] = "complete"
    out.update(elapsed=wall, cpu_sum=cpu, end_ns=time.time_ns())
    save(dest, out)
    print(method, len(out["calls"]), out["stop"], round(wall, 3), flush=True)


if __name__ == "__main__":
    run(read(Path(sys.argv[1])))
