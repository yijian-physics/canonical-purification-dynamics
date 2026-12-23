"""Independent offline grades. Open a closed trace, verify every state before measuring it."""

import sys
import numpy as np
from .common import DATA, read, save, load, file, sha, matrix, parse
from .run import PLAN, scratch, ident, path, grade


def dense_observables(y):
    n = len(y).bit_length() - 1
    prob = np.einsum("ij,ij->i", y, y.conj()).real
    signs = 1.0 - 2 * ((np.arange(len(y))[:, None] >> np.arange(n - 1, -1, -1)) % 2)
    return float(prob @ np.prod(signs, axis=1)), (prob @ signs).tolist(), float(np.sum(prob) - 1)


def transfer(a, g, b, weight=None):
    legs = g.transpose(1, 0, 2)
    br = b.transpose(1, 0, 2)
    return sum(
        (1 if weight is None else weight[k]) * (v.conj().T @ a @ w)
        for k, (v, w) in enumerate(zip(legs, br))
    )


def dot(y, z):
    e = np.ones((1, 1))
    for u, v in zip(y, z):
        e = transfer(e, u, v)
    return float(e.item().real)


def obs(y):
    right = [np.ones((1, 1))]
    for a in reversed(y):
        t = a.transpose(2, 1, 0)
        right.append(transfer(right[-1], t, t))
    left = h = np.ones((1, 1))
    sign = [1, 1, -1, -1]
    z = []
    for j, a in enumerate(y):
        u = transfer(left, a, a, sign)
        z.append(float(np.sum(u * right[-2 - j]).real))
        left = transfer(left, a, a)
        h = transfer(h, a, a, sign)
    return float(h.item().real), z, float(left.item().real - 1)


def distance(y, z):
    # QR norm of a direct-sum difference avoids cancellation at tiny errors.
    s = np.ones((1, 1))
    for j, (a, b) in enumerate(zip(y, z)):
        if j == 0:
            m = np.concatenate((a, -b), axis=2)
        elif j == len(y) - 1:
            m = np.concatenate((a, b), axis=0)
        else:
            m = np.zeros((len(a) + len(b), 4, a.shape[2] + b.shape[2]), dtype=np.result_type(a, b))
            m[: len(a), :, : a.shape[2]] = a
            m[len(a) :, :, a.shape[2] :] = b
        s = np.linalg.qr((s @ m.reshape(len(m), -1)).reshape(-1, m.shape[-1]), mode="r")
    return float(np.linalg.norm(s))


def applied(x, n, l, w, q, u):
    order = [(l + j) % n for j in range(n)]
    axes = [k for i in order for k in (i, i + n)]
    y = x.reshape((2,) * (2 * n)).transpose(axes).reshape(4**w, -1)
    z = y + q @ (u @ (q.conj().T @ y))
    return z.reshape((2,) * (2 * n)).transpose(np.argsort(axes)).reshape(x.shape)


def score(t):
    c, k, r = ident(t)
    model, n, _, _ = parse(c)
    dense = n <= 12
    if dense:
        from .ref import target
    else:
        from .large import target
    rec = read(path(t))
    plan = read(PLAN)
    assert rec["plan"] == sha(PLAN) and rec["source"] == sha(file(c))
    rf = DATA / ("refs" if dense else "large") / (c + ".json.gz")
    ref = read(rf)
    if dense and len(ref["rows"]) < len(rec["calls"]):
        print(t, "waiting for reference", flush=True)
        return
    if dense and ref["status"] != "complete":
        return
    rows = []
    prev = None
    for call in [None] + rec["calls"]:
        i = call["m"] if call else -1
        src = file(c) if i < 0 else scratch(t) / f"{i}.npz"
        if i >= 0:
            assert sha(src) == call["state"]
        tensors = load(src)
        y = tensors[:n]
        j = max(0, i)
        b = ref["rows"][j] if j < len(ref["rows"]) else None
        out = dict(m=i)
        if dense:
            yz = matrix(y)
            expected = target(c, j)
            raw = float(np.linalg.norm(yz - expected))
            P, Z, dn = dense_observables(yz)
            if i > 0 and k != "S" and n <= 10:
                # Exact replay of this timed polar, applied to the full incoming coordinates
                # before any routing or compression. Grading is never fed to either solver.
                pre = applied(prev, n, call["left"], call["width"], *tensors[n:])
                out.update(
                    pre=float(np.linalg.norm(pre - expected)),
                    compression=float(np.linalg.norm(yz - pre)),
                    gate_drift=float(abs(np.linalg.norm(pre) - np.linalg.norm(prev))),
                )
            if n <= 10:
                prev = yz
            del expected, yz
        else:
            P, Z, dn = obs(y)
            if b:
                raw = distance(y, target(c, j))
        out.update(parity=P, z0=Z[0], norm2_delta=dn)
        if b:
            radius = float(b["radius"])
            upper = raw + radius + plan["guard"]
            lower = max(0.0, raw - radius - plan["guard"])
            label = "pass" if upper < 0.01 else "miss" if lower >= 0.01 else "uncertain"
            out.update(
                raw=raw,
                upper=upper,
                lower=lower,
                radius=radius,
                point=label,
                parity_error=abs(P - b["parity"]),
                z0_error=abs(Z[0] - b["z"][0]),
                z_error=float(np.linalg.norm(np.subtract(Z, b["z"]))),
            )
        else:
            out["point"] = "ungraded"
        rows.append(out)
    save(grade(t), dict(tag=t, trace=sha(path(t)), reference=sha(rf), states=rows))
    print(
        t,
        rec["status"],
        len(rows) - 2,
        "graded",
        sum(a["point"] != "ungraded" for a in rows) - 2,
        max(a.get("upper", 0.0) for a in rows),
        next((a["m"] for a in rows if a["point"] == "miss"), "-"),
        flush=True,
    )


if __name__ == "__main__":
    score(sys.argv[1])
