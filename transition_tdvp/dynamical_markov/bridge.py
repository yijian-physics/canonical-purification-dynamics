"""Independent bridge experiments. All targets and parities stay in observers."""

from functools import lru_cache
import csv
from time import perf_counter
from pathlib import Path
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..local_lift_comparison import core
from ..cmi_loss_lift.s120 import reduced
from .reference import rho, root, entropy, dimer_data
from .model import X, spin, TC, TIMES
from .study import save, DATA, CACHE
from .evolution import joined

S = 0.125
A = -0.5 * np.expm1(-2 * S)
ENT = -A * np.log(A) - (1 - A) * np.log1p(-A)
WEIGHTS = np.sqrt([1 - A, A])
LIFT = Path(__file__).with_name("lift_data")


def pair(r, n, k):
    return [reduced(r, n, range(n - k, n)), reduced(r, n, range(k))]


def channel(r, k):
    ix = np.arange(len(r)) ^ (3 << (k - 1))
    return (1 - A) * r + A * r[np.ix_(ix, ix)]


def losses(r, n, k):
    left, right = pair(r, n, k)
    incoming = np.kron(left, right)
    outgoing = channel(incoming, k)
    b = list(range(k - 1)) + list(range(k + 1, 2 * k))
    be = sum(entropy(a) for a in pair(r, n, n - 1))
    # BE here excludes the two joining sites. Each chain state is identical.
    assert (
        abs(be - entropy(reduced(r, n, range(n - 1))) - entropy(reduced(r, n, range(1, n))))
        < 1.0e-10
    )
    # Nonzero global eigenvalues of output = union of scaled input spectra.
    eig = np.linalg.eigvalsh(r)
    eig = eig[eig > 0]
    probs = np.kron([1 - A, A], np.kron(eig, eig))
    ci = entropy(incoming) + be - entropy(reduced(incoming, 2 * k, b)) - 2 * entropy(r)
    co = entropy(outgoing) + be - entropy(reduced(outgoing, 2 * k, b)) + probs @ np.log(probs)
    loss = ENT - entropy(outgoing) + entropy(incoming)
    assert abs(loss - ci + co) < 2.0e-10
    return ci, co, loss


def unfold(y, n, k):
    z = tn.to_interleaved(y, n)
    return z.reshape(-1, 4**k).T, z.reshape(4**k, -1)


def flip(k):
    return np.arange(4**k) ^ 3, np.arange(4**k) ^ (3 << (2 * k - 2))


def optimum(y, n, k, check=False):
    """Nuclear norm in orthonormal bases of the two row spaces."""
    a, b = unfold(y, n, k)
    l, r = flip(k)
    c, s = WEIGHTS
    parts = []
    for x in (a, b):
        u, d, _ = np.linalg.svd(x, full_matrices=False)
        good = d > 1.0e-12
        z = u[:, good] * d[good]
        parts.append(z)
    e = len(b)
    # Gram square root of A^* A and B^* B in their compressed bases.
    u, v = parts
    if u.shape[1] * v.shape[1] > 1100:
        # If D commutes with the active doubled marginal, its product
        # with the strictly positive (cI+sD) is positive.
        R = a @ a.conj().T
        T = b @ b.conj().T
        defect = np.linalg.norm(R - R[np.ix_(l, l)]) + np.linalg.norm(T - T[np.ix_(r, r)])
        if defect > 1.0e-10:
            raise ValueError("increase SVD budget")
        fid = c + s * np.vdot(a, a[l]).real * np.vdot(b, b[r]).real
    else:
        # QR the final unfolding by factoring the Gram via its Cholesky.
        # The singular values of Yf Yi* equal those of sqrt(Gf) sqrt(Gi).
        p, q = u.conj().T @ u, v.conj().T @ v
        sig = np.sqrt(np.maximum(0, np.kron(p.diagonal().real, q.diagonal().real)))
        gf = np.diag(sig**2) + 2 * c * s * np.kron(u.conj().T @ u[l], v.conj().T @ v[r])
        # Use column-normalized directions before Cholesky to avoid tiny pivots.
        gram = gf / sig[:, None] / sig[None, :]
        fid = np.linalg.svd(np.linalg.cholesky(gram).conj().T * (sig**2), compute_uv=False).sum()
    if check:
        m = np.kron(a @ a.conj().T, b @ b.conj().T)
        j = (l[:, None] * e + r).ravel()
        actual = np.linalg.svd(c * m + s * m[j], compute_uv=False).sum()
        assert abs(fid - actual) < 1.0e-10
    return np.sqrt(max(0.0, 2 - 2 * fid))


def distance(y, x):
    return np.sqrt(max(0.0, 2 - 2 * np.vdot(y, x).real ** 2))


def fitted(y, target, n, k, halo):
    start = perf_counter()
    size = k + halo
    local = np.kron(*pair(y @ y.conj().T, n, size))
    gate = core.fit(local, channel(local, size), halo, 2 * k)
    fit_s = perf_counter() - start
    # Apply in orthonormal exterior frames of the incoming halves. The two
    # half SVDs are input-only. Both target terms are contracted afterwards.
    pieces = []
    for a in unfold(y, n, k):
        u, d, vh = np.linalg.svd(a, full_matrices=False)
        keep = d > 1.0e-13
        pieces.append((u[:, keep] * d[keep], vh[keep]))
    (p, v), (q, w) = pieces
    z = gate.act(np.kron(p, q)[None])[0]
    apply_s = perf_counter() - start - fit_s
    a, b = unfold(target, n, k)
    l, r = flip(k)
    x, t = a @ v.conj().T, b @ w.conj().T
    desired = WEIGHTS[0] * np.kron(x, t) + WEIGHTS[1] * np.kron(x[l], t[r])
    err = np.sqrt(max(0.0, 1 + np.linalg.norm(z) ** 2 - 2 * np.vdot(desired, z).real))
    rot = gate.rotation
    return dict(
        error=err,
        fit_s=fit_s,
        apply_s=apply_s,
        frame=p.shape[1] * q.shape[1],
        unitary=np.linalg.norm(rot.conj().T @ rot - np.eye(len(rot))),
        norm_drift=abs(np.linalg.norm(z) - 1),
        gate_rank=len(rot),
    )


def gatecheck(y):
    n = len(y).bit_length() - 1
    j = np.arange(2**n) ^ 1
    assert abs(np.vdot(y, y[np.ix_(j, j)])) < 1.0e-10


def siip(y, target, n, h):
    tick = perf_counter()
    left, right = spin(n, {n - 1: X}), spin(n, {0: X})
    prep = perf_counter() - tick
    series, words, w = joined(y, y, left, right, h)
    work = w["seconds"] + w["setup"] + w["opening"] + prep
    # Independent signed Gram comparison to the two orthogonal output terms.
    exact = [[target, target], [left @ target @ left.T, right @ target @ right.T]]
    overlap = lambda a, b: np.prod([np.vdot(r, s) for r, s in zip(a, b)]).real
    gram = np.array([[overlap(a, b) for b in words] for a in words])
    cross = np.array([[overlap(a, b) for b in words] for a in exact])
    rows = [dict(u=0.0, error=distance(target, y), drift=abs(np.linalg.norm(y) ** 2 - 1))]
    for u, z in series:
        p = -0.5 * np.expm1(-2 * u)
        f = np.sqrt([1 - p, p]) @ cross @ z
        rows.append(
            dict(
                u=u,
                error=np.sqrt(max(0.0, 1 + z @ gram @ z - 2 * f)),
                drift=abs(np.sqrt(z @ gram @ z) - 1),
            )
        )
    return dict(
        **w,
        prep=prep,
        add_s=work,
        coeff_min=min(z.min() for _, z in series),
        peak=max(r["error"] for r in rows),
        final=rows[-1]["error"],
    ), rows


@lru_cache(None)
def costs():
    prices = {}
    for name in ("primary", "refine"):
        for row in csv.DictReader((LIFT / (name + "_endpoints.csv")).open()):
            n, w = int(row["n"]), int(row["w"])
            if row["trial"] != "0" or row["anchor"] != "1" or float(row["dt"]) != 0.05:
                continue
            if (n == w == 7) != (name == "refine") or (w == 7 and int(row["cap"]) != 64):
                continue
            prices[n, float(row["V"]), row["phase"], round(float(row["t"]), 9), w] = float(
                row["standalone_s"]
            )
    for row in csv.DictReader(
        (Path(__file__).with_name("siip_data") / "paired_endpoints.csv").open()
    ):
        if row["trial"] == "2" and row["anchor"] == "True" and float(row["t"]) > 0:
            if row["phase"] == "A":
                prices[int(row["n"]), float(row["V"]), "A", round(float(row["t"]), 9), 0] = float(
                    row["standalone"]
                )
    for row in csv.DictReader((Path(__file__).with_name("siip_data") / "paired.csv").open()):
        if row["trial"] == "2" and row["phase"] == "B":
            prices[int(row["n"]), float(row["V"]), "B", round(float(row["t"]), 9), 0] = float(
                row["standalone"]
            )
    for row in csv.DictReader((Path(__file__).with_name("siip_data") / "late_prepare.csv").open()):
        if float(row["t"]) in (4.0, 8.0):
            prices[int(row["n"]), float(row["V"]), "A", float(row["t"]), int(row["w"])] = float(
                row["standalone_s"]
            )
    return prices


def load(n, V, phase, t, w):
    if t == 0:
        y = np.zeros((2**n,) * 2, complex)
        y[0, 0] = 1.0
        return y, 0.0
    if t > 1.2:
        return np.load(DATA / "late" / f"{n}_{V:.1f}_A_{t:.9f}_{w}.npy"), 2 * costs()[
            n, V, phase, t, w
        ]
    path = DATA / "guarded" if not w else CACHE / ("lift_dm_full" if n == w == 7 else "lift_dm")
    file = f"{n}_{V:.1f}_{phase}_{t:.9f}" + (f"_{w}" if w else "")
    return np.load(path / (file + ".npy")), 2 * costs()[n, V, phase, round(t, 9), w]


def run():
    cases, results, steps, failures = [], [], [], []
    for n in (5, 7):
        for V in (0.0, 0.5):
            for phase in ("B", "A"):
                for t in (
                    [0.0] + TIMES
                    if phase == "B"
                    else [0.0, 0.001, 0.01, 0.2, TC, 1.0, 1.2, 4.0, 8.0]
                ):
                    tag = dict(n=n, V=V, phase=phase, t=t)
                    a = rho(n, V, t, phase == "B")
                    target = root(a)
                    gatecheck(target)
                    key = phase == "B" and t in (0.001, TC)
                    q = dimer_data(t, phase == "B")[0] if V == 0 and t else 0.0
                    for k in (
                        [2, 3, 4]
                        if n == 5 and t in (0.001, 0.2, TC, 1.2, 8.0)
                        else [2, 3]
                        if n == 7 and phase == "B" and t == TC
                        else [2]
                    ):
                        start = perf_counter()
                        ci, co, loss = losses(a, n, k)
                        d = optimum(target, n, k, check=k == 2 and key)
                        bound = np.sqrt(A * (1 - A)) * q ** (n - 1)
                        assert d + 2.0e-7 >= bound and d * d <= loss + 2.0e-7
                        cases.append(
                            dict(
                                **tag,
                                width=2 * k,
                                ci=ci,
                                co=co,
                                loss=loss,
                                optimum=d,
                                lower=bound if V == 0 else "",
                                observer_s=perf_counter() - start,
                            )
                        )
                        for mode in (
                            ["isolated", "local", "full"]
                            if k == 2 or (k == 3 and n == 5 and key)
                            else ["isolated"]
                        ):
                            if mode == "isolated":
                                y, prep = target, 0.0
                            else:
                                y, prep = load(n, V, phase, t, 4 if mode == "local" else n)
                            for halo in [0, 1] if k == 2 or (k == 3 and n == 5 and key) else [0]:
                                for trial in range(3 if key and halo == 1 else 1):
                                    out = fitted(y, target, n, k, halo)
                                    results.append(
                                        dict(
                                            **tag,
                                            mode=mode,
                                            method="lift",
                                            width=2 * k,
                                            halo=halo,
                                            trial=trial,
                                            loss=loss,
                                            gap=out["error"] - d,
                                            prep_s=prep,
                                            total_s=out["fit_s"] + out["apply_s"] + prep,
                                            **out,
                                        )
                                    )
                        if k != 2:
                            continue
                        for mode in ["isolated", "own"]:
                            y, prep = (
                                (target, 0.0) if mode == "isolated" else load(n, V, phase, t, 0)
                            )
                            for h in [0.001, 0.0005, 0.002, 0.0] if key else [0.001]:
                                for trial in range(3 if key and h == 0.001 else 1):
                                    record = dict(
                                        **tag,
                                        method="siip",
                                        mode=mode,
                                        width=4,
                                        h=h,
                                        trial=trial,
                                        loss=loss,
                                    )
                                    try:
                                        info, path = siip(y, target, n, h)
                                    except (
                                        ArithmeticError,
                                        ValueError,
                                        np.linalg.LinAlgError,
                                    ) as exc:
                                        if h:
                                            raise
                                        failures.append(dict(**record, reason=str(exc)))
                                        continue
                                    results.append(
                                        dict(
                                            **record,
                                            prep_s=prep,
                                            total_s=info["add_s"] + prep,
                                            **info,
                                        )
                                    )
                                    steps.extend(dict(**record, **p) for p in path)
                print(n, V, phase, len(results), flush=True)
                for name, rows in [
                    ("windows", cases),
                    ("probes", results),
                    ("exposures", steps),
                    ("failed", failures),
                ]:
                    if rows:
                        save(name, rows, Path(__file__).with_name("bridge_data"))


if __name__ == "__main__":
    run()
