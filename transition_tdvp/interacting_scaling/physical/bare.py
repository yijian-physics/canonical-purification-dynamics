"""One-sided bare trajectory diagnostics on reduced exterior regions."""

from .bound import *
from .measure import HERE, EXPOSURE
import csv, io


def project(r):
    # nearest density matrix, so the error bound can only tighten
    r = (r + r.conj().T) / 2
    p, U = np.linalg.eigh(r)
    s = p[::-1]
    u = (np.cumsum(s) - 1.0) / np.arange(1, len(p) + 1)
    k = np.flatnonzero(s > u)[-1]
    return (U * np.maximum(0, p - u[k])) @ U.conj().T


def continuity(d, err):
    t = min(1 - 1 / d, (err + 2.0e-9) * 0.5)
    return t * np.log(d - 1) - t * np.log(t) - (1 - t) * np.log1p(-t) + 2.0e-12


def gainm(a, op):
    eig = lambda m: np.linalg.eigvalsh(m)

    def ent(m):
        p = eig(m)
        p = p[p > 0]
        return -p @ np.log(p)

    return ent(apply(a, op)) - ent(a)


def measure(q, op):
    l = start(q.n, op.j, 2, 8)
    r = q.window(l, 8)
    shifts = []
    for w in (4, 6, 8):
        o = start(q.n, op.j, 2, w)
        x = project(r if w == 8 else local(r, 8, o - l, w))
        z = gainm(x, Op("mix", op.j - o, 2, op.arg))
        shifts.append((z, 2 * continuity(2**w, q.error)))
    return shifts


def run(n, v, cap):
    wall = time.monotonic()
    cpu = time.process_time()
    rows = []
    q = Train(n, 1e-13, cap, screen=False)
    site = n // 2 - 1
    stop = "prefix"
    for t, h, c in grid(TIMES, 0.025):
        for op in schedule(n, v, h, False):
            if op.kind == "mix" and op.j == site:
                rows.append((t, "step", site, op.arg, q.error, measure(q, op)))
            q.step(op)
        if c:
            op = Op("mix", site, 2, -0.5 * np.expm1(-2 * EXPOSURE))
            rows.append((t, "finite", site, op.arg, q.error, measure(q, op)))
        if time.monotonic() - wall > 90:
            stop = "pilot_time"
            break
        if q.error > 0.005:
            stop = "tail"
            break
        if t >= 0.5:
            break
    report = dict(
        n=n,
        v=v,
        rank=cap,
        status=stop,
        rows=rows,
        wall=time.monotonic() - wall,
        cpu=time.process_time() - cpu,
        rss=rss(),
    )
    return report


def summarize(data, write):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        "n V cap stop wall_s rss_mib kind width count last peak_gap max_uncertainty lower_peak".split()
    )
    for p in data:
        assert p["rss"] < 2048 and p["wall"] < 420 and p["rows"]
        n, v = p["n"], p["v"]
        for kind in ("step", "finite"):
            rows = [r for r in p["rows"] if r[1] == kind]
            expected = [
                (t, -0.5 * np.expm1(-0.3 * h if kind == "step" else -2 * EXPOSURE))
                for t, h, c in grid(TIMES, 0.025)
                if (kind == "step" or c) and t <= rows[-1][0]
            ]
            assert len(expected) == len(rows)
            for pos, (t, prob) in enumerate(expected):
                r = rows[pos]
                assert r[0] == t and r[2] == n // 2 - 1 and abs(r[3] - prob) < 1e-14 and r[4] >= 0
                for j, width in enumerate((4, 6, 8)):
                    assert abs(r[5][j][1] - 2 * continuity(2**width, r[4])) < 1e-10
            for i, w in enumerate((4, 6)):
                gaps = [r[5][2][0] - r[5][i][0] for r in rows]
                # Increase the numerical allowance above the nominal logged value
                # in proportion to the initial Pauli norm of the pure state.
                guard = 2.0e-9 * (2 ** (n / 2) - 1)
                errs = [
                    2 * (continuity(256, r[4] + guard) + continuity(2**w, r[4] + guard))
                    for r in rows
                ]
                lo = max([0.0] + [g - e for g, e in zip(gaps, errs)])
                writer.writerow(
                    [
                        n,
                        v,
                        p["rank"],
                        p["status"],
                        p["wall"],
                        p["rss"],
                        kind,
                        w,
                        len(rows),
                        rows[-1][0],
                        max(gaps),
                        max(errs),
                        lo,
                    ]
                )
    dest = HERE / "bare.csv"
    if write:
        dest.write_text(out.getvalue())
    else:
        assert dest.read_text() == out.getvalue()


if __name__ == "__main__":
    folder = HERE / "bare_bounds"
    dest = folder
    if "--run" in sys.argv:
        folder.mkdir(exist_ok=True)
        for n, cap in [(13, 112), (17, 112), (25, 80), (33, 64), (65, 40)]:
            for v in [0.5, 1.4, 0.0]:
                f = folder / f"bare-{n}-{v:g}.json"
                if f.exists():
                    continue
                r = run(n, v, cap)
                with f.open("x") as stream:
                    json.dump(r, stream, allow_nan=False)
                print(n, v, r["wall"], r["status"], r["rows"][-1][:5], flush=True)
    files = sorted(folder.glob("*.json"))
    assert len(files) == 15
    summarize([json.loads(f.read_text()) for f in files], "--run" in sys.argv)
