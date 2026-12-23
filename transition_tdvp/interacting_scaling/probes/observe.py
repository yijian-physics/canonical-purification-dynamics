"""Independent measurement of loss and support constrained error. No numerical decisions."""

from time import perf_counter, process_time
from pathlib import Path
import os, gzip, json, hashlib, threading
import numpy as np
from ...adaptive_local_lift.solver import start
from ...adaptive_local_lift.natural import unfold, loss
from ...adaptive_local_lift.bridges import geometry
from ...adaptive_spatial_siip.crossing import rss
from ...dynamical_markov import lift, bridge, model, reference as ref
from ...dynamical_markov.lift_observe import exact_op
from ...dynamical_markov.lift_prefix import optimum
from ...cmi_loss_complexity import interior
from ...cmi_loss_complexity.joins import run as joins
from ...cmi_loss_complexity.trajectory.campaign import digest
from ...scaling_adaptive_siip.cross import watchdog
from ...cmi_loss_lift.s120 import reduced
from factor_tdvp.tangent_solver import matrix_to_mpo, matrix

HERE = Path(__file__).resolve().parent
VSET = (0.5, 1.4, 0.0)
CLOCKS = model.TIMES
BRIDGE = (0.2, model.TC - 0.01, model.TC, model.TC + 0.01, 1.2)
GUARD = 2e-6
BUDGET = 180
OBS = 420
norm = np.linalg.norm


def initialize():
    assert __debug__ and all(
        os.environ[k] == "1"
        for k in (
            "VECLIB_MAXIMUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
        )
    )
    threading.Thread(target=watchdog, daemon=True).start()


def file(label):
    return HERE / "logs" / (label + ".json.gz")


def save(label, row):
    path = file(label)
    path.parent.mkdir(exist_ok=True)
    row.update(label=label, rss=rss())
    with path.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(
                    row, allow_nan=False, default=interior.serialize, separators=(",", ":")
                ).encode(),
                mtime=0,
            )
        )
    print(label, round(row["rss"], 2), flush=True)


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def window(a, b, x, z, j, d, w, left=None):
    n = len(a).bit_length() - 1
    if left is None:
        left = start(n, j, d, w)
    before, after, l = loss(a, b, n, {j, j + d - 1}, left, w)
    a1, b1 = (unfold(q, n, left, w) for q in (x, z))
    opt = optimum(a1, b1)
    assert l >= -2e-10 and opt <= np.sqrt(max(0.0, -2 * np.expm1(-l / 2))) + 3e-7
    return dict(w=w, left=left, ci=before, co=after, loss=l, opt=opt, excluded=opt > 0.02)


def widths(n):
    return [w for w in (4, 6, 8) if w < n]


def cross(n, v, t):
    tick = perf_counter()
    cpu = process_time()
    a = ref.rho(n, v, t)
    x = ref.root(a)
    spin_cmi = ref.cmi(a)
    rows = []
    for op in lift.reconstruct(n, t):
        b = exact_op(a, op)
        z = ref.root(b)
        if op.kind == "mix":
            rec = [window(a, b, x, z, op.j, op.width, w) for w in widths(n)]
            rows.append(dict(j=op.j, p=op.arg, geom=rec))
        a, x = b, z
    assert norm(a - ref.rho(n, v, t, True)) < 1e-10
    return dict(
        n=n,
        v=v,
        t=t,
        spin_cmi=spin_cmi,
        cmi=ref.cmi(a),
        rows=rows,
        cpu=process_time() - cpu,
        observer=perf_counter() - tick,
    )


def totals(rows):
    losses = [max(r["loss"], 0) for r in rows]
    return dict(
        max=max(losses),
        sum=sum(losses),
        root_sum=sum(np.sqrt(losses)),
        high=sum(x >= 0.1 for x in losses),
        excluded=sum(r["excluded"] for r in rows),
    )


def main():
    initialize()
    for n in [5, 7, 9]:
        for v in VSET:
            label = f"bath-{n}-{v}"
            if file(label).exists():
                continue
            rows = []
            for t in CLOCKS:
                if sum(r["observer"] for r in rows) >= OBS:
                    break
                rows.append(cross(n, v, t))
            by_width = {
                w: totals([q for r in rows for op in r["rows"] for q in op["geom"] if q["w"] == w])
                for w in widths(n)
            }
            save(label, dict(n=n, v=v, rows=rows, widths=by_width))


if __name__ == "__main__":
    main()
