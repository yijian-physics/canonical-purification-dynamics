from .solver import Context, local, now, norm
from ..cmi_loss_complexity.trajectory.campaign import ref, exact_op, lift, matrix
from ..scaling_adaptive_siip.cross import watchdog
import sys
import threading


def spin(mode, n=5, v=64.0, t=0.2, dt=0.0025):
    y = Context(n, mode=mode) if mode != "v2" else local.Adaptive(n)
    a = x = ref.rho(n, v, 0.0)
    peak = cost = 0
    for k, h, _ in lift.grid([t], dt):
        for op in lift.strang(n, v, h):
            tic = now()
            l, w, g, cut = y.step(op)
            cost += now() - tic
            a = exact_op(a, op)
            x = ref.root(a) if op.kind == "mix" else exact_op(x, op)
            error = norm(matrix(y.y.tensors) - x)
            peak = max(peak, error)
    print(
        mode,
        "final,peak,continuous,cost,ncorr",
        error,
        peak,
        norm(matrix(y.y.tensors) - ref.root(ref.rho(n, v, t))),
        cost,
        sum("feedback" in r for r in y.history),
    )


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    if sys.argv[1:] == ["--revision"]:
        from .feedback import Revised
        from .drift import CASES

        Context = Revised
        for current, gain in [(1.0, 1.0), (0.5, 1.5), (0.0, 1.7), (1.0, 1.6), (1.0, 2.0)]:
            print(current, gain)
            Revised.gain = gain
            Revised.current = current
            for i in (0, 1, 2, 5, 6):
                spin("combined", *CASES[i])
    else:
        for m in ["v2", "fit", "combined", "correction"]:
            spin(m)
