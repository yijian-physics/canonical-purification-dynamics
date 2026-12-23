import numpy as np
from ..cmi_loss_complexity.interior import (
    Q,
    solver,
    core,
    local,
    ref,
    flip,
    unfold,
    matrix,
    matrix_to_mpo,
    run_gate,
    optimum,
    watchdog,
)
import threading
from .predict import rows, transport
from ..dynamical_markov.lift import strang


def try_fit(y, j, d, q, n, ext):
    w = 4
    a = solver.start(n, j, d, w)
    y.move_center(j)
    k = min(n - 1, w + ext)
    l = solver.start(n, j, d, k)
    F = flipmat(k, j - l, d)
    x = solver.block(y, l, k)
    t = transport(x, k, [np.sqrt(1 - q) * np.eye(len(F)), np.sqrt(q) * F])
    X, Z = [rows(b, a - l, w) for b in (x, t)]
    g = core.fit_unfolded(X, Z)
    return g, a, X, Z


def flipmat(k, b, d):
    return np.eye(2**k)[np.arange(2**k) ^ ((1 << (k - b - 1)) | (1 << (k - b - d)))]


def isolated():
    for n, v, s, p in [
        (7, 0, 0.2, 0.5),
        (7, 0.25, 0.2, 0.5),
        (5, 0.25, 0.2, 0.5),
        (5, 64, 0.2, 0),
        (5, 0, 0.2, 0),
        (5, 0.5, 0.2, 0.3),
        (7, 64, 1 / 64, 0.5),
        (7, 1.4, 0.85, 0),
        (7, 0.5, 1, 0.3),
    ]:
        a = ref.bath_layer(ref.rho(n, v, s), p)
        x = ref.root(a)
        y = matrix_to_mpo(x, n)
        j = n // 2 - 1
        z = ref.root(a + Q * (flip(a, j, 2) - a))
        orig = run_gate(y.tensors, j)[0]
        print(n, v, s, p, "v2", np.linalg.norm(matrix(orig) - z))
        for ext in range(min(n - 4, 3)):
            g, b, X, Z = try_fit(y, j, 2, Q, n, ext)
            xp, zp = unfold(x, n, b, 4), unfold(z, n, b, 4)
            print(
                "halo",
                ext,
                "opt %.5g error %.5g residual %.5g norm %.5g"
                % (
                    optimum(xp, zp),
                    np.linalg.norm(g.act(xp[None])[0] - zp),
                    g.residual,
                    np.linalg.norm(Z),
                ),
            )


def trial():
    y = local.Adaptive(5)
    for i in range(80):
        for op in strang(5, 64, 0.0025):
            if op.kind != "mix":
                y.step(op)
                continue
            g, l, X, Z = try_fit(y.y, op.j, op.width, op.arg, 5, 0)
            y._apply(l, 4, g, {})
        if i % 10 == 9:
            print(i, np.linalg.norm(matrix(y.y) - ref.root(ref.rho(5, 64, 0.0025 * (i + 1)))))


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    isolated()
    trial()
