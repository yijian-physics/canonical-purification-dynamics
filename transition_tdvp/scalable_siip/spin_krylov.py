"""Right-preconditioned Arnoldi with an unweighted Galerkin residual and damping."""

import numpy as np
from scipy.linalg import lstsq


def regularized_arnoldi(
    apply, pre, b, initial, damping, iterations, rtol, adaptive=True
):
    """One previously uncomputed Sylvester action per added Galerkin direction.

    For trial v = initial + Z y, minimize ||K v-b||² + damping² ||v||²
    over the generated subspace. The metric only proposes directions.
    """
    if not np.any(b):
        return np.zeros_like(b), 0
    r = b - apply(initial) if np.any(initial) else b
    beta = np.linalg.norm(r)
    if beta == 0:
        # An exact unregularized solution can carry arbitrary null directions.
        initial = np.zeros_like(b)
        r = b
        beta = np.linalg.norm(b)
    size = len(b)
    count = min(iterations, size)
    basis = np.zeros((size, count + 1), order="F")
    directions = np.zeros((size, count), order="F")
    hess = np.zeros((count + 1, count))
    basis[:, 0] = r / beta
    v = initial.copy()
    completed = 0
    rotations = []
    undamped = beta
    threshold = rtol * max(np.linalg.norm(b), 1e-14)
    for j in range(count):
        z = pre(basis[:, j])
        zn = np.linalg.norm(z)
        if not zn > 0 or not np.isfinite(zn):
            break
        # Re-scaling each direction leaves the reachable update subspace unchanged.
        directions[:, j] = z / zn
        image = apply(directions[:, j])
        image_scale = np.linalg.norm(image)
        active = basis[:, : j + 1]
        # Two passes retain the basis near singular Sylvester directions.
        for _ in range(2):
            c = active.T @ image
            hess[: j + 1, j] += c
            image -= active @ c
        tail = np.linalg.norm(image)
        hess[j + 1, j] = tail
        k = j + 1
        breakdown = tail <= 1e-13 * image_scale
        col = hess[: k + 1, j].copy()
        for i, (c, s) in enumerate(rotations):
            col[i], col[i + 1] = (
                c * col[i] + s * col[i + 1],
                -s * col[i] + c * col[i + 1],
            )
        length = np.hypot(col[j], col[j + 1])
        c, s = (col[j] / length, col[j + 1] / length) if length else (1.0, 0.0)
        rotations.append((c, s))
        undamped *= abs(s)
        check = (
            (undamped <= threshold and (k <= 12 or k % 6 == 0))
            if adaptive
            else k % 12 == 0
        )
        if k == count or breakdown or check:
            block = directions[:, :k]
            # Crop the Tikhonov penalty to the same trial space. QR avoids
            # squaring its condition number and includes the warm-start offset.
            q, upper = np.linalg.qr(block, mode="reduced")
            target = np.zeros(k + 1)
            target[0] = beta
            h = hess[: k + 1, :k]
            y = lstsq(
                np.vstack((h, damping * upper)),
                np.r_[target, -damping * (q.T @ initial)],
                lapack_driver="gelsy",
            )[0]
            v = initial + block @ y
            completed = k
            if breakdown or np.linalg.norm(h @ y - target) <= rtol * max(
                np.linalg.norm(b), 1e-14
            ):
                return v, k
        if tail > 0:
            basis[:, k] = image / tail
    return v, completed
