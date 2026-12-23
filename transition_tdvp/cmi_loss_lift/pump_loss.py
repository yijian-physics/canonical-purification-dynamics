"""Positive-integrand full-exterior CMI and loss for one vacuum-pump bond.

All entropies use fermionic mode restrictions. In the staggered gauge the
hole covariance H is the Neumann heat kernel and v=(1,-1)/sqrt(2).
"""

from pathlib import Path
import argparse
import csv

import numpy as np
from scipy.integrate import quad
from scipy.special import ive, zeta


def _heat(n, t):
    """First half-period of the 2n-periodic heat kernel (method of images)."""
    d = np.arange(n + 1)
    values = ive(d, 2*t)
    # The two tails beyond radius R sum to at most
    # 2 exp(-R + 2t(cosh(1)-1)) by the Skellam moment generating function.
    reach = int(np.ceil(100 + 2*t))
    for j in range(1, 1 + (reach + n) // (2*n)):
        values += ive(2*n*j - d, 2*t) + ive(2*n*j + d, 2*t)

    def restrict(i, j):
        diff = np.abs(i[:, None] - j[None, :])
        add = i[:, None] + j[None, :] + 1
        return values[diff] + values[np.minimum(add, 2*n - add)]

    return restrict, reach


def _defects(window, cross, modes, spectrum, support, shifts, particle):
    """Compressed resolvents on the window and the positive exterior correction."""
    eigenvalues, eigvec = np.linalg.eigh(window)
    if eigenvalues[0] <= 0:
        raise ArithmeticError("window spectrum unresolved, use a smaller time")
    projection = eigvec.T @ support
    inverse = 1.0 / (eigenvalues[None, :] + shifts[:, None])
    local = ((inverse[:, None, :] * projection.T) @ projection)
    # For G=(A+sI)^-1 and X=(A_W+sI)^-1 S, the resolvent difference
    # on S is Y^T G Y, with Y=A_EW X extended by zeros inside W.
    x = eigvec @ (inverse[:, :, None] * projection)
    y = cross @ x
    yhat = (modes @ y.transpose(1, 0, 2).reshape(len(cross), -1)).reshape(
        len(spectrum), len(shifts), 2)
    if particle:
        # The constant mode is exact. Sum the block equation to avoid
        # cancellation of the two opposite contributions in the bond mode.
        small = shifts < 1e-6
        yhat[0, small] = (shifts[small, None] * x[small].sum(axis=1) -
                          support.sum(axis=0)) / np.sqrt(len(spectrum))
    weighted = yhat / (spectrum[:, None, None] + shifts[None, :, None])
    delta = yhat.transpose(1, 2, 0) @ weighted.transpose(1, 0, 2)

    # det(I+local^-1 delta) for positive 2 by 2 matrices.
    a, b, d = local[:, 0, 0], local[:, 0, 1], local[:, 1, 1]
    x, y, z = delta[:, 0, 0], delta[:, 0, 1], delta[:, 1, 1]
    det = a*d-b*b
    extra = a*z + d*x - 2*b*y + np.maximum(0, x*z-y*y)
    if np.min(det) <= 0 or np.min(extra) < 0:
        raise ArithmeticError("lost positive resolvent determinant")
    cmi = np.log1p(extra/det)
    return cmi, a, x


def diagnose(n, t, start, radius, exposure=0.125, log_step=0.4):
    """Measure one physical bond on the exact finite-time input, in nats.

    The window includes the two sites of the bond starting at start (zero
    based), plus radius neighbors on each side, clipped at the open ends.
    The exposure h of the unnormalized bond jump adds gain 1-exp(-2h).
    """
    if not all(isinstance(a, (int, np.integer)) for a in (n, start, radius)):
        raise ValueError("expected integer size, bond and radius")
    if n < 2 or not 0 <= start < n-1 or radius < 0:
        raise ValueError("invalid open-chain geometry")
    if not (0 < t <= 8 and exposure >= 0 and np.isfinite(exposure) and 0 < log_step <= 1):
        raise ValueError("expected 0 < t <= 8, finite exposure >= 0 and 0 < log_step <= 1")
    lo, hi = max(0, start-radius), min(n, start+2+radius)
    w = np.arange(lo, hi)
    heat, reach = _heat(n, t)
    holes = heat(w, w)
    support = np.zeros((len(w), 2))
    support[start-lo:start-lo+2] = np.array([[1, 1], [-1, 1]]) / np.sqrt(2)
    prob = -np.expm1(-2*exposure)
    added = prob * (support[:, 0] @ holes @ support[:, 0])
    if len(w) == n:
        return dict(cmi=0.0, loss=0.0, ratio=0.0, bound=0.0, occupation_gain=added)

    # Only the heat-kernel coupling across the boundary is truncated at
    # machine precision. All n global resolvent modes, including k=0, enter.
    exterior = np.r_[max(0, lo-reach):lo, hi:min(n, hi+reach)]
    k = np.pi * np.arange(n) / n
    modes = np.cos(k[:, None] * (exterior + 0.5)) * np.sqrt(2/n)
    modes[0] = 1/np.sqrt(n)
    decay = 4*t*np.sin(k/2)**2
    shifts = np.exp(np.arange(-80, 48, log_step))
    cross = heat(exterior, w)
    info = loss = 0.0
    for particle in (False, True):
        window = np.eye(len(w)) - holes if particle else holes
        spectrum = -np.expm1(-decay) if particle else np.exp(-decay)
        coupling = -cross if particle else cross
        integrand, a, x = _defects(window, coupling, modes, spectrum, support, shifts, particle)
        scale = prob * (shifts + int(particle))
        loss_term = np.log1p(scale * x / (np.exp(-2*exposure) + scale*a))
        info += log_step*(shifts @ integrand)
        loss += log_step*(shifts @ loss_term)
    return dict(cmi=info, loss=loss, ratio=loss/info, bound=np.sqrt(-2*np.expm1(-loss/2)),
                occupation_gain=added)


def leading_coefficients(t, exposure, position, aspect=np.inf):
    """Return limits of b^2 CMI and b^(5 edge, 3 bulk) loss as b grows.

    aspect = lim N/width. For bulk, use the central bond of an even chain.
    """
    if not (t > 0 and np.isfinite(t) and exposure >= 0 and np.isfinite(exposure)
            and aspect >= 1 and position in ("edge", "bulk")):
        raise ValueError("invalid time, exposure, aspect ratio or bond position")
    edge = position == "edge"

    def spectral_weight(k):
        mass = 4*np.sin(k/2)**2
        weight = mass * (np.sin(k)**2 if edge else 0.5)
        return weight / -np.expm1(-t*mass)

    average = quad(spectral_weight, 0, np.pi)[0] / np.pi
    p = -np.expm1(-2*exposure)
    gain = p / (1-p + p*average)
    cmi = (7*zeta(3)/8)*t*(1+aspect**-2)
    if edge:
        loss = gain*(3*zeta(5)/2)*(15/16 + aspect**-5)
    else:
        loss = gain*(zeta(3)/4)*(1 + 0.75*aspect**-3)
    return cmi, loss


def scan(dest):
    rows = []
    for n in (64, 128, 512, 2048):
        for position, j in (("edge", 0), ("bulk", n//2-1)):
            for t in (0.125, 1.0, 4.0, 8.0):
                for h in (0.125, 1.0):
                    for b in (0, 1, 2, 3, 4, 6, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
                        if 2*b+2 >= n:
                            continue
                        main = diagnose(n, t, j, b, h)
                        finer = diagnose(n, t, j, b, h, log_step=0.2)
                        rows.append(dict(n=n, position=position, start=j, t=t, exposure=h,
                                         radius=b, width=b+2 if j == 0 else 2*b+2,
                                         **finer, cmi_shift=abs(main["cmi"]-finer["cmi"]),
                                         loss_shift=abs(main["loss"]-finer["loss"])))
            print(n, position, len(rows), flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "pump_loss.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    scan(parser.parse_args().out)
