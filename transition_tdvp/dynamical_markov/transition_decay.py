"""Extend the V=0 finite-chain CMI via smaller blocks of the physical marginal."""

import math

import numpy as np

from .reference import F, cmi, dimer, dimer_data, entropy, rho


def compressed_cmis(t, bath, mmax):
    """Exact endpoint dephasings, complementary word pairs and swap sectors."""
    r = dimer(t, bath)
    rf = F @ r @ F
    d = np.arange(4)
    edges = sum(entropy(r * (bit[:, None] == bit[None, :])) for bit in [d // 2, d % 2])
    s = entropy(r)
    singlet = np.array([0.0, 1.0, -1.0, 0.0]) / np.sqrt(2)
    sym = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1 / np.sqrt(2), 1 / np.sqrt(2), 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    mu = (singlet @ r @ singlet).real
    assert np.linalg.norm(sym @ r @ singlet) < 1.0e-12
    plus, minus = sym @ r @ sym.T, sym @ rf @ sym.T
    a = b = np.ones((1, 1))
    partial = []
    for k in range(mmax - 1):
        # Two exterior bits fixed. Their complement yields the same spectrum.
        blocks = []
        for j in range(2):
            x = np.kron(np.kron(r[:2, :2], a), r[j::2, j::2])
            x += np.kron(np.kron(rf[:2, :2], b), rf[j::2, j::2])
            blocks.append(np.linalg.eigvalsh(x / 2))
        partial.append(np.maximum(np.concatenate(blocks), 0.0))
        avg = 0.0
        for ell in range(k + 1):
            e = partial[ell] * mu ** (k - ell)
            e = e[e > 0.0]
            avg -= 2 * math.comb(k, ell) * float(e @ np.log(e))
        yield math.log(2.0) + edges + k * s - avg
        if k < mmax - 2:
            a = np.kron(a, plus)
            b = np.kron(b, minus)


def decay():
    for bath in (False, True):
        for t in (0.2, 1.0):
            print("Marginal CMI", bath, t, flush=True)
            xi = dimer_data(t, bath)[-1]
            prev = None
            for m, info in enumerate(compressed_cmis(t, bath, 8), 2):
                n = 2 * m + 1
                direct = cmi(rho(n, 0.0, t, bath)) if n <= 9 else ""
                if direct != "":
                    assert abs(direct - info) < 1.0e-11
                rate = 0.5 * math.log(prev / info) if prev is not None else ""
                yield dict(
                    n=n,
                    time=t,
                    bath=int(bath),
                    cmi=info,
                    direct=direct,
                    slope=rate,
                    predicted_rate=1.0 / xi,
                )
                prev = info
