"""Optional finite range audit for shifted systems; no velocity inversion."""

import numpy as np
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from ..spcg_galerkin_scaling.projected_solver import explicit_system


def audit(x, rhs, arm, problem, dimension, shift):
    if x.n > 8:
        raise ValueError("finite range audit exceeds eight sites")
    if arm == "S-PCG" or dimension == 4**x.n:
        coefficient = matrix(x)
        w, u = np.linalg.eigh((coefficient + coefficient.conj().T) / 2)
        levels = w[:, None] + w + shift
        threshold = 1e-12 * max(2 * np.max(abs(w)) + shift, 1e-300)
        null = abs(levels) <= threshold
        target = u.conj().T @ matrix(rhs) @ u
        removed = float(np.linalg.norm(target[null]))
        source = rhs
        if np.any(null):
            target[null] = 0.0
            source = matrix_to_mpo(u @ target @ u.conj().T, x.n)
        geo = "physical_pairs"
        coordinates = None
    else:
        if dimension > 512 or dimension * 4**x.n > 8_000_000:
            # A full coefficient positivity check can still justify PCG on
            # any subspace. A signed root leaves compressed invertibility open.
            w = np.linalg.eigvalsh(matrix(x))
            return dict(
                minimum=float(2 * w[0] + shift),
                smallest=None,
                invertible=None,
                nullity=None,
                removed=None,
                threshold=None,
                source=rhs,
                coordinates=None,
                geometry="restricted_spectrum_exceeds_budget",
            )
        _, k = explicit_system(problem)
        w, u = np.linalg.eigh(k)
        levels = w + shift
        threshold = 1e-12 * max(np.max(abs(w)) + shift, 1e-300)
        null = abs(levels) <= threshold
        target = u.T @ problem.space.encode(rhs)
        removed = float(np.linalg.norm(target[null]))
        target[null] = 0.0
        coordinates = u @ target
        source = rhs
        geo = "projected_pairs"
    return dict(
        minimum=float(np.min(levels)),
        smallest=float(np.min(abs(levels))),
        invertible=not np.any(null),
        nullity=int(np.sum(null)),
        removed=removed,
        threshold=float(threshold),
        source=source,
        coordinates=coordinates,
        geometry=geo,
    )
