"""Small independent force diagnostics. This module never runs during TDVP."""

from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from scipy.linalg import lstsq

from factor_tdvp.tangent_solver import matrix
from ..coherent import make_fermion
from ..vacuum_spatial_tdvp.spin import energy
from ..root_only_certified.ring_observer import vector
from ..spcg_galerkin_scaling.projected_solver import columns
from ..spcg_galerkin_scaling.charge_frame import make_space
from ..swssb import swssb_generator
from . import spin, pump, ring


def measure(B, S, b, x, f):
    """Resolve Galerkin and best physical least squares in exactly the same frame."""
    b = b.ravel()
    f = f.ravel()
    x = x.ravel()
    kn = (B.conj().T @ S).real
    normal = (B.conj().T @ b).real
    vals, u = np.linalg.eigh((kn + kn.T) / 2)
    keep = abs(vals) > max(abs(vals)) * 1e-10
    vg = u[:, keep] @ ((u[:, keep].T @ normal) / vals[keep])
    fg = B @ vg
    radial = np.vdot(x, fg).real
    # Both comparison problems use the original unshifted, uncut force equation.
    minimum = lstsq(
        np.concatenate((S.real, S.imag)), np.r_[b.real, b.imag], cond=1e-10
    )[0]
    res = S @ vg - b
    coord = (B.conj().T @ res).real
    ftarget = fg - x * radial
    scale = np.linalg.norm(b)
    return dict(
        dimension=len(vg),
        condition=float(max(abs(vals)) / min(abs(vals[keep]))),
        relative_projected=np.linalg.norm(coord) / scale,
        relative_outside_frame=np.linalg.norm(res - B @ coord) / scale,
        relative_physical_galerkin=np.linalg.norm(res) / scale,
        relative_best_physical=np.linalg.norm(S @ minimum - b) / scale,
        relative_native_force_error=np.linalg.norm(f - ftarget)
        / max(np.linalg.norm(ftarget), 1e-30),
        normalized_radial_removal=abs(radial) / max(np.linalg.norm(fg), 1e-30),
        null_source_fraction=np.linalg.norm(u[:, ~keep].T @ normal) / scale,
    )


def main():
    rows = []
    for model in ("ring", "pump", "spin"):
        for cap in (2, 4):
            if model == "ring":
                cfg = ring.Config(n=6, T=0.125, h=0.05, cap=cap, work=8)
                state = list(ring.evolve(cfg))[-1][1]
                fr = ring.Frame(state)
                B = np.column_stack(
                    [vector(fr.decode(a)) for a in np.eye(fr.dimension)]
                )
                x = vector(state)
                b = swssb_generator(cfg.n, cfg.alpha) @ (x * x)
                S = 2 * x[:, None] * B
            else:
                if model == "pump":
                    cfg = pump.Config(n=4, cap=cap, work=8)
                    state = list(pump.evolve(cfg, [0.02]))[-1][1]
                else:
                    cfg = spin.Config(
                        n=4, cap=cap, work=8, target=0.02, window=3, solver="arnoldi"
                    )
                    state = list(spin.trajectory(cfg))[-1][1]
                x = matrix(state)
                b = (
                    make_fermion(cfg.n).rhs(x @ x)
                    if model == "pump"
                    else -energy(cfg.n) * (x @ x)
                )
                B = columns(make_space(state))
                operators = B.T.reshape(-1, *x.shape)
                S = (x @ operators + operators @ x).reshape(len(operators), -1).T
            for k in (4, 24):
                c = replace(cfg, iterations=k)
                if model == "ring":
                    f = vector(ring.velocity(state, None, c)[0])
                    frel = np.linalg.norm(2 * x * f - b) / np.linalg.norm(b)
                else:
                    f = matrix(
                        (
                            pump.force(state, c)
                            if model == "pump"
                            else spin.velocity(state, c, t=0.02)
                        )[0]
                    )
                    frel = np.linalg.norm(x @ f + f @ x - b) / np.linalg.norm(b)
                rows.append(
                    dict(
                        model=model,
                        n=c.n,
                        cap=cap,
                        budget=k,
                        realized=state.bond
                        if model == "ring"
                        else state.bond_dimension(),
                        numerical_physical=frel,
                        **measure(B, S, b, x, f),
                    )
                )
    (Path(__file__).parent / "results" / "force_decomposition.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
