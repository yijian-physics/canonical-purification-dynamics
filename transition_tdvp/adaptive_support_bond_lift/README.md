# Adaptive support and bond dimension for the local unitary lift

[Results](REPORT.md) · [Algorithm](METHOD.md) · [Frozen protocol](PLAN.md) · [Decision](decision.json) · [Code](solver.py)

The controller chooses its spatial support, fitting interval and split ceilings from the incoming MPO and channel. Its only production dependencies in this repository are the prior lift implementations. All experiments start from the [published source](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/tree/258f5a31403ea8a93bc67fad513f60f988217174) on `research/context-corrected-local-lift`. The full-history fetch matched the pin. A clean detached worktree was kept at that commit. There were no intervening upstream changes incorporated. The optional pilot ZIP was unavailable. The width study was rebuilt using the existing MPO code. The distribution is confined to this subtree.

```python
import numpy as np
from transition_tdvp.adaptive_support_bond_lift.solver import Adaptive

a = Adaptive(7)  # product input or provide y=mpo_cores
x = np.array([[0., 1.], [1., 0.]])
a.mix(2, 2, -np.expm1(-.25) / 2, np.kron(x, x))
print(a.history[-1]["trials"], a.history[-1]["cuts"])
print(a.bill())
```

`channel(j,d,K)` accepts a local Kraus list, `update(j,d,channel)` a complex-linear map, `coherent(j,d,U)` a small physical unitary and `step(op)` the published operation stream. Use `duplicate()` to fork a trajectory. Geometry and resources were tested on chains of at least five sites with small-body maps. Scratch screening covers the proposed local work. The train copy, center moves, local channel extraction and construction of a coherent doubled gate may occur before the screen. Process RSS includes the independent observer where it ran in the same worker.

## Verify a distribution

Use Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4, pytest 8.4.2 and enabled assertions. The original platform was macOS arm64. From the repository root run

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d)"
export XDG_CACHE_HOME="$MPLCONFIGDIR"
D=transition_tdvp/adaptive_support_bond_lift
d=transition_tdvp.adaptive_support_bond_lift
shasum -a 256 -c "$D/distribution.sha256"
shasum -a 256 -c "$D/frozen.sha256"
python3 -m pytest -q -p no:cacheprovider transition_tdvp/loss_siip transition_tdvp/compact_siip transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip transition_tdvp/scaling_adaptive_siip transition_tdvp/rank_controlled_siip transition_tdvp/adaptive_local_lift transition_tdvp/cmi_loss_complexity transition_tdvp/context_corrected_lift "$D"
for a in scaling_adaptive_siip rank_controlled_siip adaptive_local_lift cmi_loss_complexity context_corrected_lift
do
  python3 -m "transition_tdvp.$a.audit"
done
python3 -m transition_tdvp.context_corrected_lift.spin_audit
python3 -m "$d.audit"
```

The [audit](audit.py) verifies earlier manifests, runs the three independent inventory audits, reconstructs the paired timing and calibration results and checks the [mesh data](mesh_audit.py). It checks the published decision without writing files. [frozen.sha256](frozen.sha256) is the numerical policy and plan freeze before validation. [distribution.sha256](distribution.sha256) covers the completed archive except itself. An independent checkout of the staged files is used for the release checks. Exact timings, cut degeneracies, solver stops and bitwise TT gauges can depend on host and numerical libraries.

## Regenerate measurements

Use a separate checkout and the environment above. Keep archival checks separate from regeneration, which replaces result files. In shell blocks below use a fresh scratch directory. Jobs may run sequentially. Each process uses a 2048 MiB watchdog and single-thread linear algebra. Input preparation and independent observers are outside solver clocks. Published first attempts remain in the denominator.

```sh
scratch=$(mktemp -d)
python3 -Bu -m "$d.pilot" 7 "$scratch/pilot"
python3 -Bu -m "$d.pilot" 9 "$scratch/pilot"
python3 -Bu -m "$d.interior"
```

The pilot reuses an uncut gate only to sweep caps on conditional losses. Initial development restarted incomplete observer records after adding a missing operation tag to the refactorization helper. No policy or scored first attempt was changed. [Calibration smoke tests](calibration.log) used known parameters. The matched panels below use a single frozen policy across inputs.

1. [Isolated A](isolated/REPLAY.md) covers all 830 inputs and the control arms. Preserve any independently reconstructed digest mismatch separately. Its first offline profile can optionally be packed from the `initial/` scratch subdirectory. The required profile must agree with the submitted solver input.
2. [Connected A](trajectory/REPLAY.md) includes eight shared spin histories per primary method, cold probes, swaps and controls.
3. [Scrambling B](scramble/README.md) includes the separate spectator, interacting, farther-out, timing and conversion checks.

After the above studies, start the remaining independent panels from the repository root with the original values of `D` and `d`. The mesh launcher resumes completed files. Move distributed mesh data aside in the disposable checkout first.

```sh
D=transition_tdvp/adaptive_support_bond_lift
d=transition_tdvp.adaptive_support_bond_lift
mv "$D/mesh" "$scratch/distributed-mesh"
python3 -Bu -m "$d.mesh" current joint
python3 -m "$d.mesh_audit" --write
python3 -Bu -m "$d.timing" "$scratch/pairs"
python3 -Bu -m "$d.ties"
python3 -m "$d.audit" --write
python3 -m "$d.figures"
```

[Raw pilot 7](pilot7.jsonl.gz) · [Raw pilot 9](pilot9.jsonl.gz) · [High-loss diagnosis](interior.json) · [Tied ranks](ties.json) · [Fresh timings](timing.json.gz) · [Mesh table](mesh.csv) · [Per-factor histories](mesh/) · [Isolated](isolated/README.md) · [Connected](trajectory/README.md) · [Test B](scramble/README.md)

The timing launcher uses fresh child processes, reverses order between rounds, and logs preparation, solver, observer and rank separately. The spin observer follows the exact split reference, the continuous reference, and the same accepted unitaries replayed without cuts. In the uncut stream the squared error increment equals the squared single-step error plus twice its real inner product with the transported previous error. Cross terms can build up coherently. No reference enters `Adaptive`.
