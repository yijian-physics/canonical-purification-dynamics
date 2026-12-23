# Adaptive local unitary lift with a causal sweep

[Findings](REPORT.md) · [Method and pseudocode](METHOD.md) · [Validation plan](PLAN.md) · [Decision](decision.json) · [Solver](solver.py)

The refined solver stays below 1% global signed-root error along the four long interacting spin preparations and six new spin histories. The worst guarded peak is .2924%. Full connected coverage reaches 145/184. The moment correction can retain complete seven-site information in a six-site window and its boundary data. Large-chain efficiency remains open.

This experiment adds only this directory to [ba478fa](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/tree/ba478fa5e4b4c96ea6f552b0be39883e158985be) on `research/predictor-drift-local-lift`. The [cold freeze](cold.sha256) covers the new selector and independent-exposure protocols. The [second freeze](frozen.sha256) pins the warm solver, the connected plan and development records. The [distribution manifest](distribution.sha256) covers this subtree except itself.

| Evidence | Results | Reproduction |
|---|---|---|
| Isolated A, 902 paired inputs | [Report](isolated/README.md) | [Replay](isolated/REPLAY.md) |
| Connected A, 184 branches on each of five runs | [Report](trajectory/README.md) | [Replay](trajectory/REPLAY.md) |
| B, 616 paired inputs | [Report](scramble/README.md) | [Replay](scramble/README.md#reproduce) |
| Long histories, controls and meshes | [48 paths](mesh.csv) · [Logs](paths/) | [Driver](mesh.py) · [Audit](mesh_audit.py) |
| Additional reduced-space controls | [Four paths](sensitivity/) | [Driver](sketch.py) · [Audit](audit.py) |

## Using the solver

```python
import numpy as np
from transition_tdvp.causal_sweep_lift import make_lift

a = make_lift(7)  # optionally pass y=normalized_paired_mpo_cores
x = np.array([[0., 1.], [1., 0.]])
p = .012
K = [np.sqrt(1-p)*np.eye(4), np.sqrt(p)*np.kron(x, x)]
for j in (2, 3):
    a.channel(j, 2, K)
print(a.history[-1]["width"], a.history[-1]["feedback"]["age"])
```

Call `a.coherent(j, width, U)` for a physical unitary, `a.duplicate()` for an independent branch, and `a.bill()` for work counters. Site positions are zero-based. The factory exposes the tested joint policy. Use [the previous solver](../predictor_drift_lift/solver.py) for legacy variant and fixed geometry arguments. They are unsupported on the warm sweep. Observer code runs separately.

## Verifying a full checkout

Run at the repository root with Python assertions enabled. The measurement host used macOS arm64, Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4 and pytest 8.4.2. Use one BLAS thread per worker. The worker watchdog is 2048 MiB per process.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
scratch=$(mktemp -d)
export MPLCONFIGDIR="$scratch/mpl" XDG_CACHE_HOME="$scratch/cache"
D=transition_tdvp/causal_sweep_lift
d=transition_tdvp.causal_sweep_lift
shasum -a 256 -c "$D/distribution.sha256"
python3 -m "$d.audit"
python3 -m pytest -q -p no:cacheprovider transition_tdvp/loss_siip transition_tdvp/compact_siip transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip transition_tdvp/scaling_adaptive_siip transition_tdvp/rank_controlled_siip transition_tdvp/adaptive_local_lift transition_tdvp/cmi_loss_complexity transition_tdvp/context_corrected_lift transition_tdvp/adaptive_support_bond_lift transition_tdvp/predictor_drift_lift "$D"
for a in scaling_adaptive_siip rank_controlled_siip adaptive_local_lift cmi_loss_complexity context_corrected_lift
do
    python3 -m "transition_tdvp.$a.audit"
done
python3 -m transition_tdvp.context_corrected_lift.spin_audit
python3 -m transition_tdvp.adaptive_support_bond_lift.audit
python3 -m transition_tdvp.predictor_drift_lift.audit
```

The combined audit regrades the archived first attempts and checks the two freezes, the predecessor distribution, release limits, trajectories, cut displacement, replay recurrence and reduced-space controls. It does not rerun evolution.

## Repeating the numerical experiments

Use a disposable checkout. Keep the clean distribution for verification. See each panel's replay instructions above, with its own fresh work directory. For the independent long paths, reuse the environment block above with the parent `D` and `d`. Existing job files count as completed. Move them aside before a fresh run.

```sh
mv "$D/paths" "$scratch/paths"
mv "$D/sensitivity" "$scratch/sensitivity"
for i in 0 1 2 3
do
    python3 -Bu -m "$d.mesh" "$i" 4 >"$scratch/mesh$i.log" 2>&1 &
done
wait
python3 -m "$d.mesh_audit" --write
python3 -Bu -m "$d.sketch" 0 2
python3 -Bu -m "$d.sketch" 1 3
python3 -m "$d.audit" --write
python3 -m "$d.audit"
python3 -m "$d.figures"
```

The audit checks the two independently observed strong-interaction peaks against connected A. All arms and observer costs are identified in the logs. Fresh timings, time stops and individual tensor bytes can vary. A fresh measurement changes the distribution digests.

## Development records

[Fixed-context diagnostics](cold_probe.py) produced [first proposals](cold-first.jsonl) and [wider proposals](cold-wide.jsonl) using the released examples, with and without `--wide`. [Pilot](pilot.py), [relay](relay.py), [alternate](alternate.py) and the [offline comparison](check.py) are exploratory code using direct spectator or observer access. Their [logs](pilots/) are excluded from the scores. The online implementation uses only previously emitted isometries for the moment cache.

The [calibration log](development.jsonl) predates final guard and metadata changes. [Development driver](dev.py) accepts jobs such as `python3 -m transition_tdvp.causal_sweep_lift.dev '[7,4,2,0.025,{}]'`. Only the frozen paths enter the main long-time comparison. The later sensitivity study is a separate control.
