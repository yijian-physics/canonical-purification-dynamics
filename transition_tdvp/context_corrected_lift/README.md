# Context-corrected local lift

[Main report](REPORT.md) · [Method and pseudocode](METHOD.md) · [Frozen plan](PLAN.md) · [History revision](REVISION.md) · [Decision record](decision.json)

Starting point [acf906dff9aace80bad1ea90923ce6b084dca8b1](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/tree/acf906dff9aace80bad1ea90923ce6b084dca8b1) on `research/cmi-loss-vs-tensor-complexity`. The full-history fetch and subsequent remote check agreed with this revision. No newer source changes were incorporated. A clean detached checkout was retained. All study files live in this directory. No imported solver or earlier archive was edited.

## Running a channel

```python
import numpy as np
from transition_tdvp.context_corrected_lift.feedback import Revised

solver = Revised(7, mode="combined")  # product input, or supply y=list_of_mpo_cores
x = np.array([[0., 1.], [1., 0.]])
solver.mix(2, 2, -np.expm1(-.25) / 2, np.kron(x, x))
print(solver.bill(), solver.history[-1]["feedback"])
```

`channel(j,d,K)` accepts a Kraus list on d consecutive sites. `update(j,d,channel)` accepts a complex-linear local map. `step(op)` also accepts the published paired-gate stream. `duplicate()` forks the numerical state and bounded correction memory. Keep the unchanged V2 class for the V2 baseline. The four intervention modes are `single` (active window only), `fit` (all contexts), `correction` (V2 plus feedback) and `combined`. `solver.Context` is the first freeze. `feedback.Revised` changes only the correction invoked on a subsequent step. Neither implementation uses the physical labels or the diagnostic polar shortcut.

## Reproduce the distributed checks

Use a full Git checkout from the repository root, Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4, pytest 8.4.2 and assertions enabled. Measurements ran on arm64 macOS with single-threaded double precision and a 2048 MiB process watchdog. Archive checks and fresh measurements are separate.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d)"
export XDG_CACHE_HOME="$MPLCONFIGDIR"
D=transition_tdvp/context_corrected_lift
d=transition_tdvp.context_corrected_lift
for f in transition_tdvp/adaptive_local_lift/frozen.sha256 transition_tdvp/adaptive_local_lift/revision.sha256 transition_tdvp/rank_controlled_siip/frozen.sha256 transition_tdvp/cmi_loss_complexity/frozen.sha256 "$D/frozen.sha256" "$D/revision.sha256" "$D/distribution.sha256"
do
    shasum -a 256 -c "$f"
done
python3 -m pytest -q -p no:cacheprovider transition_tdvp/loss_siip transition_tdvp/compact_siip transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip transition_tdvp/scaling_adaptive_siip transition_tdvp/rank_controlled_siip transition_tdvp/adaptive_local_lift transition_tdvp/cmi_loss_complexity "$D"
for a in scaling_adaptive_siip rank_controlled_siip adaptive_local_lift cmi_loss_complexity
do
    python3 -m "transition_tdvp.$a.audit"
done
python3 -m "$d.audit"
python3 -m "$d.spin_audit"
python3 -m "$d.figures"
```

The initial 278-test suite and previous archive checks passed separately. The combined 305-test suite exercises the new controller, invariance, boundaries, observers and protocols. The [main audit](audit.py) recomputes the publication decision from the stored distances, exact clock inventories, references, guards, cuts, feedback records, repeats and identities. The polar test reruns live. The [distribution manifest](distribution.sha256) is a post-run integrity check distinct from the two prevalidation freezes. A separate replay reconstructs tensors. Exact replay of timings, LAPACK exceptions, numerical ranks and stop positions is machine dependent.

## New measurements

Use a disposable checkout with the same environment. Each linked procedure contains the exact worker and packing commands, including independent observers and recovery paths.

1. Rebuild the three calibration witnesses with `python3 -Bu -m "$d.baseline"`. [baseline.json](baseline.json) contains fresh results on the published 68 low-loss inputs, five span interventions and the 320-factor replay. `pilot.py` and `calibrate.py` expose development checks. Run `python3 -Bu -m "$d.calibrate" --revision` to reproduce the feedback sweep.
2. [Isolated A](isolated/README.md#replay) covers primary grids, extensions, bridges, 48 rotated holdouts, retries and alternating repeats. [Scores](isolated/scores.csv.gz) include failure reasons and ranks. Then run `python3 -Bu -m "$d.rotations"` for the additional 36 rotations and `python3 -Bu -m "$d.polar"` for the independent [orthogonal and overlapping controls](polar.json).
3. [Connected histories and swaps](trajectory/REPLAY.md#commands) gives both launches and all comparison commands. Keep the first run's scratch checkpoints until the second has finished. [Final branch outcomes](trajectory/revision/scores.csv.gz) include stage peaks, first losses, producer identity, direct and incremental errors.
4. [Fixed-loss circuits](scramble/README.md#data-independent-checks-and-reproduction) includes the fresh sequences, spectator moves, larger controls and paired timings. See the [nonpasses](scramble/failures.csv.gz) and [sequence table](scramble/clusters.csv).
5. Replay the [two spin studies](spin.csv) using the following block. The launchers resume at file boundaries. Move aside both distributed spin directories first in the disposable checkout.

```sh
backup="$(mktemp -d)"
mv "$D/spin" "$backup/spin"
mv "$D/spin2" "$backup/spin2"
python3 -Bu -m "$d.drift"
python3 -Bu -m "$d.second"
python3 -m "$d.spin_audit"
python3 -m "$d.figures"
```

[First freeze](spin/) and [second freeze](spin2/) store one gzip JSON per case and arm. Cases 0–6 are the calibration and first transfer set. Cases 7–12 are the new transfers. The second directory references unchanged comparator runs in the first by case and arm. Each sequence records the full physical stream, original fit span, exact-input gate action, numerical pre-cut and post-cut errors, prefix decomposition, query union, acceptance, ranks and costs. `instant` sets the transported innovation to zero on the same schedule, `short` limits the history to one, `nohalo` removes the halo and `-nocut` refits with zero user cutoff on five sites. The implementation retains its numerical null threshold and a cap larger than the maximal possible bond there. Errors are fractions, elapsed times seconds, RSS MiB and entropy differences nats. For an initial run the [spin audit](spin_audit.py) verifies the first decision as distributed. For studies with changed values report a separate decision file and keep every original result.
