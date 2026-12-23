# Local unitary lift with a response predictor and signed feedback

[Report](REPORT.md) · [Theory and algorithm](METHOD.md) · [Frozen protocol](PLAN.md) · [Decision](decision.json) · [Implementation](solver.py)

This study starts at [bdba184](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/tree/bdba184a090667b009d885fed542fe3072b18505) on `research/adaptive-support-bond-lift`. The full-history fetch matched the requested pin. A clean detached baseline was kept throughout. No upstream change was incorporated. Code, plans and results for this experiment are confined to this directory.

```python
import numpy as np
from transition_tdvp.predictor_drift_lift.solver import Lift

a = Lift(7, arm="joint")       # or supply y=mpo_cores
x = np.array([[0., 1.], [1., 0.]])
for j in (2, 3):
    a.mix(j, 2, -np.expm1(-.25) / 2, np.kron(x, x))
print(a.history[-1]["trials"], a.history[-1]["feedback"])
print(a.bill())
```

The public interfaces inherited from [Adaptive](../adaptive_support_bond_lift/solver.py) include `channel(j,d,K)` for a Kraus list, `coherent(j,d,U)`, `step(op)` and `duplicate()` for independent branches. `regauge(cut,U)` transforms a unitary bond gauge and a live signed filter together. The response uses the same local input convention as [paired transport](../context_corrected_lift/predict.py).

| Arm | Prediction | Feedback |
|---|---|---|
| Published `Adaptive(n, arm="joint")` | Published | Revised |
| `Lift(n, "predict")` | Response and marginal correction when eligible | Revised |
| `Lift(n, "drift")` | Published | Signed insertion |
| `Lift(n, "joint")` | Response and marginal correction when eligible | Signed insertion |
| `Lift(n, "none")` or `Lift(n, "instant")` | Same as joint | Disabled or instantaneous only |

`geometry="66"` requests a single six-site fit. `Lift(n, "baseline", geometry="66")` implements the corresponding fixed comparator. The adaptive comparator uses the original class directly. The ranked comparator calls [the unchanged production integrator](../compact_siip/ranked.py) with its default policy. The most important limitation is persistent signed error on long interacting paths.

## Verify the distribution

From the root of a full checkout run the following with Python assertions enabled. The measurement host was macOS arm64 with Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4 and pytest 8.4.2. Use one linear algebra thread per process. Archive checks regrade the stored traces and verify hashes. They do not claim new measured runs.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
scratch=$(mktemp -d)
export MPLCONFIGDIR="$scratch/mpl" XDG_CACHE_HOME="$scratch/cache"
D=transition_tdvp/predictor_drift_lift
d=transition_tdvp.predictor_drift_lift
shasum -a 256 -c "$D/distribution.sha256"
shasum -a 256 -c "$D/frozen.sha256"
shasum -a 256 -c transition_tdvp/adaptive_support_bond_lift/distribution.sha256
python3 -m pytest -q -p no:cacheprovider transition_tdvp/loss_siip transition_tdvp/compact_siip transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip transition_tdvp/scaling_adaptive_siip transition_tdvp/rank_controlled_siip transition_tdvp/adaptive_local_lift transition_tdvp/cmi_loss_complexity transition_tdvp/context_corrected_lift transition_tdvp/adaptive_support_bond_lift "$D"
for a in scaling_adaptive_siip rank_controlled_siip adaptive_local_lift cmi_loss_complexity context_corrected_lift
do
  python3 -m "transition_tdvp.$a.audit"
done
python3 -m transition_tdvp.context_corrected_lift.spin_audit
python3 -m transition_tdvp.adaptive_support_bond_lift.audit
python3 -m "$d.audit"
```

The [frozen hashes](frozen.sha256) cover the online implementation, pre-validation plans, baseline manifests and calibration evidence. The [distribution manifest](distribution.sha256) covers all shipped files in this subtree except itself. The [release audit](audit.py) reconstructs the inventory scores, release ratios, common-gauge ablations, spin recursions and decision. The published baseline suite and manifest checks passed separately before development. The full staged tree was tested again before release.

## Fresh execution

Use a **disposable checkout** with the environment above. Independent first attempts have machine- and load-dependent clocks and can have different TT-SVD gauges. The following commands replace files in that checkout. The verification digest of the distributed archive applies only before regeneration. Keep the original records and all stopped jobs separate.

### Reproduce the original failures

```sh
mv "$D/reproduction" "$scratch/distributed-reproduction"
python3 -Bu -m "$d.replicate"
python3 -Bu -m "$d.legacy" --run 3 4 2 8 5 0 9 1 6 7
python3 -Bu -m "$d.legacy" --write
```

This uses the unchanged interior observer and mesh worker for twelve high-loss probes and ten adaptive paths. The supplementary [legacy replay](legacy.csv) covers the other ten rows of the previous mesh, labeled `current` in that archive. Those use the older fixed-context Revised method. They were run separately after validation to complete both comparator columns. For concurrency the three legacy shards were (3,4), (2,8,5,0) and (9,1,6,7). This additional reproduction has no role in tuning or scoring the new policy.

### Development evidence

[calibration-4.jsonl](calibration-4.jsonl) compares the first [physical tangent implementation](initial.py) on the previous seven-site $V=1.15,T=.63$ case. The initial joint tangent reached .995% versus .994% for its predictor-only control. With the published feedback the full linear response plus marginal step reached .937%. [boundary.jsonl](boundary.jsonl) then compares the [one-sided prototype](prototype.py) on previously published paths. The final two-sided choice stores only one side. The [final check](finalcheck.jsonl) gave .831% for joint versus .937% for prediction at 6/6. The earlier [invalid pilot](development-4.jsonl) routed the controller through inherited feedback due to a method nesting error. It is preserved and excluded. The error was corrected before the calibration run and freeze.

```sh
python3 -Bu -m "$d.develop" calibration-4 boundary finalcheck > "$scratch/development.jsonl"
python3 -Bu -m "$d.cold_check" replay
```

The second command writes `development-coldreplay.jsonl` using the final cold predictor. [development-cold1.jsonl](development-cold1.jsonl) records the earlier cold screen on the old five- and seven-site main grid, low bin and interiors. The boundary choice has no first-gate effect. The factorial campaign independently checks cold equivalence on all matched inputs.

### Validation and supporting measurements

Follow the separate launchers for [isolated A](isolated/REPLAY.md), [connected A](trajectory/REPLAY.md) including the warm transfer and [scrambling B](scramble/README.md#reproduction). Use separate shells so their environment variables and scratch directories stay independent. Run published comparators, matched controls and then adaptive calls as specified in those documents. Preserve fresh paired input snapshots until all consumers finish. The independent re-export study in B only probes numerical representations. Its recovery rate can vary across environments.

In the original shell, run the mesh workers. Each can resume completed cases. The 108 new jobs combine with the ten reproduced paths. The first job group uses fixed geometry, followed by adaptive and auxiliary controls. For serial execution replace the loop with `python3 -Bu -m "$d.mesh" 0 1`.

```sh
mv "$D/paths" "$scratch/distributed-paths"
for i in 0 1 2
do
  python3 -Bu -m "$d.mesh" "$i" 3 >"$scratch/mesh$i.log" 2>&1 &
done
wait
python3 -m "$d.mesh_audit" --write
python3 -m "$d.linear_check" --run
python3 -m "$d.figures"
python3 -m "$d.audit" --write
python3 -m "$d.audit"
```

[mesh.csv](mesh.csv) reports one row per path. [paths.json](paths.json) gives paired ratios and the holdout decision. The compressed JSON records in [paths](paths/) and [reproduction](reproduction/) include every physical factor, attempted geometry, cutoff, cost and observer trace. `auto` uses adaptive decisions, `fixed` uses matched windows, and `nocut` refits at zero requested cutoff. `uncut` is a fixed-gate replay. `gap` is the retained-to-replay distance. `rss_inc` is the root-sum-square of increments, while `rss` is process memory in MiB. Loss maxima and sums are separate for fixed and selected partitions. Each child report links its own compact first-attempt records and processed tables.
