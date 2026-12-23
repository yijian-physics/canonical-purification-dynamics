# Connected A replay

Use a full repository checkout and the [parent environment](../README.md). Baselines use the [published worker and observer](../../predictor_drift_lift/trajectory/campaign.py). There is no need to refit the solver to check this archive. From the repository root with Python assertions enabled run

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
work=$(mktemp -d)
export MPLCONFIGDIR="$work/mpl" XDG_CACHE_HOME="$work/cache"
D=transition_tdvp/causal_sweep_lift/trajectory
d=transition_tdvp.causal_sweep_lift.trajectory
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$d.feasibility"
python3 -m "$d.audit" --base
python3 -m "$d.audit"
```

## Collect new measurements

Run in a fresh disposable checkout. The commands below move distributed measurements away from the target directory. Keep the original records and all first attempts. Varying worker load and floating point rounding can affect wall-clock stops and exported tensor bytes.

```sh
mkdir "$work/original"
mv "$D/data" "$D/feasibility.json.gz" "$D/decision.json" "$D/scores.csv.gz" "$D/totals.csv" "$D/connected.png" "$work/original/"
python3 -Bu -m "$d.baseline" "$work/cache_states"
python3 -Bu -m "$d.schedules" "$work/cache_states" "$D/data" joint_refined
python3 -Bu -m "$d.feasibility" --run
python3 -m "$d.audit" --base
for arm in sweep_refined sweep
do
  python3 -Bu -m "$d.campaign" "$work/cache_states" "$D/data" "$arm"
done
python3 -m "$d.audit" --write
python3 -m "$d.audit"
python3 -m "$d.figure"
```

Each launcher starts a fresh process per preparation and method, resumes from completed job files and uses single-thread linear algebra with a 2048 MiB process watchdog. The original clocks and bath labels come from [the physical inventory](../../cmi_loss_complexity/trajectory/campaign.py). The [external integrator](schedules.py) changes only the maximum step between mandatory clocks on refined runs. The [production launcher](campaign.py) constructs the new lift directly, and all solvers evolve from their own product inputs. Ranked uses its continuous solver once across the two comparisons. The older default-mesh jobs run via their original process launcher. Duplicate preparations for bath branches and probes remain on the charged clock. Current tensor digests are checked from incoming to outgoing handoff.

## Measurements and checks

- Each [compressed job](data/) stores the ordered spin trace in `A`, each independently forked bath in `B`, and the associated warm probe in `probe.P`. Each checkpoint has a signed error against its intended principal root. Records include retained ranks, process RSS in MiB, support proposals, corrections, solver costs and independent observation costs. The file name begins with the zero-based preparation index, followed by the arm and `own`.
- The [scores](scores.csv.gz) contain one row per branch and arm. `peak`, `common_peak` and stage peaks include the margin. Endpoint errors and `split_peak` do not. `common_peak` samples spin anchor times, completed bath maps and layers, and the completed probe. A lift is also graded on all split factors and every completed continuous step. `standalone` counts an entire preparation per branch. Use the [job totals](totals.csv) to charge shared preparations only once.
- The [independent observer](feasibility.py) reconstructs the bath from the intended continuous preparation, with the exact physical XX probe after it. It computes the best true-input one-step distance and both conditional mutual informations for every maximal proper interval containing the operation. It compares a joint-space polar against the trace norm from separate thin QR decompositions and checks closure against the directly reconstructed layer. It costs extra offline time, recorded in [feasibility.json.gz](feasibility.json.gz).
- The [audit](audit.py) compares each actual post-spin factor to the observer's matching event and checks adjacent-error inequalities. `largest_optimum` uses the centered maximal window while `any_optimum` allows every admissible placement. `excess` and `any_excess` subtract the measured cut distance and twice the permitted raw error before maximizing over events. A positive excess beyond the rounding allowance excludes passing both neighboring checkpoints with that displacement.
- The [gate checks](checks.py) reconstruct support limits, cut and memory accounting, coherence diagnostics and history ages. In the totals table, `mix_action_sq`, `mix_cross` and `mix_cut` are signed squared-error contributions on the spin mixtures. The three `coherent_` columns are analogous for physical conjugations, including any paired steering. They sum to the squared terminal split error up to initial error and roundoff. `spin_peak` includes all spin checkpoints, `continuous_peak` samples completed times only, and `split_path_peak` covers all factor endpoints against the split reference. `split_final_error` is the terminal retained error against the split root. `split_final` is the error of the split reference against the continuous root.
