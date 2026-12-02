# Running the improved physical-site pump

Run from the repository root with the existing NumPy/SciPy/pytest environment. The recorded versions and parent commit are in [environment.json](results/environment.json). Use one numerical-library thread per process:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

## Production evolution without an independent reference

`run.py` imports no reference observer. It evolves only the physical root, opens rank separately, and prints the reached time, local controls, costs and stop reason. The requested `atol` and `sign-tol` are local controls, not guaranteed global errors.

```sh
python3 -m transition_tdvp.pump_scaling.run \
  --sites 32 --gamma 0 --time 24 --cap 44 --work 1.5 \
  --atol 1e-4 --sign-tol .01 --state-tol 1e-6 --force-tol 1e-7 \
  --seconds 900 --save-root /tmp/pump-original32.npz

python3 -m transition_tdvp.pump_scaling.run \
  --sites 32 --gamma 1 --time 24 --cap 24 --work 1.5 \
  --atol 3e-5 --sign-tol .001 --seconds 600 \
  --save-root /tmp/pump-onsite32.npz
```

`--max-dt` exposes the physical time-step ceiling; its default is 1. The embedded local error test remains active when the ceiling is raised. The max_dt8 ablation did not improve long-time throughput, so retain the default ceiling1. Defaults select the legacy current-root predictor, zero projected corrections, BS3(2) integration, endpoint-force reuse, fast real rounding, a separate opening of `1e-4`, and no extra dark-support projection. `--corrections 3` enables the optional bounded projected solve; `--predictor hybrid` enables the signed noncommuting correction. The `gaussian` and `measured` options are retained for failure ablations, not recommended production choices. Zero-correction evolution is an inexact structured closure; it does not claim convergence of the full projected Sylvester equation.

## Benchmarks scored at every accepted endpoint

Use new tags to preserve archived evidence. The following runs use current optimized defaults, which include direct Pauli tangent rounding; older archives with that field absent used the equivalent physical/Pauli round trip.

```sh
python3 -m transition_tdvp.pump_scaling.study replay_original32 \
  --n 32 --gamma 0 --time 24 --target .01 --cap 44 --work 1.5 \
  --atol 1e-4 --iterations 0 --no-support \
  --state-tol 1e-6 --force-tol 1e-7 --seconds 900

python3 -m transition_tdvp.pump_scaling.study replay_onsite32 \
  --n 32 --gamma 1 --time 24 --target .001 --cap 24 --work 1.5 \
  --atol 3e-5 --iterations 0 --no-support --seconds 600
```

The observer is separate from the iterator and excluded from its evolution budget. It uses the stored root only to measure error, and never changes a trial or its acceptance. Journals contain every accepted and rejected receipt, stage costs, effective options, observer intervals and stop reasons. Saved NPZ roots include transient checkpoints and worst/terminal states. `target` also sets the local sign-probe tolerance; it is not fed back as a measured global acceptance test.

For exact historical settings read `adapter` and `config` from the relevant gzip journal. Absent fields have these historical meanings: `skip_unused_source=False`, `real_action=False`, `direct_round=False`, `state_tol=force_tol=0`, `predictor_kind='legacy'`. Reconstruct nested `Correction` and `SolverConfig` dataclasses before calling `study.run`. `resume.extend` applies these defaults automatically and preserves the entire earlier path and cumulative costs. In zero-correction range mode the GMRES budget is unused; in GMRES mode `config.solver.iterations` is the effective budget.

The original `num_long_n8_g0_support` journal is a cold continuation of `root_predict_n8_g0`; a fresh vacuum run need not take identical post-restart steps. Other principal successful long runs begin directly from the vacuum. Never compare a continuation's suffix alone to a full-path target.

The successful original long-time check preserves its complete T0→24 prefix:

```sh
python3 -m transition_tdvp.pump_scaling.resume refined_n32_g0 \
  --until 128 --seconds 500 --tag replay_long_original32
```

The archived baseline needed a short second cold continuation after reaching126; `long_n32_g0_complete` includes both preceding journals and all their costs. A new run with a larger wall-clock allowance may avoid that restart and use a slightly different mesh. The unsuccessful step-ceiling ablation can be repeated from the vacuum using the original32 study command with `--time 128 --max-dt 8 --seconds 600`; choose a new tag. Its budget stop is retained as a failure to complete, even though its observed prefix meets1%.

## Rebuild measurements, figures and audits

```sh
python3 -m transition_tdvp.pump_scaling.representation --ranks
python3 -m transition_tdvp.pump_scaling.representation --snapshots
python3 -m transition_tdvp.pump_scaling.gaussian_diagnostics
python3 -m transition_tdvp.pump_scaling.verify
python3 -m transition_tdvp.pump_scaling.compare
python3 -m pytest -q transition_tdvp/pump_scaling
python3 -m transition_tdvp.adaptive_stabilized.regression
```

`compare` selects successful complete paths separately for each size, physical horizon, generator and global target; the trajectory table records predictor and correction variants. The representation brackets use twelve sampled times, not a dense time supremum. `verify` rechecks journal arithmetic and rescoring of worst/terminal roots, not every intermediate state from a new evolution. Reports preserve failures and incomplete trajectories. The SHA256 manifest seals this package; use a fresh checkout or new tags before regenerating evidence.
