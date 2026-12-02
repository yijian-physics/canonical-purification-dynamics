# Reproducing unified S-II-P

Run from the repository root with Python 3, NumPy and SciPy. Plot regeneration additionally uses Matplotlib; tests use pytest. The archived runs used the local Apple M2 host, binary64 and one BLAS thread. Several trajectories shared the host, so timings measure complete attempted evolution but are not isolated hardware speed records.

```sh
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=/tmp/unified-siip-mpl
```

## Evolve a physical root

The common command uses no exact reference and prints a final local-control summary. A nonzero exit status means it did not reach the requested horizon. JSON controls expose the same dataclasses as the Python API.

```sh
python3 -m transition_tdvp.unified_siip.run ring --sites 10 --rate 0.44 --time 8 \
  --control '{"atol":0.0001,"max_cap":32,"max_dt":0.3}' \
  --save-root /tmp/ring-root.npz
python3 -m transition_tdvp.unified_siip.run pump --sites 8 --rate 1 --time 8 \
  --control '{"atol":0.0003,"opening":0.0001,"max_cap":16,"work_factor":1.5,"positivity_tol":0.01,"seconds":180}' \
  --solver '{"iterations":1,"rtol":0.001}' --save-root /tmp/pump-root.npz
python3 -m transition_tdvp.unified_siip.run spin --sites 6 --rate 1 --time 8 \
  --control '{"atol":0.003,"opening":0.0001,"max_cap":8,"max_dt":0.4}' \
  --solver '{"iterations":12,"rtol":0.00001}' --save-root /tmp/spin-root.npz
```

These examples are numerical configurations, not certificates of global accuracy. Check the completed case and its measured error in [the target table](results/accuracy_targets.csv). Changing checkpoints can change the adaptive mesh. Study drivers use the documented checkpoint list while the lightweight command does not insert study checkpoints automatically.

The Python generator `evolve(adapter, T, Config(...), checkpoints=(...))` yields `(time, root, receipt)` for each accepted or rejected attempt. Rejected attempts retain the previous root. To continue a stored numerical root after a budget stop, pass `initial=x, start_time=t`; this preserves the physical square-root clock and performs a documented cold restart of the force seed and step controller. Account for the original prefix when reporting cost and global error. `Config` exposes the time integrator, compression allocation, positivity threshold and work budget. `SolverConfig` exposes the relative tolerance, Krylov budget, restart and optional damping. Model adapters are `ring.Adapter`, `pump.Adapter` and `spin.Adapter`. A ring driver needs `opening=0`; coherent adapters need a positive startup opening.

## Benchmarks and ablations

[Ring experiments](ring.md), [pump experiments](pump.md) and [S120 experiments](spin.md) give case names, actual controls and the provenance of developmental revisions. Each compressed journal stores the numerical settings, attempted steps and independent scores. Saved NPZs contain physical root tensors, not a separately propagated density state.

```sh
python3 -m transition_tdvp.unified_siip.ring_study base_6_0.44
python3 -m transition_tdvp.unified_siip.pump_study n4_g1
python3 -m transition_tdvp.unified_siip.spin_study direct_n4_g1_a0.003
python3 -m transition_tdvp.unified_siip.compare
```

Case drivers can overwrite their corresponding journal or skip an existing case; use a clean copy if preserving the archive is required. The archive includes bounded failures and earlier controller settings to explain the simplification process. An absent historical `time_first` field means bond-first rejection. An absent historical `positivity_tol` means the old threshold equal to `atol`. S120 records also distinguish direct and materialized source evaluation. Do not assume a newly run default reproduces every developmental record bit for bit.

`compare.py` verifies accepted clock ordering, score coverage and summary peaks, then regenerates the cross-model trajectory table, fixed-target winners and figures. The old-study comparison uses its sealed table at the parent revision; those costs include any historical online reference gate and are labeled accordingly. Cost winners are selected only among completed runs at identical model, size, horizon and global target. No incomplete prefix is a pass.

## Verification

```sh
python3 -m pytest -q transition_tdvp/unified_siip
python3 -m transition_tdvp.adaptive_stabilized.regression
python3 -m transition_tdvp.unified_siip.compare
```

The repository regression driver isolates historical suites with colliding module names. Model-specific audit scripts validate numerical snapshots and raw journals. [Regression output](results/regression.txt) and the new focused test log record actual execution. The final [manifest](results/SHA256SUMS) covers the new source, reports and archived results; previous study manifests remain unchanged.
