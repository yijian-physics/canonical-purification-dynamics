# Reproduction and archive

The new branch starts at commit `5675e04d01d17b037efec2dfb4076932928bb92b` of the optimized S-PCG and S-II-P comparison. The host was an eight-core Apple M2 with 8 GiB RAM, using Python 3.9.6, NumPy 2.0.2, and SciPy 1.13.1. Independent cases shared this machine. The results preserve assigned wall budgets, incomplete attempts, diagnostic time and local choices of physical grid. A repeated wall-budgeted attempt need not stop at exactly the same physical time. [Environment](results/environment.json) · [Starting benchmark](../optimized_comparison/REPORT.md)

## Run a physical trajectory

From the repository root set one BLAS thread per worker. Each command below runs the actual physical-site integrator from its specified preparation, applies the model's signed-error gate, and prints the attained time and maximum accepted bound. JSON options set storage, solver and verification budgets independently. Optional output stores the physical-site root tensors at the last accepted time. [Commands for all three models and parameter examples](run.md)

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.scalable_siip
python3 -m "$m.run" ring --time 0.01 --target 0.001
python3 -m "$m.run" pump --time 0.01 --target 0.001
python3 -m "$m.run" spin --time 0.01 --target 0.001
~~~

## Replay the study

The model drivers define all case parameters in source. Each model report contains commands to run its principal trajectories, including independent meshes and ablations. The main journals record force diagnostics, break down certificates and retain incomplete prefixes. Offline benchmarking stores roots or scores at more times than a streaming run needs. A few continuations share an accepted numerical prefix with their parent and explicitly record the join. Counts of journaled stages across cases include such shared prefixes. [Ring study and exact arithmetic](ring.md) · [Pump study and gates](pump.md) · [S120 study and gates](spin.md)

The following commands reproduce the cross-model force and timing experiments, the two longer S120 guarded paths and the tables and figures. With no positional case names the control study runs its complete grid. To regenerate all pump paths and gates, call the functions in the two case dictionaries as shown. These runs write into the checked-out results directory; use a fresh checkout if you want to retain the archived timings.

~~~sh
python3 -m "$m.force_decomposition"
python3 -m "$m.stage_scaling"
python3 -m "$m.control_study" spin_eight_relax spin_eight_relax_fine
python3 -m "$m.ring_representation"
python3 -m "$m.analysis"
python3 -m "$m.figures"
~~~

~~~python
from transition_tdvp.scalable_siip import pump_study, pump_guard_study
for name in pump_study.CASES:
    pump_study.study(name)
for name in pump_guard_study.TRIALS:
    pump_guard_study.study(name)
~~~

## Verify the published results

The model verifiers replay terminal roots or reproduce signed intervals. The combined verifier checks the independent receipts and journal-derived tables, including accepted-step chronology, rollback, bound coverage, matched representation estimates and fixed-budget stage measurements. The integrated verification reconciled 1,177 matched comparisons at the realized rank and physical clock, 83 ring journals, 34 practical and 23 gated pump journals, 65 practical and 17 partial-shell S120 journals, and 28 separate shared-controller journals. The focused suite covers all three public entry points, null-support handling, wrong-sign roots, finite-channel checks, and negative acceptance tests. The regression driver also runs the historical collections separately. The archived totals are 44 focused tests, 470 repository tests including those 44, and four executable benchmarks. [Focused tests](results/test.txt) · [Repository regression](results/regression.txt) · [Verification receipt](results/verification.json)

~~~sh
python3 -m "$m.ring_verify"
python3 -m "$m.spin_verify"
python3 -m "$m.pump_replay"
python3 -m "$m.verify"
python3 -m pytest -q transition_tdvp/scalable_siip
python3 -m transition_tdvp.adaptive_stabilized.regression
~~~

For a byte-for-byte integrity check, start with the published checkout before rerunning any experiment that writes results, switch to `transition_tdvp/scalable_siip`, and run the command below. The manifest uses paths relative to that directory. [Checksum manifest](results/SHA256SUMS)

~~~sh
shasum -a 256 --check --quiet results/SHA256SUMS
~~~
