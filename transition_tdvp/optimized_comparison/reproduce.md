# Reproduce the optimized comparison

Check out the published revision of `research/optimized-spcg-siip-three-models`. Use `git rev-parse HEAD` to record its exact SHA. Run the commands below from the repository root. The production code depends on NumPy and SciPy; plotting uses Matplotlib, and tests use pytest. The released numerical archives include the parameters for each trial. The generator definitions and historical data are inherited from Git commit `799d0ac267b4f55da1c2c82c04c44e00bf6eed39`. Sizes above the indicated cutoffs were deliberately resource-capped. Variations in host load can change censoring times.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=transition_tdvp.optimized_comparison
python3 -m pytest -q transition_tdvp/optimized_comparison
python3 -m transition_tdvp.adaptive_stabilized.regression
python3 -m "$m.verify"
(cd transition_tdvp/optimized_comparison && shasum -a 256 -c results/SHA256SUMS)
~~~

The following commands recheck historical cases, frozen force equations and the odd-ring experiments. The grid reuses completed archives in its output folder. For a new timing trial use a new repeat identifier; for an exact existing ring prescription use the case JSON carried in the compressed journal with the single-case runner. Parallel workers launch separate one-thread processes. Run a continuation only if the preceding attempt stopped at its wall-time budget. The checkpoint depends on machine speed and load.

~~~sh
python3 -m "$m.ring_baseline"
python3 -m "$m.pump_baseline"
python3 -m "$m.spin_baseline"
python3 -m "$m.frozen_forces"
python3 -m "$m.force_work"
python3 -m "$m.frozen_shift"
python3 -m "$m.ring_frozen"
python3 -m "$m.ring_grid" train strict --workers 4
python3 -m "$m.ring_grid" cross --workers 3
python3 -m "$m.ring_grid" selected large certfine --workers 4
python3 -m "$m.ring_grid" frontier long --workers 2
python3 -m "$m.ring_grid" rescue --workers 3
python3 -m "$m.ring_continue" .22
python3 -m "$m.ring_continue" .14
python3 -m "$m.ring_continue" .14 --second
python3 -m "$m.ring_grid" timing --workers 1
python3 -m "$m.ring_sector" all --workers 3
python3 -m "$m.ring_large"
python3 -m "$m.ring_observe"
~~~

The pump and S120 protocols give their exact tuning groups, focused reproductions, strict controllers, frozen states, and archive verification commands. The pump replay accepts a journal basename. The S120 single-case runner accepts the full stored configuration. [Pump experiments](pump.md) · [S120 experiments](spin.md) · [Force kernel experiments](forces.md)

After the numerical runs, regenerate the comparison tables and all figures.

~~~sh
python3 -m "$m.pump_analysis"
python3 -m "$m.spin_analysis"
python3 -m "$m.spin_figures"
python3 -m "$m.comparison"
python3 -m "$m.study_tables"
python3 -m "$m.figures"
python3 -m "$m.verify"
~~~

The output tree groups actual tensor roots with their scored journals. Ring NPZs use packed charge labels and components, with indices and times; the loader is shared with the previous native analysis. Pump and S120 NPZs contain the paired-site cores. The finite diagonal controls store every-step score histories. Per-case clocks and individual receipts are more informative than timings measured around the parallel grid. Source compression radii and full residuals should be read together. A missing finite physical relative upper bound means that the source compression allowance exhausted the lower estimate on the source norm. [Environment](results/environment.json) · [Native audit](results/verification.json) · [Pump receipt](results/pump/verification.json) · [S120 receipt](results/spin/verification.json)
