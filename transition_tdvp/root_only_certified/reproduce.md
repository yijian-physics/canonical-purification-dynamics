# Reproducing and auditing the study

The reported CPU runs used macOS arm64, Python 3.9.6, NumPy 2.0.2 and SciPy 1.13.1. Each worker used one BLAS thread; independent cases ran concurrently. Wall time can change which checkpoint a wall-limited run reaches. Replaying a stored archive gives the original path; refreshing it generates new timing data. The starting commit is \`a3282c0e75cd012dcf37a73ada6274ea5395e0fa\`, and the decision rule was deposited at \`e324d52a4de9935ba9154717f5dd9476b517dbf4\`. The environment and run index record the implementation revision. [Machine and software](results/environment.json) · [Manifest with configs, attained times and hashes](results/manifest.jsonl)

The deposited host used Matplotlib 3.9.4, pandas 2.3.3 and pytest 8.4.2. These versions differ from the current repository-wide requirements pins. To recreate the measured environment with Python 3.9, install the five measured packages in a virtual environment, then run the following from the repository root.

~~~sh
python3.9 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.0.2 scipy==1.13.1 matplotlib==3.9.4 pandas==2.3.3 pytest==8.4.2
~~~

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
m=transition_tdvp.root_only_certified
python3 -m pytest -q transition_tdvp/root_only_certified/tests
python3 -m transition_tdvp.adaptive_stabilized.regression
python3 -m "$m.baseline"
python3 -m "$m.stress"
~~~

The regression driver isolates suites with duplicate historical module names and runs four executable benchmarks. Before the change it reported 276 pytest passes and four benchmark passes. After the change, 310 pytest tests passed, including 34 tests for this study, and all four executable benchmarks passed. [Before](results/regression_before.txt) · [After](results/regression_after.txt) · [Dedicated certificate, rollback, support and native tests](results/regression_focused.txt)

## Full numerical grids

~~~sh
python3 -m "$m.ablations" train mesh strict strict_extended stress held long held_dark telescope --workers 3
python3 -m "$m.certificate_calibration" --workers 2
python3 -m "$m.certificate_figures"
python3 -m "$m.ring_grid" core compare policy held late strict --workers 2
python3 -m "$m.ring_grid" threshold large rescue long_threshold --workers 3
python3 -m "$m.ring_grid" refinements tighter_sign off_refine large_low_bond frozen_rates fine_full --workers 3
python3 -m "$m.ring_grid" continue_fixed resolve_sign finish_refinement borderline --workers 2
python3 -m "$m.ring_observer" score --workers 2
python3 -m "$m.ring_observer" certificate --workers 2
python3 -m "$m.ring_frozen"
python3 -m "$m.ring_analysis"
python3 -m "$m.ring_figures"
python3 -m "$m.ring_tables"
python3 -m "$m.error_transport"
python3 -m "$m.ring_telescope"
python3 -m "$m.rational_ring"
python3 -m "$m.rational_figure"
~~~

The coherent study has its own physical preparation and native bounds. Each strict target is a separate experiment. Freeze archived numerical checkpoints before comparing observer variants. The path does not depend on postprocessing.

~~~sh
python3 -m "$m.coherent_replay"
python3 -m "$m.coherent_native" primary coarse restricted refine extend controls metric --workers 2
python3 -m "$m.coherent_native" larger fast_larger n5_tight n6_tight n6_spin invariant conditioned refined_long restricted_long --workers 2
python3 -m "$m.coherent_native" strict_grid --strict .01
python3 -m "$m.coherent_native" strict_grid --strict .001
python3 -m "$m.coherent_native" strict_grid --strict .0001
python3 -m "$m.coherent_certify" --workers 2
python3 -m "$m.coherent_match"
python3 -m "$m.coherent_conditioning"
python3 -m "$m.coherent_reference_extension"
python3 -m "$m.coherent_switch"
python3 -m "$m.coherent_summary"
python3 -m "$m.analysis"
python3 -m "$m.manifest"
~~~

For a selective fresh run, select one exact physical and numerical case from the archive header. For example, the following checks one short Galerkin pump with the strengthened strict bound.

~~~sh
python3 -m "$m.ablations" --workers 1 --refresh --case '{"model":"fermion","n":4,"chi":16,"arm":"S-II-P","variant":"telescope","T":0.008,"mesh":"defect","count":5,"strict":0.0001}'
~~~

The new finite-chain controller uses the original adaptive controller's separated finalization and rank-probe hooks. Default callers retain the existing direct path. Native ring and coherent production drivers persist committed root cores, times, rejected attempts and force or support failure reasons. A resumed fixed-step run retains its source archive and a separate continuation record. Ring archives store only the permitted charge blocks and their virtual labels at each checkpoint. Keeping these lossless binary cores permits a second observer to audit the exact represented amplitudes and trial history. The archives omit Krylov vectors and other intermediate tensors, which the code reconstructs when replaying. The histories include independently scored endpoints from complex or diagonal contractions at their documented costs. The finite-chain ablation files store the complete attempt and score record and can regenerate the numerical roots from their deterministic input parameters. [Ring commands, arguments and special continuations](ring_results.md) · [Coherent commands and matched comparisons](coherent_native.md)

## Checking the deposited files

~~~sh
cd transition_tdvp/root_only_certified
shasum -a 256 -c results/SHA256SUMS
~~~

The archive checker joins the designed finite-chain grid to every finished or censored file. It checks each scored endpoint against its own accumulated density and signed-root bounds, each online strict decision against its time allocation, each rejected ledger against its incoming value, and exact rational results against independently computed finite-ring scores. Coverage counts and maximal observed excesses are recorded. A regression can detect implementation errors; the analytical proof supplies the inequality and the explicitly rational tier supplies roundoff coverage on the small-ring paths. [Validation receipt](results/verification.json) · [Native coherent coverage](results/coherent_coverage.csv) · [Native ring certificate measurements](results/ring_certificate_checks.csv)
