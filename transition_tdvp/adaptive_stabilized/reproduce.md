# Reproduce the adaptive study

Use a Git checkout for the entire repository regression suite, since several historical tests record the revision. Start at the repository root on `research/adaptive-stabilized-cp-tdvp`. The preceding study ends at `5d18f320f8d5c271a0bc647dbb48a449327ea4d9`. The signed low-bond dynamics on unrestricted nearly degenerate roots are sensitive to gauge, library and solver precision. The tables compare deposited data at their stated settings. macOS arm64 runs used Python 3.9.6, NumPy 2.0.2 (Accelerate), SciPy 1.13.1, Matplotlib 3.9.4 and pytest 8.4.2. Time records are per process and include instrumentation where indicated.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/cp-tdvp-matplotlib"
p=transition_tdvp.adaptive_stabilized
out=transition_tdvp/adaptive_stabilized/results

# Independent reference checks and representative old trajectories on the original mesh.
python3 -m transition_tdvp.exact_solver_comparison.references --out "$out/reference_checks.jsonl"
python3 -m "$p.baseline" replay --workers 2
python3 -m "$p.baseline" frozen --workers 2
python3 -m "$p.tangent_preconditioner"
python3 -m "$p.switched_pump"

# General root-only trajectories and offline scoring.
python3 -m "$p.experiments" --workers 4 --redo
python3 -m "$p.witness_study" frozen --workers 2
python3 -m "$p.witness_study" strict --workers 2
python3 -m "$p.plot_witness_study"

# The invariant sweep and the general-operator cross-checks use common physical times.
python3 -m "$p.scan_reference"
python3 -m "$p.scan_runs" --workers 3 --refresh
python3 -m "$p.scan_general" --workers 2 --refresh
python3 -m "$p.scan_analysis"

python3 -m "$p.opening_support"
python3 -m "$p.plot_accuracy"
python3 -m "$p.audit"
python3 -m "$p.tables"
python3 -m "$p.regression"
python3 -m pytest -q transition_tdvp galerkin_sylvester_tdvp/tests/test_frame.py galerkin_sylvester_tdvp/tests/test_solver.py
~~~

`experiments` accepts case names, so a single principal case can be rerun with `python3 -m "$p.experiments" s120_pcg --workers 1 --redo`. Without `--redo` it resumes from complete per-case gzip files. Completed cases are atomically renamed. The scan drivers likewise reuse complete per-case files unless given `--refresh`. For a clean reproduction, run these commands in a scratch checkout of the pinned revision.

The primary CSV distinguishes requested and attained time. For a censored case, `final_cp` is empty and `cp_error` is measured at the **last accepted** state. Different runs have different adaptive internal times. `max_observed_cp` is the peak over attained requested times and `max_accepted_cp` includes every accepted internal checkpoint for these general-operator experiments. In a trial record, `paths` contains the coarse trial followed by both fine trials when completed. Only the two fine intervals were applied on a successful adaptive comparison. A failed candidate may have a recorded score in the strict hybrid data. Its `accepted` flag determines whether it advanced the checkpoint.

[All general-method endpoints](results/root_endpoints.csv) · [Root-only trial records](results/root_trials/) · [Scan protocols and thresholds](scan.md) · [Strict hybrid endpoints](results/strict_summary.jsonl) · [Run manifest](results/manifest.jsonl) · [Test output](results/validation.txt)
