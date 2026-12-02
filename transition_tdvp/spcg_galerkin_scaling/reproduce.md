# Reproducing the study

The base is `48b9ca200883e5cb284f910e9c44ef4bbfbbdd54`. The upstream transition branch was at `5d18f320f8d5c271a0bc647dbb48a449327ea4d9`, an ancestor of the base, when this study started. All commands below run from the repository root. The historical replay and some tests need the checkout's Git metadata.

~~~bash
git clone --branch research/spcg-galerkin-transition-scaling https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics.git
cd canonical-purification-dynamics
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==2.0.2 scipy==1.13.1 matplotlib==3.9.4 pytest
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
m=transition_tdvp.spcg_galerkin_scaling
~~~

Measurements here used Python 3.9.6 on Apple arm64. Individual jobs used one BLAS thread. Multiple independent cases ran concurrently. Wall times and peak working bonds are attached to their cases. Memory grows exponentially in the explicit population tier, the dense coherent root observer, and dense projected verification. The 32-site ring evolution and its stochastic-series observer use tensor contractions throughout. [Environment](results/environment.json) · [Tensor-run resource table](results/tensor_summary.csv) · [Isolated ring memory checks](results/ring/resource_checks.jsonl)

## Smoke tests, failed-case replay and individual figures

~~~bash
python3 -m pytest -q transition_tdvp/spcg_galerkin_scaling
python3 -m "$m.general" --workers 1 --refresh --case '{"model":"s120","n":4,"chi":4,"arm":"S-II-P"}'
python3 -m "$m.general" --workers 1 --refresh --case '{"model":"fermion","n":4,"chi":8,"arm":"S-II-P","mesh":"adaptive"}'
python3 -m "$m.ring_runs" smoke --workers 1 --refresh
python3 -m "$m.tensor_runs" --model swssb --n 6 --arm S-PCG S-II-P --chi 4
python3 -m "$m.figures"
python3 -m "$m.plot_frozen"
python3 -m "$m.ring_figures"
python3 -m "$m.plot_tensor"
~~~

The second fermion command exercises a retained failed preparation. `--refresh` explicitly reruns cases in an existing checkout and replaces the corresponding local archive. Without it, the general and ring grid drivers skip existing archives. Use a separate clone for remeasurement. Commercial BLAS implementations, near-cutoff eigenvalues and scheduling can change which internal adaptive attempts are accepted. Compare attained physical times, errors, and the recorded guard reasons. Every raw archive has model settings at its head. The manifest includes commands for single-case replays and SHA-256 file hashes, including failures. [Manifest](results/manifest.jsonl)

## Numerical data and full study

~~~bash
python3 -m "$m.replay"
python3 -m "$m.general" primary controls adaptive sensitivity size ring validation extra force_validation precision full_validation --workers 3 --refresh
python3 -m "$m.coherent_reference"
python3 -m "$m.coherent_checks" overlaps
python3 -m "$m.coherent_checks" resets
python3 -m "$m.representation"
python3 -m "$m.large_observers" gaussian
python3 -m "$m.large_observers" spin
python3 -m "$m.frozen_comparison" --group all --workers 2 --refresh
python3 -m "$m.frozen_native"
python3 -m "$m.projection_controls"
python3 -m "$m.ring_reference" --workers 2
python3 -m "$m.ring_checks"
python3 -m "$m.ring_runs" smoke fixed small medium large extend upper late refine holdout cold --workers 2 --refresh
python3 -m "$m.ring_verify" --workers 2
python3 -m "$m.ring_controls" --workers 2
python3 -m "$m.ring_resets" --workers 2
python3 -m "$m.ring_resources"
python3 -m "$m.ring_analysis"
python3 -m "$m.ring_trends"
python3 -m "$m.ring_quantum_cross"
~~~

The verified-complete-frame coherent controls use the full_validation group. The native tensor grid includes separate controls for the initial support certificate, working bonds, witness method and reference accuracy. Its per-case command column reconstructs each raw case. Large optional branches of the grids can occupy a workstation for hours. The near-singular five-site exploratory validation using an uncertified range has a 50,000-matvec ceiling checked after each attempted interval. That guard applies to this identified additional case. The complete-frame validation route avoids its unresolved range when the tangent spans all Hermitian matrices. The individual grid commands and accuracy tiers are described in the [frozen study](frozen_solvers.md), [ring study](ring_study.md) and [tensor study](tensor_tier.md).

~~~bash
python3 -m "$m.tensor_summary"
python3 -m "$m.analysis"
python3 -m "$m.growth"
python3 -m "$m.figures"
python3 -m "$m.plot_frozen"
python3 -m "$m.ring_figures"
python3 -m "$m.plot_tensor"
python3 -m "$m.manifest"
python3 -m "$m.verify"
python3 -m transition_tdvp.adaptive_stabilized.regression
~~~

The study places raw general trajectories under `results/general/`, tensor trajectories under `results/tensor/`, diagonal population trajectories under `results/ring/runs/`, and independent ring references under `results/ring/references/`. The general archive stores accepted, rejected, and budget-exhausted attempts. Final-time errors are empty for censored runs. A comparison through a shorter attained time must use the recorded prefix. Gaussian and spin reference-only results have separate files. Their size limits indicate the observer's reach.

The tensor summary may recompute a verified independent reference. Uniformization depth and TT work scale with $Nt$, the accuracy target and retained bond. To reproduce a plot from a published checkout the deposited tidy tables suffice. To check artifact integrity, read each manifest line and compare its `sha256` to the bytes of `path` relative to this study directory. Independent reruns may have different elapsed times, gzip timestamps and hashes.

A clean Git checkout at data revision [6b13660](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/6b1366009ad77edda786cf6d11c0344abab8e299) passed 276 pytest cases and 4 executable benchmarks. The integrity checker also tested every manifest hash, censoring fields, relative documentation links and plot files. [Test transcript](results/regression.txt) · [Integrity results](results/verification.json)
