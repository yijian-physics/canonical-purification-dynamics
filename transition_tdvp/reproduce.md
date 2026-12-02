# Reproduce the transition tests

Run from the root of the repository on the research branch. It builds on the existing Galerkin tangent frame at commit `23fbd4c`. The upstream Method A overview has the same Git blob as the copy on this branch. The measurements were generated with Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1 and Matplotlib 3.9.4 on arm64 macOS. Pytest 8.4.2 was used for validation. Low-rank SVD choices and the onset of a sign change can depend on the numerical library near a degeneracy.

## Use the solvers

The finite-chain driver below starts at the pure input, detects an opening, and applies a finite-channel bridge from the current root. The returned history includes force residuals, iteration-limit flags, opening confirmations and witness distances. The small-system driver continues through finite flagged updates to measure their effects.

```python
from transition_tdvp.coherent import make_fermion
from transition_tdvp.evolution import Settings, evolve

model = make_fermion(4)
for method in ("A", "I", "II"):
    root, history = evolve(model, [0., .001, .002, .003],
                           Settings(method, chi=16, rtol=1e-7, maxiter=240))
    print(method, history[-1]["time"], history[-1]["witness"])
```

To continue a piecewise path, call `advance_root(model_for_interval, X, H, dt, settings)` and carry its returned root and factor into the next interval. Each generator receives the square of its current stage root. A rank event at a later time follows the same rule as at startup. The original Method A uses its marginal-product preconditioner at every smooth stage and constructs an event-local witness when necessary.

For MPO inputs use `physical_mpo.projected_interval` for II or `physical_mpo.davidson_interval` for I. Both advance an `MPOCheckpoint(time, root, witness)` and accept an optional opening provider that checks both force stages. Supply `opening=finite_chain_opening(model)` for the common finite-chain treatment or a support check for the particular physical generator. A failed smooth solve returns the incoming checkpoint and the force diagnostics. II checks convergence of the projected problem and also records the ambient residual. The 32-site projected regression uses an invariant support and disables dense export for the entire smooth step and witness update. The eight-site Davidson walker also has an invariant sector. [MPO entry points](physical_mpo.py) · [Example](physical_mpo_check.py) · [MPO step tests](tests/test_physical_mpo.py) · [Opening tests](tests/test_rank_opening.py)

## Run the experiments

The example commands write separate reproduction outputs. Compare numerics with the committed results directory. Wall time is per run and depends on the host and concurrent workers. The table and discussion use measured accuracy and counts of solver iterations.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=run_outputs/transition_tdvp
mkdir -p "$out"
python3 -m pytest -q transition_tdvp galerkin_sylvester_tdvp/tests/test_frame.py galerkin_sylvester_tdvp/tests/test_solver.py

for group in swssb coherent onset swssb_size swssb_size_controls
do
  python3 -m transition_tdvp.benchmarks "$group" "$out/$group.jsonl" --workers 2
done
python3 -m transition_tdvp.swssb_relaxation "$out/swssb_relaxation.jsonl" --workers 2
python3 -m transition_tdvp.swssb_relaxation "$out/swssb_relaxation_controls.jsonl" --workers 2 --controls
python3 -m transition_tdvp.coherent_sizes "$out/coherent_size.jsonl"
python3 -m transition_tdvp.auxiliary_spin_runs "$out/auxiliary_spin.jsonl"
python3 -m transition_tdvp.continuous "$out/continuous.jsonl"
python3 -m transition_tdvp.continuous_controls "$out/continuous_controls.jsonl" --workers 2
python3 -m transition_tdvp.davidson_mpo_check "$out/davidson_mpo.jsonl"
python3 -m transition_tdvp.physical_mpo_check "$out/physical_mpo.json"
python3 -m transition_tdvp.swssb_stationary_scan --output "$out/swssb_stationary.csv"
python3 -m transition_tdvp.coherent_reference "$out/coherent_reference.csv"
python3 -m transition_tdvp.plot_results
```

The plotting command uses the committed result files and writes the figure beside them. The primary grids vary bond, physical step size, solver tolerance and iteration budget. The single-seed continuous runs use a geometric physical-time mesh from 0.001 to 0.5. Each isolated positive-time window instead starts with a fresh seed from the common input. Native spin sizes count qubits. Each complete cell contains one physical and one auxiliary qubit. For S120 the reference is an interval of the infinite chain. The open-chain fermion size runs and the separate infinite-chain CMI references have different boundaries.

## Interpret the numerical records

- `cp_error` is the Frobenius distance to the independent positive root. `density_error` compares the represented physical state to the independent density. `negative_root_norm` measures the Frobenius norm of the negative part of the Hermitian component of the actual stored amplitude.
- `chi_error_floor` is the maximum omitted Schmidt-tail norm across cuts at the stored bond cap. A zero tail is compatible with time error, Sylvester-solve error, or choosing an incorrect root.
- `observed.cmi` and `reference.cmi` are in nats. Width keys are strings. The SWSSB widths count sites on each side of the center with the entire complement retained. The coherent models use single-site or single-cell ends and a centered buffer.
- `history[].force` holds the smooth midpoint force diagnostics. A and I report the ambient Sylvester residual and incompatible kernel forcing. II reports both projected and ambient residuals. Finite-chain trajectories continue after a flagged finite iterate so the endpoint effect can be measured. Iteration totals count the retained smooth stages. At a midpoint-triggered event the discarded trial can also have used a first-stage solve.
- `witness_distance` measures proximity to $HH^\dagger$. I’s recorded linear witness solves use the same Davidson preconditioner setting as its forces. Turning off preconditioning is an ablation for both equations.
- `opening_checks` records triggered probes and confirmation at the incoming root. An `opening` field marks an actual channel event. Window preparation from zero to a positive starting time is recorded separately from the requested midpoint intervals.
- A missed residual tolerance, a positivity alarm and an inaccurate physical observable are distinct outcomes. Runs with the bridge disabled deliberately test the singular force equation. Wall time includes stage solves and monitoring and varies with the numerical environment. [Measurement files](results/)
