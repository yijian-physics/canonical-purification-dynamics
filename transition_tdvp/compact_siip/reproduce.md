# Reproducing the compact S-II-P benchmarks

Run these commands from the repository root with Python, NumPy, SciPy and pytest available. The figure also requires Matplotlib. Use one BLAS thread per process to match the recorded settings. Host load affects elapsed time and can change whether a wall-budgeted run reaches its horizon.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pkg=transition_tdvp.compact_siip
python3 -m pytest -q transition_tdvp/compact_siip
```

## Run the physical evolution

The common entry point prints the reached time, solver counts and numerical controls. Use `--save-root result.npz` to retain the final physical tensors. The ring starts in its parity-sector state. The two vacuum models start at zero time, perform their finite positive opening, and then evolve the physical root by projected S-II-P.

```sh
python3 -m "$pkg" ring --sites 20 --rate .15 --time 8 --seconds 600
python3 -m "$pkg" pump --sites 64 --rate 1 --time 8 --seconds 1500
python3 -m "$pkg" pump --sites 64 --rate 1 --time 8 --cap 12 --open-at-work-bond \
  --jump-radius 8 --state-cut .00006 --atol .0005 --rtol .0005
python3 -m "$pkg" spin --sites 10 --rate 1 --time 8 --seconds 550
```

## Reproduce the independently scored trajectories

The study commands below enable the signed-root observer. The reported 1% test requires reaching time 8 and staying within 0.01 at every accepted endpoint. The shared CLI above omits scoring. Ring and opening-budget studies write fixed configuration filenames. Pump and spin study tags select the output filename. The following commands regenerate the named journals in [results](results).

### SWSSB ring

Use the same caps and solver tolerances at all four rates for the size-20 comparison. The production adapter uses the `legacy-round` TT-SVD. The `compact` arm uses equivalent packed TT-SVD data and generated the four matched journals plotted in the figure. The last two runs reproduce the larger active and absorbing cases. Their independent observers also consume time and memory. [Ring results and reference costs](ring.md)

```sh
for alpha in .15 .30 .44 .80; do
  python3 -m "$pkg.ring_study" --n 20 --alpha "$alpha" --variant compact
done
python3 -m "$pkg.ring_study" --n 20 --alpha .44 --variant legacy-round
python3 -m "$pkg.ring_study" --n 23 --alpha .80 --variant compact --iterations 64 --rtol .0001
python3 -m "$pkg.ring_study" --n 24 --alpha .15 --variant compact --seconds 500
```

### Fermion pump

The `_replay` journals use the final reusable tangent workspace. The earlier `_positive` journals have the same physical controls and a freshly built tangent train. The off-critical sweep holds the physical fit radius, root/force caps, root tolerance and time control fixed. The scored positive bridge retains the full Gram of a fourth-root factor. Increasing `--seconds` permits a longer wall-clock budget without changing these physical controls. [Pump results, signed capacities and costs](pump.md)

```sh
for n in 8 32 64; do
  python3 -m "$pkg.pump_study" "g1_n${n}_replay" --n "$n" --gamma 1 \
    --cap 16 --radius 6 --state_tol .00001 --atol .0004 --bridge factor --seconds 1500
done
python3 -m "$pkg.pump_study" g0_n8_positive --n 8 --gamma 0 --cap 24 --radius 8 \
  --state_tol .000004 --atol .0002 --bridge factor --seconds 600
python3 -m "$pkg.pump_study" g0_n8_common --n 8 --gamma 0 --cap 24 --radius 8 \
  --state_tol .000015 --atol .0004 --bridge factor --seconds 450
python3 -m "$pkg.pump_study" g0_n12_positive --n 12 --gamma 0 --cap 24 --radius 12 \
  --state_tol .000015 --atol .0004 --bridge factor --seconds 650
```

### S120 spin chain

The first commands reproduce the scored time-8 paths using the additional two-bond allowance at the opening, including original and dephased chains at size 10. The four positional arguments are size, onsite dephasing rate, regular root cap and extra opening allowance. The next commands reproduce the earlier positive opening at the ordinary cap, with a one-bond identity lift. [S120 opening controls and trajectories](spin.md)

```sh
python3 -m "$pkg.opening_budget" 10 0 8 2
python3 -m "$pkg.opening_budget" 10 1 4 2
python3 -m "$pkg.opening_budget" 12 1 4 2
python3 -m "$pkg.opening_budget" 8 0 8 2
python3 -m "$pkg.spin_study" production_g1_n8 --n 8 --gamma 1
python3 -m "$pkg.spin_study" production_g1_n10 --n 10 --gamma 1
python3 -m "$pkg.spin_study" production_g0_n8 --n 8 --gamma 0 --cap 8 --seconds 300
```

## Profile individual kernels and memory

The pump cost command runs both passing 64-site configurations one after the other in fresh processes and records elapsed time, total process CPU time and peak RSS without an observer. The generic study compares two physical force guesses on an exactly solvable chain. The action and source profiles compare contractions on identical checked-in snapshot tensors. They report relative differences, setup time, median CPU and wall time, and traced peak allocation. The pump allocation study measures each force seed and projected source after preparing the frame. The ring study includes end-to-end peak process RSS before and after its observer. Consequently these allocation and RSS columns measure different quantities. [Action profile](results/profile_action.json) · [Source profile](results/profile_source.json) · [Pump allocations](results/pump_allocations.csv)

```sh
python3 -m "$pkg.pump_profiles" cost
python3 -m "$pkg.generic_study"
python3 -m "$pkg.profile"
python3 -m "$pkg.profile" --source
python3 -m "$pkg.ring_kernel_study"
for operation in components allocations opening rank_floor; do
  python3 -m "$pkg.pump_profiles" "$operation"
done
```

The distance profile replays identical root pairs at bonds 24 and 12. An alternate output path preserves the recorded timings. [Recorded distance measurements](results/profile_distance.json)

```sh
python3 -m "$pkg.profile" --distance --output /tmp/siip-distance.json
```

## Run the component ablations

The common controls compare projected actions, fresh versus reused endpoint forces, positivity probes and working force rank under matched outer controls. The pump tests additionally remove the MINRES correction or replace the fitted initial force with the previous stage. The opening studies vary the physical preparation at fixed subsequent dynamics.

```sh
for model in pump spin; do
  for arm in dense real insertions fresh no-probe one-work; do
    python3 -m "$pkg.controls" "$model" "$arm" 8 1
  done
done
for arm in legacy legacy-round compact no-blocks; do
  python3 -m "$pkg.ring_study" --n 14 --alpha .44 --variant "$arm"
done
python3 -m "$pkg.pump_ablation" seed-only 8 1
python3 -m "$pkg.pump_ablation" previous 8 1
python3 -m "$pkg.pump_ablation" seed-only 8 0
python3 -m "$pkg.pump_open_budget" 1
python3 -m "$pkg.pump_open_budget" 0
python3 -m "$pkg.pump_open_budget" 1 --n 64 --cap 12 --radius 8 --rtol .0015 --state-cut .00006 --atol .0005 --seconds 750 --tag efficient64
python3 -m "$pkg.pump_open_budget" 1 --n 64 --cap 12 --radius 8 --rtol .0005 --state-cut .00006 --atol .0005 --seconds 750 --tag cap12_tighter64
python3 -m "$pkg.pump_open_budget" 1 --n 64 --cap 14 --radius 8 --rtol .0015 --state-cut .00006 --atol .0005 --seconds 750 --tag cap14_wide64
python3 -m "$pkg.spin_open_study" --gram --output gram_sweep.json
python3 -m "$pkg.spin_open_study" --output opening_sweep.json
```

## Rebuild the tables and figure

These scripts read the stored journals, check accepted clocks and score maxima, summarize reached horizons, and draw the selected full time-8 trajectories. The pump capacity command also constructs a same-bond approximation of the exact root at each recorded worst endpoint. The study preserves an incomplete trajectory's reached time in the summaries. [Trajectory table](results/trajectories.csv) · [Pump capacity table](results/pump_capacity.csv) · [Signed-error figure](trajectories.png)

```sh
python3 -m "$pkg.pump_profiles" trajectories
python3 -m "$pkg.pump_profiles" capacity
python3 -m "$pkg.summarize"
python3 -m "$pkg.figure"
```

The archived regression covers 621 pytest cases and four executable benchmark checks. The eight short CLI runs also saved and reloaded the physical root, checked its norm, and verified the model parameters and reached time. [Repository regression](results/regression.txt) · [Public entry points](results/entrypoints.json)
