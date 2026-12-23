# Reproduce the SWSSB conditional-lift experiments

Run from the repository root on `research/swssb-conditional-unitary-lift`, based on commit `8c594c91` of `research/general-offcritical-siip`. The measured environment used Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, and an arm64 Mac. The local lift with the Poisson clock requires NumPy. SciPy supplies the independent observers, Padé exponential, and reference implementations. Matplotlib draws the figures. The continuous-time large-ring sampler compiles the included C source with a C compiler. Results folders are local. No service or external reference dataset is required.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/swssb-mpl"
pkg=transition_tdvp.swssb_conditional
python3 -m pytest -q transition_tdvp/swssb_conditional
python3 -m transition_tdvp.adaptive_stabilized.regression
(cd transition_tdvp/swssb_conditional && shasum -a 256 --quiet -c results/SHA256SUMS)
```

[Regression output](results/regression.txt) records the test counts and executable checks on the published implementation. The checksum manifest covers the package source, report, figures and archived data.

## Evolve just the signed root

The production entry point takes ring size, physical rate, preparation, left and right buffer widths, and regular bond. It never constructs a global wavefunction, density or reference on the moving layout. The optional NPZ output records the final tensors and their physical site order. The default cut follows the archived fixed-cut sweep. With physical-order storage, `--seam-policy minimum` chooses the sequence of valid storage cuts with the fewest boundary moves. The `contracted` layout uses the factored wide-window kernel. Use the measured profiles to select controls for a new run.

```sh
python3 -m "$pkg" 12 .05 uniform 4 2 12 --dt .25 --time 8 --layout moving --out "${TMPDIR:-/tmp}/swssb-final.npz"
```

## An absorbing-phase trajectory

This command replays the measured 12-site, 1% run. The two integers following the preparation are the left and right buffer widths. The final integer is the regular spatial bond cap. The trajectory starts from the uniform odd ensemble. Signed scores are computed against the continuous-time generator at every endpoint, including during the initial transient. The optional split observer measures the product-formula error separately.

```sh
python3 -m "$pkg.trajectory" 12 .05 uniform 4 2 12 --dt .25 --layout moving --clock poisson --split
python3 -m "$pkg.baseline" siip 12 .05 uniform 12 --atol .003
python3 -m "$pkg.baseline" original 8 .05 pairs 16
python3 -m "$pkg.adaptive" 12 .05 uniform 20 4 .003 loss --backend tensor --policy sweep
```

## Reproduce the 32-site time-8 result

The first command evolves the changing odd-sector amplitude, increases the buffer and bond at time 2, and saves every endpoint. The second evolves the independent linear population reference and scores the saved signed amplitudes. The full replay additionally compares the early prefix with the fixed-width run and repeats the measurements with different reference caps and steps.

```sh
rundir="${TMPDIR:-/tmp}/swssb-staged-example"
python3 -m "$pkg.asymmetric_scaling" "$rundir" --n 32 --alpha .05 --prep uniform \
  --left 7 --right 3 --cap 32 --dt .25 --horizon 8 --layout stream --seam-factor 2 \
  --switch 2 --late-left 8 --late-right 4 --late-cap 48
python3 -m "$pkg.scaling_reference" 32 .05 uniform 72 .015625 8 "$rundir" --samples 16384
```

## Browse and recreate a measured configuration

[Finite summary](results/finite_summary.csv) lists the profile name and measured error and cost. [Matched comparisons](results/matched.csv) lists the fastest **observed** passing profile and, separately, the smallest measured window and then lowest bond passing each target. A missing passing profile denotes the outcome of the specified search. Open [compressed finite journals](results/finite_trajectories.jsonl.gz) using the command below. Each record contains its configuration, all signed observations and original filename. The unpacked per-run files written when replaying are ignored locally to avoid storing two copies.

```sh
profile=trajectory_tensor_uniform_n12_a0.05_b4-2_c12_dt0.25_t8_moving_poisson.json.gz
python3 -m "$pkg.ledger" show "$profile"
python3 -m "$pkg.ledger" commands "$profile"
python3 -m "$pkg.ledger" commands > "${TMPDIR:-/tmp}/swssb-finite.sh"
# Run the full finite trajectory matrix if desired.
sh "${TMPDIR:-/tmp}/swssb-finite.sh"
python3 -m "$pkg.ledger" pack
python3 -m "$pkg.figure"
python3 -m "$pkg.relaxation"
python3 -m "$pkg.representation" 16
python3 -m "$pkg.representation" 20 --rates .05 .15
```

The table builder validates the physical clocks and recomputes each reported peak. It classifies a pass only if the run reached its specified horizon. The small dense, adaptive and oracle controls are labeled in the tables. In the signed dense controls the only evolving algorithmic state is the amplitude. Dense observation and the independent oracle trajectories have exponential size cost.

## Timing and memory

```sh
python3 -m "$pkg.cost" --profiles cost_profiles.json --repeats 3
python3 -m "$pkg.cost" --profiles directional_cost_profiles.json --repeats 3
python3 -m "$pkg.cost" --profiles scaling_prefix_cost_profiles.json --repeats 3
```

These commands read the pinned **scored** profiles in the results folder and launch one fresh child process per profile and repetition. Each child verifies the original step and gate or MINRES-action counts. CPU and wall times start after library imports and before state initialization. Peak RSS includes imports and execution. The medians exclude trajectory snapshots and reference scoring. The finite sweep's per-configuration wall/CPU and peak RSS include trajectory snapshot retention. A dense observer may independently dominate time or memory.

## Support, CMI and optimal gates

```sh
python3 -m "$pkg.locality" 8 10 14 16 18
python3 -m "$pkg.locality" 10 --exposures .03125 .25
python3 -m "$pkg.locality_analysis"
python3 -m "$pkg.length"
```

The [exact-locality study](locality.md) gives the complete commands for optimal supported unitaries, the original Procrustes and the long-time oracle controls. The [directional and layout study](windows.md) gives the exact left/right scans and the tensor implementation ablations. The [directional CMI comparison](directional_cmi.md) gives the commands joining local scores with directional trajectories. The [finite-collar study](collar_scaling.md) gives the independent large-ring measurement and bias controls.

## Larger trajectories and independent observers

[Large-ring study](scaling.md) gives the analytic stationary case, physical rejection tests, signed importance sampler, reference refinements and individual failure reasons. The command emitter constructs the replay in dependency order, including intermediate root and physical TT snapshots. Use a scratch folder with space for the larger references. The archived JSON and CSV receipts include their sample counts, seeds, widths, caps, dynamic range, observation times and resource scopes. Observer snapshots can be regenerated on demand.

```sh
python3 -m "$pkg.scaling_replay" --work "${TMPDIR:-/tmp}/swssb-replay" > "${TMPDIR:-/tmp}/swssb-large.sh"
sh "${TMPDIR:-/tmp}/swssb-large.sh"
python3 -m "$pkg.scaling_ledger"
```

A zero count-based lower bound leaves global signed error unresolved. The global sampling intervals apply to an approximate positive population law reconstructed from a separately evolved train. Time-step and bond refinements estimate its systematic error separately. Re-running this stochastic observer with more samples can change values within its reported uncertainty.
