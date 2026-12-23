# CMI loss and tensor complexity

[Study report](REPORT.md) · [Plan](PLAN.md) · [Dense extensions](EXTENSION.md) · [Strong coupling](FIELD.md) · [Retries](RETRIES.md) · [Environment and seeds](environment.json) · [Source hashes](frozen.sha256)

The full-history fetch of `research/adaptive-local-unitary-lift` resolved to `65816360f348793b0156eade7306a04618a1b2dd`. We retained a clean detached checkout there. No changes to either solver or earlier archives. Before the new campaign the reviewed manifests, 250 tests and the three earlier audits passed. The calibration recomputed the published early 5+5 optimum and fit from scratch. All data below are fresh. The expanded suite passed 278 tests.

## Distributed results

Use a full Git checkout, Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4 and pytest 8.4.2. Measurements used arm64 macOS 26.5.1, double precision and a 2048 MiB process high-water guard on solver campaigns. Use one BLAS thread. Commands run from the repository root with assertions enabled.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d)"
export XDG_CACHE_HOME="$MPLCONFIGDIR"
D=transition_tdvp/cmi_loss_complexity
d=transition_tdvp.cmi_loss_complexity
shasum -a 256 -c "$D/frozen.sha256"
python3 -m pytest -q -p no:cacheprovider transition_tdvp/loss_siip transition_tdvp/compact_siip transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip transition_tdvp/scaling_adaptive_siip transition_tdvp/rank_controlled_siip transition_tdvp/adaptive_local_lift "$D"
python3 -m "$d.audit"
python3 -m "$d.analysis"
python3 -m "$d.figures"
```

The combined audit checks inventories, accepted prefixes, margins, policy and source identities, input digests, locality, pass decisions and invariants. It regenerates summary tables and runs the independent bridge, trajectory, step refinement, strong-coupling and scramble audits. It also repeats the critical span calculation. Most stored histories contain distances and tensor digests. Replay is necessary for the full tensors. The audit expects the distributed inventory. Other hosts can have different timings, stop positions, floating-point ranks or SVD gauges.

For the baseline alone run the same pytest command without its last argument, check [the previous manifests](../adaptive_local_lift/README.md#verify-the-distributed-results), then run the following archive checks.

```sh
shasum -a 256 -c transition_tdvp/rank_controlled_siip/frozen.sha256
python3 -m transition_tdvp.scaling_adaptive_siip.audit
python3 -m transition_tdvp.rank_controlled_siip.audit
python3 -m transition_tdvp.adaptive_local_lift.audit
```

## Fresh, resumable measurements

Use a disposable checkout and the environment above. An atomic file per completed interior row in `raw/` enables resumption. Run the main commands again to skip completed rows. The compressed [interior archive](interior.jsonl.gz) retains every field, including all individual solver calls and proposal metadata. The pack step checks the complete inventory before replacing the archive. Leave `stops.txt` unchanged to replay this host's matched extensions. The original nine-site expansion and retry shards ran concurrently with other workers. They can also run sequentially. The nine-site campaign dominates cost.

```sh
python3 -m pytest -q -p no:cacheprovider "$D/interior_test.py" -k reproduce
for n in 5 7 9
do
    python3 -Bu -m "$d.interior" "$n"
done
for i in 0 1
do
    python3 -Bu -m "$d.extend" "$i"
done
python3 -Bu -m "$d.dimer"
python3 -Bu -m "$d.refine"
python3 -Bu -m "$d.eleven"
python3 -Bu -m "$d.field"
for i in 0 1 2
do
    python3 -Bu -m "$d.retry" "$i"
done
python3 -Bu -m "$d.tails"
python3 -m "$d.audit" --pack --interior
python3 -Bu -m "$d.conditioning"
python3 -m "$d.analysis"
python3 -m "$d.figures"
```

For a newly selected set of retries use `python3 -m "$d.retry" select` before the retry loop in a fresh campaign. Keep this inventory distinct from the published list. Large timing differences may leave a prediction fold without completed observations. Each companion campaign has independent source and seed checks and exact fresh commands.

* [Two-copy bridge](joins/README.md#reproduction) includes orbit-disabled runs and alternating repeats.
* [Connected and shared trajectories](trajectory/README.md#accounting-and-replay) include independent spin and bath prefixes. Also run [the two additional corners](trajectory/README.md#two-additional-connected-physical-corners) with dense untruncated replay.
* [Fixed-loss circuits](scramble/README.md#replay) include the SWAP, nested sequences and fresh depth-pair repeats.

## Reading the records

[Inventory](inventory.csv) enumerates the requested p grid and early controls at each tested size, retaining unrun cells. [Probes](probes.csv) has one row per interior attempt. [Gates](gates.csv.gz) has multiple local policies per probe. [Coverage](coverage.csv) includes the original runs and separate retry and supplemental categories. Outcomes are fractions, timings seconds and RSS MiB. All `main` rows use the requested physical parameters. The main statistical comparison uses only 5, 7 and 9 sites, where all 192 primary inputs per size were attempted. `extra` is the interacting 11-site extension. `refined` scans threshold regions. `field`, `late` and `short` are supplementary. `schedule` uses the original physical bath probability. `early` has the fixed early clocks. `retry` is the separate 16 s attempt. A blank final ranked score indicates no complete result. Partial errors and reasons are retained in the archive.

The physical input MPO is shared and hashed before either isolated update. `prep` includes its construction and conversion. A cached continuous density can be reused within a worker. `ranked_total` and the gate table's `total` charge the observed preparation and the individual update. These isolated preparation costs cannot substitute for an independent evolution. Observers, including extra Ritz and tail calculations, are outside the solver timers. Process peaks are cumulative across a worker and include observation. Use the dedicated fresh pairs for timing ratios. For connected clocks see [standalone and amortized accounting](trajectory/README.md#accounting-and-replay).

The lift record includes the charged union `r`, chosen region, active and largest proposed widths, number of fits, gate rank, checks, gap, discard, displacement and depth. Each `queries` list records every attempted region and reason. The post-cut marginal check is `post_check` and the signed distance is `post`. The inclusive fit timer can overlap other components. Fixed controls use the same kernels with forced windows, capped at N−1. On five sites 4/6 becomes 4/4. On seven sites 6/8 becomes 6/6. The independent gate is renewed directly from the exact marginal. The numerical gate is separately tested on that same exact root.

Ranked fields include accepted times, status, algorithm and actual linear kernels, projected dimension, peak stored and working ranks, velocity bond, iterations, unshifted residuals, retries and timed operator calls. `input` on a stopped attempt means only its input was accepted. Kernel details and counters still include failed work. `root`, `output`, `update` and `velocity` in probes are maximum necessary cut ranks at relative 1% tail. They do not certify that a sequential truncation succeeds. The differential observer solves in the input eigenbasis on denominators above $10^{-7}$ times the largest. It records omitted source norm, and `condition` is the retained denominator ratio. A separate 12-vector, fully reorthogonalized Krylov projection at the first midpoint trial estimates the spread of positive Ritz values with the same relative threshold. This finite estimate is sensitive to support and starting vector. See [nine-site Ritz data](conditioning.csv) and the small-size embedded `projected` records. These estimates do not bound the true condition number.

## Reference checks

The primary observer exponentiates the physical generator in the reachable sector through nine sites and computes the principal root of the physical mixture. The uncoupled density also has a dimer construction. [Tests](interior_test.py) compare representations at the same probes, couplings and probabilities.

For larger uncoupled states [dimer.py](dimer.py) applies the binary difference isometry to independent edge dimers. The XX probe flips one edge. Only its cell changes. For entropy of the complement of the two removed physical sites, exterior words label all edge bits except the central one. The partial trace equates the two adjacent differences across bra and ket, involving just the two neighboring cells. Untouched cell entropies cancel against the total entropy. A five-spin reduction gives that difference. Exterior QR factors are identical for both roots on the retained block. Exact support optimization thus uses common exterior bases, including both virtual indices. The continuous bath mix and all probe exposures are implemented at their actual probabilities.

For [eleven interacting spins](eleven.py) the independent density uses the reviewed exchange sectors and a new Taylor degree for each V and time. With $m$ cells the generator norm is bounded by $m\|\mathcal L_\mathrm{cell}\|_2+2|V|(m-1)$. Use slices of scaled length at most two and contractivity to bound the local remainder by $a^{k+1}/(k+1)!$. For $s$ slices and local remainder $e$ use $se\exp(se)$. Compare against a separate Chebyshev expansion. Apply the actual bath mixture in cell coordinates, expand the density into **all** physical parity-sector entries and redo the principal square root after the probe, which can break exchange symmetry. Add $\sqrt{2^m\,se\exp(se)+\mathrm{negative\ mass}}$ to the guard. The common input export error is measured directly. Before normalizing any gate output, the input norm-squared deficit agrees with the squared orthogonal export error. No state submitted for scoring is repaired. The analytical truncation margin and the floating-point guard do not constitute interval arithmetic.
