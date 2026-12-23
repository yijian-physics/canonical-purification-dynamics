# Tracking weak dissipation over 75 sweeps

For the nine-spin test at $p=7.5\times10^{-6}$, both residual-based methods stay within 1% of the positive principal root at every one of 374 events. Dropping all 300 baths while retaining all 74 kicks misses by more than 1% at both couplings.

| V | Omit baths, final | Lift peak | S-II-P peak | Lift CPU | S-II-P CPU |
|---:|---:|---:|---:|---:|---:|
| 0 | 1.5247% | 0.0732% | 0.1425% | 144.0 s | 76.0 s |
| 0.5 | 1.3294% | 0.0719% | 0.1162% | 260.1 s | 79.6 s |

The lift achieved lower peak error. Projected S-II-P reached the target sooner in the median of three trials. No accepted weak-bath lift needed more than seven spins. Strong-bath runs used whole-chain gates. **The new nine-spin solver uses dense working arrays and a compressed two-block state.** Larger systems revert to the inherited spatial algorithms. This experiment does not establish efficient scaling of residual feedback.

- Read the [research report](REPORT.md), [nine-page comparison](figures/comparison.pdf) and [checked tables](TABLES.md).
- Inspect [algorithms and objective](METHODS.md), [baseline replays](OLD.md), [unitary support diagnostics](CIRCUIT.md) and [independent observers](OBSERVER.md).
- See the [reproduction guide](REPRODUCE.md), [frozen plan](data/plan.json), [streaming plan](data/streaming_plan.json) and [file checksums](SHA256SUMS).
- Download [event histories](data/events.csv.gz), [run outcomes](data/results.csv), [timing distributions](data/timings.csv), [CMI by schedule](data/cmi.csv) and [matched physical groups](data/observe_groups.csv).

From the repository root, run `bash transition_tdvp/residual_adaptive/reproduce.sh check`. The [reviewed study](../adaptive_bond_scaling/REPORT.md) and its entry points remain intact.
