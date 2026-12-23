# Cross-family transfer controls

[Physical adapters](channels.py) · [Independent observers](observer.py) · [First-pass measurements](run.py) · [Audit](audit.py) · [Results](results.csv) · [Raw measurements](data/)

## Matching the inputs

The six direct and 22 larger rows use the reviewed [input constructors and clocks](../../adaptive_spatial_siip/transfer_runs.py). Each method receives the same paired physical amplitude. We hash its tensors and the complete generator together before evolution, check the input remains unchanged, check the clock list and cross-match independent processes. Thermal rows 15 and 16 are the same 16-site input. The production lift consumes only the numerical state and local physical operations. The physical generator MPO is constructed on both sides for identity verification and charged even though the lift only needs the elementary maps.

* **SWSSB** uses every periodic triple. Exponentiating the classical reset minus identity gives the diagonal action, and the no-event weight multiplies the off-diagonal blocks of the active words. All exterior coherences of spectators are preserved by the event. A symmetric forward/reverse sweep approximates each physical interval. The last two triples wrap around the ring. Their paired sites are brought into cyclic order with adjacent paired swaps, then restored. These are local fits in **ring geometry**. The open-chain transport cost grows with size. The raw records charge the extra swaps, including their separate SVD losses. The reference propagates complete word probabilities offline and scores off-diagonal leakage of the full amplitude. Global parity is neither measured nor supplied to the fit.
* **S120** uses all onsite terms first, then all neighboring jumps in the supplied basis. Each channel is a finite Schur multiplier. These physical terms commute. Individual unitary fits can still depend on their order. The observer computes each physical prefix separately and diagonalizes the complement-even and complement-odd blocks of the exact physical density. It checks complete clock endpoints with the reviewed unsplit observer.
* **Fermion pump** uses both branches of each finite gain channel with the spatial Jordan–Wigner sign. A parity string outside the fitting region cancels under the partial trace in the gain Kraus term. The sign **inside** the fit remains necessary. No occupation chart or Gaussian property of the evolving numerical state is assumed. On six sites the observer constructs each full Fock creation string independently. At larger sizes the offline observer propagates a hole matrix through the actual split sequence. It exports the principal root with a discarded-weight radius at cap 24, then 48 and the reviewed observer cap as needed to resolve a threshold. The unsplit observer is evaluated separately. All distance tests use ordinary paired order, with no phase or gauge choice.

[Tests](transfer_test.py) differentiate the finite split maps on complex mixed inputs and compare to the reviewed generator MPO. They also check the paired seam permutations, signs inside a finite marginal, exact small-chain split roots, consistency of the Gaussian and full Fock observers and sensitivity to an overall sign.

## Reading the records

`ranked` uses the pinned [ranked solver](../../compact_siip/ranked.py) through the `new` arm of the reviewed driver. `old` is the original connected polar fit at active/fit ceilings 4/6 and cap 32. On six sites it uses 4/5 to retain proper fitting windows. `new` is the first frozen adaptive policy. The input time, complete clocks and accepted channel prefixes all count. Split errors for the lifts reference the product of exact physical maps evolved continuously from the true preparation. No split layer is restarted from an unsplit target or from an approximate checkpoint. At every complete clock we also check the actual unsplit reference, so a pass cannot hide accumulated splitting error.

All errors in the machine tables are fractions. For each raw signed Frobenius distance $e$ the upper score adds the observer radius and $2\times10^{-6}$. The lower score subtracts both. `outcome` records an established accuracy loss if any lower score reaches .01, even if the solver also timed out. `status` retains the stopping reason independently. `through` is the last consecutively verified mandatory clock. `worst_t` for a channel prefix labels the interval's target clock. `worst_i` is the zero-based channel number within that interval. `time` includes preparation, conversion, generator setup, fitting, rejected work, routing, splitting, normalization and checkpoint copies. `observer` is separate. Deadlines follow the reviewed driver and apply to evolution, with checks between operations. RSS in the lift rows includes the interleaved independent observer. Reviewed RSS is measured before independent scoring. All times are single measurements under shared host load.

## Historical dephasing control

The [published dephased S120 run](../../local_lift_comparison/spin.md) starts at a pure product at zero and uses 19 intervals through 8. This differs from the reviewed transfer row 14, which supplies the same precomputed finite opening to each method at .01 and uses 65 intervals. The [separate historical replay](historical.py) uses only the old time mesh. It reproduces the published cap-four result at 0.66380% guarded peak. The corresponding cap-32 result is 0.66787%. The unchanged ranked continuation on the pure time-zero input stops at step underflow, and its reviewed positive-time opening succeeds. No synthetic opening is inserted into the historical replay.

The first adaptive policy loses accuracy on this example, reaching 1.67698% at .583319, and misses the dephased transfer at 1.56703%. It also misses fair S120 on eight and ten sites. To separate the causes, [the intervention](diagnose.py) replays the earlier adaptive trajectory up to the same tensor digest and branches there. [Every branch output](diagnose.csv) is scored against its actual physical prefix. The controls are retrospective and do not count as complete trajectories.

| Common input and tested interval | Adaptive repeat | Strict cut | Fixed 4/6 | Fixed 4/6 and strict cut |
|---|---:|---:|---:|---:|
| Historical 10, .458340 to .583319 | 1.67698% | 1.67699% | .42866% | .42866% |
| Fair 8, .875 to 1 | 1.02681% | 1.02681% | .85234% | .85234% |

Changing the numerical cut to zero had little effect at these checkpoints. Wider fits and gates helped. On the first failing dephased transfer prefix the small proposal had a marginal check of $4.87\times10^{-7}$ but a polar residual of .00180. On fair ten sites the local action was almost stationary on a one-site proposal while the residual was .00125. Both residuals fell below the first policy's .002 threshold. The subsequent [threshold pilots](calibration/) tested three stricter settings on four affected inputs. They score complete clocks only, including the dephased transfer through 1. These calibration records never earn a pass.
## Revised policy and final results

The [second freeze](../REVISION.md) uses a local mixedness test. `revised` chooses 4/6 on every gate of the three previously passing scaled spin examples. On those runs the first policy had tried progressively cheaper fits even in a regime where a single cheap action could be biased. The mixedness rule keeps the original local support and the revised tensor operations on those inputs. These are regression checks on known examples. The [main study](../REPORT.md) separately tests the fresh rotated holdout.

| Family and transfer size | Ranked | Original 4/6 | First adaptive | Revised adaptive |
|---|---:|---:|---:|---:|
| All direct, 6 sites | 6/6 | 0/6 | 0/6 | 0/6 |
| SWSSB, 16 sites | 4/5 | 0/5 | 0/5 | 0/5 |
| S120, 8 and 10 sites | 8/10 | 3/10 | 0/10 | 3/10 |
| Pump, 16–64 sites | 3/7 | 0/7 | 0/7 | 0/7 |

All lift misses have at least one confirmed error above 1%. Some runs also stopped on resources. All seven ranked misses were time stops. The only empirical parity in coverage is on three specific S120 examples. The doublet in the pump grid counts twice in the row inventory and once when counting distinct inputs. No previously retained ranked pass needed a doubled budget in this fresh replay.

| Case | Ranked peak / s | Original peak / s | First adaptive peak / s | Revised peak / s |
|---|---:|---:|---:|---:|
| Fair 8 | .01068% / 1.18 | .53529% / 1.18 | 1.02681% / .68 | .53527% / .45 |
| Fair 10 | .02045% / .60 | .74795% / 4.59 | 1.25455% / .40 | .74793% / .75 |
| Dephased 10, supplied opening | .64838% / 20.30 | .53004% / 68.56 | 1.56703% / 8.94 | .52996% / 19.61 |
| Historical dephased 10, pure start | Step underflow | .66787% / 6.74 | 1.67698% / 3.19 | .66777% / 1.94 |

![Signed errors at common physical clocks](dephasing.png)

The first plot spans the full fair run. The second focuses on the transient through 1.5. The revised and original curves nearly coincide. The common-clock plot omits the finer internal endpoints for readability. Peak scores in the tables include them. The revised dephased transfer checked all 1,235 individual gates, plus the preparation and 65 complete physical intervals through 8. Independent observation took 321.52 s. The highest measured compact unitary defect across lift rows was below $1.2\times10^{-13}$. The observed time differences require paired repeats before drawing speed conclusions.

**Pump failures.** At 16 sites from 4, the revised lift completed through 4.5 but reached 8.1502% guarded error across the split prefixes. The ranked result was .71047%. At 32 sites the corresponding scores were 12.2567% and .90298%. At 64 sites, ranked completed no step in the original 45 s. The original lift reached 120 of the first interval's 125 gain operations, while the first adaptive run reached 4.25 and 332 operations. Both had already failed. The revised run was stopped deliberately after a [14-gain probe](probe64.csv). Gain 11 gave a bracket of 1.02900%–1.07540% for both original and revised methods. The first adaptive method had a confirmed miss at gain 10. This is an early accuracy failure, with no claim of completing a full 64-site layer. The maximum bond in an early pump prefix can include unvisited cuts of the supplied input, including rank 40, while the split on a visited cut has cap 32.

[Short probes](probes.csv) are preserved independently of the [main table](results.csv). The second pass used all six direct cases, full matching scaled trajectories 0–3, 5–12, 14 and 15, plus the historical quench. Shorter checks on the other scaled rows were repeated from scratch on full clocks under unchanged budgets, except for 64 sites. The audit requires the early tensor hashes to match. At 64 sites the first eight revised gains are compared with the 14-gain replay. The latter computes each arm in a fresh process and stores the 14 outputs for a common offline observer at the reviewed reference cap. It checks the first 14 hashes against the original and first adaptive longer attempts and the shared eight against the revised probe. All use the same hash-checked preparation. The 64-site diagnostic timer charges independent preparation and solver operations and excludes writing observation files. It assigns the common reference computation to observation. This diagnostic uses the eight-gain trial's independently scored initial state and is ineligible for a speed claim.

## Reproduction

Run from the repository root with the [study environment](../README.md). For a readback of the distributed records run the following.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$(mktemp -d)"
export XDG_CACHE_HOME="$MPLCONFIGDIR"
D=transition_tdvp/adaptive_local_lift/transfers
d=transition_tdvp.adaptive_local_lift.transfers
shasum -a 256 -c "$D/transfer.sha256"
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$d.audit"
python3 -m "$d.figures"
```

For a fresh replay use a disposable checkout. Wall times and deadline-limited prefixes vary substantially with contention. The measured process order overlapped independent jobs. The commands below run them sequentially. The standing policy makes a retained timeout eligible for a separate doubled-budget pair. The distributed measurements did not trigger that condition. The audit is written for the distributed inventory, including minimum shared prefix lengths. Replays on slower hosts may hit different deadlines.

```sh
set -eu
work=$(mktemp -d)
mv "$D/data" "$work/original"
mkdir -p "$D/data" "$work/64"
python3 -Bu transition_tdvp/rank_controlled_siip/run.py new "$work" transfer
cp -R "$work/new/candidate" "$D/data/ranked"
for m in old new
do
    for c in direct_{00..05} scale_{00..21}
    do
        python3 -Bu -m "$d.run" "$m" "$c" --out "$D/data"
    done
done
for m in old4 ranked old new
do
    python3 -Bu -m "$d.historical" "$m" --out "$D/data"
done
python3 -Bu -m "$d.diagnose"
for c in historical_00 scale_08 scale_12 scale_14
do
    python3 -Bu -m "$d.thresholds" "$c" .0002 .0006 .00005 --out "$D/calibration/threshold-$c.csv"
done
for c in direct_{00..05} scale_{00..21} historical_00
do
    python3 -Bu -m "$d.revision" "$c" --out "$D/data"
done
for c in scale_04 scale_13 scale_16 scale_17 scale_19 scale_20 scale_21
do
    python3 -Bu -m "$d.extend" "$c" --out "$D/data/extra"
done
for m in old new revised score
do
    python3 -Bu -m "$d.probe64" "$m" "$work/64"
done
python3 -m "$d.norms" "$work/64"
python3 -m "$d.audit"
python3 -m "$d.figures"
```

The loops use Bash or Zsh brace expansion. [The adapter manifest](transfer.sha256) and the per-run module hashes distinguish the measured source versions. The exploratory threshold scans depend on the first frozen solver. The original ranked raw files use a legacy `base` field. Check the actual `solver_module`, input digest, module hashes and policy against the pinned ranked solver as in the audit.
