# Test A · first physical update

[Plan](PLAN.md) · [Measurements](calls.jsonl.gz) · [All scores and failure reasons](scores.csv.gz) · [Decision checks](summary.json) · [Diagnostics](diagnostics.csv) · [Fresh repeats](repeats.jsonl.gz) · [Ranked extensions](retries.jsonl.gz)

**The redesigned gate passed 251 of 576 primary probes, including every low-loss input.** V2 passed 28. The 223 gains cost no previous passes. The observer found a feasible four-site gate in 259 cases. Among the 325 combined misses, 317 exceed 1% even at the four-site optimum. The other eight failed during fitting. All 576 combined decisions agreed before and after truncation.

| Group | Inputs | Optimum at four | V2 | Single context | Combined | Ranked |
|---|---:|---:|---:|---:|---:|---:|
| Main, low loss | 68 | 68 | 7 | 68 | 68 | 68 |
| Main, intermediate | 508 | 191 | 21 | 162 | 183 | 447 |
| Main, all | 576 | 259 | 28 | 230 | 251 | 515 |
| High-loss extension | 12 | 0 | 0 | 0 | 0 | 12 |
| Strong-coupling extension | 64 | 40 | 0 | 33 | 40 | 63 |
| Transient contrast | 2 | 2 | 1 | 2 | 2 | 2 |
| Two-copy joins | 20 | 10 | 10 | 10 | 10 | 20 |
| Rotated holdouts | 48 | 48 | 9 | 45 | 48 | 48 |
| Of these, moving with overlapping branches and low loss | 29 | 29 | 6 | 29 | 29 | 29 |

The main grid contains no high-loss rows. None of its 216 probes with $V\tau\ge1$ has low loss, and combined passes 19 of those probes. All 576 exceed the prespecified .02 motion floor, ranging from .02940 to .21296. Even restricting to motion ≥ .05 retains 58 low-loss examples and combined passes all 58. The extra strong-field grid contains ten low-loss inputs. The separate 12 high-loss optima range from 6.023% to 6.253%. This independently rules out a four-site solution for those particular updates. The joins span ten low and ten high, all in ranked's orbit backend. The 7+7 and 5+5 halves are unpadded.

![Guarded isolated passes by interaction and loss, missed displacement and rotated transfers](isolated.png)

Each bar uses first attempts only. In C, both methods used identical input, W and maximum R in all 576 comparisons. For V2, the measured error outside the training span equals the missed displacement to within $3\times10^{-17}$. In D, the dashed thresholds are at 1%. The rotated cases use separate inputs and no trajectory credit.

## What changes with a better fit

A single context already recovers the low-loss grid. The additional contexts recover 20 further confirmed misses on the intermediate grid. One more win is against a stopped single-context fit. At five sites W and R coincide and the two new methods have identical targets. V2 and its fixed 4/6 control each passed 28 primary rows. The fit was clipped to 4/4 for all 192 five-site controls. The 6/8 V2 control passed 0/192 at seven sites (6/6) and 29/192 at nine sites (6/8). Of the 20 joins the wide fit ran on 14 and passed seven. As in the original comparison, seven-site halves at nonzero coupling were excluded from that wide control.

At seven sites, $V=64,\tau=1/64$, V2's guarded error increases from .11505% at $p=0$ to 19.4853% at $p=.5$. Combined gives .04998% and .14591%. In the second case the original span misses 19.4475% displacement. Combined leaves only .10713% error outside that span. Both probes have overlapping branches.

The strongest avoidable miss occurs at five sites, $V=1,\tau=.5,p=0$. The optimum is .5410%. Combined gives 1.24747% before and after the cut, while training and marginal errors are only .3501% and .3630%. Across all 576 primary probes the combined training residual orders misses above successes with ROC area .997. Among the 259 feasible optima it has area .894 and the pre-cut marginal check .891. The corresponding V2 residual areas are .579 and .227. All eight avoidable combined misses still have residual below 1%. These are descriptive, post hoc diagnostics. They do not certify a gate. [The calculation](analysis.py) uses average ranks for ties and leaves a blank area when all outcomes agree. The ground-truth outside and missed columns are offline.

## Transfer and cost

The 48 rotated probes have root motion .1762–.3047 and overlap .0692–.4195. On the 29 prespecified low-loss examples the ratio of guarded combined to V2 error has median .006115. The maximum guarded combined error there is .2538%. At $V\tau\ge1$ within that subset the score is 17/17 against 2/17, with median ratio .008976. Large detuning and short clocks can keep entanglement small. All 48 ranked transfers used midpoint. The [history-only revision](../REVISION.md) reuses the same first update and adds separate rotations.

Each of the two repeat rounds reproduces the V2 and combined distances and decisions exactly. Nine cases per round pass in both arms. Across those 18 alternating fresh-process pairs the median update times are 13.21 ms for V2 and 36.69 ms for combined. The median within-pair ratio is 2.395. This timing subset is small and conditional on shared success.

| N | V2 passes | Combined passes | Ranked passes | Median combined update / with input, ms | Maximum combined output / split workspace rank |
|---|---:|---:|---:|---:|---:|
| 5 | 0 | 137 | 192 | 1.47 / 2.03 | 16 / 16 |
| 7 | 20 | 58 | 192 | 34.18 / 43.97 | 32 / 64 |
| 9 | 8 | 56 | 131 | 254.99 / 482.98 | 64 / 128 |

These are shared-host observations over 192 cases per size. Spin densities can be cached while each bath is independently rebuilt. Each lift applies one gate, with setup, candidate fits, checks, application and compression timed. The combined primary maximum unitary defect is $1.08\times10^{-13}$ or less. All split ranks are at most 32. Exterior bonds inherited from the common input can exceed 32. Requiring all output bonds at most 32 leaves 222 combined and 25 V2 passes. Requiring both input and output leaves 186 and 21. In the rotated low-loss subset the respective combined totals are 29 and 19. These are stricter counts without changing any numerical state.

The fresh primary ranked run has 53 explicit budget stops and one reported complete at 8.057 s against 8 s. Seven further calls missed on accuracy. The 54 separate 16 s attempts give 35 passes, 17 time misses and two accuracy misses. The sole separate field stop overran 8 s by .0035 s. The main ranked backend records 523 midpoint calls and 53 stops retaining only input. Keep both these counts and the published 520/576 distinct. Scheduling and load can change stops.

## Accounting and exceptions

[Preparation and observers](inputs.py) build the original all-zero open-chain density, a fresh bath per probability, and the principal-root MPO. The isolated physical channel has exposure 1/8 on zero-based sites $N//2-1,N//2$. Half mixing is exact. The rotated test conjugates the original density, root and probe by the same product unitary. An assertion checks the rotated channel. Each solver gets copies of one hashed MPO. [The frozen baseline launcher](baseline.py) executes the published protocol first. The main replay regenerates V2 with a digest and distance check and takes the ranked trace from that fresh baseline. No archive supplies measurements. On a cold call fit and combined have no prior correction.

[Scoring](audit.py) uses the maximum signed Frobenius distance over all accepted checkpoints without sign changes plus $2\times10^{-6}$ per input. For joins it adds $(2e+e^2)(\sqrt{1-q}+\sqrt q)$ for the half-chain reference export error $e$. The two half roots and their conjugates are checked for orthogonality in the observer. Its outer-column bases come from stacking the exact and exported half unfoldings. This keeps the pre-cut comparison in one exterior frame.

In [scores](scores.csv.gz), `pre` acts on the exact input, `numerical` acts on the submitted input before splitting, `post` is after splitting, and `peak` includes the margin. For a stop the latter covers only accepted times. `outside` measures incoming occupancy outside the original fit span in norm, `missed` the displacement there, and `active` and `external` the actual exact-input errors in that decomposition. `training` is the method's own residual. The raw records retain all proposals and selected spans where different. Width and loss columns distinguish fixed and selected supports. Timing is in seconds, errors in fractions, CMI in nats and cumulative RSS in MiB. The highest observed process peak in the completed replay was 1,558.45 MiB, including observation.

* At $N=9,V=1,\tau=.2,p=.45$, [the single-context SVD stopped](exception.log). [The recorder](record_stop.py) reproduced and logged the exception as a nonpass with only the input accepted. No alternate solver or linear algebra backend was used.
* Both initial wide 7+7 uncoupled bridge **observers** stalled. Their processes were stopped before a complete result was saved. The [smaller observer](smaller_observer.py) removes singular values below $10^{-14}$ from the common exterior stack, asserting omitted half norm below $10^{-13}$. The two rows were replayed with identical solver settings. The stalled attempts have no reliable time or RSS measurement. The listed processor costs describe the completed replay. These two supplemental controls carry no speed claim.

## Replay

Run from the repository root. The first block audits distributed measurements, including source hashes, checkpoint guards and repeat agreement. The second runs fresh probes in a disposable checkout and replaces the derived local archives when packing. Use a fresh output directory for a new experiment, or reuse it to resume completed cases. The reduced observer must run before the general replay.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d)"
export XDG_CACHE_HOME="$MPLCONFIGDIR"
D=transition_tdvp/context_corrected_lift/isolated
d=transition_tdvp.context_corrected_lift.isolated
shasum -a 256 -c "$D/sources.sha256"
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$d.audit"
python3 -m "$d.analysis"
```

```sh
out="$(mktemp -d)"
for i in 0 1 2 3
do
    python3 -Bu -m "$d.baseline" "$out" "$i" 4 &
done
wait
for i in 0 1 2
do
    python3 -Bu -m "$d.retry" "$out" "$i" 3 &
done
wait
python3 -Bu -m "$d.smaller_observer" "$out"
for i in 0 1
do
    python3 -Bu -m "$d.record_stop" "$out" "$i" 2 &
done
wait
python3 -Bu -m "$d.campaign" pairs "$out"
python3 -m "$d.audit" --pack "$out"
python3 -m "$d.analysis"
```

The original benchmark overlapped some worker groups. Keep the same seeds and arm order when timing. Different machines can change numerical ranks or budget outcomes. File I/O and interpreter startup are outside update times. Observer times remain separate.
