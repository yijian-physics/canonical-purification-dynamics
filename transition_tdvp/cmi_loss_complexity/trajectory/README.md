# Connected evolution and shared imperfect inputs

[Design](PLAN.md) · [Sources and policy hashes](identity.json) · [All branches](scores.csv) · [Dissipative channels](natural.csv.gz) · [Solver and observer totals](totals.csv) · [Raw histories](data/) · [Step refinement](sensitivity/scores.csv)

**Ranked passed all 184 connected branches through the final interior probe.** Its largest guarded error was .24553%. V2 passed 22. Of the 162 losses, 114 first arose during spin evolution A, 23 during bath reconstruction B and 25 at the probe. Of 84 branches with low final-probe loss, V2 passed 15. An accurate isolated gate cannot replace a missing preparation. The branches share spin prefixes and are correlated.

| Product to probe | Branches | V2 passed | Ranked passed |
|---|---:|---:|---:|
| N=5, V=0, .5, 4 | 90 | 3 | 90 |
| N=7, V=0, .5, 4 | 90 | 19 | 90 |
| Both transient extensions | 4 | 0 | 4 |
| Original bath schedule subset | 36 | 6 | 36 |
| All times .2 and later | 120 | 1 | 120 |

The only V2 pass at .2 or later was the uncoupled seven-site case at .2 with no bath. All 44 primary or supplemental branches with $V\tau\ge1$ missed under the original mesh. The follow-up below identifies a recoverable failure.

![Bath endpoint errors against common loss, shared probe and step controls](trajectory.png)

Bath endpoints include all previous numerical state error. The plot places losses below $10^{-10}$ at that floor. Of 365 physical bath operations, 25 had $L_4\ge.1$ nats. All 25 ranked endpoints were within 1%, with .1250% maximum guarded error. Every corresponding V2 endpoint failed. On seven sites at $V=.5,\tau=1,p=.5$ the central bath operation lost .29805 nats. Its exact four-site optimum was 24.802%. Connected errors were 50.019% for V2 and .02479% for ranked. These are channel-level observations nested within trajectories. The spin-only continuous generator in ranked does not realize the individual V2 Strang factors. The 1,270 dissipative spin factor diagnostics therefore belong only to V2. Coherent factors in that splitting are local unitary conjugations, so their intrinsic loss and optimum are zero on supports containing them.

## What an identical imperfect input reveals

We persisted each preparation as a tensor list, reloaded it in separate processes and checked the digest for both consumers. The same producer and consumer define a connected run. A producer swap is a diagnostic. A V2 consumer recenters the actual saved MPS, charging the conversion and checking its signed dense error. No solver receives the target or observer density. The shared tests compare each submitted output with both the ideal physical root and the principal root of the channel applied to $YY^\dagger$ of that submitted input. Neither phases nor signs are adjusted.

At $N=7,V=64,\tau=1/64$, the same 4/6 lift behaves very differently on two accurate ranked preparations. These are transient strong-coupling controls with appreciable probe motion. They do not test mature evolution.

| Bath p | Loss at 4, nats | Motion | Optimal % | Exact refit % | V2 on ranked input % | Ranked on same input % |
|---|---:|---:|---:|---:|---:|---:|
| 0 | .00002446 | .2925 | .04947 | .11485 | .12733 | .04624 |
| .5 | .00002400 | .2756 | .14557 | 19.485 | 19.480 | .02394 |

The probe errors here are raw endpoint distances. Even at very similar losses, low optimal error leaves a large fitting problem. In the reverse swap at p=0, ranked received a V2 input with 1.784% error and produced only .00343% incremental error, yet missed the intended target by 1.626%. The A error survived the probe.

Ranked assumes a Hermitian root. Fourteen of the 184 V2 inputs have adjoint defect above $10^{-7}$, reaching $2.54\times10^{-6}$. Treat ranked swaps on such inputs as out-of-domain stress tests. No data were symmetrized or projected to positive roots for submission. The ledger includes the negative spectral norm contribution of the Hermitian part and the distance to the principal root of the input density. That distance can reach .52752 for V2. Incremental error includes any such defect that survives the probe. On ranked inputs it is at most .00007254 **before** the probe. Numerical negativity can occur even in an accurate signed approximation. Among own ranked probes 116 used midpoint and 68 site.

## Supplementary step refinement

The [retrospective plan](REFINE.md) changes only the physical split mesh in V2. At seven sites with $V=64,\tau=1/64,p=0$ one step missed at 1.784%, almost entirely from the split approximation. Two, four, eight and sixteen equal steps passed with .37305%, .30932%, .34136% and .35381% guarded peak errors. The stronger bath p=.5 still missed at 66–67%. At five sites with $V=32,\tau=1/32,p=0$, even sixteen steps left a 3.002% peak. Its largest permitted four-site fit has no halo and the exact refit already misses at 2.960%. These controls remain separate from primary counts.

## Accounting and replay

The [campaign](campaign.py) sends the physical generator and local terms into `ranked.evolve` and uses `ranked.expose` on each finite channel. At p=.5 the exposure nine approximation is judged against exact half mixing. For p above .5 the conjugation and complementary mixture are both checked, with V2 applying conjugation first and ranked last. All A endpoints are compared with independent exponentiated physical densities. Each exact split prefix starts from the previous exact split state. Each B reference starts from the continuous A target while the solver always starts from its own A. Each interior probe uses zero-based sites `n//2-1,n//2`. The maximum signed distance plus .000002 over the causal prefixes must be strictly below .01. No run timed out.

Errors in CSVs are fractions. `A_peak`, `B_peak`, `P_peak` and `peak` include the guard. `input_error`, `incremental` and `final` are raw. `first` specifies the phase, clock and operation index. The local `queries` field records left edge, active width, fitting offset, fitting width and reason for each candidate, including rejections. `r` counts the union and `picked` the selected fit. In `steps.csv.gz` the final row of a ranked call contains its aggregate solver metrics. Missing rank fields indicate unavailable diagnostics. `standalone` charges A through the clock, one bath layer and one probe. The totals table charges one whole A preparation plus every B and every probe for that producer-consumer pair. Rows sharing producers reuse the same preparation. Observation and disk serialization are separate from numerical times. RSS is the larger process high-water mark across preparation and probe, including observation. All times are individual measurements.

Use the repository root and the parent study environment. Verify the distributed data with these commands.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d)"
export XDG_CACHE_HOME="$MPLCONFIGDIR"
d=transition_tdvp.cmi_loss_complexity.trajectory
D=transition_tdvp/cmi_loss_complexity/trajectory
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$d.audit"
python3 -m "$d.refine"
python3 -m "$d.figures"
```

For fresh runs use a disposable checkout and preserve the scratch path when resuming. The campaign skips processes with completed JSON manifests. Cases 0–2 and 3–5 are V=0,.5,4 at N=5 and 7. Cases 6–7 are the extensions. Add `--case 6` to the campaign for a short test. The audit expects the full inventory.

```sh
set -eu
work=$(mktemp -d)
mv "$D/data" "$work/archived"
mv "$D/sensitivity" "$work/archived_steps"
python3 -Bu -m "$d.campaign" "$work/cache"
python3 -m "$d.audit"
python3 -Bu -m "$d.refine" "$work/meshes"
python3 -m "$d.figures"
```

## Two additional connected physical corners

A [separate physical scan](CORNERS.md) motivated the [exploratory connected runs](corners/scores.csv). These use one trajectory per solver and spin mesh to the stated time and keep both arms' default numerical policies. The original sample counts above are unchanged.

| Sites, V, time, p | Loss at 4 | Motion | Optimum at 4 | Ranked peak | V2 peak, .05 | V2 peak, finest |
|---|---:|---:|---:|---:|---:|---:|
| 5, 64, .2, 0 | .00003075 | .2019 | .03777% | .27087% | 45.196% | 5.0256% |
| 5, 64, .2, .5 | .00003750 | .1639 | .06194% | .27087% | 62.987% | 51.408% |
| 7, 1.4, .85, 0 | .103581 | .1615 | 6.2531% | .24381% | 27.236% | 27.625% |

Ranked used its midpoint backend on all three interior probes. The seven-site probe provides a high-loss check in one connected chain. Its exact-input 4/6 refit already errs by 12.066%. At five sites the default ceilings enforce a proper 4/4 fit when four sites are active. At p=0 even the exact-input 4/4 refit misses at 4.7885%. The local gate could in principle meet 1%. The measured marginal fit fails to find it. At p=.5 the numerical preparation is already inaccurate and can change the selected width.

**Low losses throughout spin preparation.** On five sites with $V=64$ and $\tau=.2$, reducing the step ceiling from .05 to .001 reduces the exact splitting error from 45.027% to .00169%. Yet the connected spin peak remains 2.506%. With ceiling .0025 every one of the 320 dissipative spin factors has loss at most .00008220 nats on the actual selected support of two sites. The largest optimal distance is .03128%, the largest fresh refit error .03150% and the largest error of a numerical gate on its exact incoming root .07567%. The connected path reaches **2.515%** against the exact split history even before a bath or interior probe.

An [offline dense replay](uncut.py) regenerates each gate from the original numerical tensors, checks the recorded history and applies the same 1,120 unitaries to a second, untruncated root. The [replay](corners/uncut.csv) reaches 2.514844% peak signed error against the split root versus 2.514845% on the compressed history. The largest distance between the two paths is .03357%. The untruncated endpoint is 2.51019% from the independent continuous target. Keeping the gates fixed isolates direct compression effects. Indirect effects through earlier fitting decisions remain possible. The dense trajectory is an observer with no feedback and receives no solver credit.

One can quantify alignment without assuming independent errors. With the gates fixed, write each exact-input residual as $e_k=U_k X_{k-1}-X_k$, where $X_k$ is the split target. The untruncated final error vector is the sum of the $e_k$ propagated by all subsequent gates. Its squared norm contains $\sum_k\|e_k\|^2$ plus cross terms. Coherent factors have zero residual. At ceiling .0025 the [root sum of squares](corners/accumulation.csv) is .43253% and the actual final split distance is 2.50983%, a factor of 5.80 higher. The net cross terms contribute 97.03% of the squared distance.

The finest steps are .001 for five sites and .025 for seven. Individual step controls and either p from the same spin history are correlated. To audit the archive and reproduce these cases from scratch in a separate directory use the environment above.

```sh
python3 -m "$d.corners"
extra=$(mktemp -d)
python3 -Bu -m "$d.corners" "$extra/cache" --out "$extra/new"
python3 -Bu -m "$d.uncut" --out "$extra/new"
python3 -m "$d.corners" --out "$extra/new"
```
