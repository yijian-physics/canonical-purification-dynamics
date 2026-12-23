# Spatial S-II-P at fixed global accuracy

**Two more 16-site rings complete under the original limits.** One [frozen policy](PLAN.md) retained the six direct transfers and nine previously passing larger cases. It reduced time and memory on two repeated workloads. **Nine spins remain the largest verified full interacting crossing.** Larger pumps and interacting chains still spend most of their available resources applying the projected operator.

## What passed

Every accepted physical endpoint, including openings and bath prefixes, must satisfy $\|Y-\sqrt{\rho_{\rm ref}}\|_F+\delta_{\rm ref}+2\times10^{-6}<0.01$. Joins charge both margins. We score the signed root as submitted, without phase alignment or spectral repair. Percentages below include the guards unless marked raw. A resource stop earns credit only for its verified prefix.

| Family | Completed with the frozen policy | Remaining limit |
|---|---|---|
| SWSSB | Both direct tests and 4/5 larger. New periodic seeded and edges runs reached 1 in 19.03 and 12.27 s with peaks of 0.0821% and 0.0815%. | The long run reached 2 of 8. |
| S120 | Both direct and 7/10 larger. Eight-site polarized peaked at 0.3148%. Biased, pair and fair inputs passed through ten sites. | The three polarized ten-site runs stopped at the action memory guard after opening. |
| Fermion pump | Six-site vacuum and continuation peaked at 0.1025% and 0.0384%. | 0/7 larger rows, six distinct inputs. The 64-site source ran in 14.02 s. Six actions took another 31.11 s without advancing time. |
| Dynamical crossing | A to 1.2 and all twelve B layers passed at 5, 7 and 9 sites for both couplings. At $V=0.5$ the peaks were 0.1160%, 0.2530% and 0.4166%. At $V=0$ bond four passed through 65 sites at 0.05174% or better. | At $V=0.5$ the verified A prefixes end at 0.024737, 0.004276 and 0.002470 for 17, 33 and 65 sites. |

[All 28 transfer rows](transfers.md) include the initial baseline timeouts. Matched longer replays reproduced the nine passes and 13 source stops. The candidate completed 11/22 larger rows at the original limits. The [separate legacy comparison](legacy/comparison.csv) reproduced 39 passes with identical counters and scores over 1,215 endpoints, plus both historical failures.

## End-to-end comparisons

Three alternating pairs per workload used the same single-thread settings, cap 80, opening charges and deadlines. Times exclude independent observation. RSS is process high water and can include earlier observers. Entries are medians [range]. Ratios use [individual pairs](trials_data/pairs.csv).

| Workload | Base s | Candidate s | Paired speedup | Base → candidate MiB | Guarded peak |
|---|---:|---:|---:|---:|---:|
| 16-site pair ring | 36.91 [35.41–38.69] | 10.52 [9.04–14.42] | 3.51× [2.68–3.92] | 449 [417–572] → 198 [192–256] | 0.24976% both |
| Seven interacting spins, A + B | 46.45 [39.70–58.52] | 31.77 [28.30–44.34] | 1.40× [1.32–1.46] | 129 [115–180] → 82 [69–84] | 0.25355% → 0.25304% |

![Cost, accuracy and verified reach](performance.png)

## Implementation and controls

The [shared solver](../compact_siip/scaling.py) projects the physical equation before inversion. It uses the supplied tensors and measured residuals. The [algorithm](algorithm.md) explains the subspace tests and the fallback rules.

```text
For each A stage or finite B correction
    Try the inherited checked site or jump-orbit update where applicable.
    Otherwise rebuild the Hermitian frame at the current signed root.
    Use bounded tiles, a verified closed local algebra, or the general action.
    Project the summed source or channel mismatch, streaming large cuts.
    Solve retained and new directions jointly by symmetric MINRES.
    Check the unshifted residual, round the velocity and sample omitted motion.
Combine RK increments in stages. Restore the full sum on excessive discard.
Retry step and rank errors separately. Score only accepted physical states.
```

* **Memory.** [Virtual slicing and suffix recomputation](stream.md) reduced traced memory on an identical polarized frame from 684 to 94 MiB. The general source budgets six million complex elements across explicit scratch and checkpoints. Other kernels limit leading intermediates separately. The process guard is 2 GiB. [Allocation profiles](stream_profile.md) and the [memory plot](stream.png) show the distinction. Staged sums cut seven-site temporary bond from 296 to 128. Extra decompositions cost time on the seeded ring.
* **Selection.** Checking the state and every generator rail for a common local algebra reduced the pair frame from 42,580 to 6,726 coordinates at the same 483 operator calls. The seeded run timed out without this reduction. Residual singular-vector selection needed 81 full restarts at seven sites. The nine-site crossing used all 92,160 coordinates. At 1.2 a static cap of 40 gave 0.582% state error and 3.19% relative velocity error.
* **Inversion.** Cached tiles and source-dependent Newton tolerances retained the 48-step ceiling. Seven-site iterations fell from 7,499 at fixed tolerance to 6,807. Transport increased operator calls from 7,112 to 7,519. Symmetric Jacobi increased iterations from 64 to 121 on five frozen equations. The cheapest passing [cap controls](trials_data/summary.csv) used 20 on the seeded ring (6.87 s) and 40 on seven spins (25.82 s). [Further trials](followup_data/summary.csv) failed at cap 32 (1.107%) and fixed 12 iterations (2.826%) on seven spins. These are single probes.

## Crossing limits

At nine sites the candidate completed in 1,109 s under the original 1,200 s ceiling. The baseline stopped after 11 B layers. In [equal 2,400 s reruns](cross_stages.csv) the totals were 1,071 → 971 s and temporary bonds 720 → 385. RSS rose from 383 to 398 MiB. These single runs establish no reproducible speed ratio. Of 131 baseline B tolerance misses, 125 came on late Newton corrections with very small sources. The candidate saved 1,218 B iterations but missed the old threshold 195 times and the adaptive one 97 times. See the [iteration plot](cross_motion.png).

[Both bridge clocks, refinements, extensions and both rotations](crossing.md) passed. At criticality the CMI loss was 0.347767 nats, the restricted optimum 0.337401 and the largest raw spatial join error on numerical inputs 0.000190. A 14-site join took 18.6 ms after 23.21 s of preparation.

The [independent short-time bound](reference.md) certifies all accepted larger A states. All three B probes completed at .001. At 17 sites and .01 even 240 s yielded only 5/8 channels. A stricter tolerance reduced rank inflation on the early 65-site layer in a separate control. The next bottleneck is the general action cache and repeated contractions. No change of asymptotic scaling is established.

## Reproduction

Start at the repository root with the [recorded environment](environment.json) and full Git history. [Setup, tests and individual commands](README.md) include verification of the untouched base at `33327cc9c4e3f408e7463afcfb8513d8debcef3d`. The first command checks the saved measurements. The second reruns the experiments in separate clones.

```sh
python3 -m transition_tdvp.scaling_adaptive_siip.audit
sh transition_tdvp/scaling_adaptive_siip/replay.sh
```
