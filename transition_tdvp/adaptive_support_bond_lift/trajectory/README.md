# Connected Test A

**Joint passed 119 of 184 branches**, retained all 92 current passes and recovered 27 more. Ranked S-II-P passed all 184. Of the 27 gains, 19 came from seven sites at $V=0$ and eight from seven sites at $V=.5$. No gain occurred at five sites or at $V=4$. The eight spin histories are reused across branches, so the counts describe this particular inventory.

[Protocol](PLAN.md) · [Replay and definitions](REPLAY.md) · [All scores](scores.csv.gz) · [Raw records](data/) · [Coverage](coverage.csv) · [Decision](decision.json)

| Method | Pass | First miss in spin | Bath | Probe | Worst guarded peak | Solver seconds | Observer seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current 4/6 | 92 | 79 | 8 | 5 | 35.305% | 61.01 | 54.27 |
| Joint | 119 | 59 | 0 | 6 | 11.634% | 37.46 | 56.03 |
| Ranked | 184 | 0 | 0 | 0 | 0.246% | 86.88 | 17.37 |

The [costs](totals.csv) charge the eight shared spins once, plus all 184 independent layers and probes. Single-run seconds are descriptive under variable load. Maximum RSS across all 95 jobs was 98.5 MiB or less. All first attempts completed, with confirmed accuracy losses for each miss. Restricting the comparison to common physical endpoints gave the same pass counts. The full grade also checks every intermediate accepted checkpoint. All 920 baseline rows matched the published checkpoint digests, stage peaks, final and incremental errors, statuses and circuit depths.

## Where the gains came from

Across [unique factors](factors.csv), joint used 4/4 on 1,111 mixtures, 4/6 on 26 and 6/6 on 682. Its dimension rule started at width six on 677 mixtures. Five more grew to six after fitting. Of 1,819 mixtures, 31 attempted multiple proposals, rejecting 36 candidates at a cost of 0.325 s. One internal SVD retry was charged in the bath. Fresh queries covered at most six sites, causal feedback reached seven, and the stored feedback matrix took at most 64 KiB. Feedback applied 1,026 corrections. The largest measured unitary defect including corrections was below $2.3\times10^{-13}$.

The exact-input optimum excludes a four-site gate at 103 of the 365 bath mixtures and 54 of the 184 probes. Joint chose a wider gate that achieved guarded pre-cut accuracy on 39 and 27 of those factors respectively. It stayed narrow on 25 and 12 of those excluded factors. These conditional scores include factors on already failed paths. The controller also chose wide gates on 511 spin mixtures where the four-site optimum was below threshold. A small optimum guarantees neither a good predicted action nor small accumulated error.

The largest new split, inherited exterior bond, stored bond and reported temporary rank were respectively 64, 64, 64 and 64 for joint, and 32, 32, 32 and 64 for current. Ranked reported stored 40 and work 128. Filtering whole paths to stored bonds at most 32 retains 115 joint, 92 current and 144 ranked passes. At 128 all passes remain. The maximum displacement from compression and normalization after one gate fell from 7.656% with current to under 0.0247% with joint.

At $N=7,V=.5$, through $t=.2$, **width alone sufficed for the four recovered branches**. Joint, width-only, the residual trigger, 6/6, 6/8 and always-wide each passed 15/15. Current and rank-only passed 11/15, and 4/4 passed 8/15. Here 6/8 clips to 6/6. Joint reached stored rank 32, while rank-only reached 62. The short control does not establish that extra rank is unnecessary at later times.

## The long interacting path

![Continuous root errors, split prefix peak, selected width and retained rank at each spin step](spin.png)

At seven sites and $V=4$, joint first missed at $t=.2$. The continuous endpoint error was 1.023%, the largest within-step error against split targets was 0.608%, and exact splitting alone contributed a distance of 0.823%. At $t=2$, continuous root errors reached 6.330% for joint and 26.644% for current. The exact split path itself was 1.067% from the continuous target. Even at width six and full rank 64, the last step's peak error against the split path was 6.530%. The [step records](spin.csv) point to accumulated prediction error as well as splitting. The distances are unguarded in this comparison.

With the original $L_4\le10^{-4}$ bin fixed, joint passed **80/84** branches having a low-loss final probe, versus 76/84 for current. Requiring low loss on every split factor, bath and probe gives **67/70 for both**. All three failures in the latter group come from the two strong-field histories, for which splitting alone exceeded 1%. The chosen-window joint bin gives 76/80 and is a separate diagnostic. Widening never changes a primary label.

## Shared imperfect inputs

The [probe controls](transfer.csv) reset the lift history on the same exported tensors. Each entry gives passes against the intended physical target, then against the channel on the supplied numerical density $YY^\dagger$. Both counts use the peak through the probe including accepted subexposures. They exclude preparation accuracy from the grade.

| Producer | Current | Joint | Ranked |
|---|---:|---:|---:|
| Current | 92 / 122 | 93 / 140 | 97 / 176 |
| Joint | 108 / 126 | 119 / 154 | 129 / 184 |
| Ranked | 128 / 128 | 158 / 158 | 184 / 184 |

Warm history gave 92 / 121 for current on its own inputs and 119 / 154 for joint. Of the current and joint exports respectively, 51 and 76 had adjoint defect above $10^{-7}$, outside the ranked solver's Hermitian input domain. Its responses to those states are diagnostic. Inputs were left intact. On ranked exports, strict stored cap 32 retains 127 of the current probe passes and 140 of the joint passes.
