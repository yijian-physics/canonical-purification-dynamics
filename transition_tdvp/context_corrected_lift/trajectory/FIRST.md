# First feedback policy on the connected inventory

[Decision](decision.json) · [Coverage](coverage.csv) · [Shared probes](transfer.csv) · [Every branch](scores.csv.gz) · [Raw jobs](data/) · [Accounting and replay](REPLAY.md)

The new fit increased connected passes from 22 to 91. All 22 V2 passes survived. Neither correction arm changed the count relative to its own fit. The combined rule delayed five failures from spin to the final probe. This inventory is correlated because multiple bath endpoints share the same evolving spin state. The separate spin transfer test motivated a [second freeze](../REVISION.md).

| Arm | Pass of 184 | First miss in spin | Bath | Probe | Worst guarded peak | Numerical seconds |
|---|---:|---:|---:|---:|---:|---:|
| V2 | 22 | 114 | 23 | 25 | 77.066% | 12.62 |
| V2 fit + correction | 22 | 114 | 23 | 25 | 72.447% | 29.06 |
| Fit alone | 91 | 84 | 8 | 1 | 35.135% | 30.16 |
| Combined | 91 | 79 | 8 | 6 | 34.822% | 42.81 |
| Ranked | 184 | 0 | 0 | 0 | .246% | 68.90 |

![First misses and shared ranked inputs](branches.png)

The first feedback lowered the combined peak relative to fit alone by more than $10^{-6}$ on 85 branches and raised it by that much on 15. The largest increase was .02455 percentage points. V2 with correction had 112 decreases and 34 increases by the same criterion. The mixed effects matter even when the pass count stays fixed.

The combined arm passed 76 of 84 branches with low final width-four loss and 67 of 70 with low width-four loss throughout the split factors. All three misses in the latter group occurred on the strong-coupling one-step controls where splitting itself exceeded 1%. V2 passed 15 in each subset. At the actual adaptive V2 widths only 44 branches remained low throughout, with the same 15 passing. In the interacting subset the change was 14 to 50 passes out of 124. From $t=.2$ onward it was one to 31 out of 120.

The 1,288 extra shared probes include six ordered solver swaps among V2, combined and ranked, plus a cold-history combined replay on its own inputs. For ranked preparations V2 passed 36 final probes and combined 128. In the reverse direction 14 of the V2 and 43 of the combined inputs violated the ranked adjoint tolerance. Treat them as off-domain stress tests. For combined consuming its own input the intended endpoint was inside 1% in 91 cases and the principal root for the submitted density in 122. Cold replay gave the same counts. Only the full guarded history contributes to connected coverage.

All 736 first-baseline own and cross records reproduced their published input digests, signed input errors, signed intended and incremental endpoint errors and peak errors exactly on this host. Timing does not enter that comparison. Charged totals above count shared spin work once. They were observed under variable machine load. All jobs completed and all misses had lower bounds at or above 1%.
