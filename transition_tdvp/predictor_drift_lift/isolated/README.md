# Isolated Test A | Prediction on occupied columns

[Plan](PLAN.md) · [Replay](REPLAY.md) · [Raw calls](calls.jsonl.gz) · [Scores](scores.csv.gz) · [Audit summary](summary.json)

**Every one of the 41 feasible new probes improved before compression.** The median paired joint/published action-error ratio was 0.722, range 0.511–0.889. Guarded successes rose from 4 to 20. The other 31 new probes improved too, but even an optimal six-site unitary missed 1% on those inputs. Ranked S-II-P passed all 72.

![Training residual, local target error, true pre-cut action and observed time curves](isolated.png)

## Fresh executions

Each row compares independently executed calls at the published resource limits. The original four-site partition determines the bins. All scores require every accepted signed-root checkpoint plus the reference margin below 1%. Stops count as failures. The published adaptive baseline reproduced the pre-cut and post-cut errors exactly on the 830 archived inputs. Ranked had a different number of stops from its prior run, which passed 506/576 main inputs.

| Inventory | Cases | Published adaptive | Joint | Ranked | Ranked time stops |
|---|---:|---:|---:|---:|---:|
| Main N=5 | 192 | 137 | 142 | 192 | 0 |
| Main N=7 | 192 | 144 | 153 | 192 | 0 |
| Main N=9 | 192 | 116 | 108 | 131 | 54 |
| **Main total** | **576** | **397** | **403** | **515** | **54** |
| Main fixed low subset | 68 | 68 | 68 | 68 | 0 |
| High-loss interiors | 12 | 0 | 0 | 12 | 0 |
| Strong fields | 64 | 64 | 64 | 63 | 1 |
| Transients | 2 | 2 | 2 | 2 | 0 |
| Unpadded joins | 20 | 10 | 10 | 20 | 0 |
| First rotation controls | 48 | 48 | 48 | 48 | 0 |
| Second rotation controls | 36 | 36 | 36 | 36 | 0 |
| Previous interacting grid | 72 | 38 | 41 | 56 | 15 |
| New interacting grid | 72 | 4 | 20 | 72 | 0 |
| New eligible subset | 41 | 4 | 20 | 41 | 0 |

Across all 902 first-attempt inputs ranked completed 812 projected midpoint solves and 20 orbit exposures on joins. Another 70 stopped on time. Eight completed projected solves missed the accuracy criterion, seven on the main grid and one on the previous interacting grid. No isolated lift exceeded its time allowance. No process hit the memory limit.

## How the predictor changed the error

The 72 new preparations vary physically and alternate between the original and independently rotated product bases. Motion ranged from .0861 to .1845 and flip overlap from .4493 to .7981. Exactly 41 passed the additional six-site feasibility requirement. On the 36 unrotated preparations passes rose from 2 to 9. On the other 36 they rose from 2 to 11. These two collections have different physical parameters and are not paired estimates of rotation sensitivity.

We forced one 6/6 proposal on each of the 72 new and 12 high-loss inputs, preserving the split tiers and unitarity test. Fully adaptive selection subsequently gave the same geometry on these inputs. In each stage the two predictor arms and the two published-target arms gave identical output digests within each pair across all 84 inputs. Feedback has no history on a cold call, so these are tests of prediction. Every factorial call was separately charged.

The [observer](observer.py) expands predictions from the right-canonical spectator basis into the full exterior. It includes the target complement, which was at most $7.4\times10^{-16}$ on the eligible probes. The offline fit using true target columns reproduced the optimal action error. Medians below are individual-arm errors on the matched 6/6 inputs. The own-target training error increased even as the predicted directions and physical action improved.

| Quantity | Eligible, published | Eligible, joint | High-loss, published | High-loss, joint |
|---|---:|---:|---:|---:|
| True target error | 1.240% | 0.587% | 1.411% | 0.737% |
| True target outside fitted span | 1.049% | 0.497% | 1.192% | 0.622% |
| Training residual | 0.584% | 0.642% | 0.627% | 0.698% |
| Pre-cut error on exact input | 1.453% | 1.002% | 1.633% | 1.184% |
| Excess over optimum | 0.611% | 0.171% | 0.669% | 0.226% |
| Cosine with true signed motion | .99685 | .99940 | .99618 | .99896 |

All 12 high-loss pre-cut errors fell, with a median paired ratio of .725. The new errors still ranged from 1.093% to 1.289%. Nine could in principle pass at width six. In the eligible set 21 of 41 similarly missed despite a feasible gate. Compression changed none of these pass decisions. The 84 mapped physical marginals were full rank, with Sylvester condition numbers from 7.08 to 129.20. Near-null response and excluded right-hand side both vanished. Raising the relative support threshold from $2\times10^{-14}$ to $2\times10^{-13}$ made no change, while adding $10^{-8}$ times the largest root to nonzero denominators shifted the response by at most $2.68\times10^{-8}$ in norm. These are offline sensitivities before marginal balancing.

## Why the nine-site count fell

On the main grid, 14 improvements came at unchanged geometry and eight regressions came from dropping the fitting halo. Of the 47 calls that changed from 6/8 to 6/6, 39 retained their passes. None of the eight losses was in the low bin. For example, at $N=9,V=.5,t=.5,p=0$ the published 6/6 escalation statistic was .03397. With the new target it fell to .00422, below the .005 trigger. The guarded physical error rose from .915% at 6/8 to 1.841% at 6/6. This is a concrete case where the local checks became too optimistic. The [eight regressions](summary.json) remain in the score. A future test could use the size of the marginal-balancing displacement as an independent reason to query a larger context.

The joint main misses comprised 160 support limits and 13 feasible actions missed before the cut. The largest new split, inherited exterior, final bond and temporary split rank were 128, 16, 128 and 256 respectively. The maximum submitted bond was 256. Requiring a whole-state cap of 128 at both ends would retain 320 published and 332 joint passes. All main lift defects were below $10^{-13}$.

## Cost and integrity

The 576-case totals were 143.71 solver seconds for published adaptive, 228.67 for joint and 899.76 for ranked. Joint used 723 proposals versus 772, with 44.75 seconds of rejected work versus 33.56. The observed joint cost ratio 1.59 passes the registered ceiling. The measurements were concurrent, precluding a speed claim. The full archive contains 3,210 charged calls, with 241.63 seconds of preparation and 341.26 seconds of observation including 2.94 seconds for the matched target diagnostics. Peak RSS was 621.4 MiB.

All submitted tensors matched their comparator digests. Before adaptive validation the input guard rejected four attempted reconstructions at the first item in a worker. No solver ran on those mismatching copies. [Replay details](REPLAY.md) record the process layout and [rejected digests](exports.json). No post-solve retry, spectral repair, sign alignment or change in cutoff was used to improve these results.
