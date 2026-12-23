# How much does a large-loss bath update cost?

**Spin preparation is excluded from every timing.** This study starts from the physical principal-root MPO of the original interacting chain without added screening. It measures one local channel or a complete ordered bath layer on that input. It makes no end-to-end simulation speed claim.

[Methods and pseudocode](METHOD.md) · [Replay](REPLAY.md) · [Scores](scores.csv) · [Map diagnostics](maps.csv) · [Paired data](paired.csv) · [Code](solver.py)

## Verified reach

- **Single interacting update, 17 sites.** At $V=.5$, $t_c=\ln2$, the second half-mix took 27.61 s, 22.28 CPU s and 429 MiB. The global signed error was .2643% before the reference allowance and **.3959%** after it. Physical loss is at least .26502 and .14143 nats at widths four and six. The shortcut was disabled.
- **Complete interacting layer, 17 sites at the crossing.** A fixed three-correction follow-up completed eight maps in **177.33 s** and 663 MiB. The worst guarded error was **.8131%** on map six, falling to .775% at the endpoint. The frozen default reached 15 sites. Both obey the same 360 s layer budget.
- **Both nearest neighbors as well as the crossing.** At $t_c-.001,t_c,t_c+.001$, all three layers passed through **15 sites at $V=.5$** and **13 sites at $V=1.4$**. The stronger-coupling extension used a separate fixed cap of 64. All 48 seven- and nine-site layers passed under the frozen policy, as did all 12 eleven-site clocks at $V=.5$.
- **Separate joined system, 17+17.** Default orbit reached .3318% in 12.00 s. The general projected solve with orbit blocked reached .5203% in 10.73 s. These are single observations. The join uses two independently supplied halves.

The [plan](PLAN.md) and [run matrix](matrix.json) predate tuning. [Frozen defaults](frozen.sha256) were tested on four unseen inputs. Subsequent fixed settings are exploratory. No automatic rule choosing the best setting per case is claimed. The [clean checkout](recheck.txt) reproduced every checked signed distance exactly, including the 17-site layer and both 17+17 joins. All grades use the input and **every** accepted physical prefix, with signed error plus the appropriate radius and numerical guard strictly below 1%. All common preparation, independent loss measurements, reference generation and observation are recorded separately. The cold budgets were 180 s per isolated channel or join, 360 s per layer, 600 s per in-job observer and 2 GiB per worker.

## Independent clocks and propagated errors

Each row starts from a new physical spin root at its own clock. Apply $X_j X_{j+2}$ mixtures in increasing even $j$ with probability $1-e^{-t}$. The observed path includes the exact half-mix at $t_c$ and both the complementary exposure and deterministic flip for $t>t_c$. No reference replacement is made. Listed percentages are worst guarded signed distances. Costs are first observations for the indicated policy.

| $V$ | Sites | Policy | $t_c-.001$ | $t_c$ | $t_c+.001$ | Critical layer s |
|---:|---:|---|---:|---:|---:|---:|
| .5 | 7 | Default | .1171% | .1177% | .1131% | .38 |
| .5 | 9 | Default | .2069% | .2074% | .2086% | 7.34 |
| .5 | 11 | Default | .3391% | .3422% | .3532% | 43.44 |
| .5 | 13 | Default | .5326% | .5449% | .5301% | 114.83 |
| .5 | 15 | Default | .7591% | .7752% | .7737% | 179.75 |
| .5 | 17 | Three corrections | — | .8131% | — | 177.33 |
| 1.4 | 11 | Cap 64 | .5101% | .5135% | .5161% | 133.62 |
| 1.4 | 13 | Cap 64 | .7149% | .7170% | .7078% | 214.22 |

The default also passed the eleven-site $V=1.4$ crossing at .4019% in 203.17 s. The largest errors over all 12 clocks were .2523% and .4435% at seven sites, .4689% and .6279% at nine, respectively for $.5$ and $1.4$, and .7250% at eleven for $.5$. We prioritized the nearest clocks beyond that grid. No off-crossing 17-site reference was available.

![Cold size ladder, guarded errors, and independent layer times](scaling.png)

The [17-site observer](large/README.md) initially supplied convergence estimates. Independent sector sums on the same tensor hashes subsequently bounded all nine physical references with radii no larger than .001323. At prefix six the signed difference .006830625 plus .001298081 and .000002 gives .008130706. The default lost its guarantee on map five (.010005 upper) and stopped provisionally on map seven. Its worst lower bound was .009033, so the incomplete run is inconclusive. Tighter cap-48 and cap-54 profiles also failed to certify. In a controlled test at cap 44, incoming tolerance .001, linear tolerance .0054 and at most 16 initial iterations, **two corrections stopped on map six**. Changing only the count to three passed. That change improved the eleven-site peak from .369% to .214% but worsened nine sites from .214% to .239%.

**Offline cost matters for replication.** The refined density cost 114.16 s and the two witnesses needed for the isolated test cost 353.13 s. The full set of nine witnesses cost 1,021.32 s in total, each under 600 s. The 15-site upper neighbor also required a resumed offline export totaling 758.31 s including spin evolution. These are shared bank extensions. The 17-site layer's own grading took 2.37 s. A single 600 s allowance for all from-scratch reference construction would exclude the full 17-site layer. All bounds follow the repository's double-precision convention with explicit numerical allowances, without interval arithmetic.

## Does the gain survive the whole layer?

Yes at nine sites. For each shared task, choose the fastest passing prior setting in the [initial measurements](matched.csv) among stock, bounded trial with fallback, relaxed and tuned when available. Run three fresh pairs in AB, BA, AB order on one host with one BLAS thread. Ratios are medians of paired wall times. Time and RSS columns show separate marginal medians. These compare a common 1% requirement. Achieved errors differ.

| Task | Prior | Old → new s | Wall ratio and range | CPU ratio | RSS MiB old → new | Guarded % old → new |
|---|---|---:|---:|---:|---:|---:|
| 9 interior | Relaxed | 21.71 → 2.78 | **7.81×** (7.69–8.20) | 6.89× | 152 → 170 | .8091 → .4674 |
| 9 critical second | Stock | 15.50 → 1.84 | **7.14×** (5.56–8.41) | 6.35× | 149 → 109 | .0037 → .1618 |
| 9 critical layer | Tuned | 59.29 → 8.30 | **6.70×** (6.62–8.25) | 6.57× | 180 → 123 | .1295 → .2074 |
| 7 critical layer | Tuned | .825 → .392 | 2.11× (1.71–3.26) | 2.36× | 76 → 77 | .0003 → .1177 |
| 7 interior | Trial | .158 → .149 | 1.06× (.71–1.30) | .89× | 68 → 71 | .3162 → .3103 |

Interior rows use $V=1.4,t=.85,u=1/8$. Critical rows use $V=.5$. The best speedup is on an **intermediate-loss** control and increases median RSS. All 14 historical seven-site high-loss interiors passed both the bounded trial and the new method, with new peak .363% or less. The new default lost 12 of those 14 initial timing comparisons. The trial missed both seven-site layers at .01. Across 57 shared passing initial comparisons the default was faster on 38. Host load varied substantially. Only the repeated pairs support the quoted speedups.

Nine-site second-map loss was $(.265444,.144818,.000288)$ nats. In isolation its exact pre-map input gave .1618% error with 24 products. Within the layer its propagated input gave .206% with 25 products. One forced correction alone passed in isolation at .698%, then missed on the second map of the layer at 1.102%. The tighter three-step profile reduced the default layer peak from .207% to .109% and raised products from 90 to 170.

## What sets the cost?

![Cold cost against accuracy and map CPU against loss and working bond](cost.png)

- On the nine-site stock interior, operator products took 8.71 of 9.75 s, frame/setup .115 s, source .205 s and retraction .469 s. The stock second mixture spent 2.86 of 3.43 s on products, .072 s on setup, .115 s on source and .274 s on retraction. Stock peak working bond was 320 on both. The default reduced products from 294 to 10 and 103 to 24, and work bonds to 288 and 123. The old bounded trial retried both.
- On 96 dependent nine-site maps, CPU time had Spearman correlation .96 with peak working bond and .60 with four-site loss. The first two $.5$ crossing maps had $L_4=.004345,.265444$ and $L_6=.000360,.144818$, yet both had effective input/target/difference ranks 16/16/18 and supported velocity ranks 26 and 24. The nine-site interior has $L_4=.097375$ versus .103581 at seven and ranks 53/55/91/103. [Physical scan and ranks](bank/README.md) include all three additional high-loss cases, their lower-loss controls and transfer tests. All passed. The four frozen holdouts at $V=.83$ gave .357% on the rotated seven-site interior, .113% on the nine-site second mixture and .101% and .329% on the two layers. The rotated test is a covariance check. It changes both input and map.
- [Exterior scrambling](controls/README.md) at nearly zero loss raised stock input bond from 4 to 64 and cost from .053 to 1.15–1.35 s despite fewer products. At fixed padded bond 64 the low-loss family took 104–105 products versus 54 at high loss. These diagnostics, the size series and the dependent correlations suggest that rank and convergence explain more of the observed cost. They establish no universal complexity law.
- **Repeated projected Sylvester products remain the first bottleneck.** The passing 17-site layer spent 141.10 of 177.33 s on 341 products, 16.68 s forming sources, 10.03 s on setup and 7.11 s on retractions. Peak work bond was 132 and final bond 44. The maximum relative linear residual reached .049. Neither the local check nor this residual is a signed-error certificate.

## Negative results and limits

All four prior policies hit a source workspace guard on five larger inputs. At $V=1.4$ the default single updates at 11 and 13 hit 180 s under load. Cap 64 passed in 24.01 and 38.45 s at .413% and .584%. At 11 the pilot cap 36 missed at 1.635%. Tightening just the solve changed it to 1.629%, while increasing just the cap to 68 gave .419%. At nine the [late residual enrichment](enrich/README.md) reached 1.945% on the interior versus 1.797% for unrestricted late expansion. Starting wide reached .657%. [Block solves](block/README.md) showed no reliable cache or Jacobi benefit. One extra Newton step increased signed error from .071% to 3.179% despite only .131% density defect.

At 25 and 33 sites [physical lower bounds](large/loss.csv) still establish high loss through six sites. The default timed out at 25. With cap 40 both returned in 36.73 and 44.04 s with distances .349% and .408% to extrapolated roots. **Neither has a verified physical signed grade.** Full layers there were deferred. No trajectory linking different clocks was tested. The [bridge repeats](controls/README.md) gave 4.83× (4.69–7.14) on the forced 7+7 path. A 9+9 relaxed timeout rules out a three-pair claim there. The [archive](REPLAY.md) preserves pilot failures, regressions and resource stops as well as passes.
