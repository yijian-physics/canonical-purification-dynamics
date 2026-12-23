# One-map bias and inherited error

[Cold and propagated measurements](restart.csv) · [Feedback ablations](history.csv) · [Frozen control replay](development/restart.csv) · [Implementation](restarts.py)

## Diagnostic design

Each of the five production algorithms is evaluated on 45 selected bath events. These include all 25 maps of `s11c-5`, early and late revisits to the first site pair in `s11c-20`, two original weak maps in `r11c`, a first-layer and a fixed-state update in `r9d`, and six revisits in `z9d`. The driven checks include the rotations in the replayed history. Only bath maps increment `k`.

Let $R_k$ be the numerical principal root. For a fresh update initialize the algorithm at the common physical export of $R_{k-1}$, with its original planned horizon and empty history. Apply the requested map once, yielding $C_k$. For the production value $Y_k$, load the saved physical output, verify its hash and replay the selected algorithm step from the actual propagated state. The two trajectories remain separate. No fresh target enters a production update, and diagnostic costs are excluded from performance measurements.

- `fresh` is $\|F_k\|_F$ for $F_k=C_k-R_k$. `propagated` is $\|E_k\|_F$ for $E_k=Y_k-R_k$.
- `difference` is $\|D_k\|_F$ for $D_k=Y_k-C_k$. This includes nonlinear response to inherited input error, valid memory and any change in numerical decisions such as window or rank. It is a measured difference between outputs, without an assumption of linear transport.
- `cos_difference` compares $F_k$ and $D_k$. `cross_term` is $2\,\mathrm{Re}\langle F_k,D_k\rangle$. Every row checks $\|E_k\|_F^2=\|F_k\|_F^2+\|D_k\|_F^2+2\,\mathrm{Re}\langle F_k,D_k\rangle$.
- `cos_prior` compares $F_k$ to $E_{k-1}$. `cos_layer` compares fresh errors on consecutive visits to the same support. Both use the fixed physical spin basis, including across rotations. Cosines are blank for vectors smaller than $2\times10^{-6}$ or where no adjacent visit is sampled. Roundoff excursions at the unit endpoints are clipped. Values on small vectors should be interpreted cautiously. Collinearity alone does not determine the magnitude of accumulated error.

The undriven reference uses the archived compact observer. In physical coordinates write $P$ for its isometric embedding. With $x=P^\dagger X$, $y=P^\dagger Y$ and target coordinates $a,b$, the signed-error inner product is

$$
\mathrm{Re}\langle X-Pa,Y-Pb\rangle
=\mathrm{Re}\left(\langle x-a,y-b\rangle+\langle X,Y\rangle-\langle x,y\rangle\right).
$$

A physical MPO contraction supplies the full $\langle X,Y\rangle$, retaining any components outside the observer space. QR of the MPO difference supplies $\|Y_k-C_k\|_F$. The [unit test](restart_test.py) compares with explicit spin matrices and complex operators that leak outside the sector. Driven restarts use full spin matrices with the reference root embedded in the entire even sector.

The [pre-optimization check](development/restart.csv) used the predecessor’s $10^{-10}$ export and full matrices for the two defaults. The five-arm sweep shares one export at $10^{-8}$ for the undriven probes and uses a full tensor-train decomposition for the driven probes. This reduces the diagnostic cost of high-rank exports. `input_gap_bound` records the sum of measured export losses or the dense discrepancy, separate from `input_radius`. `fresh_upper` adds the output reference radius and $2\times10^{-6}$ guard. It grades the resulting output for that numerical input. No continuity in the solver’s rank or window decisions is presumed. Compare `input_bond` and `live_input_bond` as well as `width` and `live_width`.

A read-only wrapper copies the predictor and trimmed target before the first correction of the final projected attempt. `seed_error` uses the signed principal-root metric. `seed_local` and `corrected_local` use the solver's three-site density check relative to the trimmed target. The `live_` fields are measured on production inputs.

## History test

For both lift arms, a duplicate of the replayed controller loses only its numerical messages immediately before a selected step. The physical input, virtual frame and planned horizon stay fixed. `without_history` is the resulting global error. `history_shift` is the distance between the two outputs. The selected improved lift is memoryless. The [separate feedback probes](history.csv) repeat this experiment on both the fixed-width and expanded-window variants with revisit feedback enabled. These one-step counterfactuals measure the effect of current feedback. Earlier accepted corrections remain in both inputs. The full-trajectory comparison appears in [ablations](ablation.csv).

## Results on the split endpoint

Raw global signed-root discrepancies are percentages. Maxima are over the selected events, so the 20-layer values characterize the first support at maps 1, 6, 11, 16, 61, 66, 71, 86, 91 and 96. Use [per-map scores](per_map.csv) for full guarded trajectories. Alignment is the median same-support fresh-error cosine in layers 3–5 of the five-way split.

| Algorithm | 5 fresh max | 5 propagated max | Alignment | 20 fresh max | 20 propagated max |
|---|---:|---:|---:|---:|---:|
| Lift | 0.15536% | 1.17759% | 0.99827 | 0.00130% | 1.37061% |
| Improved lift | 0.15536% | 0.15076% | 0.99837 | 0.00130% | 0.14191% |
| S-II-P | 0.51672% | 3.51007% | 0.99787 | 0.23635% | 6.04835% |
| Depth rule | 0.10306% | 0.91161% | 0.99460 | 0.04200% | 2.00174% |
| Improved S-II-P | 0.00537% | 0.01699% | 0.91108 | 0.00474% | 0.00956% |

All 72 repeated default probes agree with the tighter-export reproduction to within $1.89\times10^{-9}$ absolute fresh error. In layers 3–5 of the five-way split the minimum fresh alignment is 0.98935 for the original lift and 0.99459 for the original S-II-P. The improved lift retains nearly the same alignment and fresh maximum while reducing the maximum propagated discrepancy by a factor of 7.8. It uses six sites on nine live calls where the cold export uses five, including map 6. The cold curve alone therefore misses a crucial change in the propagated algorithm.

On map 6 the original S-II-P seed misses by 2.59867%. One correction gives 0.07072% local density residual but 0.40509% global root error. By map 10 the propagated error reaches 1.02657%. The depth rule starts from the same map-6 seed and reaches 0.03183% global error after two corrections. The new seed starts at 0.09764% and reaches 0.00208% after one correction. Even on the 20-way split where the new method shows median cosine 0.99992 across sampled adjacent visits from layer 3 onward, the much smaller repeated increment limits the resulting error.


## Original and driven repeats

On the original weak interacting repeat `r11c`, fresh lift errors at map 18 agree at 0.6873%. The propagated errors are 3.8713% for the default lift and 0.9159% for the improved lift. The improved S-II-P reaches 0.0591% propagated error there, compared with 0.6610% under the depth rule. These are individual observations. A guarded pass requires every event.

At half mixing in `r9d`, the first visit to the second support already gives 23.6242% fresh error for the original lift and 14.2687% for the improved lift. This is an immediate local failure. When that support reappears at map 6, the reference state is fixed by the repeated map. The fresh discrepancy falls to 0.03754% for both lifts, while propagated errors remain 17.9709% and 5.1802%. A small current increment cannot undo the earlier failure. The improved S-II-P and the depth rule are already accurate on map 2, at 0.16164% and 0.08451% fresh error.


The rotations in `z9d` reactivate the repeated half-mixing channel. At the second visit to the second support (bath map 6), the fresh lift errors are 10.8260% and 8.5042%. Over the six driven revisits the largest propagated errors are 23.3378% and 16.2899% respectively. Both default and improved S-II-P reach at most 0.3327% on these revisits, with 0.3268% under the depth rule.

## What history changes

On the five-way split, erasing the original lift memory alters 10 of 25 outputs by more than $10^{-10}$ in Frobenius norm. Nine retained-memory outputs have smaller errors on that same input. The trajectory still exceeds 1%. In the new fixed-width feedback probe, 17 of 25 updates accept a message and 14 of those have smaller measured global errors. With expanded support and context balancing, 18 accept a message and only seven have smaller errors. The largest absolute change in the global score in either feedback probe is under 0.000038 percentage points, below the scoring guard. The signs of these tiny differences give weak evidence. Expanded support and context balancing already deliver 0.15076% peak error with no message. Adding feedback yields 0.15078%. This comparison supports dropping the message in the selected lift.

## Reproduction

From the repository root, use the production environment and the same `ACC_OUT` and `MULTI_SCRATCH` as the workers. Run the offline step after the production and ablation workers, before removing snapshots. The original development reproduction used fresh predecessor workers at the two frozen defaults. To repeat the same probes on regenerated default snapshots, point the predecessor reader at the matching production logs for this run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=transition_tdvp.accumulation_control
STUDY_OUT="${ACC_OUT:-transition_tdvp/accumulation_control}" python3 -Bu -m "$d.restarts" --baseline
python3 -Bu -m "$d.restarts"
```

For a partial recomputation, choose `--keys s11c-5 s11c-20` and/or `--methods lift local`. Run `--collect` once all key and method checkpoints have been produced. The following checks work directly from committed evidence without the worker snapshots.

```sh
python3 -Bu -m transition_tdvp.accumulation_control.restarts --verify
python3 -Bu -m pytest -q transition_tdvp/accumulation_control/restart_test.py
```
