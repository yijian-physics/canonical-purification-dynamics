# CMI loss by pair and by layer

[Four-page vector PDF](figures/comparison.pdf) · [Spatial samples](data/spatial.csv) · [Central samples and layer ends](data/central.csv) · [All event grades](data/events.csv) · [Path summaries](data/paths.csv)

The five-map oscillation in the [original plot](../accumulation_control/figures/comparison.pdf) partly reflects **which pair is being updated**. In the early repeats the outer pairs have nearly zero four-site loss while interior pairs lose much more. Starting the next sweep brings the trace back to the left edge. At the same central pair $(4,6)$ the oscillation disappears, but a trend remains. In `r11a` the four-site loss increases on every visit, from $6.0486\times10^{-5}$ to $2.8668\times10^{-3}$ nats, a factor of 47.4.

| Five layers on 11 sites | Within each layer | Same pair across layers |
|---|---|---|
| Original probabilities | [Page 1](figures/original_spatial.png) | [Page 2](figures/original_central.png) |
| Fixed preparation time $t=\ln 2$ | [Page 3](figures/fixed_spatial.png) | [Page 4](figures/fixed_central.png) |

Both common windows agree on the loss bands below. Error columns give **peak guarded global error** over the whole trajectory. Every selected trajectory completed all 25 maps.

| Run | $V$ | $t$ | Per-map $p=q$ | Loss | Adaptive lift | Optimized S-II-P | First lift miss |
|---|---:|---:|---:|---|---:|---:|---|
| `r11a` | 0 | 0.01 | 0.0099501663 | Intermediate | 1.296% | 0.07690% | Layer 5, map 22 |
| `r11b` | 0 | $\ln 2$ | 0.5 | Large | 17.098% | 0.05426% | Layer 1, map 2 |
| `r11c` | 0.5 | 0.01 | 0.0099501663 | Intermediate | 1.296% | 0.07664% | Layer 5, map 22 |
| `r11d` | 0.5 | $\ln 2$ | 0.5 | Large | 33.725% | 0.3411% | Layer 1, map 2 |
| `low11b-0` | 0 | $\ln 2$ | 0.00004 | Small | 0.07360% | 0.000382% | Pass |
| `low11d-0` | 0.5 | $\ln 2$ | 0.00004 | Small | 0.2798% | 0.3559% | Pass |

**All first misses occur at $(2,4)$**, one map before the central sample. For example, the `r11c` lift has 0.916% raw error at map 18, first misses at 22 with 1.117%, then reaches 1.296% at 23. Crosses identify the measured first miss in the spatial panels. The central panels retain the true event in the table. Dashed segments lead to later diagnostic values.

**Half mixing is stationary after the first sweep.** With $U_j=X_jX_{j+2}$ the channel is $(1-p)\mathrm{id}+p\,\mathrm{Ad}_{U_j}$. At $p=1/2$ each map is a projection because $U_j^2=I$. The conjugations commute even on overlapping pairs, so after one sweep the physical density is fixed by each map. Both losses vanish within uncertainty in layers 2 through 5. An approximate root can still differ from the fixed principal root. At the last central visit the lift errors are 8.70% and 19.44% for `r11b` and `r11d`, respectively.

At the same preparation time, both methods pass the two small-loss paths. S-II-P also passes both large-loss paths. The lift has the lower peak on the small-loss interacting path. Changing $p$ also changes the channel and its trajectory, so the association alone does not establish causality.

## Reading the measurements

- For layer $\ell$ and position $i$, $j=2(i-1)$ and $k=5(\ell-1)+i$. Spatial points are sequential. The preparation time stays fixed. Central visits use maps 3, 8, 13, 18 and 23. Guarded peaks include every event through maps 5, 10, 15, 20 and 25.
- Loss is the decrease in $I(A:C\mid B)$ for the updated pair $A$, remaining window sites $B$ and exterior $C$. We plot shared four- and six-site windows independently of the adaptive gate width. After checking interval overlap, we use the local rows' signed loss and uncertainty. Both sources remain in the event table.
- A path is small when all loss upper bounds are at most $10^{-4}$ nats, large when any lower bound reaches 0.1, intermediate strictly between these thresholds and ambiguous for straddles.
- Raw errors are $100\lVert Y_k-\sqrt{\rho_k}\rVert_F$ from continuous trajectories. The upper bound adds the observer radius and $2\times10^{-6}$ before conversion to percent. Passing requires every upper bound below 1%. A lower bound at or above 1% is a miss. Straddles remain uncertain.

## Reproduce

~~~bash
bash transition_tdvp/cmi_loss_views/reproduce.sh
~~~

From the repository root this runs 13 tests, verifies input hashes, reconciles all scores and exports the PDF and 320 dpi PNGs. Add `--check` to verify byte identity. Select Python with `PDF_PY`. The rendering environment used Python 3.12.16, ReportLab 4.4.10, pypdf 6.21.4, Pillow 13.0.0 and Poppler 26.11.0 (`pdftoppm`).

The fetched [base](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/e21c549a4d1cf14aaad92cd75b7032673dbfe3b4) matched the reviewed SHA and passed the original `reproduce.sh verify`. [Extraction](measurements.py) selects `local` in `per_map.csv` and `tag=seed` in `economy_events.csv`, preserving `source` and using `parent` as run ID. Optimized S-II-P retains the projected midpoint solve and original tolerances. No new simulation or preparation costs enter.

[Plotting](figures.py) uses 150 unique bath events across six paths. Both comparisons include `r11b` and `r11d`. The join uses run and event. Common input (-1), conversion (0) and rotations count in grading. Only `xx` enters the profiles. Fields ending in `_pct` are percentages. [Input provenance](data/provenance.json)
