# Does finite-collar loss choose the left/right allocation?

On the uniform odd absorbing ring at α = .05, giving more buffer to the **left** of the clock reduced the total support needed for the 1% trajectory target. The finite-collar CMI loss ranked the individual gate errors well and selected the wrong allocation for that trajectory at both 12 and 16 sites. At α = .15 on 12 sites it selected an allocation that passed and closely matched the lowest measured trajectory error. [Rank and target results](results/directional_cmi_selection.json)

The support is $(j-1,j,j+1)$, with the absorbing update on $(j-1,j)$. For each total buffer we tested every split into left and right contiguous sites, up to one exterior site. $C$ is the next site on each side, merging duplicate sites when the two meet. We measured the loss $I(S:C\mid B,Q_S)-I(S':C\mid B,Q_S)$ and the signed error of one controlled rotation on the same exact continuous-time global root. The 11,016 measurements cover sizes 12 and 16, rates .05, .15 and .80, both preparations, both inequivalent dimer centers and times 0, .01, .125, .25, .5, 1, 2, 4 and 8. Clock exposures equal half the maximum trajectory step, .125 and .0625 at the two sizes. The single-clock measurements use exact physical source states. The trajectory comparison uses the amplitude-only lift and no spatial truncation. [All single-clock measurements](results/directional_cmi_probes.csv.gz) · [Trajectory measurements with predictor values](results/directional_cmi_joined.csv)

Across 1,293 comparisons holding width, time, center and state fixed, the median Spearman correlation of loss with single-clock error was 1.00. The best loss selected a best single-clock error in 80.8% of cases. Restricting to at least five distinct allocations gave 864 comparisons, median correlation .976 and 80.2% correct choices. This test omits constant curves, the one-exterior-bit limit, and variations below $10^{-12}$ nats or $10^{-8}$ in the signed residual. [Within-width rankings](results/directional_cmi_fixed_width.csv)

The table uses the narrowest **tested** width with any passing trajectory at the 1% target. The predictor takes the allocation with minimum maximum loss over orientations and source clocks. The forecast is conditional on that width, which was identified from the measured trajectories.

| Uniform odd case | Width and passing choices | Minimum-loss allocation and peak trajectory error | Lowest measured error and allocation |
|---|---|---|---|
| $N=12$, α = .05 | 9, 1 of 7 | 3 left / 3 right, **.01816** | **.00884**, 4 left / 2 right |
| $N=12$, α = .15 | 10, 5 of 8 | 4 left / 3 right, **.00506** | **.00503**, 5 left / 2 right |
| $N=16$, α = .05 | 12, 2 of 10 | 5 left / 4 right, **.01273** | **.00782**, 6 left / 3 right |

At 12 sites and α = .05, the 3/3 fit genuinely had lower peak one-clock error than 4/2 (.000289 versus .000406). Replacing collar loss with the exact global one-clock residual, or integrating either root-error proxy over the source clocks, still selected 3/3. The analogous substitution on 16 sites again selected 5/4. The greedy local objective misses how successive errors combine during the left/right sweep.

At 12 sites with dimers, all three rates first passed at width 11, where fixed global parity determines the single remaining exterior bit. The 12-site active uniform control and 16-site absorbing dimer control at .05 likewise first passed at their parity-complete widths. On each of these widest grids only the symmetric split was measured, so they do not test a predictive preference among orientations. Across smaller widths with at least three measured allocations, the median within-width rank correlation of peak collar loss with peak *trajectory* error was .842 in the uniform preparation (15 groups) and .071 in the dimer preparation (13 groups). For example, at 12 dimer sites and α = .05, width 10, minimum loss selected 7/0 with trajectory error .700. The best observed split 2/5 reached .0705. Every width-10 dimer trajectory missed.

The joined trajectory set contains 162 profiles at 12 sites for all three rates and 42 profiles at 16 sites at .05. The .15 and .80 sixteen-site directionality rankings use the exact single-clock diagnostics only. No joined trajectory met .001 on these two fixed time meshes. The near-global controls and the independent finer-step benchmarks in the main report distinguish time discretization from recovery errors.

Run from the repository root after reproducing the directional trajectories with the asymmetric driver. The summarization-only command joins the existing journals and does not rerun the probes.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
p=transition_tdvp.swssb_conditional
python3 -m "$p.directional_cmi"
python3 -m "$p.directional_cmi" --summarize-only
```
