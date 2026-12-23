# What improved projected S-II-P?

[Method](SIIP.md) · [Comparison](summary.csv) · [Ablations](ablation.csv) · [Map diagnostics](per_map.csv)

**The initial guess explains most of the gain.** At $N=11,V=0.5,t=0.01$, `s11c-5` splits a fixed weak endpoint into five layers. `r11c` repeats the original exposure for five layers. Both are development paths. `s11c-20` tests the same fixed endpoint at 100 maps after freezing the controller. Each entry is the peak signed-root distance in percent across the full trajectory. Dashes denote unscheduled combinations.

| Policy or change | s11c-5 | r11c | s11c-20 |
|---|---:|---:|---:|
| Original | 3.5101 | 1.7349 | 6.2133 |
| Prior depth control | 0.9116 | 0.8829 | 2.1057 |
| Always two corrections | 0.3300 | 0.9260 | 0.4867 |
| Fixed scale 0.2 | 0.0912 | 1.1451 | 5.7297 |
| Incoming trim only | 3.7151 | 2.3588 | — |
| Retraction only | 3.5160 | 1.8123 | — |
| Solve tolerance only | 3.0414 | 0.1724 | — |
| Stopping only | 0.3419 | 1.7349 | — |
| Full except predictor | 0.0906 | 1.1144 | — |
| Overlap predictor only | 0.0303 | 0.0764 | 0.0237 |
| Full | 0.0170 | 0.0615 | 0.0099 |

Guarded full peaks were 0.0172%, 0.0617% and 0.0101%. The marginal search matched the overlap predictor on both development paths. Removing stopping alone left both full peaks unchanged. On 100 maps the prior depth control first missed at map 56. Halving or doubling the planning horizon gave 0.0165% or 0.0028% respectively. Doubling induced five retries.

## Cost of extra accuracy

Each cell gives full-path process CPU seconds and peak output/work bond dimensions. These single runs shared the machine. Use repeated paired timings for speed claims.

| Policy | s11c-5 | r11c | s11c-20 |
|---|---:|---:|---:|
| Always two | 1.28 · 6/25 | 1.31 · 7/31 | 4.96 · 5/25 |
| Overlap only | 0.75 · 4/20 | 0.64 · 5/20 | 2.87 · 4/20 |
| Full | 0.79 · 4/20 | 0.92 · 6/20 | 3.64 · 4/20 |
| Prior depth control | 1.78 · 12/51 | 5.56 · 16/83 | 8.32 · 13/56 (miss) |

The overlap predictor alone passed all three with fewer Krylov iterations. For instance, tighter tolerances raised the 100-map count from 598 to 1,462. The full controller still needed just one correction per map. Costs can increase on short paths. On `r11a-one` the full controller used 0.165 CPU seconds against 0.087 for prior depth control. On `r11d` the inherited large-exposure solver and full policy both peaked at 0.3409% with rank 44. Prior depth control stopped on budget after two maps.

## Can the residuals predict accumulation?

On `s11c-5` map six the incoming trim shift was zero for both original and full policies. With overlap 0.09231 the full predictor reduced the conjugated-image coefficient from 0.04483 to 0.01822. The correction norm fell from 0.02222 to 0.00097 and the local density mismatch from $7.08\times10^{-4}$ to $1.26\times10^{-6}$. These live inputs had evolved separately.

In `probe-s11c-5-trim` the first warning at map six preceded the first miss at ten. In `probe-r11c-no-seed` warnings began at eleven, yet map 23 crossed 1% without a contemporaneous warning. The projected defect was $4.25\times10^{-6}$ and estimated remainder $2.55\times10^{-4}$ against an allowance of $4\times10^{-4}$. Conversely, `r11d` warned twice and passed. These diagnostics measure the current update. They cannot certify accumulated signed-root error or positivity.
