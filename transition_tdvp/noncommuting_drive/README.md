# Noncommuting kicks between bath sweeps

[Four-page vector PDF](figures/comparison.pdf) · [Spatial profiles](figures/spatial.png) · [Central pair](figures/central.png) · [Full histories](figures/events.png) · [Controls and costs](figures/controls.png) · [Methods and reproduction](METHODS.md)

**Small bath CMI loss alone did not keep the interacting lift accurate.** The first miss came at a coherent gate. At one cut the exact root requires a bond of at least 54 to reach 1%, while the lift keeps at most 32 there. **Optimized S-II-P passed every driven trajectory**, including those with repeated large losses. Its most expensive run had *small* loss.

## Four regimes

Open chain, $N=11$, preparation time $t=\ln 2$. Each of five sweeps updates pairs $(j,j+2)$ for $j=0,2,4,6,8$ with a stochastic $X_jX_{j+2}$ flip of probability $p$. After sweeps 1 through 4 a single three-spin pulse starts at $a=0,2,4,6$, respectively,

$$
U_a(V)=e^{-i\pi V Z_a Z_{a+1}/8}\ e^{-i\pi Y_a Z_{a+1}Y_{a+2}/4}.
$$

The right factor acts first and entangles spins even at $V=0$. The coupling sets the preparation and the extra $ZZ$ rotation. Changing $p$ leaves the preparation clock fixed.

All 16 continuous runs finished 29 events. Percentages below are **peak guarded** Frobenius errors against the principal root. Passing requires every upper bound strictly below 1%, including input and conversion. Peaks include diagnostics after a miss.

| $V$ | Bath $p$ | Large layers at 4 / 6 sites, out of 5 | Adaptive lift | First lift miss | Optimized S-II-P |
|---:|---:|---:|---:|---|---:|
| 0 | 0.000002 | 0 / 0 | **0.07419%** | Passed | **0.06935%** |
| 0 | 0.5 | 5 / 5 | 58.21473% | Bath 2, pair (2,4) | **0.49984%** |
| 0.5 | 0.000002 | 0 / 0 | 14.67293% | Kick 2, event 12 | **0.72049%** |
| 0.5 | 0.5 | 5 / 4 | 42.03063% | Bath 2, pair (2,4) | **0.45687%** |

### Where the error enters

- **Weak bath.** All loss upper bounds, including the actual lift windows, are below $2.10\times10^{-5}$ nats. At $V=0.5$, the second kick takes raw lift error from 0.2716% to 7.7438%. With the bath set to identity it reaches 7.7416% at the same kick. The [exact Schmidt tails](data/tails.csv) give a 6.99% error floor for bond 32 after site 2. Subsequent kicks raise the required single-cut ranks to 72 and 73.
- **Compression matters for both methods.** Direct conjugation preserves error. S-II-P uses a nearly lossless gate split. Replaying just the second kick on its interacting weak input with the lift's split policy takes error from 0.3562% to 7.7459%. This [matched check](data/kicks.csv) changes no continuous trajectory.
- **Repeated strong bath.** The first lift miss precedes every kick. The [fresh one-map probes](data/fresh.csv) at later layer peaks still miss in all 16 strong cases across $p=0.5,0.4$ and both couplings. At weak interacting events 15, 20 and 27, fresh errors are 0.189%, 7.74% and 9.21%. The first recovers when prior error is removed. The latter two incur substantial truncation again.

### The maximum moves

At $p=0.5$, the four-site maximum visits $j=2,0,2,4$ in the four later layers. At $V=0$ the central pair sees zero loss in layers 2–4 while the maxima are 0.217, 0.351 and 0.240 nats. At $V=0.5$ the six-site layer-3 maximum is intermediate at 0.0728 nats. The other three later layers are large.

Undriven half mixing becomes stationary after one sweep. The archived uniform $R_z(\pi/4)$ drive on even sites produces only one additional large layer, at $V=0$ and width four. Moving to $p=0.4$ under the new pulses preserves both large-layer counts. S-II-P peaks at 0.4121% and 0.4789% for the two couplings.

### Accuracy and cost are separate

On the interacting weak path S-II-P took **648 wall seconds**, including 598 seconds for the last ten bath maps, with a peak bond of 300 and peak resident memory of 1,757 MiB. The corresponding half-mixing path took 38.3 seconds. For the common accurate prefix of the weak path through event 11, the lift and S-II-P took 0.557 and 15.97 seconds. Single-run timings depend on machine load.

These finite trajectories separate bath loss, coherent compression and inherited error. They establish neither a Markov-length transition nor a general complexity law.

[Path summaries](data/summary.csv) · [Every grade](data/events.csv) · [Physical reference](data/reference.csv) · [Layer maxima](data/layers.csv) · [Loss counts](data/regimes.csv) · [Matched timing](data/matched.csv)
