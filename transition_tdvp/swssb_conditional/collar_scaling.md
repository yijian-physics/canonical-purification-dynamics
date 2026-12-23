# Finite-collar CMI loss through 256 sites

At fixed buffer and physical time, the measured local channel information loss was similar on 32 and 256 sites. For the uniform odd preparation at time 8, a two-site buffer on each side and one more observed site on each side gave $(81.0\pm5.1)\times10^{-6}$ nats on 32 sites and $(81.2\pm3.2)\times10^{-6}$ on 256 sites at absorbing α = .15. The corresponding active α = .80 values were $91.3\pm4.8$ and $88.3\pm5.0$ in the same units. These are losses on a specified finite collar, evaluated on independent physical trajectories. The uncertainty shown combines sampling error and sensitivity to sampling bias. [32-site absorbing](results/collar_scaling_n32_a0.15_m262144.csv) · [256-site absorbing](results/collar_scaling_n256_a0.15_m32768.csv) · [32-site active](results/collar_scaling_n32_a0.8_m262144.csv) · [256-site active](results/collar_scaling_n256_a0.8_m32768.csv)

## Estimand and sampling

$S$ is the three-site clock support, $B$ holds $r=0,1,2,3$ adjacent sites on each side, and $C$ contains the **next one site on each side**. At physical times $0.5,2,8,16$ we estimate the marginal $p(s,b,c)$ and apply the exact single-clock kernel $K_h$ to $S$ at exposure $h=.125$. The journal gives the incoming $I(S:C\mid B,Q_S)$ and the channel-induced loss in nats. Conservation of $(B,Q_S,C)$ gives the local entropy formula

$$
\Delta I_C = I(S:C\mid B,Q_S)-I(S':C\mid B,Q_S)
=H(C\mid S',B)-H(C\mid S,B).
$$

Only a $5+2r$ site histogram enters. Sites beyond $C$ are traced out. Data processing yields $0\le\Delta I_C\le\Delta I_E$ for the full exterior. The physical process uses Poisson event counts and direct stochastic SWSSB clock updates on independently prepared rings. Each uniform odd trajectory contributes every translated window. The even dimer preparation has two inequivalent centers, whose histograms and uncertainties are retained separately. These measurements probe physical marginals independently of an evolving approximate canonical amplitude. [Sampler](scaling_mc.c) · [Window estimator](collar_scaling.py) · [Exact small-system comparison to the full exterior](locality.md)

The standard runs use approximately $2^{20}$ sampled center positions per size, rate and time, split equally between orientations for the dimers. There are 32 independent groups of complete trajectories. Each sample ring stays in its group at every observation time. At $N=32,64,128,256$ this gives respectively 32,768, 16,384, 8,192 and 4,096 independent trajectories per preparation and rate. Separate eightfold larger runs revisit α = .15 and .80 on sizes 16, 32 and 256. Each reported point estimates a marginal from the full collection of correlated translations and accounts for their dependence by resampling whole trajectory groups.

For the full plug-in estimate $f$, leave-one-group values $f_{-j}$ and $G=32$, the bias-corrected estimate is $Gf-(G-1)\bar f_{-j}$. We archive the raw estimate, corrected estimate, delete-group standard error, corrected first-half and first-quarter estimates, the occupancy of the histogram and the seed. Bias-corrected estimates may be negative near zero and are retained. The displayed resolution is the maximum of $1.96$ standard errors, the change from full to half, the change from half to quarter and the magnitude of the full-sample bias correction. This is an empirical, pointwise resolution measure. It does not control simultaneous uncertainty over multiple clocks, widths and rates.

## Buffer and phase dependence

Entries below give $10^6\Delta I_C$ at $N=256$, $t=8$ with the uniform odd input. The numbers following ± give the empirical resolution. The enhanced sampling budget applies at .15 and .80.

| α | $r=0$ | $r=1$ | $r=2$ | $r=3$ |
|---:|---:|---:|---:|---:|
| .05 | 159 ± 18 | 130 ± 14 | 43 ± 17 | 22 ± 42 |
| .15 | 408 ± 11 | 246 ± 6 | 81 ± 3 | 23 ± 12 |
| .30 | 873 ± 49 | 375 ± 25 | 130 ± 22 | 40 ± 101 |
| .44 | 1,255 ± 47 | 461 ± 36 | 158 ± 22 | 56 ± 93 |
| .80 | 613 ± 20 | 224 ± 9 | 88 ± 5 | 35 ± 12 |
| 1.0 | −0.5 ± 1.5 | −2.6 ± 6.2 | 0.2 ± 26 | 1.4 ± 101 |

At $r=2$, the near-transition rate .44 has the largest point estimate in this sample. The α = 1 uniform endpoint is stationary for each elementary channel, and the measured loss is consistent with zero at each radius. At $r=3$, the standard-budget estimates at .05, .30 and .44 fall below their resolution. [α = .05](results/collar_scaling_n256_a0.05_m4096.csv) · [α = .30](results/collar_scaling_n256_a0.3_m4096.csv) · [α = .44](results/collar_scaling_n256_a0.44_m4096.csv) · [α = 1](results/collar_scaling_n256_a1_m4096.csv)

| Sites, $r=2$, $t=8$ | Uniform odd, α = .15 | Uniform odd, α = .80 |
|---:|---:|---:|
| 32 | 81.0 ± 5.1 | 91.3 ± 4.8 |
| 64 | 73.8 ± 22.7 | 86.8 ± 25.4 |
| 128 | 73.2 ± 22.6 | 82.8 ± 23.8 |
| 256 | 81.2 ± 3.2 | 88.3 ± 5.0 |

The dimer input shows a stronger early transient. At $N=256$, α = .15, $r=2$ and an odd center, its loss was $788\pm15$, $40\pm5$, $72\pm6$ and $83\pm6$ in units of $10^{-6}$ nats at the four successive physical times. At α = .80 it was $1558\pm23$, $109\pm6$, $112\pm6$ and $110\pm7$. For comparison, the uniform odd input at $t=.5$ was consistent with zero at both rates at this radius. At $t=8$ the even/odd dimer centers gave $69.4\pm5.6$/$72.0\pm5.7$ for .15 and $112.0\pm6.6$/$112.4\pm5.9$ for .80. The small local losses at time 8 coexist with larger accumulated trajectory errors seen in the amplitude evolution.

## Validation and reproduction

We evaluated the same marginal, CMI and post-channel distribution exactly at 12 and 16 sites. The standard-budget comparison covers 576 values across the two sizes, six rates, both preparations, both dimer orientations, four times and four radii. The high-budget comparison adds 96 values at 16 sites. At $r=2$ the standard median absolute loss error fell from $3.89\times10^{-5}$ nats for the raw plug-in estimator to $4.91\times10^{-6}$ after bias correction. At $r=3$ it fell from $1.74\times10^{-4}$ to $1.10\times10^{-5}$. At the enhanced budget the corrected median absolute errors were $1.57\times10^{-6}$ and $1.08\times10^{-6}$ at these radii. Across radii the empirical resolution enclosed 92.4–98.6% of the exact standard-budget results. Of the 144 standard $r=3$ small-ring estimates, only 26 exceeded this conservative resolution. [Validation summary](results/collar_scaling_summary.json)

Run the following from the repository root. The sampler requires a C compiler, NumPy and SciPy.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=transition_tdvp.swssb_conditional.collar_scaling
python3 -m "$p" --sizes 12 16 32 64 128 256
python3 -m "$p" --sizes 16 32 256 --rates .15 .8 --windows 8388608
python3 -m "$p" --summarize
python3 -m pytest -q transition_tdvp/swssb_conditional/collar_scaling_test.py
```
