# Small gate losses inside the SWSSB phase

At $`\alpha=0.8`$, the one-seed preparation has divergent ordinary Markov length on rings. Yet a connected polar trajectory with a nine-site window reaches $`T=1`$ with signed root error $`0.00150`$ on 16 sites. The state moves $`0.226`$. The small quantity is the information **lost by a local clock**, even when the incoming conditional mutual information (CMI) is close to $`\log 2`$.

This uses the [same clocks and initial states](../swssb_unconditioned/theory.md) as the earlier study. Start with one defect, independently flip the endpoints of each edge with probability $`1/2`$, and discard all outcomes. No numerical step records global parity or conditions on it. The rings retain the entire exterior in CMI. The active-side rates $`0.65,0.8,0.95`$ lie above the [reported bulk threshold near $`0.44`$](https://arxiv.org/html/2605.29113v1). Our runs test bounded-time evolution, including $`\alpha=1`$ as a stationary control.

## Why there is a small-loss regime

For an exact input $`P`$ to a triple channel $`K(y\mid s)`$, write $`B`$ for both buffers and $`E`$ for all other sites. Use the path law $`R=P(b,s,e)K(y\mid s)`$ and its output marginal $`Q(b,y,e)`$. The loss in nats satisfies

$$
L=I_P(S:E\mid B)-I_Q(Y:E\mid B)
=I_R(S:E\mid B,Y)
=\min_g\mathbb E_Q D\big(R(S\mid b,y,e)\Vert g(S\mid b,y)\big).
$$

The minimizer is the posterior $`R(S\mid b,y)`$ by the relative entropy chain rule.

Here is a direct comparison to independent fair bits. For the proof only, define $`H(x)=(-1)^{\sum_i x_i}`$ and $`\beta=1-2p`$ for initial seed probability $`p`$. At any matching prefix, including split prefixes, the [conservation identity](../swssb_unconditioned/theory.md) gives $`P_\beta=(1+\beta H)P_0`$, where subscript zero denotes the fair product preparation. Each nonzero path preserves $`H`$, hence

$$
R_\beta(b,s,e,y)=(1+\beta H(b,y,e))R_0(b,s,e,y).
$$

At fixed $`b,y,e`$ this weight cancels from the conditional distribution of $`S`$ wherever $`Q_\beta`$ is positive. In the variational formula choose the **fair** posterior $`g=R_0(S\mid b,y)`$. Each divergence is nonnegative and $`Q_\beta\le(1+|\beta|)Q_0`$. Therefore

$$
\boxed{L_\beta\le(1+|\beta|)L_0\le(1+|\beta|)I_{P_0}(S:E\mid B).}
$$

The [bounded-time fair-law estimate](../swssb_unconditioned/theory.md) makes the right side exponentially small with buffer radius $`r`$, uniformly in ring size. For the definite seed $`\beta=-1`$, the incoming CMI has a positive lower limit along $`N=3+4r`$ for any bounded exposure. Thus a divergent Markov length and exponentially small clock loss coexist. The argument works at all rates, so this observation alone cannot locate the phase boundary.

For the [whitened polar gate](../swssb_unconditioned/bounds.md) fitted on the exact prefix, the ideal one-step signed error is at most $`\sqrt{2L_\beta}`$. At fixed time the comparison permits $`r=O(\log(m/\epsilon))`$ for $`m`$ exact-input gates and total split-trajectory error $`\epsilon`$ by the triangle inequality. This is an existence bound on a sequence of local gates. Obtaining its marginals, evolving approximate amplitudes and compressing their tensors can add costs and errors.

## Exact split prefixes and connected lifts

[swssb.py](swssb.py) advances two signed roots independently. Each gate sees the window marginal of its own squared amplitudes. The plane rotation maps the two conditional roots along their span. The polar gate uses the full local kernel. A separate all-word probability vector follows the split physical trajectory. For each clock we compute $`L`$ as a nonnegative sum of conditional KL divergences to avoid subtracting nearly equal CMIs. The exact population never enters the trajectory fit.

The table uses $`N=16`$, $`\Delta t=0.25`$, forward and reverse sweeps of duration $`\Delta t/2`$ per clock and $`T=1`$ (128 gates). The window width is $`W=3+2r`$. CMI minima and loss maxima cover every clock. Errors are maxima at sweep endpoints through $`T`$ of the signed Euclidean distance to the [unsplit continuous-time root](../swssb_unconditioned/reference.py). Motion is the same distance for the unchanged initial state.

| $`\alpha`$ | $`W`$ | Min CMI | Max $`L`$ | Motion | Polar | Plane |
|---:|---:|---:|---:|---:|---:|---:|
| 0.65 | 9 | 0.693032 | 5.07e-7 | 0.3768 | 0.002056 | 0.2793 |
| 0.80 | 3 | 0.693147 | 1.24e-4 | 0.2258 | 0.032217 | 0.1662 |
| 0.80 | 5 | 0.693147 | 3.06e-5 | 0.2258 | 0.009725 | 0.1660 |
| 0.80 | 7 | 0.693139 | 3.30e-6 | 0.2258 | 0.003126 | 0.1661 |
| 0.80 | 9 | 0.693124 | 4.69e-7 | 0.2258 | 0.001502 | 0.1662 |
| 0.80 | 11 | 0.693121 | 5.70e-8 | 0.2258 | 0.001215 | 0.1662 |
| 0.95 | 9 | 0.693147 | 9.16e-8 | 0.0596 | 0.000592 | 0.0435 |
| 0.95 | 11 | 0.693146 | 1.38e-8 | 0.0596 | 0.000370 | 0.0435 |

At $`\alpha=0.8`$, $`W=9`$, changing the seed probability from one to $`1/4`$ or $`1/2`$ changes the maximum incoming CMI from $`0.693147`$ to $`0.130812`$ or $`3.53\times10^{-6}`$. All three maximum losses agree at $`4.69\times10^{-7}`$ and polar errors at $`0.00150`$. A [noisy distant pair](../swssb_unconditioned/bounds.md) under the same clocks loses up to $`0.0803`$ nats and the polar error reaches $`0.455`$.

**Accumulation.** Let $`X_i`$ be the exact split root before step $`i`$, $`U_i`$ the polar fit on $`X_i`$, and $`O_i`$ the polar gate actually used. With the implementation floor $`c=\log(1+8\times10^{-24})`$, unitarity gives the following endpoint bound, up to floating-point error, with $`d_{\rm split}`$ the peak split versus unsplit discrepancy.

$$
d_{\rm polar}\le d_{\rm split}+\sum_i\|O_iX_i-X_{i+1}\|
\le d_{\rm split}+\sum_i\left(\sqrt{2(L_i+c)}+\sqrt{2c}+\|(O_i-U_i)X_i\|\right).
$$

At $`0.8`$, $`W=9`$ the two upper bounds are $`0.00575`$ and $`0.04033`$. At $`0.95`$, $`W=11`$ the second bound itself reaches $`0.00611`$. These are diagnostics requiring the exact trajectory. At $`0.8`$, $`W=9`$ halving $`\Delta t`$ lowers the split error from $`0.001183`$ to $`0.000299`$ and the polar error from $`0.001502`$ to $`0.001016`$. Loss summed over clocks barely changes ($`1.057\times10^{-5}`$ to $`1.046\times10^{-5}`$).

**Time dependence.** With $`\Delta t=0.25`$, $`\alpha=0.8`$ and $`W=9`$, the peak polar error rises to $`0.00629`$, $`0.02756`$ and $`0.08587`$ through $`T=2,4,8`$, respectively. By $`T=8`$ the maximum loss reaches $`6.74\times10^{-5}`$ and 1024 gates have accumulated. The short-time result gives no fixed-width long-time guarantee.

## Larger rings

[swssb_mps.py](swssb_mps.py) uses plain MPS, cap 16, $`W=9`$, $`\Delta t=0.25`$. Independent linear population trains use caps 24 and 32 with steps $`1/16`$ and $`1/32`$. Signed distances below use the finer train at $`T=1`$ and 32,768 draws from the two-source estimator. Brackets transform the squared-distance estimate plus or minus two sampling standard errors. The reference shift is the distance between the two population roots. It is a sensitivity check with no rigorous error guarantee.

| $`N`$ | $`\alpha`$ | Motion | Polar | Plane | Reference shift |
|---:|---:|---:|---:|---:|---:|
| 32 | 0.80 | 0.318 | 0.002907 [0.002869, 0.002944] | 0.236 | 0.000162 |
| 64 | 0.80 | 0.442 | 0.004293 [0.004236, 0.004350] | 0.330 | 0.000247 |
| 32 | 0.95 | 0.084 | 0.000722 [0.000714, 0.000730] | 0.059 | 0.000073 |

As a separate probe, draw 8192 contexts $`(b,e)`$ from the finer $`T=1`$ train, enumerate all eight incoming triple words, and apply one extra center-zero clock of duration $`0.125`$. At $`N=64`$, $`\alpha=0.8`$, the estimated incoming CMI is $`0.693218\pm0.000084`$ and the loss is $`(3.889\pm0.047)\times10^{-7}`$ nats (one sampling standard error). The probe measures one gate. Population compression and finite time steps are systematic errors outside these intervals. The fine runs required no material negative-prefix repairs. Repairs occurred in the coarse $`0.95`$ train, making that reference comparison less reliable.

## Reproduction

Run from the repository root.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m transition_tdvp.cmi_loss_lift.swssb
python3 -m transition_tdvp.cmi_loss_lift.swssb_mps
python3 -m pytest -q transition_tdvp/cmi_loss_lift/swssb_test.py
~~~

The [summary](results/swssb.csv) links by case number to [all gates](results/swssb_gates.csv) and [sweep endpoints](results/swssb_endpoints.csv). The [MPS trajectory scores](results/swssb_mps.csv) and [one-clock probes](results/swssb_probe.csv) include sampling seeds and diagnostics.
