# When local channels preserve long-range information

**A local unitary lift can remain accurate in a state with divergent Markov length.** The useful quantity is how much information the chosen physical channel removes across the proposed gate boundary. The clearest test is the original SWSSB ring. With the same local polar prescription, three initial preparations have very different incoming conditional mutual information (CMI), almost identical losses, and almost identical trajectory errors. The original fermion pump also shows a separation, with algebraic decay. For the polarized S120 preparation the separation occurs in a short-time limit. A change of initial state gives a stronger, fixed-time S120 example.

![Incoming CMI, loss and measured signed errors in SWSSB, the pump and S120](results/loss_and_lifts.png)

The top row compares incoming CMI and loss. Panel C shows initial slopes. In the bottom row a dotted line marks the working target of 0.01 in signed Euclidean distance. D compares two extensions of a local root map. E compares independent continuations of the pump. F uses the original spin jumps with a changed input.

## The criterion and its scope

For a physical channel $`\Phi_S`$ on $`S`$, let $`B`$ be the chosen buffer, $`W=SB`$ the active window, and $`E`$ every remaining site. Write $`\sigma=(\Phi_S\otimes{\rm id})(\rho)`$. Since $`BE`$ is unchanged, the chain rule gives, in nats,

$$
L=I_\rho(S:E\mid B)-I_\sigma(S:E\mid B)
 = I_\rho(W:E)-I_\sigma(W:E)\ge0 .
$$

Equivalently, after dilating the channel, $`L`$ is the information that its environment carries about $`E`$ conditional on the output window. Preserved global information may make the first CMI large and have no effect on $`L`$.

[Huang, Sang, Wang and Zou, Eqs. (9)–(10), Theorem 2′](https://arxiv.org/html/2610.41926v1) give an overlap lower bound $`e^{-L/2}`$. For the equal dimensions here, reverse the isometry and align its phase. For the normalized vectorized positive square roots $`X_\rho`$ and $`X_\sigma`$ this implies

$$
d_*=\min_{U_{WW'}}\| U_{WW'} X_\rho-X_\sigma\|_2
\le \sqrt{2-2e^{-L/2}}\le\sqrt L .
$$

Thus finite Markov length suffices because $`L\le I_\rho(S:E\mid B)`$. A separate route is exponential decay of $`L`$ itself, even if incoming CMI persists. If $`L_i(b)\le C e^{-b/\xi}`$ on every exact physical prefix, then $`m`$ ideal gates cost at most $`m\sqrt C e^{-b/(2\xi)}`$ in distance, allowing a logarithmic buffer at fixed total error. An algebraic tail requires a different scaling argument.

Three distinctions matter for interpreting the tests.

1. Use the loss of **each elementary channel on its own input**. A small net change of some fixed CMI over a sweep can conceal losses and regeneration by other channels.
2. The ideal estimate concerns existence. A particular algorithm has to select the right extension away from the fitted local vector. For the actual unitaries $`O_i`$, the rigorous telescoping diagnostic is $`\sum_i\|O_iX_i-X_{i+1}\|_2`$ with exact split roots $`X_i`$. Add initial error, time splitting and compression as applicable. The sum of ideal upper bounds can be very loose.
3. Here efficiency means small supported gates at a given signed global accuracy. The cost of producing the input root, fitting the gates and representing the evolving vector matters separately. A few successful sizes cannot establish an asymptotic runtime guarantee. Motion means the distance the exact root traveled from the supplied start, so a stationary input would not be convincing.

## 1. SWSSB has a strong separation

Take $`\alpha=0.8`$ inside the active region of the [reported phase diagram](https://arxiv.org/html/2605.29113v1#S1). The original one-seed preparation uses random neighboring pair flips and discards their outcomes. **No numerical calculation records global parity or conditions on it.** At $`N=16`$, $`W=9`$, $`\Delta t=0.25`$ there are 128 gates through $`T=1`$. The polar solver fits from the current approximate amplitude's squared local marginal. Exact probabilities are used by an independent observer.

| Preparation | Max incoming CMI | Max loss | Peak polar error |
|---|---:|---:|---:|
| Independent fair spins | 3.53e-6 | 4.69e-7 | 0.00150 |
| Biased seed | 0.130812 | 4.69e-7 | 0.00150 |
| Definite seed | 0.693147 | 4.69e-7 | 0.00150 |
| Noisy distant pair | 0.368064 | 0.0803 | 0.455 |

For the definite seed, every incoming CMI exceeds 0.69312 nats. The root moves 0.2258. The observed sum of exact-input polar defects plus splitting is 0.00575. A plane rotation that also matches the local root gives 0.166 error. At $`N=64`$ the corresponding polar estimate against a finer population MPS is 0.00429 with a 0.00025 shift between two references. At fixed $`N=16,W=9`$ the polar error reaches 0.0276 by $`T=4`$.

The [SWSSB proof and runs](swssb.md) show that the exact seeded loss at each matching prefix is at most **twice the fair-product loss**. Conservation changes the weights of output configurations while leaving the input posterior at fixed output and exterior unchanged. The fair preparation has exponential screening at bounded times. This proves a separation for the full ring family even as the CMI stays bounded away from zero. It holds across rates at bounded times and cannot identify the stationary critical point by itself.

## 2. The original fermion pump has a weaker separation

For the [vacuum pump](https://arxiv.org/html/2610.18983v1#A2) at zero onsite gain, fix preparation time $`t>0`$ and apply a single extra bond channel of fixed exposure $`h>0`$. For a buffer of $`b`$ sites on each available side the [resolvent calculation](pump_loss.md) gives $`I=\Theta(b^{-2})`$, while $`L=\Theta(b^{-3})`$ at the center and $`\Theta(b^{-5})`$ on the first bond. In a staggered basis the bond acts on a difference of neighboring modes, which couples weakly to the slow spatial modes. The measured CMI uses fermionic mode restrictions. A [separate proposed extension](pump_loss_prefix.md) treats bounded-time split prefixes initialized at positive time.

At $`N=2048,t=h=1,b=8`$ the edge event adds 0.1055 particles on average while losing $`7.80\times10^{-6}`$ of 0.01013 nats. A practical local Gaussian determinant fit on $`N=128`$ at the same times and buffer gives signed error $`2.04\times10^{-5}`$ for motion 0.249. At the center its error is $`4.43\times10^{-4}`$ for motion 0.227.

The [connected Gaussian runs](gaussian.md) use four sweeps per interval and an exact starting root for each interval. For $`N=64`$ and gate width 24, the peak error falls from 0.02522 on $`[0,0.5]`$ to 0.007724 on $`[1,1.5]`$ and 0.004137 on $`[4,4.5]`$. Over the same three runs median incoming CMI grows from 0.00134 to 0.00858 and 0.02476. The maximum loss falls from $`5.63\times10^{-5}`$ to $`2.48\times10^{-5}`$ and $`2.13\times10^{-5}`$. At the late time, the sum of exact-input fitted defects plus splitting stays below 0.0090. With the same width at $`N=256`$ the late error is 0.00996. The state moves less at late times, and the cost of preparing the starting root is excluded.

## 3. S120 depends on the preparation and time limit

**Original polarized state.** At each fixed positive time a two-spin reset argument gives an exponential CMI bound. There is no uniform finite length down to the initial time. At fixed additional exposure 0.125 the tested central bonds have appreciable fractional losses. A more informative early-time comparison doubles one bond's exposure from $`t`$ to $`2t`$. For $`N=6b+2`$ the [small-time calculation](opening.md) gives incoming slope of order $`b^{-2}`$ and loss slope of order $`b^{-3}`$, with the time limit taken first. In a full ten-spin sweep from 0.01 to 0.02, a six-site lift fitted on eight sites gives 0.00246 error for motion 0.179. The maximum over the 11 individual losses is $`1.31\times10^{-4}`$ nats. This is a short-time continuation.

**Changed input, same jumps.** With a biased mixture of neighboring dimers, the [dimer proof and tests](s120.md) give ordinary CMI at least $`\log 2-H_2(1/4)=0.130812`$ nats for arbitrarily large full-exterior buffers and exponential loss bounds in complete dimer shells. A polar lift receives no global label. On eight spins with width six, all 72 gates have CMI above 0.13081 and the largest loss is $`9.79\times10^{-6}`$. The peak error through time 1 is 0.00247, nearly identical to the fair control. On ten spins the same settings give 0.00350 for motion 0.278. This tests a different state under the original dynamics.

## Reproduce

From the repository root, use the existing project Python environment. All figures and data are local to this directory. Each model note links to its CSV tables.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m transition_tdvp.cmi_loss_lift.swssb
python3 -m transition_tdvp.cmi_loss_lift.swssb_mps
python3 -m transition_tdvp.cmi_loss_lift.pump_loss
python3 -m transition_tdvp.cmi_loss_lift.gaussian
python3 -m transition_tdvp.cmi_loss_lift.s120
python3 -m transition_tdvp.cmi_loss_lift.opening
python3 -m transition_tdvp.cmi_loss_lift.plot
python3 -m pytest -q transition_tdvp/cmi_loss_lift
~~~
