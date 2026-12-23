# Physical transition and independent observer

At the bath half-mix $t_c=\ln 2$, the endpoint CMI is $\ln 2$ at zero inter-dimer coupling and exceeds it at $V=0.5$. The doubled endpoint correlation equals one in both cases. These are properties of the evolving state. The loss of CMI under one channel requires a separate, local comparison.

![Length, compensated divergence and physical CMI at finite sizes](transition_data/transition.png)

The upper panels use the $V=0$ thermodynamic formula. The lower panels show actual reduced-density entropies in nats. Dashed verticals mark $t_c$ for B. Lines connect sampled times, with sparse sampling at late times.

## Direct checks

* The [physical observer](reference.py) evolves the spin-only density by a sparse exponential on all even physical words. Adjacent $XX$ terms preserve this subspace. No sector record is added to any physical state. A separate DOP853 calculation uses the full physical matrix and all spin terms. For B the transcribed physical channel probability is $1-\exp(-t)$.
* The [independent joint calculation](transition_checks.py) instead builds all terms including both bath jumps on a 128-dimensional Hilbert space, applies the generator exponential to the initial joint density, then traces the last two qubits. Over twelve times for each coupling, including $t_c$ and its two-sided neighborhood, the maximum density discrepancy was $1.42\times10^{-15}$, and the signed principal-root discrepancy was $4.95\times10^{-15}$.
* The local Frobenius norm of the commutator of the $0.8Z$ generator with the overlapping $0.15(\mathrm{Ad}_{XX}-1)$ generator is 1.35765. At nine spins with $V=0.5$ and $t=t_c$, the off-diagonal Frobenius norms are 0.4870 (A) and 0.1236 (B).
* At $V=0.5$ the full spin-matrix comparison over $N=5,7,9$ and the twelve primary checkpoints reduced the largest density discrepancy from $6.86\times10^{-10}$ to $4.96\times10^{-13}$ when DOP853 relative tolerance changed from $3\times10^{-10}$ to $3\times10^{-13}$. The largest root discrepancy was $4.55\times10^{-8}$ at either tolerance, dominated by near-null populations. At $V=0$ the sparse spin and dimer results agreed within $3.17\times10^{-8}$ in signed root norm. A $2\times10^{-6}$ margin around the 1% threshold is conservative relative to the observed disagreements. This is a diagnostic margin, without interval guarantees. [All 192 comparisons](transition_data/checks.csv)

## Dimer calibration and size dependence

For $V=0$, the two-qubit reference propagates a single dimer with Hamiltonian $XI+IX+0.8ZZ$ and dissipation on the two individual bits. At a requested bath time we mix it with its $F=XX$ conjugate before diagonalization. With $Q=\operatorname{Tr}(\sqrt R F\sqrt R F)$, the [length calculation](transition_asymptotics.py) evaluates $1-Q=\|\sqrt R-F\sqrt R F\|_F^2/2$ directly near one and uses `log1p`. The inverse length is $-\ln Q/2$. The MPO observer carries only the two bits $(b_j,b'_j)$ on a bond, outputs their respective differences modulo two from the previous pair, and inserts a dimer root on even sites. Both boundary pairs are fixed to zero. This construction is isolated from the update routines.

**Spin only.** The ratio $\xi_M/(2e^{0.6t})$ is 1.02236 at $t=8$, 1.01351 at 20 and 1.00101 at 50. At $t_N=\ln m/0.6$, direct contractions of the bond-four reference through $N=2049$ agree with $Q^m$ to better than $10^{-9}$. Larger values in the table use the scalar dimer formula alone. $C_N(t_N)$ is 0.28039 for $m=2$, 0.37579 for 1,024 and 0.36852 for $2^{40}$, approaching $1/e=0.36788$ nonmonotonically. [Late times](transition_data/late.csv) · [Endpoint contractions](transition_data/corrN.csv)

**Local baths.** Log-linear fits to $\xi_M\propto |t-t_c|^{-\nu}$ use 21 logarithmically spaced offsets per fit per side. At $10^{-6}$ the compensated estimates are 5.09767 and 5.09769. The plots and fits exclude the pole. [Length data](transition_data/length.csv) · [Fit residuals](transition_data/fits.csv)

| Absolute offset range | Before, fitted $\nu$ | After, fitted $\nu$ |
|---|---:|---:|
| $10^{-3}$ to $10^{-1}$ | 2.024877 | 1.976308 |
| $10^{-4}$ to $10^{-2}$ | 2.002430 | 1.997581 |
| $10^{-5}$ to $10^{-3}$ | 2.000243 | 1.999758 |
| $10^{-6}$ to $10^{-4}$ | 2.000024 | 1.999976 |

**Finite CMI.** The physical-entropy output differs from $Q^m$, which predicts the doubled correlation. To reach 17 sites without a dense 17-spin density, [the reduced-marginal calculation](transition_decay.py) dephases $b_1,b_{2m}$ individually in $R^{\otimes m}$, giving $\Gamma$. Tracing either exterior site dephases the associated bit and bijectively relabels the others. Tracing both identifies the two complementary words, so the interior entropy is the entropy of $(\Gamma+F^{\otimes m}\Gamma F^{\otimes m})/2$ minus $\ln 2$. Thus $I_N$ is $\ln 2$ plus $S(\Gamma)$ minus this averaged state's entropy. Fixing the two boundary bits and splitting each untouched dimer into the singlet and symmetric sectors gives smaller eigenproblems with binomial multiplicities. Direct reductions at 5, 7 and 9 spins agreed within $10^{-11}$.

The [adjacent-size rates](transition_data/decay.csv) $-\ln(I_{N+2}/I_N)/2$ move toward the predicted rate but are still biased. For A at $t=0.2$ the rates at 5→7 and 15→17 are 1.1761 and 1.1181, versus the limit 1.0866. For B at $t=1$ they are 0.01768 and 0.01685, versus 0.01241. Here 17 sites are much shorter than the predicted length of 80.6.

## Interacting case

The bath twirl makes the physical state invariant under the product of all $W_k$, which flips the two endpoints. The principal root shares this symmetry, giving $C_N=1$. Measuring both endpoints in the computational basis can only reduce their CMI. After measurement, flipping both outcomes leaves each unnormalized interior state unchanged. The first bit is therefore uniform given the interior. The last bit and the interior parity together determine that first bit because the entire spin chain has even parity. The measured CMI is exactly $\ln 2$, proving a lower bound for the original CMI. The finite-size observations at $V=0.5$ were

| $N$ | $I_N(t_c)$ | $C_N(t_c)$ | Largest sampled $I_N$ | Time of that sample |
|---:|---:|---:|---:|---:|
| 5 | 0.69756868 | 1 | 0.69774931 | $t_c+0.01$ |
| 7 | 0.69329778 | 1 | 0.69329841 | $t_c+0.001$ |
| 9 | 0.69315187 | 1 | 0.69315187 | $t_c$ |

The nondecaying critical lower bound precludes a finite length there. A finite-size maximum may shift away from the symmetry point. Away from it, the [effective inverse lengths](transition_data/rates.csv) using the 5→7 and 7→9 windows are 0.15365 and 0.14785 at $t=0.2$, and 0.03855 and 0.03421 at $t=1.2$. At $t_c$ the same windows give 0.00307 and 0.000105. This strong size dependence precludes extracting an interacting critical exponent from these data.

## Static rank versus integration

[Points and Schmidt tails](transition_data/points.csv) report both the largest single-cut discarded Frobenius norm at each rank and the root sum of squared tails across cuts for selecting a sufficient rank. A successful approximation must beat the single-cut test, and TT-SVD realizes the latter error bound before normalization. For $V=0$ bond four suffices. For $V=0.5$, the following ranks bracket the smallest uniform static bond attaining 1% on the sampled roots. These bounds concern static approximation, without a positivity constraint or integration error.

| $N$ | A through 1 | B through 1.2 | A tail at rank 20, $t=1$ | B tail at rank 20, $t=1.2$ |
|---:|---:|---:|---:|---:|
| 5 | 15–16 | 16 | 0 | 0 |
| 7 | 25–26 | 22–25 | 0.02014 | 0.01277 |
| 9 | 25–30 | 22–27 | 0.01986 | 0.01387 |

## Reproduction

Run from the repository root. All inputs are deterministic. In `checks.csv` DOP853 time is for its complete series, repeated in each corresponding row. The sparse spin time is shared across both bath choices at a fixed size and time. `points.csv` records observer wall time before the static-rank diagnostics. Cache hits and machine load affect these figures.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python3 -m transition_tdvp.dynamical_markov.transition
python3 -m transition_tdvp.dynamical_markov.transition_plot
python3 -m pytest -q transition_tdvp/dynamical_markov/test_reference.py
~~~
