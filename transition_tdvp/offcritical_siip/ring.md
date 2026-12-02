# SWSSB ring away from the transition

At fixed global signed-root tolerance, moving the rate away from the transition helped at some bonds and sizes. The observed fixed-accuracy bond requirement grew with size in every tested phase. At 10 sites, a fused bond-16 evolution reached $T=8$ below $10^{-3}$ at all three off-critical rates. The matched critical path exceeded the target. At 12 sites every one of those bond-16 paths exceeded it, and every exact physical root at $T=8$ had a bond-16 Schmidt floor above $10^{-3}$. Raising the bond to 32 brought all four rates below the target at 12 and 14 sites on the finer mesh. At 16 sites the active rate still passed under the tested bond-32 prescription. Both absorbing rates failed even though explicit bond-32 compressions at the endpoint met the target. At 64 sites all three off-critical rates passed the rigorous startup gate and failed the low-bond long-time test. [Trajectories](results/ring_summary.csv) · [Signed errors and rank controls](results/ring_path.csv)

## Physical model, clock and comparison

The ring uses the physical uniform odd initial ensemble, periodic three-site channels, independent unit-rate Poisson clocks at every site and the original absorption/scrambling weights $1-\alpha$ and $\alpha$. The absorbing-phase rates are 0.15 and 0.30, the active-phase rate is 0.80, and the transition reference rate is 0.44. A real, parity-constrained TT stores the signed root. Each stage projects $2\,\mathrm{diag}(X)$ and the original generator applied to $X^2$ into the same two-site frame. The odd uniform initial ensemble already occupies the entire odd sector. All paths begin at physical time zero. [Physical channels](../swssb.py) · [Model paper](https://arxiv.org/abs/2605.29113) · [Native S-II-P solver](../scalable_siip/ring.md)

The principal measured error is $\|X-\sqrt{p}\|_2$, the Frobenius error of the signed diagonal operator. The offline reference exponentiates the independent translation-orbit population generator. Numerical roots can break translations, so the observer always compares full signed amplitudes. A measured path peak includes every accepted endpoint whenever a full observer was used. An outward path bound applies to every accepted endpoint from the initial ensemble. All solver clocks, rejections and the work of certification are in the journals. The study identifies which cases came from the archived identical prescription. Times taken under different host loads are individual measurements. [Design, source matching and observer](ring_study.py)

## Fixed global accuracy through time 8

| Sites, state/work bond and mesh | Absorbing 0.15 | Absorbing 0.30 | Active 0.80 | Reference 0.44 |
|---|---:|---:|---:|---:|
| 8, 16/24, 0.20 | 0.000207 | 0.000192 | 0.0000392 | 0.000149 |
| 10, 16/24, 0.20 | 0.000661 | 0.000949 | 0.000733 | 0.001128 |
| 12, 16/24, 0.20 | 0.001772 | 0.002802 | 0.001844 | 0.003175 |
| 12, 32/48, 0.14 | 0.0000964 | 0.000135 | 0.000153 | 0.000205 |
| 14, 32/48, 0.22 | 0.001118 | 0.000780 | 0.000421 | 0.000622 |
| 14, 32/48, 0.14 | 0.000210 | 0.000423 | 0.000423 | 0.000608 |
| 16, 32/48, 0.22 | 0.045427 | 0.035111 | **0.000666** | 0.015416 |

Table entries are independently observed signed path peaks on the stated meshes. The bond-16 prescription uses a 32-direction ceiling and a sign-search budget of 384. The bond-32 prescription uses a 48-direction ceiling and 1,024 sign-search nodes. Both fuse the source and use the product metric. The 14-site absorbing-0.15 trajectory has a terminal error of only 0.000210 on its coarser mesh. Judging from the terminal state would reverse its accuracy classification. A repeat at mesh 0.14 kept the entire 0.15 path below 0.000211, with terminal Schmidt floor 0.000145 and explicit TT-SVD error 0.000201. All three requested rates therefore reached the target at 14 sites under the tested settings. On the older common bond-12/work-24 prescription at 12 sites and mesh 0.08, the peaks in rate order 0.15, 0.30, 0.80 and 0.44 were 0.01795, 0.01299, 0.00598 and 0.00861. The ordering of numerical errors changed with bond, solver settings and mesh.

At 16 sites and $\alpha=0.15$, the bond-32 mesh-0.22 path had signed error 0.045427 at $T=8$, while its same-bond physical-root Schmidt floor and achievable TT-SVD error were 0.000250 and 0.000393. The excess above the best spatial approximation is therefore at least 0.04503. All scored numerical endpoints had nonnegative amplitudes. The bounded sign search triggered LSMR on 103 of 168 stage forces. Its median scaled projected residual upper estimate was 0.213, compared with 0.000225 on the 65 PCG stages. At 0.30 the terminal error was 0.035111 with attainable compression error 0.000736 and 91 fallback stages. At 0.80 the peak stayed below 0.000667, with endpoint error 0.000665 and attainable compression error 0.000638. The active trajectory used 1,677 matvecs and no fallback stages, versus 10,880 and 9,790 matvecs on the two absorbing trajectories. All had maximum tangent dimension 6,144. The stages use different states. This association identifies a possible solver bottleneck without assigning all of the excess to the fallback. [Per-solver diagnostics](results/ring_force.csv)

At six sites the outward $10^{-3}$ gate with degree four and state/work bond 8/8 passed to $T=8$ at rates 0.30 and 0.80, giving bounds 0.0001070 and 0.0000197. At 0.15 the default sign bound, built from physical blocks three sites wide, exhausted its retries at 3.27335, despite an observed accepted-prefix error of only $4.18\times10^{-6}$. Widening only the sign-check window to four gave an outward bound of 0.0001271 through 8. A window of five gave 0.0001181. The underlying proof and physical-step prescription are identical. At fixed block size both versions have polynomial cost. A finite local sign test can be the limiting part of an off-critical certificate. [Outward arithmetic](../scalable_siip/ring_rational.py)

## How much bond does the physical root need?

At every physical observation time we compute all cut singular values of the positive reference root. At rank $r$ let $s_i(r)$ denote the discarded Schmidt norm at cut $i$. For the best unrestricted TT error the lower bound is $\max_i s_i(r)$, and the sequential TT-SVD existence bound is $\sqrt{\sum_i s_i(r)^2}$. An achieved parity-respecting TT-SVD, when available, can improve the upper bound. The following intervals bracket the **minimum bond at the worst sampled physical time** through $T=8$ for signed error $10^{-3}$. Different times can use different approximating tensors. These ranks refer to unrestricted pointwise TT approximations. Positivity and path dynamics impose further requirements. They use binary64 reference spectra.

| Sites | 0.15 | 0.30 | 0.80 | 0.44 |
|---|---:|---:|---:|---:|
| 8 | 10 | 12 | 11 | 12 |
| 12 | 18–20 | 20–22 | 18–20 | 21–23 |
| 16 | 23–28 | 27–32 | 21–29 | 28–35 |
| 20 | 27–34 | 30–40 | 25–36 | 33–43 |

For $N=16$ the sampled off-critical intervals through 128 are 23–28, 27–32 and 23–31, respectively. To separate spatial cost from trajectory error at a given time, the pointwise table brackets the excess above the best realized-rank approximation by $[\max(0,E-U),\max(0,E-L)]$ using the exact signed error $E$, Schmidt lower $L$ and explicit TT-SVD upper $U$. [All sizes, tolerances and horizons](results/ring_rank_path.csv) · [Per-time source and rank brackets](results/ring_rank.csv)

## Sixty-four sites

At fixed cap four and work eight, the rigorous $10^{-3}$ gate reached the common time 0.01 for all four rates. Worst endpoint bounds were 0.000902, 0.000795, 0.0000724 and 0.000465 for 0.15, 0.30, 0.80 and 0.44. At 0.30, 0.80 and 0.44 a separately certified positive bond-two approximation meets $10^{-3}$ at the endpoint, while bond one is rigorously insufficient. At 0.15 the constructive bond-two bound of 0.001016 is inconclusive at that threshold. [Outward spatial-rank enclosures](results/ring_startup_ranks.csv)

A common long-time stress run at bond four, work six and four Krylov directions reached $T=8$ at 16, 32 and 64 sites. At 64 sites the deterministic defects $\|X-UX\|_2/2$ under a one-site translation $U$ imply endpoint error **at least** 0.0516, 0.0431 and 0.0290 at the three requested rates. The transition-reference lower bound is 0.0495. These bounds prove failure of the tested evolution independently of reference sampling.

An independent check draws 32,768 exact-law classical paths at each of the twelve size/rate combinations. A Poisson draw with mean $NT$ gives the event count. Each event selects a uniformly random site and the complete physical triple kernel. Let $K$ count the occupied sites. The empirical CDF of $K$ has a simultaneous Dvoretzky–Kiefer–Wolfowitz interval with half-width $\sqrt{\log(2/\delta)/(2M)}$ at $M$ draws, taking $\delta=10^{-4}/12$. A contraction sums the numerical square by total count. Sending both distributions to the binary outcome $K\le k$ contracts Hellinger distance, which in turn bounds the signed-root error from below. We minimize this two-outcome distance over the CDF interval and maximize the lower bound over thresholds. The resulting 64-site endpoint error lower bounds are **0.4630, 0.6337, 0.1316** and 0.7532 in the same rate order, at simultaneous 99.99% Monte Carlo coverage. The random comparison is confined to scoring. The translation checks and outward startup checks are deterministic. [Counts, seeds and CDF bounds](results/ring_counts.csv) · [Sampler and marginal contraction](ring_counts.py)

Finite relaxation rates also depend on the sector. At $N=12$ the real-part gaps in the full odd population generator for 0.15, 0.30 and 0.80 are 0.207, 0.287 and 0.322. In the translation-invariant odd subspace occupied by the exact preparation they are 0.293, 0.293 and 0.322. At $N=16$ the corresponding translation-invariant gaps fall to 0.178, 0.183 and 0.239. These finite-chain decay rates describe relaxation in physical time. A thermodynamic Markov-length exponent remains undetermined by these finite-sector measurements. [Finite-sector eigenvalues and residuals](results/ring_gaps.csv)

## Reproduction

Run from the repository root. Each model trajectory writes a compact journal and a saved terminal tensor under the results directory. Archived matched paths are linked through the summary table. The verifier reconciles 82 trajectories, including 53 new runs, 29 identical archived controls, 4,185 accepted steps, 15,900 force stages and 467 outward endpoint records. Eighty-one reached the requested horizon. The absolute error discrepancy in 66 independent signed terminal replays was below $9\times10^{-16}$. It also checks the large-size count bounds, 40 finite-sector relaxation gaps and 1,056 spatial rank observations. Paths in the summary are relative to the repository’s transition_tdvp directory.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.offcritical_siip
python3 -m "$m.ring_study" --workers 2
python3 -m "$m.ring_counts"
python3 -m "$m.ring_ranks"
python3 -m "$m.ring_gaps"
python3 -m "$m.ring_verify"
python3 -m pytest -q transition_tdvp/offcritical_siip/ring_test.py
~~~

[Verification receipt](results/ring_verification.json)
