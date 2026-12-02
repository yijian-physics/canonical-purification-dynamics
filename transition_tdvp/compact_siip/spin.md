# S120 from the physical vacuum

At ten sites, the positive-opening solver reaches time 8 with peak signed-root error **0.001522** at onsite dephasing rate 1 and **0.007545** in the original S120 model at rate 0. At twelve dephased sites the same controls reach time 8 with peak error **0.002748**. The regular root and force caps are 4 and 8 at rate 1, and 8 and 16 at rate 0. At eight sites the same critical controls give a peak of 0.003137. The production opening borrows two bond dimensions from the existing force workspace for the initial Gram compression. The subsequent root evolution uses the ordinary storage cap.

| Sites | Onsite rate | Stored opening / later cap | Peak signed error | Final error | Fresh solves / actions | Evolution / scoring s |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1 | 7 / 4 | 0.001522 | 0.0000002344 | 55 / 598 | 38.30 / 12.24 |
| 12 | 1 | 7 / 4 | 0.002748 | 0.0001541 | 82 / 702 | 10.09 / 96.60 |
| 8 | 0 | 11 / 8 | 0.003137 | 0.0001492 | 73 / 838 | 91.87 / 0.40 |
| 10 | 0 | 11 / 8 | 0.007545 | 0.0001900 | 76 / 1,289 | 163.64 / 9.55 |

All four peaks occur at the opening at time 0.01. Every fresh force meets the true relative residual tolerance of 1e-5. We score the vacuum, opening and all accepted endpoints against the principal square root obtained from two dense complement-symmetry blocks of the finite channel. The continuous error between observations is unmeasured. Reference evaluations are independent of evolution. Timings use one BLAS thread per process on a shared host. [Dephased 10 sites](results/opening_budget_n10_g1_extra2.json.gz) · [Original 8 sites](results/opening_budget_n8_g0_extra2.json.gz) · [Original 10 sites](results/opening_budget_n10_g0_extra2.json.gz)

At twelve sites the independent dense reference took 96.60 seconds to score 29 accepted states, including the vacuum. Evolution took 10.09 seconds, and the final root had bond 2. The 1,431 MiB peak resident memory includes both the solver and the dense observer in the same process. The ten- and twelve-site timings were collected in separate runs, so their wall times alone cannot establish a size trend. The fresh solve count increased from 55 to 82 and the action count from 598 to 702. [Dephased 12 sites](results/opening_budget_n12_g1_extra2.json.gz)

The earlier positive-opening comparison cut the Gram at the regular storage cap, with one additional bond for the identity. At ten dephased sites, widening that cut from 4 to 6 lowers the trajectory peak from 0.009455 to 0.001522 and the action count from 705 to 598. At eight critical sites, widening it from 8 to 10 lowers the peak from 0.008066 to 0.003137 and increases the action count from 801 to 838. The earlier eight-site dephased run reached time 8 with a peak of 0.003938. Its stored opening bond was 5 and its regular cap was 4. [Earlier dephased 8 sites](results/spin/production_g1_n8.json.gz) · [Earlier dephased 10 sites](results/spin/production_g1_n10.json.gz) · [Earlier original 8 sites](results/spin/production_g0_n8.json.gz)

## Positive rank opening and root evolution

For fixed width 6, the finite physical channel from the prepared vacuum gives the two required local density marginals. Initialize a factor with the fourth root of the six-site marginal. Append each successive site by contracting its trailing window with
\((\rho_5^{-1/4}\otimes I)\rho_6^{1/4}\), using the supported subspace of the five-site marginal, and truncate the factor to the requested bond. The sweep uses matrices of order 64 independently of chain length. This construction requires compatible uniform-chain marginals supplied by the physical model. The complex product-state regression also checks the conjugations.

At regular cap \(\chi\) and work cap \(w>1\), the production Gram cut uses \(g=\min(\chi+2,w-1)\). Form the normalized positive Gram \(G=HH^\dagger/\|HH^\dagger\|_F\), compress it at cap \(g\) to a normalized Hermitian root \(Y\) and measure \(\delta=\|G-Y\|_F\) from the TT-SVD. In exact arithmetic, \(\lambda_{\min}(Y)\geq-\delta\). The production opening stores the resulting positive semidefinite operator \((Y+\delta I)/\|Y+\delta I\|_F\) directly. The identity raises the stored opening bond by at most one, keeping it within the work budget. At work bond 1 the adapter uses the normalized product Gram directly. A factor with bond \(\chi\) takes a temporary Gram bond of at most \(\chi^2\). The norm of the added term is \(2^{N/2}\delta\). This size dependence limits the positive lift at fixed compression accuracy. The signed-storage option returns \(Y\) with the measured sign bound and the ordinary storage cap. [Opening code](spin_open.py)

After the opening, S-II-P evolves the physical root. The compiled three-rail Liouvillian contracts with the current root twice inside the tangent projection. Shared unpreconditioned MINRES applies the projected anticommutator and reuses the previous force. BS3(2) uses square-root time and a Lawson split for the commuting channel. The embedded tolerance is 0.001. The first step is 0.01 and the maximum physical step is 8. The stepper reuses its endpoint force. An orthogonal TT-SVD apportions a relative root cut of 0.00015 among the bonds and respects the fixed storage ceiling. Reduced two-site sign probes run conditionally with tolerance 0.01. They can detect violations and supply no global sign guarantee after the opening. [Physical adapter](spin.py)

## What the ablations resolve

At eight sites, the reference implementation uses a width-3 opening with a global one-excitation congruence and subsequent Hermitian compression. The five-site conditional-factor variant omits the congruence. At matched opening time, stored cap, work cap, solver and time controls, the peak error improves from 0.002503 to 0.000400 at rate 1 and from 0.006134 to 0.005659 at rate 0. Projected actions change from 839 to 743 and from 996 to 931 respectively. Opening-only timings at rate 1 change from about 0.018 s to 0.005 s. The comparison includes the faster Hermitian Gram rounding. Decreasing the opening duration to 0.001 makes the original critical congruence more accurate than the simple width-5 construction. [Matched openings](results/spin/opening_sweep.json) · [Factor and window sweep](results/spin/gram_sweep.json)

For the dephased eight-site model, the following comparisons share the same 1% target, force tolerance, finite opening time and physical horizon. The intermediate rows use signed compression of the positive Gram.

| Variant | Later cap | Peak error | Fresh solves / actions | Peak stored root bytes | Evolution s |
|---|---:|---:|---:|---:|---:|
| Previous width 3 plus congruence | 6 | 0.002503 | 103 / 839 | 12,800 | 53.99 |
| Width 5, omit congruence | 6 | 0.000400 | 85 / 743 | 12,800 | 38.87 |
| Width 5, lower cap | 4 | 0.000777 | 88 / 706 | 6,656 | 30.90 |
| Increase maximum physical step from 0.4 to 8 | 4 | 0.000777 | 52 / 563 | 6,656 | 22.27 |
| Add 0.00015 relative root cut | 4 | 0.000777 | 52 / 553 | 6,656 | 17.82 |
| Earlier positive opening, width 6, Gram cut at 4 | 4 | 0.003938 | 67 / 611 | 10,240 | 23.57 |

The bytes count the actual stored root tensors, excluding workspace, the reference and Python allocations. At time 8 the tolerance-trimmed dephased eight-site root uses 512 bytes at bond 1. At the same clock the untrimmed width-5 variant uses 2,368 bytes and maximum bond 3. In the critical model the same tolerance lowers the terminal storage from 8,960 to 1,024 bytes in the unlifted width-6 comparison, with peak error unchanged at 0.002793. [Raw ablations](results/spin/)

The cheaper signed width-5, cap-4 variant also reaches time 8 at sizes 10 and 12 with the same force cap, time controls and per-cut tolerance. The peak signed errors are 0.000927 and 0.001057. At 12 sites the 55 fresh solves take 584 actions and 49.32 s, while dense independent scoring takes 489.48 s. The largest accepted root occupies 10,752 bytes. These give a separate measure of the overhead imposed by the positive identity lift and by global validation. [Signed 10 sites](results/spin/g1_n10_fast_cut.json.gz) · [Signed 12 sites](results/spin/g1_n12_fast_cut.json.gz)

The dephased eight-site bond-3 run reaches time 8 but misses the target. At its worst clock, 0.0890, the exact root's largest single-cut discarded norm is 0.010740 at bond 3. This lower bound excludes the 1% target for every bond-3 representation at that time. Spatial TT-SVD attains 0.02672 and the propagated state attains 0.04791. At bond 4 and its worst clock, 0.02, the direct TT-SVD achieves 0.000755 and the evolved signed state gives 0.000777. These measurements separate an intrinsic representation limit from both the independent observer and extra force-solver work. [Bond 3](results/spin/g1_n8_cap3.json.gz) · [Bond 4](results/spin/g1_n8_cap4.json.gz)

Returning an uncut, normalized Gram at the usual cap requires a small factor. At opening time 0.01 and eight sites, factor bond 2 gives errors 0.0713 and 0.1217 at rates 1 and 0. Factor bond 4 with an opening-only bond of 16 gives 0.000913 and 0.006506. With identical trimmed/time controls at rate 1, a previous-force start exceeds 0.0805 before time 0.22; a local marginal seed followed by the full projected solve reaches time 8 at peak 0.000913 with 434 actions. The direct Gram plus seed needs 50,176 peak root bytes. The production path uses the identity lift and the previous force as the initial guess. [Strict Gram without local seed](results/spin/g1_n8_gram16_cut.json.gz) · [Strict Gram with local seed](results/spin/g1_n8_gram16_seed.json.gz)

At ten critical sites, the old width-3 baseline and signed width-5 replacement reach time 0.5 within their wall-clock budgets, with maxima 0.008892 and 0.008384 respectively. The signed width-6 variant with the larger step limit and adaptive cuts completes time 8 with peak error 0.004949, 52 fresh solves and 752 actions. [Critical ten-site signed trajectory](results/spin/g0_n10_fast_cut.json.gz) In the dephased ten-site case the width-5, cap-6 signed comparison ended on an SVD convergence failure after the opening. The positive cap-4 production path in the table completes. The measured growth from 8 to 10 sites cautions against extrapolating the fixed-cap positive lift indefinitely.

## Reproduction

From the repository root, the main CLI evolves the current production adapter. The opening-budget driver independently scores every accepted root and writes a journal named by size, rate and extra opening bonds. Rerunning the driver replaces the corresponding journal. The historical comparison driver retains the original regular-cap Gram cut.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m transition_tdvp.compact_siip spin --sites 10 --rate 1 --cap 4 --time 8
python3 -m transition_tdvp.compact_siip.opening_budget 10 1 4 2
python3 -m transition_tdvp.compact_siip.opening_budget 12 1 4 2
python3 -m transition_tdvp.compact_siip.opening_budget 8 0 8 2
python3 -m transition_tdvp.compact_siip.opening_budget 10 0 8 2
python3 -m transition_tdvp.compact_siip.spin_open_study --gram --output replay_gram.json
python3 -m pytest -q transition_tdvp/compact_siip/spin_test.py
```
