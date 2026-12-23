# Fermion pump from the vacuum

**Follow-up.** The [local Gaussian circuits](pump_gaussian.md) exploit the free-fermion structure to reach 1% through time 8 on 256 sites with onsite gain. This page documents the original Procrustes controls.

The regularized marginal-root unitary lift missed a 1% global signed-root error target on the tested proper fitting windows in both the original pump and the pump with independent onsite gain. On eight sites an independent whole-chain physical cache and a whole-chain fit passed at the **same stored bond caps as S-II-P**. In the detuned pump, seven active sites sufficed when the fit could see all eight sites. The optimized physical-site S-II-P reached the target on twelve critical and 64 detuned sites. [S-II-P pump results](../compact_siip/pump.md)

## Physical updates and accuracy measure

The initial amplitude is the exact spatial vacuum. Each elementary gain channel opens rank directly in the unitary fit. For a creation operator $J$ normalized to a single fermionic mode and rate $q$, the finite-interval Kraus operators are

$$
 K_0=I+(e^{-qh/2}-1)J^\dagger J,\qquad
 K_1=\sqrt{1-e^{-qh}}\,J .
$$

For a bond, $J=(c_j^\dagger+c_{j+1}^\dagger)/\sqrt{2}$ and $q=2$. For an onsite term $J=c_j^\dagger$ and $q=\gamma$. On a fitting window the gain Kraus operator includes its Jordan–Wigner parity prefix back to the left edge. The traced exterior part cancels by cyclicity of the partial trace. A forward bond sweep followed by an onsite sweep and their reverse gives a symmetric product formula. The central term takes one full interval and every other term takes two half intervals. The dense regression exponentiates the complete Fock-space Lindbladian for a single term and verifies the reduced channel on an arbitrary complex state. [Implementation](pump.py) · [Tests](pump_test.py)

In the **feedback** runs the fitting density is the physical marginal of the actual incoming amplitude $XX^\dagger$. In the **physical-cache** runs each fitting interval and its optional buffer have an independent open-chain gain cache initialized in the vacuum. The cache advances its one-particle hole covariance under the same sequence of finite channels. Jumps wholly contained in this auxiliary region contribute, and jumps crossing its open boundary are omitted. Fermionic exterior powers reconstruct the small incoming density on the fitting interval. The fit receives only this regional density and its elementary channel update. When the auxiliary interval reaches the whole chain it supplies exact regional data for the split dynamics at exponential fitting cost if the fitting width grows with system size. The analytic canonical root is used for scoring after each sweep. [Shared Procrustes fit](core.py)

All peak errors cover every completed step to physical time 8, including the common clocks $10^{-4}$, 0.001, 0.01, 0.125, 0.5, 1, 2, 4 and 8. The signed error is $\|X_{\rm lift}-\sqrt{\rho(t)}\|_F$ without phase, polar or gauge alignment. Through size eight the observer builds the independent exact Fock-space root. The larger-size observer encloses its approximation error with the same spatial Gaussian construction used for S-II-P. These comparisons sample whole-chain state error at computed physical clocks. Individual methods use different additional internal clocks.

## Matched sizes and bonds

For eight sites, the root cap is 24 at $\gamma=0$ and 16 at $\gamma=1$. The maximum physical step is 0.25 for all rows; forced checkpoints subdivide that interval. $W$ is the width of the local unitary and $R$ the fitting width, both counted in original physical sites. The last two columns give peak global signed errors through time 8.

| Fitting data | $W/R$ | Largest auxiliary chain | Original | With onsite gain |
|---|---:|---:|---:|---:|
| Feedback from the stored amplitude | 2/3 | — | 1.501 | 1.574 |
| Feedback from the stored amplitude | 3/5 | — | 1.458 | 1.434 |
| Physical cache, one-site buffer | 3/5 | 7 | 0.9995 | 0.3864 |
| Physical cache | 6/7 | 7 | 0.8070 | 0.1969 |
| Physical cache | 7/7 | 7 | 1.0856 | 0.5130 |
| Whole physical cache with a proper fit | 6/7 | 8 | 0.7955 | 0.1743 |
| Whole physical cache with a proper fit | 7/7 | 8 | 1.0087 | 0.4331 |
| Whole fitting region, proper active support | 7/8 | 8 | 0.06615 | **0.007135** |
| Whole fitting region and active support | 8/8 | 8 | **0.002064** | **0.001040** |
| Whole-chain feedback from stored amplitude | 8/8 | — | 1.260 | 1.851 |
| Optimized S-II-P | — | — | **0.001933** | **0.000843** |

At 6/7, giving the fitter a marginal taken from a physically complete eight-site auxiliary chain still missed in both regimes. The full-data 7/8 detuned control peaked at time 8. The critical 7/8 control crossed 0.01 by time 0.3125. The 8/8 cache controls used 481 gates in the original model and 1,073 in the detuned model, with 37 completed advances in each. On four sites the whole-chain feedback controls also passed directly from vacuum at 0.001207 and 0.000637, respectively. At six sites the whole-data 5/6 cache control missed at 0.1454 and 0.03082. [Critical 7/8](results/pump_n8g0_fullfit.json) · [Detuned 7/8](results/pump_n8g1_fullfit.json) · [Critical 8/8](results/pump_n8g0_nativefull.json) · [Detuned 8/8](results/pump_n8g1_nativefull.json)

On eight sites, halving the maximum physical step in the 2/3 feedback runs gave peaks of 1.490 and 1.569. Increasing the root cap to 64 gave 1.498 and 1.572. At 4/4 the fitted local residual is below $10^{-11}$ in both models, yet the global peaks exceed 1.45. Thus improving the fit on the local marginal or the available storage alone did not control the global signed trajectory. [Eight-site controls and complete histories](results/)

A full-support eight-site feedback control at cap 256 tests the effect of spatial truncation. The summed discarded squared singular values were $3.9\times10^{-25}$ in the original and $1.3\times10^{-23}$ in the detuned run. The first 1% failures occurred at times 6 and 3.5. In the original model at time 6, $\|X-\sqrt{XX^\dagger}\|_F$ was 0.02016 while the physical-density error was 0.000984 and the Hermitian-skew norm was $2.55\times10^{-13}$. At time 8 the polar distance reached 1.9935, the density error reached 0.7460 and the signed-root error reached 1.6824. In the full fit the optimizer maps the positive root of its input density, and a stored amplitude can deviate from that source once a branch error develops. These data exhibit substantial late amplification of numerical signed-branch error, even with a tiny fit residual and negligible spatial truncation. [Critical full-feedback diagnostic](results/pump_n8g0_exactbond.json) · [Detuned full-feedback diagnostic](results/pump_n8g1_exactbond.json)

| Regime | Sites | $W/R$ | Cap | First 1% miss, feedback / cache | Peak upper, feedback / cache | S-II-P peak upper |
|---|---:|---:|---:|---:|---:|---:|
| Original | 12 | 3/4 | 24 | 0.001 / 0.001 | 1.426 / 1.426 | 0.005314 |
| Onsite gain | 64 | 2/3 | 16 | 0.0001 / 0.0001 | 1.414 / 1.413 | 0.007814 |

The larger physical caches use one extra site on each side. Twelve-site critical feedback advances used a maximum step of 0.25. The 64-site detuned run used 0.5. At 64 sites, its feedback error interval at time 0.0001 already lay above 0.01090. At 0.125 the interval was [0.48481, 0.48486] and at time 8 it was [1.41421, 1.41422]. The conditional physical fit itself was well defined throughout. [Twelve-site feedback](results/pump_n12g0_w3.json) · [Twelve-site cache](results/pump_n12g0_cache.json) · [64-site feedback](results/pump_n64g1_w2.json) · [64-site cache](results/pump_n64g1_cache.json)

The 64-site feedback trajectory spent 11.2 s in evolution and 16.9 s in independent scoring on a shared host. Its separate observer-free replay took 14.1 CPU s and reached 54.1 MiB process peak RSS. The corresponding bounded-cache replay used 13.0 CPU s and 53.8 MiB. Both reproduced the archived gate count, peak bond and accumulated discarded weight. These low costs accompany trajectories that miss the accuracy target. The passing 64-site S-II-P 16/32 replay took 232 CPU s and 513 MiB. At the same 1% target its 12/24 configuration used 106 CPU s and 325 MiB. [Observer-free unitary receipts](results/pump_cost/) · [Observer-free S-II-P measurements](../compact_siip/results/pump_cost.csv)

## Reproduction

Run from the repository root with one BLAS thread per process.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
p=transition_tdvp.local_lift_comparison.pump
python3 -m "$p" --n 12 --gamma 0 --cap 24 --dt .25 --active 3 --fit 4 --tag n12g0_w3
python3 -m "$p" --n 64 --gamma 1 --cap 16 --dt .5 --active 2 --fit 3 --tag n64g1_w2
python3 -m "$p" --n 64 --gamma 1 --cap 16 --dt .5 --active 2 --fit 3 --provider cache --buffer 1 --tag n64g1_cache
python3 -m "$p" --n 8 --gamma 1 --cap 16 --active 6 --fit 7 --provider cache --buffer 0 --tag n8g1_cache67
python3 -m "$p" --n 8 --gamma 1 --cap 16 --active 7 --fit 8 --provider cache --buffer 0 --tag n8g1_fullfit
python3 -m "$p" --n 8 --gamma 0 --cap 256 --active 8 --fit 8 --dt .25 --diagnose --tag n8g0_exactbond
python3 -m "$p" --tag n64g1_w2 --timing-replay
python3 -m pytest -q transition_tdvp/local_lift_comparison/pump_test.py
```
