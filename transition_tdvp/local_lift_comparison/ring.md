# Periodic SWSSB ring

Starting from the uniform odd ensemble, the native regularized unitary fit on a three-site active window with five physical sites of fitting data missed the 0.01 global signed-root target at every rate. At 20 sites, the first measured miss occurred by time 0.125. The near-critical case at α = 0.44 and all three off-critical controls reached time 8; the peak is over every completed physical time step.

| α | Regime | Native peak, 20 sites | Exact fitting marginals, 20 sites | Parity-preserving fit, 20 sites | Optimized S-II-P peak, 20 sites | Native error at time 0.125 |
|---:|---|---:|---:|---:|---:|---:|
| 0.15 | Absorbing | 1.41533 | 1.01376 | 0.60734 | 0.004444 | 0.14764 |
| 0.30 | Absorbing | 1.41537 | 1.11705 | 0.67104 | 0.007082 | 0.12171 |
| 0.44 | Near transition | 1.41597 | 1.12500 | 0.65536 | 0.008037 | 0.10009 |
| 0.80 | Active | 1.27216 | 1.04254 | 0.49333 | 0.003212 | 0.03272 |

The table uses regular spatial bond 20 for both algorithms. The lift uses a maximum time step of 0.25 and takes 34 steps including the shared early observation clocks. Each step uses a forward and reverse sweep of elementary half-time channels. The root is measured in Frobenius norm against the positive square root of the translation-lumped continuous-time Markov solution. The native 20-site trajectories leave 0.497–0.501 probability on the unphysical even sector at the endpoint. Fitting the active rotation separately in its two parity blocks keeps this leakage at numerical precision and still misses the target. At 23 sites in the active regime the native peak is 1.34679, compared with 0.003887 for S-II-P. At 24 sites in the absorbing α = 0.15 regime the corresponding peaks are 1.41418 and 0.006689. [Reference and S-II-P measurements](../compact_siip/ring.md) · [Native and parity-fit journals](results/)

## Physical data and unitary construction

The SWSSB clock at site $j$ acts on $j-1,j,j+1$. In the physical $X$ basis its column generator is $G_j=(1-\alpha)(A\otimes I)+\alpha S-I$, with the published two-site absorption and three-site scrambling tables $A,S$. The finite elementary channel is $\exp(hG_j)$. Given an incoming amplitude $X$, the default trajectory computes the fitting-region distribution from $XX^\dagger$. It applies the elementary channel on that local distribution, takes the two positive marginal square roots, unfolds over active versus fitting-only sites, and fits the identity-regularized Procrustes rotation. The doubled-site basis restriction to the diagonal words $|00\rangle,|11\rangle$ is exact here. The code uses the common repository fitter with its original singular-value threshold, positive-root cutoff and $10^{-12}$ identity regularization. The residual measures the local fitting objective. The rotation acts on the signed spatial amplitude, which is compressed and normalized after the gate. [Algorithm](ring.py) · [Parity model](../swssb.py) · [Original fitter](../../local_cp_large/procrustes.py)

Every fitting window and every applied gate follows the periodic site order. Gates crossing the open tensor-train cut are factored as an operator train in the stored physical order, with identity transmission over the intervening sites. One TT-SVD restores the spatial cap. Small near-global controls can apply a crossing gate directly on the dense amplitude, then use the same physical-order TT-SVD. The observer also expands small or moderate sized amplitudes for the signed score and reports even-sector weight and negative-amplitude norm separately. The three-site, 20-site native cases took about 3.2–3.4 process CPU seconds for evolution and peak process RSS through evolution was roughly 47–55 MiB. Their misses preclude a fixed-accuracy runtime speedup. On the 24-site example the independent observer took 102 s and drove peak RSS above 1.2 GiB; evolution took 5.6 s and peaked at 57.6 MiB in that run. All timing runs used one BLAS thread per process with variable shared-host load.

## What limits the local fit

At ten near-critical sites and maximum step 0.25, increasing the native cap from 20 to the full diagonal-MPS rank of 32 changed the three-site peak from 1.38355 to 1.37488. Halving the step at full rank gave 1.39662. The discarded squared weight summed over that latter run was below $4\times10^{-26}$. Even granting the three-site gate the entire ten-site distribution for fitting left a peak of 0.51727 at full rank and step 0.125. Increasing both local windows to five active and seven fitting sites at cap 20 gave about 1.30 for the native fit and 0.18 with the parity constraint. At 20 near-critical sites, five active and seven fitting sites gave a peak of 1.40654 with the native fit and 0.28095 with its parity restriction. Proper-window errors depend on the conditional action of a gate across its exterior, which the local marginal-root objective only partially constrains. [Ten-site narrow-window control](results/ring_n10_a0.44_w3_r5_c32_dt0.125_native_t8.json.gz) · [Full-data three-site fit](results/ring_n10_a0.44_w3_r10_c32_dt0.125_native_t8.json.gz)

A separate physical-input diagnostic updates the finite-ring probability distribution independently under the same split local channels and supplies **only its fitting marginal** to each unitary. This measures the effect of replacing the incoming amplitude’s marginal by exact physical data for the split trajectory. The reference used for scoring remains the independent continuous-time solution. At ten sites this control with three active and five fitting sites gave peak errors of 1.04577, 1.03494, 1.03795 and 1.07809 in order of increasing α. Exact fitting data alone did not rescue those local gates. This diagnostic has exponential physical-data cost.

| α | Full-chain native lift, cap 32 | Nine-site parity fit, cap 32 | Full-chain native lift, cap 20 | Full-chain fit supplied split physical data, cap 20 |
|---:|---:|---:|---:|---:|
| 0.15 | 0.000824 | 0.000824 | 0.88033 | 0.000956 |
| 0.30 | 0.000819 | 0.000819 | 1.13340 | 0.001253 |
| 0.44 | 0.000758 | 0.000758 | 1.18102 | 0.001075 |
| 0.80 | 0.000400 | 0.000400 | 1.24458 | 0.000558 |

These controls use 10 sites and maximum physical step 0.125. Full support at full rank recovers the positive root of the split dynamics, up to numerical precision. At α = 0.44, halving the time step from 0.25 to 0.125 reduces the full-rank error from 0.002996 to 0.000758. The parity-constrained nine-site control can recover the same accuracy because the odd global charge fixes the omitted bit once the other nine are specified. Both successful controls use data windows that grow with the chain. At cap 20, truncating the root after each gate introduces a mismatch between its signed entries and the positive square root of its square. At α = 0.44 the peak local fitting residual in the full-chain self-fed control stayed below $4\times10^{-13}$ while the endpoint amplitude acquired substantial even-sector weight and negative entries. [Full positive-root control](results/ring_n10_a0.44_w10_r10_c32_dt0.125_native_t8.json.gz) · [Nine-site parity control](results/ring_n10_a0.44_w9_r9_c32_dt0.125_parity_t8.json.gz) · [Full-chain cap-20 control](results/ring_n10_a0.44_w10_r10_c20_dt0.125_native_t8.json.gz)

## Reproduction

Run from the repository root. The study scores every physical step, saves each timing and cost component, and writes the sampled trajectory under `results/`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pkg=transition_tdvp.local_lift_comparison
for alpha in .15 .30 .44 .80; do
    python3 -m "$pkg.ring" --n 20 --alpha "$alpha"
    python3 -m "$pkg.ring" --n 20 --alpha "$alpha" --parity
    python3 -m "$pkg.ring" --n 20 --alpha "$alpha" --physical-cache
    python3 -m "$pkg.ring" --n 10 --alpha "$alpha" --active 9 --region 9 --cap 32 --dt .125 --parity
    python3 -m "$pkg.ring" --n 10 --alpha "$alpha" --active 10 --region 10 --cap 32 --dt .125
done
python3 -m "$pkg.ring" --n 23 --alpha .8
python3 -m "$pkg.ring" --n 24 --alpha .15
python3 -m pytest -q transition_tdvp/local_lift_comparison/ring_test.py
```
