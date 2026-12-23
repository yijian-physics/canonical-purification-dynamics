# A local determinant fit for the fermion pump

The [loss calculation](pump_loss.md) treats the ideal gate for one channel. Here we construct and test a particular Gaussian gate. The model has open ends, jumps $`c_j^\dagger+c_{j+1}^\dagger`$ and zero onsite gain. All times are in the original units. We use the unstaggered sign convention in this implementation.

## Fitting a gate

Let $`Q`$ be the hole covariance and $`v=(e_j+e_{j+1})/\sqrt2`$. Exposure $`h`$ on this bond gives $`Q'=D Q D`$ with $`D=1+(e^{-h}-1)vv^\top`$. From vacuum $`Q(t)=e^{-tK}`$, where $`K`$ is the signless path Laplacian. The canonical amplitude in the doubled particle and reference-hole convention has the oriented Slater frame

$$
F(Q)=\begin{bmatrix}\sqrt{1-Q}\\ \sqrt Q\end{bmatrix}.
$$

An orthogonal single-particle rotation on the $`2w`$ modes of the active $`w`$ sites induces a number-conserving Gaussian unitary in this convention. Score two frames with the signed distance $`d(X,Y)=\sqrt{2-2\det(Y^\top X)}`$. A reversed frame orientation costs two. We do not optimize over a separate ancilla gauge.

For each distinct active window $`W`$ maintain an **independent open-chain covariance**. Extend $`W`$ by six sites on either side for the fit region $`R`$, then by eight additional sites for the cache. Clip at the physical ends. Initialize each cache using its own open-chain $`K`$ at the start time $`t_0`$. Advance it for all channels it contains. Extract the two regional covariances on $`R`$ immediately before and after the bond. Only then take the square roots to form $`X`$ and $`Y`$. The largest cache at $`w=24`$ is 52 sites. Global reference covariances never enter this fit.

Let $`A`$ and $`B`$ be the $`2w`$ active rows of $`X`$ and $`Y`$. For a trial rotation $`U`$ on those rows let $`\widehat U`$ denote its extension by the identity. Provided $`S=Y^\top X`$ is invertible, the determinant lemma gives

$$
\det(Y^\top \widehat U X)=\det S\,\det(1-M+UM),\qquad M=A S^{-1}B^\top.
$$

Nearly occupied and nearly empty regional modes make $`1-M`$ ill-conditioned. Replace $`M`$ by $`\widetilde M=(M+\lambda 1)/(1+2\lambda)`$ with $`\lambda=10^{-5}`$. Write $`J=\widetilde M(1-\widetilde M)^{-1}`$. The remaining factor is $`\det(1+UJ)\det(1-\widetilde M)`$. For $`J=L\Sigma V^\top`$, use $`U=VL^\top`$. Indeed the determinant of $`1+UJ`$ is bounded in modulus by $`\prod_i(1+\sigma_i)`$ by expanding in exterior powers and bounding each trace by the sum of the products of singular values of that order. This choice attains the positive upper bound. The code checks positivity of both prefactors. This optimizes the **regularized regional objective**. The measured full-system overlap uses no ridge.

~~~text
Set the running frame to the exact canonical frame at t0.
Initialize one open covariance cache for each distinct W.
For each symmetric sweep and each bond event (j, h)
    Save the incoming covariance on R from the cache for this W.
    Update every cache containing bond j by the rank-one damping D.
    Form X, Y from the saved and updated regional covariances.
    Solve the regional determinant problem and rotate only the W rows.
    Optionally observe the defect on a separate exact split prefix.
At each sweep endpoint score against continuous time and exact splitting.
~~~

The baseline is the [earlier rotation](../local_lift_comparison/pump_channels.py) taking the incoming local canonical frame to the outgoing one on $`W`$ alone. It uses the same cache. The new fit sees additional surrounding sites. This comparison measures the entire change of method. It does not isolate the effect of the objective from the extra data.

For fixed window and padding the number of caches and of gates in a sweep are linear in $`N`$. Each fit uses dense linear algebra cubic in the regional width. Applying a gate to the full $`2N\times N`$ Slater frame costs $`O(w^2N)`$, and the frame itself takes $`O(N^2)`$ storage. The exact global entropy observer is more expensive and optional. These simulations exploit Gaussian structure.

## A local update at fixed exposure

The [isolated experiments](results/gaussian_isolated.csv) use $`N=128`$, $`t_0=1`$ and eight buffer sites per available side. CMI and loss use the entire fermionic exterior. The added clock in the last two rows is as long as the preparation time.

| Bond | $`w`$ | $`h`$ | CMI | Loss | Motion | New fit | Frame rotation |
|---|---:|---:|---:|---:|---:|---:|---:|
| First | 10 | 0.125 | 0.01020 | 2.20e-6 | 0.04706 | 5.25e-6 | 8.26e-5 |
| Center | 18 | 0.125 | 0.01130 | 6.76e-5 | 0.04251 | 1.25e-4 | 3.56e-4 |
| First | 10 | 1 | 0.01020 | 7.80e-6 | 0.24897 | 2.04e-5 | 3.72e-4 |
| Center | 18 | 1 | 0.01130 | 2.38e-4 | 0.22664 | 4.43e-4 | 1.50e-3 |

## Connected continuations

Each row starts independently with the exact global root at $`t_0`$. There is no restart within the interval. Use four symmetric forward/reverse sweeps of step 0.125, with the two half steps on the last bond combined. This gives $`4(2N-3)`$ physical gates. Motion is the distance from the initial root to the continuous-time reference. The split column is the exact split-root discrepancy. Errors are peaks at the four sweep endpoints against continuous time.

| $`N`$ | $`t_0`$ | $`w`$ | Motion | Split | New fit | Frame rotation |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0 | 24 | 1.4142 | 0.001994 | 0.02522 | 0.03903 |
| 64 | 0.125 | 24 | 1.4138 | 0.001629 | 0.01532 | 0.02544 |
| 64 | 1 | 24 | 0.8606 | 0.000610 | 0.007724 | 0.01268 |
| 64 | 4 | 16 | 0.1805 | 0.000122 | 0.008229 | 0.01263 |
| 64 | 4 | 24 | 0.1805 | 0.000122 | 0.004137 | 0.006490 |
| 128 | 4 | 24 | 0.2542 | 0.000170 | 0.006674 | 0.009970 |
| 256 | 4 | 24 | 0.3565 | 0.000239 | 0.009962 | 0.01463 |

At $`N=64`$, $`w=24`$ we also measured every gate on its own exact split input. In the table $`\delta`$ is the signed distance delivered by applying the actual fitted unitary to that input. The sum bounds error against the split reference by telescoping. These are observed defects, distinct from the upper estimates for an ideal unitary.

| $`t_0`$ | Median CMI | Max loss | Max $`\delta`$ | $`\sum\delta`$ |
|---:|---:|---:|---:|---:|
| 0 | 0.001342 | 5.63e-5 | 0.003573 | 0.14834 |
| 0.125 | 0.002195 | 2.77e-5 | 0.0001523 | 0.03091 |
| 1 | 0.008577 | 2.48e-5 | 0.0000529 | 0.01497 |
| 4 | 0.02476 | 2.13e-5 | 0.0000294 | 0.008857 |

At $`t_0=4`$ adding the peak split discrepancy gives **0.008979**. In particular the observed accuracy is not solely a cancellation of large errors. Median CMI grew over these starting times, while the maximum loss, actual defects and motion fell. The size of the motion is a confounder, and the maxima of loss alone cannot explain the change in error. The largest late run is close to the 0.01 benchmark. Fixed width gives no guarantee at larger sizes.

**Checks.** At $`N=64,t_0=4,w=24`$ halving the step gives error 0.0041375 and split discrepancy 0.0000305. Increasing the outer pad from 8 to 14 gives 0.004137. Increasing the collar from 6 to 10 gives 0.003969. Changing $`\lambda`$ from $`10^{-6}`$ to $`10^{-4}`$ gives errors 0.004119 and 0.004254. All gate factors are checked for orthogonality and finiteness. A divide-and-conquer SVD produced a nonfinite factor in an exploratory ridge check. All published runs here use the QR-iteration SVD driver instead. Direct entropy subtraction retains tiny negative values near roundoff on vacuum prefixes. The large-buffer [isolated tests](pump_loss.md) use positive-integrand quadrature.

Run `python3 -m transition_tdvp.cmi_loss_lift.gaussian` from the repository root. [Implementation](gaussian.py) · [Parameter sweep](results/gaussian_runs.csv) · [Endpoints](results/gaussian_endpoints.csv) · [Gate data](results/gaussian_gates.csv) · [Tests](gaussian_test.py).
