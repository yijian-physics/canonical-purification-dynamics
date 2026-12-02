# What the perturbations remove

The ring keeps the original Poisson clocks, geometry, odd-sector preparation and the two local event rules. Only the scrambling probability changes. The absorbing and active labels refer to the thermodynamic phase diagram. An odd finite ring must keep an odd number of defects, including in the absorbing phase. [Original phase diagram](https://arxiv.org/abs/2605.29113) · [Ring experiments](ring.md)

## Open gain chain

Add one independent jump $\sqrt{\gamma}\,c_j^\dagger$ per physical site to the original jumps $c_j^\dagger+c_{j+1}^\dagger$. In the open-chain cosine basis the gain rates are
$$
\lambda_k=\gamma+4\sin^2(\pi k/2N),\quad k=0,\ldots,N-1 .
$$
For $\gamma>0$ the previously dark orbital fills. All modes have occupation $1-\exp(-t\lambda_k)$ from vacuum. The stationary state is completely filled. Orthogonality to the original dark orbital would impose the wrong physics. The gap in these **occupation** rates equals $\gamma$ for every size. Global distance to the stationary product can still depend on $N$. The integrator uses a separate positive opening on the physical sites and then the projected force. The exact covariance and spectra in the following calculations are independent validation. [Original coherent models](https://arxiv.org/abs/2610.18983) · [Modified pump implementation and accuracy observations](pump.md)

### Finite-time bulk CMI

For two single-site endpoints separated by $b$ sites on the infinite chain, define $H$ as the hole covariance. A staggered phase change makes its entries $H_{ij}=e^{-\gamma t} e^{-2t}I_{|i-j|}(2t)$. For an interval, the two matrices entering its fermionic entropy are the principal submatrices of $H$ and $I-H$. They have spectra in $[a,1]$ for $a=\min(e^{-(4+\gamma)t},1-e^{-\gamma t})>0$ at fixed $t>0,\gamma>0$. This uniform interval gap is the feature used below.

For a scalar occupation $x$, integrate $\log(s+x)+\log(s+1-x)-\log s-\log(s+1)$ over $s\ge0$ to recover its binary entropy. In the combination $2S_{b+1}-S_b-S_{b+2}$ the affine terms cancel. For each of the particle and hole covariances $A$ and $T=A_{[1,b+2]}+sI$, let $r=-T^{-1}_{1,b+2}/\sqrt{T^{-1}_{11}T^{-1}_{b+2,b+2}}$. Taking the Schur complement of the buffer gives the positive integrand $-\log(1-r^2)$ for that covariance. We evaluate the two partial correlations by Toeplitz recursion and integrate. This avoids subtraction of nearly equal interval entropies. The quadrature error estimate excludes binary64 roundoff. The independent entropy-difference and quadrature estimates agree where subtraction is resolved. [Positive-integrand implementation](gaussian_cmi.py) · [Numerical CMI](results/gaussian_cmi.csv)

The same representation gives an exponential bound for this geometry at every fixed $t,\gamma>0$. Let $D_{jj}=e^{\theta j}$. The absolute sum of the change in any row or column under this similarity transformation is at most
$$
\delta(\theta)=e^{-\gamma t}
 \sqrt{e^{2t(\cosh 2\theta-1)}-2e^{2t(\cosh\theta-1)}+1}.
$$
This follows by Cauchy–Schwarz on the nonnegative infinite heat kernel, whose moment generating function is $e^{2t(\cosh\theta-1)}$. Thus $\|DTD^{-1}-T\|_2\le\delta(\theta)$ uniformly in the interval length. Choose $\theta>0$ with $\delta=a/2$ and put $c=\delta/(a-\delta)$. The resolvent identity bounds the norm of $DT^{-1}D^{-1}-T^{-1}$ by $\delta/[(s+a)(s+a-\delta)]$. Its corner entry is $(e^{\theta(b+1)}-1)T^{-1}_{b+2,1}$. The inverse diagonal entries are at least $1/(s+1)$. Consequently $|r|\le c/[(e^{\theta(b+1)}-1)(s+a)]$. For sufficiently large $b$, this is at most $1/\sqrt2$ for every $s$. Using $-\log(1-r^2)\le2r^2$ and integrating both covariances proves
$$
I(1:1\mid b)\le\frac{4c^2}{a(e^{\theta(b+1)}-1)^2}.
$$
This sufficient exponent can be loose. It establishes exponential screening for the singleton geometry used in the tests. The matrix argument uses the analytic covariance of this particular model. The proof does not infer a universal Markov length from a relaxation gap.

## S120 with independent onsite dephasing

Use $J_j=X_j+X_{j+1}$ on every internal bond, both original boundary jumps, and independent $\sqrt{\gamma}X_j$ on every site. In the common $X$ basis a single onsite jump damps a differing bra/ket bit by $e^{-2\gamma t}$ and preserves all diagonal entries. The exact interval density from the polarized product is its original finite Schur kernel multiplied entrywise by $e^{-2\gamma t\,d_H(s,s')}$. Taking a partial trace preserves this formula on an interior subinterval with the required two boundary terms. [S120 and the finite-interval kernel](https://arxiv.org/html/2610.18983v1#A10) · [Spin evolution](spin.md)

The interference relevant to the **initial excitation block** is lifted. Its $L$ interval eigenvalues are $\gamma+2+2\cos[\pi j/(L+1)]$ for $1\le j\le L$. In contrast, the original finite open S120 operator already damps every individual off-diagonal coherence at a rate of at least 4 in this normalization. To see this, write the normalized bra/ket differences as $d_j=0,\pm1$ with $d_0=d_{N+1}=0$. Every nonzero string has $\sum_{j=0}^N(d_j+d_{j+1})^2\ge2$, from the two ends of its nonzero support. With onsite dephasing the minimum rate is exactly $4+2\gamma$, attained for one difference. All diagonal operators remain stationary. These two gaps answer different questions.

### Shared initial response

For both coherent models the nonaffine first-order entropy of an interval is $-t\sum_j\lambda_j\log\lambda_j$. Its second length difference gives the CMI derivative at $0^+$. At $\gamma>0$ let $r=e^{-\mathrm{arcosh}(1+\gamma/2)}$. The complex Fourier coefficients $f_m$ of $\lambda\log\lambda$ for even $m\ge2$ equal
$$
 r^{m-1}\left[\frac{1}{m(m-1)}-\frac{r^2}{m(m+1)}\right].
$$
Indeed $\lambda=(1+r e^{ik})(1+r e^{-ik})/r$. Summing the Fourier expansion on the interval sine momenta leaves an affine term in $L$ plus $D_L=2(L+1)\sum_{j\ge1} f_{2j(L+1)}$. The derivative is $D_b-2D_{b+1}+D_{b+2}$. Its exponential decay rate per buffer site is $2\,\mathrm{arcosh}(1+\gamma/2)$. At zero added rate the algebraic susceptibility of the original paper is recovered. The finite-time S120 interval entropy results extend through seven buffer sites and do not establish an infinite-chain decay law at fixed positive time. [Stable derivative and small-interval checks](bulk.py) · [Comparison data](results/bulk_cmi.csv)

## Representation alone

At each recorded physical time, unfold the exact signed root across every physical-site cut. Write $s_{j,k}$ for its ordered Schmidt values. For unrestricted bond $\chi$, the best Frobenius approximation error is between $\max_j(\sum_{k>\chi}s_{j,k}^2)^{1/2}$ and $(\sum_j\sum_{k>\chi}s_{j,k}^2)^{1/2}$. The first inequality is Eckart–Young at a single cut. Successive TT-SVD gives the second. Both refer to a spatial tensor at the specified time. Positivity restrictions and the dynamics used to reach it can add cost.

For the pump, the canonical root vectorizes to a doubled Slater state on the physical-site lattice. Cross-cut singular values of the Slater projector determine the one-mode probabilities, and pruning the independent occupation products gives each discarded mass. For S120 we directly diagonalize the independent interval kernel through ten sites and unfold the physical operator in paired-site order. These computations never generate an update in the measured integrator. The rank ranges in the report maximize the necessary and sufficient thresholds separately over ten times $\{.001,.01,.125,.5,1,2,4,8,16,32\}$. Values between samples, symmetry constraints, and controlled continuous-time interpolation require separate comparisons. [Rank code](spatial_rank.py) · [All 300 reference comparisons](results/spatial_ranks.csv)

Matching a local physical observable also checks the change in clock speed. For the pump, solve for the original time with the same open-chain mean filling. A target filling above the dark-constrained maximum is recorded as unmatched. For S120 each one-site polarization is $e^{-(4+2\gamma)t}$, so the corresponding original time is $(1+\gamma/2)t$. At 128 pump sites and modified time 0.5, the same mean filling occurs at original time 1.17088. The corresponding $10^{-3}$ spatial bond brackets are 6–10 and 34–71. At ten spin sites and modified time 0.125 the modified bracket is 4–4 and the equal-magnetization original bracket is 9–13. These comparisons use the exact roots at the matched activity. [Equal-activity data](results/activity_matched_ranks.csv)
