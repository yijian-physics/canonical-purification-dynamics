# Earlier entrances for physical-site S120 Galerkin dynamics

Both openings previously censored at bond 3 now lead to actual Galerkin trajectories through time 32. At 64 sites the first accepted root is at time 1.5; at 128 sites it is at time 2. Their signed distances from the stationary root at entrance are at least 0.01385 and 0.002671, respectively. Every subsequent step solves the two-stage tangent-projected Sylvester force equation on the current numerical root. A finite channel from the polarized vacuum supplies one entrance. The pre-entrance transient is unresolved by the Galerkin trajectory. [Earlier TDVP controls](tdvp.md) · [Every bridge case and cost](results/bridge/summary.csv)

| Sites | Opening | Root bond | Steps to 32 | Peak signed bound from the original ledger | Peak with a stronger physical gap | Evolution time |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1.5 | 3 | 61 | $8.66\times10^{-4}$ | $2.59\times10^{-4}$ | 12.0 s |
| 64 | 1.5 | 4 | 122 | $1.46\times10^{-4}$ | $4.79\times10^{-5}$ | 34.7 s |
| 128 | 2 | 3 | 42 | $6.53\times10^{-6}$ | $3.33\times10^{-6}$ | 16.1 s |
| 128 | 2 | 4 | 42 | $2.13\times10^{-5}$ | $1.01\times10^{-5}$ | 25.1 s |

The bond-3 endpoint bounds at time 32 are $8.66\times10^{-5}$ and $2.30\times10^{-6}$. On 64 sites a cubic proposal compressed to bond 4 reduced the opening's scaled square defect to $2.79\times10^{-5}$. With step size 0.25 and the stronger physical gap, every stored checkpoint passed $10^{-4}$ and the terminal bound was $1.97\times10^{-5}$. The 64-site cap, seed degree and step size changed together in this comparison. Each number bounds the global signed Frobenius error of a stored checkpoint in the original solver's floating-arithmetic convention. Independent S125 density scoring is timed separately. Its largest positive discrepancy over the accumulated physical-defect ledger across all five trials is below $6\times10^{-16}$.

## Opening and sign propagation

The normalized affine or cubic moment polynomial of the scaled kernel $B=2^N\Phi_{t_0}(\rho_0)$ is Hermitian-rounded to the requested spatial bond. Its square is compared directly to the single opening channel. For $X$ at this entrance and every $\beta\ge0$, the least eigenvalue of $\sqrt d X-\beta B$ is also a lower bound on the least eigenvalue of $\sqrt d X$ because $B$ is positive. This can reveal a positive branch where a bound on the sum of absolute Pauli coefficients is inconclusive.

At a later trial $Y$ one may use $\Phi_h(X)$ as a positive witness computed from the incoming numerical root. The physical channel is positive and unital, hence $\sqrt d X\succeq gI$ implies

$$
\lambda_{\min}(\sqrt d Y)
\ge g+\lambda_{\min}\bigl(\sqrt d [Y-\Phi_h(X)]\bigr).
$$

The difference is regauged at full bond and bounded in Pauli coordinates. At 128 sites and bond 4, this sufficed throughout. At 64 sites and bond 4, sign transport alone censored all first-midpoint attempts down to the step floor. The archive includes these rejected attempts. [Opening and transport](bridge.py)

## A direct bound on the stored operator

Divide the MPO for $\sqrt d X$ into consecutive blocks of up to six physical sites. Write each block tensor as a virtual matrix of local operators $A_{ab}$ and separate the block identity coefficient $m_{ab}=\mathrm{Tr}(A_{ab})/d_{\rm block}$ from the traceless local term $Z_{ab}=A_{ab}-m_{ab}I$.

Group the resulting expansion by its first and last traceless block. Contract all identity prefixes and suffixes to obtain exact scalar virtual vectors. A single active block yields a Hermitian operator from the two boundary vectors and $Z$. The sum of its least eigenvalues over disjoint blocks, plus the all-identity coefficient, gives a lower bound for those contributions. For terms with distinct first and last active blocks, take the spectral norms of the contracted head and tail operators, and of the complete interior block operators for each intermediate virtual path. The triangle inequality bounds the operator norm of their sum. A forward vector over virtual indices accumulates these positive terms. Subtraction from the preceding lower bound gives a certificate for the actual input MPO. The local SVD cost is exponential in block width and polynomial in physical length at fixed width and bond.

The resulting entrance lower bounds for $\sqrt d X$ are 0.1662 on 64 sites and 0.5844 on 128 sites at bond 3. The enhanced solver tries a cheap Pauli sign test on each smooth stage, then the direct block bound and the transported sign inequality as needed. Every admitted stage has a positive lower bound. The ordinary force-residual checks, time step rejections and square-defect ledger continue to apply. [Block contraction](bridge_block.py) · [Tests on indefinite dense operators and an independently scored trajectory](bridge_test.py)

An optional offline tightening replaces the original physical gap estimate by its maximum with an entrance lower bound obtained from the existing local-block and replica-strip Gram bounds. Positivity and unitality preserve the physical lower bound at all later times. This reuses the physical data available at the single opening. Independent S125 scores never feed back to the integrator. Each inequality is mathematical, with QR, SVD, eigenvalues and contractions evaluated in binary64. [Gap and score verification](bridge_summary.py)

## Reproduce

From the repository root:

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.coherent_long_time
python3 -m "$m.bridge" 64 1.5 4 0.5 --transport-only
python3 -m "$m.bridge" 128 2 4 0.75 --transport-only
python3 -m "$m.bridge" 64 1.5 3 0.5
python3 -m "$m.bridge" 128 2 3 0.75
python3 -m "$m.bridge" 64 1.5 4 0.25 --nodes 2
python3 -m "$m.bridge_summary"
python3 -m pytest -q transition_tdvp/coherent_long_time/bridge_test.py
~~~

The compressed journals store the configuration, opening sign candidates and seed defect, each accepted or rejected step, cumulative signed bound and independent checkpoint scores. CPU and memory figures are machine-dependent. Worker high-water memory includes the offline S125 scorer. [Raw journals and summary](results/bridge)
