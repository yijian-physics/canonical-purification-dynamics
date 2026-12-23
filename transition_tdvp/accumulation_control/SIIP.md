# Occupancy-aware projected S-II-P

[Opt-in controller](siip.py) · [Numerical tests](siip_test.py) · [Development measurements](development/siip_prototypes.csv) · [Original projected endpoint](../study_b_prepared_siip/solver.py)

## A two-vector predictor

Write $X$ for the current normalized Hermitian MPO and $B=UXU^\dagger$ for the conjugated image. The conjugation is an involution. Form the scalar $a=\operatorname{Re}\langle X,B\rangle_F$ by one MPO overlap. For a positive input $0\le a\le1$. Use the trial root $Z=(X+\beta B)/\sqrt{d}$ where $d=1+2a\beta+\beta^2$. For the current operation alone, expanding the density defect gives

$$
\begin{aligned}
d\left[ Z^2-(1-q)X^2-qB^2 \right]
&= \left[(1-q)\beta^2+(1-2q)a\beta-q\right](B^2-X^2) \\
&\quad+\beta\left[\{X,B\}-a(X^2+B^2)\right].
\end{aligned}
$$

The first operator changes sign under conjugation and the second is invariant. Hence they are orthogonal in the Hilbert–Schmidt inner product. Cancel the first coefficient using

$$
\beta=\frac{2q}{c+\sqrt{c^2+4q(1-q)}},\qquad c=(1-2q)\,\operatorname{clip}(a,0,1).
$$

This predicts $\beta\sim\sqrt q$ for orthogonal openings and $\beta\sim q/a$ for fixed positive occupancy and small $q$. It matches only one component of the defect. One global scalar cannot distinguish every already occupied direction from every new one. The signed root may also have negative eigenvalues. The predictor uses no state other than the current MPO and no future channels.

The Gram overlap is measured before the incoming compression. Study B applies the weight to its compressed input and Hermitian-retracts the sum. A small positive backoff factor $1-10^{-5}$ when $|a|<10^{-10}$ avoids feeding a nearly exact opening to a relative linear solve with a machine-zero source. All accepted positive exposures still execute a projected correction.

An alternative `predictor="projected"` computes the reduced densities of $X$, $B$ and the unnormalized $X+B$ on the support span (at most three sites, one for longer spans). Their combination gives the quadratic trial density on this window. It minimizes the projected local density mismatch over the overlap weight, the legacy weight, three damped legacy weights, half the overlap weight and $q$. It adds three sets of bounded marginal contractions. The extra contractions gave the same development peak errors as the scalar predictor on both weak paths, so the default uses the scalar.

## Numerical controller

The solver name, channel and physical output remain those of the [projected midpoint implementation](../study_b_prepared_siip/solver.py). For the inherited finite-exposure region $q\ge0.04$, retain its settings and interpolation. For smaller $q$, call $u=\epsilon/\max(1,Mh)$ the per-map allowance, with requested accuracy $\epsilon=0.01$, planned number of maps $M$ and horizon multiplier $h=1$. Assign separate soft limits.

| Quantity | Setting |
|---|---:|
| Incoming tail tolerance | $\min(0.0019,u)$ |
| Retraction tail tolerance | $\min(0.0007,0.4u)$ |
| First projected relative tolerance | $\min(0.005,2.5u)$ |
| Local density stopping tolerance | $\min(0.0027,0.24u)$ |

These are linear-in-depth scales for potentially coherent errors. They are heuristic settings. No additive global error bound follows. The `budget` ablations test each allocation separately. The prior square-root budget remains a separate comparator. All physical contractions, retries and trial outputs count in solver time. The live input is immutable. No numerical history survives to become stale after a rotation.

~~~text
Compute q from the supplied exposure and choose the predictor.
Run Study B with its projected tangent solve and the chosen policy.
For the last correction v and Krylov source b, estimate
    remainder = norm(v)^2 / (2 sqrt(q))
    projected defect = relative residual × norm(b)
    solve contribution = projected defect / (2 sqrt(q))
Measure incoming shift, maximum retraction loss, trimmed correction norm,
local density mismatch and overlap of the trial root with the input.
Flag a warning if
    local mismatch exceeds its target, remainder > u or solve contribution > u/2,
    incoming or retraction displacement exceeds 1.5 times its tolerance,
    or the correction trim exceeds half the retraction tolerance.
For a weak update with a warning and either a single correction or
a last correction above 0.02, retry from the untouched physical input
with two forced corrections and cap 76. On an oversized correction
use the legacy rank-opening seed for the retry.
Reject a timeout or an unsafe candidate. Otherwise return the physical MPO.
~~~

The linear diagnostic is the achieved projected Krylov defect before tangent truncation. The controller compares the measured incoming, retraction and increment truncations with their own limits and independently checks the physical marginal after retraction. The factor $2\sqrt q$ is a scale for a newly opened scalar Sylvester denominator. There is no uniform spectral lower bound of this size. A warning can survive after two corrections. It stays in the log. A hard failure occurs on a nonfinite indicator, nonpositive branch overlap, a weak final correction larger than 0.05, or incoming shift, retraction or local residual above the requested accuracy. Branch overlap detects a global sign flip but cannot certify positivity. Only the offline principal-root distance grades the result.

Study B allows one internal high-rank retry per default exposure. The controller adds at most one retry with internal tightening disabled. The log stores every attempted solve, prepass and rank retry. Transactional failures return only the original input. Exact zero exposure is the identity and never occurs as a production bath map.

## Development checks and failure modes

[Prototype records](development/siip_prototypes.csv) report exploratory process CPU, distinct from the paired timings. The first prototype changed only the seed in Study B. The second added the allowance and diagnostics. These logs precede the numerical safeguards below. All development bath runs used the first five layers of `s11c-5`, `r11c` and `r9d`. No transfer cases entered selection.

On the 11-spin five-way split, changing only the seed gave 0.0303% peak error. The combined prototype reached 0.0170% using 25 corrections and maximum rank four. Keeping the old seed with the updated budget gave 0.0906% with 45 corrections. On the repeated original weak bath, the corresponding peaks were 0.0764%, 0.0615% and **1.1144%**. In both weak cases, reverting the stopping criterion while retaining the predictor and budget gave the same development errors. These controls support a predictor effect. They cannot establish a benefit from the stopping logic on those two paths.

Two four-spin synthetic controls exposed shortcomings during development. Each used the specified two-spin diagonal distribution tensored with an independent maximally mixed two-spin state, and an XX conjugation on the first pair at $q=0.002$.

- With distribution $(1,0,0,0)$ the unmodified overlap predictor could produce a projected source of $5.0\times10^{-16}$. The relative Krylov solve magnified roundoff, leaving 1.074% signed error. The backoff reduced this to $2.3\times10^{-12}$ in absolute distance or less.
- With distribution $(0.1,0.7,0.2,0)$ the large occupied sector hid a null mode. The initial prototype gave 4.57% signed error, then an intermediate safety check rejected that endpoint. The bounded retry using the original opening scale produced a distance below $6.3\times10^{-6}$.

The [tests](siip_test.py) include these cases, nearly singular and mixed inputs, complex involutions, a nonunitary virtual gauge change, an exact zero and a tiny exposure, timeouts, retry isolation, sign reversal and unchanged large-exposure outputs.

~~~bash
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m pytest -q -p no:cacheprovider transition_tdvp/accumulation_control/siip_test.py
~~~
