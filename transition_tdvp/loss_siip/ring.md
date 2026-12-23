# Unconditioned SWSSB ring

At scrambling probability 0.8 and final time 1, a common midpoint controller
kept the largest observed signed root error below 0.0041 through 64 sites.
The tests cover a state with nearly constant, large conditional mutual
information (CMI) and a state that loses substantial CMI in its first channel.
The independent reference is exact up to numerical precision at 16 sites.
Results at 32 and 64 sites are sampled estimates against a population MPS.

## Physical representation

The site index is one binary occupation. The bond coordinates come from QR
and SVD. No total parity, sector label, postselection, or conditioned sampling
enters preparation, evolution, or scoring. The seeded input starts with one
defect and applies the existing random adjacent double flips with discarded
outcomes. The edge control uses a randomized initial defect of probability
0.25. The fair control is an independent fair product. In the distant-pair
input only sites 0 and N/2 are correlated. Their joint probabilities are
0.45 on each equal pair and 0.05 on each unequal pair. A two-site SVD prepares
that input, with the intervening sites fair and independent.

For a normalized diagonal root vector $x$, the two-site tangent isometry $B$
uses unrestricted physical variations, a left QR complement, and independent
orthonormal suffixes. Each force solves

$$
 2 B^T \operatorname{diag}(w x) B v = B^T L (w x^2),
 \qquad w = 2^{N/2}.
$$

Here the square is entrywise. Both sides receive the same distributed scale.
The source contracts the physical generator MPO directly against a rounded
symmetric tensor square. Each of the $N$ translates of the three-site event
minus identity occurs once, including the two events crossing the open storage
cut. The symmetric square needs at most $\chi(\chi+1)/2$ states at a cut.
The density and velocity are rounded to $2\chi$. MINRES reuses an insertion
train for $Bv$ and projects the previous velocity for its initial guess. The
physical velocity has its radial component removed. The sign of every root
amplitude is retained when scoring. Population data are read only after
evolution. The full-word tests independently build the tangent matrix and
verify the projected source, action and velocity.

## Channel benchmark

The [exact lift study](../cmi_loss_lift/results/swssb.csv) uses width 9,
step 1/4, and two symmetric sweeps per step. At N = 16 the seeded input has
minimum CMI 0.693124 nats and largest single-channel loss $4.69\times10^{-7}$
through time 1. The [larger-ring probes](../cmi_loss_lift/results/swssb_probe.csv)
also find small loss near the same CMI at time 1. The fair and edge inputs at
N = 16 have the same small loss scale.

For the noisy pair, the first clock at site zero sees the other member in
the exterior at every size here. The buffer and all other exterior sites
are independent. With $s$ the triple and $r$ the remote bit, the joint law
reduces to $P(s,r)=P_{0,N/2}(s_{\rm middle},r)/4$. Applying the local kernel
for exposure 1/8 gives initial CMI 0.368064 and loss **0.080278 nats**.
The test suite checks this reduction against the full 16-site calculation.
This value characterizes the benchmark clock, independent of S-II-P step
selection. The S-II-P projection contracts full-chain environments, so a
bound on a connected unitary with an excluded remote bit does not limit
this operation.

## Shared adaptive run

The [shared integrator](integrate.py) uses RK4 with the midpoint difference
controller, motion budget 0.24, curvature tolerance 0.003, bond cap 8, and
MINRES relative tolerance $10^{-5}$ with at most 64 iterations. It must land
at each quarter time. Every accepted step is scored. S-II-P CPU times include input
preparation. Lift timings cover the ordinary physical MPS polar sweeps at
cap 16. Both exclude reference generation and scoring. Its four steps
have quarter-time outputs only.

| Input | N | Steps | S-II-P peak | S-II-P final | Polar final | CPU s S-II-P | CPU s polar |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seeded | 16 | 4 | .002723 | .002723 | .001848 | .200 | .571 |
| Seeded | 32 | 5 | .003836 | .003836 | .002878 | .662 | 2.425 |
| Seeded | 64 | 6 | .003750 | .003750 | .004316 | 1.664 | 5.413 |
| Pair | 16 | 11 | .003669 | .000648 | .454797 | .590 | .603 |
| Pair | 32 | 11 | .004045 | .000800 | .452806 | 1.395 | 2.472 |
| Pair | 64 | 11 | .004083 | .001163 | .455297 | 2.835 | 5.748 |

The pair error peaks near time 0.051. One MINRES call on the seeded N = 32
trajectory ended with relative residual $1.18\times10^{-5}$, slightly above
the requested tolerance. The other five runs had no misses. The N = 16
untruncated polar lift scored .001502 (seeded) and .454798 (pair). That
small-size dense implementation takes about 0.1 CPU s. The timings compare
the scalable implementations on this machine and do not establish an
asymptotic speed ratio.

## Time resolution and bond controls

The fixed three-stage RK3 baseline uses step 1/8, cap 12 and MINRES tolerance
$10^{-4}$ with at most 12 iterations. At N = 16 its peak signed errors on
seeded, fair and randomized-edge inputs were .000756, .000439 and .000539.
On the noisy pair, increasing the cap from 12 to 16, 24 and 32 left its
first-step peak near .0180. The final error at cap 12 was only .00119.
Checking just the endpoint would have hidden the transient. Splitting the
first step in half reduced the peak to .00510 at cap 12. Halving all steps
gave the same peak, with final error .000320 versus .000403 when only the
first step was split. This identifies initial time resolution as an important
limitation here.

For a common fixed mesh with the first step split across **both** inputs, the
seeded final errors at 16, 32 and 64 sites were .000761, .001181 and .001681.
The corresponding pair peaks were .005104, .005377 and .005663. The nine
steps required 27 force solves in each run and all met their residual
tolerance. At N = 64, CPU time was 3.81 s seeded and 4.90 s pair. The two
fixed-mesh settings and the adaptive setting illustrate different costs at
the same signed error target of 0.01.

## Reference checks and reproduction

The N = 16 observer uniformizes the full continuous-time population generator.
For larger N, separate linear population trains use caps 24 and 32 and maximum
steps 1/16 and 1/32 respectively. Each interval is divided evenly so both
references reach the actual observed times. The signed distance estimator
draws half its words from the squared MPS and half from the finer population,
using 8192 draws per probe and 32768 at time 1. No material clipping or dead
prefix was recorded. All N = 16 sampled S-II-P distances differ from their
exact counterparts by less than $4.8\times10^{-5}$.

The reported lower and upper diagnostics transform two standard errors of
the estimated squared loss. They omit population approximation errors. For
the adaptive runs the largest pointwise upper diagnostic was .004221 and
the largest coarse-to-fine reference distance was .000245, rounded upwards.
For fixed-grid N = 64 the two reference distances at the endpoint were
.000247 seeded and .000148 pair. Reference shifts are refinement checks.
They give no rigorous bound on the remaining systematic error. These
finite-size tests do not prove efficiency at arbitrary CMI loss or time.

From the repository root, use a single BLAS thread.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m pytest -q transition_tdvp/loss_siip/ring_test.py
python3 -m transition_tdvp.loss_siip.ring_study small
python3 -m transition_tdvp.loss_siip.ring_study pair
python3 -m transition_tdvp.loss_siip.ring_study sampled
python3 -m transition_tdvp.loss_siip.ring_adaptive
```

The [small-loss](results/ring_small.csv) and [pair](results/ring_pair.csv)
rows include full-word errors and same-machine lift measurements. Fixed
scaling [times](results/ring_timing.csv) and [samples](results/ring_sampled.csv)
include polar MPS controls. The adaptive [costs](results/ring_adaptive.csv)
and [samples](results/ring_adaptive_samples.csv) record all accepted outputs
after the input. In each sample row, the seed is for S-II-P. Add one for
the refinement comparison and two for the polar lift where present.
