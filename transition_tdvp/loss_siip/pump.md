# Fermion pump in a spatial MPO basis

This control asks how much of S-II-P's cost comes from the choice of
representation. It uses the original nearest-neighbor gain pump at zero
onsite gain. The input is a supplied positive-time root as in the
[local lift study](../cmi_loss_lift/results/gaussian_runs.csv). The
calculation includes a finite-bond representation of that input in its
error budget. It does not solve the vacuum opening problem.

## Spatial projection

For a Hermitian root MPO $X$, let $B$ be an orthonormal real tangent frame
in paired-site Pauli coordinates. Each stage solves

$$
 B^*\{X,Bv\}=B^*\mathcal L(X^2)
$$

by matrix-free MINRES. The first solve starts at zero. Later solves project
the previous rounded velocity onto the new frame. The implementation uses
the same generator MPO and Sylvester action for every stage. It needs no
dark orbital, jump-specific predictor, covariance update, or observations.
It removes the radial component and rounds the force to at most twice the
root bond cap before the common third-order integrator combines stages.
The retraction normalizes the Hermitian root after TT-SVD. Positivity after
truncation is not guaranteed.

The one-site frame fixes the active ranks used for tangent variations.
Its real dimension is
$4\sum_{j=1}^N r_{j-1}r_j-\sum_{j=1}^{N-1} r_j^2$, where $r_0=r_N=1$.
The source contracts two copies of $X$ through the generator MPO, storing
a suffix environment per site and streaming a prefix to project each local
variation. These contractions work for general qubit Liouvillian rails.
The two-site control uses the existing `compact_siip` projection, which
allows extra rank directions. Savings from restricting the frame can come
with a loss of accuracy. Increasing the bond cap still makes the spatial
contractions expensive.

## Results

The table rounds reported errors to five decimal places.

| Sites | Start | Cap | Sites varied | Input upper | Peak interval | Evolution (s) | Missed / 12 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4 | 24 | 2 | 0.00565 | 0.00596–0.00603 | 10.62 | 1 |
| 16 | 4 | 24 | 1 | 0.00565 | 0.00756–0.00763 | 4.30 | 3 |
| 32 | 4 | 32 | 1 | 0.00658 | 0.00891–0.00907 | 30.18 | 1 |
| 64 | 4 | 40 | 1 | 0.00685 | 0.00860–0.00909 | 157.41 | 1 |
| 16 | 1 | 24 | 1 | 0.00219 | 0.00937–0.00940 | 7.76 | 12 |

At 16 sites and start time 4 the one-site frame reduces the maximum
tangent dimension from 72,192 to 19,776 and takes about 40% of the
two-site time. Both meet the 0.01 trajectory target. At 64 sites the
one-site dimension reaches 281,920. The input already uses about two
thirds of the target error. The width-24 local determinant fit on the
same 64-site continuation has a peak signed error of 0.00414 and uses an
exact Gaussian input. The [lift control](results/gaussian_lifts.csv) took
about 0.46 seconds, far less than the spatial calculation.
See [Gaussian S-II-P](gaussian.py) for the representation-matched comparison.

[Offline Schmidt tails](results/pump_ranks.csv) bound the optimum error for
an unrestricted MPO at each cap. The lower bound takes the maximum over
cuts of the square root of discarded mass. The TT-SVD upper bound uses the
square root of its sum over cuts. Both are maximized over the five sample
times. At start time 4, caps below 19 cannot meet 0.01 at all five samples
for any of 64, 128 and 256 sites. Caps 36, 46 and 57, respectively, suffice
for independent static approximants. These bounds omit normalization,
Hermiticity constraints and time integration error. Only 16, 32 and 64
sites were evolved in this spatial control.

## Measurement and reproduction

From the repository root, run the following commands.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m pytest -q transition_tdvp/loss_siip/pump_test.py
python3 -m transition_tdvp.loss_siip.pump_study
```

The fixed grid has four steps of length 0.125. All five observations,
including the input, compare to the continuous-time **signed** canonical
root. For each time, an independently constructed Gaussian Schmidt MPO
$Y$ with discarded-tail bound $\epsilon$ gives the interval
$[\max(0,\|X-Y\|_F-\epsilon),\|X-Y\|_F+\epsilon]$.
These are binary64 estimates using the Schmidt bound in exact arithmetic.
They do not include floating-point roundoff. The observer runs after the
trajectory and cannot change it.

[Run data](results/pump_spatial.csv) report evolution wall time separately
from input construction and reference scoring. Timings are single runs
and can vary under concurrent load. The iteration cap regularizes each
projected solve. The column `missed` counts stages that reached their
budget without attaining the residual tolerance, and `maxres` records the
largest measured relative residual. Only the [independent signed errors](results/pump_endpoints.csv)
test trajectory accuracy. Rank and iteration budgets are explicit.
CMI plays no role in step selection or acceptance.
