# Spatial MPO S-II-P through the crossing

[Main study](REPORT.md) · [Physical model](METHODS.md) · [Original spatial trials](SPATIAL.md) · [Shared solver](../compact_siip/site.py) · [Data](crossing_data/comparison.csv)

**At $V=0$ all three sizes pass the 1% signed global target through $t=1.2$, including the bath half-mix at $t_c=\ln 2$.** The largest stored spatial bond was four at every size. The original spatial solver missed the target at $t=.01$ for 65 spins. The new method is an opt-in one-site variant of projected Sylvester evolution. It uses no full-system matrix or full-system diagonalization.

## Results

The standard settings are shared across sizes. A starts at the physical product and evolves continuously. Each B point reconstructs the physical spin root at that time from a fresh copy of A. Every bath layer starts from the numerical trajectory. Its output is discarded after scoring. We never step across the pole of a reduced time-local equation.

| Spins | Peak A | At $t_c$ after all baths | Peak across A and B | Standalone to $t_c$ | All 12 reconstructions and A, median (range) |
|---:|---:|---:|---:|---:|---:|
| [17](crossing_data/standard_17_times.csv) | 0.00375% | 0.01548% | 0.02582% | 1.23 s | 3.19 s (3.12–3.44) |
| [33](crossing_data/standard_33_times.csv) | 0.00530% | 0.02189% | 0.03647% | 2.49 s | 6.59 s (6.47–6.80) |
| [65](crossing_data/standard_65_times.csv) | 0.00750% | 0.03095% | 0.05154% | 5.05 s | 13.69 s (13.66–13.72) |

![Reconstructed signed errors through time, peak by step policy and cost versus size](crossing_data/spatial_crossing.png)

Panel a uses the standard policy. Lines connect independent B outputs. Panels b and c use matching policies. Fast and standard times have three runs each. Refined times have one. Timers include setup, positive opening, continuous integration, all projected exposures and any deterministic conjugations. The standalone column uses the original scored run. [Replays](crossing_data/timing.csv) use the same numerical settings and check A and completed B endpoints.

**Cost and accuracy at 65 spins.** In the [standard run](crossing_data/standard_65_summary.csv) A took 4.87 s including .024 s for the opening. The 12 B layers took 8.79 s and the independent observer another 12.31 s. The crossing layer alone took 1.65 s. We advanced 40 continuous steps with 160 simultaneous force evaluations and 5,120 small projected solves. The 384 bath updates took 6,848 steps, including 1,472 in the critical layer. Each step has four projected stages. There were no retries or Krylov iterations. The largest matrix diagonalized by a force was $64\times64$. The 7,049 scored errors include the opening, each accepted endpoint, all exposures and the deterministic operations. The worst error occurred during reconstruction at $t=1.2$. Endpoint norm drift stayed below $8\times10^{-15}$.

The faster policy reached 0.19363% peak in 10.50 s (10.47–10.78). Refinement reduced the peak to 0.00326% in 25.21 s. At $t=.01$ the standard A errors were $1.26,1.78,2.52$ in units of $10^{-6}$, compared with [previous peaks](SPATIAL.md) of $.001006,.003550,.010130$ through the same short interval. The old 65-site calculation spent 10.68 of its 14.09 integration seconds in MINRES. Both the initialization and the integration have changed.

## What the solver does

Let $Y$ be the signed root MPO in real orthonormal Pauli coordinates. A one-site insertion uses the orthonormal left and right environments at site $j$,

$$
B_j(x)=\sum_{apb}x_{apb}L_a P_p R_b,\qquad
Y=B_j(x_j),\qquad D_j=4\chi_{j-1}\chi_j.
$$

1. QR sweeps give these bases and the maps back to the stored core gauge. For each product term of the physical generator, consider all centers inside its support interval. Compute the fraction of the adjoint action on the exterior bases that remains in those bases, using the squared Hilbert–Schmidt norm. Select the site with the least leakage. Roundoff ties favor the middle of the support, then the lower index. This is reevaluated at every continuous stage. It uses no dual variables, model labels, parity, bath time, Markov length, reference bond or reference root.
2. Group the terms assigned to each site into $\mathcal L_j$. Sweep three copies of the root bases to form $T_{abc}=\operatorname{Re}\operatorname{Tr}(B_a B_b B_c)$, suppressing the site index. With $M=T(x_j,\cdot)$, solve

$$
2M v_j = B_j^*\mathcal L_j(Y^2).
$$

   The projection is performed before inversion. For a product map whose squared relative leakage is below $10^{-13}$, its adjoint preserves the test space to numerical tolerance. Apply its projected matrix to $Mx_j$. For the other terms contract the transformed three-copy environments directly. Retain positive eigenmodes above $10^{-9}$ of the largest eigenvalue of $M$, and remove radial drift. The signed root itself is never clipped or realigned.
3. Convert each velocity back to its original core coordinates and advance all cores together by RK4. The physical velocity is the sum of the one-core insertions. Only the opening uses a product of finite maps in A. In B one product jump is active, so its exterior bases are fixed throughout that exposure. Reuse their contractions and store just the varying core for each step. For exposures after the crossing, apply the deterministic unitary as an actual physical conjugation.
4. The auxiliary opening starts from the product projector. Apply half rotations from the Hamiltonian strings, then $Y\leftarrow Y+\sqrt{g h}\,JYJ^\dagger$ for each supplied jump of rate $g$, followed by reversed half rotations, spatial SVD compression and normalization. This is a short positive root approximation before truncation. It can be inaccurate for overlapping output supports. The opening is charged and tested, and no analytic bath or spin root enters it. Its standard 65-site signed error was $1.16\times10^{-7}$.

**Storage.** The state takes $O(N\chi^2)$ entries. A sweep uses $O(N\chi^3)$ exterior contractions and up to $O(ND^2)$ projected matrix storage, $D=\max_j D_j$. An exposure caches a cubic array only for $D\le96$. The local opening gates span at most four sites. The opening cap is 12 with relative SVD threshold $10^{-7}$. The retained rank is fixed during the trajectory. The scored standard 65-site process reached 76.25 MiB RSS before the observer, including stored step histories. The sweep and the series of bath updates have different costs. Each independent bath still rebuilds its exterior, which can give quadratic work in chain length across a layer. Three sizes give no asymptotic runtime guarantee.

## Verification and limits

**Why check the physical equation?** Adding the solutions of separate projected equations need not solve the coupled tangent problem on a general state. The [independent residual probe](spatial_residual.py) contracts the original physical Liouvillian and the sum of the insertion velocities by untruncated QR. At each of the 12 A checkpoints and three exposures of a middle bath per checkpoint it reports

$$
\frac{\lVert YV+VY-\mathcal L(Y^2)\rVert_F}{\lVert\mathcal L(Y^2)\rVert_F}.
$$

The standard A samples were below $1.1\times10^{-14}$ and all standard B probes below $6\times10^{-7}$. The refreshed force must use the same center as the accepted bath. The tie rule matters close to complete mixing. At exposure 11 the largest refined relative residual was $6.47\times10^{-5}$ on a source of norm $7.38\times10^{-15}$ with absolute residual $4.77\times10^{-19}$. [65-site probes](crossing_data/refined_65_probe.csv)

The [offline bond-four observer](spatial_reference.py) independently constructs the exact physical root for every incoming bath prefix and exposure. It uses the $V=0$ identity only during scoring. Small-system comparisons with direct physical evolution at five and seven sites agreed within $3\times10^{-8}$. Signed distances are computed by QR with no phase, gauge or sign optimization. A pass requires the largest distance plus $2\times10^{-6}$ to be strictly less than .01. Critical endpoints use the exact half-mix. At exposure 9 the independent exact-channel root error bound is $\sqrt{32 e^{-18}}<.000699$ at 65 sites. The measured endpoint error already includes that approximation.

**Scope.** The generic site selection finds nearly invariant spaces in this benchmark. That property is a numerical finding and a practical limitation. The [transfer tests](test_site_transfer.py) also cover rotated axes with nonuniform rates, independent driven mixed spins, and a correlated mixed pair with nonunitary jumps. A [random MPO test](test_spatial_field.py) checks the direct projected source when adjoint closure fails.

In a [five-spin $V=.5$ stress test](crossing_data/interaction.csv), the standard fixed-rank trajectory first exceeded 1% at $t=.14758$ and reached 2.65% at .2. The full relative residual at .2 was .126 while the projected residual was only .000054. Keeping nearly singular opening directions at threshold $10^{-11}$ was worse, with a signed distance of 1.414 at .0014. These findings limit the large-size accuracy claim to $V=0$. The previous full-core controls and the legacy solver defaults remain intact. More general interacting trajectories need rank enrichment or a coupled correction.

## Reproduction

Use the [study environment](README.md#environment-and-checks) from the repository root. The solver uses deterministic double precision. The [scheduler](spatial_crossing.py) sets the positive opening duration, relative growth bound and maximum A step. For exposures the step is the smaller of the ceiling and the listed scale divided by squared root speed, clipped to the remaining interval. The refined run changes several controls together.

| Policy | Opening | Growth | A ceiling | B ceiling | Scale | Half-mix exposure |
|---|---:|---:|---:|---:|---:|---:|
| Fast | .001 | .6 | .09 | .31 | .18 | 9 |
| Standard | .001 | .4 | .055 | .22 | .12 | 9 |
| Refined | .0005 | .2 | .0275 | .11 | .06 | 11 |

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
d=transition_tdvp.dynamical_markov
for mode in standard fast refined
do
    for n in 17 33 65
    do
        python3 -m "$d.spatial_crossing" "$n" "$mode"
    done
done
python3 -m "$d.spatial_controls" stress
python3 -m "$d.spatial_controls" time
python3 -m "$d.crossing_plot"
python3 -m pytest -q transition_tdvp/loss_siip transition_tdvp/compact_siip transition_tdvp/dynamical_markov
~~~

[Audit](crossing_audit.py) checks the 45,191 scored steps, clocks, counters, margins and residuals. Run `python3 -m transition_tdvp.dynamical_markov.crossing_audit` alone to check the stored results. The [raw tables](crossing_data/) give times in seconds and distances as fractions. In the compressed histories `k` is the zero-based bath index, `u` its exposure, `det` marks a deterministic conjugation and `final` identifies completion of a channel.
