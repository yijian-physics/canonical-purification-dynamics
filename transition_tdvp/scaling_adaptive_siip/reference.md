# What can be verified on the longer interacting chains?

The [primary observer](../adaptive_spatial_siip/crossing_reference.py) compares A with a single symmetric split and bounds a density error before taking a square root. This gives a large reference radius at short times. The [second implementation](prefix.py) constructs the same split root independently and controls the root error by comparing pure trajectories first. This is an observer calculation. Neither the split nor any bound or grading information is supplied to the solver.

## Extension of the short-time bound

Write $X$ for the XX Hamiltonian and $D$ for the diagonal fields and interactions. Each XX jump is a unitary flip. In each random trajectory move all the jumps to the initial time. The input becomes a computational word $u$, and the Hamiltonian at time $s$ is $X+D+\Delta(s)$, where $D+\Delta(s)$ is conjugated by the flips that remain after $s$. Subtract the scalar $\langle u|\Delta(s)|u\rangle$ from the difference. This only changes phase and makes the difference annihilate $u$. Duhamel's inequality now bounds the instantaneous contribution to vector error by $s\|[\Delta(s),X]\|$, since $\Delta(s)$ commutes with $D$.

A jump changes one field touching two bonds and at most two diagonal interactions touching four bonds each. The resulting commutator costs at most $4(.8\cdot 2+2\cdot .5\cdot4)=22.4$ per jump. A trajectory with $K$ jumps contributes at most $11.2 t^2 K$, and $K$ is Poisson with mean $\mu=.15(N-1)t$.

Replacing the constant Hamiltonian by the symmetric sequence $D/2,X,D/2$ adds at most

$$
s_3=t^3\left[
 \frac{4(N-1)(.8+2\cdot.5)^2}{24}
 +\frac{4[m\cdot.8\cdot 2^2+(m-1)\cdot.5\cdot4^2]}{12}
\right],\qquad m=(N-1)/2 .
$$

These are upper bounds for the two nested commutators obtained by summing only intersecting supports within each commuting layer. The first diagonal layer on $u$ gives a phase. A pure-projector Frobenius distance is bounded by $\sqrt 2$ times the vector distance. Joint concavity of the affinity $\operatorname{Tr}(\sqrt{\rho}\sqrt{\sigma})$ bounds the squared root distance of the mixtures by the mean squared pure-projector distance. Applying the triangle inequality in mean square gives the radius

$$
\delta_{\rm split}=\sqrt 2\left(s_3+11.2 t^2\sqrt{\mu+\mu^2}\right).
$$

These bath conjugations commute with both Hamiltonian layers. Mixing the same conjugations on both sides preserves the bound. The computational words for different edge flip subsets are orthogonal because the path is open. Each bath acts on the two outer spins of one triple, toggling the two adjacent edge bits. The split observer mixes their four probabilities by the prescribed probability before taking the positive square root. Three-site gates build the resulting MPO. Every measured A error is also checked against the original implementation to within $10^{-9}$. As elsewhere the numerical tolerance of $2\times10^{-6}$ is added separately. This is an analytic splitting bound with a numerical guard, without interval arithmetic.

## Validation and limits

[48 small-system checks](prefix_data/overlap.csv) compare the split directly with principal roots at every completed bath prefix at 5, 7 and 9 spins, including times .024737 and .04. [The longer-chain records](prefix_data/summary.csv) reuse the signed stress states by hash. Every B starts afresh on the solver's own A input. A-only budgets and solver stops remain those in the main crossing comparison. B probes have separate equal 60 s layer budgets. The [supplementary 240 s runs](more_b_data/summary.csv) at 17 sites were added after the .01 baseline probe ran out of time. They repeat from the same A checkpoints. Each overlapping endpoint must reproduce the earlier submitted root hash.

The observer is deliberately short-time. A verified prefix here establishes no result at $\ln 2$ or at $1.2$. The distinction between a missing numerical state and excessive reference uncertainty is important. A channel that has made internal Newton trials but accepted no new endpoint records only its unchanged input.

## Reproduction

Use the caches left by the fresh crossing commands. Paths default to `/private/tmp` and can be set with `--cache`. Run with `prefix_data` and `more_b_data` moved aside. Keep the A caches until B scoring has finished.

```sh
d=transition_tdvp.scaling_adaptive_siip
python3 -m "$d.prefix" overlap
for arm in baseline candidate
do
    for n in 17 33 65
    do
        python3 -m "$d.prefix" "$arm" --n "$n"
    done
    python3 -m "$d.more_b" "$arm"
done
python3 -m "$d.prefix" audit
python3 -m "$d.more_b" audit
```

## Reach and tolerance sensitivity

Both solvers stopped for resources at nearly the same A times. At 17 sites the new reference certifies the candidate through .024737 with a peak upper bound of .72125%. At 33 and 65 sites the verified A times are .004276 and .002470. Both solvers finished all B channels at .001 for all three lengths. At 17 sites and .01, both completed 3 of 8 channels in 60 s. With 240 s the candidate finished 5 and the baseline 4.

The 65-site layer at .001 reveals a cost of the inexact Newton rule. In the [frozen run](prefix_data/candidate_65/calls.csv) the maximum bond grew to 21, the layer took 59.34 s and the guarded error reached .03755%. The baseline needed 22.78 s. A [post-hoc control](cold_data/summary.csv) held the A inputs fixed and used `Policy(inexact=0.)` for all B corrections. This restored bond four at all three lengths at .001, with 23.59 s and .000757% at 65 sites. It still reached only 3 of 8 channels at .01 on 17 sites. The control suggests checking for rank inflation when selecting a Newton tolerance in future work. No control replaces a frozen result.

To reproduce the additional control with the same A caches and an empty `cold_data` directory, run the following after the primary prefix commands.

```sh
for n in 17 33 65
do
    python3 -m "$d.cold_prefix" --n "$n"
done
python3 -m "$d.cold_prefix"
```
