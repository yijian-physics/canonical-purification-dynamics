# Independent bank and signed checks at 11–33 sites

[State manifests](states.csv) · [Physical loss](loss.csv) · [Dense records](data/) · [TT bounds](bounds/) · [Signed witnesses](sectors/) · [Estimates](predictions/)

Spin evolution, construction of the common inputs, their file I/O, measurement of physical CMI and reference checks are all **outside the solver clock**. The bank stores normalized physical MPOs in chain order, with paired local coordinates (00,01,10,11), the first index being the physical row. The reported hash covers each tensor shape, dtype and bytes in sequence. Bath $k$ acts on sites $2k,2k+2$ counting from zero with flip probability $1-e^{-t}$. The tag `done` counts completed maps. Only `done=0` can initialize a layer. Isolated second maps receive `done=1`. No reduced representation, symmetry label, target, loss measurement or reference rank enters an update.

| Sites at $t_c$ | $V$ | Second-map $L_4$ | $L_6$ | $L_8$ | Largest root radius across available prefixes |
|---:|---:|---:|---:|---:|---:|
| 11 | .5 | .265115 | .141617 | .000314 | .00001254 |
| 11 | 1.4 | .249973 | .150238 | .003835 | .00000893 |
| 13 | .5 | .265107 | .141525 | .000313 | .00001802 |
| 13 | 1.4 | .249701 | .149212 | .003553 | .00014528 |
| 15 | .5 | .265107 | .141524 | .000312 | .00003026 |
| 17 | .5 | ≥.265020 | ≥.141436 | ≥.000222 | .00132215 |
| 25 | .5 | ≥.252091 | ≥.127832 | unresolved | convergence only |
| 33 | .5 | ≥.252086 | ≥.127828 | unresolved | convergence only |

Distances and radii are fractions. Every grade adds the numerical guard .000002 separately. Physical estimates use double precision with explicit truncation and stability allowances, without interval rounding. Large loss persists to width six in all these examples. Through 15 sites the direct values resolve a substantial drop at width eight. One-sided bounds cannot establish that drop at larger sizes.

## Physical references

The independent [cell observer](../../rank_controlled_siip/reference/README.md) maps $2m$ edge bits to $N=2m+1$ physical spins by adjacent XOR. The physical vacuum lies in its image. Paired edges have a three-dimensional exchange-even space and a one-dimensional odd space. The physical generator and all ordered bath maps preserve block diagonality. Retaining both blocks gives ten orthonormal operator coordinates per cell. All norms compare to the **entire submitted physical MPO**, including any leakage. The full spatial solver sees only physical site pairs.

Through 15 spins [core.py](core.py) evolves the ten-component tensor with the coupled generator. With $M=m\|\mathcal L_{\rm cell}\|_2+2|V|(m-1)$, a Taylor step of size $h$ and degree $k$ has remainder bounded by $d=(Mh)^{k+1}/(k+1)!$ since the semigroup contracts the Frobenius norm. The error for $s$ steps is at most $sd\exp((s-1)d)$. Denote this bound by $e$. Bath maps are contractive. Diagonalize the Hermitian part within every block and clip negatives of total mass $b$. The trace and root inequalities give a signed reference error of at most $\sqrt{2^m e+b}$ before export. The observer adds the full compact reconstruction error and the actual normalized physical TT export error measured by QR distance. At 15 sites a fixed-seed subspace sketch proposes two three-cell bases. The reconstruction check uses **all** ten million coefficients, so the radius is independent of any empirical sketch guarantee. For complementary partial exposures above the crossing, conjugating the full endpoint by the same XX recovers the intermediate root. The two formulas agree to floating precision.

At 17 sites the extrapolator in [guess.py](guess.py) proposes a candidate from six-cell principal roots. A five-cell variant provides only a convergence comparison. The candidate is normalized, compressed and exported. This method also supplies the exploratory 25- and 33-site estimates. For the latter sizes there is no physical signed grade. At 17 sites, [tail.py](tail.py) instead supplies an independent certified density. Let $T_j=(h/j)\mathcal L T_{j-1}+\Delta_j$, with $T_0$ the incoming computed density and $\ell_j$ the rounding loss in the running sum. Substituting $\sum_j(u/h)^j T_j$ into the differential equation and integrating its residual with the contractive propagator bounds one step by

$$
\sum_{j=1}^k(\|\Delta_j\|_F+\ell_j)+\frac{hM\|T_k\|_F}{k+1}.
$$

Every rounding uses right QR followed by left SVD, charging the root-sum-square of all discarded tails. Add step errors and $2\times10^{-12}$ before multiplying by $2^m$ for trace norm. The refined calculation at 17 sites gives $\epsilon=1.61313\times10^{-6}$.

[Direct sector checks](certificate.py) independently evaluate the candidate against each corresponding physical principal root. At half-mix the three-dimensional even block splits further into dimensions two and one. At the spin-only endpoint, the largest all-even block of dimension 6561 splits by cell reversal into dimensions 3321 and 3240. The vacuum and generator are reflection invariant. Pinching in each prescribed decomposition leaves the exact density invariant and contracts trace norm. No candidate components are silently projected away. For normalized compact candidate $Z$, restrictions $Z_i$, pinched numerical blocks $D_i$, clipped negative mass $b$ and physical export displacement $c$, use

$$
c+\sqrt{\epsilon+b}+
\sqrt{\sum_i\|Z_i-\sqrt{(D_i)_+}\|_F^2
+\max(0,1-\sum_i\|Z_i\|_F^2)+10^{-12}} .
$$

The missing norm charges every off-block component. Projection of the reference alone cannot hide a sign change. All 19,172 sector rows are archived. The strongest check uses the independent density and every sector. It supersedes the initial convergence-only labels on the same 17-site tensor hashes.

## Loss and costs

A local trace-preserving map leaves both marginals outside the affected sites unchanged. Therefore $L_W=G_N-G_W$ for entropy gain $G$. Through 15 sites use block spectra and the local physical marginal. Clip and normalize the latter, charging its trace correction plus the measured density export error. The entropy continuity allowance is $T\log(d-1)+H_2(T)$ with trace distance $T$ capped at $1-1/d$. The code includes numerical trace allowances. For larger sizes, $G_R-G_W$ on nested windows lower-bounds the actual loss by data processing.

The 33-site bound transfers the first eight physical sites from the independently evolved 25-site chain. The first four cells suffice, since tracing all subsequent physical sites imposes equality of bra and ket at the right boundary edge and traces the remaining edges. Let $D_r$ be the trace norm of the difference between the first $r$ cell marginals. Initially it vanishes. For $r<12$ variation of constants on the first $r$ cells gives $D_r(t)\le 2|V|\int_0^t D_{r+1}(u)\,du$. Only a single intercell commutator crosses the cut. At $r=12$ the longer chain alone has the boundary term, giving $D_{12}(t)\le 2|V|t$. Hence $D_4(t)\le(2|V|t)^9/9!$. Bath contractions and physical reduction preserve this allowance. [audit.py](audit.py) adds its entropy continuity cost before comparing the four- and six-site gains to width eight.

All bank workers use a 2 GiB limit. At 17 sites the refined density took 114.16 s. The first two post-map witnesses took 252.30 and 100.83 s, making 467.29 s together with the density. All nine witnesses cost 1,021.32 s in aggregate and peaked at 913.72 MiB per worker. The separate original candidate and alternate generation took 90.90 s. These are shared offline costs. Each independent witness was below 600 s. A full from-scratch bank does exceed 600 s. The [15-site upper neighbor](data/n15v0.5k7.json) hit a conservative combined offline timer after six maps, then resumed from the same files. Its 758.31 s aggregate includes 180.84 s propagation and serialization, a [521.855 s first export](paused.txt) and a final resumed job. CPU time for the interrupted export was unavailable. Each independent solver job separately records loading time and checks signed distances under its own 600 s grading limit.

An initial 13-site export exceeded the embedding rank limit. The retained implementation measures the discrepancy after capping the compact center. Initial 17-site observer re-exports at prefixes zero and three gave different tensor bytes. The scorer therefore checks the frozen hashes directly and charges signed distance from the compact witness to that frozen copy. [Fresh export diagnostics](repeat.csv) show SVD gauge changes and small physical differences up to $4.30\times10^{-6}$. Identical copies are mandatory within comparisons. A regenerated campaign must use its own hashes and radii.

## Replay

From the repository root with the [study environment](../environment.json), check the archival evidence with

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
D=transition_tdvp/study_b_prepared_siip/large
d=transition_tdvp.study_b_prepared_siip.large
python3 -m "$d.audit"
python3 -m pytest -q -p no:cacheprovider "$D"
```

Generate new input and reference files in a disposable export. Allow several GB for temporary tensors and use the same `PREPARED_LARGE` for subsequent solver jobs. Retain the fresh metadata with that bank. Complete records allow resumption. To repeat only the primary 17-site case run its `tail`, `guess` and `certificate` commands. The final inventory audit requires the full set.

```sh
set -eu
tmp=$(mktemp -d)
mkdir "$tmp/work" "$tmp/old"
git archive HEAD | tar -x -C "$tmp/work"
cd "$tmp/work"
export PREPARED_LARGE="$tmp/matrices"
mv "$D/data" "$D/bounds" "$D/predictions" "$D/sectors" "$tmp/old/"
for v in .5 1.4
do
    python3 -Bu -m "$d.build" 11 "$v" 6 5 7 4 8 3 9 0 1 2 10 11
    python3 -Bu -m "$d.build" 13 "$v" 6 5 7
done
python3 -Bu -m "$d.build" 15 .5 6 5 7
python3 -Bu -m "$d.tail" 17 .5 5e-10 80 8
python3 -Bu -m "$d.tail" 25 .5 4e-11 96 10
python3 -Bu -m "$d.tail" 17 .5 1e-11 152 10
python3 -Bu -m "$d.guess" 2 17 25 33
python3 -Bu -m "$d.guess" 8 17
python3 -Bu -m "$d.certificate" 2 1 3 4 5 6 7 8 0
python3 -m "$d.audit" --write --inputs
python3 -m "$d.audit"
```

To compare a second separately exported bank with the current local one, run `python3 -m "$d.repeat" /path/to/second/bank`. The archived tensors themselves are scratch files. The frozen parameters, ordered profiles, hashes, physical preparation errors, per-prefix signed witnesses, rejected export timing and first-attempt results remain in this directory.
