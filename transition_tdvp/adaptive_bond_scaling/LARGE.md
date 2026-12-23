# A driven reference from coupled dimers at $V=0$

The independent observer [large.py](large.py) reaches all requested chain lengths through five sweeps **for the edge pulse train**. The strongest map on sweep five requires **11 sites** even at 1% single-map accuracy. At weak probability every updated triple suffices at each fixed single-map tolerance. Dividing the global budget by the bath count raises the required width in both length and depth comparisons. These are exact-input probes. Solver accuracy is graded separately along the whole trajectory.

## Reference construction

Write the even physical spin words as $s_k=b_{k-1}\oplus b_k$ with $b_{-1}=b_{N-1}=0$. This is an isometry on kets, with the corresponding independent action on bras. At $t=\log 2$ the initial density factors over pairs $(b_{2i},b_{2i+1})$, using [the repository's dimer generator](../dynamical_markov/reference.py). The spin flip $X_{2i}X_{2i+2}$ flips those two bits. The pulse generator obeys

$$Y_a Z_{a+1}Y_{a+2}=-X_aX_{a+2}Z_a Z_{a+1}Z_{a+2},\qquad
Z_a Z_{a+1} Z_{a+2}=(-1)^{b_{a-1}+b_{a+2}}.$$

Thus a bath acts within a single pair. A pulse can couple the pair to its left and right neighbors. We merge every affected group, apply the full conjugation in that group and keep the resulting correlations. For anchors $0,2,4,6$ the merged region contains at most five dimers. The others remain independent in these coordinates. A bulk shift or longer drive can create a sixth coupled dimer, where this observer raises `BlockLimit`. A five-dimer density already has dimension $1024\times1024$. The resource limit applies only to the observer. In particular, larger drives can still be timed and a bounded or ungraded prefix can be reported separately.

The observer evolves dense block densities independently of either solver. Diagonalization after each event gives entropy and the principal positive square root, with trace, negative mass, Hermiticity and square residual checks. For physical export, TT-SVD separates the four possible row/column values of each open edge. Each sector gets one quarter of the squared cut tolerance, $10^{-8}$ in root norm or $3\times10^{-14}$ for the density before squaring. We sum squared tails across cuts and check total root tail below $5\times10^{-8}$ per block. The singleton dimer embedding is exact. No truncated tensor becomes the next density input. The common physical spin at each join is the XOR of the two block boundary bits.

We grade a candidate by physical Hilbert–Schmidt contraction against the exported root $Z$, retaining its whole squared norm and the **real signed** overlap. For $1+\|Y\|_F^2-2\operatorname{Re}\langle Y,Z\rangle\le10^{-9}$ the observer computes the norm of the difference by QR to avoid cancellation. The solver receives neither the dual representation nor any diagnostics.

For the omitted trajectory, start each dimer with its principal root, omit the baths and apply all pulse conjugations. Compute the dense root differences $d_i$ group by group, giving $d^2=2[1-\prod_i(1-d_i^2/2)]$ globally. The product is evaluated with `log1p` and `expm1`. A kick preserves this distance.

For bath losses only the global and local window entropy gains survive, since tracing out the flipped pair leaves both $B$ and $BC$ invariant. For kicks, the partition stays at the archived central pair $j=\lfloor N/2\rfloor-1$. We include the signed changes in $S(W)-S(B)$ and $S(BC)$. The whole entropy is conserved. If the kick misses $A$, then $S(BC)$ is constant. Otherwise trace the pair inside its merged group. If a traced bit is shared with an adjacent group, include that group too, up to six dimers for this marginal. At each remaining exterior join, the outside spin words determine their boundary bit by parity. A reversible XOR controlled entirely within $BC$ removes this join. Consequently the exterior contributes only an additive entropy that cancels.

## Driven support

[Strong scans](data/large_support.csv.gz) cover all 128,348 windows containing an updated pair in layers 2–5 for $N=11,13,15,19,23,31,47,63$. For 2,216 windows we compute the Procrustes optimum by orthogonal factorization. Use common left and right exterior bases for the two roots by joint QR. Independent QR sweeps over the window preserve the singular values of $B_W A_W^\dagger$. Pad the shorter factor with zeros and evaluate the polar residual directly. On the remaining windows the whole pre/post norm is below $2.5\times10^{-15}$, so the identity itself gives the upper bound. Their nominal floor is zero with `method=identity_bound` and an explicit `identity_distance`. The [minimum widths](data/large_support_min.csv) have layer maxima **5, 7, 7, 11** across these sizes at all four tested criteria. At $j=4$ in sweep five, the best ten-site error is 4.14604%. See [the independent argument](WINDOWS.md) and [the first sweep](DIMER.md).

[Weak scans](data/large_weak.csv) examine all placements up to the width securing the strictest target. The larger sizes use the independent physical 11-site reference for the first five dimers. Exterior dimers are appended with their actual exposure count. A window ending before site 10 has the same optimum as on 11 sites by exterior isometry. When the window ends at site 10 the exterior determines its first edge symbol $s$, with weight $p_s$ given by the exterior dimer root's row/column squared marginal. In each doubled parity sector $q$, concatenate the old factors at $q\oplus s$, weighted by $\sqrt{p_s}$. When the window includes site 11 as well, contract the next dimer explicitly. For doubled edge symbols $(s,t)$ this transforms the final old window symbol $z$ to $(z\oplus s,s\oplus t)$ with the dimer root amplitude. The exterior fixes $t$. A further special case arises at width eight starting at site four. Allowing that window to include the entire remaining exterior gives the lower bound from the 11-site suffix, since all appended bits can then be undone within the window. The rows marked `lower_bound` use this relaxed floor with an upper bound of 2. Their lower bounds exceed the best upper bound at the same width. Beyond the active dimers each updated triple can be contracted against the two exterior edge distributions directly.

Worst required [weak widths](data/large_weak_min.csv) on layers 2–5 are as follows.

| $N$ | 1%, 0.3%, 0.1% | $0.01/M$ |
|---:|---:|---:|
| 13, 15 | 3 | 5 |
| 19, 23 | 3 | 6 |
| 31, 47, 63 | 3 | 8 |

At $N=63$ the conservative individual widths for $(\ell,j)=(4,4),(5,6)$ remain between 3 and 4. These ambiguities do not change the worst-case width. Both minimum files record `w_lo` and `w_hi`, the first possible and first secure widths. `left` is the nominal minimizer at the secure width. `candidates` allows for uncertainty in the position. The division by $M$ tests a conservative tolerance allocation. It gives no guarantee about the implementable gate, rank truncation or trajectory accuracy.

## Checks and reproduction

The exact block structure and the floating-point measurements have different guarantees. We use empirical allowances $2\times10^{-7}$ for one root, $4\times10^{-7}$ for the omitted distance, $10^{-9}$ nats for loss and $5\times10^{-7}$ for a single-map floor including both roots. Cross-checks against [the physical observer](data/large_checks.json) cover both probabilities at 9 and 11 spins through every event in five sweeps. The maximum physical root difference was $1.64\times10^{-8}$, the omitted difference below $2.0\times10^{-13}$ and the CMI change discrepancy below $2.8\times10^{-14}$ nats. The [strong 11-spin comparison](data/large_support_checks.json) checks 340 positions, maximum difference $2.50\times10^{-8}$. Four [direct 13-spin checks](data/large_weak_checks.json) unfolded a product of the driven active density root and one exterior dimer in physical coordinates. They differ from the weak transfer by at most $1.21\times10^{-13}$.

From the repository root with the study's single-thread environment, regenerated 9- and 11-site reference matrices in `DRIVE_WORK` and the small-window table available, run

```sh
d=transition_tdvp.adaptive_bond_scaling
python3 -Bm "$d.large_checks"
python3 -Bm "$d.large_support"
python3 -Bm "$d.large_weak"
python3 -Bm "$d.large_weak_checks"
python3 -Bm unittest "$d.large_test"
```

The final command uses the archived data and small live checks alone. For an individual observer call use

```python
from transition_tdvp.adaptive_bond_scaling.large import Observer, gate
r = Observer(13)
for j in range(0, 11, 2):
    info = r.bath(j, 2e-6)
kick = r.kick(0, gate(0))
physical_root = r.root
```
