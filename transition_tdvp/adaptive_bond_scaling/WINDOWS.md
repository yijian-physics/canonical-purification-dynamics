# Driven support from exact incoming roots

## Findings

Each entry is the **largest minimum contiguous width** in a sweep at a strict 1% single-map threshold. Kicks evolve the reference and do not count as bath maps. The initial pulse is on the left edge.

| $N$ | $V$ | $p$ | Sweep 1 | 2 | 3 | 4 | 5 | Largest through sweep 5 at edge / bulk |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 0 | 0.5 | 5 | 5 | 7 | 7 | 9 | 7 / 9 |
| 9 | 0.5 | 0.5 | 6 | 6 | 8 | 8 | 9 | 8 / 9 |
| 11 | 0 | 0.5 | 7 | 5 | 7 | 7 | 11 | 7 / 11 |
| 11 | 0.5 | 0.5 | 8 | 6 | 8 | 9 | 11 | 8 / 11 |
| 9, 11 | both | $2\times10^{-6}$ | 3 | 3 | 3 | 3 | 3 | 3 / 3 |

* The third bath at $N=11$, $j=4$ has best width-six errors **7.09271%** and **9.43882%** for strong baths at $V=0,0.5$. Both minimizers start at 4. Full support becomes necessary in sweep five. At $j=4$, the best width $N-1$ errors are **7.2094%** and **2.3493%** at $N=9$ (event 23), **4.1460%** and **1.5534%** at $N=11$ (event 27). The $p=0.4$ controls at $N=9$ also require width nine in sweep five.
* These peaks are transient. At $V=0,p=0.5$, three sites suffice in sweeps 6–20 at $N=9$. At $N=11$ sweep six requires eight sites and sweeps 7–20 need three. At $V=0.5$ the nine-site widths after sweep five range from three to five. At eleven sites sweep six requires eight, followed by widths three to five.
* Both $N=9$ uniform weak runs need only three sites per map even at **0.1%**. The worst optimal three-site errors are 0.07345% and 0.05075%. Equal allocation of 1% across 300 maps gives $3.33\times10^{-5}$ per map and raises both worst widths to seven. For the merged endpoint the widths at 1%, 0.3%, 0.1% and equal allocation are **3, 4, 6, 7** for both couplings. Splitting each bath sixteen ways changes these to **3, 3, 3, 7**. The equal allowances change from $5\times10^{-4}$ to $3.125\times10^{-5}$. The original weak runs at $N=9$ require at most four through 20 sweeps under equal allocation.
* A width is a statement about exact input. Let $d$ be the oracle floor, $e$ the actual pre-map error and $\delta$ any subsequent displacement by nonunitary compression or normalization. Triangle inequalities give $e_{\rm post}\ge d-e-\delta$ up to reference uncertainty. In particular, a floor between 1% and 2% need not force a trajectory to fail. Equal allocation to baths is only a diagnostic. Kicks and approximation of the optimal unitary also consume error.

## Exact extension of the support argument at $V=0$, $p=0.5$

For the first **five** sweeps with anchors $0,2,4,6$, the worst single-map 1% minimum is **eleven sites for every odd $N\ge11$**, conditional on the numerical comparisons below. This conclusion uses the structure of the offline observer. Neither solver receives any of it.

1. **First sweep.** In the [undriven dimer calculation](DIMER.md) a window depends only on the update's location within it and which chain ends it touches. For widths at most ten at most seven sites can be added to the three-site span. The margins $j,N-3-j$ are even and clipping both at eight leaves all such windows and edge flags unchanged. For $N\ge11$ there are 15 clipped pairs with sum at least eight. Directly testing all 15 gives a worst width-ten minimum of 0.95975%. For margins $(8,8)$ the best width-nine error is 1.55351%. This pair occurs from $N=19$ onward, establishing the first-sweep ten-site plateau.
2. **Isolation in dual coordinates.** Write an even physical word as adjacent XORs of dual edge bits with zero boundary bits. A bath flips the two bits of its dimer. The $YZY$ generator is $-X_jX_{j+2}Z_jZ_{j+1}Z_{j+2}$, so its diagonal sign reads only the two dual bits immediately outside this dimer, by cancellation. None of the four pulses reaches beyond the first five dimers. The dual density, hence its principal root, factors between those five and the rest throughout. Further baths on the untouched dimers after the first sweep leave them invariant by idempotence. See [the larger reference](LARGE.md).
3. **An eleven-site upper bound for later maps.** Before appending extra dimers let $x$ be the eleven-site doubled vector and $z$ the appended normalized vector. Write $x$ as amplitudes on the first ten symbols $s$ with symbol 10 fixed to their XOR $q(s)$, separately for the ket and bra. If $z$ begins with symbol $b$, the join replaces site 10 by $q(s)\oplus b$ and appends the rest of $z$. For an update inside the first block $z$ is the same before and after. A permutation within $[0,10]$ subtracts $q(s)$ and leaves $s$ decoupled from $z$. An unrestricted unitary on $s$ maps the pre-map vector to the post-map vector. Invert the permutation. Thus width eleven suffices.
4. **An eleven-site lower bound.** Choose $j=4$ in sweep five, event $4(m+1)+3$. If a window ends before site 10, appending $z$ is an isometry entirely on the exterior and leaves the floor unchanged. If it includes site 10, enlarge it through the right end. This can only lower the floor. On the enlarged suffix the join is an interior isometry, so the new floor equals the eleven-site floor on $[\mathrm{left},10]$. In either case a window of at most ten sites has floor at least **4.1460%** to displayed precision, the eleven-site width-ten optimum at this map. Monotonicity follows by embedding any smaller gate with identities. This proves the claimed maximum.

A numerical check joins a fifth dimer to four through the first four sweeps at both primary probabilities. Across 224 exterior and 128 interior isometry comparisons the largest discrepancy is below $8\times10^{-9}$. The tests also check 256 partial-suffix inequalities and 64 decoupled prefixes. This argument assumes the specified edge schedule, coupling and number of pulses. Deeper sweeps or a shifted drive can couple additional dimers.

## Exhaustive calculation and uncertainty

[windows.py](windows.py) uses full physical principal roots from [reference.py](reference.py), normalized before unfolding. The roots have even total ket and bra parity. Grouping row and column indices by their two parity bits gives four independent rectangular blocks because window and exterior parities must match. The **unrestricted** optimum has overlap $\|BA^\dagger\|_*$, the sum over these blocks. No constraint on a solver's unitary is introduced.

For tall blocks use economy QR and replace each factor by its $R$. Isometries preserve the nonzero singular values. For wide blocks use the original factors. With $BA^\dagger=U\Sigma V^\dagger$ in these coordinates, sum $\|UV^\dagger A-B\|_F^2$ over blocks and take its square root. This avoids cancellation near zero. The largest polar matrix here is $256\times256$. Full-chain support has zero floor by normalization. For the deeper eleven-site sweeps, Hermiticity identifies two conjugate blocks up to permutations. Where the measured identity residual is below $10^{-12}$, zero is reported to that precision, the identity bound is stored explicitly and every covering interval is included.

The optimum is 1-Lipschitz in each input. We propagate the observer's empirical $2\times10^{-7}$ allowance twice and add $10^{-7}$ for numerical evaluation. Numerically singular polar factors can perturb very small residuals. The tests check all nested positions within that numerical allowance, the squared-distance identity within $10^{-10}$, dense complex SVD on small examples, all overlapping first-sweep dimer positions and the earlier six-site archive. The largest increase upon enlarging a window is $2.50\times10^{-8}$ and the largest squared-distance discrepancy is $1.26\times10^{-12}$. The six-site comparison differs by less than $10^{-12}$. These are empirical allowances.

The archive covers 1,930 bath events in 18 trajectories, with 22,730 covering intervals. In 133 events the measured identity bound was below $5\times10^{-15}$. Of 8,390 map/threshold pairs, 35 have unresolved minimum width after propagating uncertainty. All 35 come from the more demanding equal allocations and retain both width bounds. All three fixed thresholds have resolved widths. Multiple positions at one width can be indistinguishable.

The primary coverage is $D=20$ for $N=9$, $D=20$ for strong $N=11$ and $D=5$ for weak $N=11$. The nine-site controls cover five sweeps each, the uniform run 75, and the merged and split runs five each at both couplings. The first five sweeps of the deep eleven-site scans were reused after matching every pre/post root hash to the regenerated references.

## Data and reproduction

* [windows.csv.gz](data/windows.csv.gz) records all contiguous windows and hashes of pre/post reference files. `best=1` marks a nominal minimizer at each width. `identity_bound` flags an identity shortcut. Its overlap and squared gap are recorded at the zero-distance limit.
* [windows_min.csv.gz](data/windows_min.csv.gz) records per-map minima. `w_lo` is the first width possibly below the threshold and `w_hi` the first securely below. `width` and `left` give the nominal optimum. `candidates` lists starts consistent with its uncertainty at this width. `budgetD` uses $0.01/M$ through sweep $D$, counting all substeps.
* [windows_layer.csv.gz](data/windows_layer.csv.gz) gives per-layer maxima, including the two end pairs (`edge`) and all other pairs (`bulk`) separately. `event` includes kicks, `k` counts baths. Layers and events start at one, sites at zero.

With the study environment, thread settings and `DRIVE_WORK` containing regenerated roots, run the following from the repository root. The test command alone verifies the archive without scratch data.

```sh
python3 -m transition_tdvp.adaptive_bond_scaling.windows
python3 -m unittest transition_tdvp.adaptive_bond_scaling.windows_test
```
