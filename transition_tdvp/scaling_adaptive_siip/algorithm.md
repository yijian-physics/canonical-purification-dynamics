# Numerical implementation and controls

The update acts on a signed, Hermitian physical MPO $Y$ of Frobenius norm one. Each physical index is a row/column pair. The full-rank action is never diagonalized by the solver. The benchmark adapters supply the physical generators, states and channels. All general choices are in [Policy and Runner](../compact_siip/scaling.py). This is the full-chain spatial Galerkin method on the reviewed branch. It uses no window extrapolation.

## Order of operations

For an orthonormal Hermitian two-site frame $B$, set $K v=B^*\{Y,Bv\}$ and $b=B^*\mathcal L(Y^2)$. Overlapping two-site variations are put in a left-complement gauge, with the last block unrestricted. For a predictor $V$, the residual to project is the **sum** $\mathcal L(Y^2)-\{Y,V\}$. The original one-site predictor sums physical insertions before checking the initial defect, then screens exterior leakage and local solve residuals. A failed trial is discarded. General generators and failed predictions use coupled corrections. Zero is the default Krylov predictor. A projected residual and the full physical residual need not agree.

One numerical controller handles these steps.

```text
Charge the supplied physical MPO or construct and score the short support opening.
For each A checkpoint
    Retain the one-site update while its checks pass.
    Otherwise evaluate coupled forces in every RK stage.
        Canonicalize the current signed state. Form its gauge-fixed frame.
        Choose bounded arms if the shape fits.
        Else test local algebra closure. Use its joint subspace if closed.
        Otherwise stream the source and use the general real MPO action.
        Project the physical source, solve the symmetric system and measure Kv-b.
        Remove radial motion for A, decode and round the velocity.
        Periodically reproject the rounded velocity against the complete frame.
    Reject excessive midpoint curvature and retry with a shorter step.
    Combine increments, retract and retry rank-limited compression separately.
    Normalize and record the accepted endpoint, its ranks and work.
For each B checkpoint
    Copy the solver's A root and apply the physical channels in order.
    Test the inherited jump span, then the site kernel.
    Otherwise correct a finite-channel trial by projected Newton steps.
    Rebuild the frame, cache and projected mismatch after each correction.
    Score each accepted exposure, including any deterministic conjugation.
```

The one-site and jump-orbit tests, RK stages, hard cap 80, velocity cap 160, soft cap growth, step and rank retry rules and opening parameters are inherited from [the reviewed method](../adaptive_spatial_siip/METHODS.md). The only channel rule using a finite increment is for an involutory conjugation, verified on supplied matrices. With $P$ the actual exposure map on densities, the Newton right side is $B^*[P(Y_0^2)-Z^2]$, and $K$ is built at the current trial $Z$. Neither the intermediate trial nor a rejected RK stage is a physical endpoint.

## Selective dimensions

In the full frame a block $D_j$ already has a left complement, except for the last block. Its right projection $D_j R_j^* R_j$ with right-isometry rows $R_j$ belongs to the retained tangent. Subtract this component and project the last block off its left Schmidt span as well to isolate genuinely new bond motion. [The diagnostics](diagnosis/probes.csv) measure these components for the actual rounded velocity, using a separate contraction, then compare with untruncated common-basis QR for all terms of the physical defect.

Two kinds of selection were tested in [subspace.py](../compact_siip/subspace.py).

* **Invariant local algebra, retained.** Look for a common traceless axis of the current local Pauli coefficients. Prefer a well-resolved traceless generator output on the identity when available. For each site let $Q$ contain the vectorized projectors $(I\pm\hat n\cdot\sigma)/2$ in orthonormal Pauli coordinates. Test every root core for projection loss below $10^{-9}$ relative, every transformed generator rail for leakage and imaginary parts below $3\times10^{-12}$ relative to its core, and the compressed left frame for isometry. A failing test routes the force to the unrestricted real action. Generator virtual rails in the reduced space are orthogonalized and trimmed at a relative $5\times10^{-15}$ per cut. The supported qubit algebra is closed under multiplication. Its tensor product is invariant under the anticommutator, and its orthogonal complement decouples by self-adjointness. The projected source has no component in that complement in exact closure. Dropping those zero-driven modes gives the same zero-start Krylov solution up to numerical precision.

  Construct the two-site left complement after reducing each physical leg to two coordinates. Include all retained and new supported directions together. Multiply the two root factors separately, and compress the *action*, including its insertion train and both projection sweeps, before solving. Lift the velocity to ordinary Pauli coordinates for physical retraction. The reduced right cache switches from open to closed tiles when the estimated live size exceeds the working threshold. The 96 MB limit here applies to a leading intermediate. The total cache plus temporary arrays can be larger. [Tests](scaling_test.py) include arbitrary independent complex local rotations and deliberately inconsistent generator rails. All force decisions are recomputed. No classical state adapter, recorded charge, model tag or assumed orientation is used.
* **Singular vectors of the projected residual, ablation only.** Keep the full one-site tangent and append the right singular directions of the zero-predictor defect outside each right Schmidt span, removing overlap by QR. Always keep the unrestricted last block. Solve the congruence $S^*KS$ with $S$ an isometry, check the unshifted residual in the full frame and cold-restart in that frame on a miss. Inspect the full system every eighth force. This prototype reduces vector length only when it saves at least 10%. It still constructs a full action, so it does not earn a contraction saving. On five sites at .01, 432 of 624 coordinates gave a projected relative post-rounding defect $1.15\times10^{-5}$ and a full physical defect $7.01\times10^{-5}$. At .2 and later the selected space filled out. Retaining the cheap, algebraic closure test avoids repeated data-dependent additions and removals of near-null directions. TT-SVD continues to remove unneeded bond directions by its ordinary tail budget. No separate hysteresis claim is made.

## Matrix actions, solves and sums

* [General source](stream.md) uses virtual slabs and closed checkpoints. The Krylov action continues to use `RealAction` on general long chains. Its expanded right cache is still expensive. The action guard forecasts the leading temporary and right cache from the actual frame. If the predicted single intermediate exceeds 96 MB or the cache and temporaries plus existing peak threaten 2 GiB, it stops before allocation. A logged rejected demand can therefore exceed the allocation budget. [Allocation profiles](stream_profile.md) separate this from measured peaks. A small history is retained in memory, with endpoint digests or compact traces on disk. Even the largest sampled A history did not motivate lossy trajectory truncation.
* For bounded arms of at most four sites each, keep three fixed slices of the pivot and derive the fourth by adjunction. Sum the contracted index before projecting. Rebuild every cache at every force, including Newton trials. No full chain matrix is assembled. The fixed-slice storage trades memory for fewer repeated products. Scratch arrays, operator storage and state histories are reported separately. Each full action is still at the original asymptotic cost.
* Use unshifted real MINRES with at most 48 iterations. Symmetry holds even for an indefinite signed root. The A target is $2\times10^{-5}$. During Newton, use $\max(2\times10^{-5},\min(.002,5\times10^{-7}/\|b\|))$ with a denominator floor $10^{-15}$. This limits over-solving small finite mismatches. Record both misses against the old target and misses against the actual requested target. A tolerance miss is never a physical accuracy certificate. [The stored Newton trials](diagnosis/newton.csv) repeat identical missed seven-site equations at 144 iterations. Six of 11 misses persist. All 11 are third or later corrections. Their small source norms amplify relative residuals. On the .01 first bath, for instance, a $4.32\times10^{-10}$ absolute residual is .239% relative. The long solution can also change appreciably in weakly driven directions. No system shift or positive-definiteness assumption is used.
* **Transport trial.** Project the last rounded physical velocity into the current gauge, apply the current $K$ to suppress null directions, then line-minimize the original residual in that direction. Reject a near-zero image, a guess more than twice the old norm or a residual above .55 of the cold residual. On a miss restart cold. The candidate defaults to a cold solve. [Frozen controls](diagnose.py) also test symmetric Jacobi congruence, with its diagonal floored at 1% of the maximum, and fixed 12 iterations. Over five projected systems the cold, Jacobi and 12-step controls used 64, 121 and 53 iterations with 0, 0 and 3 original-equation misses. Tests compare the congruence against a direct projected solve, including a singular indefinite example.
* For the final RK sum, combine scaled increments two at a time, round the partial train at up to three times the root cap and accumulate weighted discarded norms. The trial limit is $0.05$ of the ordinary $2.5\times10^{-5}$ root tolerance. On excess discard, revert to the original direct sum and count the work. The final normalized retraction and rank retry are unchanged. The extra SVDs sometimes cost time. The main benefit is eliminating large transient bonds.

The [paired records](trials_data/pairs.csv), [component trials](trials_data/summary.csv) and [source benchmarks](stream_data) measure distinct workloads. Numerical tolerances are controller choices tested empirically, with no claim of a global integration error theorem.
