# Endpoint S-II-P on supplied physical root MPOs

**Input preparation is excluded.** The production exposure in the parent branch remains unchanged. Import [solver.expose](solver.py) explicitly. Its inputs are an open physical root MPO in site order, a dictionary of local qubit unitaries whose conjugations square to the identity, positive exposure, an optional Policy and a remaining time budget. Each core has axes (left bond, row × 2 + column, right bond). The production comparison here uses `orbit=False`, even if the input admits a shortcut.

## One finite update

Write $U$ for the tensor product on the specified support, $F(A)=UAU^\dagger$, $h=-\operatorname{expm1}(-2u)/2$ and $M_h(A)=(1-h)A+hF(A)$. Solve the endpoint equation $Z^2=M_h(Y^2)$ on the principal branch. A two-site Hermitian spatial tangent with orthonormal coordinate map $B_Z$ gives the correction equation

$$
B_Z^\dagger\{Z,B_Z v\}=B_Z^\dagger[M_h(X^2)-Z^2].
$$

Here $X$ is the solver's own normalized, compressed copy of $Y$. Its displacement is measured and charged. It has no role in defining the physical target used by the observer. Both density products on the right are contracted directly into tangent coordinates. The two-site tangent admits new directions at every cut. No parity data, exact symmetry or physical generator is passed to the solver. No full-chain density, Jacobian or explicit tangent matrix is assembled.

The positive starting combination $X+c\sqrt h F(X)$ is normalized and rounded. For orthogonal supports the coefficient ratio would be $\sqrt{h/(1-h)}$. We use $c=1/\sqrt{1-h}$ below .04 and the empirical interpolation $.51+1.80h$ otherwise. This seeds the opening directions before the projected Sylvester solve. For overlapping supports it is a trial, with no claim of exactness. Real Pauli coordinates enforce Hermiticity in the frame, retractions and normalization. The algorithm has no general positivity guarantee after truncation. An independent **signed** score checks the chosen branch. Even $-Z$ has the same density as $Z$.

The inherited [ranked kernel](../compact_siip/ranked.py) uses fixed exterior tiles when both arms fit four sites, optionally exploiting a saturated pivot. Otherwise it streams the projected source and uses cached sweep environments. The matrix-free [MINRES iteration](../general_offcritical/solver.py) works in real coordinates. Every changed root gets a fresh frame, action and cache. Only the channel rails and original source root remain fixed across corrections. The sweep cache budget is 640 MiB and the streamed workspace setting is 8 million elements. Both methods in this study charge the same physical basis conventions.

## Frozen controller

1. Use a QR/SVD sweep with a relative tail budget .0019 times the requested scale and cap 76. Allocate the squared tolerance over cuts. The rank ladder in [rank_tail](../compact_siip/rank_tail.py) permits a factor of 2.25 in squared tail weight. The cap can bind. The recorded shift uses the actual sum of discarded weights after normalization.
2. For compressed rank at most 59 and scale at least .9, try correction cap 44. If the incoming displacement exceeds .0045 times scale, repeat compression from the original at the high cap with .7 times the tolerance. Default high caps are 128 on tiles and 96 on the larger sweep path.
3. Use relative linear tolerance .005 times scale and 17 iterations for the first correction. Further solves have tolerance at most .008 and 15 iterations. Round the tangent at twice the cap, then compress the increment before addition with relative tolerance $\min(.075,.21\tau/\|\delta Z\|)$ for root tolerance $\tau=.0007$ times scale. Measure the discarded contribution. Add to the current root and retract. The sweep path can repeat a retraction for an excessive tail.
4. Compare the physical density reduced to the channel span with the locally mixed density of $X$. Use the first site if the span exceeds three sites. This contracts the current root directly and is independent of the Krylov equations. Stop after one correction only if its norm is below $.065\sqrt{\mathrm{scale}}$, the relative local defect is below .0027 times scale and the largest relative linear residual is below .021. Otherwise take a second correction.
5. With room to expand, compression over .005 or the last local defect over .004, each scaled, triggers one retry with a larger cap, half the incoming tolerance and .55 times scale for the solve. The first attempt is discarded and charged. The local test, tail and residual are heuristics. A capped or nonconverged result can still be returned for independent testing.

The [freeze hashes](frozen.sha256) cover the default experiment before transfer to $.83$ and the rotated channel. Later sensitivity runs change only explicit global settings in [jobs.json](jobs.json). No feedback from a loss window, benchmark key, reference or holdout selects a rule. The follow-up fixed profiles are separate observations. There is no learned switch between them.

## Pseudocode

```text
expose(Y, U, u, policy, remaining):
    validate conjugations and exposure
    X, cap = compress_and_choose_frame(Y, policy)
    h = (1 - exp(-2u)) / 2
    for attempt in [initial, optional_retry]:
        Z = retract(X + c(h) sqrt(h) F(X))
        for correction in allowed_corrections:
            B = two_site_frame(Z)
            b = project_density_mixture(B, X, U, h) - project_square(B, Z)
            K(v) = contract_anticommutator(B, Z, v)
            v = MINRES(K, b, tolerances, remaining)
            D = round_tangent_and_increment(B v)
            Z = normalized_Hermitian_retraction(Z + D)
            compare_local_density(Z, X, U, h)
            if early_exit_checks_pass: break
        if retry_needed_and_possible:
            X, cap = tighter_compression_of_original(Y)
        else: return [(0, Y), (u, Z)], diagnostics
    on exhaustion return incomplete status

layer(prepared_spin_root, t):
    Y = fresh_copy(prepared_spin_root)
    observe_input(Y)
    for j = 0, 2, ..., N-3:
        start_solver_clock()
        p = -expm1(-t)
        u = 20 if p == 1/2 else -log(abs(1-2p))/2
        path = expose(Y, {j:Xgate, j+2:Xgate}, u, policy, remaining)
        Y = last(path)
        if p > 1/2: Y = F(Y)
        stop_solver_clock()
        observe_all_accepted_subexposures_and_any_flip(path, Y)
        if incomplete or failed: stop
    return Y
```

Binary64 evaluates $h(20)=1/2$ exactly. For $p>1/2$, $F M_{1-p}=M_p$ follows from $F^2=1$. The isolated interior and bridge use $u=1/8$. Independent clocks always restart from their own pre-bath spin root. The observer advances only its own density. The complete exposure result, including any deterministic complement, is the sole solver input to the next map. At 17 sites the runs originally used provisional stopping, then received an offline regrade on the same tensor hashes. The first unverified prefix and last attempted position can therefore differ.

## Measurement and verification

The [driver](driver.py) clocks each call from channel construction through output, including checks internal to the solver, rejected work and deterministic conjugation. Hash comparisons for the audit and prepared common I/O are outside. The raw job's `load` excludes the independently recorded bank generation. Its `observer` is all post-load time outside solver calls, including grading and checksums. `rss` is the process high-water mark through solver returns, including loading and any earlier observation in the same process. `worker` includes the last observation too. Neither is incremental allocator usage. The 2 GiB watchdog and the wall limits apply to each cold worker. Kernel calls can overrun a deadline. All such jobs count as stops.

Use [dense signed checks](bank/README.md) through nine sites and [independent Taylor or TT witnesses](large/README.md) above nine. For signed distance $d$ to a numerical reference with radius $r$, the upper score is $d+r+2\,10^{-6}$ and the lower diagnostic is $d-r-2\,10^{-6}$. Compare every accepted prefix including zero with the strict .01 ceiling. The reference is for the intended evolution. Initial representation error is already in the measured signed difference. When the initial reference and the supplied MPO are identical, $d=0$ and its full radius is charged. [Joins](controls/README.md) charge the propagated two-half radius and a .000004 guard. No phase or ancilla reconciliation is allowed. Full relative density defects are computed through nine sites. A tight projected or density residual cannot certify a signed root.

The [audit](audit.py) checks source locks, budgets, input hashes, timing sums, probability conversion, accepted path order, recorded input chaining, shortcut exclusion and all margins. Raw `complete` denotes a worker return. Only `pass` in the regraded table means every required map and prefix was verified under budget. A lower bound at or above .01 gives `miss`, an interval crossing the threshold gives `inconclusive`. Missing physical witnesses give `unverified`. A budget or workspace stop can leave a very small input-only error.

## Diagnostics and attribution

[Block tests](block/README.md) evaluate matrix-free contracted exterior solves, larger spans, Jacobi preconditioning and exact-match cache reuse separately. The [selective enrichment test](enrich/README.md) chooses new directions from the projected residual and compares to unrestricted expansion. The default policy goes directly to the full spatial tangent. These optional tests are independent cold jobs and are never run as hidden initialization. The [variants](variants.py) disable early stopping, force one correction, omit the extra increment round, change the seed, tighten tolerances, lower the cap or turn off tolerance-based incoming truncation. The last variant retains a hard cap of 128. The joint tighter setting also allows three steps. The [earlier pilots](pilot.py), [first controller](proto.py) and [second prototype](two.py) remain available so that failed configurations can be replayed.
