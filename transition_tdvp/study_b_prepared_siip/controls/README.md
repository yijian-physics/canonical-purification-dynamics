# Prepared joins and exterior scrambling

**Spin evolution and shared physical input preparation are excluded.** These are isolated finite $XX$ maps at $u=1/8$, $p=(1-e^{-2u})/2$. All passes require a guarded global signed-root error below 1% including the input and every accepted subexposure. The ceilings are 180 solver seconds, 600 observer seconds and 2 GiB per process with one BLAS thread.

## Joining two independently prepared halves

Each half is the normalized post-bath principal root at $V=0.5$, $t=\ln 2$ after all original $p=1/2$ mixtures. The update straddles the cut. The joined chain is a separate control and contributes no single-chain or complete-layer records.

| Half + half | Supplied bond | Default orbit s | Peak % | Forced projected s | Peak % |
|---|---:|---:|---:|---:|---:|
| 5+5 | 16 | 0.0055 | 0.00198 | 0.1855 | 0.07349 |
| 7+7 | 24 | 0.0125 | 0.00198 | 0.5895 | 0.11726 |
| 9+9 | 96 | 2.475 | 0.00198 | 2.570 | 0.13801 |
| 11+11 | 87 | 4.147 | 0.00445 | 8.818 | 0.16268 |
| 13+13 | 92 | 7.742 | 0.00483 | 13.029 | 0.17919 |
| 15+15 | 93 | 14.999 | 0.00522 | 17.262 | 0.18926 |
| 17+17 | 94 | 11.998 | 0.33179 | 10.729 | 0.52026 |

These are cold individual measurements. At 17+17 the two methods took 10.37 and 9.52 CPU seconds respectively. The generic solve used 21 matvecs, peaked at work bond 91 and returned bond 32. Solver RSS was 196 MiB for orbit and 333 MiB for generic. Single-run wall times fluctuate with load. Default denotes stock dispatch. It selected `orbit` in all listed cases. The candidate with `Policy(orbit=False)` used `midpoint`. The harness blocks the legacy shortcut and raises on any attempted direct shortcut in the disabled candidate. Logs record the actual backend and block counts. Through 9+9 we also replayed the candidate with orbit enabled and the historical forced stock, bounded trial with fallback and relaxed settings. Through 7+7 we included tuned as well.

At 7+7 the fastest passing historical forced setting was relaxed. The three independent alternating [cold pairs](paired) gave median relaxed/candidate wall ratio **4.83×** (4.69–7.14), CPU 5.11× (4.70–7.01), and RSS 1.25× (1.18–1.40), a median 20.1% peak RSS reduction. Both clear the same threshold. Relaxed had much smaller achieved error (0.0004% guarded). This comparison is confined to the projected path.

At 9+9 stock-off and trial-off exhausted 180 s, spending 291 and 403 matvecs. The relaxed-off first run passed in 74.42 s at 0.05581% (215 matvecs, peak work bond 200). The candidate used 20 matvecs and peak work bond 88. The three [additional relaxed runs](paired9) took 180.07 s (timeout), 164.39 s and 101.73 s, versus 6.13, 4.08 and 2.05 s for the candidate. Given the timeout we report no paired speed ratio here. We retain all attempts, including the missed deadlines. The input-only peak of a timeout has no endpoint meaning.

### Observer

Each exact half has support in one parity sector. Flipping an endpoint takes it to an orthogonal sector. For the physical half root $Z$, joined root $A=Z\otimes Z$ and endpoint flip $F$, the independent target is
$$R(u)=\sqrt{1-p(u)} A + \sqrt{p(u)} F A F.$$
Only the observer uses this identity. The [test](controls_test.py) compares it with a full dense eigensolve on 5+5. If the reference half has signed radius $r$, the target radius is bounded by $(2+r)r(\sqrt{1-p}+\sqrt{p})$. Every score adds this radius and $4\times10^{-6}$ to the signed Frobenius distance without alignment.

Through half size 9 the reference uses a fresh dense root, with $r$ measured from its separate tensor conversion. The supplied rounded input is tested against it at zero exposure. Its discrepancy already enters each score. For 11–15 the [independent physical bank](../large) supplies the normalized approximation and its radius. For 17 we use the independently [certified](../large/sectors/k8.json) physical estimate, with $r=0.00129421$. The radius accounts for spin and conversion uncertainty even though their cost is excluded. All numerical guards are floating-point checks.

The global entropy gain is $H_2(p)=0.34776713$ nats by the same orthogonality. We subtract the independently evaluated local gain using the two reduced edge states. $L_4,L_6,L_8$ are all approximately 0.34776713 nats. For the longer halves the trace distance of the product is at most $2r$ by the purification bound and triangle inequality. The channel and reduction contract it. We charge two entropy continuity bounds at $2r+10^{-10}$ per gain. Even at 17+17 the widest uncertainty is ±0.06470 nats, leaving the lower endpoint above 0.283 nats.

## Fixed-loss controls

The seven-spin `strong` family uses $V=2$, $t=0.5$, bath probability 0.15, and random exterior gates preserving the four-site partition. Across three seeds, $L_4=0.062310$ nats, input bond 40 and 1% effective rank 21 stay fixed. Depth eight takes 52 stock and 10 candidate matvecs. Candidate wall times span 0.041–0.070 s and the bounded trial 0.046–0.061 s, including a candidate slowdown.

The **padded 11-site diagnostics** embed the seventh spin in five exterior sites. They measure representation sensitivity only. `legacy` reproduces the original circuit including QR column orientation. The other three use the same QR isometries at depths 0, 2 and 8, seeds 120215–120217. The isometry preserves the input and output spectra and leaves windows of four and six sites unchanged. Eight sites intersects the scrambled region, so $L_8$ may change. We measure it separately.

| Family | $L_4$ nats | Stock input bond | Effective rank | Peak work bond | Matvecs | Wall s |
|---|---:|---:|---:|---:|---:|---:|
| Legacy depth 0 | ≈0 | 4 | 4 | 24 | 33 | 0.053 |
| Legacy depth 8 | ≈0 | 64 | 54–56 | 128 | 25 | 1.146–1.351 |
| Uncoupled depth 8 | ≈0 | 64 | 54–56 | 128 | 25 | 0.977–1.169 |
| Low depth 8 | 0.000049 | 64 | 34–41 | 128 | 104–105 | 2.919–4.021 |
| High depth 8 | 0.103581 | 64 | 59 | 144 | 54 | 4.139–6.184 |

Increasing exterior rank at unchanged loss raised stock time despite fewer matvecs. The low-loss case also required more matvecs than the high-loss one at matched nominal rank. Both tensor sizes and solver convergence matter. The high-loss family drops to 0.012210 nats on six sites. These small controls do not establish a universal cost law. On seed 120215 at depth eight, candidate times for uncoupled, low and high were 0.612, 0.803 and 0.982 s versus trial 0.335, 3.628 and 1.299 s. These are unpaired observations and include a regression.

![Wall times versus bridge size and exterior effective rank](controls.png)

## Data and replay

[Summary](summary.csv) includes all first graded comparisons. Errors are fractions, wall and CPU times are seconds, RSS is MiB. `rank` is supplied maximum bond. `initial`, `target`, `update` and `final_velocity` are independent 1%-relative Schmidt ranks at the worst cut. [Profiles](profiles.json) and [larger preparation logs](longer) retain the measurements. The final velocity uses the differentiated exact target or the density derivative on the numerical support, with Sylvester residual logged for the latter. [Raw calls](records) retain candidate attempts and baseline fallbacks. Do not add nested timings such as action and solve.

The [initial plan](matrix.json) has [extensions](extensions.json), [larger halves](halves.json) and [17+17](seventeen.json). An [ungraded replay](first.json) motivated archiving the exact 9-site half tensors because degenerate gauges changed the tensor hash. [The first long observer check](first-long.json) stopped before any solver. [Input manifests](inputs) record the small bank and preparation costs. The larger halves use the hashes and costs in [the larger bank](../large). All in-memory inputs are read-only and checked before and after each solver. The charged interval includes both copies of each half, assembly, conversions, rejected work and output. Loading, independent grading and offline construction are timed separately. RSS covers the cold worker through the solver return, including input loading. `total_rss` extends through observation.

Read-only checks from the repository root follow.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
D=transition_tdvp/study_b_prepared_siip/controls
d=transition_tdvp.study_b_prepared_siip.controls
python3 -m "$d.audit"
python3 -m pytest -q -p no:cacheprovider "$D"
```

For a fresh campaign use a disposable checkout with the same Python and LAPACK stack. The commands below preserve the original logs in a scratch directory. Run the [large bank replay](../large/README.md) first. In its disposable checkout, keep the freshly computed certificates, hashes and PREPARED_LARGE setting, then reset D and d as above. Worker scripts skip existing logs.

```sh
scratch=$(mktemp -d)
export PREPARED_CONTROL_BANK="$scratch/bank"
mv "$D/records" "$D/longer" "$D/paired" "$D/paired9" "$scratch/"
python3 -m "$d.bank" --check
python3 -m "$d.profile"
python3 -m "$d.run" prior
python3 -m "$d.run" new
python3 -m "$d.repeat" 7 9
python3 -m "$d.halves" prep stock new-off
python3 -m "$d.audit" --write
python3 -m "$d.figures"
```
