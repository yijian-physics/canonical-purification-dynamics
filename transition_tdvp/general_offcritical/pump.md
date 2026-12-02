# Off-critical fermion pump with the general projected solver

The onsite-gain pump has physical jumps `c†_j+c†_{j+1}` and independent `c†_j` at rate one. Each run starts in the vacuum and uses its positive finite-channel opening. Each subsequent stage constructs the two-site Hermitian tangent frame of the actual stored root, contracts the full projected source from the two copies of that root, and applies the projected anticommutator. The solver uses unpreconditioned MINRES. We compare the preceding force as an initial guess against a finite-buffer guess fitted to the signed root and the supplied physical jump operators. The signed Frobenius error intervals come from an independent Gaussian Schmidt observer after each accepted step. Time and sign controls use the evolving tensors. The observer never supplies a state or force.

## Signed jump fits at a common 1% target

For a jump given as a sum of product operators, fit its modular image locally by least squares. If `J = Σ v_a W_a`, select a neighboring subset of the supplied product operators and find `Z = Σ z_a W_a` minimizing `||XZ−JX||F`. The Gram entries are `〈XW_a, XW_b〉` and the right side is `〈XW_a, JX〉`. Every contraction uses the propagated signed root. The guess adds `Herm(JXZ†−J†XZ)/2` for each physical jump and projects into the current two-site tangent space. The full projected generator and anticommutator then provide up to four MINRES corrections. The exact global modular identity also contains a commutator discussed below. This initial guess uses only the rotation term.

The regression and its direct operator application accept arbitrary complex product words on qubit sites. For this pump the supplied primitive words are the Jordan–Wigner representations of onsite creation. Adjacent sums and independent onsite amplitudes define the physical jumps. A buffer of radius four permits up to ten neighboring primitive words per fit. A compact pair MPO applies the resulting Hermitian coefficient matrix efficiently. A dense complex test verifies the generic word construction, and an independent comparison on real inputs verifies equality with the fermionic pair MPO. The jump basis and fast pair application exploit the pump structure. All Krylov corrections use the entire physical tangent frame.

| Sites | Method | Radius | State/work | T | Peak signed upper | Evolution / scorer seconds | Converged fresh stages |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Transported previous force | — | 12/24 | 8 | .001258 | 3.55 / .48 | 143/160 |
| 6 | Transported previous force | — | 12/24 | 8 | .004843 | 44.57 / 1.63 | 110/295 |
| 8 | Transported previous force | — | 16/32 | 8 | .008514 | 231.29 / 3.58 | 176/361 |
| 8 | Signed fit + MINRES | 4 | 12/24 | 8 | .002672 | 10.99 / 1.20 | 145/187 |
| 12 | Signed fit + MINRES | 4 | 16/32 | 8 | .005401 | 44.70 / 3.01 | 181/226 |
| 16 | Signed fit + MINRES | 4 | 16/32 | 8 | .007740 | 115.89 / 6.58 | 190/238 |
| 24 | Signed fit + MINRES | 4 | 16/32 | 8 | .011070 | 188.91 / 12.19 | 238/283 |

At fixed N24, the compiled fit with radius four gives a confirmed miss at .0110661 in 239.68 s. Widening the radius to six at the same 16/32 caps, integration tolerances, and four-direction solver budget gives **.00204205 through time eight** in 239.21 s, with 248 of 277 fresh stages reaching their projected residual tolerance. These two timings are essentially equal on this shared host. Expanding the local jump basis reduces numerical error without increasing root storage. [Radius four](results/pump_fastword24.json.gz) · [Radius six](results/pump_fastword24r6.json.gz)

At N32, increasing only the signed-fit radius among the numerical controls also restores the same target through T8. Radius four gives a peak upper bound of .0136445 in 325.84 s. Radius six gives **.00255088** in 318.73 s of evolution and 24.52 s of scoring, with 279 of 307 fresh stages meeting the requested force residual. The successful configuration retains state/work caps 16/32, four MINRES directions, and the .0001 opening. [Radius four](results/pump_fastword32.json.gz) · [Radius six](results/pump_fastwide32.json.gz)

At **64 sites**, the same radius-six 16/32 configuration reaches **T=8** with peak signed upper bound **.00578532** and terminal upper bound **.00367045**. The path uses 128 accepted updates, 1,438 anticommutator actions and 388 fresh force evaluations. Of those force evaluations, 357 reach the relative residual tolerance. Evolution costs 397.81 s and independent scoring costs 66.43 s. At the worst accepted endpoint, t=1.69489, a normalized reference construction at the same bond 16 has error at most .0001773. The evolved interval there is [.005431,.005785]. The comparison from 24 to 32 to 64 sites keeps the accuracy target, force radius, root/work caps, tolerance and horizon fixed. [64-site journal](results/pump_fastwide64.json.gz) · [Same-bond reference results](results/pump_capacity.json)

At N16, radius five and the same 16/32 caps reach **T=24** with peak .00252913 and terminal .00146645. The full run takes 110.52 s of evolution and 6.97 s of independent scoring with 121 accepted updates. Of 421 fresh force evaluations, 202 meet the projected residual tolerance. A prior, more heavily contended attempt reached t=20.7350 before exhausting its budget, so the successful rerun started again at the vacuum. The peak agrees in both runs. [Complete long trajectory](results/pump_longword16_complete.json.gz) · [Budget-limited attempt](results/pump_longword16.json.gz)

The table above uses the original general contractions of the product-word Gram. They reflect a shared workstation. The compiled implementation caches repeated contractions on the retained neighborhoods. All signed-fit rows use local time tolerance .0002 and relative Sylvester tolerance .0005. At N8 the archived pump-specific predictor also meets the 1% T8 target, peaking at .000784 in 13.97 s with older all-stage source audits. The N8 hybrid predictor with source elision already reaches T24 in 5.28 s. Those previously measured routes use a pump-specific moment closure and the latter has a different horizon. [Earlier matched targets](../pump_scaling/results/accuracy_targets.csv)

At N12, disabling the MINRES corrections at the same radius and state/work caps raises the peak error from .005401 to .010992, a confirmed miss. At N8, the fit alone meets 1% with .007167; four corrections give .002672. At N8 and N12 with only radius one the four-correction paths give .0784 and .1129. The N12 radius-one run also uses a smaller state cap, while the radius-only N8 comparison holds the cap fixed. Allowing all operators on the local radius-one buffer at N8 gives .08735. The physical extent of the fit matters separately from the number of operators fitted inside a short buffer.

The stored-force audit reruns the complete N8 radius-four path and explicitly contracts `P{X,F_stored}−P L(X²)` after normalization-tangent projection and force truncation. The maximum signed trajectory upper bound remains .00267243. Among 187 fresh stages, 145 satisfy the original relative residual tolerance before these last operations and 119 satisfy it afterwards. The stored-force median and maximum relative residuals are .000462 and .03537. The passing path uses inexact solves at a subset of its stages. [Audit journal](results/pump_auditword8.json.gz)

## Previous-force baselines

At a common 1% target through `T=4`, the default solver reaches four sites with a maximum signed upper bound of 0.005051, six sites with 0.004843 and eight sites with 0.008514. The respective storage caps are 8, 12 and 16. The six- and eight-site settings use local tolerance 0.0002, and all three work caps are twice their storage cap. The number of stages that meet the requested original-equation residual tolerance is 79/133, 110/229 and 176/244, respectively. The true residual is measured before radial projection and compression of the force. A passing path tolerates some unfinished linear solves. Their numerical cost rises quickly, from 1.14 through 17.67 to 99.77 seconds of measured evolution on a shared host.

| Sites | Solver | Iteration limit | Cap | Horizon | Reached | Peak signed upper | Evolution seconds |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | MINRES | 16 | 8 | 4 | 4 | .005051 | 1.14 |
| 4 | GMRES | 16 | 8 | 4 | 4 | .005151 | .80 |
| 6 | MINRES | 32 | 12 | 4 | 4 | .004843 | 17.67 |
| 8 | MINRES | 20 | 12 | 4 | 4 | .037614 | 18.18 |
| 8 | GMRES | 20 | 12 | 4 | 1.022 | 1.08745 | 31.30 |
| 8 | MINRES | 40 | 16 | 4 | 4 | .008514 | 99.77 |
| 12 | MINRES | 20 | 12 | 1 | 1 | .336071 | 26.91 |
| 12 | GMRES | 20 | 12 | 1 | 1 | .715303 | 36.80 |

The comparisons at 4 and 8 sites with identical solver limits and caps use the same controls. Raising the cap to 16 at eight sites also changes the iteration limit and local time tolerance. The passing row establishes a configuration at that target. It does not isolate the cause of the improvement to one setting. The source uses the supplied generator, including its Jordan–Wigner parity, throughout. `pump_generator` also exports that generator as a plain row-major Liouvillian MPO. Tests compare its application against both an independent dense equation and the direct Galerkin source.

## Representation and numerical propagation

The [independent reference rank table](../pump_scaling/results/representation_summary.csv) brackets the sampled 1% storage requirement between bonds 4 and 6 at 8, 12, 16, 24, 32 and 64 sites through time 24. The upper bound uses unrestricted tensor-train truncation at each sampled time. At twelve sites the cap-12 run already has double this constructive storage ceiling and still accumulates a signed error of .336 by time one. In the eight-site passing case, increasing the bond ceiling from 12 to 16 and spending more on time and force accuracy makes a measurable difference. At the actual worst endpoint of the N12 cold/previous-force path, a normalized bond-12 reference construction attains error below .000222. For the N24 radius-four signed fit at its worst endpoint t=7.38563, the evolved interval is [.0110646,.0110700], compared with a constructive normalized same-bond upper bound of 2.67e-6 and a single-cut floor of 7.00e-7. Those comparisons use actual recorded clocks and bonds. Instantaneous storage and propagation at fixed accuracy have distinct costs. [Same-bond comparisons](results/pump_capacity.json)

## Local initialization experiments

All local guesses use the incoming physical root. Two-site source moments are contracted from the arbitrary generator MPO applied to `X²`. Small full-rank windows admit several exact local root responses, with different actions on a larger entangled chain. The following exploratory guesses preceded the successful signed product-word fit.

* The logarithmic derivative solves for a local Hermitian multiplier `A` with `{sqrt(rho), {A,sqrt(rho)}/2}=dotrho`. One-site overlaps are subtracted from the sum over neighboring pairs. This construction gives the exact isolated two-site force on dense noncommuting states, but the cap-12 N8 seed-only trajectory accumulates error 0.1615 by time .125. Four MINRES corrections still give error 0.0819 at the same time.
* An anti-Hermitian local rotation sends the normalized positive regional root vector directly to its Sylvester slope. The pair sum includes fermionic parity prefixes on odd maps. At N8 the rotation with eight corrections gives .00794 at time .125 and .0384 by time one. Blending the transported and local guesses to minimize the projected residual improves some errors, but the tested N12 prefix still exceeds 1%.
* A jump-pair fit uses local creation and reverse maps as a restricted trial family. The coefficient fit uses dense regional Sylvester slopes. At N12 with radius one and four MINRES directions it completes T4 with error .19677. This ablation uses the pump jump structure.
* A general jump lift uses a local root `R`, a supplied jump `J` and the modular transform `Z=R⁻¹JR` on resolved local support. Its local update is `F=Herm(JRZ†−J†RZ)/2+[A,R]`, where in the eigenbasis of `R` the anti-Hermitian matrix has elements `Aij=(si−sj)(ZZ†+J†J)ij/[4(si+sj)]`. Direct substitution gives `{R,F}=D[J](R²)` for full-rank `R`. Dense tests include noncommuting complex inputs. The code uses local support cutoffs and JW parity for embedding odd jumps. With radius one and four global corrections the N6 trajectory completes T4 at .13521. The finite-buffer extension remains an approximation.

## Reproduction

Run from the repository root with one BLAS thread per process. Use new tags to preserve the archived journals.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m pytest -q transition_tdvp/general_offcritical/pump_test.py
python3 -m transition_tdvp.general_offcritical.pump_capacity
python3 -m transition_tdvp.general_offcritical.pump_bench replay_word12 --n 12 --cap 16 --iterations 4 --rtol .0005 --atol .0002 --signed-radius 4 --words --T 8 --seconds 120
python3 -m transition_tdvp.general_offcritical.pump_bench replay_word24 --n 24 --cap 16 --iterations 4 --rtol .0005 --atol .0002 --signed-radius 6 --words --fast-words --T 8 --seconds 500
python3 -m transition_tdvp.general_offcritical.pump_bench replay8 --n 8 --cap 16 --iterations 40 --atol .0002 --T 4 --seconds 180
python3 -m transition_tdvp.general_offcritical.pump_bench replay12 --n 12 --cap 12 --iterations 20 --T 1 --seconds 120
```

The historical `open8` and `open12` journals configured an opening of .01 but their first observation clipped the actual opening to .0001. Their accepted clocks and recorded opening receipts show the actual duration. The default .0001 opening reproduces the physical mesh. Current run arguments filter out checkpoints before the configured opening. Each compressed JSON journal records the physical clock, force receipts, sign probes, independent signed error intervals and full configuration. The stop reason and reached horizon must be checked before comparing completed paths.
