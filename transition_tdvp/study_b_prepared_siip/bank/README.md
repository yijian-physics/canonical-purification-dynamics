# Prepared physical inputs for seven and nine spins

[Input manifest](index.json) · [Physical scan](scan.json) · [Second integrator](validation.json) · [Effective ranks](rank.csv) · [Gauge replay](replay.json)

**All work here is outside S-II-P timing.** Each solver receives the same in-memory MPO for a given experiment. Spin evolution, the principal square root, its common tensor export, file operations, entropy calculations and validation do not enter the controller. An isolated row starts just before its finite map. A layer row starts from the spin density only. Subsequent layer maps must receive the solver's own output.

## Physical convention

The source is [the original interacting model](../../dynamical_markov/model.py) at reviewed commit `ee5401bcbf9d4f36b79863ef20a4dcef75748f30`, starting in the vacuum with no added screening. Sites are indexed from zero, most significant bit first. The local physical basis is $|0\rangle,|1\rangle$. The MPO interleaves row and column bits with index $2r+c$, in increasing site order. All tensors are complex double precision. Each finite map acts with probability $p$ by conjugation with $X_j X_{j+d-1}$ and otherwise leaves the input unchanged. For a rotated case the local Pauli operator and the input both transform by $D=\operatorname{diag}(1,e^{i\theta})$.

The bank contains 73 nonblind inputs. The [clocks](../../dynamical_markov/model.py) are in ascending physical time. The crossing index is 6.

| Key | Inputs | Meaning |
|---|---:|---|
| `i` | 15 | All 14 earlier seven-spin high-loss probes and the nine-spin control. Central consecutive XX with semigroup exposure 1/8 and $p=(1-e^{-1/4})/2$. |
| `l` | 48 | All 12 spin roots for each size and $V=.5,1.4$. Use $d=3$ with $j=0,2,\ldots,N-3$ in order and $p=1-e^{-t}$ on each map. |
| `s` | 4 | The second mixture alone at $t=\ln 2$, with physical input after the first exact half-mix. |
| `h` | 3 | Additional high-loss inputs chosen by the physical scan. |
| `m` | 3 | Additional small-loss controls at the same sizes and couplings. |

[Generation](build.py) uses sparse exponential action in the [reachable physical basis](../../dynamical_markov/reference.py). This basis reduction is confined to the observer. The generator contains every coupling. Diagonalization gives the positive principal root on the active support. The exporter uses TT-SVD with a $10^{-14}$ largest-singular-value cutoff on each cut, without policy-specific rounding. The manifest's `gap` measures signed export error directly against that root, and `residue` records the root's squared-density residual. The largest nonblind export error was $5.87\times10^{-14}$ or less. Comparing the actual solver state to the physical root at every prefix includes the initial conversion error. It should not be added twice.

The [source hashes](sources.sha256) identify the generator, tensor exporter and observers. The manifest records tensor SHA-256 over shape, dtype and contiguous tensor bytes using the [published digest](../../cmi_loss_complexity/trajectory/campaign.py). `rho_hash` covers the dense reference bytes. Each row also records all virtual bonds, the finite map or layer, and every centered clamped window's left edge and loss. The file records per-row wall seconds for spin and root generation together (`preparation`), independent loss calculations (`loss_time`), `serialization` and one `load`. CPU is total process time for the job. RSS is the process high-water mark in MiB including preceding work in that worker. Reused physical-generator data and spin states may contribute cache hits. These clocks cannot be interpreted as independent cold preparation benchmarks.

## Physical classification and validation

For a channel on $S\subseteq W$, the marginal outside $S$ is unchanged. The decrease of $I(S:E\mid W\setminus S)$ equals the full entropy gain minus the gain on $W$. Use natural logs and the original finite map even when the solver internally factors it into a complementary probability and deterministic conjugation. At $t=\ln 2$ the supplied probability is exactly one half. A preceding mixture in an isolated input uses the true physical probability independently of any numerical factorization.

The [prespecified scan](scan.py) evaluates 60 ordered maps for nine spins at $V=.65,1.1,1.7$ and times $.01,.2,\ln2-.04,\ln2,\ln2+.04$. For each coupling take the largest $L_6$ among $L_4\ge .1$ samples. For the small-loss control take the latest $L_4\le10^{-4}$ sample, breaking ties by proximity to the high-loss position. The three high cases have $j=2,t=\ln2+.04$ and $L_6=.16166,.17248,.15827$ respectively. The three controls have $j=0,t=.2$ and $L_4$ between .0000031 and .0000357. The controls match size and coupling but differ in exposure, position, time and effective rank. This limits causal comparisons.

Across the 193 nonblind finite-map records, including an isolated map again when it appears in a layer, 75 have $L_4\ge.1$, 23 have $L_6\ge.1$ and none of the eligible nine-spin records has $L_8\ge.1$. The second $V=.5$ critical map has $(L_4,L_6,L_8)=(.265444,.144818,.000288)$ nats at nine spins. The earlier nine-spin interior control has $L_4=.097375$ and remains intermediate.

[Verification](verify.py) uses a second integrator, the [full physical-basis Taylor action](../../interacting_scaling/physical/direct.py), without the parity restriction. It advances each spin series through increasing times, never feeding a bath output back into the spin series. It reconstructs each bath prefix by sparse physical conjugation. It also checks the full CMI expression using the unchanged marginals. Across 266 signed input and finite-map endpoints and 491 proper windows, the largest density, root and loss discrepancies were $1.77\times10^{-15}$, $4.07\times10^{-8}$ and $7.11\times10^{-15}$ respectively. The archive uses the repository's numerical dense-reference convention and $2\times10^{-6}$ guard. The cross-check supports that empirical guard without a directed-rounding guarantee.

[Rank diagnostics](ranks.py) use relative 1% Frobenius tails independently at every spatial cut, reporting the largest minimum rank over cuts. This measures the input, exact target, finite difference and initial supported Sylvester velocity separately. With $R=\sqrt\rho$ the velocity solves $RZ+ZR=U\rho U^\dagger-\rho$ on denominators above $10^{-7}\lambda_{\max}(R)$ in the active physical support. `omitted` is the relative source norm on removed denominators and `supported_ratio` the largest divided by smallest retained denominator. This derivative is a diagnostic near rank openings. The full state comparison controls the grade.

| Isolated case | Input | Target | Difference | Velocity |
|---|---:|---:|---:|---:|
| 9, .5 critical second | 16 | 16 | 18 | 24 |
| 9, 1.4 critical second | 36 | 37 | 36 | 58 |
| 7, 1.4 interior at .85 | 36 | 37 | 40 | 40 |
| 9, 1.4 interior at .85 | 53 | 55 | 91 | 103 |

The last row has lower four-site loss than the first and much larger update and velocity ranks. The three physical low-loss controls have raw input bonds 251, 248 and 254 from tiny tail components, but effective input ranks only 6, 6 and 8. The high scan uses raw bond 160 and effective ranks 22, 31 and 46.

## Frozen transfer

Four additional inputs were generated after the [controller lock](../frozen.sha256) at $V=.83$. The two critical layers start from the spin roots at seven and nine sites. The nine-site isolated second map has losses .279264, .160611 and .001070 nats at widths four, six and eight. The seven-site interior input at .85 and its operator were both conjugated by $D^{\otimes7}$ with $\theta=.37$. This changes the representation and is a covariance test. Its four-site loss .092496 lies below .1. The [holdout cross-check](validation_holdout.json) over 13 signed input and map endpoints found a maximum root difference below $1.28\times10^{-13}$. The [holdout ranks](rank_holdout.csv) give 23 / 23 / 25 / 39 for the nine-site second map.

## Exact virtual gauges and regeneration

[The first raw TT-SVD replay](first_replay.json) changed a virtual gauge at identical physical density. It failed an exact byte check despite an $8.01\times10^{-15}$ or smaller signed amplitude discrepancy. The compact [core archive](cores/) therefore retains the original MPO bytes for all 15 nonblind interior inputs, all four isolated second mixtures at the nominal crossing, all four nominal critical layers and the four $.5$ layers at $\ln2\pm.001$. The archive concatenates little-endian complex128 core bytes in C order and uses gzip. Its shapes follow from the manifest. It contains no reference outputs.

On [fresh regeneration](replay.json) all 73 density hashes matched. All 27 saved MPO hashes matched exactly. Among the others 26 virtual gauges changed, with a maximum signed discrepancy of $1.22\times10^{-14}$ over all 73 inputs. New runs require the exact physical density hash and a checked signed reconstruction within $10^{-10}$ of the original root. Each fresh directory has its own `digests.json` so all solvers on that run still use exactly identical tensors. Floating-point implementations that change the physical density hash need a separately identified bank and cannot reproduce the archived byte checks.

## Replay

From the repository root with the study environment and Python assertions enabled, check the tracked files first.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
D=transition_tdvp/study_b_prepared_siip/bank
d=transition_tdvp.study_b_prepared_siip.bank
shasum -a 256 -c "$D/scan.sha256"
shasum -a 256 -c "$D/sources.sha256"
python3 -m "$d.audit" --holdout
python3 -m pytest -q -p no:cacheprovider "$D"
```

Generate the numerical inputs outside Git. `build` accepts individual keys and resumes completed files after integrity checks. Use the same exported directory for the solver campaign.

```sh
export PREPARED_BANK="$(mktemp -d)"
python3 -Bu -m "$d.build"
python3 -Bu -m "$d.build" --holdout
python3 -Bu -m "$d.verify"
python3 -Bu -m "$d.verify" --holdout
python3 -Bu -m "$d.ranks"
python3 -Bu -m "$d.ranks" --holdout
again=$(mktemp -d)
PREPARED_BANK="$again" python3 -Bu -m "$d.build"
python3 -Bu -m "$d.compare" "$again"
```

To repeat the physical scan in a disposable checkout, move its existing record aside first. The generator refuses to overwrite a measurement.

```sh
mv "$D/scan.json" "$PREPARED_BANK/scan-original.json"
python3 -Bu -m "$d.scan"
python3 -m "$d.audit" --holdout
```
