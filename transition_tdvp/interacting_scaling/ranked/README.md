# Spatial ranked S-II-P

The tuned policy reaches $T=2$ at 17 sites and $V=0.5$ on the screened protocol. Its **0.722807%** worst signed-root upper bound includes every accepted internal state. The [separate observer](CERTIFICATE.md) establishes the sign and propagates a density error bound independently of S-II-P. It costs 321.37 s to grade 56.25 s of solver work. The bare trajectory and the connected bath test remain substantially harder at this budget.

## Screened spin evolution

These are the first full-budget tuned runs with a passing grade. The absolute global signed Frobenius error includes the study guard. Ranks are peak retained and reported work ranks. Times in seconds exclude grading.

| Sites | V | Peak bound | Solver | Observer | Ranks |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.5 | 0.03308% | 5.81 | 0.68 | 9 / 32 |
| 7 | 0.5 | 0.04300% | 13.75 | 6.24 | 10 / 99 |
| 9 | 0.5 | 0.05195% | 86.19 | 210.29 | 10 / 119 |
| 17 | 0.5 | 0.72281% | 56.25 | 321.37 | 8 / 114 |
| 5 | 1.4 | 0.04343% | 6.92 | 0.52 | 10 / 32 |
| 7 | 1.4 | 0.04254% | 25.01 | 6.73 | 16 / 123 |
| 9 | 1.4 | 0.04860% | 93.22 | 164.07 | 16 / 192 |

Through nine sites we use dense physical evolution and positive roots for the observer. The solver itself switches between the inherited small-system tiles and the streamed spatial implementation. The sharp timing change between nine and seventeen sites includes that switch. The 17-site enclosure is less tight than direct diagonalization. The 13-site solver also reached $T=2$ at 0.5 in 31.05 s with no full accuracy grade here. Short pilots at 25, 33 and 65 sites stopped during operations labeled $0.625,0.30,0.12875$ under 45, 40 and 40 s allowances. Later continuations are separate from this inventory.

At seven sites and 0.5 the three paired baseline / tuned wall times were 75.50 / 16.95, 91.26 / 14.50 and 70.35 / 10.33. Alternating order gives a median paired speedup of **6.29×** (4.45–6.81×). Peak grades were 0.00993% and 0.04300% respectively. Both satisfy the same 1% threshold. Single attempts varied with machine load. The center-only ablation with baseline tolerances gave 27.21 s and 0.01992%. No speed ratio uses a censored job.

## Bare spin and connected bath

The baseline connected runs at 0.5 give peak bounds 0.1160% and 0.2531% at five and seven sites, respectively. At seven sites the tuned policy gives the following full paths. The final row is the transfer test, run after locking the policies in `frozen.sha256`, with every operator rotated uniformly about Z by 0.37 radians. Its screened run also passed with peak 0.04428% in 14.96 s.

| V | Bare through 2 | Solver s | Connected through 1.2 | Solver s |
|---:|---:|---:|---:|---:|
| 0.5 | 0.83415% | 5.07 | 0.84275% | 7.89 |
| 1.4 | 0.78097% | 5.57 | 0.78829% | 17.16 |
| 0.83 rotated | 0.81639% | 7.67 | 0.83004% | 17.03 |

The driver evolves the spin trajectory once, then reconstructs each bath output from a fresh copy at its clock. It grades all accepted spin and exposure prefixes plus the deterministic completion after the crossing. At the half-mix exposure 20 gives probability exactly 0.5 in binary64. No completed bath output seeds a later clock. The signed distance uses no phase alignment. The rotation in the test observer simply returns the state to the reference coordinates.

The initial coarse seven-site 0.5 bare pilot missed at $t=0.14608$ (1.1141%). The tuned bare nine-site run at 0.5 first missed at $0.25$ (1.0132%). For the connected schedule at nine sites, 0.5 first missed at $0.29361$ (1.1911%) and 1.4 at $0.24368$ (1.0366%). At eleven sites, 0.5 first missed at $0.10349$ (1.0709%). These are spin preparation errors, before exposing any bath. The solver returns a batch of spin steps before grading, so a budget stop and a confirmed miss can coexist. A loose reference radius alone cannot establish a miss. No claim about longer-budget published paths follows from these failures. At zero coupling even the 65-site A and B controls passed with peaks 0.00944% and 0.05175%, taking 20.23 and 41.33 s.

## Generic changes and limitations

`base` invokes the unchanged `compact_siip.ranked` policy. `tuned` uses its same spin integrator with rank cap 80, rounding tolerance 0.00013, relative solve tolerance 0.00015, motion 0.26, curvature 0.0018, 34 iterations, inexact tolerance 0.000003, four Newton steps and seed 0.5. The full configuration is in every log. These settings followed nonblind pilots. No policy selection uses a coupling, clock, model, loss or reference.

For one-site involutory unitary noise of exposure in $(0,0.05]$, `tune.py` tries a finite center solve when the Pauli MPO has real coordinates and the center has at most 1,280 entries. It canonicalizes the full chain and contracts third moments from both exteriors. With isometric center map $B$, $Y=BT$ and $m(T)=B^\dagger\{Y,B\,\cdot\}/2$, the projected density is $m(T)T$. Because the channel acts on the open physical index it commutes with the exterior projection. The projected target is $b=\Phi(m(T_0)T_0)$. Each Newton correction solves

$$
2m(T)\delta=b-m(T)T.
$$

At most two corrections are allowed. The code requires finite corrections of norm at most 0.08 and relative projected residual at most $2\times10^{-6}$ before normalizing. A failed gate or solve falls back to the existing exposure algorithm and its costs remain charged. This uses global information. The initial product channels use the inherited orbit path. The 17-site run used that path 17 times and the center solve 2,788 times.

`diagnostic.csv` uses exact small physical inputs for isolated diagnostics only. It reports the maximum across cuts of the minimum Schmidt rank for 1% relative error on root, instantaneous velocity and first bath increment. At seven sites, 0.5 and $T=2$, bare values are 35, 39 and 36, while screened values are 1, 9 and 7. For the latter, an isolated force on a rounded root has projected residual $7.7\times10^{-8}$ and relative ambient residual 0.289, with exact velocity norm only 0.00104. A small projected residual by itself cannot certify the trajectory.

See [reproduction instructions](REPLAY.md) and [all 80 attempts](scores.csv), including calibration, repeats, failures and time-limited pilots.
