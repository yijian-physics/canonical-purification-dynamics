# Data guide

This directory records **measurements**, so the summary can be reproduced in seconds. The production driver rebuilds the tensors from the Hamiltonian before making fresh measurements. The raw MPO files and clean MPS binaries are excluded from Git.

## How to read a row

Use the pair (axis, label) to identify a trajectory. Physical sites are zero based. All root observables here use a normalized, reflection-even projection after the last sweep. A cap is the maximum working bond before that projection. It can double when the reflected state is added. The clean input cap is 16, 18, 22, 26 at sizes 32, 64, 128, 256 respectively.

| Label pattern | Measurement |
|---|---|
| `u64_s2`, `a64_s2`, `x64_4` | X at .25, initial cap 24, alternative cap 32, main cap 32 |
| `l64_4`, `k64_4`, `f64_3` | Z at .10, Z at .25, Z at .25 with the cap-56 refinement |
| `a48n64b48`, `h48n64b32` | Z at .48 with cap 48 or 32. The first number is 100 times the probability. |

The X series share an initial root, the two Z series at .25 branch after the first endpoint pass, and the strong Z points are part of a continuation. Treat changes between trajectories as sensitivity tests. Series are correlated.

## Stored tables

| File | Contents |
|---|---|
| [central.csv](central.csv) | 42 terminal measurements at $r=N/8$. $S$ is the half-chain von Neumann entropy in nats. The column odd gives the norm in the reflection-odd sector **before** projection. |
| [geometry.csv](geometry.csv) | Fixed $r/N$ of 1/16, 1/8, 1/4. Center is the pair starting at $i=(N-r)/2$. Mean averages over integer offsets from $-N/16$ to $N/16-1$. |
| [z_four.csv](z_four.csv) | Four insertion points separated by $a,b,a$. The lowercase words describe copy assignments. Each denominator pairs fields on the same copy. The physical columns divide that denominator by its exact single-copy prediction. Here $x=(a/(a+b))^2$ is the line cross ratio. |
| [matched.csv](matched.csv) | Separate strong-Z runs varying $p$ to hold $x_{\rm fixed}=(1-2p)^2N^{7/8}$ fixed. See [matched.py](../matched.py). |
| [x_ope.csv](x_ope.csv) | Midpoint spin–energy data at $r=8,16,32$ for each of eight offsets. The two candidates are $Q_X$ and $Q_Z$. The reference column uses the clean connected $XXZ$ insertion with its own energy sign. |
| [x_mixed.csv](x_mixed.csv) | Mixed-copy spin ratios under X noise. The ABAB and ABBA denominators use adjacent mixed-copy pairs. These differ from the Z normalization. |
| [xes.csv](xes.csv), [xrenyi.csv](xrenyi.csv) | Leading Schmidt probabilities, scaled gaps, parity, exchange and Rényi entropies, including clean-chain references. |
| [xstrings.csv](xstrings.csv), [xfour.csv](xfour.csv), [xwick.csv](xwick.csv) | Disorder and Majorana strings, two-interval tests, and a Wick contraction. See [string definitions](../docs/notes_xstrings.md) and [Wick conventions](../docs/notes_xwick.md). |

For a central pair, $C_0$ is the analytic clean spin correlation and XXratio is the measured first-copy correlation divided by $C_0$ for X or $(1-2p)^2 C_0$ for Z. G and Gconn give the full and connected correlations of $Q_X=X\otimes X$. They coincide for Z, where the independent parities force the mean to vanish. The column cross is the spin correlation between opposite copies. For Z, $T=G/C_0$ and lower is a finite-chain lower bound on $T$. R2 is the directly contracted vectorized-density-matrix observable using the same clean MPS. Empty entries denote quantities that do not apply.

## Derived outputs

[analyze.py](../analyze.py) regenerates [slopes.csv](slopes.csv) for central size pairs and geometry_slopes.csv for the position and distance tests. The eta_min and eta_max columns come from separate finite-$N$ lower and upper bounds on $G$. They are **not statistical confidence intervals**. The additional tables give OPE averages, maximum Wick residuals, cross-copy factorization, correlation checks and string powers. The string powers use 64 → 256 and divide the logarithmic change by two doublings. Other slopes require adjacent sizes. Raw measurements always remain in the parent run directory.

The [analytic bound grid](../solver/bounds.csv) extends to $N=1024$. No SIIP results above 256 are implied. The Monte Carlo data and seeds are in [expansion](../expansion/).
