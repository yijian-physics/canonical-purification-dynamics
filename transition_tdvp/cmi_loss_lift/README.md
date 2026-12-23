# Local unitary lifts and conditional information loss

[Research note (18-page PDF)](local-unitary-lifts.pdf) · [Results and interpretation](REPORT.md) · [Figure](results/loss_and_lifts.png) · [Editable LaTeX and numerical source (ZIP)](local-unitary-lifts-source.zip)

Finite Markov length is sufficient for a local lift. A second route is for the channel to preserve long-range information. We measure how much conditional mutual information each channel removes on its exact input, then test whether a fitted unitary realizes the predicted accuracy over repeated updates.

| Experiment | Derivation and measurements | Implementation |
|---|---|---|
| SWSSB with no parity record | [Conservation argument and ring benchmarks](swssb.md) | [Exact inputs](swssb.py) · [MPS study](swssb_mps.py) |
| Fermion pump with zero onsite gain | [One-bond loss](pump_loss.md) · [Connected continuations](gaussian.md) | [Resolvent integrals](pump_loss.py) · [Gaussian fit](gaussian.py) |
| S120 with the polarized input | [Initial response and finite sweeps](opening.md) | [Opening calculation](opening.py) |
| S120 with a different dimer input | [Persistent CMI and local polar lifts](s120.md) | [Spin simulations](s120.py) |

The [proposed pump extension](pump_loss_prefix.md) treats split physical trajectories initialized at positive time. The one-bond derivation and the tests of fitted gates are independent of that extension.

## Reproduction

Run the [study commands](REPORT.md#reproduce) from the repository root. The [results directory](results/) contains 16 new CSV tables. The PDF and source archive include these tables and five earlier control tables. The archive also contains the figure generator, vector figures and PDF build instructions.

To verify the published files before regenerating any results, run the following in this directory.

~~~sh
shasum -a 256 -c results/SHA256SUMS
~~~
