# Study B on prepared interacting states

[Results](REPORT.md) · [Solver and pseudocode](METHOD.md) · [Reproduction](REPLAY.md) · [Plan](PLAN.md) · [Projected solver](solver.py)

**Spin preparation is excluded.** This opt-in study starts from [ee5401b](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/ee5401bcbf9d4f36b79863ef20a4dcef75748f30) and changes no existing module. It measures the cost of finite local mixtures and whole ordered bath layers with signed principal-root checks.

The default policy passes the 17-site critical second mixture. A separate fixed three-correction profile passes the whole 17-site crossing at $V=.5$. See the [physical small inputs](bank/README.md), [larger references](large/README.md), [bridge and scrambling controls](controls/README.md), [block solver](block/README.md), [selective enrichment](enrich/README.md) and [archived grades](scores.csv) for scope and failures.
