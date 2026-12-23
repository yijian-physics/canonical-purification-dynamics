# Interacting chains at fixed signed-root accuracy

The local unitary lift and ranked S-II-P both pass **17 spins at $V=.5$ through time 2** on a screened dissipative schedule. The largest guarded upper bounds are .998810% and .722807%. A separate physical calculation bounds every six-site CMI loss by .00009616 nats. The lift used at most five paired sites per gate and bond 12. Its gauge operations can still touch the whole chain.

The original interacting dynamics are harder. The new tests leave the crossing beyond nine sites unresolved. A generic high-loss seven-site update became 3.23 times faster in matched isolated repeats. Preparation dominates the full run.

[Report and figures](REPORT.md) · [Local algorithm and grading](METHOD.md) · [Reproduce the results](REPLAY.md) · [Study plan](PLAN.md)

| Evidence | Records |
|---|---|
| Physical loss and motion | [Independent reference](physical/README.md) |
| Lift | [Attempts](lift.csv) · [Settings](jobs.json) · [17-site replay](recheck.json) |
| Spatial S-II-P | [Methods and results](ranked/README.md) · [Signed certificate](ranked/CERTIFICATE.md) |
| Crossing, bridge, interior probes and scrambling | [Study B](probes/README.md) |
| SWSSB, S120 and physical pumps | [Six-site transfers](regression/README.md) |
