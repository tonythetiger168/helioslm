# Run reports

Acceptance reports for single training runs: what ran, on which GPU, for how
long, what it cost, and the SHA-256 of every artifact, so a checkpoint can be
checked against the run that made it. They report run health only, not model
capability.

| report | run |
|---|---|
| [T2_EPOCH_REPORT.md](T2_EPOCH_REPORT.md) | T2, one epoch of format SFT from the r2 checkpoint (2026-11-29) |
| [HDL_ROUTE_A1_REPORT.md](HDL_ROUTE_A1_REPORT.md) | HDL route A: A1 prune + KD smoke, A2 outcome, stop decision (2026-12-05/06) |
