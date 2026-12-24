# 12/02: Construct a relaxed MTTKRP asymptotic upper bound

**What to build:** Turn the [blocking proposal](../../specs/12-schedules.md#sequential-construction)
into an executable schedule and a reviewed size-dependent argument.

**Blocked by:** [11/02](../11-reductions/02-repeat-work.md).

**Status:** ready-for-agent

- [ ] Derive the bound on peak `4b³+1` and the three traffic terms, including rounding and incomplete blocks. State the valid range and prove the resulting big-O estimate.
- [ ] Replay against direct signed sums at unit, boundary and ragged sizes, including repeated products and `b² ≥ n`. Compare observed and predicted counts.
- [ ] Exhibit separate strict-order and compute-once refusals where the proposed traversal breaks them. Publish the ordered gap as open unless a separate proof closes it.
