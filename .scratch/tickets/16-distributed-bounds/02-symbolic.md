# 16/02 · PAR-07: Generalize the rank-footprint argument

**What to build:** Derive a symbolic network bound and identify a family
with matching assignments. [Spec 16](../../specs/16-distributed-bounds.md#par-07--vary-dimensions-and-process-counts).

**Blocked by:** [PAR-06](../12-schedules/09-attainment.md).

**Status:** ready-for-agent · research

- [ ] Derive required projected data for a stated workload vector and arbitrary extents, with scope, rounding and ownership corrections. Justify any minimization over assignments.
- [ ] Prove or correct the divisible `(g,d)` construction. Recover PAR-06 and replay a distinct grid against independent values and incidence counts. Separate sum and maximum objectives.
- [ ] Include a nondivisible or unbalanced case. Distinguish a valid bound, an unattained equality shape and unknown optimality. Publish derivation, counterexamples and scope review.
