# 12/07 · PAR-04: Generate a distribution attaining the footprint

**What to build:** An integer Cartesian witness from projection shares
and global extents. [Control construction](../../specs/12-schedules.md#witness-to-generate).

**Blocked by:** [PAR-02](05-footprint.md), [09/09](../09-analysis-and-ri/09-dace-decisions.md).

**Status:** ready-for-agent

- [ ] Derive sides `(4,4,4,8)` and grid `(2,2,2,1)` without a kernel-name test or reading a stored answer. Check divisibility, rank coverage and load balance. Report unsupported equality shapes.
- [ ] Produce explicit owner maps, factor copies, local operations and partial reductions. Verify the proposed payload against the independent owner-bit control and publish a storage budget including temporaries.
- [ ] Keep automatically derived choices distinct from any supplied placement convention. Emit a trace consumable by PAR-05; no trust in the claimed optimum is needed.
