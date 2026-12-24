# 09/01: Choose the streaming axis before clipping

**What to build:** Generate a useful ordered reduction block when a short
extent hides a tie in the SOAP tile. [Spec 09](../../specs/09-analysis-and-ri.md)
· [original cut contract](../08-analyze-io/04-shared-products.md).

**Blocked by:** None.

**Status:** ready-for-agent

- [ ] Reproduce the `f489f36...399d862` follow-up: MTTKRP `(8,2,8,8)`, `S=64`, equal continuous `j,k` sides of four. Ranking clipped sides streams `k` and cuts the entire `j` extent, peaking at 102.
- [ ] Rank the reference reduction sides before clipping, in declared order on ties. Document numerical comparison and the difference from DaCe's sample substitution. Clip integer blocks for execution and avoid redundant full-axis cuts.
- [ ] The generated supplied order streams `j` and cuts `k` by four. Replay under permission for `x` at 64 checks signed results, 896 transfers and peak 46. This is a candidate, not an asserted family winner.
- [ ] Retain the equal-extent case, permission checks, legal lexicographic steps and the uncut alternatives. Record the reproduction, fix revision and checks here.
