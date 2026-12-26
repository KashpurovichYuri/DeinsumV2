# 09/10: Run auxiliary slices on virtual ranks

**What to build:** A pilot-only implementation of the [reduction controls](../../specs/09-analysis-and-ri.md#reduction-controls)
with explicit placement, contributions and local storage.

**Blocked by:** [09/05](05-reference.md).

**Status:** parked on 2026-12-26; before that, ready-for-agent

**Parked 2026-12-26.** The RI pilot waits for the [engine plan's](../../plans/soap-engine.md) fundamentals; this ticket keeps its path and reopens with it.

- [ ] Verify `p=1,2,3,4` with disjoint complete auxiliary coverage, uneven and empty slices. Compare local sums, global J and K and observable Y against independent index sums. Account for supplied D,C copies and any charged alignment.
- [ ] Compare two calls, one packed pair and one combined result. Exercise replicated, root and sharded placement or explain unimplemented variants. Enforce separate consumers, arithmetic and compatible communicators before combining.
- [ ] For an ideal equal-chunk ring at `n=8,p=4`, reproduce 192, 192 and 96 sent words per rank for the reductions; count uneven chunks explicitly. Separate sends, receives, calls, setup and staging peaks. Test zero network cost at one rank.
- [ ] Link reproducible counts and results. Distinguish modeled buffers from measured allocations and keep local accumulation independent of collective count.
