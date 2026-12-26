# 09/16: Publish the first matched RI comparison

**What to build:** A reproducible decision table for [stage 09](../../specs/09-analysis-and-ri.md),
including unsupported and failed attempts.

**Blocked by:** [09/08](08-fixed-paths.md), [09/10](10-virtual-ranks.md), [09/11](11-ri-cross-check.md), [09/14](14-proof-selection.md), [09/15](15-small-memory.md).

**Status:** parked on 2026-12-26; before that, ready-for-agent

**Parked 2026-12-26.** The RI pilot waits for the [engine plan's](../../plans/soap-engine.md) fundamentals; this ticket keeps its path and reopens with it.

- [ ] Publish one row per implementation, path, contract, placement and arithmetic. Start with the one-output iteration, then matched diagnostic components and T. Leave unsupported cells explicit; never substitute a two-output cost.
- [ ] State who chose each path, preserved G and H, applied scaling or subtraction, inferred a grid and emitted a collective. Where no connected graph was attempted, record U3/U4 as pending. Link the smallest failure for each unsuccessful route.
- [ ] Apply the [comparison rules](../../plans/09-20.md#reading-a-result). Include setup, local and network costs, work, storage, assumptions, proofs and replay evidence wherever available.
- [ ] Pin revisions, run suites, record standards and spec reviews and update the handoff. Prioritize native SOAP requests and graph semantics for 10–11. Track open proofs and re-estimate effort independently.
