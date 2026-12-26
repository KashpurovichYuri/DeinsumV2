# 12/03: U4 — inspect upstream grids and generated communication

**What to build:** Distinguish inferred decomposition, emitted code and
actual execution for MTTKRP and supported RI graphs. [U4 protocol](../../specs/09-analysis-and-ri.md#upstream-comparison).

**Blocked by:** [09/09](../09-analysis-and-ri/09-dace-decisions.md), [11/04](../11-reductions/04-connected-graph.md).

**Status:** ready-for-agent (re-pointed on 2026-12-26).

**Re-pointed 2026-12-26.** This becomes the engine plan's [grids and communication cost](../../plans/soap-engine.md#tickets); 11/04 is parked and it is rewritten from the plan.

- [ ] Parameterize and record actual rank count, extents, memory, decomposition mode and local ranges. Preserve a stock control. Let DaCe choose before supplying any grid.
- [ ] Inspect overlap, idle ranks, replication, retained H, redistribution after T and output collectives wherever exposed. A missing graph or unavailable generator is an explicit result.
- [ ] Compare the inferred demands with the 1D auxiliary control and the eight-rank target, under matched assumptions only. Retain generated code, supplied decisions and failures for stages 16–18.
