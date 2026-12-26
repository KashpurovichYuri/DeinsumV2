# 11/04: U3 — compare a connected iteration with its controls

**What to build:** Capture a supplied connected SDFG and identify the
choices the pinned analyzer makes on it. [Spec 11](../../specs/11-reductions.md)
· [record protocol](../../specs/09-analysis-and-ri.md#upstream-comparison).

**Blocked by:** [09/08](../09-analysis-and-ri/08-fixed-paths.md), [11/03](03-signed-output.md).

**Status:** parked on 2026-12-26; before that, ready-for-agent

**Parked 2026-12-26.** `J − K` and its connected graph wait for RI; see the [engine plan](../../plans/soap-engine.md#parked).

- [ ] Validate an iteration-only graph, a second graph including T and a two-output control against the independent reference before interpreting costs.
- [ ] Trace G identity, H production and reuse, scaling, subtraction and each actual output. Separate symbolic grouping from materialization evidence and record any supplied decisions.
- [ ] Retain exact attempted graphs, effective parameters, solver records and reproducible failures. Identify which questions require U4 code or decomposition inspection.
