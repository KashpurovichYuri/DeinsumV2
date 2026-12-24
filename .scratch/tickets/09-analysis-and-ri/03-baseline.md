# 09/03: Freeze the corrected sequential controls

**What to build:** Publish a rerunnable reference for 01–08 against which
new methods and schedules can be compared. [Spec 09](../../specs/09-analysis-and-ri.md)
· [closure table](../08-analyze-io/04-shared-products.md#verification).

**Blocked by:** [09/01](01-streaming-axis.md), [09/02](02-proof-controls.md).

**Status:** ready-for-agent

- [ ] Pin the revision and environments. Reproduce the [README examples and suite](../../../README.md#run-the-examples), optional HiGHS checks and [full scans and replay tables](../../../papers/notes/strongest_budget.py) with `--all`. Explain deltas from `8cc2d2d` rather than editing old evidence.
- [ ] Preserve independent order counts, strict tiny witnesses, `8⁴,S=8` MTTKRP's 1,551 / 2,498 / conditional 3,212 at `X=19` for the last, 3,072 continuous reference and 5,248 replay. Include GEMM, fusion and RI-TJ on the same terms as the closure table.
- [ ] Map declaration, graph, cover, proposer, bounds, report, schedule, replay and tiny search responsibilities to the existing public interactions. Identify where to plug in a second proof without another report pipeline. Link commands and review range.
