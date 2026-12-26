# 16/01: Account for ownership, local memory and network volume

**What to build:** Generalize the demonstrator's execution assumptions for
the RI pilot and tensor controls. [Spec 16](../../specs/16-distributed-bounds.md#model).

**Blocked by:** [PAR-06](../12-schedules/09-attainment.md), [09/10](../09-analysis-and-ri/10-virtual-ranks.md).

**Status:** ready-for-agent (re-pointed on 2026-12-26).

**Re-pointed 2026-12-26.** 09/10 is parked; this follows the engine plan's [decomposition work](../../plans/soap-engine.md#tickets).

- [ ] Record rank assignments, supplied copies, observable owners, balance, staging and both memory limits independently of the declaration and method.
- [ ] Report sent and received words, totals and maxima, messages, local traffic, work and peaks separately. Verify a one-rank match with sequential replay and the earlier eight-rank counts.
- [ ] Exercise replicated, root-only and sharded results. Mark unsupported bounds unknown. Include an explicit redistribution and explain where it is charged. Record checks for stage 17.
