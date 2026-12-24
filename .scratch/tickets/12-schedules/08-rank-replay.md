# 12/08 · PAR-05: Replay point-to-point communication on virtual ranks

**What to build:** Verify one concrete execution under the [parallel contract](../../specs/12-schedules.md#first-parallel-contract)
without using the generator's counts or the bound.

**Blocked by:** [PAR-01](04-contract.md), [11/02](../11-reductions/02-repeat-work.md).

**Status:** ready-for-agent

- [ ] From the declaration, initial owners and explicit events check sends and matching receives, available versions, product permissions, disjoint complete leaves, legal merges, final owners and storage including staging.
- [ ] Recompute values and count per-rank work, sends, receives and peaks. Exercise an independently supplied tiny plan and a one-rank run.
- [ ] Reject missing, duplicated, misrouted or premature transfers, a wrong final owner, a missing contribution, an illegal reassociation and a capacity overrun. Require structural checks even for zero-valued data.
