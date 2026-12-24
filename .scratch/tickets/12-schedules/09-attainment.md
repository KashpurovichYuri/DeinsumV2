# 12/09 · PAR-06: Establish the matched eight-rank result

**What to build:** One reproducible automatic derivation, generated
distribution and independent replay under [one contract](../../specs/12-schedules.md).

**Blocked by:** [PAR-03](06-network.md), [PAR-04](07-distribution.md), [PAR-05](08-rank-replay.md).

**Status:** ready-for-agent

- [ ] Check 4,096 distinct consumer updates, 512 per rank, 160 projected addresses per rank and all 64 outputs against direct signed integer sums. Record actual storage and repeat work.
- [ ] Reconcile 192 aggregate sends for each of v, w and u, zero for t, 576 total and 72 sent and received per rank. Compare aggregate with aggregate and maximum with maximum.
- [ ] Require both inequalities and both attainments under the same placements and arithmetic. Include a relabelled case and a negative applicability case. Link certificate, trace, commands and independent review.
- [ ] Label exactly what is tight. Keep [symbolic and memory-dependent follow-ups](../../specs/16-distributed-bounds.md) separate.
