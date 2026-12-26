# 09/15: Recover a low-memory multistatement schedule

**What to build:** Find a legal ordered candidate for the small diagnostic
TJK case that exposed a family miss. [Spec 09](../../specs/09-analysis-and-ri.md#core-decisions).

**Blocked by:** [RI-01](../09-ri-sequences/01-declare-the-six-sequences.md).

**Status:** parked on 2026-12-26; before that, ready-for-agent

**Parked 2026-12-26.** The RI pilot waits for the [engine plan's](../../plans/soap-engine.md) fundamentals; this ticket keeps its path and reopens with it.

- [ ] Reproduce or explain `NoFit` for two-output `(2,2,1), S=3` under both rules. Check the planning witness: all statements boxed in one `BoxSequence`, 74 transfers. Record exact sides, moves, signed outputs and peak.
- [ ] Generate a fitting alternative by a structural rule, without a kernel name or unbounded Cartesian search. Exercise a relabelled case and keep the previous simple orders.
- [ ] Distinguish family miss, true capacity infeasibility and the strict tiny compulsory witness (22 transfers at 11). Report attempted candidates, search limits, replay costs and checks here.

**Planning control at `399d862`, not a generated solution.** In the
[diagnostic layout](../../specs/09-ri-sequences.md), use
`F=[[[1,2],[-1,0]],[[1,1],[0,2]]]`, `D=[[-1,0],[1,2]]`, `C=[[1,-1]]`.
One box per output word of each statement in order `V,J,T,K` gives
`J=[[1,-1],[2,6]]`, unscaled `K=[[1,1],[1,5]]` in 32 updates, 60 reads,
14 writes and peak three under either rule. The strict tiny search's
witness replays to the same values with 14 reads, eight writes and peak 11.
