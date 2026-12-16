# 02: Measure when making an intermediate again helps

**What to build:** A side-by-side comparison of actual hand schedules under the two rules, starting from [Deinsum's fixed MTTKRP path](../06-upstream-soap/03-mttkrp.md) and using fusion as the single-consumer control.

**Spec:** [07 — Schedules and proofs](../../specs/07-recomputation.md#schedules-and-proofs-to-compare)

**Blocked by:** [01 — Replay value versions](01-replay-value-versions.md).

**Status:** approved; in progress. The schedules are built and measured, from `e8fe8b5` on, and no dedicated test, printed table or README row is written for them yet. [The handoff](../../HANDOFF.md) holds the measurements, the capacities at which recomputing helps, and the open questions. By decision of 2026-12-16 the comparison at 8⁴ shows `S = 8, 9, 10, 11, 12, 13, 16, 26`, not `S=8` alone, and "remake" in the plan reads "recompute".

- [ ] For `2⁴` and `8⁴` MTTKRP, compare materializing/reloading, retaining, rank slabs and producing `x` again inside a consumer box. Include `S=10,11` for the tiny controls and `S=8` for the larger reference. Report rule, integer box/order, reads, writes, peak, executed vs prescribed updates and numerical output check. Mark a no-fit at the requested capacity, not its cost as an attainable result there.
- [ ] With `J=K=2`, taking a width-one `k` block and streaming all `j` visits steps `0,2,1,3`; replay rejects that order. Try an ordered alternative, including a proper subtile and a clipped edge at unequal extents. Explain any departure from the upstream tile. A slower legal trace or evidence that the proposed order cannot work is a result; the paper's leading term is not a traffic target.
- [ ] Compare an explicit split followed by a read of `x` with one followed by a fresh definition of `x`: only the former needs preservation of that version. Do not flush live words merely on a producer–consumer statement switch inside a group.
- [ ] Replay fusion with and without repeated `h`, including operands still resident. Show actual extra work and reads; do not assume repetition forces a `T` load. Check against an independent signed contraction; retain the six-word, 14-transfer strict witness. Publish the resulting table with reproducible invocations.
