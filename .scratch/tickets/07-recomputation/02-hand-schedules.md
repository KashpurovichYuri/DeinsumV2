# 02: Measure when making an intermediate again helps

**What to build:** A side-by-side comparison of actual hand schedules under the two rules, starting from [Deinsum's fixed MTTKRP path](../06-upstream-soap/03-mttkrp.md) and using fusion as the single-consumer control.

**Spec:** [07 — Schedules and proofs](../../specs/07-recomputation.md#schedules-and-proofs-to-compare)

**Blocked by:** [01 — Replay value versions](01-replay-value-versions.md).

**Status:** done on 2026-12-17 in `0cdc116`; reviewed the same day and closed. The review corrected its surfaces: `2ed5197` makes `candidate_schedules` return the spec's strategy names `reuse` and `recompute`, `35df245` corrects the README's sentence on the hand schedules, and `0b460a5` adds the positive box sides and the strategy kinds to its tests.

**Evidence:** the cases are in [`tests/test_mttkrp.py`](../../../tests/test_mttkrp.py), [`tests/test_fusion.py`](../../../tests/test_fusion.py), [`tests/test_schedules.py`](../../../tests/test_schedules.py) and [`tests/test_cli.py`](../../../tests/test_cli.py); 110 tests passed at `0cdc116`, every schedule against the direct contraction, and `python -m deinsum mttkrp` and `fusion` print the tables. By the answers of 2026-12-17 the emitter takes one span per tensor, `hold`, and the hand-written moves of the box recompute are gone: with `hold=None` its trace matched the committed emitter on 616 traces under four spellings of the rule, and `hold={"w": "jk"}` matched the prototype on 36 combinations of box and extents. A box of one column then needs `rows + 3` words, so a 4×1 box fits seven and is the best recomputing schedule at `S=8` and `S=9`, where the hand policy needed eleven for it. The comparison at 8⁴ prints `S = 8, 9, 10, 11, 12, 13, 16, 26`.

- [x] For `2⁴` and `8⁴` MTTKRP, compare materializing/reloading, retaining, rank slabs and producing `x` again inside a consumer box. Include `S=10,11` for the tiny controls and `S=8` for the larger reference. Report rule, integer box/order, reads, writes, peak, executed vs prescribed updates and numerical output check. Mark a no-fit at the requested capacity, not its cost as an attainable result there.
- [x] With `J=K=2`, taking a width-one `k` block and streaming all `j` visits steps `0,2,1,3`; replay rejects that order. Try an ordered alternative, including a proper subtile and a clipped edge at unequal extents. Explain any departure from the upstream tile. A slower legal trace or evidence that the proposed order cannot work is a result; the paper's leading term is not a traffic target.
- [x] Compare an explicit split followed by a read of `x` with one followed by a fresh definition of `x`: only the former needs preservation of that version. Do not flush live words merely on a producer–consumer statement switch inside a group.
- [x] Replay fusion with and without repeated `h`, including operands still resident. Show actual extra work and reads; do not assume repetition forces a `T` load. Check against an independent signed contraction; retain the six-word, 14-transfer strict witness. Publish the resulting table with reproducible invocations.
