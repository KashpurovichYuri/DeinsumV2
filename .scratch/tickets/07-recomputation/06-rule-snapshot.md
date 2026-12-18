# 06: Use one validated rule throughout a comparison

**What to build:** Give every operation that accepts the [recomputation rule](../../specs/07-recomputation.md#execution-rule) a single immutable decision about the declaration. Later iterator side effects must not change which traces are legal.

**Blocked by:** [01 — Replay value versions](01-replay-value-versions.md) (done). Independent of the product proof and operand-use correction.

**Status:** closed. `8cf26bd` snapshots permissions before consuming traces, candidates or groups. See the [review of the corrections](../../HANDOFF.md#review-of-the-pre-08-corrections).

- [x] Take the entries from the caller's mapping once. Validate exactly the entries used to decide permission. On one-point GEMM, an `items()` returning its initially empty snapshot and then adding `C: True` to the mapping must not allow the same final point to run twice. Retain rejection of input, unknown and final names (including false entries) and non-Boolean values.
- [x] Resolve before advancing the caller's candidate or group iterators. In unit-extent fusion start a comparison with `{"h":False}`, yield a strict candidate, change that ordinary dictionary to `{"h":True}`, then yield `h,h,y`. Both public comparators must reject the repeated point, even when the first candidate already fits. An empty family must still reject `{"y":True}`.
- [x] For the emitter, mutate the supplied mapping while yielding groups `[h]`, `[h,y]`. A starting rule protecting `h` must still emit its store at the split; only replay decides whether the proposed order is legal. Keep lazy traces and the public `True`/`False`/mapping interface.
- [x] Preserve ranking by traffic, peak, executed updates and then supplied order. An illegal trace is still an error, a valid over-capacity trace is a miss. Run the package suite and record the revision and results here; value-free replay belongs to [08/01](../08-analyze-io/01-report-and-fallback.md).

**Verification at `8cf26bd`:** [`test_replay.py`](../../../tests/test_replay.py) checks that validation and use see the same mapping entries. [`test_schedules.py`](../../../tests/test_schedules.py) exercises both comparators on a mutated rule and an empty family, the emitter's split store, ranking ties, and an illegal suffix after exceeding capacity. All 146 package tests passed.
