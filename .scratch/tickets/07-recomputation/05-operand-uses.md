# 05: Discharge the prescribed uses of a protected word

**What to build:** Accept a strict trace that drops a completed intermediate after one update read it in both operand positions. Continue to reject a drop that loses a value another prescribed update has yet to read. Keep the [execution rule](../../specs/07-recomputation.md#versions-coverage-and-traffic) unchanged.

**Blocked by:** [01 — Replay value versions](01-replay-value-versions.md) (done). Independent of the product proof and rule snapshot.

**Status:** ready for remote implementation.

- [ ] For scalar `x=a*a; y=x*x`, only `y` final and `a=2`, replay `load a; x; drop a; y; drop x; store y` at `S=2`. Require `y=16`, one read, one write, peak two and two executed updates under `False`, `{}`, `{"x":False}` and `True`. The strict exact search has one order and threshold two; its emitted witness must replay under `False`.
- [ ] Use the same unit on both sides of the liveness check. The declaration counts prescribed **operand slots** per word. A `(consumer point, operand position)` discharges its use once, even when that point executes again. Retain the independent rejection for a repeated reader with a different reader still outstanding and the rejection for dropping a protected partial.
- [ ] Keep the single-reader threshold theorem about **distinct updates**: `each_intermediate_feeds_one_consumer` is true for the scalar square above, but false for square `x` of side two read as `x[i,j]*x[j,i]` (off-diagonal words feed two points of one statement). Check the premise from the declaration without building the scalar DAG. Do not infer a general threshold for shared products.
- [ ] Exercise the public replay, graph predicate and exact witness; run the package suite and record the revision and results here.
