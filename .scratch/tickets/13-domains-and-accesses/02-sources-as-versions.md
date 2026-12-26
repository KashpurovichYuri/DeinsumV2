# 02: Sources as versions, and the in-place start

**What to build:** Make `sources` name, for every value an update reads, the update that
produced it, and make replay's legality one rule: each access sees its version, and no update
overwrites a version while a reader of it in canonical order is still to run. With that rule,
let a result start from its array's current value, so a statement can update a program input in
place and its first step costs one read. Today's declarations behave exactly as before.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the version rule and the two conventions.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] `program.sources(point)` returns, in operand order, the update whose value each operand reads and then the accumulator's: for every existing declaration exactly what it returns today (inputs as `Word`s, completed elements as the last update of their chain, the free start as the output's own `Word` at the first step and the previous step's update afterwards). Replay decides legality from those sources and versions, and the per-statement chain length it reads today (`reduction_lengths`, the operand-use count) is derived from the same data.
- [ ] `Statement` gains `start`, `"zero"` by default. With `start="value"` the output array must be a program input or produced by an earlier statement; `sources` names its current version's producer at an address's first step, and replay reads it there. A `start="value"` on any other array is refused, naming the rule.
- [ ] Control, in place: `A[i,j] += u[i]·v[j]`, a rank-1 update declared with `start="value"` on the input `A`, `A` the output. Statement order replays with values against a plain-loop reference; reads are `A` once plus `u` and `v` once, writes `A` once, the peak a hand count, all stated in the test. Value-free replay counts the same.
- [ ] Control, a reader before an in-place update: one statement reads the input `A`, a later one updates `A` in place; statement order is legal with both results stored. A trace that runs the in-place update of an address before the earlier statement read it is refused at that update, naming the reader still to run.
- [ ] `analyze_io` on an in-place declaration returns the compulsory floor, counting `A` as read once and stored once, and a reason naming the in-place start for the capacity term.
- [ ] Every existing test passes unchanged; the three module commands print the same numbers.
