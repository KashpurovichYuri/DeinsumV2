# 02: Sources as versions, and the update in place

**What to build:** Make `sources` name, for every value an update reads, the update that
produced it, and make replay's legality one rule: each access sees its version, and no update
overwrites a version while a reader of it in canonical order is still to run. With that rule,
let a statement update a program input in place, its first step costing one read. Today's declarations behave exactly as before.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the version rule and the two conventions.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [x] `program.sources(point)` returns, in operand order, the update whose value each operand reads and then the accumulator's: for every existing declaration exactly what it returns today (inputs as `Word`s, completed elements as the last update of their chain, the free start as the output's own `Word` at the first step and the previous step's update afterwards). Replay decides legality from those sources and versions, and the per-statement chain length it reads today (`reduction_lengths`, the operand-use count) is derived from the same data.
- [x] `Statement` gains `start`, `"zero"` by default. With `start="value"` the output array must be a program input or produced by an earlier statement; `sources` names its current version's producer at an address's first step, and replay reads it there. A `start="value"` on any other array is refused, naming the rule.
- [x] Control, in place: `A[i,j] += u[i]·v[j]`, a rank-1 update declared with `start="value"` on the input `A`, `A` the output. Statement order replays with values against a plain-loop reference; reads are `A` once plus `u` and `v` once, writes `A` once, the peak a hand count, all stated in the test. Value-free replay counts the same.
- [x] Control, a reader before an in-place update: one statement reads the input `A`, a later one updates `A` in place; statement order is legal with both results stored. A trace that runs the in-place update of an address before the earlier statement read it is refused at that update, naming the reader still to run.
- [x] `analyze_io` on an in-place declaration returns the compulsory floor, counting `A` as read once and stored once, and a reason naming the in-place start for the capacity term.
- [x] Every existing test passes unchanged; the three module commands print the same numbers.

## Verification

`PYTHONPATH=src python3 -m unittest discover -s tests`: 369 tests, all passing, from 356 before;
ten test methods and three doctests are new, and every existing test passes unchanged. The three
module commands print the same output as at the commit before. Each control's counts are derived
by hand in a comment beside its assertion:

- The rank-1 update in place, two by two, replays from a hand-written statement-order trace that
  holds each `u[i]` from its first to its last `j` and each `v[j]` from its first to its last `i`:
  reads 8 (`u` 2, `v` 2, `A` 4, each once), writes 4 (`A`), peak 4 (at the load of `A[0,0]`:
  `u[0]`, `v[0]`, `v[1]` and the `A` being updated), against a plain-loop reference. Value-free
  replay counts the same.
- The reader before the update, `y[i] = Σⱼ A[i,j]·w[j]` then `A += u·v`, replays from
  `schedule_in_statement_order`: reads 10, writes 6, peak 6 at `y(1,0)` (`A[0,*]`, `A[1,0]`,
  `w[0]`, `w[1]`, `y[1]`), the compulsory floor with `A` counted once as an input. A hand-written
  interleaved order, each address read then updated before the next, replays with reads 13 and
  peak 6, so an update waits for its own address's reader. The in-place update of `A[0,0]` before
  `y` has read it is refused at that update, naming `y`; so is the update of `A[0,1]` after `y`
  has read only `A[0,0]`.
- `analyze_io` claims the compulsory floor (12 and 16), counts `A` in `input_words` and in
  `output_words`, takes no phase count of a group holding the in-place statement and names the
  in-place start in the certificate and in the group's explanation. The reader's own group is
  still counted.

Two of the ticket's sentences needed a decision, recorded here for the review:

- *The refusal of `start="value"` on any other array.* Under the rule that each statement produces
  a fresh tensor, the output array of a `start="value"` statement is a program input by that very
  declaration, and no array an earlier statement produces can also be this statement's output. So
  the refusal can only arise for a `start` that spells neither `zero` nor `value`, which is refused
  naming the rule. "Or produced by an earlier statement" would need two statements writing one
  array, which the declaration refuses and which the multi-statement milestone reserves.
- *Statement order of an in-place statement.* Resolved by the follow-up below. At the first
  implementation the emitter loaded no first-step accumulator, so `schedule_in_statement_order`
  replayed the reader-before-update control only because `A` was still resident from the earlier
  read, and replayed no statement order of the rank-1 control alone; `analyze_io(...).candidate()`
  raised for the same reason, as any illegal generated order does. The rank-1 control's witness was
  therefore a hand-written trace of the statement order. Loading the accumulator at a first step
  that reads it, in `emit_moves_for_grouped_updates` and in the emitter's `"fresh"` classification of
  a first step, was a change to `schedules.py` this ticket was told not to make; the spec's
  "statement order is legal for every accepted declaration" wants it.

Also left for later tickets at the first implementation, since they own the code, and both resolved
by the follow-up below: `supply_counts` in `bounds.py` took the in-place statement for a product its
earlier reader consumed, because it asked only which statement writes the array; the count stayed
sound and below the floor, but the reader's explanation carried a "Mixed supply of A" paragraph that
did not describe the declaration. An in-place statement with a reduction replayed and analyzed as
the rank-1 one did, with the family's boxes offered beside the statement orders, and none of them
replayed until the emitter loaded the accumulator.

## Follow-up: no keyword for an update in place, and an emitted statement order

Decided with the user on 2026-12-26 after the first implementation: a statement reads the address
it writes exactly when that address is among the operands it reads. The positional form always
does, so an update in place is simply a statement whose output array is a program input, and no
keyword declares it. The decisions and checks above stand; these remain.

- [x] `Statement` has no `start`: a statement whose output array is a program input updates it in place, its first step reading the address's input value, and every other statement's output is a fresh result as before. An array a statement writes is a program input when `Program(..., inputs=...)` names it, the spelling recorded below. Docstrings, tests and the README say so; a `start` argument is refused as unknown.
- [x] The emitter loads a first-step accumulator when the statement's output array is an input, so the statement-order trace replays the rank-1 control on its own, with and without the release between statements, with hand counts stated; `analyze_io(...).candidate()` and `.fallback` answer for an in-place declaration instead of raising.
- [x] The reader's explanation no longer carries the "Mixed supply" sentence that `supply_counts` derives from the writer alone; the count stays sound.
- [x] Every existing test passes; the three module commands print the same numbers.

### Follow-up verification

Done on 2026-12-27. `PYTHONPATH=src python3 -m unittest discover -s tests`: 372 tests, all passing,
from 371 before; `tests/test_analyze.py` gains one test method, the in-place tests of
`test_model.py` and `test_replay.py` are rewritten in place, and the doctests keep their count.
Every other test passes unchanged and the three module commands print the same output.

A spelling had to be settled, and the user should confirm or rename it. With `start` gone, no rule
on `(extents, statements, outputs)` can tell `A += u·v` on an input `A` from GEMM's fresh `C`: one
statement, its output the program's only output, nothing reading it. So `Program` gains a
keyword-only `inputs`, naming the arrays a statement writes whose values the program starts with;
that statement updates them in place. An array no statement writes is an input whether or not
named; an unknown or repeated name is refused; without `inputs`, a reader before the writer is
still the forward read it always was. The spec's `Program` row does not yet name it.

Counts derived by hand from the emitter, each stated in its test:

- The rank-1 control alone, one group under either release setting: reads 8 (`u` 2, `v` 2, `A` 4),
  writes 4, peak 4 first reached at the load of `A[0,1]` (`u[0]`, `v[0]`, `v[1]` and the `A` being
  updated), 4 executed updates. The hand-written witness is replaced by this trace, whose counts
  are what it had.
- The reader before the update, released between statements: `y`'s group drops each `A` word clean
  right after its read and `A`'s group loads it again at its first step, so reads 14 (`A` twice,
  `w`, `u`, `v` once each), writes 6 (`y` 2, `A` 4), peak 4 first reached at the load of `w[1]`
  before `y(0,1)`. The retained trace is unchanged at 10, 6 and 6.
- An in-place array a later statement reads, emitted in one group: each `A` word stays dirty from
  its update to that read and is dropped after it, never stored: reads 10, writes 2, peak 6 first
  reached at the load of `A[1,0]` in `A`'s statement. Released, `A` is stored for the reader and
  loaded back: reads 14, writes 6, peak 4.
- `analyze_io`: the rank-1 control's fallback and candidate at four words are the same statement
  order, 12 transfers at peak 4; at three words no generated order fits, a `NoFit` of two misses,
  since the update itself needs three words. The reader's program at four words takes the released
  order, 20 transfers at peak 4, as fallback and candidate, and at six the retained order, 16.
  `supply_counts` no longer sees `A` as a product `y` consumes, so `y`'s explanation carries no
  mixed supply while its own count stays. The feature is named "an update in place" in the
  certificate and the explanations, as the spec words it.
