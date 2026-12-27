# 02: Sources as versions, and the update in place

**What to build:** Make `sources` name, for every value an update reads, the update that
produced it, and make replay's legality one rule: each access sees its version, and no update
overwrites a version while a reader of it in canonical order is still to run. With that rule,
let a statement update a program input in place, its first step costing one read. Today's declarations behave exactly as before.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the version rule and the two conventions.

**Blocked by:** None (can start immediately).

**Status:** closed on 2026-12-27 at `c5affac`, after a review on both axes and a confirmation
read. Implementation `9faa3e1` and `a94a00f`; its corrections `dbe415b` and `c5affac`.

- [x] `program.sources(point)` returns, in operand order, the update whose value each operand reads and then the accumulator's: for every existing declaration exactly what it returns today (inputs as `Word`s, completed elements as the last update of their chain, the output's own `Word` at the first step and the previous step's update afterwards, that word being the free zero for a fresh result and the input value for an update in place). Replay decides an update's legality from those sources and versions; `drop` and `finish` still read the per-statement chain length (`reduction_lengths`, with the operand-use count), which a ruled domain replaces in a later ticket.
- [x] `Statement` has no `start`. A statement whose output array `Program(..., in_place=...)` names updates that program input in place, its first step reading the address's input value; every other statement's output is a fresh result. An unknown, repeated or unwritten name is refused, naming the rule, and a `start` argument is refused as unknown.
- [x] Control, in place: `A[i,j] += u[i]·v[j]`, a rank-1 update declared with `in_place=("A",)` on the input `A`, `A` the output. Statement order replays with values against a plain-loop reference; reads are `A` once plus `u` and `v` once, writes `A` once, the peak a hand count, all stated in the test. Value-free replay counts the same.
- [x] Control, a reader before an in-place update: one statement reads the input `A`, a later one updates `A` in place; statement order is legal with both results stored. A trace that runs the in-place update of an address before the earlier statement read it is refused at that update, naming the reader still to run.
- [x] `analyze_io` on an in-place declaration returns the compulsory floor, counting `A` as read once and stored once, and a reason naming the update in place for the capacity term.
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

- [x] `Statement` has no `start`: a statement whose output array is a program input updates it in place, its first step reading the address's input value, and every other statement's output is a fresh result as before. An array a statement writes is a program input when `Program(..., in_place=...)` names it, first spelled `inputs` below and settled as `in_place` by the review. Docstrings, tests and the README say so; a `start` argument is refused as unknown.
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

## Review

`9faa3e1` and `a94a00f` were reviewed on two axes, correctness and one idea with one spelling,
and the findings were applied on 2026-12-27. The reviewers re-derived every count the tests
assert by hand from how the emitter holds words: the asserted numbers are right, and one
comment's derivation was wrong where its number was not. After the changes,
`PYTHONPATH=src python3 -m unittest discover -s tests` runs 378 tests, all passing, from 372
before, and the three module commands print the same output as at the commit before.

- `same_as` ignored the in-place declaration, so the rank-1 update in place compared equal to a
  fresh product with another floor, 12 against 8. It now compares the arrays updated in place,
  and a test shows `consume_each_h` refusing fusion's look-alike that updates `h` in place.
- `in_place` refuses an array no statement writes, since every such array is an input already,
  and a repeated name; tests cover each refusal, and the naming of an input as a no-op is gone.
- `_certificate` dropped "No evaluated phase count covers every trace under this rule." whenever
  a group lacked a feature. The sentence is back under its own condition, that no evaluated count
  covers every trace, and the in-place test asserts it beside the feature's sentence.
- `Program.updates_in_place(name)` answers whether the statement writing an array updates it in
  place; `model`, `replay`, `schedules`, `analyze` and `bounds` ask it instead of `program.inputs`.
- The keyword is `in_place` and the readers query `readers_before`, returning a mapping from each
  earlier reader to how many times it reads one address. The docstrings, README, tests, the spec's
  three rows and its conventions bullet, and the checkboxes above say so.
- The glossary's Intermediate excludes an input array a statement updates in place, Order states
  that an update overwriting a version a reader still needs is illegal, and Update in place and
  Canonical order are added.
- The `INTERLEAVED` order's 13 reads are A 5, w 2, u 2 and v 4: `A[0,1]` is loaded for `y(0,1)`'s
  read, dropped and loaded again for its own first step. The comment had them sum to 12.
- Tests that ended in a second claim are split: the rule test from the emitter's residency of an
  in-place array a later statement reads, and the statement order from the hand-written
  `INTERLEAVED` order. The "capacity 3 exceeded" assertion, which repeated a `DotProductTest`
  case with new data, is removed; the test naming two of its failure modes is named for its
  three; `every` is `a_words`; the released trace's comment says the word is clean and still in
  slow memory, where it had read as the opposite; and the model test bundling three claims is
  three tests.
- `Statement`'s docstring has a characteristic example in place of the dataclass repr, and the
  README and the docstring say which kind of statement starts at zero and which reads the
  address it writes.
- `rank_one_in_place` takes no parameter; no caller passed one.
- `_underived` returns a frozen feature naming the array, its sentence rendered from it, and
  `_certificate` de-duplicates by that value; the private helper's doctest is gone.
- `_read_source` tests membership in the mapping `readers_before` returns and rebuilds nothing.

**Confirmation read, 2026-12-27.** `dbe415b` was read against both reviews by a fresh reader:
all but four items fixed, the full suite passing at 378 and the module commands identical to the
commit before the ticket. The four are closed in `c5affac`: the glossary's Order entry now
excepts a permitted intermediate's new pass, as the Pass entry does; three tests that still
carried a second claim were split and one renamed for the version vocabulary; and an explanation
now says that an array updated in place is stored as well as loaded. Both ranges are cited above
in the hashes `main` has after two commit subjects were reworded without a change of tree. A
note for ticket 05: a statement that reads its own array through an operand, the shape of LU's
update, is accepted by the declaration today and refused by the statement order, which is that
ticket's work.
