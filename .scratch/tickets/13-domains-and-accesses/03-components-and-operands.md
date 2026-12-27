# 03: Components with offsets and several operands

**What to build:** Let an access carry integer offsets and a statement read any number of
operands, each a component, with the function it applies. A filter with fixed taps, the paper's
Figure 2 `St1` and SYMM declare, enumerate and replay through the same `Program` as a GEMM.
The spelling of the general statement is this ticket's to settle and record.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the interface rows for `Access`, the general statement and shapes.

**Blocked by:** [02 — Sources as versions and the update in place](02-sources-as-versions.md).

**Status:** closed on 2026-12-27 at `9731b11`, after a review on both axes and two confirmation
reads. Implementation `af5fb51..901752b`; its corrections `98770e9..1b68fe2`, then `2f7f1d0` and `234aa48`.

- [x] `Access(name, axes, offsets=())` adds one integer offset per tensor dimension to the selected coordinate; no offsets is the access every declaration uses today. An offset that is not integral or has the wrong arity is refused, naming the rule.
- [x] The general form of `Statement`, by keywords, declares one output access, any number of operand components in order and the reduction axes, with the optional `function(*operands)`, and a rectangular domain by default. Without a function the statement is the n-ary multiply–accumulate, so the positional form is unchanged and is its two-operand case; with a function it assigns unless the output's address is among the operands, and a reduction that neither accumulates nor lists its output is refused, naming the rule. The general form assigns: it reads the address it writes only when that address is among its operands, and a reduction whose output no operand reads is refused, naming the rule. The shape of an array that some access offsets is stated once by the caller and every access of that array must fit it; an access that leaves its array at any point of the domain is refused, naming the access, without visiting updates. The spelling is this ticket's to settle and record.
- [x] Two renames, decided with the user on 2026-12-26: `widest_update` becomes `update_with_most_words` as it is generalised here, and `schedule_in_statement_order` becomes `trace_in_statement_order`, the old name kept as an alias until the milestone's review, with a plainer spelling for its release flag; the README and the notes' programs use the new names.
- [x] Control, a filter with fixed taps: `O[i] = k₀·I[i] + k₁·I[i+1]`, the two taps scalar inputs, over the extent `i < N − 1` stated by the caller, so that every access lands inside `I`; `sources` gives each component's `Word`; the update with the most words is over the distinct words of all components; `incidence` has a row per component and `symbolic_graph` an edge per component. Statement order replays with values against a plain-loop reference and the counts are stated in the test. The same accesses over the full extent `i < N` are refused, since `I[i+1]` leaves `I` at `i = N − 1`; the three-tap interior filter waits for 04's ruled domain.
- [x] A kernel read as a tensor, Example 6's `O[…] += I[…+a,…]·K[a,…]` with `a` a loop variable, cannot be declared: an access is a coordinate selection plus constants, so there is nothing to write and nothing to refuse. The README says so and names the projections' §5.3 rule as the way in; that rule is the projections' control.
- [x] Control, four operands: Figure 2's `St1`, `C[i,j] = (A[i]+A[i+1])·(B[j]+B[j+1])`, with its function and no reduction, and SYMM, `C[i,j] += A[i,k]·B[k,j] + B[i,k]·A[k,j]` with `C[i,j]` among its operands; each replays in statement order against a plain-loop reference. Value-free replay counts the same.
- [x] Control, a refusal: the paper's stencil read `A[i−1,t]` on a rectangular domain in `i` is refused, since at `i = 0` it leaves `A`; the same access on Example 1's domain is not, which waits for 05.
- [x] `analyze_io` on each control returns the compulsory floor and a reason naming offsets or several operands for the capacity term; never an exception and never a term without a certificate.
- [x] Every existing test passes unchanged; the three module commands print the same numbers.

## Verification

Done on 2026-12-27, implementation `af5fb51..901752b` in eight commits, one per part and two tidy-ups, then corrected on review in `98770e9..1b68fe2`, six commits, and after a confirmation read in `2f7f1d0` and `234aa48`, the compulsory floor counted in addresses and the controls' capacity scan moved to a program under `papers/notes/`; 455 tests at the end, in 170 seconds. `PYTHONPATH=src python3 -m
unittest discover -s tests`: 426 tests, all passing, from 382 before: forty test methods and four doctests are new, and every existing test passes with its assertions
unchanged, its two renamed calls following the renames below. The three module commands print output identical
to the commit before, diffed whole. Each control's counts are derived by hand in a comment beside its assertion
from how the emitter holds a word from its first to its last touch, and each replay with values is compared with
a plain-loop reference in the test file:

- SYMM at `n = 2`, one group: reads 8 (`A` 4 and `B` 4, each word read once: every `A[v,w]` is read at `(v, w, j)`
  for every `j` and at `(i, w, v)` for every `i`), writes 4 (`C`, each at its last `k`), peak 9, first reached at
  the load of `A[1,1]` before `(0, 1, 1)`, all of `A` and `B` being resident with `C[0,1]`; `(1, 0, 0)` holds 9
  again. Eight updates, the prescribed work, and the traffic is the floor 12. At `n = 3` the values match the
  reference. Released between statements there is still one group: the same trace.
- Figure 2's `St1` at `n = 2, m = 3`: reads 7 (`A` 3, `B` 4, each once), writes 6, peak 7, first reached at
  `(0, 2)`: `A[0]`, `A[1]`, `B[0..3]` and `C[0,2]`; `A[0]`, read in the first row only, is released right after
  that update, and `(1, 0)` holds 7 again; `B[0]`, last read at `(1, 0)`, leaves right after it and `B[1]` at `(1, 1)`,
  so `(1, 1)` holds 6 and `(1, 2)` 5. (Corrected on review, 2026-12-27: this line first said the three points of the
  second row held 7 again.) Six updates; the traffic is the floor 13.
- The filter at `N = 4`: reads 6 (`k0` 1, `k1` 1, `I` 4), writes 3, peak 5, first reached at `(0,)`, the two taps,
  `I[0]`, `I[1]` and `O[0]`; each point releases its `I[i]` clean and stores and releases its `O[i]`. Three updates;
  the traffic is the floor 9. Over the full extent `i < 4` the same accesses are refused: `I[i+1]` reaches 4 at
  `i = 3`.
- Value-free replay counts the same for each, and `analyze_io` on each claims the floor, names the features in the
  spec's order (SYMM: several operands; `St1` and the filter: an access with offsets on each shifted array, then
  several operands), takes no count and derives no tile, while its candidate's fresh trace replays to the
  reference at the fallback's peak and at `total_words`; one word below the five an update needs, the outcome is
  the proved-infeasible update.

Two first derivations were wrong where the replay's were right, and replay's `peak_at` and `resident_at_peak`
showed each: SYMM's peak was placed at `(1, 0, 0)`, which ties the load of `A[1,1]` that first reaches it, and
`St1`'s peak was counted as 8, `A[0]`'s release after the first row and `B[0]`'s at `(1, 0)` having been missed.
Both were derived again by hand before the numbers were kept. The refusals are tested beside the module whose
rule they are: `tests/test_model.py` for a non-integral offset, one of the wrong arity, the stencil read
`A[i-1,t]` with `i` from zero (refused from the bounds at extents of a billion), a stated shape that does not fit
its accesses, a reduction that neither accumulates nor lists its output and a statement of no operand;
`tests/test_controls.py` for the filter over the full extent; `tests/test_gemm.py` for the GEMM tiler on a shifted
or functional look-alike.

## Decisions taken while implementing

- **Stated shapes** are `Program(..., shapes={"I": (N,)})`: a mapping from an array to one positive integral
  extent per dimension. An array some access offsets takes the stated shape, and every access of it must fit it; an
  array no access offsets keeps the extents of its axes, and a stated shape for one must agree with them. A shape
  naming an array no access declares is refused.
- **The two forms of `Statement`.** The fields are `output`, `operands`, `reduction` and `function`; a hand-written
  `__init__` takes the positional form `(left, right, output, reduction)` or the keyword form
  `(output=…, operands=…, reduction=…, function=…)`, and refuses the two mixed: the positional form is the two-operand
  multiply–accumulate and takes no `function`, and `left` and `right` beside `operands` are refused, so
  `dataclasses.replace` spells a replaced operand through `operands`, the one field. `left` and `right` are properties
  that name the operands of a statement of exactly two and refuse another count by naming it. A statement without a
  function does not list its output, since it reads its accumulator implicitly; an operand that is the output's access
  is refused, naming that rule, which removes a wrong value replay computed for such a statement. `accesses` and `words`
  are the operands in order and then the output, so a listed output appears twice. `sources` gives one source per
  operand and appends the accumulator's only where the read is implicit. `array_edges` yields one edge per reading
  component and the implicit accumulator's self-edge; an assignment gets no self-edge and a listed output one. One
  predicate, `Statement.accumulates`, decides whether an update reads the version before it, and `sources`,
  `array_edges`, the emitter's `_touches` and replay's engine ask it; none re-derives the rule. A statement declares at
  least one operand: a constant needs no declaration, and no count, floor text or data is stated for one (zero was
  first accepted and then refused for that reason).
- **The refusal of a reduction that neither accumulates nor lists its output** is raised where the statement is
  constructed, before any program sees it.
- **The release flag** is `release`, as `StatementOrder.release` and the fallback's name spell it. The alias
  `schedule_in_statement_order` is the simplest alias: it takes the former `release_between_statements` only, the
  new spelling belonging to the new name, and carries a docstring with a runnable example. `widest_update` keeps no
  alias.
- **`Access.offsets`** defaults to `()`; `None` is refused like any non-integral offset, naming the rule, and the
  default is spelled as zero on every dimension once the access exists, so an access with zero offsets is the access
  every declaration uses and compares equal to one declared with them. `has_offsets` says whether any offset is
  nonzero, which the model and the report read; the GEMM tiler's own check spelled `any(a.offsets)` until `aad073b` gave it `has_offsets`, and was to
  follow. The repr leaves zero offsets out, which keeps the two
  doctests that print an access unchanged; a non-integral offset or one per dimension not given is refused where the
  access is constructed, naming the rule. An access that leaves its array is refused by `Program`, naming the access,
  the coordinate, the point and the shape, and saying that the shape is the extents of its axes when none was stated.
- **The update with the most words** is found without visiting the domain. Two components of one array agree on a
  dimension where they name the same axis always or never, and where they name different axes exactly when the two
  coordinates differ by the difference of their offsets: one constraint on the point, on both axes. The search visits
  the points whose coordinates lie in `0..constraints`, clipped at the extent, `constraints` counting per axis the
  constraints naming it, keeps the first with the most distinct words and stops when no two components share one. The
  check establishes the maximum: a point needing more words than any visited would, by moving each coordinate outside
  the range into it in turn, lose no agreement it has, the range holding more values than there are constraints
  forbidding one, and so would be visited too. A test compares it with a visit of every point on four hundred tiny
  declarations with offsets, and for every existing declaration it names the same words as before. (Corrected on
  review, 2026-12-27: the search first visited coordinates below the number of axes and windows near each offset
  difference, and the decision claimed every pattern of equal coordinates appeared among them. The review's example,
  `A[i]`, `A[j+3]`, `A[k+6]`, `A[m+9]`, is in fact visited, at `(9, 6, 3, 0)`, whenever the extents allow it; but
  `A[j+3]`, `A[i+2]`, `A[j+2]` over `i < 5`, `j < 1` agreed at every visited point and the search named three words
  where `i = 2` needs four, which a visit of tiny declarations found. The claim was false and the search was
  replaced rather than the claim weakened.)
- **What `analyze_io` names.** "an access with offsets (A)" for each array a statement reads through a shifted
  component; "several operands (C)" for more than two operands and "one operand (C)" for one; then "an update in
  place (A)", in the spec's order. The spec's list of features lacks "one operand"; the report keeps naming it, and
  the spec's list is to gain it. A function that accumulates lists its output and so has a third operand: the
  GEMM-shaped `C = f(A, B, C)` is therefore named as several operands, and the two-operand statement analysed as
  today is the assignment `C = f(A, B)`.
- **A statement reading its own array through another access**, the shape of LU's update, keeps today's treatment:
  a forward read unless `in_place` names the array, then a read of the completed version that the statement order
  refuses; that is ticket 05's.
- **Uses are counted per address.** `uses_of(word)` is the number of prescribed operand slots that read an address
  over the points of every statement, and `readers_of(word)` maps each reading statement to its share; `precedes`
  says which of two statements is declared first. Each is exact without a visit: per dimension, the one axis value
  whose coordinate plus offset is the address's index exists or not, and the product over dimensions is multiplied by
  the extents of the axes the access leaves free. Replay's `drop` asks `uses_of` whether a protected word is still
  needed, and an update in place waits, at its address, for the reads `readers_of` counts for the statements that
  precede it. They replace `readers_before` and the per-tensor count `uses_per_word` where offsets made both wrong,
  a volume over a size giving `0` for a filter's input; `uses_per_word` remains only as the uniform count of a tensor
  no access of which offsets, and is absent for any other. (Decided on review, 2026-12-27.)
- **Every address of a fresh array is written.** A produced array not updated in place must have every address of its
  stated shape written by some update, which makes every address a read names written or an input's; otherwise the
  declaration is refused, naming the address and the range the output access reaches. An array updated in place may
  keep addresses no update writes at their input value: `written(name)` gives the ranges a statement writes, a reader
  of such an address sees the input word, and replay's final check asks for the written addresses only. `producer`
  takes the output access's offsets off the address it is asked about and refuses an address no point writes; the
  fresh-array refusal replaces the late error that used to be raised there. `same_as` compares the arrays' shapes.
  (Decided on review, 2026-12-27.)
- **The controls.** `symm(n)`, since `e9154d4` named `symmetrized_product`, takes one extent, since `A[i,k]` with `A[k,j]` and `B[k,j]` with `B[i,k]` force one
  extent on `i`, `j` and `k` (the paper's `2M²N/√S` reads `M = N`); `st1(n, m)` binds `i` then `j`; the filter's
  function is `two_taps(k0, sample, k1, successor)` with the taps as scalar inputs named `k0` and `k1`, and
  `fixed_tap_filter(n)` takes `N`, the length of `I`, binding `i` to `N − 1`. The functions are named functions of
  scalars under `kernels/controls.py`, not lambdas, so a declaration's repr names them.
- **The GEMM tiler** refuses offsets and a function by name, beside its three-distinct-accesses check.
- **Glossary:** component, offset and function are entered; the README documents the general form, offsets, stated
  shapes and the three controls, and says that a kernel read as a tensor cannot be declared, naming §5.3's rule.

## Notes for the review

- The second checkbox repeats its assign rule in two sentences of the same meaning; both hold.
- "Any number of operand components" is read as one or more, as above.
- The decision "a two-operand statement without offsets, with or without a function, is analysed as today" can
  cover only an assignment: a function that reduces must list its output, which makes a third operand.
- `symm` cannot be declared at `M ≠ N` under the package's shape agreement; the solver stage should know that the
  paper's row does not state its arrays' extents. (Superseded the same day: the paper's row is the dense symmetric product, which the spec now says; this
  statement is renamed `symmetrized_product` and stays a control of several operands.)

## Review

The range `e14776c..901752b` was reviewed on 2026-12-27 on two axes, and the findings were
applied in `98770e9..1b68fe2`, six commits. Both reviewers re-derived the controls' counts from
the emitter and found them right, every pre-existing assertion unchanged and the module commands
identical; the defects were in generality the controls did not exercise:

1. **Replay took the accumulator's previous value from the last operand** when a statement
   without a function listed its output, computing wrong values for a declaration that
   `sources` and the emitter accepted. One predicate, `Statement.accumulates`, now decides what a
   statement reads, at `sources`, the graph, the emitter and replay; and a statement without a
   function no longer lists its output, listing it being how a statement with a function declares
   that it reads its own version.
2. **Uses of an address were a volume divided by a size**, giving zero for `y[i] = A[i] + A[i+1]`
   over four words, so replay's protection of a live word and its wait for earlier readers both
   failed with offsets. `Program.uses_of`, `readers_of` and `precedes` count exactly per address,
   and the per-reader count of ticket 02 is gone.
3. **A fresh array with addresses no update writes** was accepted and broke `sources`, replay and
   the report later; it is refused at declaration, while an array updated in place may leave
   addresses at their input value.
4. The positional form silently ignored a `function`; `left=` and `right=` beside `operands=`
   formed a third call form that worked by an accident of `dataclasses.replace` on one Python
   version; `same_as` ignored `shapes`; `offsets=None` was tolerated; one refusal was spelled two
   ways; an access was spelled without offsets in one place; a false sentence stood beside two
   true counts; several checks were repeated; three commit messages carried counts.
5. The search for the update with the most words missed a pattern (`A[j+3]`, `A[i+2]`, `A[j+2]`
   over `i < 5, j < 1` names three words where four are needed); it is replaced by a grid an
   exchange argument shows sufficient, checked on random tiny declarations.

The standards axis found the rule spelled four times and a predicate nothing called; the spec
axis demonstrated each wrong value and each raise. RI-TK's control was corrected in the same
range to read the same tensor twice, as the benchmark contract does; ticket 01's record says so.

**Confirmation read, 2026-12-27.** A fresh reader confirmed every finding above fixed by probe and
by run, and found one defect of substance: `compulsory` charged a read and a store for every
word, so on a declaration this ticket admits, an assignment in place with addresses left
unwritten, `analyze_io` claimed a floor of 19 above a traffic of 14 that its own candidate
replayed. `2f7f1d0` makes the floor exact for rectangular domains by the rule the spec now
states; the reader's cases are its tests, with floors 14, 8, 12, 6, 18 and 23, each below or
equal to the traffic replayed. One existing assertion changed with the reason: a tensor read
only in part is charged only the addresses read. `234aa48` moves the controls' capacity scan
from a slow test to `papers/notes/capacities_above_the_floor.py`. The reader also named four
commit messages, since reworded without a change of tree, and a point for ticket 05: a
statement reading its own in-place array through another access is accepted today and charged
version 0 only at unwritten addresses, which that ticket settles with the reads. Names in this
ticket's earlier text are those of the time: the control declared here as `symm` is
`symmetrized_product` since `e9154d4`, and `symm` is the dense symmetric product since
`aad073b`.

**Second confirmation read, 2026-12-27.** A fresh reader confirmed the floor by reading against the
spec's rule, by re-deriving the six cases with the statement order attaining each, and by run: no
candidate or fallback of 600 random accepted declarations undercuts the floor, on the 587 without
a self-read the floor is exact and attained, and every exported kernel's `compulsory` is
byte-identical at the commit before and after. It found nothing broken, and left four records
items, closed at closure: the spec's in-place sentence lacked the later read of an unwritten
address and the self-read's exception; two spec rows lagged the code; and `analyze_io` raises on
four kinds of accepted declaration, against "never an exception", which tickets 05 and 07 now
carry. The capacity program's `--replay` mode, which the reader ran, confirms the family's
selection at every capacity the test asserts.
