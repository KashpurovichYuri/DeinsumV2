# 07: The report answers on every accepted declaration

**What to build:** Make `analyze_io` keep its contract on the declarations the model accepts and
the report cannot yet analyse: the compulsory floor with a reason, and a structured failure for a
candidate, never an exception. The first implementation's random census found four kinds of
accepted declaration on which the report raises; one is ticket 05's with the reads, the other
three are this ticket's.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the `analyze_io` row: "never an exception and never a term without a certificate".

**Blocked by:** [03 — Components with offsets and several operands](03-components-and-operands.md), which is closed.

**Status:** ready-for-agent

- [ ] A final output updated in place whose statement reduces and leaves addresses unwritten (for example `O[j+1] = Σᵢ A[i]·A[j]` with `O` of four words): `candidate()` raises `no update of O writes O[0]` from a box's grouping, through `producer`. The floor is right (9, replayed 9); the family's orders must either replay or answer `NoFit` or `Miss` with the limiting update named.
- [ ] A program with no input: `IndexError` in the report's joined name of an empty group. Either such a declaration is refused with a reason, or the report answers.
- [ ] A group with no pinned input entry: `ValueError` from an empty `max()` in the reference's recorded data. The reference then states no data for the group, as it does for a scalar output, and the report says so.
- [ ] Three docstrings say an in-place statement's first step reads or loads its accumulator without qualifying it for a statement that assigns, where the code is right and marks the output fresh: the emitter's, `trace_in_statement_order`'s and the analysis' list of features'. Say "where the statement accumulates".
- [ ] A random census of accepted declarations, as a program under `papers/notes/` with the census's seed and size stated, finds no declaration on which `analyze_io` raises; the three cases above are its first examples. Declarations with a self-read in place are excluded and named for ticket 05.
- [ ] A ruled consumer that leaves part of an intermediate unread, as `x[i,k] = A[i,k]` then `C[i,j] += x[i,k]·B[k,j]` over `k < i+1`: a supplied box makes each word of the intermediate once before its first reader, so a word no point reads is never made and `candidate()` raises `unfinished program` at every capacity from three up, where the rectangular analogue answers a `Candidate`. Either every prescribed update of the supplied statement is made somewhere in the order, or the refusal is a `NoFit` naming the word. Found by the review of 04's first round.
- [ ] Noticed by the confirmation read of 04: at a capacity no trace fits, the report's `lower_bound` is its strongest phase count, above the floor (`gemm(2,2,2)` at one word answers 21 against a floor of 12), as the base answers too. Judge whether a report should say the program is infeasible at that capacity instead of stating a bound no trace can attain.
- [ ] `tests/test_model.py`, `test_the_records_work_count_gives_the_pins_number_where_an_empty_range_tells_them_apart`, asserts a whole sentence of the explanation; reduce it to the phrases that carry the claim, as its sibling in `tests/test_controls.py` was.
- [ ] Every existing test passes; the three module commands print the same numbers.
