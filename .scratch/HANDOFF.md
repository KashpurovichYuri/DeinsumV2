# Handoff

## State of 2026-12-17, after the review of 07

Read this, then run `git status` and `git log --oneline -12`. It is a working
note. The rules are in [AGENTS.md](../AGENTS.md), the vocabulary in
[GLOSSARY.md](../GLOSSARY.md), and the plans in the [specs](specs/) and
[tickets](tickets/).

- `main` holds milestones 06 and 07 in the commits after `e567877`.
  `origin/main` is at `f2cf130`. The commits after it are not pushed, because
  an agent's process has no SSH agent, so the user pushes. If the development
  machine has not pulled since that push, it must first remove its untracked
  copies under `observed/`.
- **07 is built, reviewed and closed.** The review ran both axes on the range
  from `e567877`. [07/01](tickets/07-recomputation/01-replay-value-versions.md)
  is in `2178cb3`, `2c56fed` and `dcf406a`; [07/02](tickets/07-recomputation/02-hand-schedules.md)
  in `0cdc116`; [07/03](tickets/07-recomputation/03-phase-proofs.md) in
  `66adac4`, `4542927`, `29da222` and `970cc45`. The review's fixes are the
  seven commits from `a527576` to `0b460a5`. Each ticket names its evidence.
- **08 is next**, from [08/01](tickets/08-analyze-io/01-report-and-fallback.md),
  whose only blocker was that review. Its spec and tickets carry the review's
  amendments. The [decisions to accept](#decisions-to-accept-for-08) below are
  not made.
- **Tests.** From the repository root, `PYTHONPATH=src conda run -n
  deinsum-upstream-soap python -m unittest discover -s tests` passes 138 tests
  in about 53 seconds; `tests/test_cli.py` runs the three examples as
  subprocesses and `tests/test_exact.py` searches 291,784 states, and together
  they take most of that. The reproduction passes 67 tests (below).
- **Note 4** is in source only,
  [`papers/notes/recomputation.tex`](../papers/notes/recomputation.tex): this
  host has no TeX. The PDFs of notes 1–3 lag their sources.

### What the review of 07 changed

- **Three claims were wrong.** Theorem 3 of note 4 said the compulsory-traffic
  threshold is the same under every rule; it now states its premise, that each
  intermediate word has one reader, which `each_intermediate_feeds_one_consumer`
  checks on the declaration. A counterexample in `tests/test_exact.py` shows
  permission lowering a threshold from eleven words to ten where a word has two.
  The two phase counts that use a consumer's factors charged a destination
  created at step zero as a mark, which only a final output's store pays for;
  they are formed only for a consumer that writes a final output, and
  `phase_local_holds` refuses any other. A cover of all zero weights capped
  every budget at one update; `WorkCap` rejects it.
- **One claim rested on nothing and now rests on exhaustion.** MTTKRP at extents
  two keeps its threshold of eleven under the default rule: a search written
  without the package visits every permitted trace at compulsory traffic, finds
  none in ten words and one in eleven, which replays at traffic 20. No proof
  reaches MTTKRP, where each `x` has two readers.
- **Corrections of record.** `candidate_schedules` returns the spec's strategy
  names `reuse` and `recompute`; `phase_bound` states that its cap must reach
  the work; the glossary, the README and two module docstrings say what the
  code does; `box_updates` has its own tests; the six-word fusion witness is
  replayed once under both rules.
- **Declined at the review, unchanged:** the names of the two new private
  helpers, a small duplication across test modules, and a few lines past 100
  characters.

### What 07 found

Note 4, Part C, holds the table of the best schedule of each kind at each
capacity; `python -m deinsum mttkrp` prints it.

- **When making `x` again helps.** Among the schedules compared, one that
  makes `x` again first wins at `S=10`, loses at 11 and 12, and wins at every
  capacity tried from 13 up. With `w` held for one `(j,k)` step a 4×1 box needs
  seven words and is the best such schedule at `S=8` and `S=9`.
- **Fusion gains nothing.** Each `h` has one consumer: a repeated pass adds two
  updates and no read, and making `h` again after a split costs 24 transfers
  against 22 for storing and reloading it.
- **Three counts, three scopes.** At `S=8` the traffic of every trace that
  makes each `x` once is at least 2,498, of every permitted trace at least
  1,551. The count of 3,212 holds only while every consumed `x` is made in its
  consumer's counting phase; no compared schedule meets that premise.

## Queue

1. Push the commits after `f2cf130`, then pull on the development machine
   after removing its untracked `observed/` copies, if it has not pulled yet.
2. Compile note 4 and notes 1–3 where TeX is installed, and commit the PDFs.
3. Accept decisions 1 to 4 below before building 08/01 and 08/02; the others
   at their tickets.
4. Implement [08](specs/08-analyze-io.md) in ticket order: 08/01, 08/02,
   08/03, 08/04.

## Decisions to accept for 08

Each names the ticket that needs it. None is made.

1. **Counting candidates without numerical values** (08/01). The spec has
   `candidate_trace` count its candidates "by running the replay engine without
   numerical values". `replay` takes numerical inputs and 07 built no value-free
   entry point, by its own scope. Either the engine accepts absent values and
   counts, or a counter shares its code; either way both must agree on one
   trace's reads, writes, peak and executed updates.
2. **A span in the finite family** (08/02). The spec's finite parameter set
   must include a span per tensor, or the family cannot reproduce the winners
   of 07 at `S=8` and `S=9`, the 4×1 box with `w` held for one step. The span
   has no counterpart in the pinned estimator.
3. **The stopping criterion of the budget search** (08/02). The scan is linear
   in the budget and does not shorten as the extents grow: 0.08 seconds at 8⁴,
   22 at 64⁴ and 142 at 128⁴, while the best budgets stayed 22 and 19. A
   candidate, not proved in the repository: every later count is at most
   `(X − S) · W / (χ(X) − 1)`, since the cap is the floor of `χ` and
   `ceil(W/c) − 1` is at most `W/c`; this bound decreases past the continuous
   budget, because its derivative is negative from there on and keeps falling.
   In a scratch check it was already below the best count at the best budget
   for all three sizes and both counts, so the scan would end near 22. 08/02 is
   to prove it or choose another criterion and say why no better budget lies
   past its stop.
4. **A structured scope** (08/04). `PhaseBound.scope` is text. The report of 08
   should make each number one claim with scope, value, explanation and
   certificate; the proposed scope names the rule, the tensors made once, and
   any phase-local premise with its budget, so that a certificate can be
   checked against it.
5. **`within_step` of `box_updates`** (08/02). It is public and tested, and no
   schedule of the package uses it. Keep it as the documented way to nest the
   free axes within a step, or remove it until a schedule needs it.
6. **MTTKRP's threshold at general extents** (08/04). The exhaustion is at
   extents two only. Either attempt a proof that no permitted trace of
   compulsory traffic fits ten words at any extents, or state the threshold as
   the strict rule's in general and the same under both rules at extents two.

## Boundaries that stand

No `Strategy` class, no general move generator, no change to `Program`, no
public `Rule` class; the package stays standard-library only. General spilling
is out of scope: the emitter releases at group splits and by span, and
generates no eviction inside a group, which `replay` would accept in a hand
trace.

## Decisions of 07 that 08 inherits

- **One rule, one span.** `replay(..., recomputation=True)` takes `True`,
  `False` or a mapping, resolved once before the trace is consumed.
  `emit_moves_for_grouped_updates(..., hold=None)` takes one span per tensor
  and is the only residency policy; the hand-written moves of the box
  recompute are gone.
- **A bound says what it covers.** The compute-once count covers traces that
  make each projected intermediate once; the mixed count every legal trace;
  the local count is conditional and stays so until a trace or a family is
  proved to meet its premise. The two counts that use the factors need a
  final-output destination.
- **The fusion traces are orders.** `recompute_h_after_split` takes no rule
  keyword; its strict trace is the same order emitted under `False`.
- **Names.** `phase_bounds` returns every count a declaration supports; the
  work cap is `WorkCap` with `uncovered_axes`; the family compared is
  `candidate_schedules`, whose kinds are `reuse` and `recompute`.

## Environment and reproduction

- **Which Python.** A bare `python` on `head-newest` is 2.7: it fails the
  package's tests and writes `.pyc` files, which are ignored. `python3` is
  3.6. Use Python 3.10 or later; the pinned environment has one, on every
  node, and `conda run` does not forward stdin.
- Reproduction, [`repro/upstream-soap/`](../repro/upstream-soap/README.md):
  `conda run -n deinsum-upstream-soap python -m unittest discover -s . -t . -p
  'test_*.py'` from that directory passes 67 tests, in about half a minute.
  `environment.yml` builds that environment; another server may solve the same
  file differently, and every record names its versions, which `test_records.py`
  checks.
- Milestone 06: the records under `repro/upstream-soap/observed/` are verified
  captures, each from a clean harness tree at the pin. A capture is complete
  only from a clean tree: settle each capture's records (`git stash`, then
  commit) before the next. Capture on `host01` through Slurm
  (`srun -p RocmDesmos -w host01`); Git 2.56 is in the pinned environment
  because `host01` has none of its own. Upstream's own MATLAB reply was never
  observed: an open-solver reply is a labelled reference.
- Scratch, on `head-newest` only: `/tmp/opencode/deinsum-07-review/` holds the
  validated exhaustive search of the tiny MTTKRP threshold
  (`bfs_model.py`) and two faulty searches it replaced;
  `/tmp/opencode/deinsum-07-02/` holds the sweep to `S=256`.

## Design notes carried into 08

Settled in the specs: the rule is normalized once; legality and counting have
one implementation inside `replay`; order selection is separate from move
emission; the hand proofs of 07/03 are written so that derived covers feed the
same evaluation. `Program` keeps only the declaration and addressing, and 07
left it unchanged.

Directions agreed on 2026-12-13, with their state:

1. **Order to moves.** One module that turns an ordered update stream plus a
   capacity into moves, owning residency, release at statement boundaries,
   final stores and a structured infeasibility result. State: `box_updates`
   gives a legal order of a clipped box; the emitter gives the moves but
   ignores capacity; a trace that does not fit is `None` from
   `replay_candidates`. A generator that takes the capacity is 08's.
2. **The proof.** A module fed by facts about a set of updates, deriving
   covers from axis incidence, with the charge model as an explicit choice.
   State: `WorkCap` takes a cover's weights, `phase_bounds` checks fixed covers
   against the declaration and names each scope. Deriving the cover, a linear
   program, is 08/02.
3. **The declaration.** `Program` keeps only the declaration and addressing.
   Done, and unchanged.

Facts established in conversation and written nowhere else:

1. **A generic tile already works.** Clipped boxes of the free axes, with the
   reduction axis streamed outermost and fed through the emitter, reproduce
   `tile_gemm_output`'s traffic for GEMM (512 + 64 = 576 at 8³) with correct
   outputs, at peak 7 instead of 8. The box grouping alone fails at `S=8`.
2. **The README's planned weighted-sum example** (`h = A v`, then `score =
   h · w`, extents 2×3): statement order with release costs 16 transfers at
   peak 5. Its exact compulsory-traffic threshold is 4 words, so 12 is the
   true minimum at `S=5`.
3. **MTTKRP's consumer alone** (`Dom = ijk + jkl + il`) has its true optimum at
   `(X/3)^(3/2)` with intensity `√S/2`, on a family of tiles with `j` and `k`
   smaller than `i` and `l`. It is not the symmetric cube.
4. **Smallest regime where a phase bound exceeds compulsory traffic.** 3×3×3
   GEMM at `S=3`: 30 at `X=3S` and 39 at the strongest integer budget, `X=6`,
   against a compulsory 27. No test reaches it; the ticket 08/02 asks for one.
5. **A point's tuple follows the declared extent order.** Two programs that
   compare equal with `same_as` on reversed extent dictionaries cannot be
   compared point for point; the named schedules are tested on both orders.

The agreed plan with its decision table is in the repository,
[`.scratch/plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md`](plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md),
with the [review draft of 2026-12-15](plans/deinsum-review-2026-12-15.md) beside
it. Its ticket table is implemented by the specs and tickets, which win where
they differ. Earlier states of this note, with the decisions taken for 06 and
for 07's tickets, are in its history.
