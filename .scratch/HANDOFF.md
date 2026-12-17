# Handoff

## State of 2026-12-17, after 07

Read this, then run `git status` and `git log --oneline -10`. It is a working
note. The rules are in [AGENTS.md](../AGENTS.md), the vocabulary in
[GLOSSARY.md](../GLOSSARY.md), and the plans in the [specs](specs/) and
[tickets](tickets/). The implementation plan of 07 is outside the repository;
its sections 8 and 9 record what changed after it was written.

- `main` holds milestone 07 in the commits after `e567877`, the last commit
  before its first and the base of the review range. `origin/main` is at
  `f2cf130`. The commits after it are not pushed, because an agent's process
  has no SSH agent, so the user pushes. If the development machine has not
  pulled since that push, it must first remove its untracked copies under
  `observed/`.
- **07 is built and not reviewed.** 07/01 is in `2178cb3`, `2c56fed` and
  `dcf406a`; 07/02 in `7485403`; 07/03 in `ed74098`, `178c1e3`, `82b1d96` and
  `0363f52`. Each [ticket](tickets/07-recomputation/) names its evidence. The
  one open clause is the review itself.
- **Tests.** From the repository root, `PYTHONPATH=src conda run -n
  deinsum-upstream-soap python -m unittest discover -s tests` passes 129
  tests, 79 before 07, in about 40 seconds; `tests/test_cli.py` runs the three
  examples as subprocesses and takes most of that. The reproduction passes 67
  tests (below).

### What the package does now

- **Replay under a rule.** `replay(program, inputs, capacity, trace,
  recomputation=True)`: `True`, `False` or a mapping are permissions, resolved
  once; `Replay.updates` counts executed points beside the prescribed
  `program.work`.
- **One residency rule.** `emit_moves_for_grouped_updates(program, groups,
  preload=(), *, recomputation=True, hold=None)`. `hold` maps a tensor to the
  axes that must keep their values between one use of a word and the next for
  it to stay resident; `hold=None` is the first-to-last-touch rule. In
  MTTKRP, `hold={"w": "jk"}` keeps each factor `w` for one `(j,k)` step, at
  the price of reading it once per step: a box of one column then needs
  `rows + 3` words.
- **Named orders.** `recompute_x_in_box(program, rows, columns, *, hold=None)`
  and `store_x_then_tile_u` for the MTTKRP path; `recompute_h_in_place` and
  `recompute_h_after_split` for fusion, which are orders and take no rule.
  `candidate_schedules` names the family that `python -m deinsum mttkrp`
  compares, each trace with the rule that accepts it; `replay_candidates`
  reports a trace that does not fit as `None`.
- **Bounds with their scope.** `WorkCap.from_weights` turns a fractional
  cover into a work cap with an exact integer floor and a continuous budget;
  `uncovered_axes` checks a cover against a statement. `phase_bound` is the
  one evaluation of a phase count and owns the search for the strongest
  integer budget. `phase_bounds(program, statement, capacity, budget=None)`
  reads the declaration and returns up to three `PhaseBound`s, each with the
  traces its `scope` covers. `phase_local_holds` tests a trace for the
  premise of the conditional one. `three_projection_bound` keeps its values
  and its default budget `3S`.
- **Note 4** is in source only, [`papers/notes/recomputation.tex`](../papers/notes/recomputation.tex): this host has no TeX. The PDFs of notes 1–3 lag their sources, which gained one sentence each.

### What 07 found

At all extents eight, the best schedule of each kind that fits, among those
compared, with the words it needs, beside the two bounds that cover every
capacity (note 4, Part C):

| `S` | best that repeats nothing | best that makes `x` again | bound, every trace | bound, each `x` made once |
|---|---|---|---|---|
| 8 | store `x`, tile `u` 2×2: 5,248 (7) | recompute 4×1, `w` per step: 5,312 (7) | 1,551 | 2,498 |
| 9 | tile `u` 3×2: 4,736 (9) | recompute 4×1: 5,312 (7) | 1,430 | 2,283 |
| 10 | tile `u` 3×2: 4,736 (9) | recompute 2×2: 4,416 (10) | 1,330 | 2,128 |
| 11 | tile `u` 4×2: 4,224 (11) | recompute 2×2: 4,416 (10) | 1,254 | 2,008 |
| 12 | tile `u` 4×2: 4,224 (11) | recompute 2×2: 4,416 (10) | 1,188 | 1,903 |
| 13 | tile `u` 4×2: 4,224 (11) | recompute 3×2: 3,840 (13) | 1,128 | 1,802 |
| 16 | tile `u` 4×3: 3,712 (16) | recompute 4×2: 3,264 (16) | 1,000 | 1,535 |
| 26 | tile `u` 4×4: 3,200 (21) | recompute 4×4: 2,240 (26) | 742 | 1,100 |

- **When making `x` again helps.** A recomputing schedule of this family wins
  at `S=10`, loses at 8, 9, 11 and 12, and wins at every capacity tried from
  13 up, executing 5,120 to 6,144 updates where 4,608 are prescribed. With the
  span on `w` a 4×1 box needs seven words, so it is the best recomputing
  schedule at 8 and 9; the hand policy it replaced needed eleven for it. The
  wider sweep of the scratch directory, to `S=256`, stands for boxes of two or
  more columns and is not printed.
- **Fusion gains nothing.** With one consumer per `h`, a repeated pass adds
  two updates and no read, and making `h` again after a split costs 24
  transfers against 22 for storing and reloading it.
- **Three counts, three scopes.** At `S=8` the traffic of every trace that
  makes each `x` once is at least 2,498 (best integer budget 22), of every
  permitted trace at least 1,551 (19). The count of 3,212 (19) holds only
  while every consumed `x` is made in its consumer's counting phase, and
  `phase_local_holds` fails that premise on both schedules that fit eight
  words, at budgets 19, 20 and 22. It is attached to no schedule.
- **The threshold does not depend on the rule.** At compulsory traffic no
  intermediate is stored or loaded, and deleting every pass before the last
  complete one leaves a strict trace of the same traffic and no larger peak
  (note 4, Theorem 3). A least traffic at any other capacity does not carry
  over. The README, `exact.py` and the glossary said otherwise before and are
  corrected.
- **Upstream's own terms agree with the turn.** Its recorded leading terms
  rate the fused group of MTTKRP worse than its two statements apart at
  `S=8` and better from about ten, where the first recomputing winner appears.

## Queue

1. Push the commits after `f2cf130`, then pull on the development machine
   after removing its untracked `observed/` copies, if it has not pulled yet.
2. Review the 07 commit range with `code-review`, from `e567877`, on the
   standards and the spec axis. At that review settle the points under *Open
   for the review of 07*.
3. Compile note 4 and notes 1–3 where TeX is installed, and commit the PDFs.
4. Implement [08](specs/08-analyze-io.md) in ticket order: 08/01, 08/02,
   08/03, 08/04.

## Open for the review of 07

- **Names that differ from the plan.** The plan's `consumer_phase_bound` is
  `phase_bounds`, which returns every count a declaration supports; the work
  cap is `WorkCap` in a new `covers.py`, with `uncovered_axes`; the span is
  `hold`; the family compared is `candidate_schedules`.
- **The plan's wording**, outside the repository, deferred by the user to this
  review: the recompute sentence of its section 4.3, its sentence that "`k`
  cannot be tiled ... wherever the block is placed", and the rows of its
  section 3 that were never aligned. Section 8 records the first two and
  section 9 the changes of 2026-12-17.
- **A scope is a string.** Whether the report of 08 makes each number one
  claim with scope, value, explanation and certificate is the second open
  question under *Design notes carried into 08*.
- **08's tickets**, to re-check at the review: 08/02 names the cutoff of the
  budget search, which is linear in the budget and too slow for a large
  symbolic query; the seam it feeds is `WorkCap` with `phase_bound`; and it
  asks for a small case where the phase term exceeds compulsory traffic, which
  is under *Design notes*, fact 4.

## Decisions taken on 2026-12-17 for the rest of 07

Answered by the user after the measurements, and applied in the commits
above.

- **One rule, a span per tensor.** The emitter's `hold` replaces the choice
  between two whole release policies and the hand-written moves of the box
  recompute. On the real code `hold=None` matched the committed emitter on 616
  traces under four spellings of the rule, and `hold={"w": "jk"}` matched the
  prototype on 36 combinations of box and extents. The plan's peaks for the
  rows of one column are corrected in its section 9.
- **The span has no counterpart upstream, and it helps 08.** In the pinned
  estimator nothing corresponds to a span: it fixes one tile length per
  dimension, marks the streamed one (`soap.py`, the choice of the streaming
  dimension) and has no rule for how long a word stays resident. For 08 one
  parameter replaces two policies and gives a determinate no-fit.
- **The fusion traces are orders.** `recompute_h_after_split` takes no rule
  keyword; the strict trace of the plan's test is the same order emitted under
  `False`.
- **A bound says what it covers.** The compute-once count is scoped to traces
  that make each product once; the mixed count to every trace; the local count
  is conditional and stays so until a trace or a family is proved to meet its
  premise.
- **Bounds at the capacities of the sweep** are printed by `python -m deinsum
  mttkrp` and tabulated in note 4, the question deferred from 07/02.
- **The upstream tile as a sequential trace** enters note 4 by count only: its
  box is `(2,2,2,2)` at `S=8`, its stream of `j` over the whole extent is out
  of reach under the ordered reduction, and the nearest legal order, the 2×2
  box that makes each product inside it, moves 4,416 words and needs 10, not
  the eight it was proposed for. The reproduction README marks the recomputing
  reading of that tile as an interpretation.
- **The threshold under both rules** is stated where it was denied, with the
  pruning proof in note 4.
- **Records.** Tickets 07/02 and 07/03 close as their work lands, and the
  status of the spec says built and awaiting review.

## Environment and reproduction

- **Which Python.** A bare `python` on `head-newest` is 2.7: it fails the
  package's tests and writes `.pyc` files, which are ignored. `python3` is
  3.6. Use Python 3.10 or later; the pinned environment has one, on every
  node, and `conda run` does not forward stdin.
- Reproduction, [`repro/upstream-soap/`](../repro/upstream-soap/README.md):
  `conda run -n deinsum-upstream-soap python -m unittest discover -s . -t . -p
  'test_*.py'` from that directory passes 67 tests, in about half a minute, on
  `head-newest` and on `host01`. They need SymPy, SciPy and Git, all in the
  pinned environment; one class of them captures the pinned upstream twice and
  is skipped without `build/dace`. `environment.yml` builds that environment
  from nothing: on this server, on 2026-12-16, a throwaway build reproduced
  the live one package for package and passed the tests. Three of its packages
  came from this server's default channels and not from the conda-forge the
  file names, so another server may solve the same file differently. The pip
  entries other than `astunparse` are unpinned; every record names their
  versions, which `test_records.py` checks.
- Milestone 06: the records under `repro/upstream-soap/observed/{gemm,fusion,mttkrp}-open/`
  are verified captures from `f1ae8da`, each attesting a clean harness tree and
  `build/dace` at the pin, naming the open solver as the responder of every
  exchange and hash seed 0. A capture is complete only from a clean tree, so
  capturing the examples separately settles each capture's records (`git
  stash`, then commit) before the next. Capture on `host01` through Slurm
  (`srun -p RocmDesmos -w host01`); Git 2.56 is in the pinned environment
  because `host01` has none of its own. Upstream's own MATLAB reply was never
  observed: an open-solver reply is a labelled reference.
- Scratch, on `head-newest` only: `/tmp/opencode/deinsum-07-02/` holds the
  prototype of the span and the sweep to `S=256`;
  `/tmp/opencode/deinsum-07-finish/` holds the two differential checks of the
  span against the committed emitter and the prototype, the scan of the
  budgets and the text of the SOAP paper.

## Decisions taken on 2026-12-15 for 06/04 and 07

Agreed in conversation and applied in closing 06 on 2026-12-15, when the
tickets were closed as written. The reviews of 2026-12-16 then corrected
tickets 01 to 04 against the records.

- **Where to capture.** `host01`, through `srun -p RocmDesmos -w host01`; the
  pinned environment runs there with the versions the host01 records name.
  `host01` has no `git`, and `head-newest` has it only at `/usr/bin/git`.
  Default: add conda-forge `git` to the pinned environment and to
  `environment.yml`, so the capture can attest both checkouts. Install it with
  `--freeze-installed` so the pinned versions stay. Done: Git 2.56.1, nothing
  pinned changed; `bootstrap.sh` runs Git inside the environment as well, and
  finds the host's when the environment has none. To take it out again,
  `conda remove -n deinsum-upstream-soap git` removes the twenty packages it
  brought, Git and the nineteen only it needed, as a dry run shows, and
  nothing that stays depends on them; then delete its line from
  `environment.yml`. Both scripts then need a Git on the host.
- **Which directories.** The three `observed/NAME-open` directories hold the
  records. Recapture into the same directories, so that one diff shows what a
  change altered. The records were recaptured five times; the last three differ
  from the one before only in the harness commit, the timestamps and the
  staging directory's name.
- **Clean tree.** No modified or staged tracked file, and no untracked file
  outside the capture's own output directory. Record both lists either way, so
  a reader can judge. A record that fails this is incomplete and exits
  non-zero. Consequence met in practice: a second capture into another tracked
  directory sees the first capture's records as modifications, so settle them
  with `git stash` before the next capture.
- **Verification.** A repeatable check among the reproduction's tests compares
  the committed records with the observed controls of spec 06. Done:
  `repro/upstream-soap/test_records.py`; it fails on the preliminary records.
- **Review of the closure.** `code-review` ran both axes three times on the 06
  range. Its findings on test discipline, module shape and the README are
  addressed in the commits of 2026-12-16 and in the tickets; one suggestion was
  declined, a stand-in shared between the doctest and the tests, because a
  doctest shows its own and the subprocess runner cannot import one; the second
  review accepted the reason.
- **Seams to test in 07.** `replay` under the rule; one normalized permission
  value that replay, the bound and the move generator all consult;
  `best_feasible_candidate_by_replay` under the rule; one exact phase evaluation
  (cover, charges, rule → bound) that 08/02 feeds derived covers. All built.
- **Context.** Each 07 ticket gets a fresh session with only its ticket, the
  spec and this note; review the 07 commit range from the last commit before
  the first 07 commit.

## Decisions taken on 2026-12-16 for 07/01 and 07/02

Applied in the 07 commits. Most were agreed in conversation; the recompute
order was identified against the plan's values on the user's suggestion, and
the strict emitter is the plan's own requirement.

- **Dead work.** For `x=a*b; y=x*c; dead=d*e` the plan expected
  `updates == 5` with `program.work == 4`; agreed: 4 and 3, and the plan's
  row was corrected.
- **Departures from the plan in 07/01**, approved: dropping an unsaved final
  output stays rejected; the README gains a `replay` row; the
  candidate-comparison tests live in `tests/test_schedules.py`. The plan's
  order of checks, residency before version, was kept.
- **Snapshot.** A rule mapping is read once, before the trace is consumed; a
  test edits it during consumption and sees no change in the decisions.
- **Recompute order.** One column at a time: the product, then that column's
  rows. It reproduces the plan's peaks and is the order of the first hand
  moves.
- **Strict emitter.** Under `False` the emitter's trace stays byte-identical
  to the one before 07.
- **Capacities.** The 8⁴ table shows `S = 8, 9, 10, 11, 12, 13, 16, 26`, in
  each the best schedule of each kind that fits.
- **Recompute, not remake.** The spec names its two strategies `reuse` and
  `recompute`, so the operation is `recompute_x_in_box` and the documents
  say recompute.
- **`replay_candidates`** stays public in `schedules.py`.
- **Publishing.** The tables are printed by `python -m deinsum mttkrp` and
  `fusion` and summarised in the README; note 4 takes the findings together
  with the bounds of 07/03.
- **Reference row.** It states that upstream's selection compares costs at
  `S=10000` and extents `100000`, and that its 20 budgeted words include
  `i*l`.
- **Message.** Under `False` a trace that deletes the point making an
  operand is rejected with `nonresident operand`; the earlier wording is not
  restored.

## Design notes carried into 08

Settled in the specs: the rule is normalized once; legality and counting have
one implementation inside `replay`; order selection is separate from move
emission; the hand proofs of 07/03 are written so that derived covers feed the
same evaluation. Two questions stay open for the review of 07:

- Whether `Program` keeps only the declaration and addressing, with boxes,
  projections and groups derived in the modules that use them. It does today,
  and 07 left it unchanged.
- Whether every number the report shows is one claim structure with scope,
  value, explanation and certificate. A `PhaseBound` carries a scope as text.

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

Also carried: general spilling is out of scope. The emitter releases at group
splits and by span, and generates no eviction inside a group, which `replay`
would accept in a hand trace.

The agreed plan with its decision table is in the repository,
[`.scratch/plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md`](plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md),
with the [review draft of 2026-12-15](plans/deinsum-review-2026-12-15.md) beside
it. Its ticket table is implemented by the specs and tickets, which win where
they differ. Earlier states of this note, to 2026-12-13, are in its history.
