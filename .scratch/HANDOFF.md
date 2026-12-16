# Handoff

## State of 2026-12-16, after 07/01 and the measured part of 07/02

Read this, then run `git status` and `git log --oneline -10`. It is a working
note. The rules are in [AGENTS.md](../AGENTS.md), the vocabulary in
[GLOSSARY.md](../GLOSSARY.md), and the plans in the [specs](specs/) and
[tickets](tickets/). The implementation plan for 07 is outside the
repository; where it and the tickets differ, the tickets win.

- `main` holds 07/01, the first part of 07/02 and this note in the commits
  after `e567877`. Nothing after `9c63457` is pushed: an agent's process has
  no SSH agent, so the user pushes before pulling anywhere else. The review
  range of 07 starts at `e567877`, the last commit before its first.
- **07/01 is done** in `2178cb3` and `2c56fed`, and its record is closed in
  `dcf406a`. `replay` takes `recomputation=True`, `False` or a mapping,
  resolves it once in `resolve_rule` and reports `Replay.updates`. Every
  value in the plan's section 3.3 is reproduced, and under `False` the old
  and the new replay agree on 156,892 traces.
- **07/02 is measured, not finished**; its code is in `e8fe8b5`. The emitter
  releases at a group split by whether the next touch is a read or a fresh
  definition and consults `resolve_rule`:
  `emit_moves_for_grouped_updates(..., recomputation=True)`. Under `False`
  its trace is byte-identical to the old one on 376 traces. Added:
  `box_updates`, `replay_candidates`,
  `recompute_x_in_box(..., moves="hand" | "emitter")` and
  `store_x_then_tile_u`. Not built: dedicated tests beyond four doctests,
  the two named fusion traces, the printed tables, the README rows.
- **Every value in the plan's section 4.4 is reproduced by the real code.**
  Its recompute sentence admits two readings. All products of a step first
  and then the updates gives peaks of 11 and 23 words for the 2×2 box at 2⁴
  and the 1×2 box at 8⁴; one column at a time, the product and then that
  column's rows, gives 12 and 22, the plan's values and all its other peaks.
  The code takes the second reading, which is also the order of the hand
  moves; the plan's section 8 records it.
- Package, `src/deinsum/`: 96 tests pass from the repository root with
  `PYTHONPATH=src conda run -n deinsum-upstream-soap python -m unittest
  discover -s tests`; 79 before 07. A bare `python` is 2.7 and `conda run`
  does not forward stdin.
- Scratch, on `head-newest` only: `/tmp/opencode/deinsum-07-02/` holds
  `measure.py` (every row of the plan's tables), `sweep.py` (the capacities
  below), `variants.py` (the two readings), `spans.py` (the span per tensor
  of question 1), `differential.py` (old against new emitter under `False`)
  and `kblock.py`; the `deinsum-07-01-*.py` files belong to 07/01. The plan's prototype script is not on this machine.

The four boxes of the ticket stand as follows. (1) The tables are measured
against the direct contraction, at 2⁴ for `S=10,11` and at 8⁴ for `S=8`, but
not printed or tested. (2) The order with a width-one `k` block outside and
`j` inside visits steps 0, 2, 1, 3 at `J=K=2` and is rejected at
`u(0,1,0,0)` under both rules; the box order is the legal alternative, with
a proper subtile at 2⁴ and a clipped 2×4 box at `(5,3,4,6)`: 390 reads, 30
writes, 576 updates, 16 words. (3) The emitter is changed; a split followed
by a read of `x` against one followed by a fresh definition of `x` is
neither measured nor tested. (4) The five fusion rows are measured; their
traces have no names yet.

### When making `x` again helps

The `S=8` table alone reads as if recomputing never helped at eight: storing
`x` and tiling `u` moves 5,248 words and the two recomputing schedules that
fit 6,464 and 6,720. That holds for one capacity. The 06 record measured no
traffic. Upstream's estimator selected the fused group by comparing, at the
consumer's node, the consumer alone with the fused group: it puts `S` to
10000 and each extent to 100000 and keeps the larger group unless 1.2 times
the smaller's cost is below the larger's (`compare_st` in the pinned
`utils.py`, called from `calculate_IO_of_SDG`). At `S=8` its own leading
terms rate the fused group slightly worse: `3N⁴/S^(2/3) = 3,072` against
`N³/S + 2N⁴/√S = 2,960` for the two groups separately; they cross near
`S = (3/2)⁶ ≈ 11.4`.

The best fitting schedule of each kind at 8⁴ turns about there (`sweep.py`:
8×8 boxes in both move policies, the stored-`x` tiles and the rank slabs;
traffic, then the words it needs):

| `S` | best that repeats nothing | best that recomputes `x` |
|---|---|---|
| 8 | store `x`, tile `u` 2×2: 5,248 (7) | recompute in 2×1, hand: 6,464 (7) |
| 9 | tile `u` 3×2: 4,736 (9) | recompute in 3×1, hand: 5,888 (9) |
| 10 | tile `u` 3×2: 4,736 (9) | recompute in 2×2, hand: 4,416 (10) |
| 11–12 | tile `u` 4×2: 4,224 (11) | recompute in 2×2, hand: 4,416 (10) |
| 13–14 | tile `u` 4×2: 4,224 (11) | recompute in 3×2, hand: 3,840 (13) |
| 16–20 | tile `u` 4×3: 3,712 (16) | recompute in 4×2, hand: 3,264 (16) |
| 22–24 | tile `u` 4×4: 3,200 (21) | recompute in 4×3, hand: 2,752 (21) |
| 26 | tile `u` 4×4: 3,200 (21) | recompute in 4×4, hand: 2,240 (26) |
| 28–32 | recompute in 8×2, hand: 2,688 (28) | recompute in 4×4, hand: 2,240 (26) |
| 64 | recompute in 8×4, hand: 1,664 (46) | recompute in 4×4, emitter: 1,344 (57) |
| 256 | rank slab 8: 704 (145) | recompute in 8×8: 704 (145) |

- A schedule that recomputes `x` wins at `S=10` and at every capacity tried
  from 13 to 128, and at none of 8, 9, 11 and 12; from 256 the two coincide
  at 704, the compulsory traffic. It needs
  `rows·columns + rows + columns + 2` words where the stored-`x` tile needs
  `rows·columns + columns + 1`, so at equal capacity its box is smaller: 2×1
  against 2×2 at `S=8`.
- Decided: the 8⁴ table of the ticket shows `S = 8, 9, 10, 11, 12, 13, 16, 26`,
  in each the best schedule of each kind that fits, with the box named.
- From `S=28` the best schedule that repeats nothing is itself the fused
  order, each product made once for all rows. Fusion needs no repetition to
  beat storing `x`.
- These are hand families, not optima. The bounds at the same capacities
  come with 07/03; at `S=8` they are 2,498 when `x` is computed once and
  1,551 for every permitted trace, far below both schedules.

**Departure from the upstream tile.** The recorded tile streams `j` and
tiles `i`, `k` and `l` to 2. The pinned estimator fixes those sizes and the
streamed dimension, which it chooses among the reduction dimensions by
largest tile, first on ties; it generates no loop nest from them. Under the
ordered reduction an output takes its `k` steps inside each `j`, so a
contiguous segment of a legal trace that keeps `k` inside one block touches
at most one `j` per output word: the recorded stream of `j` over the whole
extent is out of reach, and a phase is limited in `j` and exhausts `k`, the
reverse of the record. Both dimensions have tile `S^(1/3)`, so the box is
the same by count, (2, 2, 2, 2): 16 updates on 20 budgeted words, a budget
that holds only with `i·l` (8 + 4 + 4 + 4), as the recorded request has it
and the paper's printed constraint does not. As a sequential trace that box
moves 4,416 words and needs 10, so it does not fit the `S=8` it was proposed
for.

## State of 2026-12-16 after 06: the reproduction

The plans are [07 — recomputation](specs/07-recomputation.md) and
[08 — automatic analysis](specs/08-analyze-io.md), each with its tickets.
The rules are in [AGENTS.md](../AGENTS.md), the vocabulary in
[GLOSSARY.md](../GLOSSARY.md), and what milestone 06 established in
[its findings](specs/06-upstream-soap.md#findings-and-what-we-reuse).

- `main` holds specs 06–08, their tickets, this note and the
  [agreed plan](plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md)
  with its [review draft](plans/deinsum-review-2026-12-15.md). Milestone 06 is
  closed and reviewed three times: harness commit `f1ae8da` produced the
  three verified `host01` records, committed in `e53732c` together with
  `test_records.py`, which holds them to the spec's observations. The commits
  after `9c63457` are not pushed: an agent's process has no SSH agent, so the
  user pushes them before pulling anywhere else. They were reworded to the
  [commit message rules](../AGENTS.md) first, which changed their names, so
  the records were recaptured from the new tip.
- Implementation runs on the server, in the clone that has `build/` and the
  `deinsum-upstream-soap` environment. That clone is on the shared home: its
  records name `/mnt/beegfs/home/kashpur/DeinsumV2`, which `head-newest` sees
  too. Capture on `host01` through Slurm (`srun -p RocmDesmos -w host01`).
  Git 2.56 is in the pinned environment because `host01` has none of its own;
  the README says how to take it out again. `/tmp/opencode` is local to
  `head-newest`, not visible there. `head-newest` has no TeX; note 4 is
  written in source only for now.
- **Which Python.** A bare `python` on `head-newest` is 2.7: it fails the
  package's tests and writes `.pyc` files, which are now ignored. Use Python
  3.10 or later; the pinned environment has one, on every node.
- Package, `src/deinsum/`: 96 tests pass (79 before 07) from the repository
  root with
  `PYTHONPATH=src conda run -n deinsum-upstream-soap python -m unittest discover -s tests`,
  or with any Python 3.10 or later after `python -m pip install -e .`.
- Reproduction, [`repro/upstream-soap/`](../repro/upstream-soap/README.md):
  67 tests pass with `conda run -n deinsum-upstream-soap python -m unittest
  discover -s . -t . -p 'test_*.py'` from that directory, in about half a
  minute, on `head-newest` and on `host01`. They need SymPy, SciPy and Git,
  all in the pinned environment; one class of them captures the pinned
  upstream twice and is skipped without `build/dace`. `environment.yml`
  builds that environment from nothing: on this server, on 2026-12-16, a
  throwaway build reproduced the live one package for package, the same 66
  at the same builds, and passed the tests. Three of them (`libcurl`,
  `libkrb5`, `libnghttp2`) come from `pkgs/main`: `conda env create` adds the
  channels of this server's condarc files, `pkgs/main` and `pkgs/r`, to the
  conda-forge that `environment.yml` names, and conda's default
  `channel_priority: flexible` lets it choose from either, so `conda list`
  prints them without a channel. Under strict channel priority a dry run of
  the same file takes `libcurl` and `libnghttp2` from conda-forge and needs
  no `libkrb5`; another server may solve it so as well. The pip entries
  other than `astunparse` are unpinned; every record names their versions,
  which `test_records.py` checks.
- Milestone 06: the records under `repro/upstream-soap/observed/{gemm,fusion,mttkrp}-open/`
  are verified captures from `f1ae8da`, each attesting a clean harness tree and
  `build/dace` at the pin, naming the open solver as the responder of every
  exchange, the variables each reply assigned and hash seed 0, which `run.sh`
  fixes so that two captures of one commit differ only in `started`,
  `finished`, the output directory and, inside the repository, the staging
  directory's name. A capture is complete only from a clean tree, so capturing
  the examples separately settles each capture's records (`git stash`, then
  commit) before the next.
  The development machine still holds untracked copies of the same names
  (`observed/{gemm,fusion,mttkrp}-open/`, `observed/summary.md`); remove them
  before pulling, or the pull stops on files of the same names.
- Upstream's own MATLAB reply was never observed. An open-solver reply is a
  labelled reference.

## Queue

1. Push, then pull on the development machine after removing its untracked
   `observed/` copies.
2. Finish [07/02](tickets/07-recomputation/02-hand-schedules.md) from the
   state above: the tests, the named fusion traces, the printed tables and
   the README rows. Each open question below has a default.
3. [07/03](tickets/07-recomputation/03-phase-proofs.md), with bounds at the
   capacities of the sweep.
4. Review the 07 commit range with `code-review`, from `e567877`. At that
   review, re-check the tickets of [08](specs/08-analyze-io.md), then
   implement 08/01 to 08/04.

## Questions for the user

Three await an answer. Each carries what the discussion added.

**Finishing 07/02**

1. How long a word stays resident should be one rule with a span per tensor,
   not a choice between two whole policies. The prototype is `spans.py` in
   the scratch directory: `emit_moves_for_grouped_updates(..., hold=None)`,
   where `hold` maps a tensor to the axes that must keep their values
   between one use of a word and the next for it to stay resident. With
   `hold=None` the trace is the emitter's, on 18 combinations of box and
   extents. The hand-written schedule is that rule with `hold={"w": "jk"}`:
   the same trace as with a span for every tensor, the same transfers, and
   a peak lower by `rows − 1` words in a box of one column (4 against 5 for
   1×1, 5 against 7 for 2×1), because each `t` is then loaded at its first
   use and released after its only one. A mix is a value of the same
   parameter: `{"v": "jk"}` with `w` held to the end of the box moves 6,400
   words in 12 at 8⁴ for 2×1, between the two. Proposed: adopt it; drop the
   hand-written function and the `moves` keyword, so that
   `recompute_x_in_box(program, rows, columns, *, hold=None)`; and correct
   the plan's peaks for its two rows of one column. Not expressible yet: a
   span over a block of an axis, such as `w` held across three `j`. No span
   is searched for, which the spec leaves out.
2. For the fusion rows to be reproducible by name, `kernels/fusion.py` gains
   two traces, which are two orders and not two move policies:
   `recompute_h_in_place`, the order of `consume_each_h` with the steps of
   `h(0,0)` run twice while the operands are resident, and
   `recompute_h_after_split`, all of `h` in one group and then each `h`
   again before its consumer. The first exists today only inside one test of
   07/01, which was its only caller then. Default: add both under these
   names, so that both say recompute, as the spec does.
4. The plan labels the 2×1 and 2×2 recompute rows at 2⁴ "default rule", but
   one row block covers all rows there, so they repeat nothing and replay
   accepts them under `False`. The column should be headed "Legal under" and
   say which rules accept the trace: "every rule" for one that repeats
   nothing, since `False`, `True` and every mapping accept it; and "the
   default rule, or one permitting `x`" for one that repeats, since a
   mapping that permits `x` accepts it as well as the default rule. "Default
   alone", proposed first, was wrong for that reason. The column of the
   updates shows the repeated work. Default: so.

**Deferred by the user**, with when to visit each

- The wording of the plan file: its section 4.3 recompute sentence (one
  column at a time), its sentence that "`k` cannot be tiled ... wherever the
  block is placed", and the section 3 rows of 07/01 that were never aligned.
  Section 8 of the plan records all three. Visit at the review of 07 or when
  the plan is next revised.
- For 07/03: bounds at the capacities of the sweep, and note 4's use of the
  upstream tile as a sequential trace. Visit when 07/03 starts, and record
  the answer in its ticket.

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
- **Which directories.** The three `observed/NAME-open` directories already hold
  the preliminary host01 records, committed in `fa5163e`. Recapture into the
  same directories, so that one diff shows what the recorder fix and the
  attestation changed. Done: compared key by key. Against `fa5163e` the first
  recapture, from `78ff0c0`, differs by what the recorder changes added to
  the solves, by the new `provenance` and `invocation` entries, by what
  `environment` and `dace_source` came to hold and by the timestamps, and in
  fusion and mttkrp besides in the order upstream prints sets. The second,
  from `2a9be02`, differed from the first in the harness commit, the seed,
  the timestamps, the staging directory's name and that order, which followed
  Python's hash seed in the first; `run.sh` now fixes the seed. The third, the
  fourth and the fifth each differ from the one before only in the harness
  commit, the timestamps and the staging directory's name.
- **Clean tree.** No modified or staged tracked file, and no untracked file
  outside the capture's own output directory. Record both lists either way, so
  a reader can judge. A record that fails this is incomplete and exits
  non-zero. Consequence met in practice: a second capture into another tracked
  directory sees the first capture's records as modifications, so settle them
  with `git stash` before the next capture.
- **Verification.** A repeatable check among the reproduction's tests compares
  the committed records with the observed controls of spec 06. Done:
  `repro/upstream-soap/test_records.py`; it fails on the preliminary records.
- **Review of the closure.** `code-review` ran both axes on `9c63457..c79ebf2`
  before the recapture. Its findings on test discipline, module shape and the
  README are addressed in `2a9be02`, its spec findings in the ticket set; one
  suggestion was declined, a stand-in shared between the doctest and the tests,
  because a doctest shows its own and the subprocess runner cannot import one.
  A second `code-review` on `c79ebf2..c059ab2` found no hard violation, seven
  judgement calls on the harness and three sentences in this note and the
  tickets that were wrong or too strong. `6dac762`, `f5f37c1` and the tickets
  address them; the second review accepted the reason for declining the
  stand-in. A third, on `c059ab2..9d61ff1`, found no hard violation either,
  six judgement calls on the harness and its tests and five wording nits in
  the README, this note and the tickets; `fc990ca`, `3a6af1e` and the tickets
  address them.
- **Note 4.** Written in source only; no PDF and no TeX installation now.
- **Seams to test in 07.** `replay` under the rule; one normalized permission
  value that replay, the bound and the move generator all consult;
  `best_feasible_candidate_by_replay` under the rule; one exact phase evaluation
  (cover, charges, rule → bound) that 08/02 feeds derived covers.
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
  rows. It reproduces the plan's peaks and is the order of the hand moves.
- **Strict emitter.** Under `False` the emitter's trace stays byte-identical
  to the one before 07.
- **Capacities.** The 8⁴ table shows `S = 8, 9, 10, 11, 12, 13, 16, 26`, in
  each the best schedule of each kind that fits.
- **Recompute, not remake.** The spec names its two strategies `reuse` and
  `recompute`, so the operation is `recompute_x_in_box` and the documents
  say recompute.
- **`replay_candidates`** stays public in `schedules.py`; section 4.2 of the
  plan names it.
- **Prototype.** Retired. Every value it gave is reproduced by the real
  code, and it is not on this machine.
- **Records.** A ticket closes as its work lands: 07/01 is closed, and the
  status of 07/02 points here.
- **Where, and under what subject.** The remainder of 07/02 is finished in
  the session that measured it, after a compaction, and takes the plan's
  second subject, `Compare hand schedules under both rules`.
- **Publishing.** The tables are printed by `python -m deinsum mttkrp` and
  `fusion` and summarised in the README; note 4 takes the findings together
  with the bounds of 07/03.
- **Rows at 2⁴.** The table includes hand 1×1 and hand 2×2 beside the rows
  the plan lists.
- **Reference row.** It states that upstream's selection compares costs at
  `S=10000` and extents `100000`, and that its 20 budgeted words include
  `i·l`.
- **Message.** Under `False` a trace that deletes the point making an
  operand is rejected with `nonresident operand`, as the closure of 07/01
  records; the earlier wording is not restored.

## Design notes carried into 08

Settled in the specs: the rule is normalized once; legality and counting have
one implementation inside `replay`; order selection is separate from move
emission; the hand proofs of 07/03 are written so that derived covers feed the
same evaluation. Two questions stay open for the review of 07:

- Whether `Program` keeps only the declaration and addressing, with boxes,
  projections and groups derived in the modules that use them.
- Whether every number the report shows is one claim structure with scope,
  value, explanation and certificate.

The agreed plan with its decision table is in the repository,
[`.scratch/plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md`](plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md),
with the [review draft of 2026-12-15](plans/deinsum-review-2026-12-15.md) beside
it. Its ticket table is implemented by the specs and tickets, which win where
they differ.

## Appendix: source material for research note 4 (ticket 07/03)

Written 2026-12-14 and checked against the server records. Publish it as part
of note 4, then delete this appendix.

### A. The cover problem is SOAP's solver problem

**Problem posed** (upstream's request `"<Dom>;<H>"`). Maximize the work
$H(v)=\prod_a v_a^{h_a}$ over tile lengths $v_a\ge 1$ subject to the required
data $\sum_m y_m \le X$, where $y_m=c_m\prod_a v_a^{E_{ma}}$ is the size of
the projection of the tile on its $m$-th access and $E_{ma}=1$ when that
access depends on axis $a$. For dense contractions $h_a=1$ and $c_m=1$.

**Cover.** A cover is a vector $w\ge 0$ with $\sum_m w_m E_{ma}\ge h_a$ for
every axis. Its weight is $\alpha=\sum_m w_m$. The cover problem minimizes
$\alpha$. It is a linear program with a 0/1 matrix and an integer right-hand
side, so its optima are small rationals.

1. *Every cover bounds every tile.*
   $\prod_m y_m^{w_m}=\prod_m c_m^{w_m}\prod_a v_a^{\sum_m w_mE_{ma}}
   \ge\prod_m c_m^{w_m}H(v)$, so $H(v)\le\prod_m(y_m/c_m)^{w_m}$. Weighted
   AM–GM on the $y_m$ with weights $w_m/\alpha$ gives
   $\prod_m y_m^{w_m}\le\prod_m(w_mX/\alpha)^{w_m}$ because $\sum_m y_m\le X$.
   Hence $H(v)\le\chi_w(X)=\prod_m\bigl(w_mX/(\alpha c_m)\bigr)^{w_m}$.
2. *The cover's own tile attains it.* If lengths $v_a\ge1$ solve
   $y_m=w_mX/\alpha$ and every axis with $v_a>1$ is covered exactly, the tile
   is feasible and both inequalities are equalities. So the maximum work is
   $\chi_w(X)=CX^{\alpha}$ with $C=\prod_m\bigl(w_m/(\alpha c_m)\bigr)^{w_m}$.
   When several covers have the least weight, any of them whose equations
   have such a solution gives the exact maximum.
3. *KKT is the cover.* At a maximizer with the budget tight and $v_a>1$,
   stationarity gives $h_a=\lambda\sum_m y_mE_{ma}$. So $w_m:=\lambda y_m$ is
   a tight cover, $\lambda=\alpha/X$ and $y_m=w_mX/\alpha$. The multipliers
   that MATLAB's `MaxRho.m` solves for are the cover weights scaled by
   $\alpha/X$.

**Budget.** With $H^*(X)=CX^{\alpha}$, the intensity $H^*(X)/(X-S)$ is least
at $X=\alpha S/(\alpha-1)$ for $\alpha>1$. For $\alpha=1$ it decreases to $C$
as $X\to\infty$: upstream's `constant_intensity` direct return.

**Exact floors.** With rational $\alpha$ the floor of $CX^{\alpha}$ is found
by integer arithmetic. For MTTKRP $f(X)^3=4X^5/3125$ and $g(X)^2=X^3/27$. In
floating point $\lfloor f(20)\rfloor$ comes out as 15; the exact value is 16.

**Every upstream answer follows by hand.**

| Request | Cover | $\alpha$ | Maximum work | Budget | Intensity |
|---|---|---|---|---|---|
| `i*j + i*k + j*k; i*j*k` (GEMM) | (1/2, 1/2, 1/2) | 3/2 | $(X/3)^{3/2}$ | $3S$ | $\sqrt{S}/2$ |
| `i*j*k + i*j; i*j*k` (fusion, `h`) | (1, 0) | 1 | $X$ | none | 1 |
| `i*j + i + j; i*j` (fusion, `y`) | (1, 0, 0) | 1 | $X$ | none | 1 |
| `j*l + k*l; j*k*l` (MTTKRP, `x`) | (1, 1) | 2 | $(X/2)^2$ | $2S$ | $S$ |
| `i*j*k + j*k*l + i*l; i*j*k*l` (MTTKRP, `u`) | (1/2, 1/2, 1/2) | 3/2 | $(X/3)^{3/2}$ | $3S$ | $\sqrt{S}/2$ |
| `i*j*k + i*l + j*l + k*l; i*j*k*l` (fused) | (2/3, 1/3, 1/3, 1/3) | 5/3 | $(2X/5)^{2/3}(X/5)$ | $5S/2$ | $S^{2/3}/3$ |

Replayable with `repro/upstream-soap/open_solver.py`, whose exact cover is
compared there with a numerical solve of the same problem.

## Historical handoff — 2026-12-13

Kept for the record and superseded for planning: the server runs it predicts
have been made, and its "07" is today's milestone 08.

State of 2026-12-13, written before a context compaction. Read this, then run
`git status` and `git log --oneline -8`. It is a working note. The rules are in
[AGENTS.md](../AGENTS.md), the vocabulary in [GLOSSARY.md](../GLOSSARY.md), and
the plans in the [specs](specs/) and [tickets](tickets/).

### Objective

Deinsum's method with a fresh API: an automatic, checkable I/O analysis for
tensor contractions, where every claim comes as a lower bound, an executable
schedule and an independent replay. The interface should be clear, convenient,
maintainable and extendable.

The strict rules of the installed package (a fixed reduction order, no
reassociation, no recomputation) describe the current verified mode. They are
not a permanent restriction. A relaxed mode, such as choosing a contraction
path with opt_einsum, may be added as an option.

**Current milestone: 06**, reproduce the pinned upstream SOAP analysis on GEMM,
fusion and MTTKRP, before the general `analyze_io` of
[analysis spec (now 08)](specs/08-analyze-io.md).

### State

- `main` is two commits ahead of `origin/main`. `d3e30c0` and `6ea5e70` are
  **not pushed**. The remote server clones from GitHub, so push before the run
  there: it needs the hardened capture.
- Package, `src/deinsum/`: 79 tests pass with
  `python -m unittest discover -s tests`, after `python -m pip install -e .`
  or with `PYTHONPATH=src`.
- Reproduction, [`repro/upstream-soap/`](../repro/upstream-soap/README.md):
  25 tests pass with `python -m unittest discover -s . -t . -p 'test_*.py'`
  from that directory. They need SymPy and SciPy.
- [Ticket 06/01](tickets/06-upstream-soap/01-gemm.md): the real pinned DaCe
  ran for **GEMM only, on the development machine**, with the open solver. The
  record was under `repro/upstream-soap/observed/local-gemm-open/` until it was
  retired on 2026-12-15; the committed `observed/gemm-open/` supersedes it.
- Outstanding: the run from a clean clone on the remote server, for all three
  examples. The user starts it there and passes `observed/` back.
- Fusion and MTTKRP have never been run against the real upstream source.

### Decisions taken

| Decision | Reason |
|---|---|
| The solver is a seam, open by default | No MATLAB. `capture.py --solver` takes `open`, `cache=PATH` or `upstream`. |
| An open-solver reply is a labelled reference | Spec 06 counts only upstream's own solver as an observation of that step. |
| General spilling is deferred | 07/01 releases live words at statement boundaries. Eviction inside a group is out of scope. |
| 07 takes the strongest integer budget | The phase argument holds for every integer `X > S`. GEMM 8³ at `S = 8`: 374 at `X = 19`, against 368 at `X = 3S`. MTTKRP joint proof: 2,498 at `X = 22`, against 2,464. |
| Axis labels bind per access | Accesses of one tensor may use different labels but must agree on its ordered shape, as in einsum. `ik,kj->ij` on one square matrix is a legal program. |
| The reproduction does not run in the development environment | The user wants it on a remote server. Another agent made a local preflight anyway, in a temporary harness under `/tmp/opencode`. |
| Third-party PDFs stay out of the repository | `papers/gpt/` and `papers/z-ai/` are ignored by git. |

### Architecture direction for milestone 07

Agreed with the user, presented only. None of it is implemented.

1. **Order to moves.** `emit_moves_for_grouped_updates` ignores capacity, and
   `tile_gemm_output` emits its own moves. Direction: one module that turns an
   ordered update stream plus a capacity into moves, owning residency, release
   at statement boundaries, final stores and a structured infeasibility result.
   Orders stay outside. The user agreed to explore this one first.
2. **The proof.** `three_projection_bound` takes a statement name, one
   three-projection cover and a caller's budget. Direction: a module fed by
   facts about a set of updates, deriving covers from axis incidence, with the
   charge model (which words a phase pays for) as an explicit choice.
3. **The declaration.** `Program` has no clipped-box enumeration and no
   projection size per access for a box. Direction: keep such derived facts on
   `Program`.

### Facts established in conversation and not written elsewhere

1. **A generic tile already works.** Clipped boxes of the free axes, with the
   reduction axis streamed outermost and fed through the existing emitter,
   reproduce `tile_gemm_output`'s traffic for GEMM (512 + 64 = 576 at 8³) with
   correct outputs, at peak 7 instead of 8. The box grouping alone fails at
   `S = 8`. The traversal is the substance of ticket 07/02.
2. **The README's planned weighted-sum example** (`h = A v`, then
   `score = h · w`, extents 2×3): statement order with release costs 16
   transfers at peak 5. Its exact compulsory-traffic threshold is 4 words, so
   12 is the true minimum at `S = 5`.
3. **MTTKRP's consumer alone** (`Dom = ijk + jkl + il`) has its true optimum at
   `(X/3)^(3/2)` with intensity `√S/2`, on a family of tiles with `j` and `k`
   smaller than `i` and `l`. It is not the symmetric cube.
4. **Smallest non-vacuous test of the bound.** 3×3×3 GEMM at `S = 3`: the bound
   is 30 against a compulsory 27. No test reaches that regime today.
5. **A point's tuple follows the declared extent order.** Two programs that
   compare equal with `same_as` on reversed extent dictionaries cannot be
   compared point for point.
6. **The recorder reports `variables` as it was before the solve.** The GEMM
   record shows this: the first solve lists no variables although it reached
   the solver. No evidence is lost, because each reply names the variables.
   Fix: add `variables` to `RESULT` in `recorder.py`.

### Predictions for the remote run

These come from reading the pinned source. The run decides. Where the record
disagrees, the record is right and this section should be replaced.

What the real GEMM run taught, so expect it for the others: `Dom_size` and
`H_size` are in iteration variables, `V` is in the extent symbols `S0, S1, …`,
and `Q = V / rhoOpts`.

**Fusion** (`ijk,k,j->i`), with sample extents where `k` exceeds `2*i` and `j`
is below `k`:

| Group | `Dom_size` | `H_size` | Branch | Solver request |
|---|---|---|---|---|
| `h` alone | `i*j + i*j*k` | `i*j*k` | constant intensity, ρ = 1 | none |
| `y` alone | `i + i*j + j` | `i*j` | constant intensity, ρ = 1 | none |
| `h` and `y` fused | `i*j*k` | `i*j*k` | constant intensity | none |

- No group asks a solver for fusion.
- The first attempt, at equal extents, should record a different program: the
  outer product `v*w` first, then its contraction with `T`.
- Expected selection, from reading upstream's `compare_st`: the two statements
  **separately**, not the fused group. It prefers a group whose cost is far
  below the larger group's, and `y` alone costs ∝ `I·J` against ∝ `I·J·K`.

**MTTKRP** (`ijk,jl,kl->il`):

| Group | `Dom_size` | Branch | Open solver's answer |
|---|---|---|---|
| `x` alone | `j*l + k*l` | solver | tiles `X/2, X/2, 1`; `X = 2S`; ρ = `S` |
| `u` alone | `i*j*k + j*k*l + i*l` | solver | `X = 3S`; ρ = `√S/2` |
| `x` and `u` fused | `i*j*k + i*l + j*l + k*l` | solver | `I = J = K = (2X/5)^(1/3)`, `L = (2X/5)^(2/3)/2`; `X = 5S/2`; ρ = `S^(2/3)/3` |

- The fused row is the four-projection relaxation of
  [note 3](../papers/notes/mttkrp.pdf). At the best budget its tile is
  `I = J = K = S^(1/3)`, `L = S^(2/3)/2`, the parameters Deinsum's Fig. 4
  prints.
- The output projection `i*l` is expected in the fused group's `Dom_size`.
- Expected selection: the fused group.

### Next steps

1. Push, if `main` is still ahead of `origin/main`.
2. On the remote server, from a clean clone:
   `cd repro/upstream-soap && ./bootstrap.sh && ./run.sh`. Check
   `observed/summary.md` and send `observed/` back.
3. Compare the fusion and MTTKRP records with the predictions. Record what
   differs.
4. Fill tickets [06/02](tickets/06-upstream-soap/02-fusion.md) and
   [06/03](tickets/06-upstream-soap/03-mttkrp.md): observations, the mapping to
   our model, what can be reused. Close the first box of 06/01 once the
   clean-clone run exists.
5. Milestone 07 in ticket order: 07/01, 07/02, 07/03, 07/04.

### Questions waiting for the user

- Does the local preflight count for the two ticked boxes of ticket 06/01, or
  only the remote run?
- Should this handoff be committed, or stay local?
- After 07, the next milestone is expected to be dense RI-TJ, but no spec
  exists. The user wants to discuss the fundamentals first.

### Working notes

- Pushing from an agent's process needs the user's SSH agent. Without it Git
  answers `Permission denied (publickey)`.
- `/tmp/opencode/deinsum-preflight.L6sH7kS0` (333 MB) is the other agent's
  local harness, with its own virtual environment. It is outside the
  repository and safe to delete.
- `/to-spec` and `/to-tickets` are invoked by the user only.
- A claim of optimality needs a lower bound and an attaining schedule, replayed
  independently.
