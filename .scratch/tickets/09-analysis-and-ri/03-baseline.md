# 09/03: Freeze the corrected sequential controls

**What to build:** Publish a rerunnable reference for 01–08 against which
new methods and schedules can be compared. [Spec 09](../../specs/09-analysis-and-ri.md)
· [closure table](../08-analyze-io/04-shared-products.md#verification).

**Blocked by:** [09/01](01-streaming-axis.md), [09/02](02-proof-controls.md).

**Status:** ready-for-agent

- [x] Pin the revision and environments. Reproduce the [README examples and suite](../../../README.md#run-the-examples), optional HiGHS checks and [full scans and replay tables](../../../papers/notes/strongest_budget.py) with `--all`. Explain deltas from `8cc2d2d` rather than editing old evidence.
- [x] Preserve independent order counts, strict tiny witnesses, `8⁴,S=8` MTTKRP's 1,551 / 2,498 / conditional 3,212 at `X=19` for the last, 3,072 continuous reference and 5,248 replay. Include GEMM, fusion and RI-TJ on the same terms as the closure table.
- [x] Map declaration, graph, cover, proposer, bounds, report, schedule, replay and tiny search responsibilities to the existing public interactions. Identify where to plug in a second proof without another report pipeline. Link commands and review range.

## Plan

1. **Reproduce before recording.** Run the installed suite, the note's `--all` scans, the module commands, the README examples and the optional HiGHS checks at the revision [09/02](02-proof-controls.md) named, in the environment that revision used. Name the interpreter, the packages and the pinned checkout beside each result.
2. **Make the reference rerunnable.** Add one program beside the note's tables that derives every control of the [closure table](../08-analyze-io/04-shared-products.md#verification) through the public interface: the applicable bound with the claim that carries it, the family's selection replayed at the same capacity, and an independent comparison, a tiny exhaustive search, a retained hand schedule or the continuous reference. It compares with a frozen table and names each quantity that moved. It must run unchanged against the earlier package, so the delta from `8cc2d2d` is read from two runs and not from memory.
3. **Explain the deltas.** Run the same program on the package at `8cc2d2d` and at the frozen tree. Attribute each move to the correction that caused it, and leave the earlier evidence as written.
4. **Map the responsibilities and the seam.** Read the imports and the report's composition. Name the public interactions and the independent check for each responsibility, and the three things selection reads from any count. Record where a second proof joins without another pipeline, and leave the shared interface to [09/14](14-proof-selection.md), as the [design contract](../../plans/09-20.md#design-contract) directs.
5. **Review what the freeze covers.** The records name no independent review of [09/02](02-proof-controls.md)'s range `ced0e33...286eaf7`. Review it and this ticket's change on both axes in separate contexts and record the findings with the commands and the range.

## Responsibilities

One module owns each responsibility, and the public interactions below are how any other part reaches it. `model.py` is the leaf. `graphs.py` and `replay.py` import it alone, `solvers.py` nothing in the package, `covers.py` the proposers, `bounds.py` the covers, `schedules.py` the graph and the replay, and `analyze.py` the bounds, covers, graph, replay and schedules. `exact.py` and `kernels/` import only the model, the schedules and the replay, and the report imports neither.

| Responsibility | Home | Public interactions | Independent check |
|---|---|---|---|
| Declaration | `model.py` | `Program`, `Statement`, `Access`, `Word`, `Point`, `Move`; `compulsory`, `total_words`, `intermediates`, `incidence`, `widest_update` | `tests/test_model.py` |
| Graph | `graphs.py` | `symbolic_graph`, `candidate_groups`, `dependency_excerpt`, `each_intermediate_feeds_one_consumer` | `tests/test_graphs.py` |
| Cover | `covers.py` | `WorkCap`, `Cover.certify`, `optimal_cover`, `cover_family`, `tensor_weights`, `tile_constants` | `tests/test_covers.py` |
| Proposer | `solvers.py` | `CoverProposer`, `cover_proposer`, `VertexProposer`, `HighsProposer` | `tests/test_solvers.py`, also run in the [pinned environment](../../../repro/upstream-soap/README.md) |
| Bounds | `bounds.py` | `phase_bound`, `cover_counts`, `group_counts`, `phase_bounds`, `supply_counts`, `three_projection_bound`, `phase_local_holds`; records `PhaseBound`, `Scope`, `Stop`, `ChargedClass` | `tests/test_bounds.py`, [full scans](../../../papers/notes/strongest_budget.py) |
| Report | `analyze.py` | `analyze_io`; `Report.lower_bound`, `certificate`, `groups`, `strategies`, `soap_reference`, `fallback`; records `Certificate`, `GroupCertificate.claim`, `Group`, `Strategy`, `SoapReference` | `tests/test_analyze.py`, the [reference](#controls) |
| Schedule | `schedules.py`, `kernels/` | `candidate_orders`, `StatementOrder`, `BoxOrder`, `BoxSequence`, `box_updates`, `makes_once`, `emit_moves_for_grouped_updates`, `least_cost`; `Report.candidate()`, `candidate_trace()`; the hand schedules | `tests/test_schedules.py`, `test_gemm.py`, `test_fusion.py`, `test_mttkrp.py` |
| Replay | `replay.py` | `replay`, `Replay`, `resolve_rule` | `tests/test_replay.py` |
| Tiny search | `exact.py` | `min_capacity_at_compulsory_traffic`, `legal_orders`, `live_counts`, `peak_histogram` | `tests/test_exact.py`; `tests/test_fusion_orders.py` counts fusion's orders without the package |
| Commands and notes | `__main__.py`, `papers/notes/` | `python -m deinsum gemm`, `fusion`, `mttkrp`; `strongest_budget.py`, `product_projections.py`, `sequential_controls.py` | `tests/test_cli.py`, `tests/test_readme.py`, each program's own checks |

### Where a second proof joins

`analyze_io` asks each candidate group one question and selects among the answers without knowing how a count was made. Read in order:

1. `_analyze_group` assembles what a proof may use: the group's statements with their accesses and work, the capacity, the graph, the cover proposer and the names the rule permits to repeat. `group_counts` and `supply_counts` in `bounds.py` take these, and they return every capacity term the report considers; the compulsory floor comes from the declaration.
2. A count is data. Selection reads exactly three things from it: `Scope.covers(permitted)`, the raw `term` before the floor, and `value`. The rest of `PhaseBound` is the arithmetic a checker multiplies out.
3. `GroupCertificate.claim` keeps the counts whose scope covers every trace under the rule and takes the largest term. `_certificate` takes the largest claim across groups, combines by maximum and claims it only above the compulsory floor. It runs twice, under the report's rule and under the strict rule for the `reuse` family, so one proof is read under each rule.
4. `candidate_orders` receives only the groups' tiles, and `Report.candidate` counts orders through `replay`. Scheduling and replay read no count.

A second proof therefore joins at step 1, as a function of the inputs `group_counts` takes, and at step 3, as one more count per group. It supplies:

- an integer raw term, and the larger of it and the compulsory floor;
- a `Scope`: the tensors a trace must make once, or a premise carried as data with a public function that tests a trace for it, as `phase_local_holds` does;
- a name, and certificate data that needs no derivation to check;
- a reason where the declaration fails its assumptions. A failed optional method cannot remove other valid results, and a malformed certificate is refused ([spec 09](../../specs/09-analysis-and-ri.md#core-decisions)).

It leaves `candidate_orders`, `replay`, `CoverProposer` and `Program` alone, as the [design contract](../../plans/09-20.md#design-contract) requires: another method must be usable without rewriting selection, scheduling or replay.

**What stays unbuilt.** `GroupCertificate` names three slots, `counts`, `mixed` and `phase_local`, `claim` enumerates them, and `_term_text` renders a phase count's arithmetic. All three slots hold one method, so a shared interface is still hypothetical, and the contract says to add one when two implementations exercise it. [09/14](14-proof-selection.md) adds the second method and settles the shape: one collection of named counts per group, each carrying its own explanation, with selection unchanged. A proof about the whole program rather than one group joins the maximum in `_certificate` directly; summing group bounds still needs the accounting for shared transfers that [08/03](../08-analyze-io/03-statement-groups.md) left open.

**Check.** The [reference](../../../papers/notes/sequential_controls.py) finds a report's claimed count through `GroupCertificate.claim` alone. A second proof that moves `report.lower_bound` or `certificate.claimed` at a frozen control is a named quantity, not a silent change.

## Controls

[`papers/notes/sequential_controls.py`](../../../papers/notes/sequential_controls.py) derives 79 quantities of ten controls through the public interface and compares each with its frozen value; run it after an editable install, which takes about three minutes. “Either” means the default rule and the strict rule give the same figures, both measured. A replay is without values; each signed output is checked by a named test.

| Control | `S` | Rule | Applicable lower bound | Family's selection | Independent comparison |
|---|---:|---|---|---|---|
| GEMM `2³` | 5, 6 | either | floor, 12 | 16 transfers in 4 words; 12 in 6 | 12 by the hand order at the exhaustive threshold of six words; 2,520 legal orders, 400 peaking at six |
| GEMM `8³` | 8 | either | 374 at `X=19`, phase count of `C` | 576 transfers, peak 7, 512 updates | 368 at the reference budget `X=24`; the kernel tiler moves the same 576 at peak 8 |
| Fusion `2³` | 6 | either | floor, 14 | 14 transfers, peak 6, 12 updates | 14 at the threshold of six words; 3,516 of 92,400 orders attain it; the hand schedule needs seven words |
| MTTKRP `2⁴` | 10 | either | floor, 20 | 24 transfers, peak 10, 24 updates | 21 by the retained witness; the family misses by three |
| MTTKRP `2⁴` | 11 | either | floor, 20 | 20 transfers, peak 11, 24 updates | 20 by the searched order at the threshold of eleven words |
| MTTKRP `8⁴` | 8 | default | 1,551 at `X=19`, mixed count of `u` | 5,248 transfers, peak 7, 4,608 updates | conditional 3,212 at `X=19`, carried and claimed under no rule; continuous fused term 3,072; hand `4×1` order 5,312 |
| MTTKRP `8⁴` | 8 | `x` made once | 2,498 at `X=22`, phase count of `u` | 5,248 transfers, peak 7, 4,608 updates | hand `2×2` order 5,248 |
| Dense RI-TJ, eight and eight | 3 | default | floor, 640 | 2,120 transfers, peak 3, 1,024 updates | |
| Same | 3 | `V` made once | 757 at `X=6`, phase count of `V` | 2,120 transfers, peak 3 | |
| Same | 4 | either | floor, 640 | 1,608 transfers, peak 4, 1,024 updates | under the strict rule the strongest count sits at `X=11`, below the floor |
| MTTKRP `(8,2,8,8)` | 64 | either | floor, 272 | 464 transfers, peak 46, 1,152 updates | the cut order moves 896 in 46 words, 1,280 updates, under permission for `x`; the uncut supplied box moves 464 with `x` made once |
| Four-axis reduction, `(2,2,2,2,8,4)` | 64 | either | floor, 216 | 296 transfers, peak 48, 768 updates, `j` in blocks of one | |
| GEMM `1³` | 1 | either | | `Infeasible` | a phase holds one update at `X=3`; `A[0,0]`, `B[0,0]` and `C[0,0]` cannot coexist |

The compulsory floors of the two large controls are 192 and 704. The stopping rule's budgets and evaluation counts are [note 5's](../../../papers/notes/strongest_budget.py) and are not repeated here.

### Deltas from the closure table

The same program, run unchanged against the package at `8cc2d2d` (a `git archive` copy on `PYTHONPATH`), exits nonzero and names three of the 79 quantities. All three come from [09/01](01-streaming-axis.md); the other 76 match.

| Quantity | At `8cc2d2d` | Frozen |
|---|---|---|
| Pair tile's reduction cut, MTTKRP `(8,2,8,8)`, 64 words | `j` by two: the whole extent, hence one block, the uncut box's own trace at peak 102, which does not fit | `k` by four |
| Four-axis reduction, selected order's cut, either rule | `k` by two | `j` by one |

Both four-axis orders move 296 transfers in 48 words. A cost alone would not show the change, so the cut is frozen as well.

Three further changes leave no frozen quantity moved:

- **Evaluation counts.** `Stop.evaluated` counts only budgets at which a traffic term was computed ([09/02](02-proof-controls.md)). Its small probes moved; the note's published rows did not. `strongest_budget.py --all` prints the same tables from both packages.
- **Explanations.** A group's explanation compares each term with the floor, states its applicability under the report's rule and keeps repeated projections distinct ([09/02](02-proof-controls.md)).
- **The suite.** 262 tests became 282. [09/01](01-streaming-axis.md) added five tests and one docstring example, and [09/02](02-proof-controls.md) fourteen tests.

Every number of the [closure table](../08-analyze-io/04-shared-products.md#verification) is unchanged.
