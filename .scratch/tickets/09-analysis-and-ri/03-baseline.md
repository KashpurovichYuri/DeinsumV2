# 09/03: Freeze the corrected sequential controls

**What to build:** Publish a rerunnable reference for 01–08 against which
new methods and schedules can be compared. [Spec 09](../../specs/09-analysis-and-ri.md)
· [closure table](../08-analyze-io/04-shared-products.md#verification).

**Blocked by:** [09/01](01-streaming-axis.md), [09/02](02-proof-controls.md).

**Status:** closed on 2026-12-25 at `f211290`. Implementation range: `03358fd...f211290`. The corrected baseline reviewed as a whole is `399d862...f211290`.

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

One module owns each responsibility, and the public interactions below, the names `deinsum` exports, are how any other part reaches it. `model.py` is the leaf. `graphs.py`, `replay.py` and `exact.py` import it alone, `solvers.py` nothing in the package, `covers.py` the proposers, `bounds.py` the covers, `schedules.py` the graph and the replay, and `analyze.py` the bounds, covers, graph, replay and schedules. The kernels import the model, the schedules and the replay, and their command functions also the bounds, the graph and the tiny search. The report imports neither the kernels nor the tiny search.

| Responsibility | Home | Public interactions | Independent check |
|---|---|---|---|
| Declaration | `model.py` | `Program`, `Statement`, `Access`, `Word`, `Point`, `Move`; `compulsory`, `total_words`, `intermediates`, `incidence`, `widest_update` | `tests/test_model.py` |
| Graph | `graphs.py` | `symbolic_graph`, `candidate_groups`, `dependency_excerpt`, `each_intermediate_feeds_one_consumer` | `tests/test_graphs.py` |
| Cover | `covers.py` | `WorkCap`, `Cover.certify`, `optimal_cover`, `cover_family`, `tensor_weights`, `tile_constants` | `tests/test_covers.py` |
| Proposer | `solvers.py` | `CoverProposer`, `cover_proposer`, `VertexProposer`, `HighsProposer` | `tests/test_solvers.py`, also run in the [pinned environment](../../../repro/upstream-soap/README.md) |
| Bounds | `bounds.py` | `phase_bound`, `cover_counts`, `group_counts`, `phase_bounds`, `three_projection_bound`, `phase_local_holds`; records `PhaseBound`, `Scope`, `Stop`, `ChargedClass` | `tests/test_bounds.py`, [full scans](../../../papers/notes/strongest_budget.py) |
| Report | `analyze.py` | `analyze_io`; `Report.lower_bound`, `certificate`, `groups`, `strategies`, `soap_reference`, `fallback`; records `Certificate`, `GroupCertificate.claim`, `Group`, `Strategy`, `SoapReference` | `tests/test_analyze.py`, the [reference](#controls) |
| Schedule | `schedules.py`, `kernels/` | `candidate_orders`, `StatementOrder`, `BoxOrder`, `BoxSequence`, `box_updates`, `makes_once`, `emit_moves_for_grouped_updates`, `least_cost`; `Report.candidate()`, `candidate_trace()`; the hand schedules | `tests/test_schedules.py`, `test_gemm.py`, `test_fusion.py`, `test_mttkrp.py` |
| Replay | `replay.py` | `replay`, `Replay` | `tests/test_replay.py` |
| Tiny search | `exact.py` | `min_capacity_at_compulsory_traffic`, `legal_orders`, `live_counts`, `peak_histogram` | `tests/test_exact.py`; `tests/test_fusion_orders.py`, whose histogram counts fusion's orders without the package's dependencies |
| Commands and notes | `__main__.py`, `papers/notes/` | `python -m deinsum gemm`, `fusion`, `mttkrp`; `strongest_budget.py`, `product_projections.py`, `sequential_controls.py` | `tests/test_cli.py`, `tests/test_readme.py`, each program's own checks |

### Where a second proof joins

`analyze_io` asks each candidate group one question and selects among the answers without knowing how a count was made. Read in order:

1. `_analyze_group` gathers a group's statements, the capacity, the graph, the cover proposer and the names the rule permits to repeat. It passes only the program, the group, the capacity and the proposer to `group_counts` and `supply_counts` in `bounds.py`, and the counts to the second. They return every capacity term the report considers; the compulsory floor comes from the declaration. A proof that forms a count never sees the rule: the count carries its scope, and only selection tests it.
2. A count is data. Selection reads exactly three things from it: `Scope.covers(permitted)`, the raw `term` before the floor, and `value`. The rest of `PhaseBound` is the arithmetic a checker multiplies out.
3. `GroupCertificate.claim` keeps, among `counts` and `mixed`, those whose scope covers every trace under the rule, and takes the largest term; it never reads `phase_local`, the conditional count. `_certificate` takes the largest claim across groups, combines by maximum and claims it only above the compulsory floor. It runs twice, under the report's rule and under the strict rule for the `reuse` family, so one proof is read under each rule.
4. `candidate_orders` receives only the groups' tiles, and `Report.candidate` counts orders through `replay`. Scheduling and replay read no count.

A second proof therefore joins at step 1, as a function of the inputs `group_counts` takes, and at step 3, as one more count per group. It supplies:

- an integer raw term, and the larger of it and the compulsory floor;
- a `Scope`: the tensors a trace must make once, or a premise carried as data with a public function that tests a trace for it, as `phase_local_holds` does;
- a name, and certificate data that needs no derivation to check;
- a reason where the declaration fails its assumptions. A failed optional method cannot remove other valid results, and a malformed certificate is refused ([spec 09](../../specs/09-analysis-and-ri.md#core-decisions)).

It leaves `candidate_orders`, `replay`, `CoverProposer` and `Program` alone, as the [design contract](../../plans/09-20.md#design-contract) requires: another method must be usable without rewriting selection, scheduling or replay.

**What stays unbuilt.** `GroupCertificate` names three slots, `counts`, `mixed` and `phase_local`; `claim` reads the first two and never the third; `_term_text` renders a phase count's arithmetic. All three slots hold one method, so a shared interface is still hypothetical, and the contract says to add one when two implementations exercise it. [09/14](14-proof-selection.md) adds the second method and settles the shape: one collection of named counts per group, each carrying its own explanation, with selection unchanged. A proof about the whole program rather than one group joins the maximum in `_certificate` directly; summing group bounds still needs the accounting for shared transfers that [08/03](../08-analyze-io/03-statement-groups.md) left open.

**Check.** The [reference](../../../papers/notes/sequential_controls.py) finds a report's strongest applicable count by `GroupCertificate.claim` per group and the maximum `_certificate` takes, and checks the name against `certificate.claimed`. A second proof that moves `report.lower_bound` or `certificate.claimed` at a frozen control is a named quantity, not a silent change. A checker that needs that count as data takes the same two steps; carrying it on `Certificate` is a change for [09/14](14-proof-selection.md) to decide.

## Controls

[`papers/notes/sequential_controls.py`](../../../papers/notes/sequential_controls.py) derives 85 quantities of twelve controls through the public interface and compares each with its frozen value. Run it after an editable install; it takes about three minutes, or names controls to derive those alone. Each control is one declaration at one capacity. “Either” marks a control measured under the default rule and under the strict rule; where they differ, the bound is given under each. GEMM has no intermediate, so its two rules are the same empty mapping, and it is measured once. A replay is without values.

| Control | `S` | Rule | Applicable lower bound | Family's selection | Independent comparison |
|---|---:|---|---|---|---|
| GEMM `2³` | 5 | either | floor, 12 | 16 transfers in 4 words, 8 updates | |
| GEMM `2³` | 6 | either | floor, 12 | 12 transfers in 6 words, 8 updates | 12 by the hand order at the exhaustive threshold of six words; 2,520 legal orders, 400 peaking at six |
| GEMM `8³` | 8 | either | 374 at `X=19`, phase count of `C` | 576 transfers, peak 7, 512 updates | 368 at the reference budget `X=24`; the kernel tiler moves the same 576 at peak 8 |
| Fusion `2³` | 6 | either | floor, 14 | 14 transfers, peak 6, 12 updates | 14 at the threshold of six words; 3,516 of 92,400 orders attain it; the hand schedule moves 14 at seven words |
| MTTKRP `2⁴` | 10 | either | floor, 20 | 24 transfers, peak 10, 24 updates | 21 by the retained witness; the family misses by three |
| MTTKRP `2⁴` | 11 | either | floor, 20 | 20 transfers, peak 11, 24 updates | 20 by the searched order at the threshold of eleven words |
| MTTKRP `8⁴` | 8 | default | 1,551 at `X=19`, mixed count of `u` | 5,248 transfers, peak 7, 4,608 updates | conditional 3,212 at `X=19`, carried and claimed under no rule; continuous fused term 3,072; hand `4×1` order 5,312 with `x` permitted |
| MTTKRP `8⁴` | 8 | `x` made once | 2,498 at `X=22`, phase count of `u` | 5,248 transfers, peak 7, 4,608 updates | hand `2×2` order 5,248 under every rule |
| Dense RI-TJ, eight and eight | 3 | either | floor, 640 by default; 757 at `X=6` with `V` made once | 2,120 transfers, peak 3, 1,024 updates | |
| Same | 4 | either | floor, 640 | 1,608 transfers, peak 4, 1,024 updates | with `V` made once the strongest term sits at `X=11`, below the floor |
| MTTKRP `(8,2,8,8)` | 64 | either | floor, 272 | 464 transfers, peak 46, 1,152 updates | the cut order moves 896 in 46 words, 1,280 updates, under permission for `x`; the uncut supplied box moves 464 with `x` made once; the closure package's cut, `j` by two, moves 352 at peak 102 at any capacity and does not fit |
| Four-axis reduction, `(2,2,2,2,8,4)` | 64 | either | floor, 216 | 296 transfers, peak 48, 768 updates, `j` in blocks of one | |
| GEMM `1³` | 1 | either | | `Infeasible` | a phase holds one update at `X=3`; `A[0,0]`, `B[0,0]` and `C[0,0]` cannot coexist |

The compulsory floors of the two large controls are 192 and 704. The stopping rule's budgets and evaluation counts are [note 5's](../../../papers/notes/strongest_budget.py) and are not repeated here.

**Retained by the reference alone.** These eleven quantities could change without any test failing: none is asserted, itself or by an equivalent statement.

- GEMM `8³` at eight words: the name of the claim, and the kernel tiler's updates. Its traffic and peak are asserted.
- MTTKRP `8⁴` at eight words: the selection under the default rule and under the strict rule. The hand `2×2` order's cost is asserted, and selecting at that size is slow, so [09/01](01-streaming-axis.md) evidenced a selection by a cheaper legal witness.
- Dense RI-TJ: the strongest term's budget under the strict rule at three words, and under either rule at four.
- MTTKRP `(8,2,8,8)` at 64 words: the bound under the strict rule, the selection under either rule, and the closure package's cut.

Every other quantity a test asserts, with or without signed data. The reference repeats those on purpose: the freeze is one table, and the suite does not run this program. The RI-TJ declaration is written here a third time, beside the tests' and note 5's; [09/04](04-benchmark.md) makes the cases shareable.

### Deltas from the closure table

The same program, run unchanged against the package at `8cc2d2d` (a `git archive` copy on `PYTHONPATH`), exits nonzero and names three of the 85 quantities. All three come from [09/01](01-streaming-axis.md); the other 82 match.

| Quantity | At `8cc2d2d` | Frozen |
|---|---|---|
| Pair tile's reduction cut, MTTKRP `(8,2,8,8)`, 64 words | `j` by two: the whole extent, hence one block, the uncut box's own trace at peak 102, which does not fit | `k` by four |
| Four-axis reduction, selected order's cut, either rule | `k` by two | `j` by one |

Both four-axis orders move 296 transfers in 48 words. A cost alone would not show the change, so the cut is frozen as well.

Three further changes leave no frozen quantity moved:

- **Evaluation counts.** `Stop.evaluated` counts only budgets at which a traffic term was computed ([09/02](02-proof-controls.md)). Its small probes moved; the note's published rows did not. `strongest_budget.py --all` prints the same tables from both packages.
- **Explanations.** A group's explanation compares each term with the floor, states its applicability under the report's rule and keeps repeated projections distinct ([09/02](02-proof-controls.md)).
- **The suite.** 262 tests became 284. [09/01](01-streaming-axis.md) added five tests and one docstring example, [09/02](02-proof-controls.md) fourteen tests, and this ticket's review follow-up two.

Every number of the [closure table](../08-analyze-io/04-shared-products.md#verification) is unchanged.

## Verification

Implementation `858ba32`; follow-ups from the reviews `005d49f`, `a574d53` and `f211290`. The frozen quantities are those of the tree [09/02](02-proof-controls.md) verified. The follow-ups changed tests, two docstrings and a local name in the package and moved no behaviour. The Spec reviewer compared 863 reports over 26 declarations, eleven capacities and three rules between `286eaf7` and `005d49f`, byte for byte; the later commits leave `src/` as it was.

| Environment and command | Result at `f211290` |
|---|---|
| [Editable install](../../../README.md#run-the-examples), Python 3.12.9 with SciPy 1.18.0 and NumPy 2.2.3, from the repository root: `python -m unittest discover -s tests -v` | All **284** passed, none skipped: HiGHS, executable docstrings, both README examples and the three module commands. |
| Same environment, `python papers/notes/sequential_controls.py` | **85 of 85** quantities match, in about three minutes. |
| Same program with the `8cc2d2d` package first on `PYTHONPATH` | Exit status 1: three quantities [named](#deltas-from-the-closure-table), 82 match. |
| Same environment, `python papers/notes/strongest_budget.py --all` | Every scan maximizer check and replay table passed. The output is identical from the `8cc2d2d` package apart from enumeration timings. |
| Same environment, `python papers/notes/product_projections.py`, and `python -m deinsum gemm`, `fusion`, `mttkrp` | Exit status zero. |
| [Pinned environment](../../../repro/upstream-soap/README.md), Python 3.10.22 with SymPy 1.9, NetworkX 2.8.8, NumPy 1.23.5 and opt_einsum 3.4.0, DaCe at its pin and unmodified, from `repro/upstream-soap`: `python -m unittest discover -s . -t . -p 'test_*.py'` | All **73** passed, including the live pinned checkout and the reference comparisons, which read the package's source by path. |
| That interpreter, which has SciPy 1.14.1, from the repository root: `PYTHONPATH=src python -m unittest tests.test_solvers -v` | **3** passed, the HiGHS adapter among them. |

Repeat the controls, or compare another revision with them:

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python papers/notes/strongest_budget.py --all
python papers/notes/sequential_controls.py          # name controls to derive those alone
git archive <revision> src/deinsum | tar -x -C <directory>
PYTHONPATH=<directory>/src python papers/notes/sequential_controls.py
```

A quantity the program names has moved. Explain it in the ticket that caused it, and only then change `FROZEN`.

### Review of the corrected baseline

The range is `399d862...f211290`. Its first part, `90b13a3...fad88fe`, is [09/01](01-streaming-axis.md#review-of-the-implementation)'s and was reviewed there on both axes. Between the parts lie the roadmap commit and 09/01's records commit, which touch no package code. [09/02](02-proof-controls.md)'s `ced0e33...286eaf7` and this ticket's `03358fd...f211290` were reviewed for the freeze, each axis in a separate read-only context. The `code-review` skill is not installed in this session; each axis ran as an independent reviewer, as 09/01's did.

**Spec, first round, `ced0e33...286eaf7`.** No missing requirement, incorrect behaviour or scope creep. Each of 09/02's five checkboxes has a change and a test that fails at `ced0e33`. Every number in its tables reproduced, and the certificate's arithmetic checks on 18 reports. One judgement call: the record's “evaluated right ends are 19, 9 and 7” was retained only as a count. Closed in `005d49f`, where the test finds the right ends from the cap and compares them with the stop.

**Standards, first round, `ced0e33...286eaf7`.** Three findings and ten judgement calls. The standards reviewer re-ran, on scratch copies, the four mutations that no test had caught, and the spec reviewer repeated that in the third round; each fails the test named for it.

| Finding | Closed by |
|---|---|
| The infeasibility test opened with a budget-search count | `005d49f`: the test keeps its own claim; `test_bounds.py` and the reference hold the count |
| Keeping the floor's name on a tie had no test | `005d49f`: `test_a_term_equal_to_the_floor_leaves_the_floor_claimed` |
| 09/02's record said the fan-out fallback outcome was kept with the fallback tests; it had been deleted | `005d49f`: the fallback test asserts it |
| The `Stop` docstring at zero work; the `_Data` docstring and a misnamed local; a lost comment and a duplicated term in `test_bounds.py`; a group-count assertion in the rule-selection test; a test checking three things with a presence-only check; explanation sentences and an expected value without assertions | `005d49f` |
| The test's name still stated one of its two halves | `a574d53`: `test_repeated_projections_are_recorded_by_occurrence_and_charged_by_address` |
| The body of 09/02's implementation commit names neither the test reorganisation nor a reason for two of its changes | Not changed: the freeze pins that revision, and [09/02](02-proof-controls.md) records the reorganisation |

**Spec, second round, `03358fd...005d49f`.** The program, both tables and the follow-up reproduced. Three findings and three judgement calls, all closed:

| Finding | Closed by |
|---|---|
| “Both measured” was false for five rows marked “either” | `a574d53`: fusion and the short-extent control are measured under both rules; GEMM's two rules are the same empty mapping, and the record says so |
| “Each quantity has a named test” was false for seven | `a574d53`: tests now assert the bounds 272 and 216 beside the streaming replays, and the tiny GEMM family at five and six words with signed data. The quantities the reference alone retains are [named](#controls) |
| The first and third boxes were ticked with no revision, environment or range recorded | this section |
| The record overstated the code in four places | [Responsibilities](#responsibilities): the bounds functions never see the rule; the kernels' command functions import more; `claim` never reads `phase_local`; `supply_counts` and `resolve_rule` are not exported |
| Quantities at another capacity or under a loose label | `a574d53`: the two supplied boxes replay at 64 words, the fusion hand schedule names its capacity, and the budget is named for the strongest applicable term. One order is replayed at any capacity, the closure package's cut, because it does not fit 64; `f211290` puts that in its quantity's name |
| Two numbers in the prose were retained by nothing | `a574d53` freezes the closure package's cut at 352 transfers and peak 102; the suite count is corrected |

**Standards, second round, `03358fd...005d49f`.** Eight findings and eight judgement calls, closed in `a574d53` and `f211290` except where named:

| Finding | Closed by |
|---|---|
| One control measured two declarations, and the tiny GEMM control two capacities | split into the short-extent and four-axis controls, and into GEMM `2³` below its threshold and at it |
| A docstring promised an order the function did not return; another said “each side” for below and at; a comment said “second pass” where an input is read again; a test comment pointed to a test that does not exist | reworded |
| “Budget of the claim” beside a claim of the floor | “budget of the strongest applicable term” |
| `claimed` re-implements the certificate's cross-group maximum | `a574d53`: it checks the name against `certificate.claimed`; [the record](#where-a-second-proof-joins) says what it does and leaves a field on `Certificate` to 09/14 |
| The same default-and-strict loop three times | `a574d53`: `RULES` and `under_both_rules`; `f211290`: one helper for a bound, its claim, the strongest term's budget and the selection |
| The RI-TJ declaration is a third copy | left for [09/04](04-benchmark.md), as the record says |
| A frozen control dropped from the program was never reported, and the summary could miscount | `a574d53`: a full run reports it; the summary counts matches among derived quantities |
| The status stayed “ready-for-agent” | set at closure |

**Third round, `005d49f...a574d53`, both axes.** Each axis confirmed its own round-two findings closed, and the Spec reviewer re-ran the suite, the program on both packages and the pinned environment's checks to the numbers in the table above. What remained:

| Finding | Closed by |
|---|---|
| The tiny GEMM control still spanned two capacities, against “one declaration at one capacity” | `f211290`: split at the threshold |
| “Either” said the two rules give the same figures; RI-TJ at three words gives 640 and 757 | the record says where they differ |
| The list of quantities retained by the reference alone mixed two criteria, and miscounted | `f211290` adds the assertions that were cheap, fusion under the strict rule and RI-TJ at four words under the default; the record states one criterion and lists the eleven that remain |
| The hand order that needs permission, and the order replayed at any capacity, did not say so in their quantities | `f211290` |
| “Both reviewers re-ran the mutations”, true of one | corrected above |
| The reviewed range left the roadmap commit and 09/01's records commit in neither part | corrected above |
| The subject of the second follow-up promised both rules for every control, its body named a review round by ordinal, and “each side” meant below and at | the message was reworded without a change of tree, so that commit is `a574d53` |

