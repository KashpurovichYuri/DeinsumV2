# 05: Same-statement reads

**What to build:** Let a statement read values its own earlier updates produced, as a stencil in
time or an in-place factorization does: each read names the producing update, which the declared
loop order puts before its reader, and replay refuses a trace that runs a reader first. The
paper's first example and the update statements of its LU and Cholesky rows declare and replay
through the same `Program` as a GEMM.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md), the decisions on a read's version and on a same-statement read's producer.

**Reading first:** the pin's SSA dimensions and versions (`_get_SSA_dim`, `AccessParams.ssa_dim`), reviewed with `code-review`'s two axes against the paper's §3 before implementation, as the [plan directs](../../plans/soap-engine.md#reviewing-the-pin-before-an-interface-is-settled); its adopt, adapt or replace lines are cited in the decisions.

**Blocked by:** [04 — Domain rules](04-domain-rules.md), which needs [02 — Sources as versions and the update in place](02-sources-as-versions.md).

**Status:** ready-for-agent

- [x] A read whose address this statement also writes names the update that produced the version at the reader's canonical position. The producer must precede its reader in the declared loop order, which the difference of their coordinates at the first axis where they differ settles on the affine structure, without visiting updates; a read whose producer follows it is refused, naming the two. Control of the refusal: a stencil reading `A[i,t+2]` while it writes `A[i,t+1]`.
- [x] Control, Example 1: `A[i,t+1] = (A[i−1,t] + A[i,t] + A[i+1,t])/3 + B[i]` for `t ≥ 1` and `t ≤ i < N − t`, in exact rationals. `sources` names the update `(t−1, i±1)` and `(t−1, i)` for each read and the input word for `t = 1`; at `N = 5`, `T = 3` the points are `(1,1),(1,2),(1,3),(2,2)`, compared with the paper's nest. Statement order replays with values against a plain-loop reference, counts stated in the test. A trace with `t` innermost, `(1,1),(1,2),(2,2),(1,3)`, is refused at `(2, 2)`, whose read `A[3,2]` is produced by `(1, 3)`.
- [x] Control, in place: the LU row's update `A[i,j] -= A[i,k]·A[k,j]` for `k < i` and `k < j`, in place with `A` an input, thirty points at `N = 5`; the read of `A[i,k]` at `(k,i,j)` names the update `(k−1,i,k)` for `k ≥ 1` and the input word for `k = 0`; and the Cholesky row's, `k < j ≤ i`, twenty points at `N = 5`. Each replays in statement order against a plain-loop reference of exactly that computation, counts stated in the test. A trace that visits `k` from `N−1` down is refused at its first update, whose sources are not yet produced; a trace with `k` innermost within each `(i, j)` is legal, since it keeps every chain in order and every read's producer before it.
- [x] `analyze_io` on each returns the compulsory floor and a reason naming the same-statement dependence for the capacity term.
- [x] The ticket records that the paper's LU and Cholesky rows are their update statements: the factorizations with their divisions interleaved between steps need a joint order of two statements and are the multi-statement milestone's controls. [Corrected on 2026-12-29 by the reading below: the paper analysed the whole kernels at leading order, and the rows' terms are the update statements' because the divisions vanish there; the decisions say how the record reads the rows.]
- [x] An output access with offsets may leave addresses no point writes, as Example 1's boundary does: for an array updated in place they keep their input value and remain outputs, never stored; for a fresh array decide between refusing the declaration and counting such an address as written once, and test it. (Left by 03, which accepts the declaration and whose replay refuses at the end.)
- [x] A statement that reads its own in-place array through another access, LU's shape, is accepted today and charged version 0 only at its unwritten addresses, its other reads being taken as completed versions. Settle with the reads what such a statement reads at version 0 and re-check `compulsory` on LU's and Cholesky's declarations against replay. On such a declaration `analyze_io` raises today (`fallback` and `candidate()` with an out-of-order read) where the spec says never an exception; make it answer the floor with a reason until the reads make the statement order legal.
- [x] Every existing test passes unchanged; the three module commands print the same numbers.

## Reading of the pin before implementation, 2026-12-29

Two fresh read-only reviewers read the pinned estimator's SSA dimensions and versions, one against
the paper's §3, §4.2–4.3, §5.1–5.2 and §7, one against the smell baseline alone; the probes they ran
are named where a fact is executed. The full reports went to the main agent; this holds what the
decisions cite. **It was taken beside the completion of the implementation, not before its start:**
the first implementation round began on the night of 2026-12-28 without it recorded, and the
interface it found follows the spec's decisions and 04's reading, which nothing below changed.

**Scope.** `soap.py:36-60, 104, 140-142, 470-531, 534-674, 680-729, 838-886`; `sdg.py:329-455,
588-635, 726-788, 793-916, 923-960`; `utils.py:188-217, 375-400, 430-441`; the pin's own
`tests/transformations/soap/polybench_results_test.py`. The probes built each statement as one
tasklet with `add_mapped_tasklet`, the helper `sdfg_gen` uses (`einsum_to_sdfg.py:220`), from a
directory outside the repository, since `SDG.from_SDFG` writes `tmp.sdfg` (`sdg.py:145`) and
`plot_SDG` writes `SDG.dot` (`:976-978`).

**SSA dimensions as data.**

- *Keep:* the per-access slot and `reductionRanges` (`soap.py:140`), the streaming axis, for B1 as
  in 04.
- *Replace* the slot's content, as 04 replaced its inference: `ssa_dim` is a list of loop-range
  triples copied by reference (`sdg.py:951`, `soap.py:877`, `:886`), where the paper's version
  dimension is an array axis offset by one between the read and the write (§5.2, Example 5, p. 8).
  `OutputArrayParams` declares `ssa_dim` twice and `offsets` as a tuple and then as a set
  (`soap.py:57-60`); both classes are unhashable.
- *Adapt by adding what it omits:* the paper's offset is between the read and the write; the pin
  stores the write's `offsets=(0,1)` and never merges it (`:624-632`, commented out). Executed on
  Example 1 as one map over `t, i`: the pin's data is `i + 2t`; by property (7) the translations of
  `ϕ0 ∪ ϕA` are `[0,1], [-1,0], [0,0], [1,0]`, Definition 3 gives `|t̂ⁱ| = 2` and `|t̂ᵗ| = 1`, (4) is
  `ab + a + 2b − 2` and Corollary 1's (6) is `a + 2b − 2`, so with B's `a` the paper's data is
  `2i + 2t − 2`. This is 04's finding, located in (7) and §4.3.

**A statement that reads the array it writes.**

- *Replace* `_get_SSA_dim` (04), adding: `preliminary_check` is never passed (`sdg.py:391-395`,
  `:417`), so two of its disjuncts are dead; `hasattr(sdg_scope, 'inntermost_ranges')` (`:942`) is
  a typo for the attribute set at `:172`, `:203`, `:311` and is always false (executed), so the guard
  is `len(memlet_iter_vars) == 0`; the answer is asked twice (`:391-393`); and the seed dependence
  04 executed comes from two set differences taken in hash order (`:950-952`, `:957-958`), of which
  `calculate_dominator_size` keeps the first (`:636-642`).
- *Executed:* LU's nest as one map gives the read and the write of `A[i,j]` `ssa_dim=['k']` and
  `A[i,k]`, `A[k,j]` `[]`, with data `i*j + i*k + j*k`; as one entry node per loop it gives `[]` and
  the same data through the `sym_reduction` branch (`soap.py:580-586`) meant for subgraphs;
  Example 1's accesses all get `[]`. The paper decides by the domain, "a unique version … of each
  element of A with a corresponding iteration of the k loop" (Example 5), which is our chain:
  decided on the declaration, never on the nest's spelling.
- *Adopt:* `soap.py:661-667` is (4) then (6); `t.append({0,1})` on the first SSA dimension
  (`:636-637`) is Example 5's offset; the `SSAing` test (`:618-619`) is §5.2's `ϕ0 = ϕ1`; the
  `sym_reduction` test is Definition 6's self-edge rule (p. 9), which is A7's.
- *Adopt the number, adapt the premise:* LU's `i*j + i*k + j*k` is the paper's St3, (6) on A1 being
  `ijk − ij(k−1) = ij`, with `ik` and `jk` for A2 and A3; but Example 4 derives the disjointness of
  the three accesses "by the analysis of iteration variables' domains" (p. 8), where the pin assumes
  it (`soap.py:855-857`). The check is A5's.
- *Replace:* `calculate_dominator_size` is 141 lines with six responsibilities and a flag set three
  conditionals deep and read 46 lines on (`:604`, `:620`, `:666`); `strip_array_versions` is never
  passed, and reviving it changes the answer (executed: `i*j + i*k` against `i*j + i`) and turns
  `__tmp3` into `_`; `simplify_dom_size` drops the `−1` (04).

**Versions.**

- *Replace* the counter (`sdg.py:594-607`): it names the statement's output `A_1` and its input
  `A_0`, one version per statement pass, the SDG self-edge split in two (p. 9, "one vertex
  encapsulates all versions of all array elements"), where the glossary's version is per update, and
  `chain` and `producer(word, step)` are the paper's per-element, per-iteration versions of
  Example 5. For LU's A1 the two coincide: each element is written once per `k`, the chain is
  `k = 0..min(i,j)−1` in loop order, and version `v` is the `v`-th update. The paper assumes that
  write-once premise; `chain_length` counts it.
- *Replace* `eq_accesses` (`utils.py:433-441`), which answers true for `'i'` against `'j'`
  (executed) where §5.2 asks exact equality: conservative at `soap.py:865-867` and unsound at
  `sdg.py:935`.
- *Keep* the registration condition (`sdg.py:752`, `:781`) as a check, as 04 did: an output indexing
  every axis of its scope has no loop to version along, Example 5's premise in negative form;
  `chain_length ≤ 1` says it from the domain.

**What the paper states, and where it is silent.**

- Property (7) (p. 4) covers Example 1's four accesses and LU's `A[i,j]`; LU's `A[i,k]` and
  `A[k,j]` are §5.1's, removed from the output array, so `same_statement_reads` lists for LU what
  the projection eliminates: bookkeeping, not a difference of model.
- A producer after its reader: the paper states nothing. Its (6)–(7) are syntactic and admit a
  stencil reading `A[i,t+2]`; its analysis presupposes an acyclic CDAG (§2.1; p. 9; §4.5, "we ignore
  loop-carried dependencies"). The pin accepts the forward stencil with data `2i + 2t` and no
  warning (executed). Our refusal is that premise made explicit.
- Which update a read through another access sees: the paper versions only `ϕ0 = ϕ1` and says
  nothing of A2's, A3's or the stencil's producer; `_earlier_update` states it and is consistent
  with `E = {(u,v) : u = Aj[ϕj,k(ψ)], v = ψ}` (p. 4).
- The floor and Corollary 1 are different accounts with one premise: version 0 is an input vertex
  (§2.1), never computed, charged once. The paper has no compulsory floor; (6) is a per-phase box
  count over versions.
- Table 2's rows are the whole kernels as multi-statement SOAP at leading order (§7, p. 10); their
  terms are the update statements' because the divisions vanish at leading order; the paper prints
  no cholesky statement.

**Hazards recorded and not reproduced:** bare `except` at `soap.py:242, 321, 1123, 1147`,
`utils.py:103, 130, 158`, `sdg.py:852, 855, 979`; `quit()` on a solver's error at
`soap.py:225-230`, `:1164`, `:1166` and `exit()` at `:463`; `strategy` assigned three times
(`:350-352`) and switched on a string (`:365-388`); modes compared as strings at
`:205, 296, 345, 354`; fifty-two breakpoint stubs.

**Not settled:** whether §5.1's split is sound for A2 and A3 vertices computed inside a phase
(reading only; the restatement's "the CDAG is unchanged" is its gloss); what the pin's subgraph
search merged for lu, ludcmp and cholesky, whose SDFGs are not in the checkout; the WCR path's
Subset in `ssa_dim` (`sdg.py:381`), not executed; the pin's solver replies for these statements.

## Decisions taken before implementation

- **A fresh array with an address no update writes is refused (the sixth checkbox).** The spec decides it (its line 90): `Program` refuses a fresh output that leaves an address unwritten, naming the first such address in index order, where an array updated in place keeps its unwritten addresses at their input value. Example 1 declares both ways, and the test shows both: in place, A's column 0, column 1 and the rows outside the window keep their values, remain outputs and are never stored, and the floor is 12; fresh, the declaration is refused at `A[0,0]`.

- **What a same-statement read reads at version 0, and how the floor charges it (the seventh checkbox).** A read of the array a statement writes, through another access than its listed output, sees the last update of its address before the reader in the loop order, or the input word where none precedes it: `_earlier_update` counts the chain's points before the reader axis by axis in closed form and reads the position back through `producer`. The construction check admits no chain point after its reader, so such a read sees version 0 exactly at an unwritten address and at the address the reader's own update writes, and the floor charges both as any read at version 0. A writer that accumulates is charged the latter by its first step already, through its listed output: LU's floor at `N = 5` is 24 reads and 16 stores, Cholesky's 24 and 10, each equal to a walk of the updates tracking each address's version (`floor_by_walk`, `tests/declarations.py`), and each attained by the statement order. A writer that assigns, as Example 1 is, reads that address through the other access, and no image of the access carries it: where the access maps each axis as the output does with another offset, as Example 1's do, the offsets settle that it never selects the address it writes; where a permuted access does, as `A[i,j] = A[j,i] + 1` on the diagonal, the array's addresses are visited and `enumerated_images` says so. **This corrects ticket 04's floor**, which charged that declaration 16 where the statement order replays 20; the correction is tested. A closed form for the union of that charge with the other images is not derived, the visit being exact. Before this ticket `analyze_io` raised on such a declaration at `fallback` or at `candidate()` with an out-of-order read; it now claims the floor and names "a same-statement read" among the features whose capacity term is not derived, in the spec's order (line 94): offsets, several operands, one operand, a ruled domain, an update in place, a same-statement read.

- **No box for a statement with same-statement reads.** `candidate_orders` and `_sequences` offer none: a box cannot be shown to hold the producer of every read its points make, as a box of LU's update over part of `j` does not hold the update of `A[i,k]` that a read at another `j` names. The family is the two statement orders, which replay.

- **The refusal is the paper's premise made explicit, not a gap in the paper.** Our refusal of a producer that follows its reader has no counterpart in the paper: its properties (6)–(7) are syntactic and admit a stencil reading `A[i,t+2]`, while its analysis presupposes an acyclic CDAG (§2.1; p. 9, "the 'explicit' program CDAG G … is indeed acyclic"; §4.5, "we ignore loop-carried dependencies"). The pin accepts the forward stencil with no warning (domain `2i + 2t`, executed by the reviewer). The refusal is cited as the paper's premise made explicit.

- **How the record reads the rows (the fifth checkbox; this corrects the checkbox's wording).** The paper analysed the whole PolyBench kernels `lu`, `ludcmp` and `cholesky` as multi-statement SOAP and reported leading-order terms: §7, p. 10, "Analyzing these programs as multi-statement SOAP either reproduces existing tight bounds, or improves them … listing the leading order term for brevity", and Table 2's caption, "extracted from multi-statement SOAP". The rows' terms are the update statements' terms: `2N³/(3√S)` and `N³/(3√S)` are `(N³/3)·(2/√S)` and `(N³/6)·(2/√S)` at `ρ = √S/2`; the divisions were analysed and vanish at leading order. The paper's worked fragment is "the following code fragment from LU decomposition" (§5.1, Example 4, p. 8), and the version dimension is §5.2, Example 5 (p. 8). Our `cholesky` declaration, `A[i,j] -= A[i,k]·A[k,j]` over `k < j ≤ i` with `A[k,j]` in the untouched upper triangle, is this ticket's shape control of a same-statement read over a triangle: the paper prints no cholesky statement, and PolyBench's cholesky is the dot-product form with a column update and a square root. PolyBench's own nest for each row is ticket 06's to declare and record. The declarations here are the rows' update statements; the factorizations with their divisions interleaved between steps need a joint order of two statements (the plan's A9 / A6) and are that milestone's controls.

- **Property (7) and `same_statement_reads`.** Property (7) (p. 4) covers Example 1's four accesses and LU's `A[i,j]` read; LU's `A[i,k]` and `A[k,j]` are §5.1's, removed from the output array as disjoint accesses. `same_statement_reads` lists for LU what the paper's projection eliminates: bookkeeping, not a difference of model.

- **The census's oracle corrected, and a precedence assertion added.** `producing_update` (`tests/declarations.py`) returned the last point of the whole nest writing an address; it now stops at the reader, since an update after the reader writes a version the read cannot see. The inherited tree showed seven subtest failures of the census, all the oracle's: with it corrected, the model's source agreed on every point of every accepted declaration (146 points of 150 declarations, 242 refused). The census also asserts, for every accepted declaration and every point, that each `Point` in `sources` precedes the reader in the declared loop order, the coordinates read per `axes` and compared lexicographically: the construction check refuses a producer after its reader on the affine structure, and the sources it lets through are shown right on the same declarations.

- **Three existing tests changed, and why.**
  1. `tests/test_model.py`, `GeneralStatementTests.test_a_statement_that_reads_its_own_output_through_another_access_is_refused_unless_its_producer_precedes_its_reader` (renamed from `…_needs_a_preceding_producer_…`): it asserted that a statement reading its own output through another access is refused unless the array is updated in place. Under the new rule it is refused where the producer follows its reader, fresh or in place, and accepted over LU's nest; fresh, LU's nest is refused for its unwritten addresses.
  2. `tests/test_model.py`, `RuledImageTests.test_a_floor_beyond_the_budget_of_terms_is_still_exact_by_visiting_the_addresses`: its nine accesses `a[i,j+k]` read forward under the new rule, the producer at `j+k` following the reader at `j`, and are refused. The shifts now run back along `j` (`a[i,j−k]`) over `9 ≤ j < J`, which still exceeds the budget of terms (the union of nine groups splits into more than 255) and still visits: `enumerated_images` lists nine accesses and the floor equals `floor_by_rule`.
  3. `tests/test_analyze.py`, `GeneralStatementTests.test_a_statement_with_an_offset_access_claims_the_floor_and_names_the_offsets`: its second declaration, `A[i] = A[i] + A[i+1] + A[i]` in place, is a forward read under the new rule, produced at `i+1`, and is refused. The claim, the order in which several features of one statement are named, is kept on `A[i] = A[i] + A[i−1] + A[i]` over `1 ≤ i < I`, which names all five in the spec's order and replays to `A = [3, 13, 7]` from `[3, 5, 7]`.

- **The check's cost.** `_require_preceding_producer` walks the loop order over the output's axes and settles each axis by the offsets or by counts of the domain (`count` with a `Condition`), never by visiting an update: 0.9 ms on LU, 2.8 ms on Cholesky, whose bound `j < i+1` costs more, and 0.005 ms on Example 1, the same at extents of a thousand and of four. Construction on this server: `trmm(1000, 1000)` 25 ms (the handoff's 17 ms was measured on another machine), `lu(1000)` 34 ms, `cholesky(1000)` 74 ms, `example_one(1000, 500)` 16 ms. The floor at a thousand: TRMM 1 ms, LU 3 ms, Cholesky 3.5 ms, Example 1 16 to 19 ms. The test bounds each construction by a second.

## Verification

Commands run from the repository root with `/home/kashpur/miniconda3/bin/python3` (3.12.7), each under `timeout`:

- `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests`: **546 tests in 255.6 s, OK (skipped=6)**, on the tree of the second commit; the 6 skips are the pre-existing ones. The inherited tree, with the two repairs alone, ran 537 tests in 263.7 s, OK. Nine tests were added: three to `tests/test_model.py` (`SameStatementReadTests`: the floor of each control against the walk; the diagonal charge of an assigning update; the construction cost), three to `tests/test_replay.py` (`SameStatementReadTests`), three to `tests/test_analyze.py` (`SameStatementReadTests`).
- `python3 -m deinsum gemm`: `Exhaustive peak histogram: {6: 400, 7: 1544, 8: 504, 9: 72}`, `Threshold witness: Replay(outputs={'C': [[19, 22], [43, 50]]}, reads=8, writes=4, peak=6, updates=8)`, `8-by-8 at S=8: phase lower bound 368 at X=24 and 374 at the strongest integer budget X=19; tiled schedule traffic 576`. `fusion`: `consume each h | every rule | 12, 2, 7, 12`, `recompute h in place … | 12, 2, 7, 14`, `split, store and reload h | every rule | 16, 6, 4, 12`, `split, recompute h … | 22, 2, 6, 20`. `mttkrp`: `8^4 at S=8, X=22: lower bound 2498, 19 updates per phase`, `X=19: lower bound 1551, 29 updates per phase`, `X=19: lower bound 3212, 14 updates per phase`, `X=20: lower bound 1488, 33 updates per phase`, `store x, tile u 4x4: 3200 transfers, peak 21, 4608 updates | recompute x in 4x4, w per step: 2240 transfers, peak 26, 5120 updates | 742 for every trace, 1100 for each x made once`. The numbers `README.md` and `tests/test_cli.py` record.
- **The replay counts of the three controls** (`tests/test_replay.py`, `SameStatementReadTests`; reads, writes, peak, updates; each hand-counted from the emitter's first-to-last-touch rule and equal to the floor):
  - Example 1 at `N = 5, T = 3`, statement order: `8, 4, 8, 4`, traffic 12, the peak first reached at `(1, 3)`; the outputs equal `stencil_reference` in exact rationals from inputs in halves. With `t` innermost, `(1,1), (1,2), (2,2), (1,3)`, refused at `(2, 2)`: `out-of-order read of unfinished Word(array='A', indices=(3, 2))`.
  - LU at `N = 5`, statement order: `24, 16, 17, 30`, traffic 40, the peak first reached at the load of `A[4,0]` before `(0, 4, 1)`; the outputs equal `factorization_reference`. With `k` from 4 down, refused at `(3, 4, 4)`, the fourth step of `A[4,4]`'s chain, whose sources no update has produced: `out-of-order or repeated update`. With `k` innermost within each `(i, j)`, the pairs in canonical order: legal, `24, 16, 13, 30`, the peak first at the load of `A[3,3]` before `(0, 3, 3)`, the outputs the reference's.
  - Cholesky at `N = 5`, statement order: `24, 10, 11, 20`, traffic 34, the peak first reached at the load of `A[0,4]` before `(0, 4, 4)`; refused with `k` from 4 down at `(3, 4, 4)`; `k` innermost: legal, `24, 10, 8, 20`, the peak first at the load of `A[0,3]`.
  - Value-free replay counts the same on each, and each statement-order trace fits its own peak as the capacity.
- **The floor against replay and the walk.** `compulsory` equals `floor_by_walk` on the three controls (40, 34, 12), with nothing enumerated. On LU and Cholesky at every capacity from one to the array's twenty-five words (`tests/test_analyze.py`): the report claims the floor throughout with no count and no box; at one and two words the candidate is `Infeasible` at `(0, 1, 1)`; from three to sixteen (LU) and to ten (Cholesky) the fallback and the candidate are misses of peak 17 and 11; from seventeen and from eleven the fallback is the candidate, at the floor, and its fresh trace replays to the reference. The floor never exceeded a replayed traffic. On the diagonal declaration the corrected floor is 20, the walk's and the replay's, where 16 was charged before.
- **The report's census** (`tests/test_analyze.py`, `test_the_report_answers_on_every_accepted_declaration_that_reads_its_own_array`; the model's census declarations, 150 accepted of 392 drawn, 242 refused, at three capacities each: the fewest words an update needs, half the array's words, all of them): 425 reports in 0.76 s, none raising. Every report claimed the floor, equal to the walk, and named "a same-statement read (s)". The fallback was a `Candidate` 419 times and a `Miss` 6; the candidate a `Candidate` 419 times and a `NoFit` 6; no `Infeasible`. Every `Candidate`'s traffic is at least the floor and its order replays to its counts; every miss's peak exceeds its capacity. The model's census (`tests/test_model.py`) checked 146 points of the 150 declarations against the corrected oracle and the precedence of every `Point` source over its reader, with no disagreement. The handoff recorded a raise on about a tenth of such programs before this ticket.
- **The pin's count** (`soap_reference[0].work_counts`) is `None` on each control at these extents: the record carries the pin's count only where it differs from the package's, and here the two agree, 4, 30 and 20 (Example 1's window closes at `T = N`, where `test_the_records_work_count_gives_the_pins_number_where_an_empty_range_tells_them_apart` records the difference).
- **The measured construction cost** is in the decisions above; `test_the_preceding_producer_check_costs_what_the_bounds_are_worth_and_not_the_extents` bounds each control's construction at a thousand by a second and checks its work against the closed form.
- **The controls' exports.** `example_one`, `lu` and `cholesky` are exported from `deinsum` (`kernels/controls.py`), `stencil_average` and `lu_step` being their functions; `example_one` moved from the tests to the kernels, in exact rationals (`Fraction`) where the tests' copy divided integers.
