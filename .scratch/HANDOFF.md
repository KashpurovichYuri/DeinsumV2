# Handoff: before milestone 08

**2026-12-19 — planning stop.** Milestones 06 and 07 are closed. The pre-08 fixes are at `8cf26bd`, the review corrections at `40464d1`, and the closure record at `a0973ef`; the records after `8cf26bd` have their [own review](#follow-up-review-of-the-records). **08 has not started.** When asked to begin, take [08/01 — Report and fallback](tickets/08-analyze-io/01-report-and-fallback.md) and its recorded decisions. Read the [public contract](specs/08-analyze-io.md#public-interface), the [weighted-sum example](../README.md#planned-automatic-io-analysis) and the [review cases by ticket](plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md#7-milestone-08-analyze_io). Check `git status --short --branch` on the implementation host; the compaction-setting edits are separate local work.

## Queue

**Why start here.** Today a caller must choose the bound, statement and schedule before learning what the declaration supports. Even without a stronger phase proof, every declaration already determines a compulsory floor: read each external input word once and store each final output word once. 08/01 should give the caller that guarantee and, on request, a schedule whose actual cost can be checked at the same capacity and under the same rule.

**What to implement first.** Drive the [08/01 ticket](tickets/08-analyze-io/01-report-and-fallback.md) through the public interaction `analyze_io(…)` → `report.candidate_trace()` → `replay(…)`.

1. **Build the symbolic report from the declaration.** [`Program.array_edges()` and `Program.compulsory`](../src/deinsum/model.py) already supply access-annotated edges (including accumulator self-edges) and the floor in scalar words. Bind the capacity and a validated snapshot of the rule. Give a plain-data certificate naming required inputs and final outputs, and explain why only the floor is claimed. Asking for the report alone on large extents must neither enumerate scalar points nor allocate inputs or traces.
2. **Generate and count only on request.** Start with [`schedule_in_statement_order(program, release_between_statements=True)`](../src/deinsum/schedules.py). Use the legality and accounting in [`replay.py`](../src/deinsum/replay.py) to measure candidates without numerical values. Versions, coverage, capacity, reads, writes, peak and executed updates must agree with numerical replay. Bind the rule before advancing any user iterator; a mutated mapping must not alter an existing report. Rank by traffic, then peak, then executed updates, then supplied order. Return a fresh executable trace on each successful request.
3. **Check the first result against an existing witness.** For the README's `h = A v; score = h · w`, `S=5`, the floor is **12** (six `A`, three `v`, two `w`, one final store). Statement order with release returns **`score=15`, 13 reads, 3 writes, peak 5, 8 updates**, under `False`, `True` and `{"h": True}`. Thus the fallback can already deliver 16 transfers. The separate strict exact search finds a compulsory threshold of four over 35 legal orders; attaining the global minimum is not an 08/01 acceptance condition. Request the trace twice and independently replay it using the report's effective rule.
4. **Distinguish failures.** At `S=2`, scalar `x=a*a` fits; matrix square of side two has a required update needing `A[0,1]`, `A[1,0]` and `C[0,0]` simultaneously. Two tensor names can mean three distinct words. In contrast, a legal candidate that exceeds `S` proves only that candidate missed. An illegal trace raises even if its prefix already exceeded `S`; an item that is neither `Point` nor `Move` should give the same `ValueError` in counting and numerical replay. A declaration with no stronger proof still gets the compulsory floor.

Then follow the dependency order: [08/02 — single-statement proof and tile](tickets/08-analyze-io/02-projections-and-tile.md) → [08/03 — statement groups](tickets/08-analyze-io/03-statement-groups.md) → [08/04 — shared products](tickets/08-analyze-io/04-shared-products.md). Keep the existing single-letter axes, standard-library-only package and published MTTKRP traversal. Compare a bound and a replay at the same `S` and under the same ordered arithmetic and rule; a permitted repeat does not allow reassociation.

**After 08:** the [plan](plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md#8-after-the-baseline-analysis) records two independent lines of work:

- **Strengthen the MTTKRP mixed proof.** Sharing one phase budget across the canonical tensors gives a fixed-`X=19` bound of 2,365 at `8⁴,S=8`. The integer cap was checked; the package's baseline is still 1,551. The new number is neither a measured schedule nor required of 08/04.
- **Start chemistry with dense RI-TJ, Eq. 9.** Supply the transformed integrals; keep the auxiliary and both AO indices explicit. At two AOs, strict exhaustive thresholds are ten words for two auxiliaries and thirteen for three. General thresholds and small-memory blocking estimates need their own proof and replay. Raw RI-J (Eq. 6) has an extra metric contraction and different liveness. The transform and RI-TK are later candidates.

The PDFs of notes 1–3 lag their sources; refreshing them is separate work.

## Suggested skills

- Use `implement` with **08/01** as its ticket, or `tdd` alone where that skill is not installed. [Spec 08](specs/08-analyze-io.md) is approved and its four tickets exist; reserve `to-spec` and `to-tickets` for a new milestone or a changed mathematical contract.
- Use `codebase-design` for the report and the shared replay implementation; `tdd` for the public weighted-sum interaction, then the rule, failure and large symbolic cases. Run focused tests during implementation and the full package suite at closure.
- Use `code-review` on the pinned implementation range; record **standards** and **spec** findings separately, along with the revision and verification evidence in the ticket. The project workflow and skill locations are in [AGENTS.md](../AGENTS.md#working-together).

## Review of the pre-08 corrections

The proof and failing witnesses are at `30b5c4b`. The implementation review covers **`git diff 30b5c4b...8cf26bd`**. The earlier review of 07/01–03 is recorded in [07/03](tickets/07-recomputation/03-phase-proofs.md).

| Ticket and implementation | What was verified |
|---|---|
| [07/04 — Product projections](tickets/07-recomputation/04-product-projections.md), `e92b24a` | Check coverage in consumer coordinates, then sum weights by tensor to charge union addresses. At `S=51, X=128`, strict replay moves 11,264; only the compute-once claim survives and locality is unsupported. At `S=13, X=33`, the shared-factor witness satisfies locality, the local cap is 58 updates, and the conditional 136 transfers are attained. |
| [07/05 — Operand uses](tickets/07-recomputation/05-operand-uses.md), `9124557` | Protected-value liveness discharges both operand slots on a consuming update's first execution. The threshold theorem counts distinct consuming **updates**, which may read both slots. The strict two-word witness for `x=a*a; y=x*x` replays with one read and one write; a repeat cannot discharge another reader's use. |
| [07/06 — Rule snapshot](tickets/07-recomputation/06-rule-snapshot.md), `8cf26bd` | Replay, each emitted trace and each candidate family use one validated snapshot. Empty families validate the rule; a legal miss cannot hide an illegal suffix. |

**Standards:** independent review found two imprecise descriptions and one test gap. `40464d1` names the reduction-free producer checked by the factor proof, corrects the glossary to retain the pass supplying the update that reads it, and tests changing a rule between the emitter call and iteration. The reviewer also noted a repeated statement-volume calculation; both sites count the same declared domain, and this closeout leaves them in place.

**Spec:** independent review of the same range found no missing requirements, incorrect behaviour or scope creep across 07/04–06. Both independent reports were received after the initial usage-limit failures. The follow-up changes wording and test coverage; it adds no proof or scheduling behaviour.

**Repeat the checks.** From the root with Python ≥3.10, install with `python -m pip install -e .`, then run:

```sh
python -m unittest discover -s tests -v
python papers/notes/product_projections.py
```

At `8cf26bd` and again at `40464d1`, all **146 package tests passed**, including the three module commands and the tiny exhaustive searches. The [witness script](../papers/notes/product_projections.py) checked signed outputs, 3,456 points over 72 declarations (24 covered), and both projection inequalities on all 65,535 nonempty tiny subsets for each of distinct and shared factors. [Note 4](../papers/notes/recomputation.pdf) gives the argument; the finite checks do not prove the general case.

### Follow-up review of the records

The range `8cf26bd..4e46dea` holds the review follow-up, the closure record and the plan clarification; only `40464d1` touches code. Both axes reviewed it again with fresh contexts, and the record commit after this review resolves what they found.

**Standards:** one hard finding and six judgement calls, none in code. Two commit bodies name what changed without saying why the repository needed it. The judgement calls: the MTTKRP controls are restated in four record files; ticket 08/04 listed the completed 07/04 as a blocker under its old name; spec 07 and ticket 07/04 kept "one-step product" for the reduction-free product the package names; the glossary's exhaustive-search entry used an undefined "retained reader"; the suggested `implement` skill is not installed everywhere; and `test_bounds.py` had no maker with one declared reduction axis of extent one, the distinction the corrected wording makes. The five targeted checks passed: the docstrings match `_local_product_cap`, the extended emitter test fails under either lazy placement of the rule, the commit subjects conform, all 125 record links resolve, and the repeated statement-volume calculation is the same declared domain.

**Spec:** no missing requirement, and `40464d1` closes all three recorded findings. Two requirements lived only in the plan and this file: a `ValueError` for a trace item that is neither `Point` nor `Move`, since numerical `replay` raised `AttributeError`, and two 08/02 controls, the four-term cover and the rational primal/dual check. Both are in their tickets now. One recorded number could not be reproduced, the paired-projection count of ticket 07/05, which nothing retains; the ticket says so. Every other number, the three module commands and all 146 package tests reproduced.

The [08/01 decisions](tickets/08-analyze-io/01-report-and-fallback.md) were taken after this review and are recorded in the ticket.

## Decisions to accept for 08

The required behaviour is in the [spec](specs/08-analyze-io.md#implementation-decisions). The following implementation choices belong to the named tickets:

- **08/01 — value-free replay.** One implementation owns legality and counts. [Decided in the ticket](tickets/08-analyze-io/01-report-and-fallback.md): values are optional inside the existing engine and public, and `candidate()` separates the selection from the fresh trace that `candidate_trace()` returns. Public numerical replay remains the independent check on the returned trace.
- **08/02 — covers.** Matrix square tests coverage on accesses and budgeting their union by tensor. The four-term cover in the plan tests an optimal face with no all-positive vertex. Check a rational primal/dual pair for an optimal-exponent claim; check the finite constant and any equality tile separately. Neither case needs a new reproduction run. Both controls are now in [08/02](tickets/08-analyze-io/02-projections-and-tile.md).
- **08/02 — finite tiles and budgets.** Document the finite box neighbourhood including a span per tensor: at `8⁴, S=8` a `4×1` MTTKRP box with `w` held for one `(j,k)` step peaks at seven. Decide empty-span behaviour and how to use `box_updates(..., within_step=…)`. For the integer-budget search, justify a stop accounting for **each** floor in the cap. Handle exponent one separately. A small independent target is `3³` GEMM at `S=3`: compulsory 27, phase bound 30 at `X=9`, strongest 39 at `X=6`.
- **08/03 — grouping.** Prove the budget for addresses resident at entry, loaded, or created with a justified charge. In fusion, completing `h` from a saved prefix does not pay for all its factors in that phase. A schedule for one selected grouping supplies an upper bound; summing group lower bounds requires accounting for shared transfers.
- **08/04 — proof scope.** Represent the rule, tensors made once and any phase-local premise with its budget as checkable data. At `8⁴, S=8`, the MTTKRP controls are **2,498** for compute-once `x` (`X=22`), **1,551** for every permitted trace (`X=19`), **3,212** only under phase locality (`X=19`). A best supplied schedule has only its measured cost. The global compulsory threshold of eleven under both rules was established by exhaustion at `2⁴` only.

## Decisions taken on 2026-12-15 for 06/04 and 07

The [06 closure ticket](tickets/06-upstream-soap/04-close-remote-evidence.md) and [observed findings](specs/06-upstream-soap.md#findings-and-what-we-reuse) retain the capture decisions. Use those records when comparing groups and SOAP expressions. The open solver's replies and DaCe's observed decisions have different provenance; MATLAB was never observed. No recapture is needed for 08/01.

The reproduction has its [own environment](../repro/upstream-soap/README.md). From `repro/upstream-soap/` run `python -m unittest discover -s . -t . -p 'test_*.py'` in that environment. At closeout the local harness run passed 65 tests and skipped two requiring the live pinned DaCe checkout; it did not produce new records. Earlier design experiments and remote environment notes are available with `git show 30b5c4b:.scratch/HANDOFF.md`.
