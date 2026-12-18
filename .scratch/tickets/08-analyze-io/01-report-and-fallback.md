# 01: Analyze an unfamiliar declaration and replay a fallback

**What to build:** The smallest complete [spec 08](../../specs/08-analyze-io.md) interaction: give `analyze_io` an ordered `Program`, capacity and optional recomputation rule, inspect the compulsory floor, request a trace, and replay it.

**Spec:** [08 — Analyze I/O](../../specs/08-analyze-io.md)

**Prerequisites (complete):** [06/04 — Verified upstream records](../06-upstream-soap/04-close-remote-evidence.md) and the [review of 07/04–06](../../HANDOFF.md#review-of-the-pre-08-corrections). This ticket uses [protected operand uses](../07-recomputation/05-operand-uses.md) and [rule snapshots](../07-recomputation/06-rule-snapshot.md). The corrected factor projections are needed for 08/04.

**Status:** ready for implementation; not started. See the [handoff](../../HANDOFF.md#queue) for the existing fallback's measured cost and the [suggested skills](../../HANDOFF.md#suggested-skills).

- [ ] Derive the SDG from the declaration. Explain the compulsory-only result and fallback using declared names. Obtaining the symbolic report needs neither scalar enumeration nor inputs.
- [ ] For the [weighted-sum example](../../../README.md#planned-automatic-io-analysis), request a fresh candidate and check its result and peak by independent replay. Preserve ordered reductions and final stores when the fallback releases and reloads words. Distinguish an infeasible capacity, the absence of a fitting candidate, and the absence of a stronger proof. Statement order with release between statements already replays it at 16 transfers and peak 5: the cost the fallback should at least match.
- [ ] At `S=5` obtain `score=15`, `peak ≤ 5` and `12 ≤ lower_bound ≤ traffic`. Check that repeated requests produce fresh traces with identical results. Test `False`, the default and a mapping; the report retains the effective rule even if the caller changes the original mapping.
- [ ] Return a plain-data compulsory certificate; asking only for the report on large extents must not enumerate points, traces or numerical inputs. A feasible capacity where this generator misses is a different result from one below a required update's distinct-word count. Report which words caused a failure of the fixed release policy.
- [ ] Count candidates without numerical values, as the [spec](../../specs/08-analyze-io.md#public-interface) requires of `candidate_trace`: by the decision below, the same engine with `inputs=None`. Check that both give the same reads, writes, peak and executed updates on one trace, and that an item which is neither `Point` nor `Move` raises the same `ValueError` in each.

**Decisions taken on 2026-12-19**, after the [review of the records](../../HANDOFF.md#follow-up-review-of-the-records):

- **Value-free counting is public.** `replay`, `replay_candidates` and `best_feasible_candidate_by_replay` accept `inputs=None`. The same engine checks legality and counts; `Replay.outputs` is `None` and inputs are not validated. The ranking key (traffic, peak, executed updates) is defined once, on `Replay`.
- **Selection and trace are two members.** `report.candidate(strategy=None)` returns one of three typed outcomes: a `Candidate` (its strategy, order and counted cost), a `NoFit` (one miss per generated order with its peak, the words resident at that peak and the operation that reached it) or an `Infeasible` (a prescribed update and its distinct words). It is computed once per strategy. `report.candidate_trace(strategy=None)` returns a fresh trace of the selection or raises `ValueError` naming the outcome. The README example needs no change.
- **Reuse passes strict replay.** Orders of the `reuse` strategy are generated and measured under `False`; orders of `recompute` under the report's rule. Here both strategies try statement order with release, then statement order retaining intermediates; that order breaks ties.
- **The rule is exposed for replay.** `report.recomputation` is a read-only mapping of every intermediate to its permission, resolved once, which `replay` accepts.
- **Infeasibility is symbolic.** `Program` finds, from access patterns and extents, a prescribed update needing as many distinct words as any other; the report names that update and its words and generates nothing. Two same-named accesses coincide everywhere only when their labels match or unit extents force it.
- **Certificate and outcomes are typed from the start.** The compulsory certificate, the three outcomes and the strategy record are frozen dataclasses of plain data, so 08/02–04 extend them; `PhaseBound.scope` stays text until [08/04](04-shared-products.md).

Three commits, each passing the full package suite: replay counts without values and names the peak words; schedules gain candidate orders and `Program` the widest update; `analyze_io` returns the report.
