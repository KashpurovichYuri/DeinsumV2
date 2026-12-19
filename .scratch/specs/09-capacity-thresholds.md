# Report the compulsory-traffic threshold and the excess below it

**Status:** drafted on 2026-12-19; its [seams](#public-interface) await agreement and it has no tickets yet. It starts after [08 — Analyze I/O](08-analyze-io.md) closes. Its numbers were measured with the package on the day of drafting, as the [testing decisions](#testing-decisions) record.

## Problem statement

`analyze_io` answers how much traffic every schedule must pay at a capacity with the larger of the compulsory floor and the capacity term. For every finite program there is a capacity from which the floor is attainable, and below it every schedule pays more. For a GEMM the capacity term certifies most of that excess. For a statement whose least-weight cover has exponent one, such as fusion, MTTKRP's product and both statements of dense RI-TJ, the capacity term is above the floor only at three words. From four words up to the threshold the report certifies only the floor although replayed schedules cost more: the weighted sum at five words has a floor of 12, a fallback of 16 and an attainable 14 at six.

A researcher with a small fast memory cannot learn from the report which capacity makes the floor attainable, nor what less memory costs. The first target is dense RI-TJ, Eq. 9 of the RI paper with the transformed integrals supplied.

## Solution and user stories

The report states the compulsory-traffic threshold when the declaration admits a proof, with a certificate of plain data and an order that attains the floor there. Below the threshold its lower bound includes what a residence argument proves. RI-TJ is declared beside the three examples, and its blocking orders are offered as replayable candidates. The same threshold is reported for fusion, MTTKRP and GEMM where it is known, and named as unknown where it is not.

1. As a researcher with a small fast memory, I want the least capacity at which compulsory traffic is attainable, so that I can size the memory before choosing a schedule.
2. As a reader, I want the threshold to come with a certificate naming the rule, the cut and the words that must be resident there, so that I can check necessity without trusting a search.
3. As a schedule author, I want an order that attains the floor at the threshold and replays to the right numbers, so that sufficiency is measured and not asserted.
4. As a researcher below the threshold, I want a lower bound above the floor with its reason, so that I know what the missing words cost.
5. As a chemist, I want dense RI-TJ declared like the three examples and analyzed by the same call, so that its result compares with GEMM's and MTTKRP's.
6. As a reader of the RI paper, I want its blocking schedules replayed with actual block widths, edge blocks and final stores, so that measured traffic replaces leading estimates.
7. As a researcher comparing rules, I want to see when a threshold is proved under the strict rule only, so that permission to recompute is not silently assumed away.
8. As a reviewer, I want the tiny exact search to remain the oracle at small extents, so that a proof that disagreed with it would be caught.
9. As a researcher of the earlier examples, I want fusion's, MTTKRP's and GEMM's thresholds reported in the same shape, so that the threshold is one ingredient of every report and not a chemistry exception.
10. As a reader, I want a threshold the package cannot prove reported as unknown with its reason, so that a missing number is not read as the floor being free.
11. As a maintainer, I want each proof stated as a rule whose assumptions are checked on the declaration, so that no kernel name is recognized.
12. As a user of the command, I want a fourth example choice for RI-TJ, so that I can reproduce the comparison without writing a declaration.

## Public interface

| Operation or result | Contract |
|---|---|
| `report.threshold` | The least capacity in words at which the compulsory floor is attainable under a named rule, when the declaration's structure admits a proof; otherwise `None`. It names that rule, the order family that attains it, and carries a certificate of plain data: the cut and, for each word resident there, why it must be. |
| `report.lower_bound` below the threshold | At a capacity below a proved threshold, the largest of the compulsory floor, the capacity term and the proved excess, naming which is claimed. |
| `ri_tj(nao, naux)` | A declaration beside the three examples: `V[p] = Σᵢⱼ E[p,i,j]·D[i,j]`, then `J[i,j] = Σₚ E[p,i,j]·V[p]`, with `J` the only output and extents `N_AO`, `N_AO`, `N_aux`. |
| `python -m deinsum ri-tj` | A fourth example choice printing the floor, the capacity term at each capacity, the threshold and the replayed blocking orders. |
| `min_capacity_at_compulsory_traffic(program)` | Unchanged: the strict exact threshold of a tiny program and the oracle of these proofs. |
| `report.candidate_trace()` and `replay` | Unchanged: they count and check RI-TJ's orders as they do the other examples'. |

The seams are the existing ones, `analyze_io` with its report and `replay`, and the kernels declaration. The report gains one field; nothing else is added for a caller to learn.

## Implementation decisions

- **Prove necessity by a cut.** For any trace of compulsory traffic there is a moment at which named words are resident together: a live accumulator that is not yet final, a once-read input with a remaining use, the operands of the pending update. The certificate states the moment and each word's reason as plain data, and the package checks the reasons against the declaration. For dense RI-TJ the claim is `2M+2` words when `P=2` and `3M+1` when `P≥3`, with `M=N_AO²` and `P=N_aux`.
- **Prove sufficiency by an order that replays.** The p-slab order is one emitter group: for each `p`, finish `V[p]` from all `(i,j)`, then update every `J[i,j]` at that `p`. Measured on 2026-12-19: it attains the floor `PM+2M` with the right numbers and peaks at `3M+1` for `P≥3` (13, 28, 49 and 193 words at `(N_AO,P)` of `(2,3)`, `(3,3)`, `(4,5)` and `(8,8)`) and at `2M+2` for `P=2` (10 words at `(2,2)`); one word fewer refuses the trace. The peak is reached in three ways: a first slab holds `D`, the `E` slab, `V[0]` and the first `J` accumulator; a middle slab holds `D`, the `J` accumulators, the `E` slab and one `V` word; in the last slab each `D` word is released as it is used, which is why two slabs never need `3M+1`.
- **Name the rule.** The tiny search and these proofs are strict. `V[p]` has a reader per output, so permission to recompute may lower the threshold, as the glossary's exhaustive-search entry records. The report states the strict threshold as such, and a threshold under permission only when it is proved.
- **Bound the excess below the threshold by residence.** Compulsory traffic needs `D`, the `J` accumulators, the current `E` slab and the current `V` word together. A schedule that cannot hold them pays for what it drops. Each such statement is data of the same certificate shape, checked on the declaration, and adds to the lower bound only where it is proved.
- **Offer the blocking orders as candidates.** Streaming by `p` is the attaining order. Blocks of separated `V[p]` follow the RI paper's algorithms. Both are counted by the same value-free replay at equal capacities with actual block widths, edge blocks and final stores. The leading estimates of the plan, `5PM` and `(2+3/S)PM`, are compared with the measured costs and not adopted.
- **Report the earlier examples in the same shape.** Fusion's six words come from note 4 with its premise checked on the declaration. MTTKRP's eleven at `2⁴` is by exhaustion, so its necessity is named as unproved. GEMM has the tiny exact threshold only.
- **Keep the seams.** A proof or an order deepens the module that owns it: thresholds beside the phase bounds, the declaration and its orders in the kernels module. The report selects among what they return and proves nothing itself. The project instructions name three example choices; the fourth changes that line.

## Testing decisions

- A good test crosses the public interface only: `analyze_io`, `report.threshold`, `candidate()` with `candidate_trace()`, `replay`, and the tiny search as oracle. The proof helpers get no tests of their own, and each test is named for one claim with its inputs and expected result.
- Prior art: `tests/test_analyze.py` for the report interaction, `tests/test_exact.py` for the tiny oracle, `tests/test_mttkrp.py` for a kernel's families and witnesses, and `tests/test_cli.py` and `tests/test_readme.py` for the command and the README blocks.
- Controls, all measured with the package:
  - RI-TJ at two AOs: the exact strict thresholds are 10 words at `P=2`, 13 at `P=3` and 13 at `P=4`; the floors are 16 and 20; the tiny orders replay to them.
  - RI-TJ above the tiny sizes: the p-slab order attains the floor at the peaks listed above, to eight AOs.
  - The capacity term of each RI-TJ statement exceeds the floor only at three words: 757 against 640 at eight AOs and eight auxiliaries.
  - Fusion: 14 transfers at six words. MTTKRP at `2⁴`: 21 transfers at ten words and 20 at eleven.
- An exact least traffic at an arbitrary capacity is out of scope, so an excess bound is checked where a replayed schedule attains it, and by the thresholds at both ends.

## Out of scope

Raw RI-J (Eq. 6), the transform (Eq. 8) and RI-K (Eq. 10), which follow as separate specs once this one closes. Permutational symmetry and triangular domains, sparse integrals, distributed execution, reassociation and split reductions. The paper's wall times, which measure its implementation and not transfers in the dense sequential model. The joint MTTKRP budget, an independent line of the [plan](../plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md#8-after-the-baseline-analysis).

## Further notes

The [plan](../plans/deinsum-plan-2026-12-14-recomputation-then-analyze-io.md#8-after-the-baseline-analysis) holds the regime table this milestone completes and the stages that follow. [08/03](../tickets/08-analyze-io/03-statement-groups.md) already takes the two-statement program as its unfamiliar control and reports the floor; this milestone adds the threshold and the excess.
