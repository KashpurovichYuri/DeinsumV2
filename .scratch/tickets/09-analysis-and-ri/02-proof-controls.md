# 09/02: Make the certificate explain the count it claims

**What to build:** Resolve the remaining [08 follow-up](../../specs/09-analysis-and-ri.md#core-decisions)
before freezing results. Use the public report and proof records.

**Blocked by:** None.

**Status:** closed on 2026-12-25 at `286eaf7`, after [09/01](01-streaming-axis.md). Implementation range: `ced0e33...286eaf7`.

- [x] Reproduce and record standards and spec findings separately for `f489f36...399d862`. Account for the streaming issue in [09/01](01-streaming-axis.md).
- [x] `Stop.evaluated` counts budgets actually evaluated for a phase term. Exercise skipped zero caps and an independently enumerated small scan; retain the distinct through-budget and stop reason. Keep the `1³,S=1` GEMM infeasibility evidence.
- [x] Make supply explanations agree with per-tensor permissions and both operands. Show the floor, raw term, applicability and selected value distinctly, including secondary counts below the floor and conditional counts above it.
- [x] Preserve multiplicities in reference explanations, distinguishing occurrences from union-address charges. Use an unequal or repeated access that would catch omitted terms.
- [x] Isolate the subgroup regression's independent guarantees, remove redundant checks and record dispositions for the design judgement calls. Attach public counterexamples and verification.

## Plan

1. **Count evaluations where a term is taken.** Keep `phase_bound` responsible for `Stop`. Distinguish a budget used to test a cap or a stopping inequality from one used to compute a traffic term. Check the first feasible budget, an envelope stop and a linear right-end stop against tiny integer examples.
2. **Explain the same proof the report selects.** Use the report's resolved permission set, `Scope.covers` and the existing `PhaseBound` fields for every comparison, including the finite count at the continuous reference budget. Keep `GroupCertificate.claim` and the whole-program maximum responsible for selection. Ask `makes_once` about the concrete supplied box, including both operand slots. Check strict, default and selective rules through `analyze_io`.
3. **Account for occurrences before writing expressions.** Match projected accesses to the entries kept by the pinned degree rule with tensor identity and multiplicity intact. Keep this calculation separate from `ChargedClass`'s union of addresses. Check a repeated operand and an internal product whose size coincides with an input.
4. **Separate evidence.** Check the external reader through the fused reference, and the placement of nonmembers through generated `BoxSequence` traces and signed replay. Verify the installed package, the pinned comparison and the independent phase scans before [09/03](03-baseline.md).

## Follow-up to `f489f36...399d862`

I checked the [08 review range](../08-analyze-io/04-shared-products.md#verification) and ran the public controls against `git archive` copies of `src/deinsum` at `399d862` and `ced0e33`. The findings below reproduced at both revisions. The separate short-extent streaming failure was already closed in [09/01](01-streaming-axis.md#streaming-and-execution): at `(8,2,8,8), S=64` the generated cut now streams `j` and cuts `k` by four. The [full-width partition correction](01-streaming-axis.md#full-width-blocks) also stands.

### Standards

- **One test was answering several questions.** The fan-out case mixed the fused data of `(h,y)`, a fallback miss and two subgroup orders. [The report test](../../../tests/test_analyze.py) checks that the outside reader `z` keeps `h[i,j]` in the reference and prevents a supplied tile. [The schedule test](../../../tests/test_schedules.py) takes the generated unit boxes of `(h,y)` and `(h,z)` from `candidate_orders`. Both visit eight `h`, four `y`, four `z` updates in order and replay at four words under `False`, giving `y=[6,-4]`, `z=[18,-1]`. In the second order the nonmember runs **between** the members.
- **Remove checks that give the same evidence.** Share the [fan-out declaration](../../../tests/declarations.py), keep fallback outcomes with the fallback tests and check each reason for excluding a supply with its own declaration. The final output read by another statement now has a signed replay checking both outputs and four stores instead of accepting either a candidate or a miss. One signed replay of the generated `8⁴` cut checks both cost and output. Keep the independent tiny order counts and the hand-order comparison.

### Spec

**Budget search.** The scan skipped zero caps but counted them in `through − S`. The linear search also counted the right end at which the stopping inequality alone sufficed. Here `W` is prescribed work, `c` the integer cap and `A=0`.

| `S, W`, cap | Raw term and winning `X` | Stop and `through` | Evaluated before → after |
|---|---|---|---|
| `1, 1`, `⌊(X/3)^(3/2)⌋` | 0 at 3 | work fits one phase, 3 | 2 → 1 |
| `1, 8`, same cap | 21 at 4 | envelope, 7 | 6 → 5 |
| `3, 10`, `⌊X/2⌋` | 16 at 19 | right ends, 5 | 4 → 3 |

[The independent integer scan](../../../tests/test_bounds.py) uses `isqrt(X**3 // 27)`: `X=2` holds nothing, `3…7` give five evaluated terms, and `3…12` cover the entire search through the first cap of eight. At `W=1`, `analyze_io(gemm(1,1,1), 1)` gives cap and last phase one at `X=3`; `candidate()` still proves `Infeasible` because `A[0,0]`, `B[0,0]` and `C[0,0]` must coexist. For the linear cap the evaluated right ends are 19, 9 and 7. At 5 the upper estimate `2(10+4)−3·4=16` ties the best; subtracting 17 artificial marks on both sides preserves the stop and gives raw term −1. The [note's full scan and integer skip](../../../papers/notes/strongest_budget.py) now also skip zero-cap probes in their evaluation counts.

**Which proof won?** The dot product of length eight at `S=3` gave a secondary 9 at `X=6` without comparing it to the floor. Both it and the best 12 at `X=15` give 17 after the floor. A conditional count or a count at the continuous reference budget could instead show just its raised value. For `analyze_io(mttkrp(n,n,n,n), 8)` the consumer's raw terms are:

| `n` | Compute `x` once | Mixed, every rule | Phase-local only | Compute once at reference `X=24` | Selected by default |
|---|---:|---:|---:|---:|---|
| 2 | 3 | 4 | 11 | −8 | floor 20 |
| 3 | 29 | 28 | 60 | 21 | floor 54 |
| 4 | 123 | 91 | 198 | 112 | floor 112 |
| 8 | 2,498 | 1,551 | 3,212 | 2,464 | mixed 1,551 |

At `n=3` the 60 needs phase locality at `X=14`. At `n=8` the 3,212 needs it at `X=19`. No recomputation rule guarantees that premise. The reference-budget column is a finite count for `u` alone; the continuous fused leading term at `n=8` is 3,072. Neither replaces the applicable integer maximum.

**Which product may repeat?** With an unrelated `y` beside `8⁴` MTTKRP, the incoming and cut descriptions were identical for `{"y": True}` and `{"y": True, "x": True}`. The first protects `x` and claims 2,498; the second admits the cut repeating `x` and claims 1,551. A producer outside a statement group can still supply its consumer in the same counting phase. For `x[i,j,k]=a[i,k] b[k,j]` at `(3,3,2)`, `S=8`, an uncut `2×2` box reducing `x[i,j,k] x[i,j,k]` makes each `x` once. Change only the second slot to `x[j,i,k]`: the box needs permission. The old description said “makes x again” for both. The generated orders replay at 36 and 44 updates respectively.

**Which occurrence survived?** At `(i,j)=(2,3)`, `x[i,j]=a[i,j] a[i,j]` listed three `i*j` terms and recorded one, yet said “keeps the same terms”. It now names the dropped second `a` and reduction-free `x`. The proof sums the two weights on `a` to `2/3` and charges its union once; six reads and six final stores are compulsory. For `x[i,k]=A[i,k] B[k]`, `U[i]=Σ_k x[i,k] A[i,k]`, matching by size alone wrongly credited the external `i*k` to the omitted internal `x`. Matching by array and base access keeps it with `A`.

## Design decisions

- **Keep the existing interface.** [The search](../../../src/deinsum/bounds.py) records each actual term evaluation. [The report](../../../src/deinsum/analyze.py) renders `PhaseBound` and `Scope` through one comparison for primary, secondary, mixed, conditional and reference-budget counts. `GroupCertificate.claim` filters by the resolved permissions; the certificate compares the winning term with the floor, retaining the floor on ties. The reuse certificate states its own strict rule. Leave a common interface for distinct proof methods to [09/14](14-proof-selection.md).
- **Reuse the schedule's decision.** `Group.tile` remains a proposal. `makes_once` checks both operand maps, split free axes and reduction blocks for cut and uncut boxes. `candidate_orders` filters the family and `replay` checks a concrete trace. Formatting needs no candidate search.
- **Adopt** the [pinned `SoapStatement`](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/soap.py#L517-L589) array/base-access accounting and positive coefficients within one degree of the leading term (leading degree capped at three). **Adapt** the [merge of equivalent products](https://github.com/spcl/dace/blob/7688e07e522aaeeae91d216bd856d3fcfa2b9a97/dace/transformation/estimator/soap/soap.py#L800-L814) to compare occurrences before combining like terms. Retain the ordered maps for execution and the `beyond` caveat where the declaration cannot settle upstream loop dimensions. **Replace** parsing the printed sum with matching each retained entry at most once. The [pinned procedure check](../../../repro/upstream-soap/test_reference.py) supplies one base access for the repeated operand on a hand-built statement; this checks `calculate_dominator_size`, not frontend handling of shared inputs.

## Verification

The new scan, permission and multiplicity regressions failed before the corrections. On the implementation tree at `286eaf7`:

| Environment and command | Result |
|---|---|
| [Editable install](../../../README.md#run-the-examples), Python 3.12.9 with SciPy 1.18.0, `python -m unittest discover -s tests -v` | All **282** passed, including HiGHS, executable docstrings, both README examples and the three module commands. |
| Same environment, `python papers/notes/strongest_budget.py --all` | Every scan maximizer check and replay table passed. At `8⁴,S=8` the MTTKRP family winner moves 5,248 words at peak seven for 4,608 updates. The hand order moves 5,312 at peak seven for 5,120 updates and matches its independent trace. |
| [Pinned reproduction](../../../repro/upstream-soap/README.md#run-it-on-a-remote-server), Python 3.10.22 with SymPy 1.9, from `repro/upstream-soap`: `python -m unittest discover -s . -t . -p 'test_*.py'` | All **73** passed, including the six reference tests and the added hand-built repeated operand. |

[09/03](03-baseline.md) can freeze the sequential controls from this revision. The corrected evaluation totals affect the small probes above; the published Part B rows and the family costs reproduced.

### Review of the implementation

The range `ced0e33...286eaf7` was reviewed on both axes when [09/03](03-baseline.md#review-of-the-corrected-baseline) froze the baseline, each axis in a separate context. The standards findings and the follow-up that closed them are recorded there. The reference of that ticket now also freezes this one's numbers: its control “GEMM `1³` at `S=1`” keeps the phase count that the infeasibility test no longer asserts.
