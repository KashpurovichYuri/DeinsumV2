# 09/02: Make the certificate explain the count it claims

**What to build:** Resolve the remaining [08 follow-up](../../specs/09-analysis-and-ri.md#core-decisions)
before freezing results. Use the public report and proof records.

**Blocked by:** None.

**Status:** ready-for-agent

- [ ] Reproduce and record standards and spec findings separately for `f489f36...399d862`. Account for the streaming issue in [09/01](01-streaming-axis.md).
- [ ] `Stop.evaluated` counts budgets actually evaluated for a phase term. Exercise skipped zero caps and an independently enumerated small scan; retain the distinct through-budget and stop reason. Keep the `1³,S=1` GEMM infeasibility evidence.
- [ ] Make supply explanations agree with per-tensor permissions and both operands. Show the floor, raw term, applicability and selected value distinctly, including secondary counts below the floor and conditional counts above it.
- [ ] Preserve multiplicities in reference explanations, distinguishing occurrences from union-address charges. Use an unequal or repeated access that would catch omitted terms.
- [ ] Isolate the subgroup regression's independent guarantees, remove redundant checks and record dispositions for the design judgement calls. Attach public counterexamples and verification.
