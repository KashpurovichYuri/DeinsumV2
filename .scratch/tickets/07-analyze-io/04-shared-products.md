# 04: Analyze intermediates shared across consumers and phases

**What to build:** Extend [statement-group analysis](../../specs/07-analyze-io.md) to shared products using the [upstream MTTKRP comparison](../06-upstream-soap/03-mttkrp.md). A consumer may execute in a different phase from its producer or another consumer.

**Spec:** [07 — Analyze I/O](../../specs/07-analyze-io.md)

**Blocked by:** [03 — Compare statement groups](03-statement-groups.md).

**Status:** blocked

- [ ] Derive the applicable projections for local and incoming products, or justify charging product creation once for all consumers and correcting back to physical transfers. Explain the chosen bound using the declaration; the four local projections alone do not cover the whole program.
- [ ] At all extents eight and `S=8`, recover or strengthen the justified joint bound of 2,464, which is 2,498 at `X=22`. Use the two proofs at `X=20` from spec 06 to distinguish the effect of accounting from changing the budget.
- [ ] At all extents two, compare against the independent 21-transfer witness at ten words and 20-transfer witness at eleven, at their respective capacities. Replay the generated order and label its cost as a candidate, even if it matches a retained witness.
