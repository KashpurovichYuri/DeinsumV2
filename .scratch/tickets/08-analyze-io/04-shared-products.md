# 04: Analyze intermediates shared across consumers and phases

**What to build:** Extend [statement-group analysis](../../specs/08-analyze-io.md) to shared products using the [upstream MTTKRP comparison](../06-upstream-soap/03-mttkrp.md). A consumer may execute in a different phase from its producer or another consumer.

**Spec:** [08 — Analyze I/O](../../specs/08-analyze-io.md)

**Blocked by:** [03 — Compare statement groups](03-statement-groups.md).

**Status:** blocked

- [ ] Derive the applicable projections for local and incoming products, or justify charging product creation once for all consumers and correcting back to physical transfers. Explain the chosen bound using the declaration; the four local projections alone do not cover the whole program.
- [ ] At all extents eight and `S=8`, reproduce the [07 proof controls](../../specs/07-recomputation.md#schedules-and-proofs-to-compare) from the declaration: 2,498 at `X=22` with compute-once `x`; 1,551 at `X=19` under mixed supply; 3,212 only with its phase-local premise. Use the two proofs at `X=20` from spec 06 to isolate the effect of accounting. Annotate conditional claims; never silently promote them to `report.lower_bound`.
- [ ] At all extents two, compare against the independent 21-transfer witness at ten words and 20-transfer witness at eleven, at their respective capacities. Replay the generated order and label its cost as a candidate, even if it matches a retained witness.
- [ ] Generate a legal order inspired by the recorded fused tile where possible, trying actual repeated products as well as reuse. Test a proper reduction subtile and unequal extents; report departures from the continuous shape, no-fits, measured traffic and executed updates. Use the strict rule for claims of tiny global necessity.
- [ ] Check structural assumptions on the relevant intermediate, not a kernel name or the presence of any `True` in a mapping. Exercise a mixed rule with another permitted intermediate and a multi-step producer whose prefix was made earlier. If a projection budget cannot be justified, explain the weaker result.
- [ ] Cross-check the derived reference against upstream in the reproduction's tests: for each solver request recorded under `repro/upstream-soap/observed/`, the package's intensity, continuous budget and tile equal the recorded reply, and fusion's direct returns give intensity one with no budget. The installed package itself reads no record.
