# 03: Compare statement groups and schedule a produced value

**What to build:** Follow the [upstream group comparison](../06-upstream-soap/02-fusion.md) through the [public interface](../../specs/08-analyze-io.md#public-interface): derive candidate groups from the declared SDG, explain the selection, and construct an order that respects producer completion and later uses.

**Spec:** [08 — Analyze I/O](../../specs/08-analyze-io.md)

**Blocked by:** [02 — Derive a phase bound and tile](02-projections-and-tile.md).

**Status:** blocked by [02 — Derive a phase bound and tile](02-projections-and-tile.md).

- [ ] Explain which projected words are incoming, created, or needed later. Justify the reported whole-program bound for any legal interleaving, including schedules outside the chosen grouping.
- [ ] Analyze both the published fusion example and the unfamiliar weighted sum through the same call. Replay each candidate, allowing a completed intermediate to be consumed without a round trip when it fits. Check the tiny fusion bound against the independent six-word, 14-transfer witness.
- [ ] Explain which candidate groups were considered and which projections were simplified or omitted. Combine unconditional whole-program lower bounds by maximum. Do not copy upstream's comparison of a consumer with a producer–consumer group as if it compared complete partitions.
- [ ] Distinguish the `reuse` and permitted `recompute` strategies from any conditional proof. State when there is no relevant continuous tile, stronger bound, or fitting member. Compare the selected family member with the statement-order fallback by replay at the same capacity.
- [ ] Take dense RI-TJ as the unfamiliar two-statement control, from Eq. 9 of the RI paper with the transformed integrals supplied: `V[p] = Σᵢⱼ E[p,i,j]·D[i,j]`, then `J[i,j] = Σₚ E[p,i,j]·V[p]`, with `J` the only output. Both statements read `E`; `V` has a reader per output. Charge a shared input's addresses once to the phase budget; a group's work cap is the sum of its members' caps at that one budget. Expected: exponent one in each statement and in the merged group, the capacity term above the floor only at three words, and the floor `PM+2M` reported with the regime named (640 at eight AOs and eight auxiliaries).
