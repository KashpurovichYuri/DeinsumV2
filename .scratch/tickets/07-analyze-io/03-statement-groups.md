# 03: Compare statement groups and schedule a produced value

**What to build:** Follow the [upstream group comparison](../06-upstream-soap/02-fusion.md) through the [public interface](../../specs/07-analyze-io.md#public-interface): derive candidate groups from the declared SDG, explain the selection, and construct an order that respects producer completion and later uses.

**Spec:** [07 — Analyze I/O](../../specs/07-analyze-io.md)

**Blocked by:** [02 — Derive a phase bound and tile](02-projections-and-tile.md).

**Status:** blocked

- [ ] Explain which projected words are incoming, created, or needed later. Justify the reported whole-program bound for any legal interleaving, including schedules outside the chosen grouping.
- [ ] Analyze both the published fusion example and the unfamiliar weighted sum through the same call. Replay each candidate, allowing a completed intermediate to be consumed without a round trip when it fits. Check the tiny fusion bound against the independent six-word, 14-transfer witness.
