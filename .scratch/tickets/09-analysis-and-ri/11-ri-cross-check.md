# 09/11: Match the six diagnostic paths to the pilot

**What to build:** A numerical and accounting cross-check of
[RI-01](../09-ri-sequences/01-declare-the-six-sequences.md) against the
[benchmark contract](../../specs/09-analysis-and-ri.md#benchmark-contract).

**Blocked by:** [09/05](05-reference.md), [RI-01](../09-ri-sequences/01-declare-the-six-sequences.md).

**Status:** ready-for-agent

- [ ] Map each diagnostic's tensor dimensions, reduction order, outputs, coefficient and layout to the fixture. Compare signed replays to the independent reference, with unequal extents and a nonsymmetric test. State exactly where scaling occurs outside the trace.
- [ ] Check the six floors and strict single-statement terms including the standalone 635 versus in-program 507 distinction. Keep supplied G, raw inputs and transformation separate.
- [ ] Publish matched results and identify any missing one-output capability explicitly for [11](../../specs/11-reductions.md). No diagnostic threshold is transferred by proxy.
