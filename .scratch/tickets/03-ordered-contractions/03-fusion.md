# 03: Declare and replay the two-statement contraction

**What to build:** Derive the graph and check both hand schedules from a single declaration.

**Blocked by:** 01: Derive the two-statement example; 02: Recover GEMM through the common declaration.

**Status:** complete. [Hand schedules](../../../src/deinsum/kernels/fusion.py) · [Replay](../../../src/deinsum/replay.py) · [Generated figure](../../../papers/notes/fusion_figure.py)

- [x] Derive producer and consumer domains, and the completed-version edge used by the consumer.
- [x] Reject premature consumption and premature release; allow a dead unsaved intermediate to be dropped.
- [x] Replay both schedules on small and unequal extents against an independent numerical reference. Generate the note's graph from the declaration.
