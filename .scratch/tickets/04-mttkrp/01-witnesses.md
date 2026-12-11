# 01: Declare MTTKRP and replay the schedules

**What to build:** Fix Fig. 4's two statements and run materialized, fused, and tiny exact schedules through the existing contraction interface.

**Spec:** [04 — MTTKRP](../../specs/04-mttkrp.md)

**Blocked by:** None.

**Status:** complete. [Declaration and orders](../../../src/deinsum/kernels/mttkrp.py) · [independent checks](../../../tests/test_mttkrp.py)

- [x] Checked the two-axis reduction, fan-out and outputs at extents (2,3,4,5).
- [x] Verified the tiny hand schedules and retained a producer-first witness: 20 words transferred at capacity 11.
- [x] At capacity 11 the best immediate-reuse rank slab has width one and costs 28 transfers.
