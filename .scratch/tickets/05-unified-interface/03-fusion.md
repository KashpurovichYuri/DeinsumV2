# 03: Compare materialization and fusion through replay

**What to build:** Run the two-statement example, contrast the traces and replay the retained optimum.

**Blocked by:** 01: Run an ordered declaration through replay.

**Status:** complete. [Independent order count](../../../tests/test_fusion_orders.py) · [numerical and replay checks](../../../tests/test_fusion.py)

- [x] The tiny witness attains 14 transfers at six words; an independent enumeration finds 3,516 such orders among 92,400.
- [x] Signed rectangular examples verify the output independently under each schedule.
