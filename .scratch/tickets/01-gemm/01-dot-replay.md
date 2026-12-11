# 01: Replay a length-two dot product

**What to build:** Replay a handwritten GEMM trace without using a search
algorithm. Check the addressed operands and ordered updates as they execute.

**Spec:** [01 — GEMM](../../specs/01-gemm.md)

**Blocked by:** None.

**Status:** complete. [Replay tests](../../../tests/test_replay.py)

- [x] Verify the integer result, four reads, one write and three live words.
- [x] Reject insufficient capacity, missing operands and invalid update order.
