# 01: Replay a length-two dot product

**What to build:** Replay a handwritten GEMM trace without using a search
algorithm. Check the addressed operands and ordered updates as they execute.

**Blocked by:** None.

**Status:** ready-for-agent

- [ ] Verify the integer result, four reads, one write and three live words.
- [ ] Reject insufficient capacity, missing operands and invalid update order.
