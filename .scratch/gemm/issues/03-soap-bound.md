# 03: Derive the single-statement SOAP bound

**What to build:** Derive the GEMM work optimization and I/O bound from the
three access projections, with a citation for the partition argument.

**Blocked by:** None.

**Status:** ready-for-agent

- [ ] Check individual projection sizes for rectangular, unequal extents.
- [ ] Justify the bound for nonrectangular subcomputations as well as boxes.
- [ ] Explain how physical capacity, the partition budget, initial accumulators,
      finite dimensions and the last partial phase enter the traffic statement.
