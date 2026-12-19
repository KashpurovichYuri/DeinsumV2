# 07: Bound the excess below the raw thresholds

**What to build:** The same excess bounds for `J`, `K` and `JK`, in particular what the metric step costs below the threshold of the raw Coulomb sequence.

**Spec:** [09 — RI contraction sequences](../../specs/09-ri-sequences.md)

**Blocked by:** [05 — Prove, report and attain the raw sequences' thresholds](05-thresholds-of-the-raw-sequences.md), through it the distributed milestone, and [06 — Bound the excess below the transformed thresholds](06-excess-below-the-transformed-thresholds.md).

**Status:** deferred behind the distributed milestone like 05, by the user's ordering of 2026-12-20; blocked by 05 and 06.

- [ ] The residence statements of `J`, `K` and `JK` are data of the certificate's shape, checked on the declaration, with the metric step's own requirement stated.
- [ ] Each excess bound is attained by a replayed schedule at some tiny capacity, or the report says it is not known to be tight; no bound exceeds a replayed cost at the same capacity.
- [ ] The side-by-side report of a raw sequence and its transformed counterpart shows the excess at equal capacities below both thresholds.
