# 06: Bound the excess below the transformed thresholds

**What to build:** Below the proved thresholds of `TJ`, `TK` and `TJK`, a lower bound above the compulsory floor: a residence statement saying which words compulsory traffic needs together and what a schedule pays that drops them.

**Spec:** [09 — RI contraction sequences](../../specs/09-ri-sequences.md)

**Blocked by:** [03 — Prove, report and attain the RI-TK and RI-TJK thresholds](03-thresholds-of-ri-tk-and-ri-tjk.md).

**Status:** blocked by 03.

- [ ] Each residence statement is data of the certificate's shape, checked on the declaration, and adds to the lower bound only where it is proved.
- [ ] `report.lower_bound` below a threshold is the largest of the floor, the capacity term and the proved excess, naming which is claimed.
- [ ] Each excess bound is attained by a replayed schedule at some tiny capacity, or the report says it is not known to be tight; no bound exceeds a replayed cost at the same capacity.
- [ ] An exact least traffic at an arbitrary capacity stays out of scope: the tests use attainment and the thresholds at both ends, and say so.
