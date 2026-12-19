# 04: Replay the paper's algorithms for the transformed sequences

**What to build:** The RI paper's loop structures as candidate orders for the two transformed sequences, counted and replayed at equal capacities with actual widths, so that measured traffic replaces the leading estimates.

**Spec:** [09 — RI contraction sequences](../../specs/09-ri-sequences.md)

**Blocked by:** [01 — Declare the six RI sequences](01-declare-the-six-sequences.md).

**Status:** blocked by 01.

- [ ] For `TJ`, streaming by `p` and blocks of separated `V[p]` are candidates counted at equal capacities with actual widths, edge blocks and final stores. The plan's leading estimates `5PM` and `(2+3/S)PM` are printed beside the measured costs and marked as estimates.
- [ ] For `TK`, the paper's loop structure, the first contraction by `p` and then the last, is an order family; its measured traffic at equal capacities is reported, with the typed no-fit outcome where a candidate does not fit.
- [ ] Each candidate is replayed numerically against a plain-loop reference, and its cost is labelled as the best in the supplied family, never as a minimum.
- [ ] The comparison is printed by `python -m deinsum ri` and shown in the README, with the number of candidates the family holds.
