# RI-04: Replay the paper's algorithms for the transformed sequences

**What to build:** The RI paper's loop structures as candidate orders for the two transformed builds and their pairing, counted and replayed at equal capacities with actual widths, so that measured traffic replaces the leading estimates.

**Spec:** [RI controls](../../specs/09-ri-sequences.md)

**Blocked by:** [01 — Declare the six RI sequences](01-declare-the-six-sequences.md).

**Status:** parked on 2026-12-26; before that, blocked by 01.

**Parked 2026-12-26.** RI waits for the [engine plan's](../../plans/soap-engine.md) fundamentals. This ticket keeps its path and reopens when they land; RI-TK already runs through the engine as a control.

- [ ] For `TJ`, streaming by `p` and blocks of separated `V[p]` are candidates counted at equal capacities with actual widths, edge blocks and final stores. The plan's leading estimates `5PM` and `(2+3/S)PM` are printed beside the measured costs and marked as estimates.
- [ ] For `TJ`, the paper's own loop is a candidate too: Algorithm 4's two passes over the AO index with every auxiliary together. Replayed in two passes it reads the integrals twice, 38, 134, 304 and 1,168 transfers at `(N_AO,P)` of `(2,3)`, `(4,3)`, `(4,8)` and `(8,8)`, in `P+2` words; with the integrals resident it attains the floor and peaks at `PM+P+1`. The p-slab order is printed beside it at the same capacities.
- [ ] For `TJK` the paper has no combined loop. Compare the pairing of Algorithms 4 and 5 with a slab-interleaved candidate; share its witness with [RI-03](03-thresholds-of-ri-tk-and-ri-tjk.md) without waiting on a general threshold proof.
- [ ] For `TK`, the paper's loop structure, the first contraction by `p` and then the last, is an order family; its measured traffic at equal capacities is reported, with the typed no-fit outcome where a candidate does not fit.
- [ ] Each candidate is replayed numerically against a plain-loop reference, and its cost is labelled as the best in the supplied family, never as a minimum.
- [ ] The comparison is printed by `python -m deinsum ri` and shown in the README, with the number of candidates the family holds.
