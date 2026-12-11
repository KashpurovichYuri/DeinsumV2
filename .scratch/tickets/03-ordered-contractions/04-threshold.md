# 04: Find the tiny compulsory-traffic threshold

**What to build:** Determine the least capacity that attains the compulsory floor for the two-statement example at extents two.

**Spec:** [03 — Ordered contractions](../../specs/03-ordered-contractions.md)

**Blocked by:** [03: Declare and replay the two-statement contraction](03-fusion.md).

**Status:** complete. [Exact search](../../../src/deinsum/exact.py) · [Independent count](../../../tests/test_fusion_orders.py) · [Witness and proof](../../../papers/notes/fusion.pdf)

- [x] Explain why the search covers every legal interleaving and how inclusive address lifetimes characterize compulsory traffic.
- [x] Retain a specific optimal order; independently replay its addressed trace and report the lower bound and matching schedule in the note.

Run `python -m deinsum fusion` from the repository root. The threshold is six words; 3,516 of 92,400 orders attain it.
