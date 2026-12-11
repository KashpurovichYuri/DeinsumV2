# 03: Generate the two graph views

**What to build:** Derive address-sharing groups and scalar dependencies
from the statement and illustrate their different meanings side by side.

**Spec:** [02 — Indexed GEMM](../../specs/02-indexed-gemm.md)

**Blocked by:** [01: Indexed replay](01-indexed-replay.md).

**Status:** complete. [Figure 1](../../../papers/notes/gemm.pdf) · [graph queries](../../../src/deinsum/graphs.py) · [relation tests](../../../tests/test_graphs.py)

- [x] Verified the cube's 12 labeled edges and the eight-member A[1,1] group
  for an eight-wide column domain.
- [x] Generated the cube and the directed three-update excerpt side by side.
- [x] Marked the omitted reduction successor; graph tests cover incoming and
  outgoing boundary edges without expanding the domain.

Regenerate Figure 1 from the repository root with
`python3 -m papers.notes.gemm_figure` (requires Graphviz `neato`), then
compile `papers/notes/gemm.tex` with `pdflatex`.
