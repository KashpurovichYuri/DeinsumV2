# 01: Declare the six RI sequences and report their regimes

**What to build:** The six RI sequences declared beside the three examples, on the paper's paths and with the changes of assumption the spec lists, and analyzed by the same call: for each, the compulsory floor, every statement's cover exponent and the capacity term at the requested capacity, transformed sequences first.

**Spec:** [09 — RI contraction sequences](../../specs/09-ri-sequences.md)

**Blocked by:** the closure of [08 — Analyze I/O](../../specs/08-analyze-io.md), whose report computes the capacity term.

**Status:** starts when milestone 08 closes; not started.

- [ ] `ri(variant, nao, naux, nocc)` builds the declarations of the spec's table for `TJ`, `TK`, `TJK`, `J`, `K` and `JK`, refuses any other variant and any extent that is not a positive integer as the other declarations do, and records the changes of assumption against the paper in its docstring with a runnable example.
- [ ] At `N_AO=N_aux=8` and `N_occ=2` the floors are 640, 592, 720, 704, 656 and 848 in that order, and each report names every Coulomb statement of exponent one and every exchange statement of exponent `3/2`, the last exchange statement's weights summed by tensor to `(1, 1/2)`.
- [ ] The two combined sequences declare `J` and `K` as separate outputs, and the last exchange statement of `TK`, `TJK`, `K` and `JK` reduces with `p` outermost. The docstring names both as choices against the paper, which lists the occupied sum first and states no combined loop.
- [ ] The capacity term each report gives at 3, 4 and 8 words equals the spec's regime table, through `analyze_io` alone.
- [ ] At least one test of each sequence declares unequal extents, so that a wrong access layout fails as it did in the scratch run.
- [ ] `python -m deinsum ri` prints the six comparisons, transformed first; the README gains the example and its block is executed by the tests; the project instructions' line on example choices is updated once the user agrees.
