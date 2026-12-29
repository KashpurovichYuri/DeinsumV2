# 06: Declare every Table 2 row and document

**What to build:** Have every row of SOAP's Table 2 declared once under `kernels/`, with the
enumeration cross-check kept as a runnable program, the model documented for a user declaring a
general statement, and the analysis fixed to "floor plus reason" on each row until the solver
and the projections derive its term.

**Spec:** [13 — Declare general statements](../../specs/13-domains-and-accesses.md#the-controls-soaps-table-2).

**Blocked by:** [05 — Same-statement reads](05-same-statement-reads.md).

**Status:** ready-for-agent

- [ ] `kernels/` declares each Table 2 row once, on the paper's own nest: `gemm`, `two_mm`, `three_mm`, `syrk`, `symm`, `trmm`, `lu`, `cholesky`, the stencil of Example 1 and the fixed-tap filter, beside `fusion`, `mttkrp`, `deinsum_chain` and `ri_tk`. The spec's table names each declaration.
- [ ] Each row names its leading-order statement and the kernel statements it omits, with the reason and the stage that adds them: the scaling of the output by `β` in GEMM, 2MM, SYRK and SYMM, and the divisions of LU and Cholesky, all of compulsory-traffic order. `symm` declares the dense symmetric product `C[i,j] = Σₖ A[i,k]·B[k,j]`, the kernel's `M²N` multiply–accumulates in one GEMM-shaped statement; the four-operand statement declared in 03 is renamed `symmetrized_product` and stays a control of several operands compared with no row.
- [ ] Each row is stated from PolyBench's published nest, read from PolyBench's source (linear-algebra kernels, version 4.2) and recorded with its loops: the paper names the kernels and gives terms, not statements. Where a kernel is not one SOAP statement, symm's two accumulations per iteration or LU's and Cholesky's divisions, the split into statements is a decision recorded with the declaration, and the spec's table says which declaration stands for the row. [The source is pinned under `repro/polybench/` at the commit in its `PIN`: PolyBench/C 4.2.1 of 2016, the release the paper cites, as mirrored on GitHub and read for safety on 2026-12-29. Its `CHANGELOG` says 4.1 removed two statements from cholesky and 4.2 fixed syr2k, so the rows are read from it and not from the pin's port of an older suite; the author's page offers only 3.2.]
- [ ] One test runs `analyze_io` on every row at a stated capacity: gemm, the chains and syrk return the certified term they already have, which is at least the floor and at most the replayed statement-order traffic; every other row returns the compulsory floor and a reason naming the feature it lacks, and never an exception or an uncertified term. The solver (A4) and the projections (A5) replace that assertion row by row.
- [ ] A program under `papers/notes/` declares each control at small extents and prints the counts the tests check against plain loops written from the paper's nests: points, addresses, each read's producing update, each address's chain of versions and work, for every row including a diagonal, an empty domain and an uneven split.
- [ ] The README gains a section that declares LU's update statement and the stencil in the settled spelling and replays them, states that an access leaving its array, a bound naming an inner axis, a reduction that does not read its own output and a same-statement read whose producer follows it are refused, and names the shape an offset access needs. `GLOSSARY.md` gains version, canonical order, domain rule and component, and the README's declaration section names every published declaration.
- [ ] Re-scope the README and glossary work against what 04's first round already delivered: the README's paragraph on `order` and `bounds`, the five ruled controls' rows and the refusal of a bound naming an inner axis, and the glossary's *Domain rule*, *Loop order* and *Chain* entries. Still this ticket's: the README's operation table and its "Inspect" paragraph naming `chain_length`, `chain_axes`, `in_domain`, `image_size` and `enumerated_images`. (The glossary's *Offset* entry was rewritten by 04's second round and is no longer this ticket's.)
- [ ] The three module commands print the same numbers, and every existing test passes.
