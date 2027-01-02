# From a new einsum declaration to SOAP proof records

**2027-01-02.** Deinsum 2022 §II turns an einsum path into an SDG of
contractions and then decomposes iteration domains. The original
DaCe snapshot's einsum frontend uses opt_einsum path search and
constructs maps for contractions. Adopt that separation; do not use
an arithmetic-cost path objective as a certified communication optimum.

`declare_einsum(expression, extents, path=..., input_names=...)`
constructs a `Program` with one binary multiply–accumulate statement
per contraction. Each pair references the current live operand list,
removes the two operands and appends its result. Preserve labels
needed by either other live operands or the requested final output.
The intermediate's axes are in selected-operand union order; the
last output follows the requested order. For each stage, the work
is the product of its free and reduction extents, not a matrix-only
formula. Statement order and the exact reduction sequence are fixed
by the declaration; replay checks exactly that program.

The deterministic default is a left fold. An explicit path is
reproducible; `path="optimal"` additionally uses opt_einsum's
shape-only arithmetic optimizer (install `.[einsum]`). It does not
allocate numerical operands or certify I/O optimality. Multiple
binary paths describe different CDAGs; they can have different
work, intermediate sizes and communication. They are not alternate
schedules of one fixed CDAG. If floating-point arithmetic is used
in a later backend, changing path can also change rounding.

    from deinsum import declare_einsum, propose_tile_seeds
    d = declare_einsum("ij,jk,kl->il", dict(i=20,j=30,k=40,l=50))
    report = d.analyze(64, recomputation=False, all_groups=True)
    assert report.lower_bound == 15196
    assert {s.statement for s in propose_tile_seeds(report)} == {"tmp0","result"}

The pinned Deinsum §II path is also expressible directly, without its
hand-written control:

    d = declare_einsum("ijk,ja,ka,al->il", dict(i=5,j=3,k=2,a=7,l=11),
                      path=((1,2),(0,2),(1,0)))
    assert d.program.work == 637
    assert d.analyze(8,recomputation=False,all_groups=True).lower_bound == 385
    assert d.analyze(8,all_groups=True).lower_bound == 197

The generalized half-covered forest proof now improves the strict
finite bound from 245 to 385 (197 compulsory words). With native
intermediate recomputation the current proof returns only that floor
at this instance: the reduction-free outer product has depth one, so
the long-reduction bulk term is not supplied. This is a limitation
of the current supply cap, not a rank limit of the frontend.

The report's proof candidates and refusals retain the original
statement IDs and contract. The tile-seed adapter only specializes
certified equality boxes of applicable singleton candidates. A seed
does not imply a legal resident tile, a fused schedule or an
attaining upper bound. When permissions include intermediate
recomputation, a compute-once cover is not applicable and may
provide no geometry. The native recursive-supply certificate can
still certify a useful bound. See [tiling-architecture](tiling-architecture.md).

Supported: explicit labels, at least two operands, arbitrary ranks,
multiple reduction axes, scalar results, positive integral extents,
binary paths and distinct storage names. Unsupported: implicit
output, ellipsis/broadcasting, repeated labels within an operand,
aliased operand storage, generalized offsets, automatic path selection
by I/O, automatic general n-ary fusion and process grids. Declare aliasing,
ordered updates or ruled domains directly through the model APIs.
There are no separate hand-coded kernel formulas in this frontend.

Run `PYTHONPATH=src python -m unittest tests.test_einsum tests.test_tiling`
for integer reference contractions with alternative paths, label
liveness, a new nonmatrix-rank declaration, structural refusals and
per-stage seeds. Large-shape analysis is separate from finite replay.
