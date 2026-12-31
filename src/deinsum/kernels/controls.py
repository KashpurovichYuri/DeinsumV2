"""Declare SOAP's Table 2 rows by their leading-order statements, and the controls of the statement model beside them.

2MM, the §II chain and RI-TK are declared on the paths the pinned reproduction's
harness requested for them; the records under ``repro/upstream-soap/observed``
confirm that upstream chose the same contractions, spelled with other operand
and result orders. The reproduction kept no record of 3MM, SYRK, SYMM, the
symmetrized product, St1 or the filter: each is declared on its standard path,
the left-associated control and PolyBench’s fork, the square of one matrix, SOAP's Table 2
row of a symmetric product, a symmetrized product of several operands that no
row compares with, Figure 2's assignment with offsets, and a filter whose taps
are scalar inputs. Extents are bound so that every reducing statement nests
its free axes outermost and its reduction innermost, the nest PolyBench writes
for 2MM, 3MM and the triangular reductions, so that statement order is the
paper's program; ``Program.loop_order`` names it. A statement that reduces
nothing, the §II chain's product, takes the order that is left over. GEMM's
and SYRK's controls keep that nest too, where PolyBench/C 4.2.1 nests their
accumulations with the reduction outside the inner free axis, as each
docstring says.

Selected rows of SOAP's Table 2 are declared by their leading-order statements,
read from PolyBench/C 4.2.1 at the commit in ``repro/polybench/PIN``, and its
docstring cites the kernel's file and the lines of its ``#pragma scop``
region, names the kernel statements it omits and the stage that adds them: the
scalings of an output by ``beta`` and the divisions and square roots of the
factorizations are of compulsory-traffic order and return when several
statements can write one array in statement order (the engine plan's A9).
GEMM is ``kernels/gemm.py``'s control; 2MM is the chain control and 3MM has separate left-chain and source-graph controls;
SYRK's row is the square, PolyBench's triangular nest being ``triangular_syrk``;
SYMM's is the dense product; TRMM's and LU's are the spec's statements, since
PolyBench's own nests are refused by the model or are not one statement;
Cholesky's is PolyBench's dot-product form, the right-looking shape control of
ticket 05 being ``right_looking_cholesky``. The paper's Example 1 and the
filters are controls of the statement model, no row of Table 2.

The general statements declare their functions as named functions of scalars,
which numerical replay applies in exact arithmetic and the I/O analysis never
inspects. RI-TK is the RI program's first variation, declared beside the
controls.

The ruled controls declare a domain rule (``Statement``'s ``bounds``): TRMM,
SOAP's Table 2 row of a triangular reduction; the triangular sum, the uneven
split and the short inner domain, the boundaries of a ruled domain, an uneven
split and an empty inner domain; and the three-tap interior filter, whose
window is what keeps its shifted reads inside the signal. The report names
"a ruled domain" as the feature whose capacity term it does not derive.

The controls of a same-statement read declare a statement that reads the
array it writes through another access than its listed output: the paper's
Example 1, a stencil in time whose reads name the step before, and the update
statements of SOAP's Table 2 rows lu and cholesky, in-place factorization
steps whose reads name the last step of their address's chain in the nest
each kernel writes. Each read names the update that produced the version at
its position, and the report names "a same-statement read" as a feature whose
capacity term it does not derive.
"""

from fractions import Fraction

from ..model import Access, Program, Statement


def two_mm(i: int, j: int, k: int, l: int) -> Program:
    """Declare two chained products on the path the reproduction recorded, `ij,jk->ik` then `ik,kl->il`: SOAP's Table 2 row 2mm by its leading-order statements.

    X[i,k] = Σⱼ A[i,j]·B[j,k], then C[i,l] = Σₖ X[i,k]·D[k,l]. C is the only
    output and X the only intermediate. Each statement nests i outermost, its
    other free axis next and its reduction innermost, as PolyBench's 2MM does:
    PolyBench/C 4.2.1 at the pin, ``linear-algebra/kernels/2mm/2mm.c``,
    ``#pragma scop`` lines 87–103, sets ``tmp[i][j] = 0`` (line 92) and
    accumulates ``tmp[i][j] += alpha * A[i][k] * B[k][j]`` over k (lines
    93–94), then in the same loops ``D[i][j] *= beta`` (line 99) and
    ``D[i][j] += tmp[i][k] * C[k][j]`` over k (lines 100–101). The zero is the
    fresh intermediate's free zero and ``alpha`` is set to one; the scaling by ``beta`` is of compulsory-traffic order
    and is omitted until several statements can write one array in statement
    order (the engine plan's A9), so the output is fresh where PolyBench's
    ``D`` is an input updated in place. PolyBench's ``tmp`` and ``D`` are X
    and C here and its ``C`` the control's D. SOAP's Table 2 gives the leading
    term as 4N³/√S.

    >>> p = two_mm(2, 3, 5, 7)
    >>> tuple(p.statements), p.inputs, p.outputs
    (('X', 'C'), ('A', 'B', 'D'), ('C',))
    >>> [(s.left.axes, s.right.axes, s.output.axes, s.reduction) for s in p.statements.values()]
    [('ij', 'jk', 'ik', 'j'), ('ik', 'kl', 'il', 'k')]
    >>> (p.loop_order("X"), p.loop_order("C")), p.compulsory, p.total_words
    (('ikj', 'ilk'), 70, 80)
    """
    return Program(dict(i=i, l=l, k=k, j=j), (
        Statement(Access("A", "ij"), Access("B", "jk"), Access("X", "ik"), "j"),
        Statement(Access("X", "ik"), Access("D", "kl"), Access("C", "il"), "k"),
    ), outputs=("C",))


def three_mm(i: int, j: int, k: int, l: int, m: int) -> Program:
    """Declare the left-associated chain of three products, a control distinct from PolyBench's 3MM.

    X[i,k] = Σⱼ A[i,j]·B[j,k], Y[i,l] = Σₖ X[i,k]·D[k,l], then
    C[i,m] = Σₗ Y[i,l]·E[l,m]. C is the only output; X and Y are intermediates.
    For the source graph of SOAP's Table 2 row use ``polybench_three_mm``.
    Equal extents hide the difference in work between these graphs.

    >>> p = three_mm(2, 3, 4, 5, 7)
    >>> tuple(p.statements), p.inputs, p.outputs
    (('X', 'Y', 'C'), ('A', 'B', 'D', 'E'), ('C',))
    >>> [(s.left.axes, s.right.axes, s.output.axes, s.reduction) for s in p.statements.values()]
    [('ij', 'jk', 'ik', 'j'), ('ik', 'kl', 'il', 'k'), ('il', 'lm', 'im', 'l')]
    >>> [p.loop_order(name) for name in "XYC"], p.compulsory, p.total_words
    (['ikj', 'ilk', 'iml'], 87, 105)
    """
    return Program(dict(i=i, m=m, l=l, k=k, j=j), (
        Statement(Access("A", "ij"), Access("B", "jk"), Access("X", "ik"), "j"),
        Statement(Access("X", "ik"), Access("D", "kl"), Access("Y", "il"), "k"),
        Statement(Access("Y", "il"), Access("E", "lm"), Access("C", "im"), "l"),
    ), outputs=("C",))


def polybench_three_mm(i: int, j: int, k: int, l: int, m: int) -> Program:
    """Declare PolyBench's 3MM fork, two independent products followed by their product.

    PolyBench/C 4.2.1 at the pin, ``linear-algebra/kernels/3mm/3mm.c``,
    ``#pragma scop`` lines 83–108: E=A·B, F=C·D, G=E·F. Here E/F/G become X/Y/C and
    the source inputs C/D become D/E. NI/NJ/NK/NL/NM are i/k/j/m/l.
    Zero-initializations give fresh accumulators. SOAP's Table 2 gives the leading term as
    6N³/√S; deriving its joint traffic still needs multi-statement accounting.

    >>> p = polybench_three_mm(2, 3, 2, 4, 3)
    >>> [p.work_of(name) for name in "XYC"], p.compulsory
    ([12, 24, 12], 38)
    >>> [p.loop_order(name) for name in "XYC"]
    ['ikj', 'kml', 'imk']
    """
    return Program(dict(i=i, j=j, k=k, l=l, m=m), (
        Statement(Access("A", "ij"), Access("B", "jk"), Access("X", "ik"), "j", order="ikj"),
        Statement(Access("D", "kl"), Access("E", "lm"), Access("Y", "km"), "l", order="kml"),
        Statement(Access("X", "ik"), Access("Y", "km"), Access("C", "im"), "k", order="imk"),
    ), outputs=("C",))


def deinsum_chain(i: int, j: int, k: int, a: int, l: int) -> Program:
    """Declare the §II chain of Deinsum on the path the reproduction recorded, spelled here `ja,ka->jka`, `ijk,jka->ia`, `ia,al->il`.

    X[j,k,a] = J[j,a]·K[k,a], an outer product with nothing to reduce; then
    Y[i,a] = Σⱼₖ T[i,j,k]·X[j,k,a], reduced over j then k; then Z[i,l] = Σₐ Y[i,a]·L[a,l].
    Z is the only output; X and Y are intermediates. The record spells the same
    contractions `ka,ja->kaj -> kaj,ijk->ai -> al,ai->il`.

    >>> p = deinsum_chain(5, 3, 2, 7, 11)
    >>> tuple(p.statements), p.inputs, p.outputs
    (('X', 'Y', 'Z'), ('J', 'K', 'T', 'L'), ('Z',))
    >>> [(s.left.axes, s.right.axes, s.output.axes, s.reduction) for s in p.statements.values()]
    [('ja', 'ka', 'jka', ''), ('ijk', 'jka', 'ia', 'jk'), ('ia', 'al', 'il', 'a')]
    >>> [p.loop_order(name) for name in "XYZ"], p.compulsory, p.total_words
    (['ajk', 'iajk', 'ila'], 197, 274)
    """
    return Program(dict(i=i, l=l, a=a, j=j, k=k), (
        Statement(Access("J", "ja"), Access("K", "ka"), Access("X", "jka"), ""),
        Statement(Access("T", "ijk"), Access("X", "jka"), Access("Y", "ia"), "jk"),
        Statement(Access("Y", "ia"), Access("L", "al"), Access("Z", "il"), "a"),
    ), outputs=("Z",))


def ri_tk(i: int, m: int, s: int, p: int) -> Program:
    """Declare RI-TK on the path the reproduction recorded, spelled here `is,msp->imp` then `imp,inp->mn`.

    B[i,m,p] = Σₛ C[i,s]·X[m,s,p], then K[m,n] = Σₚᵢ B[i,m,p]·B[i,n,p], reduced
    over p then i, the auxiliary index outermost as the benchmark contract's K2
    reduces it. Both operands of the second statement read B, as the contract
    (K2, inputs `["H", "H"]`) and the RI paper do; the two accesses agree on
    B's shape only when the two AO axes have one extent, so `m` is the extent
    of both `m` and `n`. K is the only output. The record spells the same
    contractions `msp,is->mpi -> mpi,inp->mn`.

    >>> p = ri_tk(2, 3, 5, 7)
    >>> tuple(p.statements), p.inputs, p.outputs
    (('B', 'K'), ('C', 'X'), ('K',))
    >>> [(s.left.axes, s.right.axes, s.output.axes, s.reduction) for s in p.statements.values()]
    [('is', 'msp', 'imp', 's'), ('imp', 'inp', 'mn', 'pi')]
    >>> (p.loop_order("B"), p.loop_order("K")), p.compulsory, p.total_words
    (('mips', 'mnpi'), 124, 166)
    """
    return Program(dict(m=m, n=m, i=i, p=p, s=s), (
        Statement(Access("C", "is"), Access("X", "msp"), Access("B", "imp"), "s"),
        Statement(Access("B", "imp"), Access("B", "inp"), Access("K", "mn"), "pi"),
    ), outputs=("K",))


def syrk(m: int, n: int) -> Program:
    """Declare a symmetric product of one n-by-m matrix with itself, the standard `ik,jk->ij`: the declaration standing for SOAP's Table 2 row syrk.

    C[i,j] = Σₖ A[i,k]·A[j,k] with A of shape n by m, read through two accesses
    of one tensor; C is the only output. PolyBench/C 4.2.1 at the pin,
    ``linear-algebra/blas/syrk/syrk.c``, ``#pragma scop`` lines 82–91, computes
    the lower triangle in place: ``C[i][j] *= beta`` over ``j <= i`` (lines
    84–85), then ``C[i][j] += alpha * A[i][k] * A[j][k]`` over ``j <= i``, nested
    ``for i, for k, for j`` (lines 86–89). The scaling by ``beta`` is omitted as
    GEMM's (the engine plan's A9) and ``alpha`` is set to one; the
    kernel's triangle is ``triangular_syrk``, declared in place since no update
    writes the upper triangle. The square is a distinct fresh-output control. Its union charge on A yields
    the printed coefficient, but does not certify the in-place triangular source. SOAP's Table 2 gives the
    leading term as MN²/√S with M the extent of k; the reproduction kept no
    record of SYRK.

    >>> p = syrk(5, 3)
    >>> tuple(p.statements), p.inputs, p.outputs, p.tensors["A"].shape
    (('C',), ('A',), ('C',), (3, 5))
    >>> s, = p.statements.values()
    >>> (s.left.axes, s.right.axes, s.output.axes, s.reduction), p.loop_order("C"), p.work
    (('ik', 'jk', 'ij', 'k'), 'ijk', 45)
    >>> p.compulsory, p.total_words
    (24, 24)
    """
    return Program(dict(i=n, j=n, k=m), (
        Statement(Access("A", "ik"), Access("A", "jk"), Access("C", "ij"), "k"),
    ), outputs=("C",), dimension_aliases=dict(i="N", j="N", k="M"))


def triangular_syrk(m: int, n: int) -> Program:
    """Declare PolyBench's SYRK nest, `C[i,j] += Σₖ A[i,k]·A[j,k]` over the lower triangle `j <= i`, in place on the input C.

    The rule `j < i+1` bounds the output axis j by the row, so the work is
    M·N(N+1)/2, half the square's, the chain of C[i,j] has M steps at every
    written address and none in the upper triangle, which keeps its input
    value. The kernel's scaling by `beta` is omitted (the engine plan's A9), so
    each written address is read at its first step, as an update in place reads
    it, and stored: the floor is |A| + N(N+1), A whole through either access,
    the triangle read and stored. The declaration nests i, j, k as the square
    does; PolyBench/C 4.2.1 nests k outside j, as ``syrk``'s docstring cites.
    SOAP's Table 2 gives the row's leading term as MN²/√S. The reproduction
    kept no record of SYRK.

    >>> from deinsum import Point, Word
    >>> p = triangular_syrk(3, 4)
    >>> p.inputs, p.outputs, p.updates_in_place("C"), p.work, p.compulsory
    (('A', 'C'), ('C',), True, 30, 32)
    >>> [p.chain_length(Word("C", (i, j))) for i in range(4) for j in range(4)]
    [3, 0, 0, 0, 3, 3, 0, 0, 3, 3, 3, 0, 3, 3, 3, 3]
    >>> p.sources(Point("C", (2, 1, 0))), p.sources(Point("C", (2, 1, 2)))[-1]
    ((Word(array='A', indices=(2, 0)), Word(array='A', indices=(1, 0)), Word(array='C', indices=(2, 1))), Point(statement='C', indices=(2, 1, 1)))
    """
    return Program(dict(i=n, j=n, k=m), [Statement(Access("A", "ik"), Access("A", "jk"), Access("C", "ij"), "k", bounds={"j": (0, "i+1")})],
                       outputs=("C",), in_place=("C",), dimension_aliases=dict(i="N", j="N", k="M"))


def symm(m: int, n: int) -> Program:
    """Declare SOAP's Table 2 row symm, the dense symmetric product `C[i,j] = Σₖ A[i,k]·B[k,j]`, the standard `ik,kj->ij` with a square `A`.

    A is m by m and symmetric, B m by n and C m by n, so the one statement makes
    the kernel's M²N multiply–accumulates, M the extent of i and k and N that
    of j, and SOAP's Table 2 gives the leading term as 2M²N/√S. PolyBench/C
    4.2.1 at the pin, ``linear-algebra/blas/symm/symm.c``, ``#pragma scop``
    lines 92–103, is not one SOAP statement: per (i, j) it reduces a scalar
    ``temp2`` over ``k < i`` of ``B[k][j] * A[i][k]`` (lines 96–100) while
    accumulating ``C[k][j] += alpha * B[i][j] * A[i][k]`` (line 98), then assigns
    ``C[i][j] = beta * C[i][j] + alpha * B[i][j] * A[i][i] + alpha * temp2``
    (line 101): two statements write C in one iteration and a third scales it
    by ``beta``, the scaling is of compulsory-traffic order. The two triangular products
    are replaced by the dense control (not omitted lower-order work); the original
    interleaved writes and scaling wait for A9.
    The declaration reads every word of A, since it states no symmetry of
    values; reading only the triangle is stage 14's. C is the only output
    and k is the innermost loop, the nest PolyBench writes. The reproduction
    kept no record of SYMM.

    >>> p = symm(3, 2)
    >>> p.inputs, p.outputs, p.tensors["A"].shape, p.tensors["B"].shape, p.tensors["C"].shape
    (('A', 'B'), ('C',), (3, 3), (3, 2), (3, 2))
    >>> s, = p.statements.values()
    >>> (s.left.axes, s.right.axes, s.output.axes, s.reduction), p.loop_order("C"), p.work
    (('ik', 'kj', 'ij', 'k'), 'ijk', 18)
    >>> p.compulsory, p.total_words
    (21, 21)
    """
    return Program(dict(i=m, j=n, k=m), (
        Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k"),
    ), outputs=("C",), dimension_aliases=dict(i="M", j="N", k="M"))


def symmetrized_product_sum(a, b, c, d, previous):
    """Add the two products of the symmetrized product to the previous value: the function of the symmetrized product control."""
    return previous + a * b + c * d


def symmetrized_product(n: int) -> Program:
    """Declare the symmetrized product `C[i,j] += A[i,k]·B[k,j] + B[i,k]·A[k,j]`, with `C[i,j]` among its operands: a control of several operands.

    The statement lists its output among five operands and applies a function,
    so it accumulates through the listed operand. A is read as A[i,k] and A[k,j]
    and B as B[k,j] and B[i,k], which forces one extent on i, j and k. C is the
    only output and k is the innermost loop, the nest PolyBench writes. It is
    not a row of SOAP's Table 2, whose symm is the dense symmetric product
    ``symm`` declares: of work 2N³ and of the order of two GEMMs' traffic, it
    is compared with no row, and the solver stage derives its own term. The
    reproduction kept no record.

    >>> from deinsum import Point
    >>> p = symmetrized_product(2)
    >>> p.inputs, p.outputs, p.work, p.compulsory, p.loop_order("C")
    (('A', 'B'), ('C',), 8, 12, 'ijk')
    >>> p.sources(Point("C", (0, 1, 1)))
    (Word(array='A', indices=(0, 1)), Word(array='B', indices=(1, 1)), Word(array='B', indices=(0, 1)), Word(array='A', indices=(1, 1)), Point(statement='C', indices=(0, 1, 0)))
    """
    return Program(dict(i=n, j=n, k=n), [Statement(
        output=Access("C", "ij"),
        operands=(Access("A", "ik"), Access("B", "kj"), Access("B", "ik"), Access("A", "kj"), Access("C", "ij")),
        reduction="k", function=symmetrized_product_sum,
    )], outputs=("C",))


def neighbour_sums(a0, a1, b0, b1):
    """Multiply the sum of two neighbours of A by the sum of two neighbours of B: the function of Figure 2's St1."""
    return (a0 + a1) * (b0 + b1)


def st1(n: int, m: int) -> Program:
    """Declare Figure 2's `St1`, `C[i,j] = (A[i] + A[i+1])·(B[j] + B[j+1])`, an assignment with offsets and no reduction.

    A has n + 1 words and B m + 1, stated with ``shapes`` since each is read at
    a coordinate and its successor; the extents of i and j are n and m. Nothing
    accumulates: the statement reads no accumulator and assigns each C[i,j] at
    its own point. C is the only output. The reproduction kept no record.

    >>> from deinsum import Point
    >>> p = st1(2, 3)
    >>> (p.tensors["A"].shape, p.tensors["B"].shape, p.tensors["C"].shape), p.work, p.compulsory
    (((3,), (4,), (2, 3)), 6, 13)
    >>> p.words(Point("C", (1, 2)))
    (Word(array='A', indices=(1,)), Word(array='A', indices=(2,)), Word(array='B', indices=(2,)), Word(array='B', indices=(3,)), Word(array='C', indices=(1, 2)))
    """
    return Program({"i": n, "j": m}, [Statement(
        output=Access("C", "ij"),
        operands=(Access("A", "i"), Access("A", "i", offsets=(1,)), Access("B", "j"), Access("B", "j", offsets=(1,))),
        reduction="", function=neighbour_sums,
    )], outputs=("C",), shapes={"A": (n + 1,), "B": (m + 1,)})


def two_taps(k0, sample, k1, successor):
    """Apply two fixed taps to a sample and its successor: the function of the fixed-tap filter."""
    return k0 * sample + k1 * successor


def fixed_tap_filter(n: int) -> Program:
    """Declare the fixed-tap filter `O[i] = k₀·I[i] + k₁·I[i+1]` over the valid outputs `i < N − 1`, the taps scalar inputs.

    ``n`` is N, the length of I, whose shape is stated since I[i+1] shifts;
    the extent of i is N − 1, so that every access lands inside I. Over the
    full extent `i < N` the same accesses are refused, since I[i+1] leaves I
    at i = N − 1. The paper states no row for the filter: it is a control of
    the statement model in the spec's table, not a row of Table 2. The
    three-tap interior filter, which reads I at i − 1 as well, is
    ``three_tap_filter``, declared over its window by a domain rule.

    >>> from deinsum import Point
    >>> p = fixed_tap_filter(4)
    >>> p.inputs, p.outputs, p.work, p.compulsory
    (('k0', 'I', 'k1'), ('O',), 3, 9)
    >>> p.sources(Point("O", (1,)))
    (Word(array='k0', indices=()), Word(array='I', indices=(1,)), Word(array='k1', indices=()), Word(array='I', indices=(2,)))
    >>> p.incidence("O")
    ((0,), (1,), (0,), (1,), (1,))
    """
    return Program({"i": n - 1}, [Statement(
        output=Access("O", "i"),
        operands=(Access("k0", ""), Access("I", "i"), Access("k1", ""), Access("I", "i", offsets=(1,))),
        reduction="", function=two_taps,
    )], outputs=("O",), shapes={"I": (n,)})


def trmm(m: int, n: int) -> Program:
    """Declare SOAP's Table 2 row trmm, `C[i,j] = Σ_{k≤i} A[i,k]·B[k,j]`, a triangular reduction by a domain rule.

    The rule `k < i+1` bounds the reduction by the row, so the nest is i
    outermost, j next and k innermost, PolyBench's loop order, and A is m by m
    while B and C are m by n. C is the only output. The chain of C[i,j] has i+1
    steps, the work is n·M(M+1)/2 and the floor M(M+1)/2 + 2MN: A's
    triangle, B and C whole. SOAP's Table 2 gives the leading term as
    M²N/√S. PolyBench/C 4.2.1 at the pin, ``linear-algebra/blas/trmm/trmm.c``,
    ``#pragma scop`` lines 85–92, computes another instance of TRMM in place,
    ``B := alpha*A**T*B`` with A unit lower triangular: ``B[i][j] += A[k][i] *
    B[k][j]`` over ``k > i`` (lines 88–89), then ``B[i][j] *= alpha`` (line
    90). That nest is refused by the model: the read of B[k,j] at (i, j, k)
    precedes the first update (k, j, k+1) of its address in every loop order
    the rule admits, the bound on k naming i, and a same-statement read whose
    first reader precedes its address's first update is refused, the read
    seeing the input where the statement writes the address later. Here that
    is the kernel's intent, row i being computed from the rows below it before
    they are changed; the row is the spec's statement, of the same work up to
    the diagonal. The reproduction kept no record of TRMM.

    >>> p = trmm(3, 2)
    >>> tuple(p.statements), p.inputs, p.outputs, [p.tensors[name].shape for name in "ABC"]
    (('C',), ('A', 'B'), ('C',), [(3, 3), (3, 2), (3, 2)])
    >>> s, = p.statements.values()
    >>> (s.left.axes, s.right.axes, s.output.axes, s.reduction, s.bounds), p.loop_order("C")
    (('ik', 'kj', 'ij', 'k', (('k', (0, 'i+1')),)), 'ijk')
    >>> from deinsum import Word
    >>> p.work, p.compulsory, p.chain_length(Word("C", (2, 1)))  # Work 2·3·4/2; the floor 6 + 12.
    (12, 18, 3)
    """
    return Program(dict(i=m, j=n, k=m), [Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})], outputs=("C",), dimension_aliases=dict(i="M", j="N", k="M"))


def triangular_sum(n: int) -> Program:
    """Declare the triangular sum `s[i] = Σ_{j≤i} a[i,j]·b[j]`, the boundary of a ruled domain at its diagonal.

    The rule `j < i+1` makes every chain end at the diagonal; a and b are
    inputs, s the only output, of n words. The work is N(N+1)/2 and the floor
    N(N+1)/2 + 2N: a's triangle, b and s whole. The reproduction kept no
    record.

    >>> from deinsum import Word
    >>> p = triangular_sum(4)
    >>> tuple(p.statements), p.inputs, p.outputs, p.work, p.compulsory
    (('s',), ('a', 'b'), ('s',), 10, 18)
    >>> [p.chain_length(Word("s", (i,))) for i in range(4)]
    [1, 2, 3, 4]
    """
    return Program(dict(i=n, j=n), [Statement(Access("a", "ij"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i+1")})], outputs=("s",), dimension_aliases=dict(i="N", j="N"))


def uneven_split(n: int, w: int) -> Program:
    """Declare the uneven split `s[i] = Σ_{j<i+w} a[i,j]·b[j]`, with w an extent that no axis names.

    The rule `j < i+w` reads the extent W, spelled in uppercase since it is
    no axis of the statement; the clip at N cuts it where i+w passes the
    extent. a and b are inputs of n by n and n words, s the only output. The
    work is Σᵢ min(i+w, N) and the floor that sum plus 2N. The reproduction
    kept no record.

    >>> from deinsum import Word
    >>> p = uneven_split(4, 2)
    >>> tuple(p.statements), p.inputs, p.outputs, p.work, p.compulsory
    (('s',), ('a', 'b'), ('s',), 13, 21)
    >>> [p.chain_length(Word("s", (i,))) for i in range(4)]  # 2, 3, 4, 4 steps: the clip binds from i = 2.
    [2, 3, 4, 4]
    """
    return Program(dict(i=n, j=n, w=w), [Statement(Access("a", "ij"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i+W")})], outputs=("s",))


def short_inner(n: int) -> Program:
    """Declare the short inner domain `s[i] = Σ_{j<i-2} a[i,j]·b[j]` in place, so that s[0..2] keep their input value.

    The rule `j < i-2` leaves the inner loop empty at i < 3: the chains of
    s[0..2] have no update, the addresses keep version 0, their input value,
    and are still an output of the program. a and b are inputs, s the only
    output and updated in place. The work is Σᵢ max(i-2, 0) and the floor
    (N-3)(N-2)/2 + 3(N-3): a's addresses, b[0..N-4], and each written s read
    at its first step and stored. The reproduction kept no record.

    >>> from deinsum import Word
    >>> p = short_inner(6)
    >>> tuple(p.statements), p.inputs, p.outputs, p.work, p.compulsory, p.updates_in_place("s")
    (('s',), ('a', 'b', 's'), ('s',), 6, 15, True)
    >>> [p.chain_length(Word("s", (i,))) for i in range(6)]
    [0, 0, 0, 1, 2, 3]
    """
    return Program(dict(i=n, j=n), [Statement(Access("a", "ij"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i-2")})], outputs=("s",), in_place=("s",))


def three_taps(minus, before, zero, centre, plus, after):
    """Apply three fixed taps to a sample and its two neighbours: the function of the three-tap filter."""
    return minus * before + zero * centre + plus * after


def three_tap_filter(n: int) -> Program:
    """Declare the three-tap interior filter `O[i-1] = k₋₁·I[i-1] + k₀·I[i] + k₁·I[i+1]` over the window `0 < i < N − 1`, the taps scalar inputs.

    The window is a domain rule, `1 <= i < I-1`, and is what keeps the
    shifted reads inside I: over the full extent `i < N` the read I[i-1]
    leaves I at i = 0 and the declaration is refused. I has N words, stated
    with ``shapes``; O[i-1] is written at i, so O has N − 2 words and every
    one is written. The floor reads the three taps and I once, three shifted
    accesses whose images cover I, and stores N − 2: 2N + 1. The paper states
    no row for the filter: it is a control of the statement model in the
    spec's table, not a row of Table 2. The reproduction kept no record.

    >>> from deinsum import Point
    >>> p = three_tap_filter(5)
    >>> tuple(p.statements), p.inputs, p.outputs, p.work, p.compulsory
    (('O',), ('km', 'I', 'k0', 'kp'), ('O',), 3, 11)
    >>> p.statements["O"].bounds, p.tensors["O"].shape, [q.indices for q in p.points("O")]
    ((('i', (1, 'I-1')),), (3,), [(1,), (2,), (3,)])
    >>> p.sources(Point("O", (2,)))
    (Word(array='km', indices=()), Word(array='I', indices=(1,)), Word(array='k0', indices=()), Word(array='I', indices=(2,)), Word(array='kp', indices=()), Word(array='I', indices=(3,)))
    """
    window = Statement(output=Access("O", "i", offsets=(-1,)),
                       operands=(Access("km", ""), Access("I", "i", offsets=(-1,)), Access("k0", ""), Access("I", "i"), Access("kp", ""), Access("I", "i", offsets=(1,))),
                       reduction="", function=three_taps, bounds={"i": (1, "I-1")})
    return Program({"i": n}, [window], outputs=("O",), shapes={"I": (n,), "O": (n - 2,)})


def stencil_average(left, centre, right, forcing):
    """Average three neighbours in time and add the forcing, the function of the paper's Example 1."""
    return Fraction(left + centre + right, 3) + forcing


def example_one(n: int, t: int) -> Program:
    """Declare the paper's Example 1, `A[i,t+1] = (A[i-1,t] + A[i,t] + A[i+1,t])/3 + B[i]` for `t >= 1` and `t <= i < N-t`, A updated in place.

    The statement reads the array it writes through three shifted accesses,
    each read naming the update of the step before, `(t-1, i-1)`, `(t-1, i)`
    or `(t-1, i+1)`, and the input word where no update precedes it, at
    `t = 1` and along the boundary. A is N by T+1, an input whose column 0,
    never named, and the rows outside the window keep their values, and the
    only output; B is an input of N words. The floor reads each address a
    read names before any update writes it, column 1, the step the reads
    start from, and B once, and stores each written address: at N = 5,
    T = 3 the four points `(1,1), (1,2), (1,3), (2,2)` store four addresses
    and read A[0..4,1] and B[1..3], twelve words. The paper states no term
    for the example: it is a control of the statement model in the spec's
    table, not a row of Table 2, whose stencil rows are PolyBench's.

    >>> from deinsum import Point, Word
    >>> p = example_one(5, 3)
    >>> [q.indices for q in p.points("A")], p.work, p.compulsory
    ([(1, 1), (1, 2), (1, 3), (2, 2)], 4, 12)
    >>> p.sources(Point("A", (2, 2))), p.sources(Point("A", (1, 2)))
    ((Point(statement='A', indices=(1, 1)), Point(statement='A', indices=(1, 2)), Point(statement='A', indices=(1, 3)), Word(array='B', indices=(2,))), (Word(array='A', indices=(1, 1)), Word(array='A', indices=(2, 1)), Word(array='A', indices=(3, 1)), Word(array='B', indices=(2,))))
    """
    step = Statement(output=Access("A", "it", offsets=(0, 1)),
                     operands=(Access("A", "it", offsets=(-1, 0)), Access("A", "it"), Access("A", "it", offsets=(1, 0)), Access("B", "i")),
                     reduction="", function=stencil_average, order="ti", bounds={"t": (1, "T"), "i": ("t", "I-t")})
    return Program({"i": n, "t": t}, [step], ("A",), in_place=("A",), shapes={"A": (n, t + 1)})


def lu_step(previous, left, right):
    """Subtract a product from the accumulator, the update of the LU and Cholesky rows."""
    return previous - left * right


def lu(n: int) -> Program:
    """Declare SOAP's Table 2 row lu by its leading-order statement, `A[i,j] -= A[i,k]·A[k,j]` for `k < i` and `k < j`, in place on the input A.

    PolyBench/C 4.2.1 at the pin, ``linear-algebra/solvers/lu/lu.c``, ``#pragma
    scop`` lines 89–103, makes the same update in two loops per row i:
    ``A[i][j] -= A[i][k] * A[k][j]`` over ``k < j`` for ``j < i`` (lines 91–94),
    ``A[i][j] /= A[j][j]`` (line 95), then the update over ``k < i`` for
    ``j >= i`` (lines 97–101). The two loops are the one domain `k < i, k < j`
    the row declares in the paper's nest (SOAP §5.1, Example 4), k outermost:
    PolyBench's innermost k would need the bound `k < min(i, j)`, which one
    bound on an axis cannot spell, and two statements writing A wait for
    several statements writing one array in statement order (the engine
    plan's A9), as the division does, both of compulsory-traffic order.
    ``ludcmp`` (``ludcmp.c``, lines 104–135) is the same update through a
    temporary ``w`` followed by two triangular solves, and shares the row's
    term. The statement lists its output and reads A through two other
    accesses: the read of A[i,k] at `(k, i, j)` names the update `(k-1, i, k)`
    and the read of A[k,j] the update `(k-1, k, j)`, the input word at `k = 0`.
    The work is N(N-1)(2N-1)/6, thirty points at N = 5. The floor reads every
    address at version 0, A[0,0] excepted, the first row and column through
    the other accesses and each written address at its first step, and stores
    each written address: N² - 1 + (N-1)², forty at N = 5. SOAP's Table 2
    gives the leading term as 2N³/(3√S).

    >>> from deinsum import Point, Word
    >>> p = lu(5)
    >>> p.loop_order("A"), p.work, p.compulsory
    ('kij', 30, 40)
    >>> p.sources(Point("A", (1, 2, 3))), p.sources(Point("A", (0, 1, 2)))
    ((Point(statement='A', indices=(0, 2, 3)), Point(statement='A', indices=(0, 2, 1)), Point(statement='A', indices=(0, 1, 3))), (Word(array='A', indices=(1, 2)), Word(array='A', indices=(1, 0)), Word(array='A', indices=(0, 2))))
    """
    return _factorization_update(("k+1", "J"), n)


def _factorization_update(j: tuple[str, str], n: int) -> Program:
    """Declare the update statement of the LU row and the right-looking Cholesky control, `A[i,j] -= A[i,k]·A[k,j]` in LU's nest k, i, j over `i > k` and the rule ``j`` on j, in place on the input A of n by n."""
    update = Statement(output=Access("A", "ij"), operands=(Access("A", "ij"), Access("A", "ik"), Access("A", "kj")), reduction="k", function=lu_step,
                       order="kij", bounds={"i": ("k+1", "I"), "j": j})
    return Program({"i": n, "j": n, "k": n}, [update], ("A",), in_place=("A",), dimension_aliases=dict(i="N", j="N", k="N"))


def cholesky(n: int) -> Program:
    """Declare SOAP's Table 2 row cholesky by its leading-order statement, PolyBench's dot-product form `A[i,j] -= Σ_{k<j} A[i,k]·A[j][k]` for `j < i`, in place on the input A.

    PolyBench/C 4.2.1 at the pin, ``linear-algebra/solvers/cholesky/cholesky.c``,
    ``#pragma scop`` lines 89–104: for each row i, ``A[i][j] -= A[i][k] *
    A[j][k]`` over ``k < j`` for ``j < i`` (lines 92–95), ``A[i][j] /= A[j][j]``
    (line 96), then the diagonal ``A[i][i] -= A[i][k] * A[i][k]`` over ``k < i``
    (lines 99–101) and its square root (line 102). The row is the first
    statement; the division, the diagonal's reduction and the square root are
    of order N² and wait for several statements writing one array in statement
    order (the engine plan's A9), so the diagonal and column 0 keep their
    input value and each read sees the completed, undivided chain of its
    address: the read of A[i,k] at `(i, j, k)` names the update `(i, k, k-1)`
    and the read of A[j,k] the update `(j, k, k-1)`, the input word at `k = 0`.
    The nest is PolyBench's, i outermost and k innermost. The work is
    N(N-1)(N-2)/6, ten points at N = 5; the floor reads column 0 and each
    written address at its first step, N(N-1)/2 words for N ≥ 3, and stores the
    (N-1)(N-2)/2 written ones: (N-1)² total, sixteen at N = 5. For N ≤ 2
    the update domain and traffic are empty. SOAP's Table 2 gives the leading term as
    N³/(3√S), which it improves twofold. The right-looking form over the
    triangle `k < j <= i` is the control ``right_looking_cholesky``; the paper
    prints no cholesky statement.

    >>> from deinsum import Point, Word
    >>> p = cholesky(5)
    >>> p.loop_order("A"), p.work, p.compulsory
    ('ijk', 10, 16)
    >>> p.sources(Point("A", (3, 2, 1))), p.sources(Point("A", (2, 1, 0)))
    ((Point(statement='A', indices=(3, 2, 0)), Point(statement='A', indices=(3, 1, 0)), Point(statement='A', indices=(2, 1, 0))), (Word(array='A', indices=(2, 1)), Word(array='A', indices=(2, 0)), Word(array='A', indices=(1, 0))))
    """
    dots = Statement(output=Access("A", "ij"), operands=(Access("A", "ij"), Access("A", "ik"), Access("A", "jk")), reduction="k", function=lu_step,
                     bounds={"j": (0, "i"), "k": (0, "j")})
    return Program({"i": n, "j": n, "k": n}, [dots], ("A",), in_place=("A",), dimension_aliases=dict(i="N", j="N", k="N"))


def right_looking_cholesky(n: int) -> Program:
    """Declare the right-looking Cholesky update `A[i,j] -= A[i,k]·A[k,j]` for `k < j <= i`, in place on the input A: a shape control of a same-statement read over a triangle.

    The trailing triangle is updated at each k from the factor's column k and
    its row k, which the upper triangle holds untouched; the records of ticket
    05 call it the bordered form. The statement is LU's over the lower
    triangle, `j <= i`, twenty points at N = 5. The read of A[i,k] names the
    update `(k-1, i, k)`, as in LU; the read of A[k,j], with `k < j`, lies in
    the upper triangle, which no update writes, and names the input word at
    every point. The floor reads the ten addresses of the upper triangle
    through A[k,j], the four of the first column below the diagonal through
    A[i,k], and each written address at its first step, twenty-four, and
    stores the ten written addresses: thirty-four at N = 5. It is compared
    with no row: the row is PolyBench's dot-product form, ``cholesky``.

    >>> from deinsum import Point, Word
    >>> p = right_looking_cholesky(5)
    >>> p.loop_order("A"), p.work, p.compulsory
    ('kij', 20, 34)
    >>> p.sources(Point("A", (1, 3, 2)))
    (Point(statement='A', indices=(0, 3, 2)), Point(statement='A', indices=(0, 3, 1)), Word(array='A', indices=(1, 2)))
    """
    return _factorization_update(("k+1", "i+1"), n)
