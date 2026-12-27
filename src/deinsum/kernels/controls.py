"""Declare the controls: 2MM, 3MM, the §II chain, SYRK, SYMM, the symmetrized product, Figure 2's St1, a fixed-tap filter, and RI-TK.

2MM, the §II chain and RI-TK are declared on the paths the pinned reproduction's
harness requested for them; the records under ``repro/upstream-soap/observed``
confirm that upstream chose the same contractions, spelled with other operand
and result orders. The reproduction kept no record of 3MM, SYRK, SYMM, the
symmetrized product, St1 or the filter: each is declared on its standard path,
the three products PolyBench chains, the square of one matrix, SOAP's Table 2
row of a symmetric product, a symmetrized product of several operands that no
row compares with, Figure 2's assignment with offsets, and a filter whose taps
are scalar inputs.
Extents are bound in the order that gives every reducing statement the nest
PolyBench writes for its kernels, its free axes outermost and its reduction
innermost, so that statement order is the paper's program;
``Program.loop_order`` names it. A statement that reduces nothing, the §II
chain's product, takes the order that is left over.

The general statements declare their functions as named functions of scalars,
which numerical replay applies in exact arithmetic and the I/O analysis never
inspects. RI-TK is the RI program's first variation, declared beside the
controls.
"""

from ..model import Access, Program, Statement


def two_mm(i: int, j: int, k: int, l: int) -> Program:
    """Declare two chained products on the path the reproduction recorded, `ij,jk->ik` then `ik,kl->il`.

    X[i,k] = Σⱼ A[i,j]·B[j,k], then C[i,l] = Σₖ X[i,k]·D[k,l]. C is the only
    output and X the only intermediate. Each statement nests i outermost, its
    other free axis next and its reduction innermost, as PolyBench's 2MM does.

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
    """Declare three chained products on the standard path `ij,jk->ik`, `ik,kl->il`, `il,lm->im`.

    X[i,k] = Σⱼ A[i,j]·B[j,k], Y[i,l] = Σₖ X[i,k]·D[k,l], then
    C[i,m] = Σₗ Y[i,l]·E[l,m]. C is the only output; X and Y are intermediates.
    The reproduction kept no record of 3MM.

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
    """Declare a symmetric product of one n-by-m matrix with itself, the standard `ik,jk->ij`.

    C[i,j] = Σₖ A[i,k]·A[j,k] with A of shape n by m, read through two accesses
    of one tensor; C is the only output. SOAP's Table 2 gives its leading term
    as MN²/√S with M the extent of k; the reproduction kept no record of SYRK.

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
    ), outputs=("C",))


def symm(m: int, n: int) -> Program:
    """Declare SOAP's Table 2 row symm, the dense symmetric product `C[i,j] = Σₖ A[i,k]·B[k,j]`, the standard `ik,kj->ij` with a square `A`.

    A is m by m and symmetric, B m by n and C m by n, so the one statement makes
    the kernel's M²N multiply–accumulates, M the extent of i and k and N that
    of j, and SOAP's Table 2 gives its leading term as 2M²N/√S. PolyBench's
    kernel reads only the lower triangle of A, through two products over
    triangles, and scales C by β: those statements are of compulsory-traffic
    order, are omitted here and return when several statements can write one
    array. The declaration reads every word of A, since it states no symmetry
    of values; reading only the triangle is stage 14's. C is the only output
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
    ), outputs=("C",))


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
    at i = N − 1. The paper states no term for the filter; a three-tap
    interior filter needs a domain rule and waits for a later ticket.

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
