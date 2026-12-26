"""Declare the controls: 2MM, 3MM, the §II chain, SYRK, and RI-TK, the RI program's first variation, beside them.

2MM, the §II chain and RI-TK are declared on the paths the pinned reproduction's
harness requested for them; the records under ``repro/upstream-soap/observed``
confirm that upstream chose the same contractions, spelled with other operand
and result orders. The reproduction kept no record of 3MM or SYRK: each is
declared on its standard path, the three products PolyBench chains and the
square of one matrix. Extents are bound in the order that gives every reducing
statement the nest PolyBench writes for its kernels, its free axes outermost
and its reduction innermost, so that statement order is the paper's program;
``Program.loop_order`` names it. A statement that reduces nothing, the §II
chain's product, takes the order that is left over.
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


def ri_tk(i: int, m: int, s: int, p: int, n: int) -> Program:
    """Declare RI-TK on the path the reproduction recorded, spelled here `is,msp->imp` then `imp,inp->mn`.

    B[i,m,p] = Σₛ C[i,s]·X[m,s,p], then K[m,n] = Σₚᵢ B[i,m,p]·B′[i,n,p], reduced
    over p then i, the auxiliary index outermost as the benchmark contract's K2
    reduces it. B′ is a distinct input, not B read again. K is the only output.
    The record spells the same contractions `msp,is->mpi -> mpi,inp->mn`.

    >>> p = ri_tk(2, 3, 5, 7, 11)
    >>> tuple(p.statements), p.inputs, p.outputs
    (('B', 'K'), ('C', 'X', 'B′'), ('K',))
    >>> [(s.left.axes, s.right.axes, s.output.axes, s.reduction) for s in p.statements.values()]
    [('is', 'msp', 'imp', 's'), ('imp', 'inp', 'mn', 'pi')]
    >>> (p.loop_order("B"), p.loop_order("K")), p.compulsory, p.total_words
    (('mips', 'mnpi'), 302, 344)
    """
    return Program(dict(m=m, n=n, i=i, p=p, s=s), (
        Statement(Access("C", "is"), Access("X", "msp"), Access("B", "imp"), "s"),
        Statement(Access("B", "imp"), Access("B′", "inp"), Access("K", "mn"), "pi"),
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
