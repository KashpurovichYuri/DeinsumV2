"""Full multiwriter controls for the finite ordered-version model."""

from fractions import Fraction
from math import isqrt

from ..model import Access, Statement
from ..ordered import OrderedProgram
from .controls import lu_step


def scaled_gemm(i: int, j: int, k: int, *, alpha=1, beta=1) -> OrderedProgram:
    """Declare GEMM with an explicit scaling of the original C.

    Constants are not array reads. The declared scaling reads C even if
    beta is zero; removing that read would be a different declaration.
    """
    c = Access("C","ij")
    return OrderedProgram(dict(i=i,j=j,k=k),{
        "scale":Statement(output=c,operands=(c,),reduction="",function=lambda x:beta*x),
        "product":Statement(output=c,operands=(Access("A","ik"),Access("B","kj"),c),
                            reduction="k",function=lambda a,b,x:x+alpha*a*b),
    },inputs=("A","B","C"),outputs=("C",))


def scaled_syrk(m: int, n: int) -> OrderedProgram:
    """Declare DaCe's triangular SYRK: beta scale, alpha product and ordered k.

    Both scalar parameters are real input words (rank zero instead of
    one-element arrays). Factor and accumulator storage match the source.
    """
    c = Access("C","ij")
    return OrderedProgram(dict(i=n,j=n,k=m),{
        "scale":Statement(output=c,operands=(c,Access("beta","")),reduction="",
                          function=lambda x,b:x*b,order="ij",bounds={"j":(0,"i+1")}),
        "product":Statement(output=c,operands=(Access("A","ik"),Access("A","jk"),Access("alpha",""),c),
                            reduction="k",function=lambda a,b,alpha,x:x+alpha*a*b,
                            order="ikj",bounds={"j":(0,"i+1")}),
    },inputs=("A","C","alpha","beta"),outputs=("C",),dimension_aliases=dict(i="N",j="N",k="M"))


def _divide(x, y):
    """Divide exactly for rational control inputs, refusing a zero pivot."""
    return Fraction(x)/Fraction(y)


def _square_root(x):
    """Take a positive rational square root for exact Cholesky control data."""
    x = Fraction(x)
    if x<=0:
        raise ValueError("Cholesky needs a positive pivot")
    a,b = isqrt(x.numerator),isqrt(x.denominator)
    if a*a!=x.numerator or b*b!=x.denominator:
        raise ValueError("exact Cholesky replay requires rational square pivots")
    return Fraction(a,b)


def ordered_lu(n: int) -> OrderedProgram:
    """Declare unpivoted right-looking LU from the 2020 paper's two stages.

    For each k first divide A[i,k] by A[k,k] (i>k), then update the
    full trailing square (i,j>k). A remains one physical buffer.
    """
    column,diagonal,cell = Access("A","ik"),Access("A","kk"),Access("A","ij")
    return OrderedProgram(dict(k=n,i=n,j=n),{
        "divide":Statement(output=column,operands=(column,diagonal),reduction="",
                           function=_divide,order="ki",bounds={"i":("k+1","I")}),
        "update":Statement(output=cell,operands=(cell,column,Access("A","kj")),reduction="k",
                           function=lu_step,order="kij",bounds={"i":("k+1","I"),"j":("k+1","J")}),
    },inputs=("A",),outputs=("A",),outer="k",dimension_aliases=dict(k="N",i="N",j="N"))


def ordered_cholesky(n: int) -> OrderedProgram:
    """Declare full right-looking lower Cholesky on one physical buffer.

    Normalize the diagonal, divide the lower column, then update the
    lower trailing triangle. Use A[j,k], not the untouched upper A[k,j].
    Numeric replay uses positive rational-square pivots for exactness;
    dependency-only replay does not evaluate square roots.
    """
    column,diagonal,cell = Access("A","ik"),Access("A","kk"),Access("A","ij")
    return OrderedProgram(dict(k=n,i=n,j=n),{
        "sqrt":Statement(output=diagonal,operands=(diagonal,),reduction="",function=_square_root,order="k"),
        "divide":Statement(output=column,operands=(column,diagonal),reduction="",
                           function=_divide,order="ki",bounds={"i":("k+1","I")}),
        "update":Statement(output=cell,operands=(cell,column,Access("A","jk")),reduction="k",
                           function=lu_step,order="kij",bounds={"i":("k+1","I"),"j":("k+1","i+1")}),
    },inputs=("A",),outputs=("A",),outer="k",dimension_aliases=dict(k="N",i="N",j="N"))
