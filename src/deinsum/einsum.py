"""Compile explicit dense einsum expressions and contraction paths into Program.

Contraction-path optimization is independent of SOAP communication analysis.
No numerical tensors, tiles, process grids or execution schedules are built.
"""

from dataclasses import dataclass
from string import ascii_letters
from collections.abc import Mapping

from .model import Access, Program, Statement
from .proofs import ProofSelection, analyze_certified


@dataclass(frozen=True)
class EinsumDeclaration:
    """Keep the original expression, chosen path, and resulting statement DAG."""

    expression: str
    path: tuple[tuple[int, int], ...]
    path_source: str
    program: Program

    def analyze(self, capacity: int, **kwargs) -> ProofSelection:
        """Run SOAP proof selection on exactly this contraction DAG."""
        return analyze_certified(self.program, capacity, **kwargs)


def declare_einsum(expression: str, extents: Mapping[str, int], *,
                   path=None, input_names=None, output_name="result",
                   dimension_aliases=None) -> EinsumDeclaration:
    """Translate an explicit einsum into binary dense contractions.

    Path pairs address the current operand list: remove the selected pair,
    append its intermediate, and repeat. Labels still needed by unselected
    operands or the requested output remain live. The default left fold is
    deterministic, not optimized. Pass path="optimal" for opt_einsum's
    shape-only path search (optional dependency, arithmetic cost not I/O).

    This frontend supports arbitrary ranks and multiple reduction labels,
    including scalar operands/results. No ellipses, broadcasting, diagonal
    extraction, implicit output or aliasing is inferred.

    >>> d = declare_einsum("ij,jk,jl->ikl", dict(i=2,j=3,k=4,l=5))
    >>> [(s.output.axes,s.reduction) for s in d.program.statements.values()]
    [('ijk', ''), ('ikl', 'j')]
    """
    if not isinstance(expression, str) or expression.count("->") != 1:
        raise ValueError("require explicit einsum input and output labels with ->")
    left, output = ("".join(side.split()) for side in expression.split("->"))
    labels = left.split(",")
    if len(labels) < 2:
        raise ValueError("require at least two operands")
    if any(set(axes)-set(ascii_letters) or len(set(axes)) != len(axes)
           for axes in (*labels, output)):
        raise ValueError("require distinct single-letter labels per operand and output")
    all_axes = set().union(*map(set, labels))
    if not set(output) <= all_axes or set(extents) != all_axes:
        raise ValueError("declare exactly the input labels as extents; output must come from inputs")
    if any(type(n) is not int or n < 1 for n in extents.values()):
        raise ValueError("require positive integral extents")
    names = tuple(f"input{i}" for i in range(len(labels))) if input_names is None else tuple(input_names)
    if (len(names) != len(labels) or len(set((*names,output_name))) != len(labels)+1 or
            any(not isinstance(n,str) or not n for n in (*names,output_name))):
        raise ValueError("require distinct nonempty input and output storage names")

    source = "explicit"
    if path is None:
        source = "left fold"
        path = [(0,1), *((size-1,0) for size in range(len(labels)-1,1,-1))]
    elif isinstance(path,str):
        if path != "optimal":
            raise ValueError("pass binary path pairs or 'optimal'")
        try:
            import opt_einsum
        except ImportError as exc:
            raise ImportError("path='optimal' requires opt_einsum (install deinsum[einsum])") from exc
        path, _ = opt_einsum.contract_path(
            f"{left}->{output}", *(tuple(extents[a] for a in axes) for axes in labels),
            shapes=True, optimize="optimal")
        source = "opt_einsum optimal"
    try:
        path = tuple(tuple(pair) for pair in path)
    except TypeError as exc:
        raise ValueError("require a sequence of binary path pairs") from exc
    if len(path)!=len(labels)-1:
        raise ValueError("binary path must contain one fewer step than operands")

    live = [Access(n,a) for n,a in zip(names,labels,strict=True)]
    statements = []
    used = set((*names,output_name))
    next_id = 0
    for step, pair in enumerate(path):
        if (len(pair)!=2 or any(type(p) is not int or not 0<=p<len(live) for p in pair)
                or pair[0]==pair[1]):
            raise ValueError(f"invalid current-operand path pair at step {step}: {pair!r}")
        a,b = (live[p] for p in pair)
        remaining = [access for p,access in enumerate(live) if p not in pair]
        union = "".join(dict.fromkeys(a.axes+b.axes))
        needed = set(output).union(*(set(access.axes) for access in remaining))
        if remaining:
            axes = "".join(x for x in union if x in needed)
            while f"tmp{next_id}" in used:
                next_id += 1
            name = f"tmp{next_id}"
            used.add(name)
        else:
            axes,name = output,output_name
        reduction = "".join(x for x in union if x not in axes)
        result = Access(name,axes)
        statements.append(Statement(a,b,result,reduction,order=axes+reduction))
        live = [*remaining,result]
    program = Program(extents, statements, outputs=(output_name,), dimension_aliases=dimension_aliases)
    return EinsumDeclaration(f"{left}->{output}",path,source,program)
