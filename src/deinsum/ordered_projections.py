"""Certified final-factor role caps for a selected ordered multiwriter product.

All proofs here hold under strict physical version replay, not arbitrary
vertex recomputation. Source finality is tested symbolically over the
whole declaration, including writers outside the counted statement.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import prod

from ._phase_algebra import PowerProduct, monomial_cap
from ._symbolic_domain import dimension_map, ordered_constraints, ordered_volume
from .bounds import PhaseBound, Scope, UnsupportedProof, phase_bound
from .covers import MonomialWorkCap
from .model import Access
from .ordered import OrderedProgram, compile_versions
from .version_projections import ProjectionCandidate, _closure, _disjoint


def _writer_precedes(program, writer, reader, factor, edges):
    """Prove disjointness or strict earlier reference order for equal addresses.

    Use distinct copies of iteration variables for writer and reader.
    Identifying the projected physical coordinates may contradict their
    ordered domains. Otherwise compare lexicographic timestamps: common
    outer loop, stage, local loop. At a weak inequality recurse only in
    its equality case. This is a sufficient test, never a guessed order.
    """
    output = program.statement(writer).output
    if output.has_offsets:
        raise UnsupportedProof("offset writer finality is not derived")
    nodes = tuple((side,a) for side,name in (("w",writer),("r",reader)) for a in program.axes[name])
    relations = [((side,a),(side,b),strict) for side,name in (("w",writer),("r",reader))
                 for a,b,strict in edges[name]]
    for a,b in zip(output.axes,factor.axes,strict=True):
        relations.extend(((("w",a),("r",b),0),(("r",b),("w",a),0)))
    closed = _closure(nodes,relations)
    if any(closed.get((a,a))==1 for a in nodes):
        return "disjoint"

    def earlier(axis):
        """Test one lexicographic axis and retain the tie case."""
        nonlocal closed
        a,b = ("w",axis),("r",axis)
        if closed.get((a,b))==1:
            return True
        if (a,b) not in closed:
            raise UnsupportedProof(f"cannot establish finality of {factor} against writer {writer}")
        relations.extend(((a,b,0),(b,a,0)))
        closed = _closure(nodes,relations)
        return False

    for axis in program.outer:
        if earlier(axis):
            return "earlier outer coordinate"
    stages = tuple(program.statements)
    if stages.index(writer)<stages.index(reader):
        return "earlier stage"
    if writer==reader:
        # Both copies of a single statement have the same local order.
        for axis in program.loop_order(writer)[len(program.outer):]:
            if earlier(axis):
                return "earlier local coordinate"
    raise UnsupportedProof(f"cannot establish finality of {factor} against writer {writer}")


@dataclass(frozen=True)
class OrderedProjectionCertificate:
    """Retain the symbolic counted caps, whole-writer checks and correction.

    The finite phase count is for strict physical ordered versions.
    The artificial correction upper-bounds terminal role-change marks
    by physical storage size, not by the number of intermediate writes.
    """
    program: OrderedProgram
    statement: str
    dimensions: tuple[tuple[str,str],...]
    roles: tuple[Access,...]
    groups: tuple[tuple[int,...],...]
    writer_checks: tuple[tuple[Access,str,str],...]
    artificial: int
    candidates: tuple[ProjectionCandidate,...]

    @property
    def contract(self) -> str:
        """Name the strict physical execution contract of these counts."""
        return "strict physical ordered versions"

    def finite_bounds(self, capacity: int, *, budget: int | None = None,
                      exact_compulsory: bool = False) -> tuple[PhaseBound,...]:
        """Specialize each cap, optionally enumerate the exact compulsory floor.

        By default use a conservative individual-image floor so large shapes
        need not materialize the reference graph. exact_compulsory=True
        uses the finite version oracle (small controls only).
        """
        if self!=analyze_ordered_projections(self.program,self.statement,dimensions=dict(self.dimensions)):
            raise ValueError("ordered projection certificate disagrees with declaration")
        if type(capacity) is not int or capacity<3 or type(exact_compulsory) is not bool:
            raise ValueError("require capacity of at least three words and a Boolean floor option")
        values = {symbol:self.program.extents[a] for a,symbol in self.dimensions}
        floor = compile_versions(self.program).compulsory if exact_compulsory else self.program.compulsory_floor()
        return tuple(phase_bound(capacity,int(c.work.evaluate(values)),
                                 (MonomialWorkCap(c.cap.radicand,c.cap.root,c.cap.powers[0][1]),),
                                 artificial=self.artificial,floor=floor,budget=budget,
                                 scope=Scope(made_once=(self.roles[-1].name,)) if self.artificial else Scope())
                     for c in self.candidates)

    def finite_bound(self, capacity: int, **kwargs) -> PhaseBound:
        """Return the strongest individual proven finite count."""
        return max(self.finite_bounds(capacity,**kwargs),key=lambda b:(b.value,b.term))


def analyze_ordered_projections(program: OrderedProgram, statement: str, *,
                                dimensions=None) -> OrderedProjectionCertificate:
    """Derive a final-factor role cap for one coordinate matrix product.

    Ignore scalar operands in the projection cover (their traffic is
    still accounted for in the compulsory floor and replay). Require
    initial storage for all counted roles and every writer of that storage
    to consume its own previous value. For each same-array factor, prove
    all overlapping writers precede the read, even outside the statement.
    Group factor images unless disjointness is proved. A monotone terminal
    role change is charged once per address. No version enumeration.

    >>> from deinsum import ordered_lu
    >>> report = analyze_ordered_projections(ordered_lu(8),"update")
    >>> str(report.candidates[0].term.leading), report.artificial
    ('(2/3*N^3)*S^(-1/2)', 64)
    """
    if not isinstance(program,OrderedProgram):
        raise TypeError("expected an OrderedProgram")
    s = program.statement(statement)
    # Ignoring scalar operands can only weaken a lower projection bound.
    factors = tuple(a for a in s.operands if a!=s.output and a.axes)
    roles = (*factors,s.output)
    axes = tuple(program.axes[statement])
    if (not s.accumulates or len(factors)!=2 or len(axes)!=3 or len(s.reduction)!=1 or
        any(a.has_offsets or len(a.axes)!=2 for a in roles) or
        {frozenset(a.axes) for a in roles}!={frozenset(pair) for pair in combinations(axes,2)}):
        raise UnsupportedProof("require a three-coordinate accumulating product")
    touched = {a.name for a in roles}
    if not touched<=set(program.inputs):
        raise UnsupportedProof("require initially available storage for every role")
    for writer in program.statements.values():
        if writer.output.name in touched and not writer.accumulates:
            raise UnsupportedProof("a writer of role storage can create a value without reading its prior version")
    mapping = dimension_map(program,dimensions)
    dims = dict(mapping)
    edges = {name:ordered_constraints(program,name) for name in program.statements}
    work = ordered_volume(axes,dims,edges[statement]) if edges[statement] is not None else None
    if work is None:
        raise UnsupportedProof("symbolic counted domain is not derived")
    values = {symbol:program.extents[a] for a,symbol in mapping}
    if work.evaluate(values)!=program.work_of(statement):
        raise ValueError("symbolic work disagrees with the declared domain")
    checks = []
    for factor in factors:
        for name,writer in program.statements.items():
            if writer.output.name!=factor.name:
                continue
            if edges[name] is None:
                raise UnsupportedProof("writer domain finality is not derived")
            checks.append((factor,name,_writer_precedes(program,name,statement,factor,edges)))
    relations = _closure(axes,edges[statement])
    groups = ((0,),(1,),(2,)) if _disjoint(*factors,relations) else ((0,1),(2,))
    weights = tuple(Fraction(len(g),2) for g in groups)
    candidates = [ProjectionCandidate("ordinary roles",work,monomial_cap(weights,"X"))]
    # The reflected strict half uses the same factor union on both sides.
    i,j = s.output.axes
    a,b = factors
    if (groups==((0,1),(2,)) and a.name==b.name and
            a.axes.translate(str.maketrans({i:j,j:i}))==b.axes):
        edge = (i,j,1) if (i,j) in relations else (j,i,1) if (j,i) in relations else None
        strict = None if edge is None else ordered_volume(axes,dims,(*edges[statement],edge))
        if strict is not None:
            cap = candidates[0].cap
            candidates.append(ProjectionCandidate("strict symmetric half",strict,
                              PowerProduct(cap.radicand/2,cap.root,cap.powers)))
    artificial = prod(program.shapes[s.output.name]) if any(a.name==s.output.name for a in factors) else 0
    return OrderedProjectionCertificate(program,statement,mapping,roles,groups,tuple(checks),
                                        artificial,tuple(candidates))
