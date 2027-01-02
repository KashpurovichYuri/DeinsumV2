"""Physical-address projection caps valid even for fixed-CDAG recomputation.

Initial-backed addresses are paid for by a resident or loaded version:
follow the actual same-address predecessor chain until it leaves the phase.
Fresh, sole-writer final accumulators instead select the actual lineage
of one final store per address, with at most one artificial root per address.
No final-factor separation across versions is assumed. The same proof
also holds for strict physical replay: every initial-backed address
has the same within-phase prior ancestry, and a fresh final has a
unique lineage; the budget counts physical words in both cases.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import prod

from ._phase_algebra import PowerProduct, monomial_cap
from ._symbolic_domain import dimension_map, ordered_constraints, ordered_volume
from .bounds import PhaseBound, UnsupportedProof, phase_bound
from .covers import Cover, MonomialWorkCap, optimal_cover, tensor_weights
from .model import Access
from .ordered import OrderedProgram, compile_versions
from .ordered_projections import OrderedProjectionCertificate, analyze_ordered_projections
from .version_projections import ProjectionCandidate, _closure, _disjoint


@dataclass(frozen=True)
class VertexProjectionCertificate:
    """A counted statement, exact cover and actual-lineage charge premise."""

    program: OrderedProgram
    statement: str
    dimensions: tuple[tuple[str,str],...]
    roles: tuple[Access,...]
    cover: Cover
    artificial: int
    lineage_marks: tuple[str,...]
    candidates: tuple[ProjectionCandidate,...]

    @property
    def contract(self) -> str:
        return "fixed CDAG vertices"

    def finite_bounds(self, capacity: int, *, budget: int | None = None,
                      exact_compulsory: bool = False) -> tuple[PhaseBound,...]:
        """Recheck the cover and structural premises before specializing."""
        if self!=_derive(self.program,self.statement,dict(self.dimensions),None,self.cover):
            raise ValueError("vertex projection certificate disagrees with declaration")
        if type(capacity) is not int or capacity<1 or type(exact_compulsory) is not bool:
            raise ValueError("require positive integral capacity and Boolean floor option")
        values = {symbol:self.program.extents[a] for a,symbol in self.dimensions}
        floor = compile_versions(self.program).compulsory if exact_compulsory else self.program.compulsory_floor()
        return tuple(phase_bound(capacity,int(c.work.evaluate(values)),
                                 (MonomialWorkCap(c.cap.radicand,c.cap.root,c.cap.powers[0][1]),),
                                 artificial=self.artificial,floor=floor,budget=budget,
                                 cover=self.cover,lineage_marks=self.lineage_marks)
                     for c in self.candidates)

    def finite_bound(self, capacity: int, **kwargs) -> PhaseBound:
        return max(self.finite_bounds(capacity,**kwargs),key=lambda b:(b.value,b.term))


def analyze_vertex_projections(program: OrderedProgram, statement: str, *,
                               dimensions=None, solver=None) -> VertexProjectionCertificate:
    """Derive a coordinate-cover proof with arbitrary fixed-vertex recomputation.

    All factors must be initial-backed with prior-consuming writers. The
    accumulator may also be initial-backed or a fresh sole-writer final.
    For initially backed storage count each required vertex once, e.g. its
    first occurrence. For a fresh final select its actual final-store chain.
    This does not certify the tighter final-factor split used in strict LU.
    """
    return _derive(program,statement,dimensions,solver,None)


def _derive(program, statement, dimensions, solver, cover):
    if not isinstance(program,OrderedProgram):
        raise TypeError("expected an OrderedProgram")
    s = program.statement(statement)
    factors = tuple(a for a in s.operands if a!=s.output)
    roles = (*factors,s.output)
    axes = tuple(program.axes[statement])
    if not s.accumulates or not factors or any(a.has_offsets for a in roles) or not axes:
        raise UnsupportedProof("require an accumulating unshifted coordinate product")
    initial = set(program.inputs)-{w.output.name for w in program.statements.values() if not w.accumulates}
    if not {a.name for a in factors}<=initial:
        raise UnsupportedProof("factor storage is not initial-backed with prior-consuming writers")
    fresh = s.output.name not in initial
    if fresh and (s.output.name in program.inputs or s.output.name not in program.outputs or
                  sum(w.output.name==s.output.name for w in program.statements.values())!=1):
        raise UnsupportedProof("non-initial accumulator must be fresh, sole-writer and final")
    mapping = dimension_map(program,dimensions)
    dims = dict(mapping)
    edges = ordered_constraints(program,statement)
    work = None if edges is None else ordered_volume(axes,dims,edges)
    if work is None:
        raise UnsupportedProof("symbolic counted domain is not derived")
    values = {symbol:program.extents[a] for a,symbol in mapping}
    if work.evaluate(values)!=program.work_of(statement):
        raise ValueError("symbolic work disagrees with the declared domain")
    incidence = tuple(tuple(int(a in access.axes) for a in axes) for access in roles)
    powers = (Fraction(1),)*len(axes)
    if cover is None:
        cover = optimal_cover(incidence,solver=solver)
    else:
        cover = Cover.certify(incidence,powers,cover.weights,cover.lengths,cover.proposer)
    if cover is None:
        raise UnsupportedProof("no coordinate cover")
    cap = monomial_cap((w for _,w in tensor_weights(roles,cover.weights)),"X")
    candidates = [ProjectionCandidate("address union",work,cap)]
    # Three pair projections: disjoint factors can split their shared
    # address union, but neither may be separated from the accumulator.
    if (len(axes)==3 and len(factors)==2 and all(len(a.axes)==2 for a in roles)
            and {frozenset(a.axes) for a in roles}=={frozenset(p) for p in combinations(axes,2)}
            and cover.weights==(Fraction(1,2),)*3):
        a,b = factors
        relations = _closure(axes,edges)
        if a.name==b.name and _disjoint(a,b,relations):
            candidates.append(ProjectionCandidate("disjoint factor images",work,
                              PowerProduct(cap.radicand*Fraction(1,2)**cap.root,cap.root,cap.powers)))
        i,j = s.output.axes
        if a.name==b.name and a.axes.translate(str.maketrans({i:j,j:i}))==b.axes:
            edge = (i,j,1) if (i,j) in relations else (j,i,1) if (j,i) in relations else None
            strict = None if edge is None else ordered_volume(axes,dims,(*edges,edge))
            if strict is not None:
                candidates.append(ProjectionCandidate("strict symmetric half",strict,
                                  PowerProduct(cap.radicand/2,cap.root,cap.powers)))
    return VertexProjectionCertificate(program,statement,mapping,roles,cover,
                prod(program.shapes[s.output.name]) if fresh else 0,
                (s.output.name,) if fresh else (),tuple(candidates))


@dataclass(frozen=True)
class VertexTerminalCertificate:
    """Use first-occurrence terminal marks to separate previously merged roles.

    Retain the symbolic role geometry and finality checks, not the
    strict execution scope, of the underlying ordered certificate.
    Every counted address is initially backed with a prior-consuming
    writer chain. Count each required logical update at its first
    execution. If a counted destination is also a terminal factor in
    a phase, the first terminal execution must lie in that phase:
    it depends on the counted update, and it precedes the actual
    terminal-factor read. Mark it once in the entire trace.

    >>> from deinsum import ordered_lu
    >>> proof = analyze_vertex_terminal_roles(ordered_lu(8), "update")
    >>> str(proof.candidates[0].term.leading), proof.artificial
    ('(2/3*N^3)*S^(-1/2)', 64)
    """
    geometry: OrderedProjectionCertificate

    @property
    def program(self):
        """Return the original ordered declaration."""
        return self.geometry.program

    @property
    def statement(self):
        """Return the counted statement ID."""
        return self.geometry.statement

    @property
    def dimensions(self):
        """Return the geometry's symbolic dimension map."""
        return self.geometry.dimensions

    @property
    def candidates(self):
        """Return caps with independently proven vertex scope."""
        return self.geometry.candidates

    @property
    def artificial(self):
        """Bound first-terminal marks by destination storage size."""
        return self.geometry.artificial

    @property
    def contract(self):
        """Name the required fixed-CDAG execution contract."""
        return "fixed CDAG vertices"

    def finite_bounds(self, capacity: int, *, budget: int | None = None,
                      exact_compulsory: bool = False) -> tuple[PhaseBound,...]:
        """Recheck finality geometry and count first-terminal marked phases."""
        if self != analyze_vertex_terminal_roles(self.program,self.statement,
                                                 dimensions=dict(self.dimensions)):
            raise ValueError("vertex terminal certificate disagrees with declaration")
        if type(capacity) is not int or capacity<1 or type(exact_compulsory) is not bool:
            raise ValueError("require positive integral capacity and Boolean floor option")
        values = {symbol:self.program.extents[a] for a,symbol in self.dimensions}
        floor = compile_versions(self.program).compulsory if exact_compulsory else self.program.compulsory_floor()
        return tuple(phase_bound(capacity,int(c.work.evaluate(values)),
                                 (MonomialWorkCap(c.cap.radicand,c.cap.root,c.cap.powers[0][1]),),
                                 artificial=self.artificial,floor=floor,budget=budget,
                                 terminal_marks=(self.geometry.roles[-1].name,) if self.artificial else ())
                     for c in self.candidates)

    def finite_bound(self, capacity: int, **kwargs) -> PhaseBound:
        """Return the strongest checked terminal-role finite bound."""
        return max(self.finite_bounds(capacity,**kwargs),key=lambda b:(b.value,b.term))


def analyze_vertex_terminal_roles(program: OrderedProgram, statement: str, *,
                                  dimensions=None) -> VertexTerminalCertificate:
    """Derive terminal role geometry valid under arbitrary fixed-vertex repeats.

    The first execution of each terminal writer can be marked once even
    when later terminal copies are recreated: logical same-address
    predecessors must have executed before the terminal, and every
    counted point is its first occurrence. All factors must be
    terminal versions under the checked original declaration.
    """
    return VertexTerminalCertificate(
        analyze_ordered_projections(program,statement,dimensions=dimensions))
