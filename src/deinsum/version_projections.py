"""Certify access disjointness and a version split for in-place accumulations.

Separate factor roles only when their projected coordinate comparisons
contradict. A same-storage factor must read the completed reduction
chain. Charge a finalization mark to pay for the change of role, then
subtract those artificial marks once over the whole trace.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from ._symbolic_domain import Polynomial, dimension_map, ordered_constraints, ordered_volume
from .bounds import PhaseBound, Scope, UnsupportedProof, phase_bound
from .covers import Cover, MonomialWorkCap, optimal_cover
from .model import Access, Program
from ._phase_algebra import PowerProduct, SymbolicTerm, continuous_intensity, monomial_cap


def _closure(nodes, edges):
    """Close weak/strict order implications, preserving a strict edge on any path."""
    relations = {(a,a): 0 for a in nodes}
    for a,b,strict in edges:
        relations[a,b] = max(strict, relations.get((a,b), -1))
    for k,i,j in product(nodes, repeat=3):
        if (i,k) in relations and (k,j) in relations:
            relations[i,j] = max(relations.get((i,j), -1), relations[i,k], relations[k,j])
    return relations


def _disjoint(left, right, relations):
    """Prove two factor images disjoint by a contradictory strict coordinate cycle."""
    if left.name != right.name:
        return True
    nodes = tuple(range(len(left.axes)))
    edges = []
    for access in (left, right):
        edges.extend((i,j,relations[a,b]) for i,a in enumerate(access.axes)
                     for j,b in enumerate(access.axes) if (a,b) in relations)
    combined = _closure(nodes, edges)
    return any(combined.get((n,n)) == 1 for n in nodes)


def _completed(program, name, reader, relations):
    """Prove every possible writer of a same-storage factor precedes its reader.

    Map producer free axes to the consumer's selected coordinates. A
    reduction axis can precede its consumer counterpart if a producer
    order constraint places it below a mapped free axis no greater than
    that counterpart. This is a sufficient lexicographic test, not an
    exact general affine dependence solver.
    """
    statement = program.statement(name)
    mapping = dict(zip(statement.output.axes, reader.axes))
    order = program.loop_order(name)
    for axis in order:
        if axis in mapping:
            a = mapping[axis]
            if a == axis:
                continue
            if relations.get((a,axis)) == 1:
                return True
            if (a,axis) in relations and (axis,a) in relations:
                continue
            return False
        for free, current in mapping.items():
            if (axis,free) in relations and (current,axis) in relations:
                if relations[axis,free] or relations[current,axis]:
                    return True
        return False
    return False


@dataclass(frozen=True)
class ProjectionCandidate:
    """Record a phase cap, its counted work and unsaturated continuous term."""
    kind: str
    work: Polynomial
    cap: PowerProduct

    @property
    def budget_factor(self) -> Fraction | None:
        """Return the stationary X/S, or None for a limiting linear branch."""
        return continuous_intensity(self.cap)[0]

    @property
    def intensity(self) -> PowerProduct:
        """Return the continuous intensity of this phase cap."""
        return continuous_intensity(self.cap)[1]

    @property
    def term(self) -> SymbolicTerm:
        """Return work divided by continuous intensity (not a finite bound)."""
        return SymbolicTerm(self.work, self.intensity.inverse())


@dataclass(frozen=True)
class ProjectionReport:
    """Record the recognized roles, their proof of separation and cap candidates.

    Groups contain role indices: two factors followed by the accumulator.
    A shared physical factor group charges the union of its addresses.
    Finalization marks permit the accumulator to have its own role even
    when its storage is later read as a completed factor.

    >>> from deinsum import lu
    >>> report = analyze_projections(lu(8))
    >>> report.groups, report.artificial, str(report.candidates[0].intensity)
    (((0,), (1,), (2,)), 49, '1/2*S^(1/2)')
    """
    program: Program
    roles: tuple[Access, ...]
    groups: tuple[tuple[int, ...], ...]
    final_reads: tuple[Access, ...]
    cover: Cover
    artificial: int
    dimensions: tuple[tuple[str, str], ...]
    candidates: tuple[ProjectionCandidate, ...]

    @property
    def values(self):
        """Bind dimension symbols to the declared shape."""
        return {symbol: self.program.extents[axis] for axis, symbol in self.dimensions}

    def finite_bounds(self, capacity: int, *, budget: int | None = None) -> tuple[PhaseBound, ...]:
        """Apply the existing finite phase optimizer to every certified candidate.

        The only artificial marks are final updates of written addresses;
        the strict rule protects the requested output from recomputation.
        Report the independent cap alternatives without adding their bounds.
        """
        # Recheck the structural premises and cap arithmetic before use.
        checked = _derive_projections(self.program, dimensions=dict(self.dimensions), cover=self.cover)
        if (self.roles, self.groups, self.final_reads, self.artificial, self.cover.weights, self.candidates) != (
            checked.roles, checked.groups, checked.final_reads, checked.artificial, checked.cover.weights, checked.candidates
        ):
            raise ValueError("projection certificate disagrees with its declaration")
        name, = self.program.statements
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if self.program.work and capacity < len(self.program.update_with_most_words(name)[1]):
            raise ValueError("capacity is too small for an update")
        scope = Scope(made_once=(name,)) if self.artificial else Scope()
        result = []
        for candidate in self.candidates:
            cap = candidate.cap
            phase = MonomialWorkCap(cap.radicand, cap.root, cap.powers[0][1])
            work = int(candidate.work.evaluate(self.values))
            result.append(phase_bound(capacity, work, (phase,), artificial=self.artificial,
                                      floor=self.program.compulsory, budget=budget, scope=scope))
        return tuple(result)

    def finite_bound(self, capacity: int, *, budget: int | None = None) -> PhaseBound:
        """Return the strongest individual certified finite count."""
        return max(self.finite_bounds(capacity, budget=budget), key=lambda b: (b.value,b.term))


def _symmetric_candidate(program, roles, groups, cover, dims, edges, relations):
    """Symmetrize the strict triangular half of two overlapping factors.

    Swap the output axes in every off-diagonal update. The augmented
    set has twice as many points and output pairs, with the same factor
    union on both sides. Apply the three half-weight inequality, then
    divide by two: the grouped cap gains a factor 1/sqrt(2).
    """
    a,b,c = roles
    if groups != ((0,1),(2,)) or cover.weights != (Fraction(1,2),)*3 or len(c.axes) != 2:
        return None
    i,j = c.axes
    name, = program.statements
    k = program.statement(name).reduction
    if len(k) != 1 or len(a.axes) != 2 or len(b.axes) != 2 or a.name != b.name:
        return None
    swap = str.maketrans({i:j,j:i})
    if a.axes.translate(swap) != b.axes or set(a.axes) not in ({i,k},{j,k}):
        return None
    # One fixed strict half gives a disjoint reflected output projection.
    if (i,j) in relations:
        edge = (i,j,1)
    elif (j,i) in relations:
        edge = (j,i,1)
    else:
        return None
    work = ordered_volume(program.axes[name], dims, (*edges,edge))
    if work is None:
        return None
    cap = monomial_cap((Fraction(1),Fraction(1,2)), "X")
    return ProjectionCandidate("strict symmetric half", work, PowerProduct(cap.radicand/2, cap.root, cap.powers))


def analyze_projections(program: Program, *, dimensions=None, solver=None) -> ProjectionReport:
    """Derive role and version certificates for a supported in-place accumulation.

    Require a single final in-place accumulating statement, two unshifted
    coordinate factor accesses, and a symbolically countable box or
    ordered domain. For every same-storage factor the final-version
    premise must follow from the domain and canonical loop order.
    """
    return _derive_projections(program, dimensions=dimensions, solver=solver)


def _derive_projections(program: Program, *, dimensions=None, solver=None, cover=None) -> ProjectionReport:
    """Check the role premises and derive caps for a proposed or existing cover."""
    if len(program.statements) != 1:
        raise UnsupportedProof("version projection scope requires one statement")
    name, = program.statements
    s = program.statement(name)
    factors = tuple(a for a in s.operands if a != s.output)
    roles = (*factors,s.output)
    if (not program.updates_in_place(name) or name not in program.outputs or
        not s.accumulates or len(factors) != 2 or any(a.has_offsets for a in roles)):
        raise UnsupportedProof("require one final in-place accumulation with two unshifted factors")
    axes = tuple(program.axes[name])
    edges = ordered_constraints(program, name)
    mapping = dimension_map(program, dimensions)
    dims = dict(mapping)
    if edges is None:
        raise UnsupportedProof("the ordered-domain constraints are not supported")
    work = ordered_volume(axes, dims, edges)
    if work is None:
        raise UnsupportedProof("symbolic volume is not certified")
    values = {symbol: program.extents[axis] for axis,symbol in mapping}
    if work.evaluate(values) != program.work:
        raise ValueError("symbolic volume disagrees with the declared domain")
    relations = _closure(axes,edges)
    same = tuple(a for a in factors if a.name == name)
    if not all(_completed(program,name,a,relations) for a in same):
        raise UnsupportedProof("cannot prove that every same-storage factor reads a completed version")
    groups = ((0,), (1,), (2,)) if _disjoint(*factors,relations) else ((0,1),(2,))
    incidence = tuple(tuple(int(axis in access.axes) for axis in axes) for access in roles)
    if cover is None:
        cover = optimal_cover(incidence, solver=solver)
    else:
        powers = (Fraction(1),)*len(axes)
        if cover.incidence != incidence or cover.powers != powers:
            raise ValueError("cover does not match the projection incidence")
        cover = Cover.certify(incidence,powers,cover.weights,cover.lengths,cover.proposer)
    if cover is None:
        raise UnsupportedProof("no certified fractional cover")
    weights = tuple(sum((cover.weights[i] for i in g),Fraction(0)) for g in groups)
    candidates = (ProjectionCandidate("ordinary roles", work, monomial_cap(weights,"X")),)
    sym = _symmetric_candidate(program,roles,groups,cover,dims,edges,relations)
    if sym is not None:
        candidates += (sym,)
    artificial = program.image_size(name,s.output).addresses if same else 0
    return ProjectionReport(program,roles,groups,same,cover,artificial,mapping,candidates)
