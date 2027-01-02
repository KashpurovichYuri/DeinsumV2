"""Joint phase bounds for forests of bundled coordinate product projections."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import lcm, prod

from ._symbolic_domain import Polynomial, dimension_map
from .bounds import EVERY_TRACE, PhaseBound, Scope, UnsupportedProof, phase_bound
from .covers import FaceSumWorkCap, MonomialWorkCap
from .graphs import StatementGroup, statement_group
from .model import Program
from ._phase_algebra import PowerProduct, SymbolicTerm, continuous_intensity


@dataclass(frozen=True)
class JointProductCertificate:
    """One shared-budget cap, under the marked compute-once contract.

    >>> from deinsum import two_mm
    >>> proof = analyze_joint_products(two_mm(8, 8, 8, 8), dimensions=dict.fromkeys("ijkl", "N"))
    >>> str(proof.term), proof.scope.made_once
    ('(4*N^3)*S^(-1/2)', ('X',))
    """
    group: StatementGroup
    dimensions: tuple[tuple[str, str], ...]
    faces: tuple[tuple[str, ...], ...]
    shared: tuple[str, ...]
    work: Polynomial
    bundles: tuple[tuple[str,str,str,str], ...]

    @property
    def program(self) -> Program:
        """Return the original declaration, not a fabricated subprogram."""
        return self.group.program

    @property
    def cap(self) -> PowerProduct:
        """The common Loomis–Whitney and AM–GM envelope for the entire group."""
        return PowerProduct(Fraction(1, 27), 2, (("X", Fraction(3, 2)),))

    @property
    def budget_factor(self) -> Fraction:
        """Continuous X/S."""
        return continuous_intensity(self.cap)[0]

    @property
    def intensity(self) -> PowerProduct:
        """Continuous joint updates per word."""
        return continuous_intensity(self.cap)[1]

    @property
    def term(self) -> SymbolicTerm:
        """The unsaturated asymptotic term, before mark and final-phase corrections."""
        return SymbolicTerm(self.work, self.intensity.inverse())

    @property
    def scope(self) -> Scope:
        """The shared intermediates cannot be recomputed."""
        return Scope(made_once=self.group.intermediates)

    def finite_bound(self, capacity: int, *, budget: int | None = None) -> PhaseBound:
        """Count all group updates under one phase budget and subtract creation marks."""
        if self != analyze_joint_products(self.program, dimensions=dict(self.dimensions),
                                          statements=self.group.statements):
            raise ValueError("joint certificate disagrees with its declaration")
        if type(capacity) is not int or capacity < 3:
            raise ValueError("capacity must accommodate three distinct words")
        cap = self.cap
        return phase_bound(capacity, self.group.work,
                           (MonomialWorkCap(cap.radicand, cap.root, cap.powers[0][1]),),
                           artificial=sum(self.program.tensors[n].size for n in self.scope.made_once),
                           floor=self.program.compulsory, budget=budget, scope=self.scope)


def _product_bundles(program: Program, name: str) -> tuple[str,str,str,str]:
    """Identify the four coordinate bundles of a half-covered product.

    Every axis must occur in at least two distinct roles. The reduction
    bundle is shared by both factors; free bundles are shared by one
    factor and the destination, or by all three (batch axes). Empty
    bundles, including a reduction-free product, are allowed. Grouping
    independent coordinates is a bijection, not altered access order.
    """
    st = program.statement(name)
    accesses = st.accesses
    if (st.bounds or len(st.operands)!=2 or len(accesses)!=3
            or len({a.name for a in accesses})!=3
            or any(a.has_offsets or len(set(a.axes))!=len(a.axes) for a in accesses)
            or program.same_statement_reads(name)):
        raise UnsupportedProof(f"{name}: not a fresh half-covered coordinate product")
    roles = tuple(set(a.axes) for a in accesses)
    bundles = tuple("".join(a for a in program.axes[name]
                            if a in roles[i] and a in roles[j] and a not in roles[k])
                    for i,j,k in ((0,2,1),(1,2,0),(0,1,2)))
    bundles += ("".join(a for a in program.axes[name] if all(a in r for r in roles)),)
    if (set("".join(bundles))!=set(program.axes[name])
            or set(bundles[2])!=set(st.reduction)):
        raise UnsupportedProof(f"{name}: not a fresh half-covered coordinate product")
    return bundles


def _product_faces(group: StatementGroup) -> tuple[tuple[str, ...], ...]:
    """Check coordinate products and the full origin of their storage faces."""
    program = group.program
    if any(n in program.statements and program.updates_in_place(n) for n in group.touched):
        raise UnsupportedProof("joint product proof does not account for in-place storage roles")
    faces = []
    for name in group.statements:
        _product_bundles(program,name)
        faces.append(tuple(a.name for a in program.statement(name).accesses))
    # Adding a fresh statement node and its three edges to three tensor
    # components creates a cycle exactly when two components coincide.
    components = {}

    def representative(n):
        """Find the current incidence-tree component of a tensor."""
        components.setdefault(n, n)
        while components[n] != n:
            n = components[n]
        return n

    for triple in faces:
        roots = tuple(representative(n) for n in triple)
        if len(set(roots)) != 3:
            raise UnsupportedProof("projection incidence graph must be a forest (no cycles)")
        for root in roots[1:]:
            components[root] = roots[0]
    return tuple(faces)


def analyze_joint_products(program: Program, *, dimensions=None, statements=None) -> JointProductCertificate:
    """Recognize a forest of fresh coordinate products within the original SDG.

    The selected statement/storage incidence graph must be acyclic.
    All its touched original intermediates, including imports, must
    be made once. Outside consumers do not turn exports into final
    stores; the compulsory floor still belongs to the entire program.
    """
    group = statement_group(program, statements)
    faces = _product_faces(group)
    multiplicities = Counter(n for triple in faces for n in triple)
    shared = tuple(n for n in multiplicities if multiplicities[n] > 1)
    mapping = dimension_map(program, dimensions)
    symbols = dict(mapping)
    work = sum((Polynomial.monomial(symbols[a] for a in program.axes[n]) for n in group.statements),
               Polynomial(()))
    if work.evaluate({symbol: program.extents[axis] for axis,symbol in mapping}) != group.work:
        raise ValueError("symbolic group work disagrees with the declaration")
    return JointProductCertificate(group, mapping, faces, shared, work,
                                   tuple(_product_bundles(program,n) for n in group.statements))


@dataclass(frozen=True)
class SupplyCap:
    """Bound consumer updates with exactly these locally created factors.

    The empty class also counts one selected lineage of every producer
    address under the shared-budget joint cap. Other classes count only
    their consumer updates.
    """
    local: tuple[str, ...]
    cap: PowerProduct

    def specialize(self, values) -> MonomialWorkCap:
        """Bind problem dimensions, retaining the exact budget exponent."""
        powers = dict(self.cap.powers)
        exponent = powers.pop("X")
        coefficient = PowerProduct(self.cap.radicand, self.cap.root, tuple(powers.items()))
        rational, degree = coefficient.raised(values)
        root = lcm(degree, exponent.denominator)
        return MonomialWorkCap(rational ** (root // degree), root, exponent)


@dataclass(frozen=True)
class JointSupplyCertificate:
    """Count a shallow product graph under all native recomputation rules.

    Only a selected causal lineage of each producer address is marked
    once. Other locally recreated factors are charged by the complete
    immutable input rows/columns required by their reductions.

    >>> from deinsum import two_mm
    >>> p = two_mm(8, 8, 8, 8)
    >>> cert = analyze_joint_supply(p, dimensions=dict.fromkeys("ijkl", "N"))
    >>> str(cert.bulk_term), cert.classes[1].cap.powers
    ('(4*N^3)*S^(-1/2)', (('X', Fraction(2, 1)), ('N', Fraction(-1, 1))))
    >>> bound = cert.finite_bound(8, budget=24)
    >>> bound.scope.covers(frozenset({"X"})), bound.lineage_marks
    (True, ('X',))
    """
    base: JointProductCertificate
    consumer: str
    classes: tuple[SupplyCap, ...]

    @property
    def scope(self) -> Scope:
        """Accept every native trace, including intermediate restarts."""
        return EVERY_TRACE

    @property
    def bulk_term(self) -> SymbolicTerm | None:
        """Return the leading term when every producer depth dominates sqrt(S).

        At the base trial budget X=3S the local supply corrections are
        lower order in this regime. Also require work / S**(3/2) to
        grow so the last-phase correction is lower order. For an
        actual finite shape use finite_bound, not this term.
        """
        if any(not self.base.program.statement(n).reduction for n in self.base.program.intermediates):
            return None  # A depth-one producer cannot enter the long-reduction regime.
        return self.base.term

    @property
    def values(self):
        """Bind the symbolic dimensions to the program's concrete extents."""
        return {symbol: self.base.program.extents[axis] for axis, symbol in self.base.dimensions}

    def finite_bound(self, capacity: int, *, budget: int | None = None) -> PhaseBound:
        """Count prescribed work, not repeated executions, at a common integer budget."""
        p = self.base.program
        if self != analyze_joint_supply(p, dimensions=dict(self.base.dimensions)):
            raise ValueError("joint supply certificate disagrees with its declaration")
        if type(capacity) is not int or capacity < 3:
            raise ValueError("capacity must accommodate three distinct words")
        marks = tuple(p.intermediates)
        return phase_bound(capacity, p.work, tuple(c.specialize(self.values) for c in self.classes),
                           artificial=sum(p.tensors[n].size for n in marks), floor=p.compulsory,
                           budget=budget, scope=self.scope, lineage_marks=marks)


def analyze_joint_supply(program: Program, *, dimensions=None) -> JointSupplyCertificate:
    """Certify mixed loaded and fully local factors in a shallow half-covered graph.

    Recognize the same projection path as analyze_joint_products, with
    one final consumer, one or two producers, and each producer
    reading only immutable inputs. Refuse a longer dependency chain,
    where a producer could itself consume an uncharged local factor.
    """
    base = analyze_joint_products(program, dimensions=dimensions)
    if (len(program.statements) not in (2, 3)
            or set(base.shared) != set(program.intermediates)):
        raise UnsupportedProof("shallow supply requires two or three products sharing only intermediates")
    if len(program.outputs) != 1:
        raise UnsupportedProof("joint supply requires a single final consumer")
    consumer, = program.outputs
    producers = tuple(program.intermediates)
    if (not producers or set(producers) != {a.name for a in program.statement(consumer).operands
                                             if a.name in producers}
            or any(a.name not in program.inputs for n in producers for a in program.statement(n).operands)):
        raise UnsupportedProof("joint supply requires immutable-input producers feeding the final consumer")
    symbols = dict(base.dimensions)
    classes = [SupplyCap((), base.cap)]
    for size in range(1,len(producers)+1):
        for local in combinations(producers,size):
            depths = Counter(symbols[a] for n in local for a in program.statement(n).reduction)
            # By LW, a local factor contributes sqrt(ab)/depth.
            # With one local factor there are four charged faces; with
            # two there are five. AM–GM maximizes their product.
            faces = 3 + size
            cap = PowerProduct(Fraction(1,faces**faces),2,
                               (("X", Fraction(faces,2)), *((s,Fraction(-n)) for s,n in depths.items())))
            classes.append(SupplyCap(local,cap))
    return JointSupplyCertificate(base, consumer, tuple(classes))


@dataclass(frozen=True)
class LocalAvailability:
    """Record the expansion of sqrt(|L|) into charged storage faces.

    Each u represents a distinct charged face square root within a
    term. Collect by degree in u after specializing reduction depths.
    The recurrence, with symbolic depth and factor dependencies,
    remains recorded in declaration order.
    """
    array: str
    factors: tuple[str, str]
    depth_symbols: tuple[str,...]
    expansion: Polynomial

    @property
    def depth_symbol(self) -> str:
        """Spell the product of the declared reduction dimension symbols."""
        return "*".join(self.depth_symbols) or "1"


@dataclass(frozen=True)
class RecursiveSupplyClass:
    """Cap counted updates of a statement with these actual local factors."""
    statement: str
    local: tuple[str, ...]
    cap: FaceSumWorkCap


@dataclass(frozen=True)
class RecursiveSupplyCertificate:
    """Certify joint supply with selected lineages on a matrix-product forest.

    >>> from deinsum import three_mm
    >>> p = three_mm(8, 8, 8, 8, 8)
    >>> proof = analyze_recursive_supply(p, dimensions=dict.fromkeys(p.extents, "N"))
    >>> str(proof.bulk_term), proof.finite_bound(8).lineage_marks
    ('(6*N^3)*S^(-1/2)', ('X', 'Y'))
    """
    base: JointProductCertificate
    availability: tuple[LocalAvailability, ...]
    classes: tuple[RecursiveSupplyClass, ...]
    support: StatementGroup
    expand_imports: bool

    @property
    def scope(self) -> Scope:
        """Require compute-once only for intermediate imports not expanded."""
        if self.expand_imports:
            return EVERY_TRACE
        group = self.base.group
        return Scope(made_once=tuple(n for n in group.intermediates if n in group.imports))

    @property
    def bulk_term(self) -> SymbolicTerm | None:
        """Return the leading bound for a fixed forest and long producer depths.

        Require all expanded intermediate reduction depths to dominate sqrt(S),
        W/S**(3/2) to grow and the marking correction to be o(W/sqrt(S)). The remaining terms at X=3S are then
        lower order. This is not a finite or attaining-schedule claim.
        """
        if any(not a.depth_symbols for a in self.availability):
            return None  # A reduction-free local producer has depth one for every size.
        return self.base.term

    @property
    def base_cap(self) -> MonomialWorkCap:
        """Expose the common no-local-factor cap, with integer flooring."""
        cap = self.base.cap
        return MonomialWorkCap(cap.radicand, cap.root, cap.powers[0][1])

    def finite_bound(self, capacity: int, *, budget: int | None = None) -> PhaseBound:
        """Recheck the declaration and optimize the common integer budget."""
        p = self.base.program
        if self != analyze_recursive_supply(p, dimensions=dict(self.base.dimensions),
                                            statements=self.base.group.statements, expand_imports=self.expand_imports):
            raise ValueError("recursive supply certificate disagrees with its declaration")
        if type(capacity) is not int or capacity < 3:
            raise ValueError("capacity must accommodate three distinct words")
        marks = self.base.group.produced_intermediates
        return phase_bound(capacity, self.base.group.work, (self.base_cap, *(c.cap for c in self.classes)),
                           artificial=sum(p.tensors[n].size for n in (*marks, *self.scope.made_once)),
                           floor=p.compulsory, budget=budget, scope=self.scope, lineage_marks=marks)


def analyze_recursive_supply(program: Program, *, dimensions=None, statements=None,
                             expand_imports: bool = True) -> RecursiveSupplyCertificate:
    """Derive recursive supply caps for arbitrary-depth half-covered coordinate product forests.

    Count only selected statements. By default expand upstream intermediate
    producers (even outside the group) into an incidence-forest support.
    Their local values can supply counted updates without counting their
    own work or marking their roots. With expand_imports=False, external
    intermediate roots instead charge once under a compute-once premise.
    Select one completed causal lineage per counted intermediate address. For
    a tensor product T with full reduction depth J, write E_T for an upper bound on sqrt(|L_T|),
    the number of fully local completed addresses. If a_A, a_B are
    the charged face cardinalities, full rows and columns give

        E_T = (sqrt(a_A)+E_A)*(sqrt(a_B)+E_B)/J.

    Inputs and protected final outputs have E=0. Expand E recursively
    in declaration order. A counted update's destination and nonlocal
    factors are charged; apply LW to each class. In an incidence forest
    every expanded monomial has distinct charged faces. Collect terms
    by number d of leaves and bound their product by (X/d)**(d/2).
    All no-local classes share the forest cap.
    """
    if type(expand_imports) is not bool:
        raise ValueError("expand_imports must be boolean")
    base = analyze_joint_products(program, dimensions=dimensions, statements=statements)
    group = base.group
    support = group.supply_support() if expand_imports else group
    if support != group:
        _product_faces(support)
    symbols = dict(base.dimensions)
    zero, u = Polynomial(()), Polynomial.monomial(("u",))
    expansions = {}
    availability, classes = [], []
    for name in support.statements:
        statement = program.statement(name)
        factors = tuple(a.name for a in statement.operands)
        if name in group.statements:
            produced = tuple(n for n in factors if n in expansions)
            for size in range(1, len(produced)+1):
                for local in combinations(produced, size):
                    polynomial = Polynomial.monomial(("u",)*(3-size))
                    for n in local:
                        polynomial *= expansions[n]
                    cap = FaceSumWorkCap(tuple((dict(powers)["u"], c) for powers,c in polynomial.terms))
                    classes.append(RecursiveSupplyClass(name, local, cap))
        if name in program.intermediates:
            axes = statement.reduction
            factor = Polynomial.monomial(coefficient=Fraction(1, prod(program.extents[a] for a in axes)))
            for n in factors:
                factor *= u + expansions.get(n, zero)
            expansions[name] = factor
            availability.append(LocalAvailability(name, factors, tuple(symbols[a] for a in axes), factor))
    return RecursiveSupplyCertificate(base, tuple(availability), tuple(classes), support, expand_imports)
