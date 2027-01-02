"""Joint phase bounds for forests of coordinate matrix product projections."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import lcm

from ._symbolic_domain import Polynomial
from .bounds import EVERY_TRACE, PhaseBound, Scope, UnsupportedProof, phase_bound
from .covers import FaceSumWorkCap, MonomialWorkCap
from .model import Program
from ._phase_algebra import PowerProduct, SymbolicTerm, continuous_intensity
from .symbolic import analyze_symbolic


@dataclass(frozen=True)
class JointProductCertificate:
    """One shared-budget cap, under the marked compute-once contract.

    >>> from deinsum import two_mm
    >>> proof = analyze_joint_products(two_mm(8, 8, 8, 8), dimensions=dict.fromkeys("ijkl", "N"))
    >>> str(proof.term), proof.scope.made_once
    ('(4*N^3)*S^(-1/2)', ('X',))
    """
    program: Program
    dimensions: tuple[tuple[str, str], ...]
    faces: tuple[tuple[str, ...], ...]
    shared: tuple[str, ...]
    work: Polynomial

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
        return Scope(made_once=tuple(self.program.intermediates))

    def finite_bound(self, capacity: int, *, budget: int | None = None) -> PhaseBound:
        """Count all group updates under one phase budget and subtract creation marks."""
        if self != analyze_joint_products(self.program, dimensions=dict(self.dimensions)):
            raise ValueError("joint certificate disagrees with its declaration")
        if type(capacity) is not int or capacity < 3:
            raise ValueError("capacity must accommodate three distinct words")
        cap = self.cap
        return phase_bound(capacity, self.program.work,
                           (MonomialWorkCap(cap.radicand, cap.root, cap.powers[0][1]),),
                           artificial=sum(self.program.tensors[n].size for n in self.scope.made_once),
                           floor=self.program.compulsory, budget=budget, scope=self.scope)


def analyze_joint_products(program: Program, *, dimensions=None) -> JointProductCertificate:
    """Recognize a forest of rectangular coordinate matrix products.

    Every statement has three distinct storage faces, each an unshifted
    pair of its three axes, with fresh output and one ordered reduction.
    Their bipartite statement/storage incidence graph is acyclic. A
    shared tensor can have multiple readers; external factors can also
    be shared. The cap is independent of names, extents and forest size.
    """
    faces = []
    if len(program.statements) < 2:
        raise UnsupportedProof("joint proof requires at least two product statements")
    for name, st in program.statements.items():
        axes = program.axes[name]
        accesses = st.accesses
        pairs = {frozenset(pair) for pair in combinations(axes, 2)}
        if (len(axes) != 3 or len(st.reduction) != 1 or st.bounds
                or len(st.operands) != 2 or len(accesses) != 3
                or len({a.name for a in accesses}) != 3
                or any(a.has_offsets or len(a.axes) != 2 for a in accesses)
                or {frozenset(a.axes) for a in accesses} != pairs
                or program.updates_in_place(name) or program.same_statement_reads(name)):
            raise UnsupportedProof(f"{name}: not a fresh coordinate matrix product")
        faces.append(tuple(a.name for a in accesses))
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
    multiplicities = Counter(n for triple in faces for n in triple)
    shared = tuple(n for n in multiplicities if multiplicities[n] > 1)
    symbolic = analyze_symbolic(program, dimensions=dimensions)
    work = sum((v.work for v in symbolic.volumes), Polynomial.monomial(coefficient=0))
    return JointProductCertificate(program, symbolic.dimensions, tuple(faces), shared, work)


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
    def bulk_term(self) -> SymbolicTerm:
        """Return the leading term when every producer depth dominates sqrt(S).

        At the base trial budget X=3S the local supply corrections are
        lower order in this regime. Also require work / S**(3/2) to
        grow so the last-phase correction is lower order. For an
        actual finite shape use finite_bound, not this term.
        """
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
    """Certify mixed loaded and fully local factors in a shallow matrix-product graph.

    Recognize the same projection path as analyze_joint_products, with
    one final consumer, one or two reducing producers, and each producer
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
            depths = Counter(symbols[program.statement(n).reduction] for n in local)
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
    depth_symbol: str
    expansion: Polynomial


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

    @property
    def scope(self) -> Scope:
        """Cover every native trace, including intermediate recomputation."""
        return EVERY_TRACE

    @property
    def bulk_term(self) -> SymbolicTerm:
        """Return the leading bound for a fixed forest and long producer depths.

        Require all intermediate reduction depths to dominate sqrt(S)
        and W/S**(3/2) to grow. The remaining terms at X=3S are then
        lower order. This is not a finite or attaining-schedule claim.
        """
        return self.base.term

    @property
    def base_cap(self) -> MonomialWorkCap:
        """Expose the common no-local-factor cap, with integer flooring."""
        cap = self.base.cap
        return MonomialWorkCap(cap.radicand, cap.root, cap.powers[0][1])

    def finite_bound(self, capacity: int, *, budget: int | None = None) -> PhaseBound:
        """Recheck the declaration and optimize the common integer budget."""
        p = self.base.program
        if self != analyze_recursive_supply(p, dimensions=dict(self.base.dimensions)):
            raise ValueError("recursive supply certificate disagrees with its declaration")
        if type(capacity) is not int or capacity < 3:
            raise ValueError("capacity must accommodate three distinct words")
        marks = tuple(p.intermediates)
        return phase_bound(capacity, p.work, (self.base_cap, *(c.cap for c in self.classes)),
                           artificial=sum(p.tensors[n].size for n in marks), floor=p.compulsory,
                           budget=budget, scope=self.scope, lineage_marks=marks)


def analyze_recursive_supply(program: Program, *, dimensions=None) -> RecursiveSupplyCertificate:
    """Derive recursive supply caps for arbitrary-depth coordinate product forests.

    Select one completed causal lineage per intermediate address. For
    T=AB with depth J, write E_T for an upper bound on sqrt(|L_T|),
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
    base = analyze_joint_products(program, dimensions=dimensions)
    symbols = dict(base.dimensions)
    zero, u = Polynomial(()), Polynomial.monomial(("u",))
    expansions = {}
    availability, classes = [], []
    for name, statement in program.statements.items():
        factors = tuple(a.name for a in statement.operands)
        produced = tuple(n for n in factors if n in expansions)
        for size in range(1, len(produced)+1):
            for local in combinations(produced, size):
                polynomial = Polynomial.monomial(("u",)*(3-size))
                for n in local:
                    polynomial *= expansions[n]
                cap = FaceSumWorkCap(tuple((dict(powers)["u"], c) for powers,c in polynomial.terms))
                classes.append(RecursiveSupplyClass(name, local, cap))
        if name in program.intermediates:
            axis = statement.reduction
            factor = Polynomial.monomial(coefficient=Fraction(1, program.extents[axis]))
            for n in factors:
                factor *= u + expansions.get(n, zero)
            expansions[name] = factor
            availability.append(LocalAvailability(name, factors, symbols[axis], factor))
    return RecursiveSupplyCertificate(base, tuple(availability), tuple(classes))
