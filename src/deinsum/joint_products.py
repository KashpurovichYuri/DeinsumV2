"""Joint phase bounds for two or three linked coordinate matrix products."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from ._symbolic_domain import Polynomial
from .bounds import PhaseBound, Scope, phase_bound
from .covers import MonomialWorkCap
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
    """Recognize a path of two or three matrix-product projection triples.

    Every statement has three distinct storage faces, each an unshifted
    pair of its three axes, with fresh output and one ordered reduction.
    The projection triples form a path: adjacent triples share exactly
    one intermediate tensor, other faces are disjoint. No loop extents,
    tensor names, or predefined kernel identifiers determine the cap.
    """
    faces = []
    if len(program.statements) not in (2, 3):
        raise ValueError("joint proof requires two or three product statements")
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
            raise ValueError(f"{name}: not a fresh coordinate matrix product")
        faces.append(tuple(a.name for a in accesses))
    multiplicities = Counter(n for triple in faces for n in triple)
    shared = tuple(n for n in multiplicities if multiplicities[n] == 2)
    overlaps = [len(set(a) & set(b)) for a, b in combinations(faces, 2)]
    if (max(multiplicities.values()) > 2 or sorted(overlaps) != (
            [1] if len(faces) == 2 else [0, 1, 1])
            or set(shared) != set(program.intermediates)):
        raise ValueError("projection triples must form a path sharing only intermediates")
    symbolic = analyze_symbolic(program, dimensions=dimensions)
    work = sum((v.work for v in symbolic.volumes), Polynomial.monomial(coefficient=0))
    return JointProductCertificate(program, symbolic.dimensions, tuple(faces), shared, work)
