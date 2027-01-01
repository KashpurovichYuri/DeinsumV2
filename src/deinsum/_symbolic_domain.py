"""Count rectangular and equal-extent ordered domains by exact polynomials."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import factorial, prod
from typing import Mapping


@dataclass(frozen=True)
class Polynomial:
    """Represent an exact polynomial in positive integral dimension symbols.

    A term is (powers, coefficient), with powers a sorted tuple of
    (symbol, nonnegative integer exponent). Terms of equal powers combine.

    >>> p = Polynomial.monomial(("N", "N"))
    >>> p.terms, p.evaluate({"N": 5})
    ((((('N', 2),), Fraction(1, 1)),), Fraction(25, 1))
    """

    terms: tuple[tuple[tuple[tuple[str, int], ...], Fraction], ...]

    def __post_init__(self):
        """Normalize to immutable collected terms; refuse inexact coefficients and invalid powers."""
        terms = {}
        for powers, coefficient in self.terms:
            powers = tuple(powers)
            if not isinstance(coefficient, (int, Fraction)) or isinstance(coefficient, bool):
                raise ValueError("polynomial coefficients are exact rationals")
            if any(not isinstance(s, str) or not s.isidentifier() or type(n) is not int or n < 0 for s, n in powers):
                raise ValueError("polynomial powers are nonnegative integers on dimension symbols")
            if len({s for s, _ in powers}) != len(powers):
                raise ValueError("a polynomial monomial names each symbol once")
            powers = tuple(sorted((s, n) for s, n in powers if n))
            terms[powers] = terms.get(powers, Fraction(0)) + Fraction(coefficient)
        object.__setattr__(self, "terms", tuple(sorted((p, c) for p, c in terms.items() if c)))

    @classmethod
    def monomial(cls, symbols=(), coefficient=1):
        """Form the product of the given dimension symbols."""
        symbols = tuple(symbols)
        if not isinstance(coefficient, (int, Fraction)) or isinstance(coefficient, bool):
            raise ValueError("polynomial coefficients are exact rationals")
        powers = tuple((s, symbols.count(s)) for s in sorted(set(symbols)))
        return cls(((powers, Fraction(coefficient)),)) if coefficient else cls(())

    def __add__(self, other):
        """Add and collect terms."""
        terms = dict(self.terms)
        for powers, coefficient in other.terms:
            terms[powers] = terms.get(powers, Fraction(0)) + coefficient
        return Polynomial(tuple(sorted((p, c) for p, c in terms.items() if c)))

    def __mul__(self, other):
        """Multiply and collect terms."""
        result = Polynomial(())
        for p, c in self.terms:
            for q, d in other.terms:
                symbols = tuple(s for powers in (p, q) for s, n in powers for _ in range(n))
                result += Polynomial.monomial(symbols, c * d)
        return result

    def evaluate(self, values: Mapping[str, int]) -> Fraction:
        """Evaluate at positive integer extents without rounding."""
        if any(type(value) is not int or value < 1 for value in values.values()):
            raise ValueError("dimension values must be positive integers")
        return sum((coefficient * prod(values[s] ** n for s, n in powers)
                    for powers, coefficient in self.terms), Fraction(0))

    @property
    def leading(self):
        """Keep the highest total degree terms, for common scaling of all dimensions."""
        degree = max((sum(n for _, n in p) for p, _ in self.terms), default=0)
        return Polynomial(tuple((p, c) for p, c in self.terms if sum(n for _, n in p) == degree))

    def __str__(self):
        """Spell the collected polynomial, highest degree first."""
        result = ""
        for powers, coefficient in sorted(self.terms, key=lambda item: (sum(n for _, n in item[0]), item[0]), reverse=True):
            factors = "*".join(s if n == 1 else f"{s}^{n}" for s, n in powers)
            magnitude = abs(coefficient)
            term = (str(magnitude) + ("*" if factors else "") if magnitude != 1 or not factors else "") + factors
            result += (" - " if coefficient < 0 else " + ") + term if result else ("-" if coefficient < 0 else "") + term
        return result or "0"


def dimension_map(program, aliases):
    """Unify declared aliases and equal extents required by unshifted storage dimensions."""
    declared = program.dimension_aliases
    names = dict(aliases or {})
    if names.keys() - program.extents.keys() or any(not isinstance(s, str) or not s.isidentifier() or s in ("S", "X")
                                                    for s in names.values()):
        raise ValueError("name declared axes with symbolic identifiers other than S and X")
    groups = {a: {a} for a in program.extents}

    def unite(a, b):
        """Join axes that must have the same symbolic extent."""
        if program.extents[a] != program.extents[b]:
            raise ValueError(f"axes {a} and {b} must have equal extents")
        group = groups[a] | groups[b]
        for axis in group:
            groups[axis] = group

    uses = {}
    shifted = {a.name for s in program.statements.values() for a in s.accesses if a.has_offsets}
    for statement in program.statements.values():
        for access in statement.accesses:
            if access.name in shifted:
                continue
            for position, axis in enumerate(access.axes):
                key = access.name, position
                unite(axis, uses.setdefault(key, axis))
    # A caller may rename or merge a declared dimension group, not split it.
    for source in (declared, names):
        by_name = {}
        for axis, name in source.items():
            unite(axis, by_name.setdefault(name, axis))

    def group_label(group):
        """Choose an explicit label first, otherwise the declaration's label."""
        labels = {names[a] for a in group if a in names} or {declared[a] for a in group if a in declared}
        if len(labels) > 1:
            raise ValueError(f"axes {sorted(group)} require one dimension symbol, not {sorted(labels)}")
        return next(iter(labels)) if labels else None

    # The same explicit and declared label also identifies a shared extent.
    by_name = {}
    for axis in program.extents:
        symbol = group_label(groups[axis])
        if symbol is not None:
            unite(axis, by_name.setdefault(symbol, axis))
    mapping = {}
    taken = {"S", "X", *names.values(), *declared.values()}
    for axis in program.extents:
        if axis in mapping:
            continue
        group = groups[axis]
        symbol = group_label(group)
        if symbol is None:
            symbol = min(group)
            while symbol in taken:
                symbol += "_"
            taken.add(symbol)
        mapping.update((a, symbol) for a in group)
    return tuple((a, mapping[a]) for a in program.extents)


def _choose(symbol, rank):
    """Expand the exact falling factorial binomial(symbol, rank)."""
    polynomial = Polynomial.monomial(coefficient=Fraction(1, factorial(rank)))
    for offset in range(rank):
        polynomial *= Polynomial.monomial((symbol,)) + Polynomial.monomial(coefficient=-offset)
    return polynomial


def _ordered_count(axes, edges, symbol):
    """Count allowed weak orders of the axes, choosing distinct values for each rank.

    An edge (a, b, strict) constrains a <= b, or a < b when strict.
    Each ordered partition with r nonempty levels uses choose(N,r) distinct
    values. The cases are mutually exclusive and exhaustive, including N<r.
    """
    if len(axes) > 6:
        return None
    positions = {axis: i for i, axis in enumerate(axes)}
    relations = [(positions[a], positions[b], strict) for a, b, strict in edges]
    result = Polynomial(())
    for ranks in range(1, len(axes) + 1):
        count = sum(1 for levels in product(range(ranks), repeat=len(axes))
                    if len(set(levels)) == ranks
                    and all(levels[a] + strict <= levels[b] for a, b, strict in relations))
        if count:
            result += _choose(symbol, ranks) * Polynomial.monomial(coefficient=count)
    return result


def ordered_constraints(program, name):
    """Extract axis comparisons from recognized box or ordered-domain rules.

    Return (a,b,strict) for a+strict<=b; refuse other affine rules.
    These implications do not require the two axes to have equal extents.
    """
    axes = program.axes[name]
    edges = []
    for axis, (lower, upper) in program.statement(name).bounds:
        if lower != 0:
            if not isinstance(lower, str):
                return None
            prior = lower.removesuffix("+1")
            if prior not in axes or len(prior) != 1 or not prior.islower() or prior == axis:
                return None
            edges.append((prior, axis, int(lower.endswith("+1"))))
        if not (isinstance(upper, str) and len(upper) == 1 and upper.isupper() and upper.lower() == axis):
            if not isinstance(upper, str):
                return None
            prior = upper.removesuffix("+1")
            if prior not in axes or len(prior) != 1 or not prior.islower() or prior == axis:
                return None
            edges.append((axis, prior, int(not upper.endswith("+1"))))
    return tuple(edges)


def domain_volume(program, name, dimensions):
    """Count a box or equal-extent pairwise ordered domain, or return None for a different rule.

    Clipping to the declared extents is redundant for the accepted
    comparisons. A differing extent, shifted boundary or other affine
    rule is refused rather than extrapolated from finite counts.
    """
    edges = ordered_constraints(program, name)
    if edges is None:
        return None
    return ordered_volume(program.axes[name], dimensions, edges)


def ordered_volume(axes, dimensions, edges):
    """Count a domain under supplied ordered-axis comparisons and extent equalities."""
    if any(dimensions[a] != dimensions[b] for a, b, _ in edges):
        return None
    remaining = set(axes)
    result = Polynomial.monomial()
    while remaining:
        component = {min(remaining)}
        while True:
            joined = component | {axis for a, b, _ in edges if a in component or b in component for axis in (a, b)}
            if joined == component:
                break
            component = joined
        remaining -= component
        count = _ordered_count(sorted(component), [(a, b, strict) for a, b, strict in edges if a in component],
                               dimensions[min(component)])
        if count is None:
            return None
        result *= count
    return result
