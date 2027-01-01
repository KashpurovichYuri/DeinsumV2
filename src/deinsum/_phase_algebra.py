"""Exact phase-cap algebra shared by declaration-independent proof rules.

This layer knows neither schedules nor particular statements. A proof
supplies its cap; the exact continuous optimization does not certify
that the cap itself holds or that its optimizer is an attainable tile.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import lcm, prod
from typing import Mapping

from ._symbolic_domain import Polynomial
from .covers import rational_power


@dataclass(frozen=True)
class PowerProduct:
    """Represent a positive monomial as root of a rational times rational powers.

    >>> f = PowerProduct(Fraction(1, 4), 2, (("S", Fraction(1, 2)),))
    >>> f.enclosure({"S": 16})
    (Fraction(2, 1), Fraction(2, 1))
    """

    radicand: Fraction
    root: int
    powers: tuple[tuple[str, Fraction], ...]

    def __post_init__(self):
        """Refuse nonpositive or inexact coefficients, or malformed powers."""
        if not isinstance(self.radicand, (int, Fraction)) or isinstance(self.radicand, bool) or self.radicand <= 0:
            raise ValueError("the radicand is a positive rational")
        if type(self.root) is not int or self.root < 1:
            raise ValueError("the root is a positive integer")
        if len({symbol for symbol, _ in self.powers}) != len(self.powers) or any(
            not isinstance(power, (int, Fraction)) or isinstance(power, bool) for _, power in self.powers
        ) or any(not isinstance(symbol, str) or not symbol.isidentifier() for symbol, _ in self.powers):
            raise ValueError("powers must be distinct symbols with exact rational exponents")
        object.__setattr__(self, "radicand", Fraction(self.radicand))
        object.__setattr__(self, "powers", tuple((symbol, Fraction(power)) for symbol, power in self.powers))

    def raised(self, values: Mapping[str, int | Fraction]) -> tuple[Fraction, int]:
        """Return an exact rational and degree whose root equals the specialized monomial."""
        degree = lcm(self.root, *(Fraction(power).denominator for _, power in self.powers))
        result = Fraction(self.radicand) ** (degree // self.root)
        for symbol, power in self.powers:
            value = values[symbol]
            if not isinstance(value, (int, Fraction)) or isinstance(value, bool) or value <= 0:
                raise ValueError("specialization requires positive rational values")
            result *= Fraction(value) ** int(power * degree)
        return result, degree

    def enclosure(self, values):
        """Enclose the specialized expression by rationals certified through integer powers."""
        rational, degree = self.raised(values)
        exact = PowerProduct(rational, degree, ()).rational_coefficient
        return (exact, exact) if exact is not None else rational_power(rational, Fraction(1, degree))

    def inverse(self):
        """Invert the monomial exactly."""
        return PowerProduct(1 / Fraction(self.radicand), self.root, tuple((s, -p) for s, p in self.powers))

    def equivalent(self, other: "PowerProduct") -> bool:
        """Compare monomials algebraically, without sampling any of their symbols."""
        powers = {s: p for s, p in self.powers if p}
        other_powers = {s: p for s, p in other.powers if p}
        return (powers == other_powers and
                Fraction(self.radicand) ** other.root == Fraction(other.radicand) ** self.root)

    @property
    def rational_coefficient(self) -> Fraction | None:
        """Return the exact coefficient when its numerator and denominator are perfect powers."""
        def root(value):
            """Find an exact integer root, or None."""
            low, high = 0, 1 << ((value.bit_length() + self.root - 1) // self.root)
            while low + 1 < high:
                middle = (low + high) // 2
                if middle ** self.root <= value:
                    low = middle
                else:
                    high = middle
            return low if low ** self.root == value else None

        numerator = root(Fraction(self.radicand).numerator)
        denominator = root(Fraction(self.radicand).denominator)
        return None if numerator is None or denominator is None else Fraction(numerator, denominator)

    def __str__(self):
        """Spell the exact root and powers."""
        rational = self.rational_coefficient
        coeff = str(rational) if rational is not None else f"({self.radicand})^(1/{self.root})"
        return "*".join(([coeff] if self.radicand != 1 else []) +
                        [s if p == 1 else f"{s}^({p})" for s, p in self.powers if p]) or "1"


@dataclass(frozen=True)
class SymbolicTerm:
    """Represent an exact domain polynomial times the inverse continuous intensity.

    This expression is not a finite traffic bound. Its highest-degree part
    is selected only when all problem dimensions scale together.
    """
    work: Polynomial
    inverse_intensity: PowerProduct

    @property
    def leading(self):
        """Return the highest-degree work term under common dimension scaling."""
        return SymbolicTerm(self.work.leading, self.inverse_intensity)

    def enclosure(self, values):
        """Specialize the work and coefficient without floating-point arithmetic."""
        work = self.work.evaluate({s: v for s, v in values.items() if s != "S"})
        low, high = self.inverse_intensity.enclosure(values)
        return min(work * low, work * high), max(work * low, work * high)

    def equivalent(self, other: "SymbolicTerm") -> bool:
        """Compare factored polynomials algebraically, including their radical coefficients."""
        p, q = dict(self.work.terms), dict(other.work.terms)
        if p.keys() != q.keys():
            return False
        if not p:
            return True
        first = next(iter(p))
        ratio = p[first] / q[first]
        if ratio <= 0 or any(p[powers] != ratio * q[powers] for powers in p):
            return False
        inverse = self.inverse_intensity
        scaled = PowerProduct(inverse.radicand * ratio ** inverse.root, inverse.root, inverse.powers)
        return scaled.equivalent(other.inverse_intensity)

    def __str__(self):
        """Spell the factored expression."""
        inverse = self.inverse_intensity
        coefficient = inverse.rational_coefficient
        if coefficient is not None:
            work = self.work * Polynomial.monomial(coefficient=coefficient)
            powers = PowerProduct(Fraction(1), 1, inverse.powers)
            return f"({work})*{powers}"
        return f"({self.work})*{inverse}"


def monomial_cap(weights, symbol):
    """Derive C X^alpha using weighted AM–GM, keeping C to an exact integer power."""
    weights = tuple(weights)
    if any(not isinstance(w,(int,Fraction)) or isinstance(w,bool) or w < 0 for w in weights):
        raise ValueError("cover weights must be nonnegative rationals")
    alpha = sum(weights, Fraction(0))
    if alpha == 0:
        raise ValueError("a budget cap requires a positive total weight")
    degree = lcm(*(w.denominator for w in weights))
    radicand = prod((w / alpha) ** int(w * degree) for w in weights if w)
    return PowerProduct(radicand, degree, ((symbol, alpha),))


def continuous_intensity(cap: PowerProduct):
    """Minimize C X^alpha/(X-S) exactly on X>S>0 for alpha>=1.

    The coefficient root need not clear the exponent denominator.
    A linear cap has only an infimum as X grows without bound.

    >>> cap = PowerProduct(1, 1, (("X", Fraction(3, 2)),))
    >>> factor, rho = continuous_intensity(cap)
    >>> factor, rho.radicand, rho.root
    (Fraction(3, 1), Fraction(27, 4), 2)
    """
    if len(cap.powers) != 1 or cap.powers[0][0] != "X" or cap.powers[0][1] < 1:
        raise ValueError("continuous intensity requires a monomial X cap with exponent >= 1")
    alpha = cap.powers[0][1]
    if alpha == 1:
        return None, PowerProduct(cap.radicand, cap.root, ())
    # The derivative has the sign of (alpha-1) X - alpha S.
    factor = alpha / (alpha - 1)
    degree = lcm(cap.root, alpha.denominator)
    power = (cap.radicand ** (degree // cap.root) *
             factor ** int(alpha * degree) * (alpha - 1) ** degree)
    return factor, PowerProduct(power, degree, (("S", alpha - 1),))
