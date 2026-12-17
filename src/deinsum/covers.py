"""Cap the work of a tile exactly from a fractional cover of the domain axes (research note 4)."""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import lcm, prod

from .model import Access


def _largest_power_below(power: int, value: int) -> int:
    """Return the largest integer whose ``power``-th power is at most ``value``."""
    low, high = 0, 1
    while high**power <= value:
        high *= 2
    while low + 1 < high:
        middle = (low + high) // 2
        if middle**power <= value:
            low = middle
        else:
            high = middle
    return low


@dataclass(frozen=True)
class WorkCap:
    """Bound the work of a tile by ``C * X**alpha``, the cap of a fractional cover.

    A cover gives each projection of a tile's domain a rational weight such
    that every axis is covered with total weight at least one; ``alpha`` is
    the sum of the weights. For every tile whose projections sum to at most
    ``X``, its work is at most ``chi(X) = prod_m (w_m * X / alpha)**w_m``, and
    the same holds for any set of points in place of the tile. The floor of
    the cap at an integer budget is exact, in integer arithmetic.

    >>> fused = WorkCap.from_weights((Fraction(2, 3), Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)))
    >>> fused.exponent, fused.floor(20), fused.floor(19), fused.continuous_budget(8)
    (Fraction(5, 3), 16, 14, Fraction(20, 1))
    >>> WorkCap.from_weights((Fraction(1, 2),) * 3).floor(19)
    15
    """

    weights: tuple[Fraction, ...]

    @classmethod
    def from_weights(cls, weights: Iterable[Fraction | int | str]) -> "WorkCap":
        """Build a work cap from one exact rational weight per projection, not all zero."""
        exact = []
        for weight in weights:
            if isinstance(weight, (float, bool)):
                raise ValueError(f"cover weights are exact rationals, not {weight!r}")
            fraction = Fraction(weight)
            if fraction < 0:
                raise ValueError(f"cover weights are not negative, not {weight!r}")
            exact.append(fraction)
        if not exact:
            raise ValueError("a cover has at least one projection")
        if not any(exact):
            raise ValueError("a cover gives positive weight to some projection: weights all zero cover no axis")
        return cls(tuple(exact))

    @property
    def exponent(self) -> Fraction:
        """Return ``alpha``, the total weight of the cover."""
        return sum(self.weights, Fraction(0))

    def floor(self, budget: int) -> int:
        """Return the exact floor of the work cap at an integer budget."""
        if type(budget) is not int or budget < 0:
            raise ValueError("the budget is a nonnegative number of scalar words")
        common = lcm(*(weight.denominator for weight in self.weights))
        numerators = [int(weight * common) for weight in self.weights]
        total = sum(numerators)
        # chi(X)**common is X**total times the product of the numerators to their own power, over total**total.
        return _largest_power_below(common, budget**total * prod(m**m for m in numerators) // total**total)

    def continuous_budget(self, capacity: int) -> Fraction | None:
        """Return the budget at which ``chi(X) / (X - capacity)`` is least.

        The intensity of a cap with exponent one decreases towards its constant
        as the budget grows, so there is no such budget and ``None`` is returned.
        """
        if type(capacity) is not int or capacity < 0:
            raise ValueError("capacity must be a nonnegative number of scalar words")
        alpha = self.exponent
        return None if alpha <= 1 else alpha * capacity / (alpha - 1)


def uncovered_axes(domain: str, projections: Iterable[Access], weights: Iterable[Fraction]) -> str:
    """List the axes of a domain that weights on projections cover with total weight below one.

    A projection covers the axes named in its access. A cover leaves no axis
    uncovered; an axis covered exactly is one at which the cap can be tight.

    >>> from deinsum import Access
    >>> factors = (Access("t", "ijk"), Access("v", "jl"), Access("w", "kl"), Access("u", "il"))
    >>> uncovered_axes("ijkl", factors, (Fraction(2, 3), Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)))
    ''
    >>> uncovered_axes("ijkl", factors[:2], (Fraction(1, 2), Fraction(1, 2)))
    'ikl'
    """
    weights = tuple(weights)
    return "".join(axis for axis in domain
                   if sum(weight for weight, access in zip(weights, projections, strict=True) if axis in access.axes) < 1)
