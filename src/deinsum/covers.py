"""Cap the work of a tile exactly from a fractional cover of the domain axes (research notes 4 and 5).

A cover is proposed at the solver seam and admitted only by the exact check
here: nothing a proposer returns is used unchecked.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt, lcm, prod

from .model import Access
from .solvers import cover_proposer, solve_exact

# Bits of absolute precision in the dyadic enclosure of an irrational cap.
BITS = 64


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
        common, numerators, total = self._powers()
        # chi(X)**common is X**total times the product of the numerators to their own power, over total**total.
        return _largest_power_below(common, budget**total * prod(m**m for m in numerators) // total**total)

    def continuous_budget(self, capacity: int) -> Fraction | None:
        """Return the budget at which ``chi(X) / (X - capacity)`` is least.

        The intensity of a cap with exponent one decreases towards its constant
        as the budget grows, so ``None`` is returned. At zero capacity a
        superlinear cap approaches its infimum as the budget tends to zero
        from above, also without a positive minimizing budget.
        """
        if type(capacity) is not int or capacity < 0:
            raise ValueError("capacity must be a nonnegative number of scalar words")
        alpha = self.exponent
        return None if not capacity or alpha <= 1 else alpha * capacity / (alpha - 1)

    def _powers(self) -> tuple[int, list[int], int]:
        """Return the common denominator of the weights, their integer numerators and the numerators' total."""
        common = lcm(*(weight.denominator for weight in self.weights))
        numerators = [int(weight * common) for weight in self.weights]
        return common, numerators, sum(numerators)

    def enclosure(self, budget: Fraction | int) -> tuple[Fraction, Fraction]:
        """Enclose ``chi(X)`` at a rational budget between two dyadic rationals, certified by integer powers.

        With ``common`` the common denominator of the weights,
        ``chi(X)**common = X**total * prod(m**m) / total**total`` over the
        integer numerators ``m`` of the weights and their ``total``, a
        rational in ``X``; its root lies between the last and first dyadic
        rational of ``BITS`` binary places whose powers straddle it.

        >>> half = WorkCap.from_weights((Fraction(1, 2),) * 3)
        >>> low, high = half.enclosure(12)
        >>> low <= 8 <= high, high - low <= Fraction(1, 2**62)
        (True, True)
        >>> low, high = half.enclosure(Fraction(3, 2))
        >>> abs(float(low) - 0.35355339) < 1e-8, high - low <= Fraction(1, 2**62)
        (True, True)
        """
        if isinstance(budget, bool) or not isinstance(budget, (int, Fraction)):
            raise ValueError("the budget is an integer or a rational number of scalar words")
        if budget < 0:
            raise ValueError("the budget is a nonnegative number of scalar words")
        common, numerators, total = self._powers()
        rational = Fraction(budget) ** total * Fraction(prod(m**m for m in numerators), total**total)
        return rational_power(rational, Fraction(1, common))

    def intensity(self, capacity: int) -> tuple[Fraction, Fraction]:
        """Enclose the infimum of ``chi(X) / (X - capacity)`` over real budgets above ``capacity``.

        >>> low, high = WorkCap.from_weights((Fraction(1, 2),) * 3).intensity(8)
        >>> abs(float(low) - 1.41421356) < 1e-8, high - low < Fraction(1, 10**12)
        (True, True)
        >>> WorkCap.from_weights((1, 0, 0)).intensity(8)
        (Fraction(1, 1), Fraction(1, 1))
        """
        budget = self.continuous_budget(capacity)
        if budget is None:
            return self.enclosure(Fraction(1)) if self.exponent == 1 else (Fraction(0), Fraction(0))
        low, high = self.enclosure(budget)
        return low / (budget - capacity), high / (budget - capacity)



@dataclass(frozen=True)
class MonomialWorkCap:
    """Specialize an extent-weighted cap C X**alpha to exact rational powers.

    The coefficient is the root of a positive rational. Its exponent is
    at least one, so the existing finite phase optimizer applies.
    """
    radicand: Fraction
    root: int
    exponent: Fraction

    def __post_init__(self):
        """Check the exact positive coefficient and supported exponent."""
        if (not isinstance(self.radicand, (int, Fraction)) or isinstance(self.radicand, bool)
                or self.radicand <= 0 or type(self.root) is not int or self.root < 1
                or not isinstance(self.exponent, (int, Fraction)) or isinstance(self.exponent, bool)
                or self.exponent < 1 or (self.exponent * self.root) % 1):
            raise ValueError("a phase monomial needs a positive exact coefficient and exponent >= 1 with a common root")
        object.__setattr__(self, "radicand", Fraction(self.radicand))
        object.__setattr__(self, "exponent", Fraction(self.exponent))

    def _raised(self, budget):
        """Raise the cap to its common root at a nonnegative rational budget."""
        if not isinstance(budget, (int, Fraction)) or isinstance(budget, bool) or budget < 0:
            raise ValueError("the budget is a nonnegative rational")
        return self.radicand * Fraction(budget) ** int(self.exponent * self.root)

    def floor(self, budget: int) -> int:
        """Find the exact integer floor by comparing integer powers."""
        if type(budget) is not int:
            raise ValueError("the budget is a nonnegative integer")
        return _largest_power_below(self.root, int(self._raised(budget)))

    def enclosure(self, budget: int | Fraction) -> tuple[Fraction, Fraction]:
        """Enclose the specialized work cap by certified rationals."""
        return rational_power(self._raised(budget), Fraction(1, self.root))

@dataclass(frozen=True)
class HalfPowerWorkCap:
    """Cap one integer work class by a positive polynomial in sqrt(X).

    Each term is (degree in sqrt(X), rational coefficient), with degree
    at least two. Floor the sum, not the individual terms. At integer X
    the sum is a rational A + B sqrt(X), so no numeric solver is needed.

    >>> cap = HalfPowerWorkCap(((2, Fraction(1, 6)), (3, Fraction(1, 8))))
    >>> cap.floor(4)
    1
    """

    terms: tuple[tuple[int, Fraction], ...]

    def __post_init__(self):
        """Normalize exact nonnegative coefficients and require positive work."""
        collected = defaultdict(Fraction)
        for degree, coefficient in self.terms:
            if (type(degree) is not int or degree < 2 or
                    not isinstance(coefficient, (int, Fraction)) or isinstance(coefficient, bool)
                    or coefficient < 0):
                raise ValueError("half-power terms need degree >= 2 and nonnegative rational coefficient")
            collected[degree] += coefficient
        if not any(collected.values()):
            raise ValueError("a half-power cap requires positive work")
        object.__setattr__(self, "terms", tuple(sorted((d, c) for d, c in collected.items() if c)))

    @property
    def monomials(self) -> tuple[MonomialWorkCap, ...]:
        """Expose positive continuous terms for the optimizer's envelope."""
        return tuple(MonomialWorkCap(c*c, 2, Fraction(d, 2)) for d, c in self.terms)

    def floor(self, budget: int) -> int:
        """Floor A + B sqrt(X) exactly, including perfect-square budgets."""
        if type(budget) is not int or budget < 0:
            raise ValueError("the budget is a nonnegative integer")
        a = sum((c * budget**(d//2) for d,c in self.terms if not d%2), Fraction(0))
        b = sum((c * budget**(d//2) for d,c in self.terms if d%2), Fraction(0))
        den = lcm(a.denominator, b.denominator)
        return (int(a*den) + isqrt(int(b*den)**2 * budget)) // den


@dataclass(frozen=True)
class FaceSumWorkCap:
    """Sum caps c*(X/d)**(d/2) for charged, distinct-face expansions.

    Terms of the same number d of faces have one rational multiplier.
    Keep the AM–GM radicals exact even when different degrees occur in
    one integer work class. A positive sum of rational square roots is
    rational only when every summand is rational (independence of
    distinct square-free radicals over the rationals). Therefore the
    interval floor test terminates even at integer boundaries.

    >>> cap = FaceSumWorkCap(((4, Fraction(1, 3)), (5, Fraction(1, 6))))
    >>> cap.floor(16)
    8
    """
    terms: tuple[tuple[int, Fraction], ...]

    def __post_init__(self):
        """Normalize the positive degree/multiplier pairs."""
        object.__setattr__(self, "terms", HalfPowerWorkCap(self.terms).terms)

    @property
    def monomials(self) -> tuple[MonomialWorkCap, ...]:
        """Expose the exact monomials for the continuous envelope."""
        return tuple(MonomialWorkCap(c*c / d**d, 2, Fraction(d, 2)) for d,c in self.terms)

    def floor(self, budget: int) -> int:
        """Refine certified square-root intervals to the exact integer floor."""
        if type(budget) is not int or budget < 0:
            raise ValueError("the budget is a nonnegative integer")
        rational, radicands = Fraction(0), []
        for cap in self.monomials:
            r = cap._raised(budget)
            n, d = isqrt(r.numerator), isqrt(r.denominator)
            if n*n == r.numerator and d*d == r.denominator:
                rational += Fraction(n, d)
            else:
                radicands.append(r)
        # Include the rational part exactly, even if its denominator
        # is not a power of two and several contributions sum to an integer.
        scale = rational.denominator
        uncertainty = len(radicands)
        while True:
            lower = int(rational*scale)
            for r in radicands:
                lower += isqrt(r.numerator * scale**2 // r.denominator)
            if not uncertainty or lower//scale == (lower+uncertainty-1)//scale:
                return lower//scale
            scale <<= 16



def rational_power(rational: Fraction, exponent: Fraction) -> tuple[Fraction, Fraction]:
    """Enclose a rational power of a nonnegative rational between dyadic rationals of ``BITS`` places.

    The power ``p/q`` is the ``q``-th root of the ``p``-th power, and the
    root is certified by comparing integer powers.

    >>> low, high = rational_power(Fraction(1, 3), Fraction(1, 2))
    >>> abs(float(low) - 0.57735027) < 1e-8, high - low <= Fraction(1, 2**62)
    (True, True)
    >>> rational_power(Fraction(0), Fraction(1, 2))
    (Fraction(0, 1), Fraction(0, 1))
    >>> rational_power(Fraction(4), Fraction(-1, 2))  # A negative exponent inverts the base exactly.
    (Fraction(1, 2), Fraction(1, 2))
    >>> rational_power(Fraction(0), Fraction(-1))
    Traceback (most recent call last):
        ...
    ValueError: a certified power is of a nonnegative rational, positive when its exponent is not positive
    """
    if rational < 0 or (rational == 0 and exponent <= 0):
        raise ValueError("a certified power is of a nonnegative rational, positive when its exponent is not positive")
    if rational == 0:
        return Fraction(0), Fraction(0)
    raised = rational ** exponent.numerator  # A negative numerator inverts a positive rational exactly.
    return _enclose_root(raised.numerator, raised.denominator, exponent.denominator)


def _enclose_root(numerator: int, denominator: int, degree: int) -> tuple[Fraction, Fraction]:
    """Enclose the ``degree``-th root of a nonnegative rational between dyadic rationals of ``BITS`` places."""
    scale = 1 << BITS

    def below(root: int) -> bool:
        """Certify ``root / scale`` at most the root by comparing integer powers."""
        return root**degree * denominator <= scale**degree * numerator

    high = 1
    while below(high):
        high *= 2
    low = high // 2
    while low + 1 < high:
        middle = (low + high) // 2
        if below(middle):
            low = middle
        else:
            high = middle
    exact = low**degree * denominator == scale**degree * numerator
    return Fraction(low, scale), Fraction(low if exact else high, scale)


def covered_weights(incidence: Sequence[Sequence[int]], weights: Sequence[Fraction]) -> tuple[Fraction, ...]:
    """Sum, per axis, the weights of the accesses that depend on it.

    >>> covered_weights(((1, 0, 1), (0, 1, 1), (1, 1, 0)), (Fraction(1, 2),) * 3)
    (Fraction(1, 1), Fraction(1, 1), Fraction(1, 1))
    """
    return tuple(sum(weight * row[a] for weight, row in zip(weights, incidence, strict=True)) for a in range(len(incidence[0])))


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


def tensor_weights(accesses: Sequence[Access], weights: Sequence[Fraction]) -> tuple[tuple[str, Fraction], ...]:
    """Sum a cover's access weights by tensor, so that the union of a tensor's charged addresses is budgeted once.

    The cover is checked on the accesses; the cap is formed on the tensors.
    The matrix square reads ``A`` twice, and its three half weights become
    one and a half on ``A`` and a half on ``C``: charging the two reads as
    disjoint addresses would give a smaller cap, and a false smaller bound.

    >>> square = (Access("A", "ik"), Access("A", "kj"), Access("C", "ij"))
    >>> tensor_weights(square, (Fraction(1, 2),) * 3)
    (('A', Fraction(1, 1)), ('C', Fraction(1, 2)))
    """
    summed = defaultdict(Fraction)
    for access, weight in zip(accesses, weights, strict=True):
        summed[access.name] += weight
    return tuple((name, summed[name]) for name in dict.fromkeys(access.name for access in accesses))


@dataclass(frozen=True)
class Cover:
    """Hold one certified cover: a rational weight per access, the powers it covers and, when optimal, the tile's budget exponents.

    ``incidence`` has one row per access and one column per axis, with a
    one where the access depends on the axis; ``powers`` is the work each
    axis carries, one for a dense contraction. A cover's weights are
    nonnegative and cover every axis to at least its power; its exponent
    is the weights' total. A primal/dual pair adds ``lengths``, the exponent
    of the budget ``X`` in each tile length, with ``E e <= 1`` and the
    weights' total equal to ``h^T e``: that certifies the exponent alone,
    not the cap's constant or an attaining tile.

    >>> gemm = ((1, 0, 1), (0, 1, 1), (1, 1, 0))
    >>> cover = Cover.certify(gemm, (Fraction(1),) * 3, (Fraction(1, 2),) * 3, (Fraction(1, 2),) * 3, "example")
    >>> cover.exponent, cover.optimal, cover.covered
    (Fraction(3, 2), True, (Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)))
    """

    incidence: tuple[tuple[int, ...], ...]
    powers: tuple[Fraction, ...]
    weights: tuple[Fraction, ...]
    lengths: tuple[Fraction, ...] | None
    proposer: str

    @property
    def exponent(self) -> Fraction:
        """Return the weights' total, the exponent of the cap ``C * X**exponent``."""
        return sum(self.weights, Fraction(0))

    @property
    def optimal(self) -> bool:
        """Report whether a dual pair certifies the exponent as the least."""
        return self.lengths is not None

    @property
    def covered(self) -> tuple[Fraction, ...]:
        """Return the weight each axis receives from the accesses that depend on it."""
        return covered_weights(self.incidence, self.weights)

    def cap(self, accesses: Sequence[Access]) -> WorkCap:
        """Form the work cap of this cover over accesses, its weights summed by tensor over each tensor's charged addresses.

        >>> square = optimal_cover(((1, 0, 1), (0, 1, 1), (1, 1, 0))).cap((Access("A", "ik"), Access("A", "kj"), Access("C", "ij")))
        >>> (square.weights, square.exponent), square.floor(24)  # Charged (1, 1/2) on (A, C): 2(X/3)^(3/2).
        (((Fraction(1, 1), Fraction(1, 2)), Fraction(3, 2)), 45)
        """
        return WorkCap.from_weights(weight for _, weight in tensor_weights(accesses, self.weights))

    @classmethod
    def certify(cls, incidence: Sequence[Sequence[int]], powers: Sequence[Fraction], weights: Sequence[Fraction],
                lengths: Sequence[Fraction] | None = None, proposer: str = "") -> "Cover":
        """Refuse a cover, or a primal/dual pair, that fails the exact check, naming the first inequality it fails.

        A cover needs nonnegative weights with ``E^T w >= h``. A pair also
        needs nonnegative lengths with ``E e <= 1`` and ``sum(w) = h^T e``.
        Nothing is repaired: a failing pair is refused with its proposer
        named by the caller.

        >>> Cover.certify(((1, 0, 1), (0, 1, 1), (1, 1, 0)), (Fraction(1),) * 3, (Fraction(1, 3),) * 3, None, "example")
        Traceback (most recent call last):
            ...
        ValueError: the cover leaves axis 0 at weight 2/3, below 1
        >>> Cover.certify(((1, 0, 1), (0, 1, 1), (1, 1, 0)), (Fraction(1),) * 3, (Fraction(1, 2),) * 3, (Fraction(2, 3),) * 3, "example")
        Traceback (most recent call last):
            ...
        ValueError: access 0 takes 4/3 of the budget, above one
        >>> Cover.certify(((1, 0, 1), (0, 1, 1), (1, 1, 0)), (Fraction(1),) * 3, (Fraction(1, 2),) * 3, (Fraction(1, 3),) * 3, "example")
        Traceback (most recent call last):
            ...
        ValueError: the weights total 3/2 but the tile's work grows as X**1
        """
        rows = _exact_matrix(incidence)
        h = _exact_vector(powers, "work powers")
        w = _exact_vector(weights, "cover weights")
        e = None if lengths is None else _exact_vector(lengths, "tile lengths")
        columns = len(rows[0]) if rows else 0
        if len(w) != len(rows) or any(len(row) != columns for row in rows):
            raise ValueError(f"expected one cover weight per access and one column per axis, not {len(w)} weights for {len(rows)} accesses")
        if any(weight < 0 for weight in w):
            raise ValueError("cover weights are not negative")
        for a, (covered, power) in enumerate(zip(covered_weights(rows, w), h, strict=True)):
            if covered < power:
                raise ValueError(f"the cover leaves axis {a} at weight {covered}, below {power}")
        if e is None:
            return cls(rows, h, w, None, proposer)
        if len(e) != columns:
            raise ValueError(f"expected one tile length per axis, not {len(e)} for {columns} axes")
        if any(length < 0 for length in e):
            raise ValueError("tile lengths are not negative")
        for m, row in enumerate(rows):
            share = sum(entry * length for entry, length in zip(row, e, strict=True))
            if share > 1:
                raise ValueError(f"access {m} takes {share} of the budget, above one")
        degree = sum(power * length for power, length in zip(h, e, strict=True))
        if sum(w, Fraction(0)) != degree:
            raise ValueError(f"the weights total {sum(w, Fraction(0))} but the tile's work grows as X**{degree}")
        return cls(rows, h, w, e, proposer)


def tile_constants(cover: Cover) -> tuple[dict[int, Fraction], ...] | None:
    """Solve the constants of the cover's tile: ``v_a = gamma_a * X**e_a`` making every share ``w_m X / alpha``.

    With ``y_m = w_m X / alpha`` the tile solves ``E log v = log y``; its
    ``X``-exponents are the dual ``e``, so every access of positive weight
    must take the whole budget ``X`` through them. Each ``gamma_a`` is a
    rational power of the primes, returned as prime exponents; an axis the
    cover over-satisfies, with ``e_a = 0``, is pinned to one. The system is
    solved exactly and, where it is underdetermined, with the solution of
    least norm, the one closest to the all-ones tile in log space, as the
    open solver chooses. Each row represents a separately charged projection.
    A zero weight leaves no room for that row in a nonempty tile, since
    the positive shares already sum to X. ``None`` means no equality tile
    was certified; a feasible cover still bounds the work.

    >>> four = ((1, 1, 0, 0), (0, 0, 1, 1), (1, 0, 1, 0), (0, 1, 0, 1))
    >>> cover = optimal_cover(four)
    >>> tile_constants(cover)  # gamma = 1/2 on each axis: v = X**(1/2)/2 = (X/4)**(1/2).
    ({2: Fraction(-1, 1)}, {2: Fraction(-1, 1)}, {2: Fraction(-1, 1)}, {2: Fraction(-1, 1)})
    >>> square = optimal_cover(((1, 0, 1), (0, 1, 1), (1, 1, 0)))
    >>> tile_constants(square)  # (X/3)**(1/2) each.
    ({3: Fraction(-1, 2)}, {3: Fraction(-1, 2)}, {3: Fraction(-1, 2)})
    """
    if not cover.optimal or not all(cover.weights):
        return None
    alpha, e = cover.exponent, cover.lengths
    if any(sum(entry * length for entry, length in zip(row, e, strict=True)) != 1 for row in cover.incidence):
        return None
    kept = [a for a, length in enumerate(e) if length]
    shares = [_prime_powers(weight / alpha) for weight in cover.weights]
    primes = sorted({prime for share in shares for prime in share})
    solved = _least_norm([[Fraction(row[a]) for a in kept] for row in cover.incidence],
                         [[share.get(prime, Fraction(0)) for prime in primes] for share in shares])
    if solved is None:
        return None
    tile = [{} for _ in e]
    for column, a in enumerate(kept):
        tile[a] = {prime: exponent for prime, exponent in zip(primes, solved[column], strict=True) if exponent}
    return tuple(tile)


def _prime_powers(number: Fraction) -> dict[int, Fraction]:
    """Factor a positive rational into prime exponents."""
    if number <= 0:
        raise ValueError("a tile's shares are positive rationals")
    exponents = {}
    for value, sign in ((number.numerator, 1), (number.denominator, -1)):
        prime = 2
        while value > 1:
            while value % prime == 0:
                exponents[prime] = exponents.get(prime, Fraction(0)) + sign
                value //= prime
            prime += 1 if prime == 2 else 2
    return {prime: Fraction(exponent) for prime, exponent in exponents.items() if exponent}


def _least_norm(rows: Sequence[Sequence[Fraction]], targets: Sequence[Sequence[Fraction]]) -> list[list[Fraction]] | None:
    """Return the least-norm solution of ``rows * unknowns = targets`` exactly, or ``None`` when there is none.

    Least norm is the smallest sum of squares over all right-hand sides at
    once, which for a common matrix is the solution orthogonal to the kernel.
    """
    width = len(rows[0]) if rows else 0
    span = len(targets[0]) if targets else 0
    reduced = [[Fraction(x) for x in row] + [Fraction(t) for t in target] for row, target in zip(rows, targets, strict=True)]
    pivots: list[int] = []
    rank = 0
    for column in range(width):
        pivot = next((r for r in range(rank, len(reduced)) if reduced[r][column] != 0), None)
        if pivot is None:
            continue
        reduced[rank], reduced[pivot] = reduced[pivot], reduced[rank]
        scale = reduced[rank][column]
        reduced[rank] = [x / scale for x in reduced[rank]]
        for r in range(len(reduced)):
            if r != rank and reduced[r][column] != 0:
                factor = reduced[r][column]
                reduced[r] = [x - factor * y for x, y in zip(reduced[r], reduced[rank])]
        pivots.append(column)
        rank += 1
    if any(all(x == 0 for x in row[:width]) and any(row[width:]) for row in reduced):
        return None
    free = [c for c in range(width) if c not in pivots]
    basis = []
    for f in free:
        vector = [Fraction(0)] * width
        vector[f] = Fraction(1)
        for r, c in enumerate(pivots):
            vector[c] = -reduced[r][f]
        basis.append(vector)
    result = []
    for i in range(width):
        if i in pivots:
            result.append([reduced[pivots.index(i)][width + k] for k in range(span)])
        else:
            result.append([Fraction(0)] * span)
    for k in range(span):
        if basis:
            target = [result[i][k] for i in range(width)]
            gram = [[sum(x * y for x, y in zip(u, v)) for v in basis] for u in basis]
            coefficients = _solve_square(gram, [sum(n * t for n, t in zip(vector, target)) for vector in basis])
            for i in range(width):
                result[i][k] -= sum(c * vector[i] for c, vector in zip(coefficients, basis, strict=True))
    return result


def _solve_square(rows: Sequence[Sequence[Fraction]], values: Sequence[Fraction]) -> list[Fraction]:
    """Solve a square rational system with a unique solution."""
    solved = solve_exact(rows, values)
    if solved is None:
        raise ValueError("the Gram matrix of a kernel basis is singular")
    return list(solved)


def _exact_vector(values: Sequence[Fraction | int | str], role: str) -> tuple[Fraction, ...]:
    """Freeze a sequence into exact rationals, refusing floats and Booleans."""
    exact = []
    for value in values:
        if isinstance(value, (float, bool)):
            raise ValueError(f"{role} are exact rationals, not {value!r}")
        exact.append(Fraction(value))
    return tuple(exact)


def _exact_matrix(incidence: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    """Freeze an incidence matrix into tuples of nonnegative integers."""
    if not incidence:
        raise ValueError("an incidence matrix has at least one access")
    rows = []
    for row in incidence:
        if any(isinstance(entry, bool) or not isinstance(entry, int) or entry < 0 for entry in row):
            raise ValueError(f"incidence entries are counts of dependences, nonnegative integers, not {row!r}")
        rows.append(tuple(row))
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("an incidence matrix is rectangular")
    return tuple(rows)


def optimal_cover(incidence: Sequence[Sequence[int]], powers: Sequence[Fraction] | None = None, *, solver=None) -> Cover | None:
    """Ask the cover proposer for the least-weight cover of an incidence and admit it only through the exact check.

    ``None`` is returned when no cover exists, as when an axis appears in no
    access. A proposer whose pair fails the check is refused and never
    repaired.

    >>> gemm = ((1, 0, 1), (0, 1, 1), (1, 1, 0))
    >>> optimal_cover(gemm).weights, optimal_cover(gemm).proposer
    ((Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)), 'vertex enumeration')
    >>> optimal_cover(((0,), (0,), (0,))) is None
    True
    """
    rows = _exact_matrix(incidence)
    h = (Fraction(1),) * len(rows[0]) if powers is None else _exact_vector(powers, "work powers")
    if len(h) != len(rows[0]):
        raise ValueError(f"expected one work power per axis, not {len(h)} for {len(rows[0])} axes")
    if not h:
        return None  # A statement without axes does one update; no cover bounds it.
    name, proposer = cover_proposer(solver)
    answer = proposer.propose(rows, h)
    if answer is None:
        return None
    if answer[1] is None:
        raise ValueError(f"{name} proposed no tile lengths, so no pair certifies the exponent; the cover is refused")
    try:
        return Cover.certify(rows, h, *answer, name)
    except ValueError as refusal:
        raise ValueError(f"{name} proposed a pair that fails the exact check and is refused: {refusal}") from refusal


def cover_family(incidence: Sequence[Sequence[int]], powers: Sequence[Fraction] | None = None, *, solver=None) -> tuple[Cover, ...]:
    """List the certified covers a report evaluates for one incidence: the optimal one, then the equal half weights when they cover.

    The least exponent is an asymptotic statement: at a small budget a
    looser cover can give the smaller work cap, so both are evaluated and
    the strongest term kept. The half weights are checked for coverage
    only; when they coincide with the optimal cover they are not repeated.

    >>> gemm = ((1, 0, 1), (0, 1, 1), (1, 1, 0))
    >>> [(cover.weights, cover.proposer) for cover in cover_family(gemm)]
    [((Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)), 'vertex enumeration')]
    >>> dot = ((1,), (1,), (0,))  # a[k] * b[k] reduced over k: the optimal cover needs no s, the half weights cover k twice.
    >>> [(cover.weights, cover.exponent, cover.optimal) for cover in cover_family(dot)]
    [((Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)), Fraction(1, 1), True), ((Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)), Fraction(3, 2), False)]
    >>> ritj = ((1, 1, 1), (0, 1, 1), (1, 0, 0))  # E[p,i,j], D[i,j], V[p]: the optimal cover needs no D or V.
    >>> [(cover.weights, cover.exponent, cover.optimal) for cover in cover_family(ritj)]
    [((Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)), Fraction(1, 1), True), ((Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)), Fraction(3, 2), False)]
    >>> cover_family(((0,), (0,), (0,)))  # No access depends on the axis: nothing covers it.
    ()
    >>> cover_family(((), (), ()))  # A statement without axes does one update; no cover bounds it.
    ()
    """
    h = (Fraction(1),) * len(incidence[0]) if powers is None else _exact_vector(powers, "work powers")
    if not h:
        return ()
    optimal = optimal_cover(incidence, powers, solver=solver)
    family = [] if optimal is None else [optimal]
    equal = (Fraction(1, 2),) * len(incidence)
    if all(covered >= power for covered, power in zip(covered_weights(incidence, equal), h, strict=True)):
        if optimal is None or equal != optimal.weights:
            family.append(Cover.certify(incidence, h, equal, None, "equal half weights"))
    return tuple(family)
