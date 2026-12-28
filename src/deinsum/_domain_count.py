"""Count the integer points of a ruled domain in closed form, without visiting them.

The domain is a statement's ``Rule``: axes in loop order with numeric extents
and, per axis, inclusive bounds affine in the axes outside it, the clip among
them; further inclusive bounds and conditions ``g >= 0``, affine over any
axes, may be added. ``count`` sums from the innermost axis outward by
Faulhaber's power sums, as polynomials in exact rationals over the axes
outside. At each level the range of the axis is cut at its greatest lower
and its least upper bound, its own, the clip and those the carried
conditions become; which bound is greatest or least is a case split on the
axes outside, ties broken by index so the cases are disjoint and exhaustive,
and each case carries its non-emptiness outward as a condition. A
condition's sign is first settled over the axes' bounding intervals: one
that holds everywhere is dropped, one that holds nowhere empties the case,
and one that stays undecided is read as a bound on its latest named axis,
which a coefficient of one gives directly and another coefficient gives
when the condition names that axis alone, by the ceiling or the floor. A
condition naming two axes with a non-unit coefficient on the later one is
refused, naming the two bounds it orders, and the declaration with it. The
cost depends on the bounds alone, never on the extents' values; whether a
declaration is refused may, a condition undecided over a large box being
sometimes settled over a small one. ``model`` imports this module for a
statement's work, chains and fibres and for the coordinates an axis takes
over a domain, found by counting (``reaches``), and the module that projects
a domain onto selected axes counts what its elimination leaves.

>>> from deinsum._domain_count import count
>>> from deinsum._domain_rules import parse_rule
>>> trmm = parse_rule("C", "ijk", "ijk", {"i": 1000, "j": 1000, "k": 1000}, (("k", (0, "i+1")),))
>>> count(trmm), 1000 * 1000 * 1001 // 2
(500500000, 500500000)
>>> lu = parse_rule("A", "kij", "kij", {"i": 1000, "j": 1000, "k": 1000}, (("i", ("k+1", "I")), ("j", ("k+1", "J"))))
>>> count(lu), 1000 * 999 * 1999 // 6
(332833500, 332833500)
>>> count(parse_rule("s", "ijk", "ijk", {"i": 8, "j": 8, "k": 8}, (("k", ("j+1", "i-j+1")),)))
Traceback (most recent call last):
    ...
ValueError: cannot order the bounds k >= j+1 and k < i-j+1 of s: i-2j-1 >= 0 holds at some points of the bounding box and fails at others
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import prod

from ._domain_rules import Affine, Bound, Rule, constant, intervals

Poly = dict[tuple[int, ...], Fraction]  # A polynomial over the axes: an exponent per axis and a rational coefficient; an absent exponent is zero.
KEEPS = "keeps"  # What reading a condition as a bound answers when it names no axis from the level's on.


@dataclass(frozen=True)
class Condition:
    """Hold one condition ``value >= 0`` and, where it orders two bounds, the inequalities it compares, for a refusal to name."""

    value: Affine
    bounds: tuple[str, str] | None = None


class Budget:
    """Cap the cases a summation may split into, for a caller that has another way to its answer where the cap is reached."""

    def __init__(self, cases: int):
        self.cases = cases  # The cases still allowed, across the calls that share the budget.

    def spend(self, cases: int) -> None:
        """Take cases from the budget and refuse where fewer remain."""
        self.cases -= cases
        if self.cases < 0:
            raise ValueError("the count splits into more cases than its budget allows")


def count(
    rule: Rule, lower: Sequence[tuple[int, Bound]] = (), upper: Sequence[tuple[int, Bound]] = (), conditions: Sequence[Condition] = (),
    budget: Budget | None = None,
) -> int:
    """Count the integer points of a ruled domain under further inclusive bounds and conditions, exactly and without visiting them.

    ``lower`` and ``upper`` add bounds by the position of their axis in loop
    order, as a chain, a step or a fibre fixes its axes to coordinates.
    ``conditions`` add ``value >= 0`` for affine functions over any axes of
    the domain, as a system of copies equates its copies' coordinates; one
    that holds nowhere empties the count, one that holds everywhere is
    dropped, and one whose sign the bounding box leaves open is read as a
    bound on the latest axis it names. The count is exact: every accepted
    domain's points are summed once. A condition that cannot be read raises
    ``ValueError`` naming the two bounds whose order it decides; so does a
    ``budget`` the cases of a level exhaust, which bounds the work on a
    system of many copies where a caller can count otherwise.
    """
    n = len(rule.loop_order)
    lows = [list(bounds) for bounds in rule.lower]
    highs = [list(bounds) for bounds in rule.upper]
    for position, bound in lower:
        lows[position].append(bound)
    for position, bound in upper:
        highs[position].append(bound)
    # An axis held at one coordinate by a constant lower and upper bound makes every bound's term on it a constant, so
    # the sums below it, a chain's, a step's or a fibre's, run in integer arithmetic.
    fixed = {position: bound.value.constant for position, bound in lower
             if not any(bound.value.terms) and any(b.value == bound.value and not any(b.value.terms) for b in highs[position])}
    if fixed:
        lows = [[_settled(bound, fixed) for bound in bounds] for bounds in lows]
        highs = [[_settled(bound, fixed) for bound in bounds] for bounds in highs]
    lows = tuple(tuple(bounds) for bounds in lows)
    highs = tuple(tuple(bounds) for bounds in highs)
    boxes = intervals(lows, highs, rule.extents)
    if any(least > greatest for least, greatest in boxes):
        return 0  # The bounding box is empty, so no case needs ordering.
    if not any(coefficient for bounds in (*lows, *highs) for bound in bounds for coefficient in bound.value.terms) and not any(
            coefficient for condition in conditions for coefficient in condition.value.terms):
        # Every bound is a constant, as in a chain, a step or a fibre: each axis runs over its own range and the counts multiply.
        return prod(greatest - least + 1 for least, greatest in boxes) if all(c.value.constant >= 0 for c in conditions) else 0
    cases: list[tuple[tuple[Condition, ...], Poly]] = [(tuple(conditions), {(0,) * n: Fraction(1)})]
    for level in range(n - 1, -1, -1):
        following = []
        for held, poly in cases:
            lows_level, highs_level, kept, alive = list(lows[level]), list(highs[level]), [], True
            for condition in held:
                least, greatest = condition.value.over(boxes)
                if least >= 0:
                    continue  # Holds everywhere over the box.
                if greatest < 0:
                    alive = False  # Holds nowhere over the box: the case is empty.
                    break
                read = as_bound(condition.value, level, rule.loop_order)
                if read is None:
                    raise ValueError(_refusal(rule, condition))
                if read == KEEPS:
                    kept.append(condition)
                elif read[0]:
                    lows_level.append(read[1])
                else:
                    highs_level.append(read[1])
            if not alive:
                continue
            lows_level, highs_level = _distinct(lows_level), _distinct(highs_level)
            for j, low in enumerate(lows_level):
                for k, high in enumerate(highs_level):
                    carried = list(kept)
                    dead = False
                    for value, pair in _candidates(lows_level, highs_level, j, k):
                        least, greatest = value.over(boxes)
                        if greatest < 0:
                            dead = True
                            break
                        if least < 0:
                            if as_bound(value, level, rule.loop_order) is None:
                                raise ValueError(_refusal(rule, Condition(value, pair)))
                            carried.append(Condition(value, pair))
                    if not dead:
                        following.append((tuple(carried), _summed(poly, level, n, low.value, high.value)))
                        if budget is not None and len(following) > budget.cases:
                            raise ValueError(f"cannot count {rule.name}: a level splits into more cases than the budget of {budget.cases} allows")
        cases = following
        if budget is not None:
            budget.cases -= len(following)
    total = Fraction(0)
    for held, poly in cases:
        if all(condition.value.constant >= 0 for condition in held):  # Every condition is constant once the outermost axis is summed.
            total += sum(poly.values())
    return int(total)


def pinned(rule: Rule) -> int:
    """Evaluate the work of a ruled domain as the pinned estimator's ``count_V`` does: nested sums over each axis's last declared range by Faulhaber's polynomials, from the innermost outward, one case and no condition.

    The pin sums its loops' inclusive triples with SymPy, which evaluates
    each sum's polynomial at its limits: a bound beyond the extent is not
    cut, and an empty range gives the negative of the points it lacks,
    where ``count`` reads it as empty and carries each case's non-emptiness
    outward. Take ``unclipped`` of a statement's rule, whose ruled axes
    keep their declared bounds alone and whose unruled axes their whole
    extent: the pin's triples. The answer needs no refusal.

    >>> from deinsum._domain_rules import parse_rule, unclipped
    >>> short = parse_rule("s", "ij", "ij", {"i": 6, "j": 6}, (("j", (0, "i-2")),))
    >>> pinned(unclipped(short)), count(short)  # j from 0 to i-3 is empty at i < 3 and gives -2 and -1 there.
    (3, 6)
    >>> uneven = parse_rule("s", "ij", "ij", {"i": 4, "j": 4, "w": 2}, (("j", (0, "i+W")),))
    >>> pinned(unclipped(uneven)), count(uneven)
    (14, 13)
    """
    n = len(rule.loop_order)
    poly: Poly = {(0,) * n: Fraction(1)}
    for level in range(n - 1, -1, -1):
        poly = _faulhaber_sum(poly, level, n, rule.lower[level][-1].value, rule.upper[level][-1].value)
    return int(sum(poly.values()))


def reaches(rule: Rule) -> dict[str, tuple[int, int] | None]:
    """Give per axis the least and the greatest coordinate it takes over a domain, ``None`` for each when no point exists.

    >>> from deinsum._domain_rules import parse_rule
    >>> trmm = parse_rule("C", "ijk", "ijk", {"i": 4, "j": 3, "k": 4}, (("k", (0, "i+1")),))
    >>> reaches(trmm), reaches(parse_rule("C", "ijk", "ijk", {"i": 4, "j": 3, "k": 4}, ()))
    ({'i': (0, 3), 'j': (0, 2), 'k': (0, 3)}, {'i': (0, 3), 'j': (0, 2), 'k': (0, 3)})
    >>> reaches(parse_rule("s", "i", "i", {"i": 4}, (("i", (2, "I")),)))
    {'i': (2, 3)}
    """
    if not rule.declared:
        return {axis: (0, extent - 1) for axis, extent in zip(rule.loop_order, rule.extents)}
    total = count(rule)
    if not total:
        return dict.fromkeys(rule.loop_order)
    return {axis: reach(rule, position, total) for position, axis in enumerate(rule.loop_order)}


def reach(rule: Rule, position: int, total: int) -> tuple[int, int]:
    """Find the least and the greatest coordinate an axis takes over a non-empty ruled domain, by a binary search on the count.

    The bounding interval brackets the search: every point lies in it. The
    least coordinate is the lowest value below which the count does not
    drop; the greatest the highest value above which it does not rise.

    >>> from deinsum._domain_rules import parse_rule
    >>> reach(parse_rule("s", "ij", "ij", {"i": 6, "j": 6}, (("j", (0, "i-2")),)), 1, 6)
    (0, 2)
    """
    axis = rule.loop_order[position]
    least, greatest = rule.intervals[position]
    low, high = least, greatest + 1  # The count above ``low`` is the whole work and above ``high`` nothing.
    while high - low > 1:
        middle = (low + high) // 2
        if count(rule, lower=[(position, constant(rule, axis, middle))]) == total:
            low = middle
        else:
            high = middle
    first = low
    low, high = least - 1, greatest  # The count below ``low`` is nothing and below ``high`` the whole work.
    while high - low > 1:
        middle = (low + high) // 2
        if count(rule, upper=[(position, constant(rule, axis, middle))]) == total:
            high = middle
        else:
            low = middle
    return first, high


def _settled(bound: Bound, fixed: Mapping[int, int]) -> Bound:
    """Rewrite a bound with the axes held at a coordinate substituted by it."""
    if not any(bound.value.terms[position] for position in fixed):
        return bound
    value = Affine(bound.value.constant + sum(bound.value.terms[position] * coordinate for position, coordinate in fixed.items()),
                   tuple(0 if position in fixed else coefficient for position, coefficient in enumerate(bound.value.terms)))
    return Bound(value, bound.text)


def _distinct(bounds: Sequence[Bound]) -> tuple[Bound, ...]:
    """Keep one of each equal bound, the first, so that no two cases differ only by which copy cuts the range."""
    return tuple(dict.fromkeys({(bound.value.constant, bound.value.terms): bound for bound in bounds}.values()))


def _candidates(lows: Sequence[Bound], highs: Sequence[Bound], j: int, k: int):
    """Yield the condition that ``lows[j]`` is the greatest lower bound and ``highs[k]`` the least upper one, with the two inequalities it compares."""
    low, high = lows[j], highs[k]
    for i, other in enumerate(lows):
        yield _tighter(low.value - other.value, i > j), (low.text, other.text)  # A tie goes to the lower index.
    for i, other in enumerate(highs):
        yield _tighter(other.value - high.value, i < k), (other.text, high.text)
    yield high.value - low.value, (low.text, high.text)  # The range is not empty.


def _tighter(value: Affine, strict: bool) -> Affine:
    """Take one from the difference of two bounds where the tie goes to the other bound, so that only a strict order carries."""
    return Affine(value.constant - strict, value.terms)


def as_bound(value: Affine, level: int, names: str):
    """Read the condition ``value >= 0`` as a bound on the axis at ``level`` when it names it, as ``KEEPS`` when it names no axis from the level on, or as ``None`` when it cannot be read."""
    coefficient = value.terms[level]
    if coefficient == 0:
        return KEEPS  # It names no axis from this level on and rides outward.
    rest = Affine(value.constant, (*value.terms[:level], 0, *value.terms[level + 1:]))
    axis = names[level]
    if coefficient == 1:  # rest + x >= 0 gives x >= -rest.
        bound = -rest
        return True, Bound(bound, f"{axis} >= {bound.spell(names)}")
    if coefficient == -1:  # rest - x >= 0 gives x <= rest.
        return False, Bound(rest, f"{axis} <= {rest.spell(names)}")
    if any(rest.terms):
        return None  # It names another axis too, and no bound on one axis orders it.
    quotient = -value.constant  # coefficient * x >= quotient, by the ceiling for a lower bound and the floor for an upper one.
    if coefficient > 0:
        bound = Affine(-(value.constant // coefficient), (0,) * len(names))
        return True, Bound(bound, f"{axis} >= {bound.spell(names)}")
    bound = Affine(quotient // coefficient, (0,) * len(names))
    return False, Bound(bound, f"{axis} <= {bound.spell(names)}")


def _refusal(rule: Rule, condition: Condition) -> str:
    """Name the two bounds a condition orders and the function whose sign the bounding box does not settle."""
    if condition.bounds is None:
        return (f"cannot count {rule.name}: {condition.value.spell(rule.loop_order)} >= 0 holds at some points of the bounding box and fails at "
                "others, and is no bound on one axis")
    first, second = condition.bounds
    return (f"cannot order the bounds {first} and {second} of {rule.name}: {condition.value.spell(rule.loop_order)} >= 0 holds at some points of "
            "the bounding box and fails at others")


def _summed(poly: Poly, level: int, n: int, low: Affine, high: Affine) -> Poly:
    """Sum a polynomial over the axis at ``level`` from ``low`` to ``high``, both affine in the axes outside it, by Faulhaber's power sums, an empty numeric range contributing nothing."""
    constant = (0,) * n
    if not any(low.terms) and not any(high.terms) and set(poly) <= {constant}:  # Everything is numeric, as in a chain, a step or a fibre: no polynomial is needed.
        length = high.constant - low.constant + 1
        return {constant: poly.get(constant, Fraction(0)) * length} if length > 0 and poly else {}
    return _faulhaber_sum(poly, level, n, low, high)


def _faulhaber_sum(poly: Poly, level: int, n: int, low: Affine, high: Affine) -> Poly:
    """Sum a polynomial over the axis at ``level`` from ``low`` to ``high`` by Faulhaber's power sums, evaluated at ``high`` and one below ``low`` whatever their order: an empty range gives the negative of what it lacks."""
    by_degree: dict[int, Poly] = {}
    for exponents, coefficient in poly.items():
        rest = exponents[:level] + (0,) * (n - level)
        degrees = by_degree.setdefault(exponents[level], {})
        degrees[rest] = degrees.get(rest, Fraction(0)) + coefficient
    total: Poly = {}
    for degree, factor in by_degree.items():
        powers = _faulhaber(degree)
        span = _subtract(_evaluated(powers, high, n), _evaluated(powers, _decrease(low), n))
        total = _add(total, _multiply(factor, span))
    return total


def _decrease(value: Affine) -> Affine:
    """Take one from an affine function's constant."""
    return Affine(value.constant - 1, value.terms)


@cache
def _faulhaber(degree: int) -> tuple[Fraction, ...]:
    """Interpolate the power sum ``sum(x ** degree for x in range(t + 1))``, a polynomial of degree one more, through ``degree + 2`` exact points."""
    points = tuple(range(degree + 2))
    values = [sum(Fraction(x) ** degree for x in range(t + 1)) for t in points]
    coefficients = [Fraction(0)] * len(points)
    for k, xk in enumerate(points):
        basis = [Fraction(1)]  # The Lagrange basis polynomial that is one at xk and zero at every other point.
        for j, xj in enumerate(points):
            if j != k:
                wider = [Fraction(0)] * (len(basis) + 1)
                for i, c in enumerate(basis):
                    wider[i] -= c * xj
                    wider[i + 1] += c
                basis = [c / (xk - xj) for c in wider]
        for i, c in enumerate(basis):
            coefficients[i] += c * values[k]
    return tuple(coefficients)


def _evaluated(coefficients: Sequence[Fraction], at: Affine, n: int) -> Poly:
    """Evaluate a polynomial with rational coefficients at an affine function, by Horner's rule."""
    result: Poly = {}
    power = {(0,) * n: Fraction(1)}
    for coefficient in coefficients:
        result = _add(result, _scale(power, coefficient))
        power = _multiply(power, _lifted(at, n))
    return result


def _lifted(at: Affine, n: int) -> Poly:
    """Lift an affine function over the axes into a polynomial."""
    poly = {(0,) * n: Fraction(at.constant)} if at.constant else {}
    for position, coefficient in enumerate(at.terms):
        if coefficient:
            exponents = [0] * n
            exponents[position] = 1
            poly[tuple(exponents)] = Fraction(coefficient)
    return poly


def _add(p: Poly, q: Poly) -> Poly:
    """Add two polynomials."""
    return _combine(p, q, 1)


def _subtract(p: Poly, q: Poly) -> Poly:
    """Subtract the second polynomial from the first."""
    return _combine(p, q, -1)


def _combine(p: Poly, q: Poly, sign: int) -> Poly:
    """Add two polynomials, the second taken ``sign`` times, dropping zero coefficients."""
    total = dict(p)
    for exponents, coefficient in q.items():
        total[exponents] = total.get(exponents, Fraction(0)) + sign * coefficient
        if not total[exponents]:
            del total[exponents]
    return total


def _scale(p: Poly, factor: Fraction) -> Poly:
    """Multiply a polynomial by a rational."""
    return {exponents: coefficient * factor for exponents, coefficient in p.items()} if factor else {}


def _multiply(p: Poly, q: Poly) -> Poly:
    """Multiply two polynomials."""
    if not p or not q:
        return {}
    total: Poly = {}
    for e, c in p.items():
        for f, d in q.items():
            exponents = tuple(x + y for x, y in zip(e, f, strict=True))
            total[exponents] = total.get(exponents, Fraction(0)) + c * d
    return {exponents: coefficient for exponents, coefficient in total.items() if coefficient}
