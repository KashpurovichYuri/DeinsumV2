"""Parse a statement's domain rules and settle what they decide without a visit.

A rule gives an axis of a statement a lower and an upper bound, half-open as
Python's ranges are and cut to the extent, so that the axis runs over
``lower <= x < upper`` inside ``0 <= x < extent``; an axis without a rule runs
over the whole extent. A bound is an integer or a string of terms joined by
``+`` or ``-``, with an optional leading ``-``: a lowercase letter naming an
axis of the statement outer to the bounded one in the loop order, an uppercase
letter naming an extent the program binds, whether or not that axis is the
statement's, or a nonnegative integer. Anything else is refused, naming the
rule. An ``Affine`` is a parsed bound, an integer constant and one integer
coefficient per axis of the domain by position in loop order; a ``Bound`` is
one inclusive inequality, spelled as declared for messages; a ``Rule`` is a
statement's domain, and decides membership and each axis's bounding interval.
``model`` imports this module for a statement's domain and for the helpers
that build bounds on it, as the points of a domain in loop order, an axis
held at coordinates, as a chain, a step or a fibre holds them; the modules
that count a domain and project it onto selected axes build their systems of
the same ``Affine``, ``Bound`` and ``Rule``. The helpers that need a count, the
least and the greatest coordinate an axis takes, sit in the counting module.

>>> from deinsum._domain_rules import parse_rule
>>> rule = parse_rule("C", "ijk", "ijk", {"i": 3, "j": 2, "k": 3}, (("k", (0, "i+1")),))
>>> rule.loop_order, rule.intervals, rule.contains((0, 0, 0)), rule.contains((0, 0, 1)), rule.contains((2, 1, 2))
(('i', 'j', 'k'), ((0, 2), (0, 1), (0, 2)), True, False, True)
>>> parse_rule("C", "ijk", "ijk", {"i": 3, "j": 2, "k": 3}, (("i", ("k", "I")),))
Traceback (most recent call last):
    ...
ValueError: not a loop nest: 'k', the lower bound of i in C, names k, an axis inner to i in the loop order ijk
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

DIGITS = "0123456789"  # The characters a bound reads as an integer; a digit of another script, as a superscript, is no term.


@dataclass(frozen=True)
class Affine:
    """Evaluate an integer affine function of a domain's axes, by position in loop order."""

    constant: int
    terms: tuple[int, ...]  # One coefficient per axis, in loop order; zero where the axis is absent.

    def at(self, coordinates: Sequence[int]) -> int:
        """Evaluate the function at coordinates in loop order; the axes beyond the ones it names may be left out or ``None``."""
        return self.constant + sum(coefficient * value for coefficient, value in zip(self.terms, coordinates) if coefficient)

    def over(self, intervals: Sequence[tuple[int, int]]) -> tuple[int, int]:
        """Enclose the function's values over a box given per axis, an over-estimate by interval arithmetic."""
        low = high = self.constant
        for coefficient, (least, greatest) in zip(self.terms, intervals, strict=True):
            low += coefficient * (least if coefficient > 0 else greatest)
            high += coefficient * (greatest if coefficient > 0 else least)
        return low, high

    def __sub__(self, other: "Affine") -> "Affine":
        """Subtract another function over the same axes."""
        return Affine(self.constant - other.constant, tuple(a - b for a, b in zip(self.terms, other.terms, strict=True)))

    def __neg__(self) -> "Affine":
        """Negate the function."""
        return Affine(-self.constant, tuple(-coefficient for coefficient in self.terms))

    def spell(self, names: str) -> str:
        """Spell the function in the axes' names, its terms in loop order and then its constant, as ``i-2j-1`` or ``-j+3``.

        >>> Affine(-1, (1, -2, 0)).spell("ijk")
        'i-2j-1'
        >>> Affine(0, (0,)).spell("i"), Affine(3, ()).spell("")
        ('0', '3')
        """
        parts = [("-" if coefficient < 0 else "+", f"{abs(coefficient) if abs(coefficient) != 1 else ''}{name}")
                 for name, coefficient in zip(names, self.terms) if coefficient]
        if self.constant or not parts:
            parts.append(("-" if self.constant < 0 else "+", str(abs(self.constant))))
        return parts[0][0].replace("+", "") + parts[0][1] + "".join(sign + term for sign, term in parts[1:])


@dataclass(frozen=True)
class Bound:
    """Hold one inclusive bound on an axis: its affine function and the inequality it spells, as declared."""

    value: Affine
    text: str


@dataclass(frozen=True)
class Rule:
    """Hold a ruled domain: per axis, in loop order, its name, extent, inclusive bounds and bounding interval.

    ``loop_order`` names the axes in loop order, one name per axis, which is
    the order of every per-axis sequence below; a statement's are its loop
    order's letters, and a system of several copies of a domain gives each
    copy's axes their own names. ``lower`` and ``upper`` hold, per
    axis, the clip and the declared bounds as inclusive inequalities, each
    spelled as declared in ``text``. ``intervals`` gives, per axis, the least
    and greatest coordinate any point of the bounding box can take, by
    interval arithmetic in loop order: an over-estimate, exact for a
    rectangular domain, with ``least > greatest`` where no point exists.
    ``declared`` tells whether any rule was declared; without one the domain
    is the rectangular box of the extents.
    """

    name: str
    loop_order: tuple[str, ...]
    extents: tuple[int, ...]
    lower: tuple[tuple[Bound, ...], ...]
    upper: tuple[tuple[Bound, ...], ...]
    intervals: tuple[tuple[int, int], ...]
    declared: bool

    def contains(self, coordinates: Sequence[int]) -> bool:
        """Tell whether coordinates in loop order satisfy every bound of every axis."""
        return all(bound.value.at(coordinates) <= value <= limit.value.at(coordinates)
                   for axis, value in enumerate(coordinates) for bound in self.lower[axis] for limit in self.upper[axis])

    @property
    def empty(self) -> bool:
        """Tell whether the bounding intervals already show that no point exists."""
        return any(least > greatest for least, greatest in self.intervals)

    def has_point(self, fixed: Mapping[int, int]) -> bool:
        """Tell whether some point of the domain takes the given coordinates on the axes named by position, by a search over the other axes in loop order.

        Each bound on a fixed axis becomes a condition on the axes it
        names, all outside it. The search runs the free axes in loop order,
        each over the range its bounds give at the coordinates outside it,
        and checks each condition as soon as every axis it names has a
        value: a range is empty, or a condition fails, only under
        coordinates that are set, so backtracking there is exact.

        >>> rule = parse_rule("C", "ijk", "ijk", {"i": 3, "j": 2, "k": 3}, (("k", (0, "i+1")),))
        >>> rule.has_point({0: 2, 1: 1, 2: 2}), rule.has_point({0: 0, 1: 0, 2: 1}), rule.has_point({0: 2, 2: 2}), rule.has_point({0: 3})
        (True, False, True, False)
        >>> rule.has_point({})
        True
        """
        values: list[int | None] = [None] * len(self.loop_order)
        for position, value in fixed.items():
            if not 0 <= value < self.extents[position]:
                return False
            values[position] = value
        zero = (0,) * len(self.loop_order)
        conditions = [Affine(value, zero) - bound.value for position, value in fixed.items() for bound in self.lower[position]]  # The lower bounds hold at the value.
        conditions += [bound.value - Affine(value, zero) for position, value in fixed.items() for bound in self.upper[position]]  # So do the upper ones.
        free = [position for position in range(len(self.loop_order)) if position not in fixed]

        def latest(condition: Affine) -> int:
            """Give the last free axis a condition names, or ``-1`` when it names none."""
            return max((position for position in free if condition.terms[position]), default=-1)

        due = {position: [condition for condition in conditions if latest(condition) == position] for position in [-1, *free]}
        if not all(condition.at(values) >= 0 for condition in due[-1]):
            return False

        def search(level: int) -> bool:
            """Find a point extending the coordinates set so far over the free axis at ``level`` of ``free`` and those inside it."""
            if level == len(free):
                return True
            position = free[level]
            least, greatest = clipped(self, position, values)
            for value in range(least, greatest + 1):
                values[position] = value
                if all(condition.at(values) >= 0 for condition in due[position]) and search(level + 1):
                    return True
            values[position] = None
            return False

        return search(0)


def parse_rule(
    name: str, axes: str, loop: str, extents: Mapping[str, int], bounds: Sequence[tuple[str, tuple[int | str, int | str]]],
) -> Rule:
    """Parse a statement's bounds against its axes, its loop order and the program's extents into inclusive affine bounds beside the clip.

    ``axes`` lists the statement's axes and ``loop`` its loop order, a
    permutation of them, which the rule keeps as its ``loop_order``;
    ``bounds`` holds one ``(axis, (lower, upper))`` pair per ruled axis. A bound is refused, naming the rule: a coefficient,
    whitespace or any other character; an empty string; the bounded axis
    itself or an inner one, which is not a loop nest; a lowercase letter that
    is no axis of the statement, an extent being spelled in uppercase; an
    uppercase letter whose extent the program does not bind; and a key that is
    no axis of the statement. The upper bounds are kept inclusive, one below
    the declared half-open end, and spelled as declared.
    """
    position = {axis: p for p, axis in enumerate(loop)}
    clips = [clip(axis, extents[axis], len(loop)) for axis in loop]
    lower = [[low] for low, _ in clips]
    upper = [[high] for _, high in clips]
    for axis, pair in bounds:
        if axis not in position:
            raise ValueError(f"bounds names {axis!r}, which is no axis of {name}: its axes are {axes}")
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"a rule gives {axis} a lower and an upper bound, half-open, as {axis}: (lower, upper), not {axis}: {pair!r}")
        for side, bound, into, shift, sign in (("lower", pair[0], lower, 0, ">="), ("upper", pair[1], upper, -1, "<")):
            value = _affine(bound, side, axis, name, loop, position, extents)
            into[position[axis]].append(Bound(Affine(value.constant + shift, value.terms), f"{axis} {sign} {bound}"))
    return Rule(name, tuple(loop), tuple(extents[axis] for axis in loop), tuple(tuple(b) for b in lower), tuple(tuple(b) for b in upper),
                intervals(lower, upper, [extents[axis] for axis in loop]), bool(bounds))


def unclipped(rule: Rule) -> Rule:
    """Give the rule as the pin reads a domain: each ruled axis's declared bounds alone, the clip kept on an axis without a rule.

    The pin's ``count_V`` sums the declared triples and never cuts a bound
    at the extent, so its work is ``pinned`` of this rule where the
    package's is ``count`` of ``rule``; the pin also sums an empty range's
    polynomial, which goes negative, where the count reads it as empty. A
    ruled axis is one with a declared bound, kept after the clip in
    ``rule``.

    >>> rule = parse_rule("s", "ij", "ij", {"i": 4, "j": 4, "w": 2}, (("j", (0, "i+W")),))
    >>> [bound.text for bound in unclipped(rule).upper[1]], [bound.text for bound in rule.upper[1]]
    (['j < i+W'], ['j < 4', 'j < i+W'])
    """
    lower = [bounds[1:] if len(bounds) > 1 else bounds for bounds in rule.lower]
    upper = [bounds[1:] if len(bounds) > 1 else bounds for bounds in rule.upper]
    return _with_bounds(rule, lower, upper, True)


def clipped(rule: Rule, position: int, coordinates: Sequence[int]) -> tuple[int, int]:
    """Give the least and the greatest coordinate the axis at ``position`` takes at the coordinates of the axes around it, by its bounds; the innermost of the two is the range a search, a chain's step or a point's enumeration runs it over.

    >>> rule = parse_rule("C", "ijk", "ijk", {"i": 4, "j": 3, "k": 4}, (("k", (0, "i+1")),))
    >>> clipped(rule, 2, (2, 1)), clipped(rule, 0, ()), clipped(rule, 1, (3,))
    ((0, 2), (0, 3), (0, 2))
    """
    return (max(bound.value.at(coordinates) for bound in rule.lower[position]),
            min(bound.value.at(coordinates) for bound in rule.upper[position]))


def nested_points(rule: Rule, positions: Sequence[int]) -> Iterator[tuple[int, ...]]:
    """Yield the points of a ruled domain in loop order, each axis running over its clipped range at the coordinates around it, as coordinates in the axes' own order.

    ``positions`` gives, per axis of the statement, its position in the loop
    order, so that a yielded tuple is read in the statement's axis order.

    >>> rule = parse_rule("C", "ijk", "ijk", {"i": 3, "j": 2, "k": 3}, (("k", (0, "i+1")),))
    >>> list(nested_points(rule, (0, 1, 2)))
    [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 0, 1), (2, 0, 2), (2, 1, 0), (2, 1, 1), (2, 1, 2)]
    """
    coordinates: list[int] = []

    def descend(level: int):
        """Extend the coordinates of the axes outside ``level`` by each value inside its clipped range."""
        if level == len(rule.loop_order):
            yield tuple(coordinates[position] for position in positions)
            return
        least, greatest = clipped(rule, level, coordinates)
        for value in range(least, greatest + 1):
            coordinates.append(value)
            yield from descend(level + 1)
            coordinates.pop()

    yield from descend(0)


def clip(axis: str, extent: int, axes: int) -> tuple[Bound, Bound]:
    """Give the clip on an axis of a system of ``axes`` axes, as every rule carries it beside its declared bounds: a lower bound of zero and an upper bound one below the extent, both constants.

    >>> clip("k", 4, 3)
    (Bound(value=Affine(constant=0, terms=(0, 0, 0)), text='k >= 0'), Bound(value=Affine(constant=3, terms=(0, 0, 0)), text='k < 4'))
    """
    zero = (0,) * axes
    return Bound(Affine(0, zero), f"{axis} >= 0"), Bound(Affine(extent - 1, zero), f"{axis} < {extent}")


def undecided(value: Affine, names: str) -> str:
    """Spell why a condition orders no bound: its sign the bounding box leaves open, ``g >= 0 holds at some points of the bounding box and fails at others``."""
    return f"{value.spell(names)} >= 0 holds at some points of the bounding box and fails at others"


def constant(rule: Rule, axis: str, value: int) -> Bound:
    """Give the constant bound ``axis = value`` on a ruled domain, to serve as a lower or as an upper bound."""
    return Bound(Affine(value, (0,) * len(rule.loop_order)), f"{axis} = {value}")


def fixing(rule: Rule, coordinates: Mapping[str, int]) -> tuple[list[tuple[int, Bound]], list[tuple[int, Bound]]]:
    """Give the lower and the upper bounds that hold the named axes of a ruled domain at coordinates, as a chain, a step or a fibre needs."""
    lower: list[tuple[int, Bound]] = []
    upper: list[tuple[int, Bound]] = []
    for axis, value in coordinates.items():
        fix(lower, upper, rule, axis, value)
    return lower, upper


def fix(lower: list[tuple[int, Bound]], upper: list[tuple[int, Bound]], rule: Rule, axis: str, value: int) -> None:
    """Hold an axis of a ruled domain at a value in bounds being assembled, as a lower and as an upper bound."""
    position = rule.loop_order.index(axis)
    lower.append((position, constant(rule, axis, value)))
    upper.append((position, constant(rule, axis, value)))


def holding(rule: Rule, lower: Sequence[tuple[int, Bound]], upper: Sequence[tuple[int, Bound]]) -> Rule:
    """Give the rule with each further lower and upper bound added to its axis, as a chain, a step or a fibre holds axes at coordinates.

    >>> rule = parse_rule("C", "ijk", "ijk", {"i": 3, "j": 2, "k": 3}, (("k", (0, "i+1")),))
    >>> held = holding(rule, [(0, constant(rule, "i", 1))], [(0, constant(rule, "i", 1)), (2, constant(rule, "k", 0))])
    >>> held.intervals, [bound.text for bound in held.upper[2]]
    (((1, 1), (0, 1), (0, 0)), ['k < 3', 'k < i+1', 'k = 0'])
    """
    lows = [list(bounds) for bounds in rule.lower]
    highs = [list(bounds) for bounds in rule.upper]
    for position, bound in lower:
        lows[position].append(bound)
    for position, bound in upper:
        highs[position].append(bound)
    return _with_bounds(rule, lows, highs, rule.declared)


def _with_bounds(rule: Rule, lower: Sequence[Sequence[Bound]], upper: Sequence[Sequence[Bound]], declared: bool) -> Rule:
    """Give the rule over the same axes and extents with other bounds on them, its bounding intervals recomputed."""
    return Rule(rule.name, rule.loop_order, rule.extents, tuple(tuple(b) for b in lower), tuple(tuple(b) for b in upper), intervals(lower, upper, rule.extents), declared)


def held_at(rule: Rule, position: int, value: Affine) -> Rule:
    """Give the rule with the axis at ``position`` held at ``value``, a function of the axes outside it: every bound naming the axis is rewritten over ``value``, and the axis's own bounds give way to the hold.

    The caller has settled the axis's own bounds against ``value``
    already, as the first point of a section does case by case; the rule
    that remains decides the axes inside it.

    >>> rule = parse_rule("A", "kij", "kij", {"i": 3, "j": 3, "k": 3}, (("i", ("k+1", "I")), ("j", ("k+1", "J"))))
    >>> held = held_at(rule, 0, Affine(0, (0, 0, 0)))  # k held at 0: i and j run from 1.
    >>> [[bound.value.spell("kij") for bound in bounds] for bounds in held.lower], held.intervals
    ([['0'], ['0', '1'], ['0', '1']], ((0, 0), (1, 2), (1, 2)))
    >>> held_at(rule, 0, Affine(1, (1, 0, 0)))  # A value naming the held axis itself is refused.
    Traceback (most recent call last):
      ...
    ValueError: k is held at a function naming k
    """
    if value.terms[position]:
        raise ValueError(f"{rule.loop_order[position]} is held at a function naming {rule.loop_order[position]}")

    def rewritten(bound: Bound) -> Bound:
        """Rewrite one bound with the held axis's coordinate put in for it."""
        coefficient = bound.value.terms[position]
        if not coefficient:
            return bound
        terms = tuple(c + coefficient * v for c, v in zip(bound.value.terms, value.terms, strict=True))
        value_here = Affine(bound.value.constant + coefficient * value.constant, (*terms[:position], 0, *terms[position + 1:]))
        return Bound(value_here, bound.text)

    lower = [tuple(rewritten(bound) for bound in bounds) for bounds in rule.lower]
    upper = [tuple(rewritten(bound) for bound in bounds) for bounds in rule.upper]
    hold = Bound(value, f"{rule.loop_order[position]} = {value.spell(rule.loop_order)}")
    lower[position] = upper[position] = (hold,)
    return _with_bounds(rule, lower, upper, rule.declared)


def intervals(
    lower: Sequence[Sequence[Bound]], upper: Sequence[Sequence[Bound]], extents: Sequence[int],
) -> tuple[tuple[int, int], ...]:
    """Give per axis, in loop order, the least and greatest coordinate of the bounding box under inclusive bounds: by interval arithmetic over the axes outside, an over-estimate.

    >>> from deinsum._domain_rules import intervals
    >>> whole = lambda: Bound(Affine(4, (0, 0)), "")
    >>> intervals(((Bound(Affine(0, (0, 0)), ""),), (Bound(Affine(1, (1, 0)), ""),)), ((whole(),), (whole(),)), (5, 5))
    ((0, 4), (1, 4))
    """
    boxes = []
    for p, extent in enumerate(extents):
        least, greatest = 0, extent - 1
        # A bound names outer axes alone, so the axes inside the prefix keep their whole extent in the box it is read over.
        box = boxes + [(0, extents[inner] - 1) for inner in range(p, len(extents))]
        for bound in lower[p]:
            least = max(least, bound.value.over(box)[0])
        for bound in upper[p]:
            greatest = min(greatest, bound.value.over(box)[1])
        boxes.append((least, greatest))
    return tuple(boxes)


def _affine(bound, side: str, axis: str, name: str, loop: str, position: Mapping[str, int], extents: Mapping[str, int]) -> Affine:
    """Parse one declared bound into an affine function, refusing what the rule forbids and naming the rule."""
    where = f"the {side} bound of {axis} in {name}"
    if type(bound) is int:
        return Affine(bound, (0,) * len(loop))
    if not isinstance(bound, str):
        raise ValueError(f"a bound is an integer or a string of terms joined by + or -, not {bound!r}: {where}")
    if not bound:
        raise ValueError(f"a bound is a sum of terms joined by + or -, not the empty string: {where}")
    if any(character.isspace() for character in bound):
        raise ValueError(f"a bound admits no whitespace: {bound!r}, {where}")
    coefficients = [0] * len(loop)
    constant = 0
    index = 0
    sign = 1
    if bound[0] == "-":
        sign, index = -1, 1
    while True:
        if index == len(bound):
            raise ValueError(f"a term follows each + or - in a bound: {bound!r}, {where}")
        character = bound[index]
        if character in DIGITS:
            end = index
            while end < len(bound) and bound[end] in DIGITS:
                end += 1
            if end < len(bound) and (bound[end].isalpha() or bound[end] == "*"):
                raise ValueError(f"a bound carries no coefficient: {bound!r}, {where}, puts the number {bound[index:end]} on {bound[end:].lstrip('*')}")
            constant += sign * int(bound[index:end])
            index = end
        elif character.islower():
            if character not in position:
                raise ValueError(f"{bound!r}, {where}, names {character!r}, which is no axis of {name}: an extent is spelled in uppercase")
            if position[character] >= position[axis]:
                inner = "the bounded axis itself" if character == axis else f"an axis inner to {axis} in the loop order {loop}"
                raise ValueError(f"not a loop nest: {bound!r}, {where}, names {character}, {inner}")
            coefficients[position[character]] += sign
            index += 1
        elif character.isupper():
            if character.lower() not in extents:
                raise ValueError(f"{bound!r}, {where}, names the extent {character}, which the program does not bind")
            constant += sign * extents[character.lower()]
            index += 1
        else:
            raise ValueError(f"a bound joins its terms with + or - and admits no other character: {bound!r}, {where}")
        if index == len(bound):
            break
        if bound[index] not in "+-":
            raise ValueError(f"a bound joins its terms with + or - and admits no other character: {bound!r}, {where}")
        sign = 1 if bound[index] == "+" else -1
        index += 1
    return Affine(constant, tuple(coefficients))

