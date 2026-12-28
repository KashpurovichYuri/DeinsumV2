"""Project a ruled domain onto selected axes by eliminating the others, in exact integer arithmetic.

An access's image over a statement's domain is the projection of the domain
onto the axes the access selects. The projection is taken by elimination:
the selected axes' bounds, and any further conditions, become conditions
``g >= 0``; then each other axis is eliminated from the innermost outward,
its feasible set an interval between its greatest lower and its least upper
bound (its own, the clip and those the conditions naming it become),
non-empty exactly when each lower bound is at most each upper one, each
comparison a condition on the axes it names that rides outward. A condition
that holds over the domain's bounding box is dropped and one that fails
everywhere over it empties the projection; the rest, once only selected axes
remain, name selected axes alone or nothing and become bounds on the latest
axis each names. What remains is a ``Rule`` on the selected axes, which
``count`` counts. The same projection takes the intersection of the images of
several accesses of one array: ``concatenate`` builds one copy of each access's
statement's domain into one system over the array's coordinates, every
copy's bounds written in them, so that the copies select the same addresses. A condition that cannot be read as a bound on one axis raises
``NoFormula``, and the caller counts by enumeration instead. Only ``model``
imports this module, for an access's image and for the intersections of the
images of one array; it imports the counting module's reading of a condition
as a bound (``as_bound``) and its ``NoFormula``.

>>> from deinsum._domain_count import count
>>> from deinsum._domain_rules import parse_rule
>>> from deinsum._domain_image import concatenate, projection
>>> trmm = parse_rule("C", "ijk", "ijk", {"i": 1000, "j": 1000, "k": 1000}, (("k", (0, "i+1")),))
>>> count(projection(trmm, (0, 2))), count(projection(trmm, (1, 2))), count(projection(trmm, (0, 1)))  # A's triangle, B and C whole.
(500500, 1000000, 1000000)
>>> short = parse_rule("s", "ij", "ij", {"i": 6, "j": 6}, (("j", (0, "i-2")),))
>>> projection(short, (1,)).loop_order, count(projection(short, (1,)))  # b is read at j < i - 2 alone, so at j < 3.
(('j',), 3)
>>> projection(parse_rule("s", "i", "i", {"i": 2}, (("i", (5, "I")),)), ())  # An empty domain projects onto nothing.
"""

from collections.abc import Sequence
from ._domain_count import NoFormula, as_bound
from ._domain_rules import Affine, Bound, Rule, intervals


def projection(rule: Rule, selected: Sequence[int], conditions: Sequence[Affine] = (), name: str | None = None) -> Rule | None:
    """Project a ruled domain onto the axes at the selected positions, in their loop order, by eliminating every other axis from the innermost outward.

    Answer ``None`` where nothing remains. Each selected axis's bounds
    become conditions, with ``conditions`` beside them. Each other axis
    runs over the interval between its greatest lower and least upper
    bound, its own, the clip and those the conditions naming it become;
    the interval is non-empty exactly when each lower bound is at most
    each upper one, and each comparison is a condition on the axes it
    names. A condition that holds over the bounding box is dropped and one
    that fails everywhere over it empties the projection. What remains
    names selected axes alone or nothing: a bound on the latest axis it
    names, in a rule spelled under ``name`` where given. A condition whose
    sign the box leaves open and that is no bound on one axis raises
    ``NoFormula``.

    >>> from deinsum._domain_count import count
    >>> from deinsum._domain_rules import parse_rule
    >>> trmm = parse_rule("C", "ijk", "ijk", {"i": 4, "j": 3, "k": 4}, (("k", (0, "i+1")),))
    >>> a = projection(trmm, (2, 0))  # The axes come in loop order, whatever the order they are selected in.
    >>> a.loop_order, [tuple(b.text for b in bounds) for bounds in a.upper], count(a)
    (('i', 'k'), [('i < 4',), ('k < 4', 'k <= i')], 10)
    """
    if rule.empty:
        return None
    order = sorted(selected)
    ranks = {position: rank for rank, position in enumerate(order)}
    n = len(rule.loop_order)
    held: list[Affine] | None = list(conditions)
    for position in order:
        x = Affine(0, _unit(position, n))
        held += [x - bound.value for bound in rule.lower[position]]
        held += [bound.value - x for bound in rule.upper[position]]
    held = _settled(held, rule.intervals)
    for position in range(n - 1, -1, -1):
        if held is None:
            return None
        if position in ranks:
            continue
        lows = [Affine(0, (0,) * n), *(bound.value for bound in rule.lower[position])]
        highs = [Affine(rule.extents[position] - 1, (0,) * n), *(bound.value for bound in rule.upper[position])]
        kept = []
        for g in held:
            if not g.terms[position]:
                kept.append(g)
                continue
            read = as_bound(g, position, rule.loop_order)
            if read is None:
                raise NoFormula(_refusal(rule, g))
            (lows if read[0] else highs).append(read[1].value)
        carried = [high - low for low in dict.fromkeys(lows) for high in dict.fromkeys(highs)]
        held = _settled([*kept, *carried], rule.intervals)
    if held is None:
        return None
    axes = tuple(rule.loop_order[position] for position in order)
    extents = tuple(rule.extents[position] for position in order)
    zero = (0,) * len(order)
    lower = [[Bound(Affine(0, zero), f"{axis} >= 0")] for axis in axes]
    upper = [[Bound(Affine(extent - 1, zero), f"{axis} < {extent}")] for axis, extent in zip(axes, extents)]
    # The selected axes keep the bounding box the conditions were settled over, so that no condition dropped there is lost.
    for rank, position in enumerate(order):
        axis, extent, (least, greatest) = axes[rank], extents[rank], rule.intervals[position]
        if least > 0:
            lower[rank].append(Bound(Affine(least, zero), f"{axis} >= {least}"))
        if greatest < extent - 1:
            upper[rank].append(Bound(Affine(greatest, zero), f"{axis} <= {greatest}"))
    for g in held:
        latest = max((position for position, coefficient in enumerate(g.terms) if coefficient), default=-1)
        if latest < 0:
            continue  # A constant that holds.
        read = as_bound(g, latest, rule.loop_order)
        if read is None:
            raise NoFormula(_refusal(rule, g))
        value = Affine(read[1].value.constant, tuple(read[1].value.terms[position] for position in order))
        (lower if read[0] else upper)[ranks[latest]].append(Bound(value, read[1].text))
    lower = [tuple(bounds) for bounds in lower]
    upper = [tuple(bounds) for bounds in upper]
    return Rule(rule.name if name is None else name, axes, extents, tuple(lower), tuple(upper), intervals(lower, upper, extents), True)


def range_of(rule: Rule, position: int) -> range | None:
    """Give the coordinates the axis at ``position`` takes over a ruled domain, by projecting the domain onto that axis; ``None`` where no point exists.

    >>> from deinsum._domain_rules import parse_rule
    >>> short = parse_rule("s", "ij", "ij", {"i": 6, "j": 6}, (("j", (0, "i-2")),))
    >>> range_of(short, 1), range_of(short, 0), range_of(parse_rule("s", "i", "i", {"i": 2}, (("i", (5, "I")),)), 0)
    (range(0, 3), range(3, 6), None)
    """
    projected = projection(rule, (position,))
    if projected is None:
        return None
    (least, greatest), = projected.intervals
    return range(least, greatest + 1)


def concatenate(
    rules: Sequence[Rule], selections: Sequence[Sequence[int]], offsets: Sequence[Sequence[int]], shape: Sequence[int], name: str,
) -> tuple[Rule, list[Affine]]:
    """Build the system whose projection onto an array's coordinates counts the addresses in the intersection of several accesses' images of the array.

    ``selections`` and ``offsets`` give, per copy of a domain, the position
    in it of the axis each tensor dimension selects and the access's offset
    on that dimension, and ``shape`` the array's. The system's first axes
    are the array's coordinates, one per dimension, cut to the shape; each
    copy follows with the axes its access leaves free, its bounds written
    over the array's coordinates, less the offsets, where they named a
    selected axis, so that every copy selects the same address. Answer the
    system and the conditions, one per bound of a selected axis, that keep
    each copy's selected coordinates inside its domain; projecting the
    system onto the array's coordinates counts what the images share.

    >>> from deinsum._domain_count import count
    >>> from deinsum._domain_rules import parse_rule
    >>> trmm = parse_rule("C", "ijk", "ijk", {"i": 4, "j": 4, "k": 4}, (("k", (0, "i+1")),))
    >>> system, conditions = concatenate((trmm, trmm), ((0, 2), (2, 0)), ((0, 0), (0, 0)), (4, 4), "A")
    >>> system.loop_order, len(conditions)  # A[i,k] and A[k,i]: the array's two coordinates, then each copy's free axis j; twelve conditions, three per selected axis.
    (('A0', 'A1', 'j_1', 'j_2'), 12)
    >>> count(projection(system, (0, 1), conditions, "A"))  # The lower and the upper triangle share the diagonal: four addresses.
    4
    """
    rank = len(shape)
    placements: list[list[int | None]] = []  # Per copy, the system's position of each of its axes; None for a selected one, which the array's coordinate stands for.
    total = rank
    for rule, selection in zip(rules, selections):
        placement: list[int | None] = []
        for position in range(len(rule.loop_order)):
            if position in selection:
                placement.append(None)
            else:
                placement.append(total)
                total += 1
        placements.append(placement)

    def placed(value: Affine, copy: int) -> Affine:
        """Write a function of one copy's axes over the system's, a selected coordinate standing for the array's less the offset."""
        terms = [0] * total
        constant = value.constant
        for position, coefficient in enumerate(value.terms):
            if not coefficient:
                continue
            if placements[copy][position] is None:
                dimension = selections[copy].index(position)
                terms[dimension] += coefficient
                constant -= coefficient * offsets[copy][dimension]
            else:
                terms[placements[copy][position]] = coefficient
        return Affine(constant, tuple(terms))

    names = [f"{name}{dimension}" for dimension in range(rank)]
    extents = list(shape)
    lower = [[Bound(Affine(0, _unit(dimension, total)), f"{names[dimension]} >= 0")] for dimension in range(rank)]
    upper = [[Bound(Affine(extent - 1, _unit(dimension, total)), f"{names[dimension]} < {extent}")] for dimension, extent in enumerate(shape)]
    conditions: list[Affine] = []
    for copy, rule in enumerate(rules):
        suffix = f"_{copy + 1}" if len(rules) > 1 else ""
        for position, axis in enumerate(rule.loop_order):
            if placements[copy][position] is not None:
                names.append(axis + suffix)
                extents.append(rule.extents[position])
                lower.append(tuple(Bound(placed(bound.value, copy), bound.text) for bound in rule.lower[position]))
                upper.append(tuple(Bound(placed(bound.value, copy), bound.text) for bound in rule.upper[position]))
            else:
                coordinate = Affine(-offsets[copy][selections[copy].index(position)], _unit(selections[copy].index(position), total))
                conditions += [coordinate - placed(bound.value, copy) for bound in rule.lower[position]]
                conditions += [placed(bound.value, copy) - coordinate for bound in rule.upper[position]]
    system = Rule(name, tuple(names), tuple(extents), tuple(lower), tuple(upper), intervals(lower, upper, extents), True)
    return system, conditions


def _unit(position: int, n: int) -> tuple[int, ...]:
    """Give the coefficient vector of the axis at ``position`` among ``n``."""
    return tuple(int(p == position) for p in range(n))


def _settled(conditions: Sequence[Affine], box: Sequence[tuple[int, int]]) -> list[Affine] | None:
    """Drop the conditions that hold everywhere over the box and answer ``None`` where one fails everywhere over it; keep each of the rest once."""
    kept = []
    for g in dict.fromkeys(conditions):
        least, greatest = g.over(box)
        if least >= 0:
            continue
        if greatest < 0:
            return None
        kept.append(g)
    return kept


def _refusal(rule: Rule, condition: Affine) -> str:
    """Name a condition whose sign the bounding box leaves open and that is no bound on one axis."""
    return (f"cannot project {rule.name} onto its selected axes: {condition.spell(rule.loop_order)} >= 0 holds at some points of the "
            "bounding box and fails at others, and is no bound on one axis")
