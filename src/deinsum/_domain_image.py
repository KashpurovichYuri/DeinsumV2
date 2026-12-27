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
several accesses of one array: ``copies`` builds one copy of each access's
statement's domain into one system, names each copy's axes apart and gives
as conditions the equalities that make the copies agree in array
coordinates. A condition that cannot be read as a bound on one axis raises
``ValueError``, and the caller counts by enumeration instead. Only ``model``
imports this module.

>>> from deinsum._domain_count import count
>>> from deinsum._domain_rules import parse_rule
>>> from deinsum._domain_image import copies, projection
>>> trmm = parse_rule("C", "ijk", "ijk", {"i": 1000, "j": 1000, "k": 1000}, (("k", (0, "i+1")),))
>>> count(projection(trmm, (0, 2))), count(projection(trmm, (1, 2))), count(projection(trmm, (0, 1)))  # A's triangle, B and C whole.
(500500, 1000000, 1000000)
>>> short = parse_rule("s", "ij", "ij", {"i": 6, "j": 6}, (("j", (0, "i-2")),))
>>> projection(short, (1,)).axes, count(projection(short, (1,)))  # b is read at j < i - 2 alone, so at j < 3.
(('j',), 3)
>>> projection(parse_rule("s", "i", "i", {"i": 2}, (("i", (5, "I")),)), ())  # An empty domain projects onto nothing.
"""

from collections.abc import Sequence
from itertools import combinations

from ._domain_count import as_bound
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
    ``ValueError``.

    >>> from deinsum._domain_count import count
    >>> from deinsum._domain_rules import parse_rule
    >>> trmm = parse_rule("C", "ijk", "ijk", {"i": 4, "j": 3, "k": 4}, (("k", (0, "i+1")),))
    >>> a = projection(trmm, (2, 0))  # The axes come in loop order, whatever the order they are selected in.
    >>> a.axes, [tuple(b.text for b in bounds) for bounds in a.upper], count(a)
    (('i', 'k'), [('i < 4',), ('k < 4', 'k <= i')], 10)
    """
    order = sorted(selected)
    ranks = {position: rank for rank, position in enumerate(order)}
    n = len(rule.axes)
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
            read = as_bound(g, position, rule.axes)
            if read is None:
                raise ValueError(_refusal(rule, g))
            (lows if read[0] else highs).append(read[1].value)
        carried = [high - low for low in dict.fromkeys(lows) for high in dict.fromkeys(highs)]
        held = _settled([*kept, *carried], rule.intervals)
    if held is None:
        return None
    axes = tuple(rule.axes[position] for position in order)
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
        read = as_bound(g, latest, rule.axes)
        if read is None:
            raise ValueError(_refusal(rule, g))
        value = Affine(read[1].value.constant, tuple(read[1].value.terms[position] for position in order))
        (lower if read[0] else upper)[ranks[latest]].append(Bound(value, read[1].text))
    lower = [tuple(bounds) for bounds in lower]
    upper = [tuple(bounds) for bounds in upper]
    return Rule(rule.name if name is None else name, axes, extents, tuple(lower), tuple(upper), intervals(lower, upper, extents), True)


def copies(
    rules: Sequence[Rule], selections: Sequence[Sequence[int]], offsets: Sequence[Sequence[int]], name: str,
) -> tuple[Rule, list[int], list[Affine]]:
    """Concatenate one copy of each domain into one system, naming each copy's axes apart, and equate the copies' selected coordinates in array coordinates.

    ``selections`` and ``offsets`` give, per copy, the position in its
    domain of the axis each tensor dimension selects, and the access's
    offset on that dimension. The copies' axes follow one another in the
    system, each named for its copy where there are several, and a copy's
    bounds keep their axes. Answer the system, the selected positions in
    loop order and the conditions that make every pair of copies agree in
    array coordinates, each equality as the condition ``g >= 0`` and its
    negation; projecting the system onto the selected positions counts the
    addresses the accesses' images share.

    >>> from deinsum._domain_count import count
    >>> from deinsum._domain_rules import parse_rule
    >>> trmm = parse_rule("C", "ijk", "ijk", {"i": 4, "j": 4, "k": 4}, (("k", (0, "i+1")),))
    >>> system, selected, conditions = copies((trmm, trmm), ((0, 2), (2, 0)), ((0, 0), (0, 0)), "A")
    >>> system.axes, selected, len(conditions)  # A[i,k] and A[k,i], two copies of the triangular domain.
    (('i_1', 'j_1', 'k_1', 'i_2', 'j_2', 'k_2'), [0, 2, 3, 5], 4)
    >>> projected = projection(system, selected, conditions, "A")
    >>> count(projected)  # The lower and the upper triangle share the diagonal: four addresses.
    4
    """
    starts = [0]
    for rule in rules[:-1]:
        starts.append(starts[-1] + len(rule.axes))
    total = starts[-1] + len(rules[-1].axes)
    names: list[str] = []
    extents: list[int] = []
    lower: list[tuple[Bound, ...]] = []
    upper: list[tuple[Bound, ...]] = []
    boxes: list[tuple[int, int]] = []
    selected: list[int] = []
    for copy, (rule, start) in enumerate(zip(rules, starts)):
        suffix = f"_{copy + 1}" if len(rules) > 1 else ""
        names += [axis + suffix for axis in rule.axes]
        extents += rule.extents
        lower += [tuple(Bound(_widened(bound.value, start, total), bound.text) for bound in bounds) for bounds in rule.lower]
        upper += [tuple(Bound(_widened(bound.value, start, total), bound.text) for bound in bounds) for bounds in rule.upper]
        boxes += rule.intervals
        selected += [start + position for position in selections[copy]]
    conditions: list[Affine] = []
    for a, b in combinations(range(len(rules)), 2):
        for position_a, offset_a, position_b, offset_b in zip(selections[a], offsets[a], selections[b], offsets[b]):
            terms = [0] * total
            terms[starts[a] + position_a] = 1
            terms[starts[b] + position_b] = -1
            equal = Affine(offset_a - offset_b, tuple(terms))
            conditions += [equal, -equal]
    system = Rule(name, tuple(names), tuple(extents), tuple(lower), tuple(upper), tuple(boxes), True)
    return system, sorted(selected), conditions


def _widened(value: Affine, start: int, total: int) -> Affine:
    """Place a function of one copy's axes among ``total`` axes, starting at ``start``."""
    return Affine(value.constant, (0,) * start + value.terms + (0,) * (total - start - len(value.terms)))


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
    return (f"cannot project {rule.name} onto its selected axes: {condition.spell(rule.axes)} >= 0 holds at some points of the "
            "bounding box and fails at others, and is no bound on one axis")
