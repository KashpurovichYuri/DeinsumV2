"""Turn proposed orders into explicit memory moves, and replay named candidates under a recomputation rule."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, product
from typing import TypeVar

from .model import Move, Point, Program, Word
from .replay import Replay, Rule, Values, _replay_with_permissions, replay, resolve_rule

Parameter = TypeVar("Parameter")


def _touched_after(program: Program, groups: Sequence[Sequence[Point]]) -> list[dict[Word, str | None]]:
    """Find how a word is first touched after the group in which it is released.

    ``"read"`` is an operand or the accumulator of a later step, ``"fresh"``
    the free zero of a first step and ``None`` no further touch.
    """
    following: dict[Word, str | None] = {}
    after = []
    for group in reversed(groups):
        released: dict[Word, str | None] = {}
        for point in reversed(group):
            left, right, dest = program.words(point)
            kinds = {left: "read", right: "read"}
            kinds.setdefault(dest, "fresh" if program.reduction_step(point) == 0 else "read")
            for word, kind in kinds.items():
                if word not in released:
                    released[word] = following.get(word)
                following[word] = kind
        after.append(released)
    after.reverse()
    return after


def emit_moves_for_grouped_updates(
    program: Program, groups: Iterable[Iterable[Point]], preload: Iterable[Word] = (),
    *, recomputation: Rule = True, hold: Mapping[str, str] | None = None,
) -> Iterator[Move | Point]:
    """Use each group's words from first to last touch; release them before the next group.

    The caller supplies a complete legal order split into consecutive groups.
    A word stays resident from its first to its last touch in a group. At a
    split, store an output, a word that a later group reads, or a protected
    word with any later touch; an intermediate that ``recomputation`` permits
    and that a later group only defines again is dropped unsaved. Optional
    first-group input preloads can increase peak. Permissions are fixed at
    the call; the groups are consumed when the returned trace is iterated.
    Replay independently checks the generated moves, order and capacity.

    ``hold`` narrows residency inside a group with one span per tensor: a
    word of a named tensor is released after a use once its next use in the
    group differs in an axis of the span, and loaded again there. A tensor
    that is not named keeps the first-to-last-touch rule, so ``hold=None``
    gives the same trace as before this keyword existed.

    >>> from deinsum import fusion
    >>> p = fusion(1, 1, 1)
    >>> trace = list(emit_moves_for_grouped_updates(p, [p.points("h"), p.points("y")]))
    >>> [x.action for x in trace if isinstance(x, Move) and x.word.array == "h"]
    ['store', 'drop', 'load', 'drop']
    >>> q = fusion(1, 2, 2)
    >>> order = [point for name in ("h", "y") for point in q.points(name)]
    >>> def v_moves(**options):
    ...     return [(op.action, *op.word.indices) for op in emit_moves_for_grouped_updates(q, [order], **options)
    ...             if isinstance(op, Move) and op.word.array == "v"]
    >>> v_moves()  # v[0] is read at k=0 of both j, so it stays until the second.
    [('load', 0), ('load', 1), ('drop', 0), ('drop', 1)]
    >>> v_moves(hold={"v": "j"})  # The next use is at another j: release, then load again.
    [('load', 0), ('drop', 0), ('load', 1), ('drop', 1), ('load', 0), ('drop', 0), ('load', 1), ('drop', 1)]
    """
    permitted = resolve_rule(program, recomputation)
    return _emit_groups(program, groups, preload, permitted, hold)


def _emit_groups(
    program: Program, groups: Iterable[Iterable[Point]], preload: Iterable[Word],
    permitted: frozenset[str], hold: Mapping[str, str] | None,
) -> Iterator[Move | Point]:
    """Emit moves for the grouped order using the permissions in force when it was supplied."""
    groups = [tuple(group) for group in groups]
    spans = _check_hold(program, hold)
    touches = [Counter(w for point in group for w in program.words(point)) for group in groups]
    after = _touched_after(program, groups)
    within = _uses_within(program, groups, spans) if spans else [None] * len(groups)
    resident = set()
    dirty = set()
    for w in preload:
        if w.array not in program.inputs or not touches or w not in touches[0] or w in resident:
            raise ValueError("preload requires a distinct input used in the first group")
        yield Move("load", w)
        resident.add(w)
    for group, remaining, later, uses in zip(groups, touches, after, within):
        for position, point in enumerate(group):
            left, right, dest = program.words(point)
            needs = [left, right]
            if point != program.producer(dest, 0):
                needs.append(dest)
            for w in needs:
                if w not in resident:
                    yield Move("load", w)
                    resident.add(w)
            yield point
            resident.add(dest)
            dirty.add(dest)
            for w in (left, right, dest):
                remaining[w] -= 1
                if remaining[w] == 0:
                    wanted = (w.array in program.outputs or later[w] == "read"
                              or (later[w] is not None and w.array not in permitted))
                    if w in dirty and wanted:
                        yield Move("store", w)
                    yield Move("drop", w)
                    resident.remove(w)
                    dirty.discard(w)
            for w in dict.fromkeys((left, right, dest)):
                if w in resident and w.array in spans and not _within_span(uses[w], position):
                    if w in dirty and uses[w][_position(uses[w], position) + 1][2] == "read":
                        yield Move("store", w)
                    yield Move("drop", w)
                    resident.remove(w)
                    dirty.discard(w)


def _check_hold(program: Program, hold: Mapping[str, str] | None) -> dict[str, str]:
    """Check that each span names a declared tensor and axes of the declaration."""
    if hold is None:
        return {}
    for name, axes in hold.items():
        if name not in program.tensors or not isinstance(axes, str) or not set(axes) <= program.extents.keys():
            raise ValueError(f"expected a span of declared axes for a declared tensor, not {name!r}: {axes!r}")
    return dict(hold)


def _uses_within(program: Program, groups: Sequence[Sequence[Point]], spans: Mapping[str, str]) -> list[dict[Word, list]]:
    """List, per group, each use of a spanned word as its position, its span's coordinates and its kind."""
    uses = []
    for group in groups:
        here = defaultdict(list)
        for position, point in enumerate(group):
            left, right, dest = program.words(point)
            kinds = {left: "read", right: "read"}
            kinds.setdefault(dest, "fresh" if program.reduction_step(point) == 0 else "read")
            for word, kind in kinds.items():
                axes = spans.get(word.array)
                if axes:
                    coordinates = dict(zip(program.axes[point.statement], point.indices, strict=True))
                    if not set(axes) <= coordinates.keys():
                        raise ValueError(f"span {axes!r} of {word.array} names an axis that statement {point.statement!r} does not have")
                    here[word].append((position, {axis: coordinates[axis] for axis in axes}, kind))
        uses.append(here)
    return uses


def _position(uses: Sequence[tuple], position: int) -> int:
    """Find the index of the use at one position of the group."""
    return [use[0] for use in uses].index(position)


def _within_span(uses: Sequence[tuple], position: int) -> bool:
    """Report whether the use after one position keeps every axis of the span."""
    n = _position(uses, position) + 1
    return n == len(uses) or uses[n][1] == uses[n - 1][1]


def box_updates(
    program: Program, name: str, box: Mapping[str, Iterable[int]], *, within_step: str | None = None,
) -> Iterator[Point]:
    """Yield a statement's updates inside a clipped box of its free axes, one reduction step at a time.

    ``box`` gives the indices of each free axis; those outside the extent are
    dropped, so a box may start anywhere and overrun an edge. The steps follow
    the declared reduction order, and within a step the free axes nest in
    ``within_step``, outermost first (the declared order by default). Every
    output word receives its steps in order, so the result is a legal order
    wherever the box lies. Only points are yielded: pass them to
    ``emit_moves_for_grouped_updates`` for the moves.

    >>> from deinsum import mttkrp
    >>> p = mttkrp(2, 2, 2, 2)
    >>> [q.indices for q in box_updates(p, "u", {"i": range(1, 3), "l": range(0, 4)})]
    [(1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 1, 0), (1, 0, 1, 1), (1, 1, 0, 0), (1, 1, 0, 1), (1, 1, 1, 0), (1, 1, 1, 1)]
    """
    if name not in program.statements:
        raise ValueError(f"unknown statement {name!r}")
    statement = program.statements[name]
    free = [axis for axis in program.axes[name] if axis not in statement.reduction]
    if set(box) != set(free):
        raise ValueError(f"expected a box over the free axes {''.join(free)!r} of {name}")
    order = free if within_step is None else list(within_step)
    if sorted(order) != sorted(free):
        raise ValueError(f"expected a permutation of the free axes {''.join(free)!r} of {name}")
    indices = [tuple(_inside(box[axis], program.extents[axis], axis)) for axis in order]
    for step in range(program.reduction_lengths[name]):
        for values in product(*indices):
            coordinates = dict(zip(order, values, strict=True))
            yield program.producer(Word(name, tuple(coordinates[axis] for axis in statement.output.axes)), step)


def _inside(values: Iterable[int], extent: int, axis: str) -> Iterator[int]:
    """Keep the integral indices of a box axis that lie inside an extent."""
    for index in values:
        if type(index) is not int:
            raise ValueError(f"expected integer indices for axis {axis!r}")
        if 0 <= index < extent:
            yield index


def schedule_in_statement_order(program: Program, *, release_between_statements: bool = False) -> Iterator[Move | Point]:
    """Finish each statement in order, retaining live words unless release is requested.

    Each statement runs in its default legal loop order. A release stores dirty
    words still needed later. Replay checks the resulting peak.

    >>> from deinsum import fusion
    >>> p = fusion(1, 1, 1)
    >>> data = {"T": [[[2]]], "v": [3], "w": [5]}
    >>> [replay(p, data, 4, schedule_in_statement_order(p, release_between_statements=r)).traffic
    ...  for r in (False, True)]
    [4, 6]
    """
    groups = [program.points(name) for name in program.statements]
    if release_between_statements:
        return emit_moves_for_grouped_updates(program, groups)
    return emit_moves_for_grouped_updates(program, [chain.from_iterable(groups)])


@dataclass(frozen=True)
class StatementOrder:
    """Visit each statement in turn in its default legal loop order, as one candidate order.

    Its memory moves do not depend on the recomputation rule: a later
    statement reads what an earlier one made, so the emitter stores it at
    the split under every rule.

    >>> from deinsum import fusion
    >>> p = fusion(1, 1, 1)
    >>> release, retain = StatementOrder(release=True), StatementOrder(release=False)
    >>> release.label, retain.label
    ('statement order, store and release', 'statement order, retain intermediates')
    >>> [op.action for op in release.trace(p) if isinstance(op, Move) and op.word.array == "h"]
    ['store', 'drop', 'load', 'drop']
    >>> [op.action for op in retain.trace(p) if isinstance(op, Move) and op.word.array == "h"]
    ['drop']
    """

    release: bool

    @property
    def label(self) -> str:
        """Name the order as the candidate tables do."""
        return "statement order, store and release" if self.release else "statement order, retain intermediates"

    def trace(self, program: Program) -> Iterator[Move | Point]:
        """Make a fresh trace of this order."""
        return schedule_in_statement_order(program, release_between_statements=self.release)


# Largest side of the boxes the candidate family tries around the reference tile, in any axis.
BOX_SIDE = 4


@dataclass(frozen=True)
class BoxOrder:
    """Visit one statement's updates box by box over its free axes, streaming the reduction steps, as one candidate order.

    Boxes tile the free axes from zero in steps of ``sides``, one per free
    axis, and are clipped at the extents. Each box is one group of the
    emitter, visited reduction step by reduction step in the declared order,
    so every output word receives its steps in order and the order is legal
    wherever a box lies. The other statements run in statement order around
    the boxes, one group each, so an intermediate the boxed statement reads
    is stored and loaded back. The memory moves do not depend on the rule.

    >>> from deinsum import gemm, replay
    >>> p = gemm(2, 3, 2)
    >>> order = BoxOrder("C", {"i": 1, "j": 2})
    >>> order.label
    'C in boxes of i by 1, j by 2'
    >>> replay(p, {"A": [[1, 2], [3, 4]], "B": [[5, 6, 7], [8, 9, 10]]}, 6, order.trace(p))
    Replay(outputs={'C': [[21, 24, 27], [47, 54, 61]]}, reads=20, writes=6, peak=4, updates=12)
    >>> BoxOrder("C", {"i": 0, "j": 2})
    Traceback (most recent call last):
        ...
    ValueError: box sides are positive integers, one per free axis of the statement
    """

    statement: str
    sides: Mapping[str, int]

    def __post_init__(self) -> None:
        """Check that the sides are positive integers over at least one axis."""
        if not self.sides or any(type(side) is not int or side < 1 for side in self.sides.values()):
            raise ValueError("box sides are positive integers, one per free axis of the statement")

    @property
    def label(self) -> str:
        """Name the order by its statement and its side lengths."""
        return f"{self.statement} in boxes of " + ", ".join(f"{axis} by {side}" for axis, side in self.sides.items())

    def trace(self, program: Program) -> Iterator[Move | Point]:
        """Make a fresh trace: the other statements in statement order, the boxed statement box by clipped box."""
        if self.statement not in program.statements:
            raise ValueError(f"unknown statement {self.statement!r}; the program declares {tuple(program.statements)}")
        names = tuple(program.statements)
        position = names.index(self.statement)
        groups = [program.points(name) for name in names[:position]]
        groups += list(self.boxes(program))
        groups += [program.points(name) for name in names[position + 1:]]
        return emit_moves_for_grouped_updates(program, groups)

    def boxes(self, program: Program) -> Iterator[tuple[Point, ...]]:
        """Yield each clipped box's updates, tiling the free axes from zero in steps of the sides."""
        statement = program.statements[self.statement]
        free = [axis for axis in program.axes[self.statement] if axis not in statement.reduction]
        if set(self.sides) != set(free):
            raise ValueError(f"expected a box over the free axes {''.join(free)!r} of {self.statement}")
        for starts in product(*(range(0, program.extents[axis], self.sides[axis]) for axis in free)):
            box = {axis: range(start, start + self.sides[axis]) for axis, start in zip(free, starts, strict=True)}
            yield tuple(box_updates(program, self.statement, box))


# The strategies a report can offer, and the orders every declaration supports, in tie-breaking order.
STRATEGIES = ("reuse", "recompute")
STATEMENT_ORDERS = (StatementOrder(release=True), StatementOrder(release=False))
Order = StatementOrder | BoxOrder


def box_sides(program: Program, name: str, reference: Mapping[str, int] | None = None) -> dict[str, tuple[int, ...]]:
    """List the side lengths each free axis of a statement tries: one to ``BOX_SIDE``, capped at the extent, with the reference side.

    The reference tile's side on an axis and its two neighbours are added,
    so the integer box nearest the continuous reference is always a
    candidate and the family stays finite and documented.

    >>> from deinsum import gemm
    >>> box_sides(gemm(3, 5, 2), "C", {"i": 2, "j": 7})
    {'i': (1, 2, 3), 'j': (1, 2, 3, 4)}
    >>> box_sides(gemm(9, 9, 2), "C", {"i": 6, "j": 1})
    {'i': (1, 2, 3, 4, 5, 6, 7), 'j': (1, 2, 3, 4)}
    """
    statement = program.statements.get(name)
    if statement is None:
        raise ValueError(f"unknown statement {name!r}; the program declares {tuple(program.statements)}")
    sides = {}
    for axis in (axis for axis in program.axes[name] if axis not in statement.reduction):
        extent = program.extents[axis]
        tried = set(range(1, min(BOX_SIDE, extent) + 1))
        if reference is not None and axis in reference:
            tried |= {side for side in (reference[axis] - 1, reference[axis], reference[axis] + 1) if 1 <= side <= extent}
        sides[axis] = tuple(sorted(tried))
    return sides


def candidate_orders(program: Program, strategy: str, tiles: Mapping[str, BoxOrder] | None = None) -> tuple[Order, ...]:
    """List the candidate orders a strategy tries, in the order that breaks ties.

    Both strategies start from statement order: released between statements,
    the fallback that needs the least fast memory, then retained. Then each
    statement with a reduction is visited box by box over its free axes with
    every combination of the side lengths ``box_sides`` lists, near the
    reference tile ``tiles`` gives for it when one was derived, in ascending
    sides and declared statement order. A statement without a reduction, or
    without a free axis, has nothing to stream inside a box and gets none.
    A tie between candidates goes to the earlier order.

    >>> from deinsum import gemm
    >>> p = gemm(8, 8, 8)
    >>> orders = candidate_orders(p, "reuse", {"C": BoxOrder("C", {"i": 2, "j": 2})})
    >>> [order.label for order in orders][:4]
    ['statement order, store and release', 'statement order, retain intermediates', 'C in boxes of i by 1, j by 1', 'C in boxes of i by 1, j by 2']
    >>> candidate_orders(p, "spill")
    Traceback (most recent call last):
        ...
    ValueError: unknown strategy 'spill'; the candidates are ('reuse', 'recompute')
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; the candidates are {STRATEGIES}")
    reference = tiles or {}
    orders: list[Order] = list(STATEMENT_ORDERS)
    for name, statement in program.statements.items():
        sides = box_sides(program, name, reference[name].sides if name in reference else None) if statement.reduction else {}
        if sides:  # A statement needs both a reduction to stream and a free axis to tile.
            for lengths in product(*sides.values()):
                orders.append(BoxOrder(name, dict(zip(sides, lengths, strict=True))))
    return tuple(orders)


def best_feasible_candidate_by_replay(
    program: Program, inputs: Mapping[str, Values] | None, capacity: int,
    candidates: Iterable[tuple[Parameter, Iterable[Move | Point]]],
    *, recomputation: Rule = True,
) -> tuple[Parameter, Replay] | None:
    """Choose the least-traffic feasible trace among the supplied finite candidates.

    Capacity and traffic are in scalar words. Replay each entire trace under
    one snapshot of ``recomputation``; pass ``None`` for ``inputs`` to count
    without values. An illegal trace raises ValueError
    even when it would exceed the requested capacity. Prefer lower
    peak on a traffic tie and fewer executed updates on a peak tie, which
    permission to repeat work makes possible; then the first candidate. Return
    None if none fits. The parameter identifies the reproducible trace.

    >>> from deinsum import fusion, consume_each_h
    >>> p = fusion(2, 2, 2)
    >>> data = {"T": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "v": [2, -1], "w": [3, -2]}
    >>> separate = schedule_in_statement_order(p, release_between_statements=True)
    >>> best_feasible_candidate_by_replay(p, data, 4, [("materialized", separate), ("fused", consume_each_h(p))])
    ('materialized', Replay(outputs={'y': [-4, 0]}, reads=16, writes=6, peak=4, updates=12))
    """
    return least_cost((parameter, result) for parameter, result in _measure_candidates(program, inputs, capacity, candidates, recomputation)
                      if result is not None)


def least_cost(measured: Iterable[tuple[Parameter, Replay]]) -> tuple[Parameter, Replay] | None:
    """Pick the measured candidate of least traffic, then peak, then executed updates, then supplied order.

    >>> from deinsum import fusion
    >>> p = fusion(1, 1, 1)
    >>> stored = schedule_in_statement_order(p, release_between_statements=True)
    >>> measured = replay_candidates(p, None, 4, [("stored", stored), ("retained", schedule_in_statement_order(p))])
    >>> label, run = least_cost([(label, run) for label, run in measured if run is not None])
    >>> label, run.traffic
    ('retained', 4)
    >>> least_cost([])
    """
    best = min(enumerate(measured), key=lambda pair: (*pair[1][1].cost, pair[0]), default=None)
    return None if best is None else best[1]


def replay_candidates(
    program: Program, inputs: Mapping[str, Values] | None, capacity: int,
    candidates: Iterable[tuple[Parameter, Iterable[Move | Point]]], *, recomputation: Rule = True,
) -> list[tuple[Parameter, Replay | None]]:
    """Replay every named candidate at one capacity, reporting None where it does not fit.

    A candidate whose peak exceeds ``capacity`` gives ``None`` beside its
    parameter: replayed at a larger capacity, it has a cost, but not at this
    one. Every candidate is replayed under the same snapshot of the rule;
    pass ``None`` for ``inputs`` to count without values.
    An illegal trace raises ValueError as ``replay`` does.

    >>> from deinsum import fusion, consume_each_h
    >>> p = fusion(2, 2, 2)
    >>> data = {"T": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "v": [2, -1], "w": [3, -2]}
    >>> stored = schedule_in_statement_order(p, release_between_statements=True)
    >>> replay_candidates(p, data, 4, [("fused", consume_each_h(p)), ("stored", stored)])
    [('fused', None), ('stored', Replay(outputs={'y': [-4, 0]}, reads=16, writes=6, peak=4, updates=12))]
    >>> replay_candidates(p, None, 4, [("stored", schedule_in_statement_order(p, release_between_statements=True))])
    [('stored', Replay(outputs=None, reads=16, writes=6, peak=4, updates=12))]
    """
    return list(_measure_candidates(program, inputs, capacity, candidates, recomputation))


def _measure_candidates(
    program: Program, inputs: Mapping[str, Values] | None, capacity: int,
    candidates: Iterable[tuple[Parameter, Iterable[Move | Point]]], rule: Rule,
) -> Iterator[tuple[Parameter, Replay | None]]:
    """Yield each candidate's replay or a capacity miss under one snapshot of the supplied rule."""
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative number of scalar words")
    permitted = resolve_rule(program, rule)
    for parameter, trace in candidates:
        # Replay to completion even if the requested capacity is exceeded: an illegal suffix is still an error.
        result = _replay_with_permissions(program, inputs, program.total_words, trace, permitted)
        yield parameter, result if result.peak <= capacity else None
