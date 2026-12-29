"""Turn proposed orders into explicit memory moves, and replay named candidates under a recomputation rule."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain, combinations, product
from math import prod
from typing import TypeVar

from .graphs import candidate_groups, symbolic_graph
from .model import Move, Point, Program, Word
from .replay import Replay, Rule, Values, _replay_with_permissions, replay, resolve_rule

Parameter = TypeVar("Parameter")


def _touches(program: Program, point: Point) -> dict[Word, str]:
    """Map each distinct word an update touches to how it is touched: ``"read"`` a value the update needs resident, ``"fresh"`` the free zero of a fresh result's first step.

    The operands are read, a listed output included, except at the first step
    of a fresh result, where its read is the free zero and the update creates
    the word. An update of an assignment creates its output at every point; an
    update of a statement that accumulates creates it at the first step of a
    fresh result, and reads it at any step but the first, or at the first
    step of a statement that updates its array in place.
    """
    statement = program.statements[point.statement]
    step = program.reduction_step(point)
    updated = program.updates_in_place(point.statement)
    fresh = not step and not updated
    kinds: dict[Word, str] = {}
    words = program.words(point)
    for access, word in zip(statement.operands, words[:-1], strict=True):
        kinds[word] = "fresh" if statement.accumulates and access == statement.output and fresh else "read"
    kinds.setdefault(words[-1], "fresh" if not statement.accumulates or fresh else "read")
    return kinds


def _touched_after(program: Program, groups: Sequence[Sequence[Point]]) -> list[dict[Word, str | None]]:
    """Find how a word is first touched after the group in which it is released.

    ``"read"`` is a touch that needs its value, ``"fresh"`` the free zero of a
    fresh result's first step and ``None`` no further touch.
    """
    following: dict[Word, str | None] = {}
    after = []
    for group in reversed(groups):
        released: dict[Word, str | None] = {}
        for point in reversed(group):
            for word, kind in _touches(program, point).items():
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
    Each operand of an update is loaded at its first touch in the group;
    where the statement accumulates, the first step of a statement that
    updates its array in place reads its accumulator, the array's input
    value, so the emitter loads it there unless an earlier read of the
    group left it resident. The free zero a
    fresh result starts at is never loaded, whether the statement creates it
    or reads it through a listed output.

    ``hold`` narrows residency inside a group with one span per tensor: a
    word of a named tensor is released after a use once its next use in the
    group differs in an axis of the span, and loaded again there. A tensor
    that is not named keeps the first-to-last-touch rule, so ``hold=None``
    gives the same trace as before this keyword existed, and so does the
    empty span ``""``, which no use can leave.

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
    >>> v_moves(hold={"v": ""}) == v_moves()  # The empty span narrows nothing.
    True
    >>> from deinsum import Access, Program, Statement
    >>> update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
    >>> p = Program({"i": 2, "j": 2}, [update], ("A",), in_place=("A",))
    >>> replay(p, {"u": [1, 2], "v": [3, 4], "A": [[1, 1], [1, 1]]}, 4, emit_moves_for_grouped_updates(p, [p.points("A")]))
    Replay(outputs={'A': [[4, 5], [7, 9]]}, reads=8, writes=4, peak=4, updates=4)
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
            words = program.words(point)
            dest = words[-1]
            # A word whose value the update reads is loaded at its first touch in the group; the free zero of a
            # fresh result's first step needs no load, the update creating the word.
            for word, kind in _touches(program, point).items():
                if kind == "read" and word not in resident:
                    yield Move("load", word)
                    resident.add(word)
            yield point
            resident.add(dest)
            dirty.add(dest)
            for w in words:  # Once per touch, so a word read twice in one update is released after both.
                remaining[w] -= 1
                if remaining[w] == 0:
                    wanted = (w.array in program.outputs or later[w] == "read"
                              or (later[w] is not None and w.array not in permitted))
                    if w in dirty and wanted:
                        yield Move("store", w)
                    yield Move("drop", w)
                    resident.remove(w)
                    dirty.discard(w)
            for w in dict.fromkeys(words):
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
            for word, kind in _touches(program, point).items():
                axes = spans.get(word.array)
                if axes is not None:  # The empty span records no coordinates: every next use lies within it.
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
    program: Program, name: str, box: Mapping[str, Iterable[int]], *, within_step: str | None = None, steps: Iterable[int] | None = None,
) -> Iterator[Point]:
    """Yield a statement's updates inside a clipped box of its free axes, one reduction step at a time.

    ``box`` gives the indices of each free axis; those outside the extent are
    dropped, so a box may start anywhere and overrun an edge. The steps follow
    the declared reduction order, and within a step the free axes nest in
    ``within_step``, outermost first (the declared order by default). Every
    output word receives its steps in order, so the result is a legal order
    wherever the box lies. ``steps`` names the reduction steps visited, in
    that order: the whole reduction by default, or one block's run of
    consecutive steps for a box that cuts the reduction
    (``BoxOrder.reduction_sides``). Over a ruled domain each address's chain
    has its own length, so a step is taken only at the addresses whose chain
    reaches it: the order visits exactly the domain's points, each once.
    The box's words are the addresses the output access writes at the box's
    coordinates, its offsets added, so an output written at an offset, as
    an array updated in place through ``O[j+1]``, has a box visit the
    updates inside it and never an address no update writes.
    Only points are yielded: pass them to ``emit_moves_for_grouped_updates``
    for the moves.

    >>> from deinsum import mttkrp
    >>> p = mttkrp(2, 2, 2, 2)
    >>> [q.indices for q in box_updates(p, "u", {"i": range(1, 3), "l": range(0, 4)})]
    [(1, 0, 0, 0), (1, 0, 0, 1), (1, 0, 1, 0), (1, 0, 1, 1), (1, 1, 0, 0), (1, 1, 0, 1), (1, 1, 1, 0), (1, 1, 1, 1)]
    >>> from deinsum import Access, Statement
    >>> trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
    >>> p = Program({"i": 3, "j": 2, "k": 3}, [trmm], ("C",))
    >>> [q.indices for q in box_updates(p, "C", {"i": range(3), "j": range(2)})]  # Step by step, C[i,j] takes i+1 of them.
    [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0), (2, 0, 0), (2, 1, 0), (1, 0, 1), (1, 1, 1), (2, 0, 1), (2, 1, 1), (2, 0, 2), (2, 1, 2)]
    >>> shifted = Statement(Access("A", "i"), Access("A", "j"), Access("O", "j", offsets=(1,)), "i")
    >>> p = Program({"i": 3, "j": 3}, [shifted], ("O",), in_place=("O",), shapes={"O": (4,)})  # O[j+1] += A[i]·A[j]; O[0] is written by none.
    >>> [(q.indices, p.words(q)[-1].indices) for q in box_updates(p, "O", {"j": range(2)})]
    [((0, 0), (1,)), ((0, 1), (2,)), ((1, 0), (1,)), ((1, 1), (2,)), ((2, 0), (1,)), ((2, 1), (2,))]
    """
    statement = program.statement(name)
    free = list(program.free_axes(name))
    if set(box) != set(free):
        raise ValueError(f"expected a box over the free axes {''.join(free)!r} of {name}")
    order = free if within_step is None else list(within_step)
    if sorted(order) != sorted(free):
        raise ValueError(f"expected a permutation of the free axes {''.join(free)!r} of {name}")
    indices = [tuple(_inside(box[axis], program.extents[axis], axis)) for axis in order]
    words = [Word(name, statement.output.coordinates(values, order)) for values in product(*indices)]
    ruled = bool(statement.bounds)
    for step in range(_longest_chain(program, name)) if steps is None else steps:
        for word in words:
            if ruled and step >= program.chain_length(word):  # A ruled chain may end before this step.
                continue
            yield program.producer(word, step)


def _longest_chain(program: Program, name: str) -> int:
    """Give the most steps any address's chain of a statement can have: the product of its reduction extents, exact over a rectangular domain."""
    return prod(program.extents[axis] for axis in program.chain_axes(name))


def _inside(values: Iterable[int], extent: int, axis: str) -> Iterator[int]:
    """Keep the integral indices of a box axis that lie inside an extent."""
    for index in values:
        if type(index) is not int:
            raise ValueError(f"expected integer indices for axis {axis!r}")
        if 0 <= index < extent:
            yield index


def trace_in_statement_order(program: Program, *, release: bool = False) -> Iterator[Move | Point]:
    """Finish each statement in order, retaining live words unless release is requested.

    Each statement runs in its default legal loop order. A release stores dirty
    words still needed later. Replay checks the resulting peak. The order is
    legal for every accepted declaration, an update in place included: where
    the statement accumulates, its first step loads the address it updates.

    >>> from deinsum import fusion
    >>> p = fusion(1, 1, 1)
    >>> data = {"T": [[[2]]], "v": [3], "w": [5]}
    >>> [replay(p, data, 4, trace_in_statement_order(p, release=r)).traffic for r in (False, True)]
    [4, 6]
    """
    groups = [program.points(name) for name in program.statements]
    if release:
        return emit_moves_for_grouped_updates(program, groups)
    return emit_moves_for_grouped_updates(program, [chain.from_iterable(groups)])


def schedule_in_statement_order(program: Program, *, release_between_statements: bool = False) -> Iterator[Move | Point]:
    """Keep the former name of ``trace_in_statement_order`` as an alias until the milestone's review, under its former flag.

    >>> from deinsum import fusion, replay
    >>> p = fusion(1, 1, 1)
    >>> data = {"T": [[[2]]], "v": [3], "w": [5]}
    >>> [replay(p, data, 4, schedule_in_statement_order(p, release_between_statements=r)).traffic for r in (False, True)]
    [4, 6]
    """
    return trace_in_statement_order(program, release=release_between_statements)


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
        return trace_in_statement_order(program, release=self.release)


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

    ``supply`` names an intermediate that only the boxed statement reads.
    Its statement then does not run before the boxes. Each group makes
    each required word once, just before its first read in either operand
    slot. Every prescribed update of the supply's statement runs: a word
    no other statement reads, as a ruled consumer leaves part of an
    intermediate unread, or a reader without a point leaves all of it, is
    made once in the statement's own place before the boxes, in one
    group, and dropped unstored, where no box would make it.
    Within a step the
    free axes nest in ``within_step``, the declared order by default;
    ``candidate_orders`` puts the axes indexing the first supply read
    outermost. Unless ``makes_once`` holds, the rule must permit this
    supply to repeat.

    ``hold`` narrows residency in every group of the order with one span
    per tensor, as the emitter does; the empty span keeps a tensor's words
    from first to last touch.

    ``lines`` names, for a statement that runs before the boxes, the free
    axis along which it runs in lines: its whole extent on that axis and
    one index on its other free axes, each line a group of the emitter.
    The statement as one group holds every word its loop order reads
    across; a line holds only its own line's words, one update's for a
    product or one output row's for a statement with a reduction, at the
    price of loading again an input that other lines also read, since the
    emitter releases a group's words before the next. No point repeats, so
    the order belongs to both strategies.

    ``reduction_sides`` cuts the reduction: one axis, with the side it is
    cut by. A box's steps are then cut into blocks, each a run of
    consecutive steps of the declared order, that many values of the axis
    in each value of the axes outside it and the axes inside it whole, the
    last block clipped at the extent; each block is a group of the
    emitter, so a partial accumulator is stored at a block's end and
    loaded by the next, and the supply, if any, is made in each block.
    One axis at a time, because a block of two axes at once is no run of
    consecutive steps: a word's steps would come out of order, and replay
    would reject the order. Cutting the reduction trades traffic for
    peak. Even a box that makes its supply once without the cut can
    repeat it across blocks. A ruled statement refuses the cut
    (``blocks``): a block is a run of steps counted alike at every
    address, and a ruled domain gives each address its own count; its
    whole chains are streamed instead.

    >>> from deinsum import gemm, mttkrp, replay, store_x_then_tile_u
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
    >>> q = mttkrp(2, 2, 2, 2)
    >>> data = {"t": [[[1, 2], [3, 4]], [[-1, 0], [2, 5]]], "v": [[2, -1], [3, 4]], "w": [[-2, 1], [5, 2]]}
    >>> again = BoxOrder("u", {"i": 2, "l": 1}, supply="x", hold={"w": "jk"}, within_step="li")
    >>> again.label
    'u in boxes of i by 2, l by 1, x made in the box, w held for jk'
    >>> replay(q, data, 5, again.trace(q))
    Replay(outputs={'u': [[58, 39], [67, 49]]}, reads=28, writes=4, peak=5, updates=24)
    >>> BoxOrder("u", {"i": 2, "l": 1}, supply="t").trace(q)
    Traceback (most recent call last):
        ...
    ValueError: a box makes again an intermediate, not 't': it is an input
    >>> stored = BoxOrder("u", {"i": 2, "l": 2}, lines={"x": "j"})
    >>> stored.label, list(stored.trace(q)) == list(store_x_then_tile_u(q, 2, 2))
    ('u in boxes of i by 2, l by 2, x made in lines of j', True)
    >>> BoxOrder("u", {"i": 2, "l": 2}, supply="x", lines={"x": "j"}).trace(q)
    Traceback (most recent call last):
        ...
    ValueError: lines run a statement before the boxes; a box that makes x again does not run its statement
    >>> cut = BoxOrder("u", {"i": 2, "l": 1}, supply="x", reduction_sides={"k": 2})  # k by 2 in each j; j has two values here.
    >>> cut.label
    'u in boxes of i by 2, l by 1, x made in the block, k in blocks of 2'
    >>> replay(q, data, q.total_words, cut.trace(q))
    Replay(outputs={'u': [[58, 39], [67, 49]]}, reads=32, writes=8, peak=5, updates=24)
    >>> BoxOrder("u", {"i": 2, "l": 1}, reduction_sides={"j": 2, "k": 2})
    Traceback (most recent call last):
        ...
    ValueError: a box cuts one reduction axis at a time, not j and k: a block is a run of consecutive steps of the declared order
    >>> from deinsum import Access, Statement
    >>> trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
    >>> p = Program({"i": 3, "j": 2, "k": 3}, [trmm], ("C",))
    >>> list(BoxOrder("C", {"i": 2, "j": 2}, reduction_sides={"k": 2}).trace(p))
    Traceback (most recent call last):
        ...
    ValueError: a box cuts a reduction axis into runs of consecutive steps counted alike at every address, which the ruled domain of C does not give: stream its whole chains, or declare a rectangular domain
    """

    statement: str
    sides: Mapping[str, int]
    supply: str | None = None  # The intermediate each box makes again; None reads it back.
    hold: Mapping[str, str] = field(default_factory=dict)  # A span per tensor; "" holds from first to last touch.
    within_step: str | None = None  # The nesting of the free axes inside a step; None is the declared order.
    lines: Mapping[str, str] = field(default_factory=dict)  # A statement run in lines before the boxes, by its line's free axis.
    reduction_sides: Mapping[str, int] = field(default_factory=dict)  # The side cut on one reduction axis; empty streams every step.

    def __post_init__(self) -> None:
        """Check that the sides are positive integers, the supply a name and each span, line and reduction side well formed."""
        if not self.sides or any(type(side) is not int or side < 1 for side in self.sides.values()):
            raise ValueError("box sides are positive integers, one per free axis of the statement")
        if self.supply is not None and (not isinstance(self.supply, str) or not self.supply):
            raise ValueError("the supply of a box is the name of an intermediate, or None")
        if any(not isinstance(axes, str) or len(axes) != len(set(axes)) for axes in self.hold.values()):
            raise ValueError("a span is a string of distinct axes; the empty string holds from first to last touch")
        if any(not isinstance(axis, str) or len(axis) != 1 for axis in self.lines.values()):
            raise ValueError("a line names one free axis of the statement it runs")
        if len(self.reduction_sides) > 1:
            raise ValueError(f"a box cuts one reduction axis at a time, not {' and '.join(self.reduction_sides)}: "
                             "a block is a run of consecutive steps of the declared order")
        if any(type(side) is not int or side < 1 for side in self.reduction_sides.values()):
            raise ValueError("reduction sides are positive integers, one per axis cut")

    @property
    def label(self) -> str:
        """Name the order by its statement, its side lengths, its supply, its blocks, its lines and its spans."""
        parts = [f"{self.statement} in boxes of " + ", ".join(f"{axis} by {side}" for axis, side in self.sides.items())]
        if self.supply is not None:
            parts.append(f"{self.supply} made in {'the block' if self.reduction_sides else 'the box'}")
        parts += [f"{axis} in blocks of {side}" for axis, side in self.reduction_sides.items()]
        parts += [f"{name} made in lines of {axis}" for name, axis in self.lines.items()]
        parts += [f"{tensor} held for {axes}" for tensor, axes in self.hold.items() if axes]  # The empty span narrows nothing.
        return ", ".join(parts)

    def trace(self, program: Program) -> Iterator[Move | Point]:
        """Make a fresh trace: the earlier statements in statement order or in lines, the boxed statement box by clipped box."""
        program.statement(self.statement)
        made = self._check_supply(program)
        names = tuple(program.statements)
        position = names.index(self.statement)
        for name, axis in self.lines.items():
            if name == made:
                raise ValueError(f"lines run a statement before the boxes; a box that makes {made} again does not run its statement")
            if name not in names[:position]:
                raise ValueError(f"lines run a statement declared before {self.statement}, not {name!r}")
            if axis not in program.free_axes(name):
                raise ValueError(f"lines run a statement along one of its free axes: {name} has {program.free_axes(name)!r}, not {axis!r}")
        groups = []
        for name in names[:position]:
            if name == made:
                # Every prescribed update of the supply's statement runs: the boxes make each word they read, and a word no update
                # reads, as a ruled consumer leaves, is made here once, in the statement's own place, and dropped unstored.
                unread = self._unread(program)
                if unread:
                    groups.append(unread)
            else:
                groups.extend(self._line_groups(program, name) if name in self.lines else [program.points(name)])
        groups += list(self.boxes(program))
        groups += [program.points(name) for name in names[position + 1:]]
        return emit_moves_for_grouped_updates(program, groups, hold=self.hold or None)

    def _unread(self, program: Program) -> tuple[Point, ...]:
        """List the updates of the supply's statement whose word no other statement reads, in loop order: the boxes never make them.

        A statement that lists its output reads its own word at every step;
        that read is the chain's own, not a consumer's, so it is not counted.
        """
        return tuple(point for point in program.points(self.supply)
                     if not any(reader != self.supply for reader in program.readers_of(program.words(point)[-1])))

    def _check_supply(self, program: Program) -> str | None:
        """Check that the supply is an intermediate that only the boxed statement reads, and name its statement."""
        if self.supply is None:
            return None
        readers = symbolic_graph(program).consumers(self.supply)
        if self.supply not in program.intermediates:
            raise ValueError(f"a box makes again an intermediate, not {self.supply!r}: it is "
                             + ("a final output" if self.supply in program.outputs else "an input"))
        if self.statement not in readers:
            raise ValueError(f"statement {self.statement!r} does not read {self.supply!r}, so a box of it cannot make it again")
        if readers != (self.statement,):
            raise ValueError(f"a box makes again only an intermediate that it alone reads: {self.supply!r} is read by "
                             f"{', '.join(readers)}")
        return self.supply

    def _line_groups(self, program: Program, name: str) -> Iterator[tuple[Point, ...]]:
        """Yield the lines of one statement: its boxes with its whole extent along the line's axis and one index elsewhere."""
        yield from BoxOrder(name, {axis: program.extents[axis] if axis == self.lines[name] else 1
                                   for axis in program.free_axes(name)}).boxes(program)

    def boxes(self, program: Program) -> Iterator[tuple[Point, ...]]:
        """Yield each clipped box's groups, tiling the free axes from zero in steps of the sides: one group, or one per block of a cut reduction."""
        free = list(program.free_axes(self.statement))
        if set(self.sides) != set(free):
            raise ValueError(f"expected a box over the free axes {''.join(free)!r} of {self.statement}")
        for starts in product(*(range(0, program.extents[axis], self.sides[axis]) for axis in free)):
            box = {axis: range(start, start + self.sides[axis]) for axis, start in zip(free, starts, strict=True)}
            for steps in self.blocks(program):
                yield tuple(self._box_group(program, box, steps))

    def blocks(self, program: Program) -> Iterator[range]:
        """Yield the runs of reduction steps a box visits as groups: the whole reduction, or one axis cut into runs of its side in each value of the axes outside it, the axes inside it whole; refuse the cut on a ruled statement, whose addresses count their steps each."""
        reduction = program.statement(self.statement).reduction
        whole = range(_longest_chain(program, self.statement))
        if not self.reduction_sides:
            yield whole
            return
        ((axis, side),) = self.reduction_sides.items()
        if program.statement(self.statement).bounds:
            raise ValueError(f"a box cuts a reduction axis into runs of consecutive steps counted alike at every address, which the ruled "
                             f"domain of {self.statement} does not give: stream its whole chains, or declare a rectangular domain")
        if axis not in reduction:
            raise ValueError(f"expected a reduction axis of {self.statement}, not {axis!r}: it reduces over {reduction!r}")
        at = reduction.index(axis)
        extents = program.extents
        inside = prod(extents[inner] for inner in reduction[at + 1:])  # The steps one value of the cut axis spans.
        for outside in product(*(range(extents[outer]) for outer in reduction[:at])):
            base = 0
            for outer, value in zip(reduction[:at], outside, strict=True):
                base = base * extents[outer] + value
            start_of = base * extents[axis] * inside
            for start in range(0, extents[axis], side):
                yield range(start_of + start * inside, start_of + min(extents[axis], start + side) * inside)

    def _box_group(self, program: Program, box: Mapping[str, range], steps: range) -> Iterator[Point]:
        """Yield one group's updates over a run of steps, making each word of the supply that they read once before its first reader."""
        updates = box_updates(program, self.statement, box, within_step=self.within_step, steps=steps)
        if self.supply is None:
            yield from updates
            return
        statement = program.statements[self.statement]
        reads = tuple(access for access in statement.operands if access.name == self.supply)
        made = set()
        for point in updates:
            for access in reads:
                word = Word(access.name, access.coordinates(point.indices, program.axes[self.statement]))
                if word not in made:
                    yield from (program.producer(word, step) for step in range(program.chain_length(word)))
                    made.add(word)
            yield point


@dataclass(frozen=True)
class BoxSequence:
    """Visit each member of a connected group of statements box by box in declaration order, as one candidate order.

    ``members`` holds one plain ``BoxOrder`` per statement of the group: a
    box that stores what it reads, makes no supply again, runs no lines and
    holds no span, since such a box recomposes the statements around its
    own. Each member's boxes are groups of the emitter, the earlier
    statement's before the later's. Every nonmember runs whole in its
    declared position, including between members. An intermediate the later member
    reads is stored once at the end of the earlier member's boxes and
    loaded back by each box whose updates read it. No point repeats, so the
    order belongs to both strategies. A statement as one group holds every
    word its loop order reads across, where a box holds one update's or one
    output word's, which is how the order fits a capacity that neither
    member's whole statement fits. ``candidate_orders`` offers one per
    combination of the members' sides for each connected group whose every
    member reduces; the other groups get none, since a member left whole is
    what a box of the other already runs.

    >>> from deinsum import Access, Program, Statement, replay
    >>> ritj = Program({"p": 8, "i": 8, "j": 8}, [
    ...     Statement(Access("E", "pij"), Access("D", "ij"), Access("V", "p"), "ij"),
    ...     Statement(Access("E", "pij"), Access("V", "p"), Access("J", "ij"), "p")], ("J",))
    >>> order = BoxSequence((BoxOrder("V", {"p": 1}), BoxOrder("J", {"i": 1, "j": 1})))
    >>> order.label
    'V in boxes of p by 1, then J in boxes of i by 1, j by 1'
    >>> replay(ritj, None, 3, order.trace(ritj))
    Replay(outputs=None, reads=2048, writes=72, peak=3, updates=1024)
    >>> BoxSequence((BoxOrder("V", {"p": 1}), BoxOrder("V", {"p": 2})))
    Traceback (most recent call last):
        ...
    ValueError: a sequence boxes each statement once: V 2 times
    >>> BoxSequence((BoxOrder("J", {"i": 1, "j": 1}, supply="V"), BoxOrder("V", {"p": 1})))
    Traceback (most recent call last):
        ...
    ValueError: a sequence joins plain boxes, and 'J in boxes of i by 1, j by 1, V made in the box' does not
    """

    members: tuple[BoxOrder, ...]

    def __post_init__(self) -> None:
        """Check that at least two distinct statements are boxed, each by a plain box."""
        names = [member.statement for member in self.members]
        if len(names) < 2:
            raise ValueError(f"a sequence boxes at least two statements, not {len(names)}")
        repeated = [f"{name} {times} times" for name, times in Counter(names).items() if times > 1]
        if repeated:
            raise ValueError(f"a sequence boxes each statement once: {', '.join(repeated)}")
        for member in self.members:
            if member.supply is not None or member.lines or member.hold:
                raise ValueError(f"a sequence joins plain boxes, and {member.label!r} does not")

    @property
    def label(self) -> str:
        """Name the order by its members' labels, in the order they run."""
        return ", then ".join(member.label for member in self.members)

    def trace(self, program: Program) -> Iterator[Move | Point]:
        """Visit the entire program, replacing each member's group by its clipped boxes."""
        boxes = {member.statement: member for member in self.members}
        if tuple(boxes) != tuple(name for name in program.statements if name in boxes):
            raise ValueError("a sequence must name declared statements in declaration order")
        groups = (group for name in program.statements
                  for group in (boxes[name].boxes(program) if name in boxes else (program.points(name),)))
        return emit_moves_for_grouped_updates(program, groups)


# The strategies a report can offer, and the orders every declaration supports, in tie-breaking order.
STRATEGIES = ("reuse", "recompute")
STATEMENT_ORDERS = (StatementOrder(release=True), StatementOrder(release=False))
Order = StatementOrder | BoxOrder | BoxSequence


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
    sides = {}
    for axis in program.free_axes(name):
        extent = program.extents[axis]
        tried = set(range(1, min(BOX_SIDE, extent) + 1))
        if reference is not None and axis in reference:
            tried |= {side for side in (reference[axis] - 1, reference[axis], reference[axis] + 1) if 1 <= side <= extent}
        sides[axis] = tuple(sorted(tried))
    return sides


def box_spans(program: Program, name: str, supply: str | None = None) -> tuple[Mapping[str, str], ...]:
    """List the span variants a box of one statement tries: for each input whose uses straddle steps, one step or none.

    The inputs are those the box reads: the statement's operands and, when
    the box makes ``supply`` again, its statement's operands. An input whose
    access lacks an axis of the statement's reduction is read at several
    steps, so holding it for one step releases it between them; an access
    with every reduction axis is read within one step and cannot be
    narrowed. A span names the reduction axes, and the emitter holds every
    group of the order to it, so it is offered only where every statement
    touching the input has them, the one writing it included. The variants
    are the subsets of the inputs offered, none first, then singletons in
    declaration order, then the rest; the empty mapping holds every input
    from first to last touch.

    >>> from deinsum import fusion, gemm, mttkrp
    >>> box_spans(mttkrp(8, 8, 8, 8), "u", "x")  # t[i,j,k] is read within one step; v[j,l] and w[k,l] straddle steps.
    ({}, {'v': 'jk'}, {'w': 'jk'}, {'v': 'jk', 'w': 'jk'})
    >>> box_spans(mttkrp(8, 8, 8, 8), "u")
    ({},)
    >>> box_spans(gemm(8, 8, 8), "C"), box_spans(fusion(2, 2, 2), "y", "h")  # v[k] is read by h at every step j of y.
    (({},), ({}, {'v': 'j'}))
    >>> from deinsum import Access, Program, Statement
    >>> joined = Program({"i": 2, "k": 2, "j": 2}, [Statement(Access("A", "ik"), Access("B", "ki"), Access("C", "i"), "k"),
    ...                                              Statement(Access("C", "i"), Access("D", "ij"), Access("E", "i"), "j")], ("C", "E"))
    >>> box_spans(joined, "E")  # E reads C at every step j, but C's own statement, run as one group, has no axis j.
    ({},)
    """
    statement = program.statements[name]
    step = statement.reduction
    readers = [statement] + ([program.statements[supply]] if supply is not None else [])
    offered = {}
    for reader in readers:
        for access in reader.operands:
            if set(step) <= set(access.axes):
                continue
            touching = [member for member in program.statements.values() if any(a.name == access.name for a in member.accesses)]
            if all(set(step) <= set(program.axes[member.output.name]) for member in touching):
                offered.setdefault(access.name, step)
    names = tuple(offered)
    return tuple({tensor: offered[tensor] for tensor in chosen} for size in range(len(names) + 1) for chosen in combinations(names, size))


def box_supplies(program: Program, name: str) -> tuple[str, ...]:
    """List the intermediates a box of one statement may make again: those it alone reads and that are not final outputs.

    >>> from deinsum import fusion, gemm, mttkrp
    >>> box_supplies(mttkrp(8, 8, 8, 8), "u"), box_supplies(fusion(2, 2, 2), "y"), box_supplies(gemm(2, 2, 2), "C")
    (('x',), ('h',), ())
    """
    statement = program.statement(name)
    graph = symbolic_graph(program)
    return tuple(tensor for tensor in program.intermediates
                 if tensor in {access.name for access in statement.operands} and graph.consumers(tensor) == (name,))


def _line_axes(program: Program, supply: str) -> str:
    """List the free axes along which a supply's statement is offered in lines: all of them when it has more than one."""
    free = program.free_axes(supply)
    return free if len(free) > 1 else ""


def makes_once(
    program: Program, name: str, sides: Mapping[str, int], supply: str, *, reduction_sides: Mapping[str, int] | None = None,
) -> bool:
    """Tell whether all reads of each supplied word lie in one emitter group.

    A word fixes a group coordinate exactly when every read indexes that
    axis at the same tensor dimension. Otherwise the dense domain admits
    reads in different groups: the axis is absent or two independent word
    coordinates can select different blocks. A reduction cut starts a new
    group at each outer index, even if its own side covers its extent.

    >>> from deinsum import fusion, mttkrp
    >>> p = mttkrp(8, 8, 8, 8)
    >>> makes_once(p, "u", {"i": 4, "l": 1}, "x"), makes_once(p, "u", {"i": 8, "l": 2}, "x")  # x[j,k,l] leaves i free.
    (False, True)
    >>> makes_once(fusion(8, 8, 8), "y", {"i": 1}, "h")  # h[i,j] leaves no free axis of y free.
    True
    """
    statement = program.statement(name)
    reads = [access.axes for access in statement.operands if access.name == supply]
    if not reads:
        raise ValueError(f"{name} does not read {supply}")
    fixed = {axes[0] for axes in zip(*reads, strict=True) if len(set(axes)) == 1}
    widths = dict(sides)
    if reduction_sides:
        ((cut, side),) = reduction_sides.items()
        widths.update(dict.fromkeys(statement.reduction[:statement.reduction.index(cut)], 1))
        widths[cut] = side
    return all(axis in fixed or width >= program.extents[axis] for axis, width in widths.items())


def _nesting(program: Program, name: str, supply: str) -> str:
    """Order the free axes inside a step: those that index the supply first, so one made word feeds a run of updates."""
    statement = program.statements[name]
    access = next(access for access in statement.operands if access.name == supply)
    free = program.free_axes(name)
    return "".join(axis for axis in free if axis in access.axes) + "".join(axis for axis in free if axis not in access.axes)


def _beside(*tried: Mapping[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    """Union the side lengths tried per free axis, ascending, so that a reference adds sides and removes none."""
    return {axis: tuple(sorted({side for table in tried for side in table[axis]})) for axis in tried[0]}


def _boxable(program: Program, name: str) -> bool:
    """Tell whether a statement's updates are offered in boxes: it reduces, so a box has a reduction to stream, and it does not read its own array through another access than its listed output, whose every read's producer a box cannot be shown to hold.

    Such a box is not refused; it is not offered, alone or in a sequence.

    >>> from deinsum import lu, mttkrp
    >>> _boxable(lu(5), "A"), _boxable(mttkrp(2, 2, 2, 2), "u")
    (False, True)
    """
    return bool(program.statement(name).reduction) and not program.same_statement_reads(name)


def _sequences(program: Program, own: Mapping[str, Mapping[str, int]]) -> Iterator[BoxSequence]:
    """Yield each sequence of plain boxes over a connected group whose every member reduces, one per combination of their sides."""
    for group in candidate_groups(program):
        sides = {name: box_sides(program, name, own.get(name)) for name in group if _boxable(program, name)}
        if len(sides) == len(group) > 1 and all(sides.values()):  # Each member reduces and has a free axis to tile.
            boxes = {name: [dict(zip(sides[name], lengths, strict=True)) for lengths in product(*sides[name].values())]
                     for name in group}
            for chosen in product(*(boxes[name] for name in group)):
                yield BoxSequence(tuple(BoxOrder(name, box) for name, box in zip(group, chosen, strict=True)))


def candidate_orders(
    program: Program, strategy: str, tiles: Iterable[BoxOrder] | None = None, *, recomputation: Rule = True,
) -> tuple[Order, ...]:
    """List the candidate orders a strategy tries, in the order that breaks ties.

    Both strategies start from statement order: released between statements,
    the fallback, then retained. Then each
    statement with a reduction is visited box by box over its free axes with
    every combination of the side lengths ``box_sides`` lists: one to
    ``BOX_SIDE`` and, near each reference tile ``tiles`` gives for the box,
    that tile's side on an axis and its two neighbours, in ascending sides
    and declared statement order. A statement without a reduction, or
    without a free axis, has nothing to stream inside a box and gets none,
    and so does a statement that reads its own array through another access
    than its listed output: a box cannot be shown to hold the producer of
    every read it makes, as a box of LU's update over part of j does not
    hold the update of A[i,k] that a read at another j names.
    A reference names the box it is for by its statement and its supply: a
    stored box takes the sides near the statement's own tile, and a
    supplied box, making ``supply`` again, those near the statement's own
    tile and near the tile of the pair of statements whose points it runs,
    the fused statement's; a reference adds sides and removes none. Each
    box is stored first, then makes again each intermediate it alone reads
    (``box_supplies``), the axes that index it nesting outermost, and each
    comes with every span variant of ``box_spans``. A stored box comes
    whole and with the statement of each supply it reads run in lines
    (``BoxOrder.lines``), one per free axis of that statement when it has
    more than one. A box that makes its supply again repeats work unless
    ``makes_once`` holds. Only the recompute family can repeat work, and
    only for a supply permitted by ``recomputation``. A reference box that cuts
    the reduction (``BoxOrder.reduction_sides``) gives one more order of
    its own shape, its supply made in each block and with no span
    variant, to both strategies when no point repeats. Last, each
    connected
    group of statements whose every member reduces (``candidate_groups``)
    is visited by a ``BoxSequence``, one plain box per member in
    declaration order, with every combination of the members' sides near
    their reference tiles. A group with a member that does not reduce, or
    has no free axis, gets none: that member runs whole, which a box of
    the other statement already does. A tie between candidates goes to the
    earlier order.

    >>> from deinsum import fusion, gemm, mttkrp
    >>> p = gemm(8, 8, 8)
    >>> orders = candidate_orders(p, "reuse", (BoxOrder("C", {"i": 2, "j": 2}),))
    >>> [order.label for order in orders][:4]
    ['statement order, store and release', 'statement order, retain intermediates', 'C in boxes of i by 1, j by 1', 'C in boxes of i by 1, j by 2']
    >>> len(orders), len(candidate_orders(p, "recompute"))
    (18, 18)
    >>> q = mttkrp(8, 8, 8, 8)
    >>> again = candidate_orders(q, "recompute")
    >>> len(again)  # Two statement orders, sixteen boxes each stored whole and in three lines, then the supplied ones.
    130
    >>> [order.label for order in again][2:6]
    ['u in boxes of i by 1, l by 1', 'u in boxes of i by 1, l by 1, x made in lines of j', 'u in boxes of i by 1, l by 1, x made in lines of k', 'u in boxes of i by 1, l by 1, x made in lines of l']
    >>> next(order.label for order in again if isinstance(order, BoxOrder) and order.supply)  # Then the same box making x again.
    'u in boxes of i by 1, l by 1, x made in the box'
    >>> len(candidate_orders(q, "reuse"))  # The stored orders repeat nothing; no supplied box here makes x once. No sequence: x does not reduce.
    66
    >>> sequences = [order.label for order in candidate_orders(fusion(2, 2, 2), "reuse") if isinstance(order, BoxSequence)]
    >>> len(sequences), sequences[0], sequences[-1]
    (8, 'h in boxes of i by 1, j by 1, then y in boxes of i by 1', 'h in boxes of i by 2, j by 2, then y in boxes of i by 2')
    >>> candidate_orders(p, "spill")
    Traceback (most recent call last):
        ...
    ValueError: unknown strategy 'spill'; the candidates are ('reuse', 'recompute')
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; the candidates are {STRATEGIES}")
    permitted = resolve_rule(program, recomputation) if strategy == "recompute" else frozenset()

    def allowed(name: str, sides: Mapping[str, int], supply: str, cut: Mapping[str, int] | None = None) -> bool:
        """Check the permission needed by this supply across boxes and blocks."""
        return supply in permitted or makes_once(program, name, sides, supply, reduction_sides=cut)

    tiles = tuple(tiles or ())
    own = {tile.statement: tile.sides for tile in tiles if tile.supply is None}
    fused = {(tile.statement, tile.supply): tile.sides for tile in tiles if tile.supply is not None}
    orders: list[Order] = list(STATEMENT_ORDERS)
    for name, statement in program.statements.items():
        sides = box_sides(program, name, own.get(name)) if _boxable(program, name) else {}
        if sides:  # A statement needs both a reduction to stream and a free axis to tile.
            supplies = box_supplies(program, name)
            lined = tuple((supply, axis) for supply in supplies for axis in _line_axes(program, supply))
            nestings = tuple((supply, _nesting(program, name, supply)) for supply in supplies)
            # A supplied box takes its statement's own sides beside its pair's, where the pair has a tile.
            near = {}
            for supply, _ in nestings:
                pair = fused.get((name, supply))
                near[supply] = sides if pair is None else _beside(sides, box_sides(program, name, pair))
            for lengths in product(*_beside(sides, *near.values()).values()):
                box = dict(zip(sides, lengths, strict=True))
                if all(box[axis] in sides[axis] for axis in sides):
                    for spans in box_spans(program, name):
                        orders.append(BoxOrder(name, box, hold=spans))
                        orders.extend(BoxOrder(name, box, hold=spans, lines={supply: axis}) for supply, axis in lined)
                for supply, nesting in nestings:
                    if all(box[axis] in near[supply][axis] for axis in sides) and allowed(name, box, supply):
                        for spans in box_spans(program, name, supply):
                            orders.append(BoxOrder(name, box, supply=supply, hold=spans, within_step=nesting))
            for tile in tiles:  # The one cut order: a reference box that cuts the reduction, in its own shape and with no span variant.
                if (tile.statement == name and tile.reduction_sides and tile.supply in supplies
                        and allowed(name, tile.sides, tile.supply, tile.reduction_sides)):
                    orders.append(BoxOrder(name, tile.sides, supply=tile.supply, reduction_sides=tile.reduction_sides,
                                           within_step=dict(nestings)[tile.supply]))
    orders.extend(_sequences(program, own))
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
    >>> separate = trace_in_statement_order(p, release=True)
    >>> best_feasible_candidate_by_replay(p, data, 4, [("materialized", separate), ("fused", consume_each_h(p))])
    ('materialized', Replay(outputs={'y': [-4, 0]}, reads=16, writes=6, peak=4, updates=12))
    """
    return least_cost((parameter, result) for parameter, result in _measure_candidates(program, inputs, capacity, candidates, recomputation)
                      if result is not None)


def least_cost(measured: Iterable[tuple[Parameter, Replay]]) -> tuple[Parameter, Replay] | None:
    """Pick the measured candidate of least traffic, then peak, then executed updates, then supplied order.

    >>> from deinsum import fusion
    >>> p = fusion(1, 1, 1)
    >>> stored = trace_in_statement_order(p, release=True)
    >>> measured = replay_candidates(p, None, 4, [("stored", stored), ("retained", trace_in_statement_order(p))])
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
    >>> stored = trace_in_statement_order(p, release=True)
    >>> replay_candidates(p, data, 4, [("fused", consume_each_h(p)), ("stored", stored)])
    [('fused', None), ('stored', Replay(outputs={'y': [-4, 0]}, reads=16, writes=6, peak=4, updates=12))]
    >>> replay_candidates(p, None, 4, [("stored", trace_in_statement_order(p, release=True))])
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
