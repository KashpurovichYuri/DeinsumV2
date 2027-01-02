"""Derive SOAP-style domains, ordered addresses and value sources from statements.

Axis names are single letters. Each result is fresh, initialized to zero and
updated once per point, unless ``Program``'s ``in_place`` names its array:
the statement then updates that program input in place, and where the
statement accumulates each address's first step reads the array's current
value; one that assigns overwrites it without a read. Its free axes and ordered
reduction axes together define its domain: rectangular over the extents,
unless a rule per axis (``Statement``'s ``bounds``) bounds an axis between
affine functions of the loops around it, in the loop order (``order``). A
statement reads any number of operand components through a function, or is
the n-ary multiply–accumulate of its operands. Statements read external inputs,
*completed elements* of earlier results, or, through another access than the
output's, the earlier updates of the array they write themselves, as a stencil
in time or an update in place does; a read whose producer follows it in the
loop order is refused. Only designated outputs require a
final store. The compulsory floor counts addresses: those an input's read
names before any update overwrites them, and those of the final outputs an
update writes.

>>> h = Statement(Access("T", "ijk"), Access("v", "k"), Access("h", "ij"), "k")
>>> y = Statement(Access("h", "ij"), Access("w", "j"), Access("y", "i"), "j")
>>> p = Program({"i": 2, "j": 3, "k": 5}, (h, y), outputs=("y",))
>>> p.axes["y"], p.tensors["T"].shape, p.work, p.compulsory
('ij', (2, 3, 5), 36, 40)
>>> p.sources(Point("y", (1, 2)))
(Point(statement='h', indices=(1, 2, 4)), Word(array='w', indices=(2,)), Point(statement='y', indices=(1, 1)))
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, islice, product
from math import prod
from types import MappingProxyType
from typing import Literal, NamedTuple

from ._domain_count import NoFormula, Condition, as_bound, count, pinned, reaches
from ._domain_image import concatenate, projection, range_of
from ._domain_rules import Affine, Bound, Rule, clipped, constant, fix, fixing, held_at, holding, nested_points, parse_rule, unclipped, undecided


@dataclass(frozen=True)
class Word:
    """Identify a logical tensor address in its declared axis order.

    >>> Word("v", (2, 4)).indices
    (2, 4)
    """

    array: str
    indices: tuple[int, ...]


@dataclass(frozen=True)
class Point:
    """Identify an update by its statement ID and domain coordinates.

    In the unique-writer Program the ID is the result name; ordered
    multiwriter declarations retain separate statement IDs.

    >>> p = Point("C", (1, 2, 4))
    >>> p.statement, p.indices
    ('C', (1, 2, 4))
    """

    statement: str
    indices: tuple[int, ...]


class Move(NamedTuple):
    """Load, store or release (drop) one fast-memory word.

    >>> Move("store", Word("C", (0, 0))).action
    'store'
    """

    action: Literal["load", "store", "drop"]
    word: Word


@dataclass(frozen=True, kw_only=True)
class ImageSize:
    """Count the addresses an access selects over its statement's domain and say what gave the count.

    ``formula`` is ``True`` when a count gave ``addresses``: over a
    rectangular domain the box of the selected axes' extents, over a ruled
    one the projection of the domain onto the selected axes by elimination,
    summed in closed form. It is ``False`` where the compulsory floor takes
    the access's image by visiting the array's addresses instead, each kept
    when a point of the domain selects it: its projection refused, a
    union of images the access enters exceeding the budget of terms, or
    a writer that assigns reading through it the address it writes.
    ``Program.enumerated_images`` lists those accesses.

    >>> ImageSize(addresses=10, formula=True).addresses, ImageSize(addresses=10, formula=False).formula
    (10, False)
    """

    addresses: int
    formula: bool


@dataclass(frozen=True)
class Tensor:
    """Describe the identity and ordered shape of a dense tensor."""

    name: str
    shape: tuple[int, ...]

    @property
    def size(self) -> int:
        """Return the number of scalar addresses."""
        return prod(self.shape)


@dataclass(frozen=True, repr=False)
class Access:
    """Project a point (or extents) onto a tensor's ordered axes, one component of an access function vector.

    Labels select iteration coordinates for successive tensor dimensions.
    Different accesses to one tensor may use different labels, but must
    agree on its ordered shape (e.g. A[i,k] and A[k,j] in a matrix square).
    ``offsets`` adds one integer to the selected coordinate of each tensor
    dimension, as ``A[i+1]`` reads the word after the one ``A[i]`` selects;
    no offsets is zero on every dimension, the access every declaration
    without offsets uses. An offset that is not integral, or one per
    dimension not given, is refused here, naming the rule. Whether the
    translated access stays inside its array is ``Program``'s to check,
    since the array's shape is its to state.

    >>> Access("T", "jk").coordinates(indices=(1, 2, 4), axes="ijk")
    (2, 4)
    >>> Access("T", "kj").coordinates(indices=(1, 2, 4), axes="ijk")
    (4, 2)
    >>> Access("A", "it", offsets=(-1, 1)).coordinates(indices=(2, 3), axes="it")
    (1, 4)
    >>> Access("A", "i"), Access("A", "i", offsets=(0,)) == Access("A", "i")
    (Access(name='A', axes='i'), True)
    >>> Access("A", "it", offsets=(1,))
    Traceback (most recent call last):
      ...
    ValueError: an access carries one integer offset per tensor dimension, none being (): A[it] has 2 dimensions and offsets (1,)
    >>> Access("A", "i", offsets=(0.5,))
    Traceback (most recent call last):
      ...
    ValueError: an access carries one integer offset per tensor dimension, none being (): A[i] has 1 dimension and offsets (0.5,)
    >>> Access("A", "i", offsets=None)
    Traceback (most recent call last):
      ...
    ValueError: an access carries one integer offset per tensor dimension, none being (): A[i] has 1 dimension and offsets None
    >>> Access("I", "i", offsets=(1,)).has_offsets, Access("I", "i").has_offsets
    (True, False)
    """

    name: str
    axes: str
    offsets: tuple[int, ...] = ()  # One integer per tensor dimension; none is zero on each.

    def __post_init__(self) -> None:
        """Refuse an offset that is not an integer or not one per dimension, and spell no offsets as zeros."""
        dimensions = len(self.axes) if isinstance(self.axes, str) else None
        try:
            offsets = None if self.offsets is None else tuple(self.offsets)
        except TypeError:  # Not a sequence of offsets at all.
            offsets = None
        if (offsets is None or any(type(offset) is not int for offset in offsets)
                or dimensions is not None and len(offsets) not in (0, dimensions)):
            count = "?" if dimensions is None else f"{dimensions} dimension{'s' if dimensions != 1 else ''}"
            raise ValueError(f"an access carries one integer offset per tensor dimension, none being (): {self.name}[{self.axes}] "
                             f"has {count} and offsets {self.offsets!r}")
        object.__setattr__(self, "offsets", offsets or (0,) * (dimensions or 0))

    @property
    def has_offsets(self) -> bool:
        """Tell whether any dimension's offset is nonzero, so the access shifts the coordinate it selects."""
        return any(self.offsets)

    def __repr__(self) -> str:
        """Spell the access as declared, leaving out offsets that are all zero."""
        shown = f", offsets={self.offsets!r}" if self.has_offsets else ""
        return f"Access(name={self.name!r}, axes={self.axes!r}{shown})"

    def coordinates(self, indices: tuple[int, ...], axes: str) -> tuple[int, ...]:
        """Select coordinates in the access's declared tensor-axis order, each with its offset added."""
        return tuple(indices[axes.index(axis)] + offset for axis, offset in zip(self.axes, self.offsets))


def _spelled(access: Access) -> str:
    """Spell an access with its offsets as a subscript, such as ``A[i-1,t+1]`` or ``I[i]``."""
    return f"{access.name}[{','.join(axis if not offset else f'{axis}{offset:+d}' for axis, offset in zip(access.axes, access.offsets))}]"


def _address(word: Word) -> str:
    """Spell an address as a subscript, such as ``A[0,1]`` or ``s[]``."""
    return f"{word.array}[{','.join(map(str, word.indices))}]"


def _default_order(axes: str, reduction: str) -> str:
    """Give a statement's default loop order: its free axes keep their positions in the extents' order, its reduction axes take the rest in their declared order."""
    inner = iter(reduction)
    return "".join(next(inner) if axis in reduction else axis for axis in axes)


def _rule(bounds):
    """Keep a statement's rules as one ``(axis, (lower, upper))`` pair per ruled axis in axis order, from a mapping or such a sequence."""
    if bounds is None:
        return ()
    try:
        pairs = tuple(sorted(bounds.items(), key=lambda item: str(item[0])) if isinstance(bounds, Mapping) else bounds)
    except TypeError:
        raise ValueError(f"bounds maps each axis of the statement to a pair (lower, upper), not {bounds!r}") from None
    return pairs


_TERMS = 255  # The most terms a union of images is split into by inclusion and exclusion, 2^8 - 1 for eight groups of accesses: the largest union still counted. On nine shifted accesses of one array the terms cost seventy-three times the address loop, 85 ms against 1.2 ms, and double with each group added; the loop is exact as well.


class _FirstReads(NamedTuple):
    """Sort an array's read images by the floor's rule for the first version of each of its addresses, which the three ways of counting the floor all read.

    An address no statement writes, or one a statement updates in place,
    holds version 0 until the update's first step there: a read declared
    before the update names it, the update's first step names it where the
    update accumulates, and a later read names it only where no update
    writes the address. So the addresses charged are those in some image of
    ``first``, and those in some image of ``later`` and in none of
    ``outside``. A writer that assigns reads version 0 of the address it
    writes wherever one of its own accesses (``own``) selects it at the
    same point, as a transposed read does on the diagonal; no image of the
    access alone carries those addresses, so where there are any the array
    is visited address by address.

    >>> short = Statement(Access("a", "ij"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i-2")})
    >>> later = Statement(Access("s", "i"), Access("c", "i"), Access("t", "i"), "")
    >>> p = Program({"i": 6, "j": 6}, [short, later], ("t", "s"), in_place=("s",))
    >>> reads = p._first_reads(p._reads_of("s"), p.statement("s"))
    >>> [[(reader, access.axes) for reader, access in images] for images in reads]
    [[('s', 'i')], [('t', 'i')], [('s', 'i')], []]
    """

    first: tuple[tuple[str, Access], ...]  # The images whose addresses are read at version 0 outright: the earlier reads', and the written one where the writer accumulates.
    later: tuple[tuple[str, Access], ...]  # The images of the reads declared after the writer, charged outside ``outside``.
    outside: tuple[tuple[str, Access], ...]  # What a later read must lie outside to name version 0: the earlier reads' images and the written image.
    own: tuple[tuple[str, Access], ...]  # The accesses through which a writer that assigns reads the address it writes at the same point: version 0, carried by no image.


def _box_size(shape: tuple[int, ...], kept: Sequence[tuple[range, ...]], removed: Sequence[tuple[range, ...]] = ()) -> int:
    """Count exactly the addresses of an array's shape that lie in some box of ``kept`` and in none of ``removed``.

    A box names, per dimension, the interval of indices an access selects over
    a rectangular domain (``Program._image``). Each dimension is cut at every
    endpoint of the boxes' intervals, so that within one resulting cell every
    box holds either the whole cell or none of it; the count is the sum of the
    sizes of the cells inside some kept box and no removed one, which settles
    unions, intersections and differences alike. Whole arrays give one cell;
    a handful of boxes in five dimensions gives some ten thousand, each a few
    integer operations. No update is visited.
    """
    if not kept:
        return 0
    boxes = (*kept, *removed)
    cuts = []
    for d, n in enumerate(shape):
        ends = {0, n}
        for box in boxes:
            ends.update((box[d].start, box[d].stop))
        cuts.append(sorted(ends))
    lengths = [[ends[c + 1] - ends[c] for c in range(len(ends) - 1)] for ends in cuts]
    # Per dimension and cell, the boxes holding that cell: a box spans a cell when its interval's endpoints, both cuts, enclose it.
    holders = [[sum(1 << b for b, box in enumerate(boxes) if box[d].start <= ends[c] and ends[c + 1] <= box[d].stop)
                for c in range(len(ends) - 1)] for d, ends in enumerate(cuts)]
    total = 0
    for cell in product(*(range(len(ends) - 1) for ends in cuts)):
        inside = (1 << len(boxes)) - 1
        for d, c in enumerate(cell):
            inside &= holders[d][c]
        if inside & ((1 << len(kept)) - 1) and not inside >> len(kept):
            total += prod(lengths[d][c] for d, c in enumerate(cell))
    return total


@dataclass(frozen=True)
class Statement:
    """Declare one output access, written at every point from one or more operand components.

    The positional form, ``Statement(left, right, output, reduction)``, is
    the two-operand multiply–accumulate ``output += left * right``, and
    takes no function. The general form, by keywords, declares the
    ``output`` access, one or more ``operands`` in order, the ``reduction``
    axes and an optional pure ``function``; the two forms are not mixed, and
    a declared statement's operands are replaced through ``operands``.
    Without a function the statement is the n-ary multiply–accumulate
    ``previous + ∏ operands``, so two operands and no function declare
    exactly what the positional form does; it reads its accumulator
    implicitly, so it does not list its output, and an operand that is the
    output's access is refused. With a function the statement assigns
    ``function(*operands)``, replacing the address's version, unless the
    output's access is among the operands: that operand then reads the
    version before the update, the previous step's value or, at the first
    step, the free zero of a fresh array or the input value of one updated
    in place, and the function accumulates. A function that reduces without
    reading its output is refused, since every step but the last would be
    overwritten. ``accumulates`` says which of the two a statement does.

    Each address of ``output`` starts at the free zero or, when
    ``Program``'s ``in_place`` names the array, at the array's input value,
    which the address's first step then reads where the statement
    accumulates and which an assignment overwrites unread: the statement
    updates the array in place either way, and an earlier statement reading
    it is a reader of that first version, which the statement's updates wait
    for. The I/O analysis never inspects ``function``; replay applies it in
    exact arithmetic.

    ``order`` is the statement's loop order, a permutation of its output's
    and reduction axes; without it the axes keep the order the program
    binds their extents in, the reduction axes taking their places in their
    declared order.
    ``bounds`` gives each ruled axis a lower and an upper bound, half-open
    as Python's ranges are and cut to the extent; an axis without a rule
    runs from zero to its extent. A bound is an integer or a string of
    terms joined by ``+`` or ``-``: an axis around the bounded one in the
    loop order, an extent in uppercase or an integer. So ``k < i+1`` makes
    a triangular reduction and ``1 <= i < I-1`` a window that keeps offset
    accesses inside their arrays. A rule naming its own axis or an inner
    one is no loop nest, and ``Program`` refuses it, naming the axis and
    the loop order.

    >>> product = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k")
    >>> [access.name for access in product.accesses], product.reduction
    (['A', 'B', 'C'], 'k')
    >>> same = Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj")), reduction="k")
    >>> same == product, (same.left, same.right) == same.operands
    (True, True)
    >>> from dataclasses import replace
    >>> trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
    >>> trmm.bounds, replace(trmm, bounds=None) == Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k")
    ((('k', (0, 'i+1')),), True)
    >>> window = Statement(output=Access("O", "i"), operands=(Access("I", "i"),), reduction="", function=lambda x: x, bounds={"i": (1, "I-1")})
    >>> window.order, window.bounds
    (None, (('i', (1, 'I-1')),))
    >>> Program({"i": 4}, [replace(window, bounds={"i": ("i", "I")})], ("O",))
    Traceback (most recent call last):
      ...
    ValueError: not a loop nest: 'i', the lower bound of i in O, names i, the bounded axis itself
    >>> symm = Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj"), Access("B", "ik"), Access("A", "kj"), Access("C", "ij")),
    ...                  reduction="k", function=lambda a, b, c, d, previous: previous + a * b + c * d)
    >>> len(symm.operands), symm.lists_output, symm.accumulates
    (5, True, True)
    >>> Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj"), Access("C", "ij")), reduction="k")
    Traceback (most recent call last):
      ...
    ValueError: a statement without a function is the n-ary multiply–accumulate and reads its accumulator implicitly, so no operand may be its output: C[i,j] is among the operands of C
    >>> Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", function=lambda a, b, c: a * b)
    Traceback (most recent call last):
      ...
    TypeError: the positional form is the two-operand multiply–accumulate and takes no function; declare Statement(output=..., operands=..., reduction=..., function=...)
    >>> Program({"i": 2, "j": 2, "k": 3}, [product], ("C",)).loop_order("C")  # Free axes outer, the reduction inner.
    'ijk'
    >>> outer = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji")
    >>> Program({"i": 2, "j": 3}, [outer], ("s",)).loop_order("s")  # The reduction's own order, not the extents', is the loop order.
    'ji'
    """

    output: Access
    operands: tuple[Access, ...]
    reduction: str
    function: Callable[..., int] | None = None  # The function of a general statement; None is the n-ary multiply–accumulate.
    order: str | None = None  # The loop order, a permutation of the output's and reduction axes; None keeps the default order.
    bounds: tuple[tuple[str, tuple[int | str, int | str]], ...] = ()  # A rule per axis, (lower, upper) half-open; none runs each axis over its extent.

    def __init__(
        self, left: Access | None = None, right: Access | None = None, output: Access | None = None, reduction: str | None = None, *,
        operands: Iterable[Access] | None = None, function: Callable[..., int] | None = None,
        order: str | None = None, bounds: Mapping[str, tuple[int | str, int | str]] | Iterable[tuple[str, tuple[int | str, int | str]]] | None = None,
    ):
        """Accept the positional two-operand form or the general keyword form, never the two mixed, each with a loop order and a rule per axis."""
        if operands is None:
            if left is None or right is None or output is None or reduction is None:
                raise TypeError("declare Statement(left, right, output, reduction) or "
                                "Statement(output=..., operands=..., reduction=..., function=...)")
            if function is not None:
                raise TypeError("the positional form is the two-operand multiply–accumulate and takes no function; declare "
                                "Statement(output=..., operands=..., reduction=..., function=...)")
            operands = (left, right)
        elif left is not None or right is not None:
            raise TypeError("left and right name the operands of a declared statement of exactly two; a statement declares "
                            "its operands with operands=")
        if output is None or reduction is None:
            raise TypeError("a statement declares its output access and its reduction axes")
        operands = tuple(operands)
        if not operands:
            raise ValueError("a statement declares at least one operand: a constant needs no declaration")
        if not isinstance(output, Access):
            raise ValueError(f"the output must be an Access, not {output!r}")
        for access in operands:
            if not isinstance(access, Access):
                raise ValueError(f"every operand must be an Access, not {access!r}")
        if function is not None and not callable(function):
            raise ValueError(f"the function must be callable or None, not {function!r}")
        if function is None and output in operands:
            raise ValueError("a statement without a function is the n-ary multiply–accumulate and reads its accumulator "
                             f"implicitly, so no operand may be its output: {_spelled(output)} is among the operands of {output.name}")
        if reduction and function is not None and output not in operands:
            raise ValueError(f"{output.name} reduces over {reduction} with a function but no operand reads {output.name}: "
                             "every step but the last would be overwritten; list the output's access among the operands")
        if order is not None and not isinstance(order, str):
            raise ValueError(f"the loop order of a statement is a string of its axes or None, not {order!r}")
        for name, value in (("output", output), ("operands", operands), ("reduction", reduction), ("function", function),
                            ("order", order), ("bounds", _rule(bounds))):
            object.__setattr__(self, name, value)

    @property
    def left(self) -> Access:
        """Return the first operand of a statement of exactly two operands."""
        self._require_two()
        return self.operands[0]

    @property
    def right(self) -> Access:
        """Return the second operand of a statement of exactly two operands."""
        self._require_two()
        return self.operands[1]

    @property
    def accesses(self) -> tuple[Access, ...]:
        """Return the operand accesses in declared order, then the output access."""
        return (*self.operands, self.output)

    @property
    def lists_output(self) -> bool:
        """Tell whether the output's access is among the operands, so the statement reads the address it writes through that operand."""
        return self.output in self.operands

    @property
    def accumulates(self) -> bool:
        """Tell whether an update reads the version before it: the n-ary multiply–accumulate's ``previous``, or the listed output."""
        return self.function is None or self.lists_output

    def _require_two(self) -> None:
        """Refuse the two-operand spelling for a statement of another number of operands."""
        if len(self.operands) != 2:
            count = {1: "one", 3: "three", 4: "four", 5: "five"}.get(len(self.operands), f"{len(self.operands)}")
            raise ValueError(f"left and right name the operands of a statement of exactly two, not {count}")


class Program:
    """Bind statements to positive named extents without enumerating scalar updates.

    A statement is the two-operand multiply–accumulate of its positional
    form or the general form of any number of operand components and a
    function (``Statement``); every query below answers for either. An
    array no statement writes is a program input; ``in_place`` names the
    arrays a statement writes that the program also starts with, which that
    statement then updates in place, each address's first step reading the
    array's input value where the statement accumulates, and
    ``updates_in_place`` answers whether a statement does. ``compulsory``
    counts addresses, not whole arrays: the input addresses a read names
    before any update overwrites them and the addresses of the final outputs
    an update writes. ``uses_of`` and ``readers_of`` count, for one address,
    the prescribed operand slots that read it, in all and per reading
    statement; ``uses_per_word`` keeps that count per tensor only where it
    is the same at every address, a tensor that no access offsets and no
    ruled statement reads.
    ``shapes`` states the shape of an array some access offsets, one
    positive extent per dimension; every access of the array must lie
    inside it at every point of the domain, which the bounds of the domain
    decide without a visit, and an access that leaves it
    is refused by name. An array no access offsets has the extents of its
    axes, and a stated shape for one must agree with them.
    ``dimension_aliases`` names symbolic parameters of the declared family,
    e.g. ``{"i": "N", "k": "N"}`` requires equal i and k extents. These
    names do not change finite work, dependencies, schedules or replay.

    A statement's domain is rectangular over the extents unless its
    ``bounds`` rule an axis, and its points come in its loop order
    (``loop_order``), the declared ``order`` where one is given. A ruled
    axis runs between bounds in the loops around it, so a triangular
    reduction, an uneven split or a window is declared and not enumerated:
    work, an address's chain, an access's image and the compulsory floor
    are counts in closed form, and only ``points`` visits updates, as it is
    asked for them. Two counts fall back to visiting addresses, each exact
    and said where it concerns an access: an image whose projection is
    refused is taken address by address (``enumerated_images``), and so is
    the floor of an array where a count is refused, a union of its images
    exceeds the budget of terms, or a statement that assigns reads, through
    another access, the address it writes.

    A statement may read the array it writes through another access than
    its listed output, as a stencil in time or an update in place does:
    each such read names the last update of its address before it in the
    loop order, or the input word where none precedes it (``sources``), and
    a read whose producer follows its reader is refused at construction
    (``same_statement_reads``).

    A fresh output must have every address written, which is checked
    without a visit where it can be: the output's image is counted once,
    ``image_size``, and compared with the array's size; where they differ
    the array's addresses are walked in index order to the first one no
    update writes, the array's size at worst, and the refusal names it.

    >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("c", ""), "k")
    >>> program = Program({"k": 3}, [dot], outputs=("c",))
    >>> program.work, program.compulsory
    (3, 7)
    >>> update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
    >>> in_place = Program({"i": 2, "j": 2}, [update], ("A",), in_place=("A",))
    >>> in_place.inputs, in_place.compulsory, in_place.sources(Point("A", (0, 1)))
    (('u', 'v', 'A'), 12, (Word(array='u', indices=(0,)), Word(array='v', indices=(1,)), Word(array='A', indices=(0, 1))))
    >>> fresh = Program({"i": 2, "j": 2}, [update], ("A",))
    >>> fresh.inputs, fresh.compulsory, fresh.sources(Point("A", (0, 1)))[-1]
    (('u', 'v'), 8, Word(array='A', indices=(0, 1)))
    >>> outer = Statement(output=Access("C", "ij"), operands=(Access("a", "i"), Access("b", "j")), reduction="", function=lambda x, y: x * y)
    >>> outer_product = Program({"i": 2, "j": 3}, [outer], ("C",))
    >>> outer_product.inputs, outer_product.compulsory, outer_product.sources(Point("C", (1, 2)))
    (('a', 'b'), 11, (Word(array='a', indices=(1,)), Word(array='b', indices=(2,))))
    >>> pair = Statement(output=Access("C", "i"), operands=(Access("A", "i"), Access("A", "i", offsets=(1,))), reduction="", function=lambda x, y: x + y)
    >>> shifted = Program({"i": 2}, [pair], ("C",), shapes={"A": (3,)})
    >>> shifted.tensors["A"].shape, shifted.words(Point("C", (1,)))
    ((3,), (Word(array='A', indices=(1,)), Word(array='A', indices=(2,)), Word(array='C', indices=(1,))))
    >>> trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
    >>> p = Program({"i": 3, "j": 2, "k": 3}, [trmm], ("C",))
    >>> len(list(p.points("C"))), next(p.points("C"))  # k <= i: twelve points, not eighteen; the generator is lazy.
    (12, Point(statement='C', indices=(0, 0, 0)))
    >>> p.words(Point("C", (0, 1, 1)))  # k = 1 lies outside the ruled domain of C[i,j] at i = 0.
    Traceback (most recent call last):
      ...
    ValueError: out-of-domain update: Point(statement='C', indices=(0, 1, 1))
    >>> nest = Statement(Access("a", "ijk"), Access("b", "ijk"), Access("u", ""), "ijk", order="kij", bounds={"i": ("k+1", "I"), "j": ("k+1", "J")})
    >>> p = Program({"i": 3, "j": 3, "k": 2}, [nest], ("u",))
    >>> p.axes["u"], p.loop_order("u"), [q.indices for q in p.points("u")]  # The declared order is the one order points, rules and indices share.
    ('kij', 'kij', [(0, 1, 1), (0, 1, 2), (0, 2, 1), (0, 2, 2), (1, 2, 2)])
    >>> window = Statement(output=Access("O", "i", offsets=(-1,)), operands=(Access("I", "i", offsets=(-1,)), Access("I", "i"), Access("I", "i", offsets=(1,))), reduction="",
    ...                    function=lambda a, b, c: a + b + c, bounds={"i": (1, "I-1")})
    >>> p = Program({"i": 4}, [window], ("O",), shapes={"I": (4,), "O": (2,)})  # The window keeps I[i-1] and I[i+1] inside I.
    >>> list(p.points("O"))
    [Point(statement='O', indices=(1,)), Point(statement='O', indices=(2,))]
    >>> from dataclasses import replace
    >>> Program({"i": 4}, [replace(window, bounds=None)], ("O",), shapes={"I": (4,), "O": (2,)})
    Traceback (most recent call last):
      ...
    ValueError: access I[i-1] leaves I: its i coordinate reaches -1 at i = 0, outside the shape (4,)
    """

    def __init__(
        self, extents: Mapping[str, int], statements: Iterable[Statement], outputs: Iterable[str], *, in_place: Iterable[str] = (),
        shapes: Mapping[str, tuple[int, ...]] | None = None, dimension_aliases: Mapping[str, str] | None = None,
    ):
        self.extents = MappingProxyType(dict(extents))
        if any(not isinstance(axis, str) or len(axis) != 1 or not axis.isalpha() or type(n) is not int or n < 1
               for axis, n in self.extents.items()):
            raise ValueError("expected single-letter axes with positive integral extents")
        aliases = dict(dimension_aliases or {})
        if aliases.keys() - self.extents.keys() or any(
            not isinstance(symbol, str) or not symbol.isidentifier() or symbol in ("S", "X") for symbol in aliases.values()
        ):
            raise ValueError("name declared axes with symbolic identifiers other than S and X")
        named_sizes = {}
        for axis, symbol in aliases.items():
            if named_sizes.setdefault(symbol, self.extents[axis]) != self.extents[axis]:
                raise ValueError(f"axes named {symbol} must have equal extents")
        self.dimension_aliases = MappingProxyType(aliases)
        statements = tuple(statements)
        writers = {s.output.name: s for s in statements}
        if len(writers) != len(statements) or not statements:
            raise ValueError("each statement must produce a fresh tensor")
        self.statements = MappingProxyType(writers)
        self.outputs = tuple(outputs)
        if not self.outputs or not set(self.outputs) <= writers.keys() or len(set(self.outputs)) != len(self.outputs):
            raise ValueError("expected distinct produced tensors as final outputs")
        updated = tuple(in_place)
        if len(set(updated)) != len(updated):
            raise ValueError(f"in_place names an array twice, not {updated!r}")
        declared = {a.name for s in statements for a in s.accesses}
        if not set(updated) <= declared:
            raise ValueError(f"in_place names {', '.join(repr(name) for name in updated if name not in declared)}, which no access declares")
        if not set(updated) <= writers.keys():
            # Naming an array no statement writes would say nothing: every such array is an input already.
            raise ValueError(f"in_place names {', '.join(repr(name) for name in updated if name not in writers)}, which no statement "
                             "writes; an array no statement writes is an input already")
        self._in_place = frozenset(updated)
        stated = {} if shapes is None else dict(shapes)
        for array, shape in stated.items():
            if (not isinstance(shape, (tuple, list)) or not shape or any(type(n) is not int or n < 1 for n in shape)):
                raise ValueError(f"stated shapes are positive integral extents per dimension, not {array}: {shape!r}")
        stated = {array: tuple(shape) for array, shape in stated.items()}
        if not set(stated) <= declared:
            raise ValueError(f"shapes names {', '.join(repr(name) for name in stated if name not in declared)}, which no access declares")
        # An array some access offsets has its shape stated by the caller; every other array takes the extents of its axes.
        shifted = {a.name for s in statements for a in s.accesses if a.has_offsets}
        tensors = {}
        domains = {}
        rules = {}
        works: dict[str, int] = {}  # The work of each statement, counted as its rule is parsed.
        self._reaches: dict[str, dict[str, tuple[int, int] | None]] = {}  # Per axis of each statement the coordinates it takes, as the array's addresses are cut to the shape by them.
        for s in statements:
            name = s.output.name
            axes = s.output.axes + s.reduction
            if len(axes) != len(set(axes)) or not set(axes) <= self.extents.keys():
                raise ValueError(f"invalid free or reduction axes for {name}")
            if s.order is not None and sorted(s.order) != sorted(axes):
                raise ValueError(f"the loop order of {name} is a permutation of its axes {axes!r}, not {s.order!r}")
            # The declared order is the one order the points, the rules and a point's indices share; without one the free axes
            # keep the extents' order and the reduction its own.
            domains[name] = s.order or "".join(axis for axis in self.extents if axis in axes)
            rules[name] = parse_rule(name, axes, s.order or _default_order(domains[name], s.reduction), self.extents, s.bounds)
            # The work is counted as the rule is parsed, so a declaration whose bounds cannot be ordered is refused here.
            works[name] = count(rules[name])
            self._reaches[name] = reaches(rules[name])
            for a in s.operands:
                # A reader before its producer is a forward read, unless the producer updates an input in
                # place: the reader then reads the array's first version. The listed output reads the
                # statement's own previous version, which needs no producer before it, and a read of the
                # statement's own array through another access is checked below against the loop order.
                if a.name in writers and a.name not in tensors and a.name != name and a != s.output and not self.updates_in_place(a.name):
                    raise ValueError(f"{name} needs a preceding producer of {a.name}")
            for a in s.accesses:
                if (not isinstance(a.name, str) or not a.name or not isinstance(a.axes, str)
                        or not set(a.axes) <= set(axes) or len(a.axes) != len(set(a.axes))):
                    raise ValueError(f"invalid access {a} in {name}")
                derived = tuple(self.extents[axis] for axis in a.axes)
                shape = derived
                if a.name in stated:
                    shape = stated[a.name]
                    if len(shape) != len(a.axes):
                        raise ValueError(f"access {_spelled(a)} needs {len(a.axes)} dimension"
                                         f"{'s' if len(a.axes) != 1 else ''}, but the stated shape of {a.name} is {shape}")
                    if a.name not in shifted and shape != derived:
                        raise ValueError(f"stated shape {shape} of {a.name} disagrees with the shape {derived} its accesses' axes give")
                if tensors.setdefault(a.name, Tensor(a.name, shape)).shape != shape:
                    raise ValueError(f"access {_spelled(a)} needs shape {shape}, "
                                     f"but {a.name} has shape {tensors[a.name].shape}")
                # Every access lies inside its array at every point of the domain: each coordinate runs from the least to the
                # greatest value its axis takes over the domain, shifted by the offset, so the bounds settle it without a visit.
                if works[name] == 0:
                    continue  # No point exists, so no access happens.
                for axis, offset, n in zip(a.axes, a.offsets, shape):
                    least, greatest = self._reaches[name][axis]
                    if least + offset < 0:
                        leaving = f"its {axis} coordinate reaches {least + offset} at {axis} = {least}"
                    elif greatest + offset >= n:
                        leaving = f"its {axis} coordinate reaches {greatest + offset} at {axis} = {greatest}"
                    else:
                        continue
                    if (least, greatest) != (0, self.extents[axis] - 1):
                        leaving += f", where {axis} runs over {least}..{greatest} in the domain of {name}"
                    raise ValueError(f"access {_spelled(a)} leaves {a.name}: {leaving}, outside the shape {shape}" + (
                        "" if a.name in stated else f", which the extents of its axes give; state the shape of {a.name} with shapes"))
            if works[name]:
                # A read of the statement's own array through another access names the address's first update against its first reader over the array's shape.
                self._refuse_a_reader_before_the_first_update(name, s, rules[name], tensors[s.output.name].shape)
        # Each address of such an array is selected at as many points as any other: no access offsets it and no ruled statement reads it.
        varying = shifted | {a.name for s in statements if s.bounds for a in s.operands}
        uses = {}
        for s in statements:
            if not s.bounds:
                axes = domains[s.output.name]
                for a in s.operands:
                    if a.name not in varying:
                        uses[a.name] = uses.get(a.name, 0) + prod(self.extents[axis] for axis in axes if axis not in a.axes)
        self._work = MappingProxyType(works)
        self.axes = MappingProxyType(domains)
        self._rules = MappingProxyType(rules)
        self._chain_order = MappingProxyType({name: "".join(axis for axis in self.loop_order(name) if axis in self.statements[name].reduction) for name in rules})
        self._common_chain_length = {name: prod(self.extents[axis] for axis in chain) for name, chain in self._chain_order.items() if not self.statements[name].bounds}
        self._reaches = MappingProxyType({name: MappingProxyType(axes) for name, axes in self._reaches.items()})
        self._chain_lengths: dict[Word, int] = {}  # The length of each address's chain over a ruled domain, as it is asked for.
        self._products: dict[Word, tuple[range, ...] | None] = {}  # Per ruled address the ranges of its chain's axes where the chain is their product, as it is asked for.
        self._steps: dict[Point, int] = {}  # The position of each update in its chain, as it is asked for.
        self._words: dict[Point, tuple[Word, ...]] = {}  # The addresses of each update of a ruled statement, as they are asked for.
        self._pinned: dict[str, int] = {}  # Per ruled statement the pin's work, which never clips and sums an empty range, as it is asked for.
        self._images: dict[tuple[str, Access], ImageSize] = {}  # The image of each access, as it is asked for.
        self._shared_images: dict[frozenset[tuple[str, Access]], int] = {}  # The addresses each set of accesses of one array share, as it is asked for.
        self._read: dict[str, int] = {}  # Per input array the addresses read at version 0, as it is asked for.
        self._visited: dict[str, frozenset[tuple[str, Access]]] = {}  # Per input array whose floor visited its addresses, the accesses whose images the visit united.
        self.tensors = MappingProxyType(tensors)
        self.inputs = tuple(name for name in tensors if name not in writers or self.updates_in_place(name))
        self.uses_per_word = MappingProxyType(uses)
        for s in statements:
            # Every address of a fresh array is written by some update, so every address a read names is written or is an
            # input's; an array updated in place may keep addresses no update writes at their input value.
            name = s.output.name
            shape = tensors[name].shape
            if name in self._in_place:
                continue
            if s.bounds:
                self._require_fresh_output(s)
                continue
            image = self._image(s.output)
            for d, (axis, indices, n) in enumerate(zip(s.output.axes, image, shape)):
                    if indices.start > 0 or indices.stop < n:
                        first = Word(name, tuple(0 if e != d or indices.start > 0 else indices.stop for e in range(len(shape))))
                        raise ValueError(f"no update of {name} writes {_address(first)}: {_spelled(s.output)} reaches "
                                         f"{indices.start}..{indices.stop - 1} on {axis} and the shape of {name} is {shape}; name the "
                                         "array in in_place for its unwritten addresses to keep their input value")

    def _require_fresh_output(self, statement: Statement) -> None:
        """Refuse a fresh output of a ruled statement that leaves an address unwritten, naming the first in index order.

        The output's image (``image_size``) is compared with the array's
        size; where they differ, each address is read back through the
        output access, from the first, and kept when some point of the ruled
        domain selects it, which a search over the other axes decides
        exactly, until one is not. Every address of a fresh array must be
        written by some update; an array updated in place keeps its
        unwritten addresses at their input value.
        """
        output = statement.output
        name, rule = output.name, self._rules[statement.output.name]
        if self.image_size(name, output).addresses == self.tensors[name].size:
            return
        for indices in product(*(range(n) for n in self.tensors[name].shape)):
            if not self._selects(rule, output, indices):
                raise ValueError(f"no update of {name} writes {_address(Word(name, indices))}: no point of the ruled domain selects it "
                                 f"through {_spelled(output)} and the shape of {name} is {self.tensors[name].shape}; name the array in "
                                 "in_place for its unwritten addresses to keep their input value")

    def _selects(self, rule, access: Access, indices: tuple[int, ...]) -> bool:
        """Tell whether some point of a ruled domain selects an address of an array through an access: its fibre is not empty."""
        fixed = {axis: index - offset for axis, offset, index in zip(access.axes, access.offsets, indices, strict=True)}
        if any(not 0 <= value < self.extents[axis] for axis, value in fixed.items()):
            return False
        return rule.has_point({rule.loop_order.index(axis): value for axis, value in fixed.items()})

    def _refuse_a_reader_before_the_first_update(self, name: str, statement: Statement, rule: Rule, shape: tuple[int, ...]) -> None:
        """Refuse a read of the statement's own array, through another access than its listed output, where some address's first reader through that access precedes the address's first producer, naming the two; ``shape`` is the array's.

        Rule A, in its strict address-space form: an address x of the
        array has a first producer, the least update of x in the loop
        order, the least point of the statement's domain with the output's
        coordinates held at x, and a first reader, the least point of the
        domain with the read's coordinates held at x; the read is refused
        exactly where both exist and the reader comes strictly before the
        producer, since it would then see the input where the statement
        writes the address later. Every other such read is accepted: one
        whose address has an update before its reader sees the last one
        (``_earlier_update``), an address no update writes stays the input
        word, and a reader that is itself the address's first update,
        over a chain of one step or many, reads version 0 there as a listed
        output does at its first step. Decided by counts on the affine
        structure, no update is visited: the first producer is followed
        axis by axis in loop order (``_first_update_cases``), and for each
        case and each axis of the loop order the pairs of an address and a
        reader of it are counted whose reader agrees with the producer on
        the axes before and is lower there; a positive count refuses.
        Where a projection or a count cannot order the bounds, the read is
        refused by name with them.
        """
        for access in self.same_statement_reads(name):
            try:
                self._require_first_reader_after_first_update(name, statement, rule, access, shape)
            except NoFormula as refused:
                raise ValueError(self._unorderable_read(name, statement, access, refused)) from None

    def _require_first_reader_after_first_update(self, name: str, statement: Statement, rule: Rule, access: Access, shape: tuple[int, ...]) -> None:
        """Refuse a read once, for some case of an address's first update and some axis of the loop order, a reader of the address through ``access`` comes before that update; raise ``NoFormula`` where the bounds cannot be ordered to count the readers. ``shape`` is the array's.

        The chain and the fibre are each the statement's domain with an
        access's coordinates held, built over the array's coordinates by
        ``concatenate``. A reader's coordinate is the coordinate less the
        read's offset on an axis the read selects, and a free axis of the
        fibre otherwise; the first update's is the coordinate less the
        output's offset on an output axis, and the case's function of the
        coordinates on a chain axis. The reader agrees on an axis where the
        two are equal, and is lower at the next where the update's
        coordinate exceeds its by one at least.
        """
        output = statement.output
        rank, order = len(shape), rule.loop_order
        chain, conditions = concatenate((rule,), ([order.index(axis) for axis in output.axes],), (output.offsets,), shape, output.name)
        fibre, fibre_conditions = concatenate((rule,), ([order.index(axis) for axis in access.axes],), (access.offsets,), shape, output.name)
        width = len(fibre.loop_order)
        selected = {order.index(axis): dimension for dimension, axis in enumerate(access.axes)}
        axes = [position for position in range(len(order)) if order[position] not in output.axes]
        free = [position for position in range(len(order)) if position not in selected]

        def unit(position: int) -> tuple[int, ...]:
            """Give the coefficient vector of the fibre system's axis at ``position``, a function of that axis alone."""
            return tuple(int(p == position) for p in range(width))

        def over_fibre(value: Affine) -> Affine:
            """Write a function of the array's coordinates over the fibre system's axes."""
            return Affine(value.constant, (*value.terms, *(0 for _ in range(width - rank))))

        reader = {position: Affine(-access.offsets[selected[position]], unit(selected[position])) if position in selected else Affine(0, unit(rank + free.index(position)))
                  for position in range(len(order))}
        for case, first in self._first_update_cases(self._folded(chain, conditions), rank):
            produced = {}
            for position, axis in enumerate(order):
                if position in axes:
                    produced[position] = first[rank + axes.index(position)]
                else:
                    dimension = output.axes.index(axis)
                    produced[position] = Affine(-output.offsets[dimension], tuple(int(p == dimension) for p in range(rank)))
            for k in range(len(order)):
                earlier = [over_fibre(produced[position]) for position in range(len(order))]
                gs = [*fibre_conditions, *(over_fibre(g) for g in case)]
                gs += [g for position in range(k) for g in (reader[position] - earlier[position], earlier[position] - reader[position])]
                gs.append(earlier[k] - reader[k] - Affine(1, (0,) * width))
                if count(fibre, conditions=[Condition(g) for g in gs]):
                    raise ValueError(self._forward_read(name, statement, access, produced, rule))

    def _folded(self, system: Rule, conditions: Sequence[Affine]) -> Rule:
        """Give the system with each condition of ``concatenate`` read as a bound on the latest axis it names, as ``count`` reads one; raise ``NoFormula`` where one orders no bound.

        Every such condition keeps a selected coordinate inside a bound of
        its axis and so names that coordinate, hence an axis of the system;
        a constant condition cannot arise.
        """
        lower: list[tuple[int, Bound]] = []
        upper: list[tuple[int, Bound]] = []
        for g in conditions:
            latest = max((position for position, coefficient in enumerate(g.terms) if coefficient), default=-1)
            if latest < 0:
                continue
            read = as_bound(g, latest, system.loop_order)
            if read is None:
                raise NoFormula(f"cannot order the bounds of {system.name}: {undecided(g, system.loop_order)}, and no bound on one axis orders it")
            (lower if read[0] else upper).append((latest, read[1]))
        return holding(system, lower, upper) if lower or upper else system

    def _first_update_cases(self, system: Rule, rank: int) -> list[tuple[tuple[Affine, ...], dict[int, Affine]]]:
        """List the cases of the first point, in loop order, of every nonempty section of a system over an array's coordinates and free axes: the conditions on the coordinates under which the section is nonempty, and the first point's coordinate on each free axis as a function of them.

        The first point is found axis by axis in loop order: a free axis
        takes the least value at which the axes inside it are nonempty,
        which is the greatest lower bound of the section projected onto the
        coordinates and that axis, exact by elimination; each lower bound
        is a case, the axis is held at it for the axes inside it
        (``held_at``), and the conditions that it is the greatest and that
        the range is not empty are kept, with the conditions the
        projections put on the coordinates. Where two bounds tie the cases
        overlap, which a decision by a positive count admits. A condition
        the projection cannot read as a bound raises ``NoFormula``.

        >>> from deinsum._domain_image import concatenate
        >>> from deinsum import lu
        >>> p = lu(5)
        >>> rule, output = p._rules["A"], p.statements["A"].output
        >>> chain, conditions = concatenate((rule,), ([rule.loop_order.index(axis) for axis in output.axes],), (output.offsets,), p.tensors["A"].shape, "A")
        >>> [(len(case), {position: value.spell("ij") for position, value in first.items()}) for case, first in p._first_update_cases(p._folded(chain, conditions), 2)]
        [(2, {2: '0'})]
        """
        def on_coordinates(bound: Bound) -> Affine:
            """Read a bound on the coordinates or on the free axis as a function of the coordinates alone, which a bound names with it."""
            return Affine(bound.value.constant, bound.value.terms[:rank])

        def clip(bound: Bound, axis: int, side: int, rule: Rule) -> bool:
            """Tell whether a bound is the clip on the coordinate ``axis``, zero below or the extent less one above, which the shape box carries anyway."""
            return not any(bound.value.terms) and bound.value.constant == (0 if side == 0 else rule.extents[axis] - 1)

        def carried(rule: Rule) -> list[Affine]:
            """Read back, as the conditions they were, the bounds a system or its projection puts on the coordinates beyond the clip."""
            conditions = []
            for axis in range(rank):
                coordinate = Affine(0, tuple(int(p == axis) for p in range(rank)))
                conditions += [coordinate - on_coordinates(bound) for bound in rule.lower[axis] if not clip(bound, axis, 0, rule)]
                conditions += [on_coordinates(bound) - coordinate for bound in rule.upper[axis] if not clip(bound, axis, 1, rule)]
            return conditions

        def holding_upright(conditions: Sequence[Affine]) -> tuple[Affine, ...]:
            """Keep the conditions that can decide a case, those naming an axis or a negative constant; one that holds, as a clip gives, decides nothing."""
            return tuple(g for g in conditions if any(g.terms) or g.constant < 0)

        cases: list[tuple[tuple[Affine, ...], dict[int, Affine], Rule]] = [(holding_upright(carried(system)), {}, system)]
        for position in range(rank, len(system.loop_order)):
            following = []
            for kept, first, current in cases:
                projected = projection(current, (*range(rank), position))
                if projected is None:
                    continue  # No section in this case: nothing to read through it.
                lows = list(dict.fromkeys(on_coordinates(bound) for bound in projected.lower[rank]))  # The free axis follows the coordinates in the projection.
                highs = [on_coordinates(bound) for bound in projected.upper[rank]]
                for low in lows:
                    value = Affine(low.constant, (*low.terms, *(0 for _ in range(len(current.loop_order) - rank))))
                    kept_here = holding_upright((*kept, *carried(projected), *(low - other for other in lows if other != low), *(high - low for high in highs)))
                    following.append((kept_here, {**first, position: low}, held_at(current, position, value)))
            cases = following
        return [(kept, first) for kept, first, _ in cases]

    def _forward_read(self, name: str, statement: Statement, access: Access, first: Mapping[int, Affine], rule: Rule) -> str:
        """Spell the refusal of a same-statement read whose first reader precedes its address's first update: the reader's coordinates and the update's, in loop order, as functions of the output's axes naming the address; an axis the read leaves free, on which the reader takes any coordinate, is a question mark."""
        output = statement.output
        order = rule.loop_order

        def spelt(value: Affine) -> str:
            """Spell a function of the address's coordinates in the output's axes, the output's offsets taken off them."""
            constant = value.constant + sum(coefficient * offset for coefficient, offset in zip(value.terms, output.offsets, strict=True))
            return Affine(constant, value.terms).spell(output.axes)

        produced = [spelt(first[position]) for position in range(len(order))]
        reader = ["?" if axis not in access.axes else spelt(Affine(-access.offsets[access.axes.index(axis)], tuple(int(other == access.axes.index(axis)) for other in range(len(output.axes)))))
                  for axis in order]
        return (f"{name} reads {output.name} through {_spelled(access)} before its producer: in the loop order {''.join(order)} a reader at "
                f"({', '.join(reader)}) can come before the first update ({', '.join(produced)}) of the address it reads, which the statement "
                "writes later; a same-statement read's first reader must not precede the address's first update")

    def _unorderable_read(self, name: str, statement: Statement, access: Access, refused: NoFormula) -> str:
        """Spell the refusal of a same-statement read whose address's first update cannot be placed against its first reader: the bounds a projection or a count could not order."""
        output = statement.output
        return (f"{name} reads {output.name} through {_spelled(access)}, and the bounds of {name} cannot be ordered to place the first reader of "
                f"the address it reads against the address's first update: {refused}; a same-statement read's first reader must not precede "
                "the address's first update")

    @property
    def compulsory(self) -> int:
        """Return the compulsory traffic in scalar words: input addresses a read names at version 0 plus output addresses an update writes.

        No legal trace transfers less. Version 0 of an address exists only in
        slow memory, so each input address that some read names before any
        update overwrites it costs a load: an array no statement writes is
        charged at every address a read names, and one updated in place where
        a statement declared before the update reads it, or the update's own
        first step does where the statement accumulates; an assignment
        overwrites unread. Each address of a final output that its statement
        writes costs a store, so one updated in place leaves its unwritten
        addresses in slow memory. Intermediates are charged nothing. Every
        count is exact and visits no update: over rectangular domains the
        images are boxes and their unions and differences are box
        arithmetic, and where a ruled statement reads or writes an array,
        each image is the projection of its domain (``image_size``), their
        unions and differences inclusion and exclusion over intersections
        counted on copies of the domains; only where one of these counts is
        refused, a union's terms exceed the budget, or a writer that assigns
        reads through another access the address it writes, are the array's
        addresses visited, which ``enumerated_images`` records. Where arrays
        are read and written whole it is the sum of the inputs' and outputs'
        sizes.

        A statement reading its own array through another access than its
        listed output is charged as any read is, by the version it finds: an
        unwritten address at every point, and the address the reader's own
        update writes where no earlier update of it precedes the reader,
        both at version 0. A writer that accumulates is charged that address
        by its first step already; one that assigns reads it through the
        other access, and since no image of that access carries those
        addresses alone, the array is visited where there are any.

        >>> shifted = Statement(output=Access("O", "i", offsets=(1,)), operands=(Access("I", "i"),), reduction="", function=lambda a: a)
        >>> p = Program({"i": 4}, [shifted], ("O",), in_place=("O",), shapes={"O": (5,)})
        >>> p.compulsory  # I[0..3] read, 4, and O[1..4] stored, 4: O is overwritten unread and O[0] never leaves slow memory.
        8
        >>> trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
        >>> Program({"i": 4, "j": 3, "k": 4}, [trmm], ("C",)).compulsory  # A's triangle 10, B whole 12 and C whole 12.
        34
        """
        read, stored = self._compulsory_addresses()
        return sum(read.values()) + sum(stored.values())

    def _compulsory_addresses(self) -> tuple[Mapping[str, int], Mapping[str, int]]:
        """Count per input array the addresses read at version 0 and per final output the addresses an update writes."""
        read = {name: self._read_addresses(name) for name in self.inputs}
        stored = {name: self.image_size(name, self.statements[name].output).addresses for name in self.outputs}
        return MappingProxyType(read), MappingProxyType(stored)

    def image_size(self, name: str, access: Access) -> ImageSize:
        """Count the addresses of an access's array that the access selects over a statement's domain, exactly and without visiting an update.

        Over a rectangular domain the image is the box of each selected
        axis's extent shifted by the offset. Over a ruled one it is the
        projection of the domain onto the selected axes in loop order,
        taken by elimination: each other axis, from the innermost outward,
        runs over the interval between its bounds and leaves a condition
        wherever that interval may be empty, until a ruled domain on the
        selected axes remains, which is summed in closed form. Where a
        condition names two axes and is no bound on one of them the
        elimination is refused, and each address of the array the access's
        axes reach, shifted by the offset, is kept when some point of the
        domain selects it: exact as well, at a cost in the array's size.
        ``formula`` says whether a count gave the size everywhere the
        compulsory floor uses this image: an input array's floor is taken
        first (``_read_addresses``), since where it visits the array's
        addresses every access whose images it united is counted by visiting.

        >>> trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
        >>> p = Program({"i": 4, "j": 3, "k": 4}, [trmm], ("C",))
        >>> [size.addresses for size in (p.image_size("C", access) for access in p.statements["C"].accesses)]  # A's triangle, B and C whole.
        [10, 12, 12]
        >>> p.image_size("C", Access("B", "kj"))
        ImageSize(addresses=12, formula=True)
        >>> short = Statement(Access("a", "ij"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i-2")})
        >>> q = Program({"i": 6, "j": 6}, [short], ("s",), in_place=("s",))
        >>> [size.addresses for size in (q.image_size("s", access) for access in q.statements["s"].accesses)]  # a's triangle off the diagonal, b[0..2] and s[3..5].
        [6, 3, 3]
        >>> p.image_size("C", Access("B", "jk"))
        Traceback (most recent call last):
          ...
        ValueError: B[j,k] is no access of C: it declares A[i,k], B[k,j], C[i,j]
        """
        self.statement(name)
        if access not in self.statements[name].accesses:
            raise ValueError(f"{_spelled(access)} is no access of {name}: it declares "
                             f"{', '.join(_spelled(a) for a in self.statements[name].accesses)}")
        if (name, access) not in self._images:
            if access.name in self.inputs:
                self._read_addresses(access.name)  # Where the floor visits the array, this image counts by visiting too.
            size = (self._ruled_image(name, access) if self.statements[name].bounds
                    else ImageSize(addresses=prod(len(indices) for indices in self._image(access)), formula=True))
            self._images[name, access] = ImageSize(addresses=size.addresses, formula=size.formula and (name, access) not in self._visited.get(access.name, ()))
        return self._images[name, access]

    def _ruled_image(self, name: str, access: Access) -> ImageSize:
        """Take the image of an access over a ruled domain by elimination, or by enumeration where that is refused."""
        rule = self._rules[name]
        try:
            projected = projection(rule, sorted(rule.loop_order.index(axis) for axis in access.axes), name=name)
            return ImageSize(addresses=0 if projected is None else count(projected), formula=True)
        except NoFormula:
            addresses = product(*self._address_ranges(name, access))
            return ImageSize(addresses=sum(self._selects(rule, access, address) for address in addresses), formula=False)

    @property
    def enumerated_images(self) -> tuple[tuple[str, Access], ...]:
        """List the accesses whose image the compulsory floor takes by visiting the array's addresses, each ``(statement, access)`` in declaration order.

        An image is taken by visiting where its projection is refused, a
        condition naming two axes that no bound on one of them gives, where
        a union of images it enters splits into more terms than the
        budget, or where a statement that assigns reads, through it, the
        address it writes; the size is exact either way, and ``image_size``
        says ``formula=False`` for each. The floor is taken first, so the
        list is complete.

        >>> trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
        >>> Program({"i": 4, "j": 3, "k": 4}, [trmm], ("C",)).enumerated_images
        ()
        """
        return tuple(dict.fromkeys((name, access) for name, statement in self.statements.items() for access in statement.accesses
                                   if not self.image_size(name, access).formula))

    def _address_ranges(self, name: str, access: Access) -> tuple[range, ...]:
        """Give per dimension the addresses an access reaches over a ruled domain: the coordinates its axis takes, shifted by the offset, inside the array since construction refuses an access that leaves it."""
        ranges = []
        for axis, offset in zip(access.axes, access.offsets, strict=True):
            reach = self._reaches[name][axis]
            least, greatest = (0, -1) if reach is None else (reach[0] + offset, reach[1] + offset)
            ranges.append(range(least, greatest + 1))
        return tuple(ranges)

    def _reads_of(self, name: str) -> tuple[tuple[str, Access], ...]:
        """List the images of an array: each ``(statement, access)`` reading it as an operand, once each, in declaration order."""
        return tuple(dict.fromkeys((statement.output.name, access) for statement in self.statements.values()
                                   for access in statement.operands if access.name == name))

    def _first_reads(self, images: Sequence[tuple[str, Access]], writer: Statement | None) -> _FirstReads:
        """Sort an array's read images by the floor's rule for the first version of its addresses (``_FirstReads``), the writer updating the array in place or ``None`` where no statement writes it."""
        if writer is None:
            return _FirstReads(tuple(images), (), (), ())
        written = (writer.output.name, writer.output)
        before = tuple(image for image in images if self.precedes(image[0], writer.output.name))
        later = tuple(image for image in images if not self.precedes(image[0], writer.output.name))
        # A writer that accumulates is charged each address it writes by its first step. One that assigns reads version 0
        # only where one of its own accesses selects the address at the same point.
        own = () if writer.accumulates else tuple((writer.output.name, access) for access in self.same_statement_reads(writer.output.name))
        return _FirstReads((*before, written) if writer.accumulates else before, later, (*before, written), own)

    def _read_addresses(self, name: str) -> int:
        """Count the addresses of an input array that some read names at version 0, exactly and without visiting an update.

        The rule is ``_FirstReads``, applied three ways. Where every
        statement concerned is rectangular the images are boxes
        (``_image``) and the unions and the difference are box arithmetic.
        Otherwise each union is inclusion and exclusion over the images,
        each intersection one count over a copy of each access's domain per
        access, the copies made to agree in array coordinates (``_shared``).
        Where any of these counts is refused, a union's terms exceed the
        budget, or a writer that assigns selects through another access the
        address it writes, which no image carries, the array's addresses are
        visited instead and each is decided by the same rule through each
        read's fibre and the writer's own point, exact either way;
        ``_visited`` then records the accesses, which
        ``enumerated_images`` lists. Answered once per array.
        """
        if name not in self._read:
            reads = self._first_reads(self._reads_of(name), self.statements.get(name))
            writer = self.statements.get(name)
            if reads.own and self._selects_own(name, reads.own):
                self._visited[name] = frozenset([*reads.first, *reads.later, *reads.outside])
                read = self._visited_reads(name, reads)
            elif (writer is None or not writer.bounds) and all(not self.statements[reader].bounds for reader, _ in reads.first + reads.later):
                def boxes(images):
                    """Give the box of each image's access over the rectangular domain of its statement."""
                    return [self._image(access) for _, access in images]
                read = (_box_size(self.tensors[name].shape, boxes(reads.first))
                        + _box_size(self.tensors[name].shape, boxes(reads.later), boxes(reads.outside)))
            else:
                try:
                    read = (self._united([image] for image in reads.first) + self._united([image] for image in reads.later)
                            - self._united([late, early] for late in reads.later for early in reads.outside))
                except NoFormula:
                    self._visited[name] = frozenset([*reads.first, *reads.later, *reads.outside])
                    read = self._visited_reads(name, reads)
            self._read[name] = read
        return self._read[name]

    def _united(self, groups: Iterable[Sequence[tuple[str, Access]]]) -> int:
        """Count the addresses in some group's intersection of images by inclusion and exclusion over the groups, each intersection counted once; raise ``NoFormula`` where the terms are more than the budget of terms."""
        groups = tuple(tuple(group) for group in groups)
        if 2 ** len(groups) - 1 > _TERMS:
            raise NoFormula(f"the union of {len(groups)} groups of images splits into more terms than {_TERMS}")
        total = 0
        for size in range(1, len(groups) + 1):
            for chosen in combinations(range(len(groups)), size):
                total += (-1) ** (size + 1) * self._shared(frozenset(image for group in chosen for image in groups[group]))
        return total

    def _shared(self, accesses: frozenset[tuple[str, Access]]) -> int:
        """Count the addresses in the intersection of the images of several accesses of one array, once per set of accesses."""
        if accesses not in self._shared_images:
            declared = tuple(self.statements)
            ordered = sorted(accesses, key=lambda image: (declared.index(image[0]), self.statements[image[0]].accesses.index(image[1])))
            self._shared_images[accesses] = self._intersection(ordered)
        return self._shared_images[accesses]

    def _intersection(self, copies: Sequence[tuple[str, Access]]) -> int:
        """Count the addresses several accesses of one array share: one copy of each access's statement's domain per access, built over the array's coordinates so that every copy selects the same address, with every other axis eliminated and what remains counted; raise ``NoFormula`` where either is."""
        rules = [self._rules[reader] for reader, _ in copies]
        selections = [[rule.loop_order.index(axis) for axis in access.axes] for rule, (_, access) in zip(rules, copies)]
        shape = self.tensors[copies[0][1].name].shape
        system, conditions = concatenate(rules, selections, [access.offsets for _, access in copies], shape, copies[0][1].name)
        projected = projection(system, range(len(shape)), conditions, copies[0][1].name)
        return 0 if projected is None else count(projected)

    def _selects_own(self, name: str, own: Sequence[tuple[str, Access]]) -> bool:
        """Tell whether to visit an array because a writer that assigns may read version 0 of the address it writes through one of ``own``, its own accesses: so where one selects that address at some point, and where the bounds leave that undecided."""
        for _, access in own:
            try:
                if self._own_selection(name, access):
                    return True
            except NoFormula:
                return True
        return False

    def _own_selection(self, name: str, access: Access) -> bool:
        """Tell whether some point of an assigning statement's domain selects, through ``access``, the address its output writes there; raise ``NoFormula`` where the bounds leave it undecided.

        On a dimension the access maps as the output does the two
        coordinates agree everywhere or nowhere, by their offsets. On any
        other they are equal on a diagonal of the domain, and the points of
        the domain on every diagonal are counted in closed form: a
        statement that assigns has no reduction axis, so each of its
        addresses names one point and the count is of addresses.
        """
        rule, output = self._rules[name], self.statements[name].output
        conditions = []
        for axis, offset, other, shift in zip(output.axes, output.offsets, access.axes, access.offsets, strict=True):
            if axis == other:
                if offset != shift:
                    return False
                continue
            terms = [0] * len(rule.loop_order)
            terms[rule.loop_order.index(axis)] += 1
            terms[rule.loop_order.index(other)] -= 1
            equal = Affine(offset - shift, tuple(terms))
            conditions += [Condition(equal), Condition(-equal)]
        return not conditions or bool(count(rule, conditions=conditions))

    def _writes_and_selects(self, name: str, access: Access, address: tuple[int, ...]) -> bool:
        """Tell whether the point of an assigning statement that writes an address lies in its domain and selects the address too through ``access``, so that its update reads version 0 there."""
        rule, output = self._rules[name], self.statements[name].output
        held = self._output_coordinates(output, Word(output.name, address))
        if any(not 0 <= value < self.extents[axis] for axis, value in held.items()):
            return False
        return (rule.contains(tuple(held[axis] for axis in rule.loop_order))
                and access.coordinates(tuple(held[axis] for axis in self.axes[name]), self.axes[name]) == address)

    def _visited_reads(self, name: str, reads: _FirstReads) -> int:
        """Count an array's addresses read at version 0 by visiting each and deciding it by the rule (``_FirstReads``), through each read's fibre and the writer's own point."""
        selects = self._selects
        read = 0
        for address in product(*(range(n) for n in self.tensors[name].shape)):
            read += (any(selects(self._rules[reader], access, address) for reader, access in reads.first)
                     or any(self._writes_and_selects(reader, access, address) for reader, access in reads.own)
                     or (any(selects(self._rules[reader], access, address) for reader, access in reads.later)
                         and not any(selects(self._rules[reader], access, address) for reader, access in reads.outside)))
        return read

    @property
    def total_words(self) -> int:
        """Count the words of every tensor: a capacity of at least this admits any legal trace.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("c", ""), "k")
        >>> Program({"k": 2}, [dot], ("c",)).total_words
        5
        """
        return sum(tensor.size for tensor in self.tensors.values())

    @property
    def intermediates(self) -> tuple[str, ...]:
        """List the produced tensors that are neither final outputs nor inputs, in declaration order.

        An array a statement updates in place is an input, never an
        intermediate: no rule permits it to be made again.

        >>> h = Statement(Access("T", "ijk"), Access("v", "k"), Access("h", "ij"), "k")
        >>> y = Statement(Access("h", "ij"), Access("w", "j"), Access("y", "i"), "j")
        >>> Program({"i": 2, "j": 3, "k": 5}, [h, y], ("y",)).intermediates
        ('h',)
        """
        return tuple(name for name in self.statements if name not in self.outputs and not self.updates_in_place(name))

    @property
    def work(self) -> int:
        """Count all prescribed scalar updates."""
        return sum(self.work_of(name) for name in self.statements)

    def statement(self, name: str) -> Statement:
        """Return the statement that produces a tensor, refusing a name the program does not declare.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("s", ""), "k")
        >>> Program({"k": 2}, [dot], ("s",)).statement("s") is dot
        True
        >>> Program({"k": 2}, [dot], ("s",)).statement("C")
        Traceback (most recent call last):
            ...
        ValueError: unknown statement 'C'; the program declares ('s',)
        """
        if name not in self.statements:
            raise ValueError(f"unknown statement {name!r}; the program declares {tuple(self.statements)}")
        return self.statements[name]

    def work_of(self, name: str) -> int:
        """Count the prescribed scalar updates of one statement: the points of its domain, in closed form where it is ruled.

        A rectangular domain gives the product of its extents. A ruled one is
        summed from the innermost axis outward, so the answer costs the same
        at any extents; the count is taken when the program is built, and a
        rule whose bounds cannot be ordered is refused there.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("s", ""), "k")
        >>> program = Program({"k": 3}, [dot], ("s",))
        >>> program.work_of("s"), program.work
        (3, 3)
        >>> triangular = Statement(Access("a", "ij"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i+1")})
        >>> p = Program({"i": 1000, "j": 1000}, [triangular], ("s",))
        >>> p.work_of("s"), 1000 * 1001 // 2
        (500500, 500500)
        >>> p.work_of("v")
        Traceback (most recent call last):
            ...
        ValueError: unknown statement 'v'; the program declares ('s',)
        """
        self.statement(name)
        return self._work[name]

    def _pinned_work(self, name: str) -> int:
        """Give the work of a ruled statement as the pin's ``count_V`` finds it: nested sums over the declared ranges by Faulhaber's polynomials, never cut at the extent, an empty range going negative.

        The report's record compares it with ``work_of``; where they differ
        the pin's expression evaluates to another number than the
        package's, and the record says both.
        """
        if name not in self._pinned:
            self._pinned[name] = pinned(unclipped(self._rules[name]))
        return self._pinned[name]

    def same_as(self, other: "Program") -> bool:
        """Compare two declarations by extents, statements, outputs, the arrays updated in place and the arrays' shapes, ignoring extent insertion order and symbolic family aliases.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("s", ""), "k")
        >>> Program({"k": 2}, [dot], ("s",)).same_as(Program({"k": 2}, [dot], ("s",)))
        True
        >>> Program({"k": 2}, [dot], ("s",)).same_as(Program({"k": 3}, [dot], ("s",)))
        False
        >>> update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
        >>> fresh = Program({"i": 2, "j": 2}, [update], ("A",))
        >>> fresh.same_as(Program(fresh.extents, [update], ("A",), in_place=("A",)))  # A fresh product is no update in place.
        False
        >>> tap = Statement(output=Access("O", "i"), operands=(Access("I", "i"), Access("I", "i", offsets=(1,))), reduction="", function=lambda x, y: x + y)
        >>> Program({"i": 2}, [tap], ("O",), shapes={"I": (3,)}).same_as(Program({"i": 2}, [tap], ("O",), shapes={"I": (4,)}))
        False
        """
        return (dict(self.extents) == dict(other.extents)
                and list(self.statements.values()) == list(other.statements.values())
                and self.outputs == other.outputs
                and dict(self.tensors) == dict(other.tensors)
                and tuple(name for name in self.statements if self.updates_in_place(name))
                == tuple(name for name in other.statements if other.updates_in_place(name)))

    def point(self, name: str, **coordinates: int) -> Point:
        """Address an update by named indices, independent of domain axis order.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("s", ""), "k")
        >>> p = Program({"k": 3}, [dot], ("s",))
        >>> p.point("s", k=1)
        Point(statement='s', indices=(1,))
        >>> p.point("s", j=1)
        Traceback (most recent call last):
        ...
        ValueError: expected coordinates k for s
        """
        axes = self.axes[name]
        if coordinates.keys() != set(axes):
            raise ValueError(f"expected coordinates {axes} for {name}")
        return Point(name, tuple(coordinates[a] for a in axes))

    def loop_order(self, name: str) -> str:
        """Return the loop order of a statement: its declared one, or the default where each reduction keeps its declared order.

        The default leaves the free axes in their domain positions and
        rearranges only the reduction axes. A declared order is also the
        order of ``axes[name]``, so a point's indices share it.

        >>> s = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji")
        >>> Program({"i": 2, "j": 3}, [s], ("s",)).loop_order("s")
        'ji'
        >>> t = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji", order="ij")
        >>> Program({"i": 2, "j": 3}, [t], ("s",)).loop_order("s")
        'ij'
        """
        statement = self.statements[name]
        return statement.order or _default_order(self.axes[name], statement.reduction)

    def points(self, name: str, *, traversal: str | None = None) -> Iterator[Point]:
        """Visit a statement's updates lazily, in a loop order, addressing each in domain axis order.

        The default is ``loop_order(name)``. Over a ruled domain each axis
        runs over the range its bounds give at the coordinates around it, so
        no point outside the domain is made. An explicit ``traversal``
        enumerates the bounding box of the extents in that order and keeps
        the points inside the domain; it may break the declared reduction
        order, and replay rejects the resulting trace.

        >>> s = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji")
        >>> p = Program({"i": 2, "j": 3}, [s], ("s",))
        >>> [p.reduction_step(q) for q in p.points("s")]
        [0, 1, 2, 3, 4, 5]
        >>> [q.indices for q in p.points("s", traversal="ij")]
        [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
        """
        axes = self.axes[name]
        order = self.loop_order(name) if traversal is None else traversal
        if sorted(order) != sorted(axes):
            raise ValueError(f"expected a permutation of {axes}")
        positions = [order.index(a) for a in axes]
        rule = self._rules[name]
        if not self.statements[name].bounds:
            for indices in product(*(range(self.extents[a]) for a in order)):
                yield Point(name, tuple(indices[pos] for pos in positions))
        elif traversal is None:
            for coordinates in nested_points(rule, positions):
                yield Point(name, coordinates)
        else:
            for indices in product(*(range(self.extents[a]) for a in order)):
                if rule.contains(tuple(indices[order.index(a)] for a in rule.loop_order)):
                    yield Point(name, tuple(indices[pos] for pos in positions))

    def words(self, point: Point) -> tuple[Word, ...]:
        """Return the operands' addresses in declared order, then the output's address, at a legal point.

        A listed output appears twice: once among the operands it reads and
        once as the address it writes. A point outside the extents or outside
        a rule of its statement's domain is refused. Over a ruled domain the
        answer is kept per point, as the step is, since a replay asks for it
        several times.

        >>> h = Statement(Access("T", "ijk"), Access("v", "k"), Access("h", "ij"), "k")
        >>> Program({"i": 2, "j": 3, "k": 5}, [h], ("h",)).words(Point("h", (1, 2, 4)))
        (Word(array='T', indices=(1, 2, 4)), Word(array='v', indices=(4,)), Word(array='h', indices=(1, 2)))
        """
        if point in self._words:
            return self._words[point]
        axes = self.axes.get(point.statement)
        if (axes is None or len(point.indices) != len(axes)
                or any(type(i) is not int or not 0 <= i < self.extents[a] for a, i in zip(axes, point.indices))):
            raise ValueError(f"out-of-domain update: {point}")
        if self.statements[point.statement].bounds:
            rule = self._rules[point.statement]
            if not rule.contains(tuple(point.indices[axes.index(a)] for a in rule.loop_order)):
                raise ValueError(f"out-of-domain update: {point}")
        words = tuple(Word(a.name, a.coordinates(point.indices, axes)) for a in self.statements[point.statement].accesses)
        if self.statements[point.statement].bounds:
            self._words[point] = words
        return words

    def chain_axes(self, name: str) -> str:
        """List a statement's reduction axes in loop order, the order of an address's chain of versions.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("c", ""), "k")
        >>> Program({"k": 3}, [dot], ("c",)).chain_axes("c")
        'k'
        >>> nest = Statement(Access("a", "ijk"), Access("b", "ijk"), Access("u", ""), "ijk", order="kij")
        >>> Program({"i": 2, "j": 2, "k": 2}, [nest], ("u",)).chain_axes("u")  # The declared order reorders the reduction.
        'kij'
        """
        self.statement(name)
        return self._chain_order[name]

    def chain_length(self, word: Word) -> int:
        """Count the updates in an address's chain of versions, any length including none.

        The chain is the statement's domain with the output's coordinates
        fixed, read back through the output access as ``producer`` does. An
        address of an array no statement writes, or one no update writes,
        has none. Over a rectangular domain the length is the product of the
        reduction extents at every address; over a ruled one it is counted
        in closed form per address.

        >>> trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
        >>> p = Program({"i": 3, "j": 2, "k": 3}, [trmm], ("C",))
        >>> [p.chain_length(Word("C", (i, 0))) for i in range(3)], p.chain_length(Word("A", (1, 1)))  # C[i,j] has i+1 steps; an input's address none.
        ([1, 2, 3], 0)
        >>> p.chain_length(Word("C", (7, 0)))  # An address outside its array is refused as everywhere.
        Traceback (most recent call last):
          ...
        ValueError: out-of-range word: Word(array='C', indices=(7, 0))
        """
        if word in self._chain_lengths:
            return self._chain_lengths[word]
        self.validate_word(word)
        length = 0
        statement = self.statements.get(word.array)
        if statement is not None:
            coords = self._output_coordinates(statement.output, word)
            rule = self._rules[word.array]
            if all(0 <= coords[axis] < self.extents[axis] for axis in statement.output.axes):
                if self.statements[word.array].bounds:
                    lower, upper = fixing(rule, coords)
                    length = count(rule, lower, upper)
                else:
                    length = prod(self.extents[axis] for axis in self.chain_axes(word.array))
        self._chain_lengths[word] = length
        return length

    def in_domain(self, point: Point) -> bool:
        """Tell whether an update's coordinates lie inside its statement's domain, the extents and every rule.

        >>> trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
        >>> p = Program({"i": 3, "j": 2, "k": 3}, [trmm], ("C",))
        >>> p.in_domain(Point("C", (1, 0, 1))), p.in_domain(Point("C", (1, 0, 2))), p.in_domain(Point("C", (1, 0, 7)))
        (True, False, False)
        """
        axes = self.axes.get(point.statement)
        return (axes is not None and len(point.indices) == len(axes)
                and all(type(i) is int and 0 <= i < self.extents[a] for a, i in zip(axes, point.indices))
                and self._rules[point.statement].contains(self._loop_coordinates(point)))

    def _output_coordinates(self, output: Access, word: Word) -> dict[str, int]:
        """Read an address back through an output access: the point's coordinate on each axis is the address's less the offset."""
        return {axis: index - offset for axis, index, offset in zip(output.axes, word.indices, output.offsets)}

    def _loop_coordinates(self, point: Point) -> tuple[int, ...]:
        """Give an update's coordinates in the loop order of its statement."""
        axes = self.axes[point.statement]
        return tuple(point.indices[axes.index(a)] for a in self._rules[point.statement].loop_order)

    def producer(self, word: Word, step: int = -1) -> Point:
        """Identify the producer of a word's value at a zero-based reduction step.

        ``step=-1`` names the completed value that later statements may read.
        The address is read back through the output access, its offsets
        taken off, so an address no point of the statement writes has none.
        Over a rectangular domain the step is undone by divisions in the
        chain's order; over a ruled one the chain is the statement's domain
        with the output's coordinates held, and where that is a product of
        one range per reduction axis, as TRMM's and LU's chains are, the
        step is undone by divisions on those ranges, found once per address
        by elimination; any other chain, a triangle in two reduction axes,
        is searched on the count of its points before each coordinate. The
        divisions cost the same at any extent and the search the logarithm
        of the extent, so only a chain read as digits answers as fast at a
        thousand as at four. Each answer visits no update.

        >>> h = Statement(Access("T", "ijk"), Access("v", "k"), Access("h", "ij"), "k")
        >>> p = Program({"i": 2, "j": 3, "k": 5}, [h], ("h",))
        >>> p.producer(Word("h", (1, 2)))
        Point(statement='h', indices=(1, 2, 4))
        >>> p.producer(Word("h", (1, 2)), step=0)
        Point(statement='h', indices=(1, 2, 0))
        >>> p.producer(Word("v", (2,)))
        Traceback (most recent call last):
          ...
        ValueError: no producer for Word(array='v', indices=(2,))
        >>> shifted = Statement(output=Access("O", "i", offsets=(1,)), operands=(Access("I", "i"),), reduction="", function=lambda a: a)
        >>> p = Program({"i": 4}, [shifted], ("O",), shapes={"O": (5,)}, in_place=("O",))  # O[i+1] is written at i = 2.
        >>> p.producer(Word("O", (3,)))
        Point(statement='O', indices=(2,))
        >>> p.producer(Word("O", (0,)))  # Written by no update: an address of an array updated in place may keep its input value.
        Traceback (most recent call last):
          ...
        ValueError: no update of O writes O[0]
        >>> trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
        >>> p = Program({"i": 3, "j": 2, "k": 3}, [trmm], ("C",))
        >>> [p.producer(Word("C", (2, 1)), step) for step in range(3)], p.producer(Word("C", (2, 1)))
        ([Point(statement='C', indices=(2, 1, 0)), Point(statement='C', indices=(2, 1, 1)), Point(statement='C', indices=(2, 1, 2))], Point(statement='C', indices=(2, 1, 2)))
        >>> p.producer(Word("C", (0, 1)), step=1)
        Traceback (most recent call last):
          ...
        ValueError: reduction step outside domain
        >>> short = Statement(Access("a", "ij"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i-2")})
        >>> p = Program({"i": 5, "j": 5}, [short], ("s",), in_place=("s",))
        >>> p.chain_length(Word("s", (2,))), p.producer(Word("s", (4,)))  # s[2]'s chain has no update; s[4] sums j < 2.
        (0, Point(statement='s', indices=(4, 1)))
        >>> p.producer(Word("s", (2,)))
        Traceback (most recent call last):
          ...
        ValueError: no update of s writes s[2]
        """
        if word.array not in self.statements:
            raise ValueError(f"no producer for {word}")
        self.validate_word(word)
        s = self.statements[word.array]
        # The output access writes the address its selected coordinate gives with the offset added, so the point's
        # coordinate is the address's less the offset.
        coords = self._output_coordinates(s.output, word)
        if any(not 0 <= coords[axis] < self.extents[axis] for axis in s.output.axes):
            raise ValueError(f"no update of {word.array} writes {_address(word)}")
        chain = self._chain_order[word.array]
        if word.array not in self._common_chain_length:  # Over a ruled domain each address's chain has its own length.
            return self._produce(word, step, coords, chain)
        size = self._common_chain_length[word.array]  # Over a rectangular domain every chain has the same length.
        if step == -1:
            step = size - 1
        if not 0 <= step < size:
            raise ValueError("reduction step outside domain")
        for a in reversed(chain):
            step, coords[a] = divmod(step, self.extents[a])
        return Point(word.array, tuple(coords[a] for a in self.axes[word.array]))

    def _product_ranges(self, word: Word) -> tuple[range, ...] | None:
        """Give per chain axis, in loop order, the coordinates it takes over an address's chain where that chain is the product of these ranges, and ``None`` where it is not.

        The chain is the statement's domain with the output's coordinates
        held, and each range is the projection of that domain onto one chain
        axis, by elimination; the chain is the product of the ranges exactly
        when its count is their product's size, which decides it. A step of
        such a chain is read as digits, the innermost axis least significant,
        and a producer undoes that; a chain of any other shape, a triangle in
        two reduction axes, is searched on the count. Each address is asked once.
        """
        if word not in self._products:
            rule = self._rules[word.array]
            coords = self._output_coordinates(self.statements[word.array].output, word)
            held = holding(rule, *fixing(rule, coords))
            try:
                found = tuple(range_of(held, rule.loop_order.index(axis)) for axis in self._chain_order[word.array])
            except NoFormula:  # The elimination is refused: the chain is searched instead.
                found = None
            ranges = None if found is None or None in found else tuple(found)
            self._products[word] = None if ranges is None or prod(map(len, ranges)) != self.chain_length(word) else ranges
        return self._products[word]

    def _produce(self, word: Word, step: int, coords: dict[str, int], chain: str) -> Point:
        """Find the update of a ruled chain at a step: each reduction axis in turn is a digit of the step where the chain is a product of its axes' ranges (``_product_ranges``), and otherwise the least coordinate at which the count of the chain's points before it passes the step, by a binary search on that count."""
        rule = self._rules[word.array]
        size = self.chain_length(word)
        if not size:
            raise ValueError(f"no update of {word.array} writes {_address(word)}")
        if step == -1:
            step = size - 1
        if not 0 <= step < size:
            raise ValueError("reduction step outside domain")
        ranges = self._product_ranges(word)
        lower, upper = fixing(rule, coords)
        remaining = step
        for index, a in enumerate(chain):
            if ranges is not None:
                inside = prod(len(r) for r in ranges[index + 1:])  # The chain's points at each value of the axis.
                coords[a] = ranges[index].start + remaining // inside
                remaining %= inside
            else:
                position = rule.loop_order.index(a)
                # The bounds of the axis name the axes outside it, which all have their coordinate by now; the chain's points
                # before a coordinate of the axis are the count of the domain with it held above, which grows with the coordinate.
                least, greatest = clipped(rule, position, [coords.get(axis, 0) for axis in rule.loop_order])
                while least < greatest:
                    middle = (least + greatest) // 2
                    if count(rule, lower, [*upper, (position, constant(rule, a, middle))]) > remaining:
                        greatest = middle
                    else:
                        least = middle + 1
                coords[a] = least
                if least:
                    remaining -= count(rule, lower, [*upper, (position, constant(rule, a, least - 1))])
            fix(lower, upper, rule, a, coords[a])
        return Point(word.array, tuple(coords[a] for a in self.axes[word.array]))

    def _image(self, access: Access) -> tuple[range, ...]:
        """Give, per dimension, the indices of an access's array that it selects over the rectangular domain of its statement.

        This is the one function that states an access's image as a box;
        ``written`` and the compulsory floor (``_read_addresses``) derive from
        it by box arithmetic, so a ruled domain replaces it here alone.
        """
        return tuple(range(max(0, offset), min(n, self.extents[axis] + offset))
                     for axis, offset, n in zip(access.axes, access.offsets, self.tensors[access.name].shape, strict=True))

    def written(self, name: str) -> tuple[range, ...]:
        """Give, per dimension, the bounding range of the indices of its array that a statement's output access writes.

        The ranges bound the written addresses per dimension; whether an
        address is written is ``chain_length(word) > 0``. Every address of a
        fresh array is written; an array updated in place may keep addresses
        no update writes at their input value. Over a rectangular domain the
        written addresses are the box; over a ruled one each range runs from
        the least to the greatest coordinate the axis takes.

        >>> from deinsum import gemm
        >>> gemm(2, 3, 5).written("C")
        (range(0, 2), range(0, 3))
        >>> shifted = Statement(output=Access("O", "i", offsets=(1,)), operands=(Access("I", "i"),), reduction="", function=lambda a: a)
        >>> Program({"i": 4}, [shifted], ("O",), shapes={"O": (5,)}, in_place=("O",)).written("O")  # O[0] keeps its input value.
        (range(1, 5),)
        >>> short = Statement(Access("a", "ij"), Access("b", "j"), Access("s", "i"), "j", bounds={"j": (0, "i-2")})
        >>> Program({"i": 5, "j": 5}, [short], ("s",), in_place=("s",)).written("s")  # s[0..2] have no update and keep their input value.
        (range(3, 5),)
        >>> gemm(2, 3, 5).written("A")
        Traceback (most recent call last):
          ...
        ValueError: unknown statement 'A'; the program declares ('C',)
        """
        self.statement(name)
        output = self.statements[name].output
        if not self.statements[name].bounds:
            return self._image(output)
        return self._address_ranges(name, output)

    def reduction_step(self, point: Point) -> int:
        """Return the zero-based position of an update in its address's chain of versions, in loop order.

        Over a rectangular domain the position is read off the reduction
        coordinates as digits. Over a ruled one the chain is the domain with
        the output's coordinates held: where it is a product of one range
        per reduction axis the position is read off those ranges as digits,
        the innermost axis least significant, and otherwise it is the sum,
        over each reduction axis, of the chain's points whose coordinate on
        that axis is below the update's, each a count in closed form. Each
        answer visits no update.

        >>> s = Statement(Access("a", "ij"), Access("b", "ji"), Access("s", ""), "ji")
        >>> Program({"i": 2, "j": 3}, [s], ("s",)).reduction_step(Point("s", (0, 2)))
        4
        >>> trmm = Statement(Access("A", "ik"), Access("B", "kj"), Access("C", "ij"), "k", bounds={"k": (0, "i+1")})
        >>> p = Program({"i": 3, "j": 2, "k": 3}, [trmm], ("C",))
        >>> [p.reduction_step(q) for q in p.points("C")]
        [0, 0, 0, 1, 0, 1, 0, 1, 2, 0, 1, 2]
        """
        name = point.statement
        chain = self._chain_order[name]
        if not self.statements[name].bounds:
            step = 0
            for a in chain:
                step = step * self.extents[a] + point.indices[self.axes[name].index(a)]
            return step
        rule = self._rules[name]
        if point in self._steps:
            return self._steps[point]
        step = 0
        words = self.words(point)  # The position is that of an update of the domain.
        coordinates = dict(zip(rule.loop_order, self._loop_coordinates(point), strict=True))
        coords = {axis: coordinates[axis] for axis in self.statements[name].output.axes}
        ranges = self._product_ranges(words[-1])
        lower, upper = fixing(rule, coords)
        for index, a in enumerate(chain):
            if ranges is not None:
                step += (coordinates[a] - ranges[index].start) * prod(len(r) for r in ranges[index + 1:])
            elif coordinates[a]:
                step += count(rule, lower, [*upper, (rule.loop_order.index(a), constant(rule, a, coordinates[a] - 1))])
            fix(lower, upper, rule, a, coordinates[a])
        self._steps[point] = step
        return step

    def validate_word(self, word: Word) -> None:
        """Reject unknown tensors, noninteger coordinates and out-of-range addresses."""
        tensor = self.tensors.get(word.array)
        if (tensor is None or not isinstance(word.indices, tuple) or len(word.indices) != len(tensor.shape)
                or any(type(i) is not int or not 0 <= i < n for i, n in zip(word.indices, tensor.shape))):
            raise ValueError(f"out-of-range word: {word}")

    def updates_in_place(self, name: str) -> bool:
        """Tell whether the statement writing an array updates it in place, each address's first step reading the array's input value where the statement accumulates.

        ``in_place`` names such arrays. The array is then a program input
        whatever statement writes it, and never an intermediate.

        >>> update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
        >>> Program({"i": 2, "j": 2}, [update], ("A",), in_place=("A",)).updates_in_place("A")
        True
        >>> Program({"i": 2, "j": 2}, [update], ("A",)).updates_in_place("A")
        False
        >>> Program({"i": 2, "j": 2}, [update], ("A",), in_place=("A",)).updates_in_place("u")
        Traceback (most recent call last):
            ...
        ValueError: unknown statement 'u'; the program declares ('A',)
        """
        self.statement(name)
        return name in self._in_place

    def sources(self, point: Point) -> tuple[Word | Point, ...]:
        """Return the value each read of an update sees: one per operand in declared order, then the accumulator's where the read is implicit.

        A read of a produced tensor names the update whose value it sees, the
        completed one or the previous step of its own chain; a read of an
        input names its word. At the first step of a fresh result that word is
        the free zero, and at the first step of a statement that updates its
        array in place it is the input the statement updates. A statement
        that accumulates reads the version before the update, through the
        operand that is its output where it lists one, and otherwise
        implicitly, as the n-ary multiply–accumulate does; an assignment
        reads no accumulator.

        >>> update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
        >>> Program({"i": 2, "j": 2}, [update], ("A",), in_place=("A",)).sources(Point("A", (1, 0)))
        (Word(array='u', indices=(1,)), Word(array='v', indices=(0,)), Word(array='A', indices=(1, 0)))
        >>> symm = Statement(output=Access("C", "ij"), operands=(Access("A", "ik"), Access("B", "kj"), Access("C", "ij")), reduction="k",
        ...                  function=lambda a, b, previous: previous + a * b)
        >>> p = Program({"i": 2, "j": 2, "k": 3}, [symm], ("C",))
        >>> p.sources(Point("C", (0, 1, 0))), p.sources(Point("C", (0, 1, 1)))
        ((Word(array='A', indices=(0, 0)), Word(array='B', indices=(0, 1)), Word(array='C', indices=(0, 1))), (Word(array='A', indices=(0, 1)), Word(array='B', indices=(1, 1)), Point(statement='C', indices=(0, 1, 0))))
        """
        words = self.words(point)
        statement = self.statements[point.statement]
        if not statement.accumulates:
            return tuple(self._read_source(word, point) for word in words[:-1])
        dest = words[-1]
        step = self.reduction_step(point)
        previous = self.producer(dest, step - 1) if step else dest
        operands = tuple(previous if access == statement.output else self._read_source(word, point)
                         for access, word in zip(statement.operands, words[:-1], strict=True))
        return (*operands, previous) if not statement.lists_output else operands

    def _read_source(self, word: Word, reader: Point) -> Word | Point:
        """Name the value a read sees: an input's word, or the update that produced the version at the reader's position.

        A statement reading the array it writes through another access than
        its listed output sees the last update of the address before it in
        loop order, or version 0 where none precedes it (``_earlier_update``).
        A statement declared before a statement updating an array in place
        reads the array's first version, the input, since the in-place updates
        come later in canonical order; an address of such an array that no
        update writes keeps that value for every reader. Any other read sees
        the completed value.
        """
        if word.array not in self.statements:
            return word
        if reader.statement == word.array:
            return self._earlier_update(word, reader)
        updated = self.updates_in_place(word.array)
        if updated and (self.precedes(reader.statement, word.array) or not self.chain_length(word)):
            return word
        return self.producer(word)

    def _earlier_update(self, word: Word, reader: Point) -> Word | Point:
        """Name the value a statement's read of its own array sees: the last update of the address before the reader in loop order, or the input word where none precedes it.

        The producing updates are the address's chain, the statement's
        domain with the output's coordinates held, as ``producer`` reads it.
        In loop order the chain's points before the reader are counted axis
        by axis: a chain axis contributes its points below the reader's
        coordinate, and an output axis, whose coordinate every chain point
        takes from the address, ends the count where it differs from the
        reader's. The sum is a position in the chain, which ``producer``
        reads back. Each count is in closed form and visits no update.
        Where no update precedes the reader, the input word is named: an
        address no update writes, or the address the reader's own update
        writes at the first step of its chain, as a listed output reads
        version 0. A reader before every update of a written address is
        refused at construction (``_refuse_a_reader_before_the_first_update``), so one
        reaching this is a hole and is raised, naming the reader and the
        address.

        >>> from deinsum import lu, right_looking_cholesky
        >>> lu(5)._earlier_update(Word("A", (2, 1)), Point("A", (1, 2, 3)))  # A[i,k] read at k = 1: the update (0, 2, 1).
        Point(statement='A', indices=(0, 2, 1))
        >>> right_looking_cholesky(5)._earlier_update(Word("A", (1, 2)), Point("A", (0, 1, 2)))  # At k = 0 the read sees the input.
        Word(array='A', indices=(1, 2))
        """
        name = reader.statement
        rule = self._rules[name]
        held = self._output_coordinates(self.statements[name].output, word)
        coordinates = dict(zip(self.axes[name], reader.indices, strict=True))
        lower, upper = fixing(rule, held)
        before = 0
        for position, axis in enumerate(rule.loop_order):
            value = coordinates[axis]
            if axis in held:
                if held[axis] != value:
                    before += count(rule, lower, upper) if held[axis] < value else 0
                    break
            else:
                before += count(rule, lower, [*upper, (position, constant(rule, axis, value - 1))])
                fix(lower, upper, rule, axis, value)
        if not before and self.chain_length(word) and self.producer(word, 0) != reader:
            raise ValueError(f"{name} reads {_address(word)} at {reader} before the first update of that address, "
                             f"{self.producer(word, 0)}: construction refuses a same-statement read whose first reader precedes the "
                             "address's first update, so no reader without an earlier update reaches here")
        return self.producer(word, before - 1) if before else word

    def _reads(self, name: str, access: Access, word: Word) -> int:
        """Count the points of one statement at which an access selects an address, without visiting them.

        The access's axes are fixed to the address's coordinates less the
        offsets; per dimension exactly one axis value does that or none. The
        count is the points of the fibre: the product of the extents of the
        axes the access leaves free over a rectangular domain, a count in
        closed form over a ruled one.
        """
        fixed = {axis: index - offset for axis, offset, index in zip(access.axes, access.offsets, word.indices, strict=True)}
        if any(not 0 <= value < self.extents[axis] for axis, value in fixed.items()):
            return 0
        rule = self._rules[name]
        if not self.statements[name].bounds:
            return prod(self.extents[axis] for axis in rule.loop_order if axis not in access.axes)
        lower, upper = fixing(rule, fixed)
        return count(rule, lower, upper)

    def same_statement_reads(self, name: str) -> tuple[Access, ...]:
        """List a statement's reads of the array it writes through another access than its listed output, in declared order.

        Each such read names the update that produced the version at its
        position (``sources``), and the report names it as a feature whose
        capacity term it does not derive.

        >>> from deinsum import example_one, lu, right_looking_cholesky
        >>> lu(5).same_statement_reads("A") == right_looking_cholesky(5).same_statement_reads("A"), [a.offsets for a in example_one(5, 3).same_statement_reads("A")]
        (True, [(-1, 0), (0, 0), (1, 0)])
        """
        statement = self.statement(name)
        return tuple(a for a in statement.operands if a.name == statement.output.name and a != statement.output)

    def readers_of(self, word: Word) -> Mapping[str, int]:
        """Map each statement reading an address to how many prescribed operand slots read it, over all the statement's points.

        A slot reading the address at a point counts once, so an update
        reading a word through two operands counts two; the accumulator a
        statement reads implicitly is no operand slot. The count is exact
        for an access with offsets and costs no visit (``_reads``). An
        update in place waits, at each address, for the reads of the
        statements declared before it (``precedes``).

        >>> reader = Statement(Access("A", "ij"), Access("w", "j"), Access("y", "i"), "j")
        >>> update = Statement(Access("u", "i"), Access("v", "j"), Access("A", "ij"), "")
        >>> p = Program({"i": 2, "j": 2}, [reader, update], ("y", "A"), in_place=("A",))
        >>> dict(p.readers_of(Word("A", (1, 0)))), dict(p.readers_of(Word("w", (1,))))
        ({'y': 1}, {'y': 2})
        >>> from deinsum import fixed_tap_filter
        >>> dict(fixed_tap_filter(4).readers_of(Word("I", (1,))))  # I[1] is read as I[i] at i = 1 and as I[i+1] at i = 0.
        {'O': 2}
        """
        self.validate_word(word)
        readers = {}
        for name, statement in self.statements.items():
            count = sum(self._reads(name, access, word) for access in statement.operands if access.name == word.array)
            if count:
                readers[name] = count
        return MappingProxyType(readers)

    def uses_of(self, word: Word) -> int:
        """Count the prescribed operand slots that read an address, over the points of every statement.

        >>> from deinsum import fixed_tap_filter, gemm
        >>> [fixed_tap_filter(4).uses_of(Word("I", (i,))) for i in range(4)]  # The ends are read at one point each, the middle at two.
        [1, 2, 2, 1]
        >>> gemm(2, 3, 5).uses_of(Word("A", (1, 4))), gemm(2, 3, 5).uses_of(Word("C", (0, 0)))  # A at every j; C through no operand slot.
        (3, 0)
        """
        return sum(self.readers_of(word).values())

    def precedes(self, first: str, second: str) -> bool:
        """Tell whether one statement is declared before another, the order the canonical order visits them in.

        >>> dot = Statement(Access("a", "k"), Access("b", "k"), Access("s", ""), "k")
        >>> p = Program({"k": 2}, [dot], ("s",))
        >>> p.precedes("s", "s")
        False
        >>> p.precedes("a", "s")
        Traceback (most recent call last):
          ...
        ValueError: unknown statement 'a'; the program declares ('s',)
        """
        self.statement(first)
        self.statement(second)
        order = tuple(self.statements)
        return order.index(first) < order.index(second)

    def array_edges(self) -> Iterator[tuple[Access, str]]:
        """Yield one access-annotated SDG edge per read: each operand component's, and the accumulator's self-edge where its read is implicit."""
        for name, statement in self.statements.items():
            for access in statement.operands:
                yield access, name
            if statement.accumulates and not statement.lists_output:
                yield statement.output, name

    def incidence(self, name: str) -> tuple[tuple[int, ...], ...]:
        """Return which domain axes each component of a statement depends on: one row per access, the operands in order then the output, one column per axis.

        >>> from deinsum import gemm
        >>> gemm(2, 2, 2).incidence("C")
        ((1, 0, 1), (0, 1, 1), (1, 1, 0))
        >>> gemm(2, 2, 2).incidence("A")
        Traceback (most recent call last):
            ...
        ValueError: unknown statement 'A'; the program declares ('C',)
        """
        self.statement(name)
        return tuple(tuple(int(axis in access.axes) for axis in self.axes[name]) for access in self.statements[name].accesses)

    def free_axes(self, name: str) -> str:
        """Return the axes a statement's output is indexed by, in declared order, apart from its reduction axes.

        >>> from deinsum import gemm, mttkrp
        >>> [mttkrp(2, 2, 2, 2).free_axes(member) for member in ("x", "u")], gemm(2, 2, 2).free_axes("C")
        (['jkl', 'il'], 'ij')
        """
        self.statement(name)
        return "".join(axis for axis in self.axes[name] if axis not in self.statements[name].reduction)

    def address_groups(self, points: Iterable[Point]) -> dict[Word, set[Point]]:
        """Group selected points by shared address; keys give the access image."""
        groups = defaultdict(set)
        for point in points:
            for word in self.words(point):
                groups[word].add(point)
        return dict(groups)

    def update_with_most_words(self, name: str) -> tuple[Point, tuple[Word, ...]]:
        """Find an update of one statement needing as many distinct words as any of its updates.

        Two components of one array select the same word exactly where the
        coordinates they pick agree in every tensor dimension; components of
        different arrays never do. On a dimension where two components name
        the same axis they agree always or never; where they name different
        axes they agree when the two coordinates differ by the difference of
        their offsets, one constraint on the point. Which pairs agree depends
        only on how the point's coordinates compare, and a coordinate outside
        ``0..constraints`` can be moved into that range, which holds more
        values than there are constraints forbidding one, without making a
        pair agree that did not; so the search visits the points whose
        coordinates lie in ``0..constraints``, clipped at the extent, where
        ``constraints`` counts per axis the constraints naming it. It keeps
        the first with the most distinct words and stops as soon as no two
        components share a word. The domain itself is never visited: over a
        ruled domain only the grid's points that lie inside it are taken, and
        since the domain may hold an update outside the grid, the count is
        there a lower bound on the most any update needs, replay's capacity
        check staying the authority; where no grid point lies inside, the
        first update in loop order stands in. An empty domain has no update
        and gives ``(None, ())``.

        >>> square = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")
        >>> point, words = Program(dict(i=2, j=2, k=2), [square], ("C",)).update_with_most_words("C")
        >>> point
        Point(statement='C', indices=(0, 0, 1))
        >>> words
        (Word(array='A', indices=(0, 1)), Word(array='A', indices=(1, 0)), Word(array='C', indices=(0, 0)))
        >>> triple = Statement(output=Access("C", "i"), operands=(Access("a", "i"), Access("b", "i"), Access("d", "i")), reduction="")
        >>> Program(dict(i=3), [triple], ("C",)).update_with_most_words("C")
        (Point(statement='C', indices=(0,)), (Word(array='a', indices=(0,)), Word(array='b', indices=(0,)), Word(array='d', indices=(0,)), Word(array='C', indices=(0,))))
        >>> lu = Statement(Access("A", "ik"), Access("A", "kj"), Access("U", "ij"), "k", order="kij", bounds={"i": ("k+1", "I"), "j": ("k+1", "J")})
        >>> Program(dict(i=3, j=3, k=3), [lu], ("U",), in_place=("U",)).update_with_most_words("U")  # (0, 0, 0) lies outside the domain.
        (Point(statement='U', indices=(0, 1, 1)), (Word(array='A', indices=(1, 0)), Word(array='A', indices=(0, 1)), Word(array='U', indices=(1, 1))))
        >>> Program(dict(i=2, j=2, k=2), [square], ("C",)).update_with_most_words("A")
        Traceback (most recent call last):
          ...
        ValueError: unknown statement 'A'; the program declares ('C',)
        >>> empty = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k", bounds={"k": ("5", "K")})
        >>> Program(dict(i=2, j=2, k=2), [empty], ("C",), in_place=("C",)).update_with_most_words("C")  # No point exists.
        (None, ())
        """
        self.statement(name)
        axes = self.axes[name]
        accesses = self.statements[name].accesses
        components = len(accesses)
        best: tuple[Point, tuple[Word, ...]] | None = None

        def consider(coordinates: tuple[int, ...]) -> bool:
            """Keep the update at these coordinates should it need more distinct words than the best so far; tell whether no two components share a word."""
            nonlocal best
            point = Point(name, coordinates)
            words = tuple(dict.fromkeys(self.words(point)))
            if best is None or len(words) > len(best[1]):
                best = point, words
            return len(words) == components

        # Each pair of components of one array gives one constraint per dimension where they name different axes, on
        # both axes. A point with more words than any in the grid would agree with none of its pairs that the grid's
        # points break: moving each of its coordinates into the grid in turn, the values forbidden are one per
        # constraint naming the axis whose other constraints hold, fewer than the grid holds, so one is free.
        constraints = Counter({axis: 0 for axis in axes})
        for a, b in combinations(accesses, 2):
            for axis_a, axis_b in zip(a.axes, b.axes):
                if a.name == b.name and axis_a != axis_b:
                    constraints[axis_a] += 1
                    constraints[axis_b] += 1
        grid = product(*(range(min(constraints[axis] + 1, self.extents[axis])) for axis in axes))
        if self.statements[name].bounds:
            grid = (coordinates for coordinates in grid if self.in_domain(Point(name, coordinates)))
        for coordinates in grid:
            if consider(coordinates):  # No two components select one word: the most an update can need.
                break
        else:
            if best is None and self._work[name]:
                for point in islice(self.points(name), 1):
                    consider(point.indices)
        return best if best is not None else (None, ())
