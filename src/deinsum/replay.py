"""Independently execute an addressed trace, checking values, dependencies and memory.

Inputs are nested sequences in tensor-axis order (a scalar for a rank-zero
tensor). Results use the same order. Every produced word has a version in
each slot it occupies: the number of ordered steps of its current pass that
are complete there, version 0 being the input value of an array a statement
updates in place and the free zero for any other result. A store copies value
and version into the slow slot and a load restores both. Each access must see
the version it reads, and an update overwrites a version only once every
reader of it in canonical order has run. An update applies the statement's
function to its operands' values, or the n-ary multiply–accumulate, in exact
arithmetic. The recomputation rule decides which intermediates may be
discarded unsaved or made again. There is no implicit spilling. Without
inputs the same engine checks dependencies and memory and only counts.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from math import prod
from types import MappingProxyType

from .model import Move, Point, Program, Word

Values = int | Sequence["Values"]

Rule = bool | Mapping[str, bool]


@dataclass(frozen=True)
class Replay:
    """Report outputs in declared tensor axis order and memory counts in scalar words.

    ``updates`` counts executed points where ``program.work`` counts prescribed
    points; passes beyond the first make the difference. ``outputs`` is
    ``None`` for a replay without values. ``resident_at_peak`` and ``peak_at``
    name the words in fast memory when the peak was first reached and the
    operation that reached them; they explain a capacity miss and take no
    part in equality or the repr.

    >>> Replay({"dot": -7}, reads=4, writes=1, peak=3, updates=2).traffic
    5
    """

    outputs: dict[str, Values] | None
    reads: int
    writes: int
    peak: int
    updates: int
    resident_at_peak: tuple[Word, ...] = field(default=(), compare=False, repr=False)
    peak_at: Point | Move | None = field(default=None, compare=False, repr=False)

    @property
    def traffic(self) -> int:
        """Return total scalar reads plus writes."""
        return self.reads + self.writes

    @property
    def cost(self) -> tuple[int, int, int]:
        """Return the ranking key of the candidate comparators: traffic, peak, executed updates."""
        return (self.traffic, self.peak, self.updates)


def _address(word: Word) -> tuple[str, tuple[int, ...]]:
    """Order words by tensor name, then by indices, for a stable listing."""
    return word.array, word.indices


def _input_words(name, shape, values, prefix=()):
    """Walk values in declared axis order and reject a mismatched input shape."""
    if len(prefix) == len(shape):
        if hasattr(values, "__len__"):
            raise ValueError(f"wrong shape for {name}: expected {shape}")
        yield Word(name, prefix), values
        return
    if not hasattr(values, "__len__") or len(values) != shape[len(prefix)]:
        raise ValueError(f"wrong shape for {name}: expected {shape}")
    for i, part in enumerate(values):
        yield from _input_words(name, shape, part, (*prefix, i))


def _stored_values(name, shape, slow, prefix=()):
    """Rebuild a final tensor from the words stored at their final version."""
    if len(prefix) == len(shape):
        return slow[Word(name, prefix)]
    return [_stored_values(name, shape, slow, (*prefix, i)) for i in range(shape[len(prefix)])]


def resolve_rule(program: Program, supplied: Rule) -> frozenset[str]:
    """Resolve a recomputation rule into the produced tensors whose points may repeat.

    ``True`` permits every intermediate, ``False`` none, and a mapping exactly
    the intermediates it maps to ``True``. Unknown names, inputs, final outputs
    and non-Boolean values are rejected, so equal spellings give one decision.
    """
    if type(supplied) is bool:
        return frozenset(program.intermediates) if supplied else frozenset()
    if not isinstance(supplied, Mapping):
        raise ValueError(f"recomputation rule must be True, False or a mapping, not {supplied!r}")
    permitted = set()
    for name, allowed in supplied.items():
        if name not in program.tensors:
            raise ValueError(f"recomputation rule names unknown tensor {name!r}")
        if name in program.inputs:
            raise ValueError(f"recomputation rule names input {name!r}")
        if name in program.outputs:
            raise ValueError(f"recomputation rule names final output {name!r}")
        if type(allowed) is not bool:
            raise ValueError(f"recomputation rule for {name!r} must be True or False, not {allowed!r}")
        if allowed:
            permitted.add(name)
    return frozenset(permitted)


def describe_rule(program: Program, permitted: frozenset[str]) -> Mapping[str, bool]:
    """Spell a resolved permission set as the mapping rule that gives each intermediate its permission.

    >>> from deinsum import fusion
    >>> describe_rule(fusion(1, 1, 1), frozenset({"h"}))
    mappingproxy({'h': True})
    """
    return MappingProxyType({name: name in permitted for name in program.intermediates})


class _Engine:
    """Hold the fast and slow slots, their value versions and the history of every chain for one trace."""

    def __init__(self, program: Program, inputs: Mapping[str, Values] | None, permitted: frozenset[str], capacity: int):
        self.program = program
        self.permitted = permitted
        self.capacity = capacity
        self.numerical = inputs is not None
        self.slow = {}
        if inputs is None:
            # Legality and counting read addresses and versions only, so every input word holds a placeholder.
            for name in program.inputs:
                self.slow.update((Word(name, indices), 0)
                                 for indices in product(*(range(n) for n in program.tensors[name].shape)))
        else:
            for name, values in inputs.items():
                self.slow.update(_input_words(name, program.tensors[name].shape, values))
        self.fast = {}
        self.slow_version = {}
        self.fast_version = {}
        self.reached = {}
        self.operand_uses: Counter[Word] = Counter()
        self.read_by: Counter[tuple[Word, str]] = Counter()
        self.reads = self.writes = self.peak = self.updates = 0
        self.resident_at_peak: tuple[Word, ...] = ()
        self.peak_at: Point | Move | None = None
        self.handlers = {"load": self.load, "store": self.store, "drop": self.drop}

    def _permitted(self, word: Word) -> bool:
        """Tell whether the rule lets this word's chain run more than once."""
        return word.array in self.permitted

    def run(self, trace: Iterable[Point | Move]) -> None:
        """Apply each operation in order, refusing the first that exceeds the capacity."""
        for op in trace:
            if not isinstance(op, (Move, Point)):
                raise ValueError(f"expected a Point or Move, not {op!r}")
            if isinstance(op, Move):
                self.program.validate_word(op.word)
            if isinstance(op, Point):
                self.update(op)
            else:
                handler = self.handlers.get(op.action)
                if handler is None:
                    raise ValueError(f"unknown move: {op}")
                handler(op.word)
            if len(self.fast) > self.peak:
                self.peak = len(self.fast)
                self.resident_at_peak, self.peak_at = tuple(sorted(self.fast, key=_address)), op
            if self.peak > self.capacity:
                raise ValueError(f"capacity {self.capacity} exceeded at {op}")

    def update(self, point: Point) -> None:
        """Execute one update once each of its reads sees the version it reads, applying the statement's function or its multiply–accumulate."""
        program = self.program
        statement = program.statements[point.statement]
        words = program.words(point)
        dest = words[-1]
        step = program.reduction_step(point)
        reached = self.reached.get(dest, 0)
        sources = program.sources(point)
        # A permitted word restarts at step 0 or continues its resident pass; a protected
        # word must follow its chain, which only ever advances.
        if self._permitted(dest):
            if step and self.fast_version.get(dest) != step:
                raise ValueError(f"out-of-order update: {point}")
        elif step != reached:
            raise ValueError(f"out-of-order or repeated update: {point}")
        # A listed output is one of the operands: the accumulator's read is the last of these, and the sources
        # run with them, one more appended when the multiply–accumulate reads its accumulator implicitly.
        reads = sources[:len(words) - 1]
        values = []
        for operand, source in zip(words[:-1], reads, strict=True):
            # The free zero of a fresh result's first step is read without a load: a Word source of a produced array
            # that is no input names it. Any other read needs its word resident.
            free = isinstance(source, Word) and operand.array not in program.inputs
            if not free and operand not in self.fast:
                raise ValueError(f"nonresident operand: {point}")
            # The read sees its version: an input's first, the free zero, or the one its producing update
            # completed. A lower one is unfinished; a higher one was overwritten meanwhile.
            version = program.reduction_step(source) + 1 if isinstance(source, Point) else 0
            found = self.fast_version.get(operand, 0)
            if found < version:
                raise ValueError(f"out-of-order read of unfinished {operand}: {point}")
            if found > version:
                raise ValueError(f"read of {operand} finds version {found}, not {version}: {point}")
            # Ordered steps reach each prefix in turn. Only its first advance
            # discharges these prescribed operand slots, even if they read one word twice.
            if operand.array in program.statements and step == reached:
                self.operand_uses[operand] += 1
                self.read_by[operand, point.statement] += 1
            values.append(0 if free else self.fast[operand])
        if step == 0 and program.updates_in_place(point.statement):
            # The first step of an in-place statement overwrites the array's first version, an input's: no read of
            # this address by a statement declared before it may still be to run, through any operand.
            pending = [reader for reader, count in program.readers_of(dest).items()
                       if program.precedes(reader, point.statement) and self.read_by[dest, reader] < count]
            if pending:
                raise ValueError(f"in-place update {point} overwrites {dest} before {' and '.join(pending)} read it")
        # A statement that accumulates without listing its output reads its accumulator implicitly: the previous step's
        # value, or the input an in-place statement updates at its first step, or the free zero. A listed output is one
        # of the operands and was read with them; an assignment reads no accumulator, and the n-ary
        # multiply–accumulate is previous + ∏ operands.
        previous = 0
        if statement.accumulates and not statement.lists_output and (step or program.updates_in_place(point.statement)):
            previous = self._accumulator(dest, step, point)
        self.fast[dest] = previous + prod(values) if statement.function is None else statement.function(*values)
        self.fast_version[dest] = step + 1
        self.updates += 1
        # An update invalidates the slow checkpoint of a protected word only: a permitted
        # word keeps its saved prefix for a later pass.
        self.reached[dest] = max(step + 1, reached)
        if not self._permitted(dest):
            self.slow.pop(dest, None)
            self.slow_version.pop(dest, None)

    def _accumulator(self, dest: Word, step: int, point: Point) -> int:
        """Read the value the accumulator's implicit read sees: the previous step's, or the input an in-place statement updates."""
        if dest not in self.fast:
            raise ValueError(f"nonresident accumulator: {point}")
        if self.fast_version.get(dest, 0) != step:
            raise ValueError(f"out-of-order update: {point}")
        return self.fast[dest]

    def load(self, word: Word) -> None:
        """Restore a saved value with its version into a free fast slot."""
        if word not in self.slow or word in self.fast:
            raise ValueError(f"invalid load: {word}")
        self.fast[word] = self.slow[word]
        if word in self.slow_version:
            self.fast_version[word] = self.slow_version[word]
        self.reads += 1

    def store(self, word: Word) -> None:
        """Copy the resident value and its version into the slow slot."""
        if word not in self.fast:
            raise ValueError(f"cannot store absent word: {word}")
        self.slow[word] = self.fast[word]
        if word in self.fast_version:
            self.slow_version[word] = self.fast_version[word]
        self.writes += 1

    def drop(self, word: Word) -> None:
        """Release a fast slot, refusing to lose a protected value that is still needed."""
        if word not in self.fast:
            raise ValueError(f"cannot drop absent word: {word}")
        program = self.program
        if (word.array in program.statements and not self._permitted(word) and word not in self.slow
                and (word.array in program.outputs
                     or self.fast_version[word] != program.chain_length(word)
                     or self.operand_uses[word] != program.uses_of(word))):
            raise ValueError(f"cannot drop unsaved live word: {word}")
        del self.fast[word]
        self.fast_version.pop(word, None)

    def finish(self) -> Replay:
        """Check that every chain reached its final version once and each output is stored there."""
        program = self.program
        for name in program.statements:
            # An address of an array updated in place that no update writes keeps its input value and runs no chain.
            for indices in product(*program.written(name)):
                word = Word(name, indices)
                if self.reached.get(word, 0) != program.chain_length(word):
                    raise ValueError(f"unfinished program: {word}")
        # The final store is legality, not arithmetic: it is checked without values as with them. An address of an
        # output updated in place that no update writes keeps its input value in slow memory and has no final version.
        for name in program.outputs:
            for indices in product(*program.written(name)):
                word = Word(name, indices)
                final = program.chain_length(word)
                if final and self.slow_version.get(word) != final:
                    raise ValueError(f"unfinished or unstored output {word}")
        outputs = None if not self.numerical else {
            name: _stored_values(name, program.tensors[name].shape, self.slow) for name in program.outputs}
        return Replay(outputs, self.reads, self.writes, self.peak, self.updates, self.resident_at_peak, self.peak_at)


def replay(
    program: Program, inputs: Mapping[str, Values] | None, capacity: int, trace: Iterable[Point | Move],
    recomputation: Rule = True,
) -> Replay:
    """Replay one schedule under a recomputation rule or raise ValueError at its first illegality.

    The rule is a permission, not an instruction. ``True`` lets every
    intermediate be discarded unsaved or made again, ``False`` keeps
    compute-once execution, and a mapping permits only the intermediates it
    maps to ``True``. Snapshot those permissions before consuming the trace.
    A final output is always computed once. Pass ``None`` for ``inputs`` to
    check legality and count without values: the inputs are then not
    validated and ``outputs`` is ``None``; reads, writes, peak and executed
    updates are those of the numerical replay of the same trace.

    >>> from deinsum import fusion
    >>> from .model import Access, Statement
    >>> from .schedules import emit_moves_for_grouped_updates
    >>> p = fusion(1, 1, 1)
    >>> order = [Point("h", (0, 0, 0)), Point("y", (0, 0))]
    >>> replay(p, {"T": [[[2]]], "v": [-3], "w": [5]}, 3, emit_moves_for_grouped_updates(p, [order]))
    Replay(outputs={'y': [-30]}, reads=3, writes=1, peak=3, updates=2)

    A discarded intermediate is then made again rather than reloaded: five
    points execute where the program prescribes four.

    >>> square = Statement(Access("a", ""), Access("a", ""), Access("x", ""), "")
    >>> cube = Statement(Access("x", ""), Access("a", ""), Access("u", ""), "")
    >>> fourth = Statement(Access("u", ""), Access("a", ""), Access("t", ""), "")
    >>> power = Statement(Access("x", ""), Access("t", ""), Access("y", ""), "")
    >>> p = Program({}, [square, cube, fourth, power], outputs=("y",))
    >>> a, x, u, y = (Word(n, ()) for n in "axuy")
    >>> trace = [Move("load", a), Point("x", ()), Point("u", ()), Move("drop", x), Point("t", ()),
    ...          Move("drop", u), Point("x", ()), Move("drop", a), Point("y", ()), Move("store", y)]
    >>> replay(p, {"a": 2}, 3, trace, recomputation={"x": True})
    Replay(outputs={'y': 64}, reads=1, writes=1, peak=3, updates=5)
    >>> replay(p, None, 3, trace, recomputation={"x": True})
    Replay(outputs=None, reads=1, writes=1, peak=3, updates=5)
    >>> replay(p, {"a": 2}, 3, trace, recomputation=False)
    Traceback (most recent call last):
    ...
    ValueError: cannot drop unsaved live word: Word(array='x', indices=())
    """
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative number of scalar words")
    return _replay_with_permissions(program, inputs, capacity, trace, resolve_rule(program, recomputation))


def _replay_with_permissions(
    program: Program, inputs: Mapping[str, Values] | None, capacity: int, trace: Iterable[Point | Move],
    permitted: frozenset[str],
) -> Replay:
    """Execute one trace with the permissions already validated for this program, with values or without."""
    if inputs is not None and set(inputs) != set(program.inputs):
        raise ValueError(f"expected inputs {program.inputs}")
    engine = _Engine(program, inputs, permitted, capacity)
    engine.run(trace)
    return engine.finish()
