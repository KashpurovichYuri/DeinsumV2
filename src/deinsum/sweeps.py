"""Describe repeated assignments with value versions across sweep boundaries.

Each sweep is an ordinary Program; repeating the same storage names gives
the ordered source graph, not separate allocated time slices. The space_time and sweep_replay modules provide a restricted joint
entry bound and strict physical-buffer replay.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction

from .model import Access, Point, Program, Statement, Word
from .replay import replay
from .schedules import trace_in_statement_order
from .symbolic import Polynomial, analyze_symbolic


@dataclass(frozen=True)
class SweepPoint:
    """Identify a computation by its zero-based sweep number and local point."""
    sweep: int
    point: Point


@dataclass(frozen=True)
class RepeatedAssignments:
    """Declare a repeated ordered period of in-place, non-self-reading assignments.

    The period names the physical buffers and each output preserves unwritten
    addresses. Repeating the period does not introduce additional input words
    or output arrays. Each local Program has a single assignment statement.
    The version graph captures flow dependencies; sweep_replay separately
    checks overwrite anti-dependencies for reordering physical buffers.
    """
    period: tuple[Program, ...]
    repeats: int
    outputs: tuple[str, ...]

    def __post_init__(self):
        """Validate compatible storage and the supported single-assignment scope."""
        if type(self.repeats) is not int or self.repeats < 1 or not self.period:
            raise ValueError("a repeated assignment needs a nonempty period and positive repeat count")
        shapes = {}
        for p in self.period:
            if len(p.statements) != 1:
                raise ValueError("each sweep must declare a single assignment")
            name, = p.statements
            s = p.statement(name)
            if (s.accumulates or s.reduction or p.same_statement_reads(name)
                    or not p.updates_in_place(name) or p.outputs != (name,)):
                raise ValueError("a sweep must assign in place without reading its own destination")
            for array, tensor in p.tensors.items():
                if shapes.setdefault(array, tensor.shape) != tensor.shape:
                    raise ValueError("a physical buffer must retain its shape across sweeps")
        if not self.outputs or len(set(self.outputs)) != len(self.outputs) or set(self.outputs) - shapes.keys():
            raise ValueError("name the distinct final buffers")

    @property
    def sweep_count(self) -> int:
        """Count the sweeps in the complete execution."""
        return len(self.period) * self.repeats

    @property
    def work(self) -> int:
        """Count prescribed scalar assignments without expanding time."""
        return self.repeats * sum(p.work for p in self.period)

    def symbolic_work(self, *, repetition_symbol="T") -> Polynomial:
        """Derive the period's work polynomial and multiply by the repetition symbol."""
        if (not isinstance(repetition_symbol, str) or repetition_symbol in ("X", "S")
                or not repetition_symbol.isidentifier()):
            raise ValueError("name the repetition count with a separate symbol")
        period = Polynomial.monomial(coefficient=0)
        values = {}
        for p in self.period:
            report = analyze_symbolic(p)
            if repetition_symbol in report.values:
                raise ValueError("the repetition symbol must be distinct from spatial dimensions")
            for symbol, extent in report.values.items():
                if values.setdefault(symbol, extent) != extent:
                    raise ValueError("a dimension symbol must retain its extent across sweeps")
            volume = report.volumes[0].work
            if volume is None:
                raise ValueError("a sweep's symbolic domain count is not derived")
            period += volume
        return period * Polynomial.monomial((repetition_symbol,))

    def points(self) -> Iterator[SweepPoint]:
        """Enumerate the canonical source order for tiny independent checks."""
        for step in range(self.sweep_count):
            p = self.period[step % len(self.period)]
            for point in p.points(next(iter(p.statements))):
                yield SweepPoint(step, point)

    def sources(self, update: SweepPoint) -> tuple[Word | SweepPoint, ...]:
        """Identify the last writer of each operand, or its original input word.

        The most recent period suffices: the same fixed domain repeats, so
        if none of those sweeps writes a word, no earlier one writes it.
        """
        step = update.sweep
        if type(step) is not int or not 0 <= step < self.sweep_count:
            raise ValueError("sweep index outside the repeated program")
        p = self.period[step % len(self.period)]
        if not p.in_domain(update.point):
            raise ValueError("point outside its sweep")
        sources = []
        for word in p.sources(update.point):
            if not isinstance(word, Word):
                raise ValueError("a local sweep unexpectedly reads its own update")
            predecessor = word
            for earlier in range(step - 1, max(-1, step - len(self.period) - 1), -1):
                previous = self.period[earlier % len(self.period)]
                if word.array in previous.statements and previous.chain_length(word):
                    predecessor = SweepPoint(earlier, previous.producer(word))
                    break
            sources.append(predecessor)
        return tuple(sources)

    def evaluate(self, inputs: Mapping) -> dict:
        """Evaluate each source sweep by the native exact replay.

        This validates values only. Every isolated replay starts with empty
        fast memory; its traffic is not a bound for the repeated execution.
        """
        state = dict(inputs)
        for step in range(self.sweep_count):
            p = self.period[step % len(self.period)]
            run = replay(p, {name: state[name] for name in p.inputs}, p.total_words, trace_in_statement_order(p))
            state.update(run.outputs)
        return {name: state[name] for name in self.outputs}


def _jacobi_average(left, centre, right):
    """Apply the pinned source's decimal coefficient in exact rational arithmetic."""
    return Fraction(33333, 100000) * (left + centre + right)


def jacobi1d(n: int, t: int) -> RepeatedAssignments:
    """Declare both sweeps of the pinned DaCe PolyBench Jacobi-1D source.

    tests/polybench/jacobi-1d.py updates B[1:N-1] from A, then
    A[1:N-1] from B, repeating T times. Both buffers retain their own two
    boundary words; only A is requested as output. The free axis M=N-2 is
    the interior width; the access offsets encode its translation.

    >>> p = jacobi1d(5, 2)
    >>> p.sweep_count, p.work, str(p.symbolic_work())
    (4, 12, '2*M*T')
    >>> p.sources(SweepPoint(1, Point("A", (0,))))
    (Word(array='B', indices=(0,)), SweepPoint(sweep=0, point=Point(statement='B', indices=(0,))), SweepPoint(sweep=0, point=Point(statement='B', indices=(1,))))
    """
    if type(n) is not int or n < 3:
        raise ValueError("Jacobi needs at least one interior point")
    period = []
    for source, dest in (("A", "B"), ("B", "A")):
        statement = Statement(output=Access(dest, "i", offsets=(1,)),
                              operands=tuple(Access(source, "i", offsets=(offset,)) for offset in (0, 1, 2)),
                              reduction="", function=_jacobi_average)
        period.append(Program({"i": n-2}, (statement,), (dest,), in_place=(dest,),
                              shapes={"A": (n,), "B": (n,)}, dimension_aliases={"i": "M"}))
    return RepeatedAssignments(tuple(period), t, ("A",))
