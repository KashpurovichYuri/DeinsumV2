"""Analyze a declared program at one capacity and offer a replayable candidate.

>>> from deinsum import Access, Statement, Program, replay
>>> weighted = Program({"i": 2, "k": 3}, (
...     Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
...     Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i")), ("score",))
>>> report = analyze_io(weighted, capacity=5, recomputation={"h": True})
>>> report.lower_bound, report.certificate.compulsory
(12, 12)
>>> chosen = report.candidate()
>>> chosen.strategy, chosen.order.label, chosen.counted.traffic, chosen.counted.peak
('reuse', 'statement order, store and release', 16, 5)
>>> replay(weighted, {"A": [[1, 2, 3], [4, 0, 1]], "v": [2, -1, 1], "w": [-1, 2]}, 5,
...        report.candidate_trace(), recomputation=report.recomputation).outputs
{'score': 15}
"""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field

from .graphs import SymbolicGraph, symbolic_graph
from .model import Access, Move, Point, Program, Word
from .replay import Replay, Rule, describe_rule, resolve_rule
from .schedules import STRATEGIES, StatementOrder, candidate_orders, least_cost, replay_candidates


@dataclass(frozen=True)
class CompulsoryCertificate:
    """Certify the compulsory floor: each required input word is read once and each final output word stored once.

    >>> CompulsoryCertificate(("A", "v", "w"), ("score",), 11, 1, 12, "read A, v, w once; store score once").compulsory
    12
    """

    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    input_words: int
    output_words: int
    compulsory: int
    explanation: str


@dataclass(frozen=True)
class Group:
    """Describe one selected group of statements and the proof used for it.

    >>> from deinsum import fusion
    >>> (group,) = analyze_io(fusion(2, 3, 5), capacity=4).groups
    >>> group.statements, group.projections, group.tile
    (('h', 'y'), (), None)
    """

    statements: tuple[str, ...]
    projections: tuple[Access, ...]
    explanation: str
    tile: None = None  # A tile type arrives with the single-statement proof.


@dataclass(frozen=True)
class Strategy:
    """Describe one named family of candidate orders with the bound that covers their traces.

    >>> from deinsum import fusion
    >>> (reuse,) = analyze_io(fusion(2, 3, 5), capacity=4, recomputation=False).strategies
    >>> reuse.name, reuse.lower_bound, reuse.hypotheses
    ('reuse', 40, ())
    >>> [order.label for order in reuse.orders]
    ['statement order, store and release', 'statement order, retain intermediates']
    """

    name: str
    orders: tuple[StatementOrder, ...]
    lower_bound: int
    hypotheses: tuple[str, ...]
    certificate: CompulsoryCertificate


@dataclass(frozen=True)
class Candidate:
    """Report one selected candidate: its strategy, its order and the replay without values that counted it.

    >>> from deinsum import fusion
    >>> chosen = analyze_io(fusion(1, 1, 1), capacity=3).candidate()
    >>> chosen.strategy, chosen.order.label, chosen.counted.traffic, chosen.counted.outputs
    ('reuse', 'statement order, retain intermediates', 4, None)
    """

    strategy: str
    order: StatementOrder
    counted: Replay


@dataclass(frozen=True)
class Miss:
    """Report one generated order that exceeded the capacity, with the words resident at its peak.

    >>> from deinsum import gemm
    >>> (miss, _) = analyze_io(gemm(2, 2, 2), capacity=4).candidate().misses
    >>> miss.order.label, miss.counted.peak, miss.counted.peak_at
    ('statement order, store and release', 6, Point(statement='C', indices=(0, 1, 0)))
    >>> len(miss.counted.resident_at_peak)
    6
    """

    order: StatementOrder
    counted: Replay


@dataclass(frozen=True)
class NoFit:
    """Report that no generated order fits the capacity, which does not prove the program infeasible.

    >>> from deinsum import gemm
    >>> outcome = analyze_io(gemm(2, 2, 2), capacity=4).candidate()
    >>> isinstance(outcome, NoFit), [miss.counted.peak for miss in outcome.misses]
    (True, [6, 6])
    """

    misses: tuple[Miss, ...]


@dataclass(frozen=True)
class Infeasible:
    """Report a prescribed update whose distinct words cannot all be resident at the capacity.

    >>> from deinsum import Access, Program, Statement
    >>> square = Statement(Access("A", "ik"), Access("A", "kj"), Access("C", "ij"), "k")
    >>> outcome = analyze_io(Program(dict(i=2, j=2, k=2), [square], ("C",)), capacity=2).candidate()
    >>> isinstance(outcome, Infeasible), outcome.point
    (True, Point(statement='C', indices=(0, 0, 1)))
    >>> outcome.words
    (Word(array='A', indices=(0, 1)), Word(array='A', indices=(1, 0)), Word(array='C', indices=(0, 0)))
    """

    point: Point
    words: tuple[Word, ...]


Outcome = Candidate | NoFit | Infeasible


@dataclass(frozen=True)
class Report:
    """Bind a declaration, a capacity and one snapshot of the rule; bound traffic without enumerating and offer candidates on request.

    ``candidate`` counts each strategy's generated orders without values once
    and keeps the selection of each request; ``candidate_trace`` then makes a
    fresh trace of the selection for an independent numerical replay under
    ``recomputation``.

    >>> from deinsum import Access, Statement, Program, replay
    >>> weighted = Program({"i": 2, "k": 3}, (
    ...     Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
    ...     Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i")), ("score",))
    >>> report = analyze_io(weighted, capacity=5, recomputation={"h": True})
    >>> report.lower_bound, report.recomputation
    (12, mappingproxy({'h': True}))
    >>> chosen = report.candidate()
    >>> chosen.strategy, chosen.order.label, chosen.counted.traffic, chosen.counted.peak
    ('reuse', 'statement order, store and release', 16, 5)
    >>> replay(weighted, {"A": [[1, 2, 3], [4, 0, 1]], "v": [2, -1, 1], "w": [-1, 2]}, 5,
    ...        report.candidate_trace(), recomputation=report.recomputation).outputs
    {'score': 15}
    """

    program: Program
    capacity: int
    recomputation: Mapping[str, bool]
    lower_bound: int
    groups: tuple[Group, ...]
    strategies: tuple[Strategy, ...]
    certificate: CompulsoryCertificate
    _impossible: Infeasible | None = field(repr=False, compare=False)
    _counts: dict[str, list[tuple[StatementOrder, Replay]]] = field(default_factory=dict, repr=False, compare=False)
    _selections: dict[str | None, Outcome] = field(default_factory=dict, repr=False, compare=False)

    def candidate(self, strategy: str | None = None) -> Outcome:
        """Select the least-cost fitting candidate of one strategy or of all, counting each strategy's orders once."""
        if strategy not in self._selections:
            self._selections[strategy] = self._select(*_offered(self.strategies, strategy))
        return self._selections[strategy]

    def candidate_trace(self, strategy: str | None = None) -> Iterator[Move | Point]:
        """Make a fresh trace of the selected candidate, or raise ValueError naming the words that prevent one."""
        chosen = self.candidate(strategy)
        if not isinstance(chosen, Candidate):
            raise ValueError(f"no candidate trace at {self.capacity} words: {_describe(chosen)}")
        return chosen.order.trace(self.program)

    def _select(self, strategy: str | None, names: tuple[str, ...]) -> Outcome:
        """Return the proved-infeasible update, else the least-cost fitting order or the misses, from counts kept per strategy."""
        if self._impossible is not None:
            return self._impossible
        measured = [((name, order), run) for name in names for order, run in self._counts_of(name)]
        best = least_cost(((key, run) for key, run in measured if run.peak <= self.capacity))
        if best is None:
            return NoFit(tuple(Miss(order, run) for (_, order), run in measured))
        (name, order), run = best
        return Candidate(name, order, run)

    def _counts_of(self, strategy: str) -> list[tuple[StatementOrder, Replay]]:
        """Count a strategy's orders without values under its rule, once, each replayed to the end so its peak is known."""
        if strategy not in self._counts:
            rule = False if strategy == "reuse" else self.recomputation
            traces = ((order, order.trace(self.program)) for order in candidate_orders(self.program, strategy))
            self._counts[strategy] = replay_candidates(self.program, None, self.program.total_words, traces, recomputation=rule)
        return self._counts[strategy]


def analyze_io(program: Program, capacity: int, *, recomputation: Rule = True) -> Report:
    """Bind a declaration, a capacity and one snapshot of the rule, then bound traffic and offer candidates on request.

    The symbolic parts read the declaration alone: no point, trace or
    numerical input is enumerated before a candidate is requested. At this
    stage only the compulsory floor is claimed and explained; the fallback is
    statement order with release between statements.

    >>> from deinsum import Access, Statement, Program
    >>> weighted = Program({"i": 2, "k": 3}, (
    ...     Statement(Access("A", "ik"), Access("v", "k"), Access("h", "i"), "k"),
    ...     Statement(Access("h", "i"), Access("w", "i"), Access("score", ""), "i")), ("score",))
    >>> report = analyze_io(weighted, capacity=5)
    >>> report.lower_bound, [group.tile for group in report.groups], [s.name for s in report.strategies]
    (12, [None], ['reuse', 'recompute'])
    """
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative number of scalar words")
    permitted = resolve_rule(program, recomputation)
    certificate = _compulsory_certificate(program)
    names = tuple(name for name in STRATEGIES if name != "recompute" or permitted)
    strategies = tuple(Strategy(name, candidate_orders(program, name), program.compulsory, (), certificate) for name in names)
    group = Group(tuple(program.statements), (), _explain(program, symbolic_graph(program)))
    return Report(program, capacity, describe_rule(program, permitted), program.compulsory, (group,), strategies,
                  certificate, _infeasible(program, capacity))


def _offered(strategies: tuple[Strategy, ...], strategy: str | None) -> tuple[str | None, tuple[str, ...]]:
    """Name the strategies a request covers, refusing one the report does not offer."""
    names = tuple(s.name for s in strategies)
    if strategy is not None and strategy not in names:
        raise ValueError(f"unknown strategy {strategy!r}; this report offers {names}")
    return strategy, names if strategy is None else (strategy,)


def _infeasible(program: Program, capacity: int) -> Infeasible | None:
    """Find a prescribed update whose distinct words exceed the capacity, from the declaration alone."""
    for name in program.statements:
        point, words = program.widest_update(name)
        if len(words) > capacity:
            return Infeasible(point, words)
    return None


def _describe(outcome: NoFit | Infeasible) -> str:
    """Name the words that prevent a candidate trace."""
    if isinstance(outcome, Infeasible):
        return f"the update {_show(outcome.point)} needs {', '.join(map(_show, outcome.words))}: {len(outcome.words)} words"
    return "no generated order fits: " + "; ".join(
        f"{miss.order.label} peaks at {miss.counted.peak} words with "
        f"{', '.join(map(_show, miss.counted.resident_at_peak))} resident" for miss in outcome.misses)


def _show(word: Word | Point) -> str:
    """Write an address or an update as ``A[0,1]`` or ``C[0,1,0]``."""
    name, indices = (word.array, word.indices) if isinstance(word, Word) else (word.statement, word.indices)
    return f"{name}[{','.join(map(str, indices))}]"


def _compulsory_certificate(program: Program) -> CompulsoryCertificate:
    """Certify the compulsory floor of a declaration from its required inputs and final outputs."""
    read = sum(program.tensors[name].size for name in program.inputs)
    stored = sum(program.tensors[name].size for name in program.outputs)
    explanation = (f"every legal trace reads each word of {', '.join(program.inputs)} once and stores each word of "
                   f"{', '.join(program.outputs)} once; nothing stronger is claimed at this stage. The fallback is statement "
                   "order with release between statements, the first order every strategy tries.")
    return CompulsoryCertificate(program.inputs, program.outputs, read, stored, program.compulsory, explanation)


def _sizes(program: Program, names: Iterable[str]) -> str:
    """List tensors with their word counts, such as ``A 6 words, score 1 word``."""
    return ", ".join(f"{name} {program.tensors[name].size} word{'s' if program.tensors[name].size != 1 else ''}"
                     for name in names)


def _explain(program: Program, graph: SymbolicGraph) -> str:
    """Explain the compulsory-only result and the fallback with declared names."""
    made = []
    for name in program.intermediates:
        consumers = ", ".join(graph.consumers(name)) or "no statement"
        made.append(f"{name} is made by statement {name} and read by {consumers}")
    return (f"Compulsory traffic only: read each input once ({_sizes(program, program.inputs)}) and store each final output "
            f"once ({_sizes(program, program.outputs)}). No phase count is derived at this stage. "
            + ("Intermediates: " + "; ".join(made) + ". " if made else "")
            + "Fallback: statement order, store and release.")
