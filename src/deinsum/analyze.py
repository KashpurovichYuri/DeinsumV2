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
>>> run = replay(weighted, {"A": [[1, 2, 3], [4, 0, 1]], "v": [2, -1, 1], "w": [-1, 2]}, 5,
...             report.candidate_trace(), recomputation=report.recomputation)
>>> run.outputs, run.traffic
({'score': 15}, 16)
"""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .graphs import SymbolicGraph, symbolic_graph
from .model import Access, Move, Point, Program, Word
from .replay import Replay, Rule, resolve_rule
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
    """Describe one selected group of statements and the proof used for it."""

    statements: tuple[str, ...]
    projections: tuple[Access, ...]
    explanation: str
    tile: object | None


@dataclass(frozen=True)
class Strategy:
    """Describe one named family of candidate orders with the bound that covers their traces."""

    name: str
    orders: tuple[str, ...]
    lower_bound: int
    hypotheses: tuple[str, ...]
    certificate: CompulsoryCertificate


@dataclass(frozen=True)
class Candidate:
    """Report one selected candidate: its strategy, its order and the replay without values that counted it."""

    strategy: str
    order: StatementOrder
    counted: Replay


@dataclass(frozen=True)
class Miss:
    """Report one generated order that exceeded the capacity, with the words resident at its peak."""

    order: StatementOrder
    counted: Replay


@dataclass(frozen=True)
class NoFit:
    """Report that no generated order fits the capacity, which does not prove the program infeasible."""

    misses: tuple[Miss, ...]


@dataclass(frozen=True)
class Infeasible:
    """Report a prescribed update whose distinct words cannot all be resident at the capacity."""

    point: Point
    words: tuple[Word, ...]


Outcome = Candidate | NoFit | Infeasible


@dataclass(frozen=True)
class Report:
    """Bind a declaration, a capacity and one snapshot of the rule; bound traffic without enumerating and offer candidates on request.

    ``candidate`` counts the generated orders without values, once per
    strategy; ``candidate_trace`` then makes a fresh trace of the selection
    for an independent numerical replay under ``recomputation``.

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
    _selections: dict[str | None, Outcome] = field(default_factory=dict, repr=False, compare=False)

    def candidate(self, strategy: str | None = None) -> Outcome:
        """Select the least-cost fitting candidate of one strategy or of all, counting without values."""
        offered = tuple(s.name for s in self.strategies)
        if strategy is not None and strategy not in offered:
            raise ValueError(f"unknown strategy {strategy!r}; this report offers {offered}")
        if strategy not in self._selections:
            self._selections[strategy] = self._select(strategy, offered)
        return self._selections[strategy]

    def candidate_trace(self, strategy: str | None = None) -> Iterator[Move | Point]:
        """Make a fresh trace of the selected candidate, or raise ValueError when none fits or none can."""
        chosen = self.candidate(strategy)
        if not isinstance(chosen, Candidate):
            raise ValueError(f"no candidate trace: {chosen}")
        return chosen.order.trace(self.program, recomputation=self._rule(chosen.strategy))

    def _rule(self, strategy: str) -> Rule:
        """Return the rule a strategy's orders are generated and counted under: strict for reuse, the report's for recompute."""
        return False if strategy == "reuse" else self.recomputation

    def _select(self, strategy: str | None, offered: tuple[str, ...]) -> Outcome:
        """Prove infeasibility from the widest update, else count the generated orders under one snapshot of each rule."""
        for name in self.program.statements:
            point, words = self.program.widest_update(name)
            if len(words) > self.capacity:
                return Infeasible(point, words)
        measured = []  # (strategy, order, replay) in the order that breaks ties.
        for name in offered if strategy is None else (strategy,):
            rule = self._rule(name)
            orders = candidate_orders(self.program, name)
            traces = ((order, order.trace(self.program, recomputation=rule)) for order in orders)
            counted = replay_candidates(self.program, None, self.program.total_words, traces, recomputation=rule)
            measured += [(name, order, run) for order, run in counted]
        fitting = [((index, name, order), run) for index, (name, order, run) in enumerate(measured)
                   if run.peak <= self.capacity]
        best = least_cost(fitting)
        if best is None:
            return NoFit(tuple(Miss(order, run) for _, order, run in measured))
        (_, name, order), run = best
        return Candidate(name, order, run)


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
    rule = MappingProxyType({name: name in permitted for name in sorted(program.statements.keys() - program.outputs)})
    certificate = _compulsory_certificate(program)
    graph = symbolic_graph(program)
    names = tuple(name for name in STRATEGIES if name != "recompute" or permitted)
    strategies = tuple(Strategy(name, tuple(order.label for order in candidate_orders(program, name)),
                                program.compulsory, (), certificate) for name in names)
    group = Group(tuple(program.statements), (), _explain(program, graph), None)
    return Report(program, capacity, rule, program.compulsory, (group,), strategies, certificate)


def _compulsory_certificate(program: Program) -> CompulsoryCertificate:
    """Certify the compulsory floor of a declaration from its required inputs and final outputs."""
    read = sum(program.tensors[name].size for name in program.inputs)
    stored = sum(program.tensors[name].size for name in program.outputs)
    explanation = (f"every legal trace reads each word of {', '.join(program.inputs)} once and stores each word of "
                   f"{', '.join(program.outputs)} once; nothing stronger is claimed at this stage")
    return CompulsoryCertificate(program.inputs, program.outputs, read, stored, program.compulsory, explanation)


def _sizes(program: Program, names: Iterable[str]) -> str:
    """List tensors with their word counts, such as ``A 6 words, score 1 word``."""
    return ", ".join(f"{name} {program.tensors[name].size} word{'s' if program.tensors[name].size != 1 else ''}"
                     for name in names)


def _explain(program: Program, graph: SymbolicGraph) -> str:
    """Explain the compulsory-only result and the fallback with declared names."""
    made = []
    for name in sorted(program.statements.keys() - program.outputs):
        consumers = ", ".join(graph.consumers(name)) or "no statement"
        made.append(f"{name} is made by statement {name} and read by {consumers}")
    return (f"Compulsory traffic only: read each input once ({_sizes(program, program.inputs)}) and store each final output "
            f"once ({_sizes(program, program.outputs)}). No phase count is derived at this stage. "
            + ("Intermediates: " + "; ".join(made) + ". " if made else "")
            + "Fallback: statement order, store and release.")
