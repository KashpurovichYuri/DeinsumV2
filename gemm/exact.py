"""Minimize peak occupancy at compulsory traffic (tiny instances only)."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from .model import Gemm, Move, Update, Word


def legal_orders(program: Gemm) -> Iterator[tuple[Update, ...]]:
    """At each node choose one unfinished output's unique next update."""
    progress = dict.fromkeys(program.outputs(), 0)
    prefix: list[Update] = []
    length = program.rows * program.cols * program.depth

    def visit() -> Iterator[tuple[Update, ...]]:
        if len(prefix) == length:
            yield tuple(prefix)
            return
        for (i, j), k in progress.items():
            if k < program.depth:
                prefix.append(Update(i, j, k))
                progress[i, j] += 1
                yield from visit()
                progress[i, j] -= 1
                prefix.pop()

    yield from visit()


def live_counts(order: tuple[Update, ...]) -> tuple[int, ...]:
    """At compulsory traffic, each word spans its first through last update."""
    first: dict[Word, int] = {}
    last: dict[Word, int] = {}
    for t, update in enumerate(order):
        for word in update.words():
            first.setdefault(word, t)
            last[word] = t
    counts = [0] * len(order)
    for word, start in first.items():
        for t in range(start, last[word] + 1):
            counts[t] += 1
    return tuple(counts)


def compulsory_trace(order: tuple[Update, ...]) -> Iterator[Move | Update]:
    """Load on first use; store final outputs and release words on last use."""
    remaining = Counter(word for update in order for word in update.words())
    resident = set()
    for update in order:
        left, right, dest = update.words()
        for word in (left, right):
            if word not in resident:
                yield Move("load", word)
                resident.add(word)
        yield update
        resident.add(dest)
        for word in (left, right, dest):
            remaining[word] -= 1
            if remaining[word] == 0:
                if word == dest:
                    yield Move("store", word)
                yield Move("drop", word)
                resident.remove(word)


@dataclass(frozen=True)
class Threshold:
    capacity: int
    order: tuple[Update, ...]
    histogram: dict[int, int]  # peak words -> number of legal orders


def search_threshold(program: Gemm) -> Threshold:
    """Exhaustive: the number of interleavings grows factorially."""
    histogram = Counter()
    best_order = None
    best_peak = None
    for order in legal_orders(program):
        peak = max(live_counts(order))
        histogram[peak] += 1
        if best_peak is None or peak < best_peak:
            best_peak, best_order = peak, order
    assert best_peak is not None and best_order is not None
    return Threshold(best_peak, best_order, dict(sorted(histogram.items())))


if __name__ == "__main__":
    from .replay import replay

    gemm = Gemm(2, 2, 2)
    result = search_threshold(gemm)
    print("Peak words -> number of orders:", result.histogram)
    trace = tuple(compulsory_trace(result.order))
    for op in trace:
        print(op)
    print(replay(gemm, [[1, 2], [3, 4]], [[5, 6], [7, 8]], result.capacity, trace))
