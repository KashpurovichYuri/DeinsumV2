"""Find the least capacity at which every input is read and output stored once.

At that traffic floor an input must remain resident between its first and
last use. An inclusive lifetime count therefore gives the best peak for a
fixed update order. This search varies the order; it does not optimize
evictions or reloads for a prescribed capacity below the threshold.
"""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from .model import STANDARD_GEMM, Gemm, GemmStatement, Move, Update, Word


def legal_orders(program: Gemm) -> Iterator[tuple[Update, ...]]:
    """Yield each legal update order once, keeping k ordered within each output.

    Interleavings grow rapidly: even the 2-by-2 product has 2,520 orders.

    >>> sum(1 for _ in legal_orders(Gemm(1, 2, 2)))
    6
    """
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


def live_counts(order: tuple[Update, ...], statement: GemmStatement = STANDARD_GEMM) -> tuple[int, ...]:
    """Count words that must be resident *during* each update of a legal order.

    Include both endpoints of each lifetime and the accumulator on first use.

    >>> live_counts((Update(0, 0, 0), Update(0, 0, 1)))
    (3, 3)
    """
    first: dict[Word, int] = {}
    last: dict[Word, int] = {}
    for t, update in enumerate(order):
        for word in statement.words(update):
            first.setdefault(word, t)
            last[word] = t
    counts = [0] * len(order)
    for word, start in first.items():
        for t in range(start, last[word] + 1):
            counts[t] += 1
    return tuple(counts)


def compulsory_trace(
    order: tuple[Update, ...], statement: GemmStatement = STANDARD_GEMM
) -> Iterator[Move | Update]:
    """Yield an addressed trace for a complete legal order at compulsory traffic.

    Pass the order's statement for nonstandard operand maps. Inputs load on
    first use. Each update's new accumulator is implicit;
    an output is stored and released immediately after its last update.
    """
    remaining = Counter(word for update in order for word in statement.words(update))
    resident = set()
    for update in order:
        left, right, dest = statement.words(update)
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
    """Minimum capacity in words, an attaining order, and order counts by peak."""

    capacity: int
    order: tuple[Update, ...]
    histogram: dict[int, int]  # peak words -> number of legal orders
    statement: GemmStatement = STANDARD_GEMM

    def trace(self) -> Iterator[Move | Update]:
        """Emit the witness with the operand names and maps used in the search."""
        return compulsory_trace(self.order, self.statement)


def search_threshold(program: Gemm) -> Threshold:
    """Minimize peak words over every legal order; intended for tiny domains.

    >>> search_threshold(Gemm(2, 2, 2)).histogram
    {6: 400, 7: 1544, 8: 504, 9: 72}
    """
    histogram = Counter()
    best_order = None
    best_peak = None
    for order in legal_orders(program):
        peak = max(live_counts(order, program.statement))
        histogram[peak] += 1
        if best_peak is None or peak < best_peak:
            best_peak, best_order = peak, order
    assert best_peak is not None and best_order is not None
    return Threshold(best_peak, best_order, dict(sorted(histogram.items())), program.statement)


if __name__ == "__main__":
    from .replay import replay

    gemm = Gemm(2, 2, 2)
    result = search_threshold(gemm)
    print("Peak words -> number of orders:", result.histogram)
    trace = tuple(result.trace())
    for op in trace:
        print(op)
    print(replay(gemm, [[1, 2], [3, 4]], [[5, 6], [7, 8]], result.capacity, trace))
