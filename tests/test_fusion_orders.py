"""Independent interleaving and lifetime count for the two-by-two-by-two example."""

from collections import Counter
from itertools import combinations, product
import unittest

from deinsum import fusion, min_capacity_at_compulsory_traffic


def row_orders(i):
    """Interleave the two H,H,Y chains for row i. Y(i,1) must finish last."""
    chains = []
    for j in range(2):
        h = f"h{i}{j}"
        chains.append([(f"T{i}{j}{k}", f"v{k}", h) for k in range(2)] + [(h, f"w{j}", f"y{i}")])
    for slots in combinations(range(5), 3):
        first, second = map(iter, chains)
        yield [next(first) if t in slots else next(second) for t in range(6)]


def peak(order):
    """Count both endpoints of every address's [first touch, last touch] interval."""
    spans = {}
    for t, words in enumerate(order):
        for word in words:
            if word in spans:
                spans[word][1] = t
            else:
                spans[word] = [t, t]
    changes = [0] * 13
    for first, last in spans.values():
        changes[first] += 1
        changes[last + 1] -= 1
    live = high = 0
    for change in changes:
        live += change
        high = max(high, live)
    return high


def histogram():
    """Count inclusive peaks by interleaving both rows without using program dependencies."""
    counts = Counter()
    for slots in combinations(range(12), 6):
        for row0, row1 in product(row_orders(0), row_orders(1)):
            a, b = iter(row0), iter(row1)
            order = [next(a) if t in slots else next(b) for t in range(12)]
            counts[peak(order)] += 1
    return counts


class FusionOrdersTest(unittest.TestCase):
    def test_all_complete_orders_against_prefix_search(self):
        counts = histogram()
        self.assertEqual(counts, {6: 3516, 7: 65124, 8: 23760})
        result = min_capacity_at_compulsory_traffic(fusion(2, 2, 2))
        self.assertEqual((min(counts), sum(counts.values())), (result.capacity, result.legal_orders))
