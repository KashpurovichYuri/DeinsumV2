"""Verify the interval ledger against independent physical-word enumeration."""

import unittest
from fractions import Fraction as F

from deinsum import Word, jacobi1d, sweep_memory


class SweepMemoryTests(unittest.TestCase):
    def test_symbolic_initial_reads_final_writes_and_retention_match_word_ledger(self):
        for n in (3, 4, 5, 10):
            for t in (1, 3):
                with self.subTest(n=n,t=t):
                    p = jacobi1d(n, t)
                    profile = sweep_memory(p)
                    initial = set()
                    written = set()
                    touched = set()
                    for update in p.points():
                        q = p.period[update.sweep % len(p.period)]
                        *operands, destination = q.words(update.point)
                        initial.update(w for w in operands if w not in written)
                        written.add(destination)
                        touched.update((*operands, destination))
                    stores = {w for w in written if w.array in p.outputs}
                    self.assertEqual(profile.specialize(), (len(initial), len(stores), len(touched)))
                    self.assertEqual(profile.specialize(), (n+2, n-2, 2*n))
                    self.assertEqual(str(profile.traffic), "2*M + 4")
                    self.assertEqual(str(profile.writes), "M")

    def test_endpoint_conditions_keep_ties_and_detect_changed_regimes(self):
        large = sweep_memory(jacobi1d(9, 1000000))
        self.assertEqual(large.specialize({"M": 100}), (104, 100, 204))
        with self.assertRaisesRegex(ValueError, "endpoint order"):
            large.specialize({"M": 1})
        small = sweep_memory(jacobi1d(3, 1000000))
        self.assertEqual(small.specialize(), (5, 1, 6))

    def test_retaining_words_realizes_the_floor_and_matches_native_sweep_values(self):
        p = jacobi1d(5, 3)
        inputs = {"A": [F(i+1, 7) for i in range(5)], "B": [F(i*i+4, 11) for i in range(5)]}
        initial = {Word(name, (i,)): val for name, array in inputs.items() for i, val in enumerate(array)}
        resident = {}
        reads = 0
        latest = {}
        for update in p.points():
            q = p.period[update.sweep % 2]
            *operands, dest = q.words(update.point)
            self.assertEqual(p.sources(update), tuple(latest.get(w, w) for w in operands))
            for w in operands:
                if w not in resident:
                    resident[w] = initial[w]
                    reads += 1
            resident[dest] = q.statement(update.point.statement).function(*(resident[w] for w in operands))
            latest[dest] = update
            self.assertLessEqual(len(resident), 10)
        stores = {w for w in latest if w.array == "A"}
        self.assertEqual((reads, len(stores), len(resident)), sweep_memory(p).specialize())
        output = [resident.get(Word("A",(i,)), initial[Word("A",(i,))]) for i in range(5)]
        self.assertEqual({"A": output}, p.evaluate(inputs))
