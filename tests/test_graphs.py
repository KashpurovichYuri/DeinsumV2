"""Check graph incidence and value flow, independently of figure layout."""

import unittest

from gemm.graphs import Dependency, address_groups, dependency_excerpt
from gemm.model import Access, Gemm, GemmStatement, Update, Word


class IndexedGraphTests(unittest.TestCase):
    def test_complete_cube_and_longer_hyperedge(self):
        program = Gemm(2, 2, 2)
        groups = address_groups(program)
        self.assertEqual(len(groups), 12)
        self.assertTrue(all(len(vertices) == 2 for vertices in groups.values()))
        all_members = {p for members in groups.values() for p in members}
        self.assertEqual(all_members, set(program.points()))
        self.assertEqual(len(set(groups.values())), 12)
        self.assertEqual(groups[Word("B", 1, 0)], {Update(0, 0, 1), Update(1, 0, 1)})
        longer = address_groups(Gemm(2, 8, 2))
        self.assertEqual(longer[Word("A", 1, 1)], {Update(1, j, 1) for j in range(8)})

    def test_relabeling_preserves_incidence(self):
        plain = address_groups(Gemm(2, 3, 5))
        program = Gemm(2, 3, 5, GemmStatement(right=Access("T", "jk")))
        expected = {}
        for word, vertices in plain.items():
            label = Word("T", word.col, word.row) if word.array == "B" else word
            expected[label] = vertices
        self.assertEqual(address_groups(program), expected)
        target = Update(1, 2, 4)
        operand = Word("T", 2, 4)
        self.assertIn(Dependency(operand, target, operand), dependency_excerpt(program, [target]).edges)

    def test_excerpt_distinguishes_fanout_from_value_flow(self):
        first, independent, next_k = Update(0, 0, 0), Update(0, 1, 0), Update(0, 0, 1)
        view = dependency_excerpt(Gemm(2, 2, 2), [first, independent, next_k])
        self.assertEqual(view.updates, {first, independent, next_k})
        a, c = Word("A", 0, 0), Word("C", 0, 0)
        self.assertEqual({e.consumer for e in view.edges if e.source == a}, {first, independent})
        self.assertIn(Dependency(c, first, c), view.edges)  # Initial zero.
        self.assertEqual(
            {e for e in view.edges if isinstance(e.source, Update)},
            {Dependency(first, next_k, c),
             Dependency(independent, Update(0, 1, 1), Word("C", 0, 1))},
        )

    def test_query_one_vertex_of_large_domain(self):
        program = Gemm(10**6, 10**6, 10**6)
        point = Update(7, 2, 1)
        view = dependency_excerpt(program, [point])
        self.assertEqual(len(view.edges), 4)
        c = Word("C", 7, 2)
        self.assertIn(Dependency(Update(7, 2, 0), point, c), view.edges)
        self.assertIn(Dependency(point, Update(7, 2, 2), c), view.edges)
        with self.assertRaisesRegex(ValueError, "out-of-domain"):
            dependency_excerpt(program, [Update(-1, 2, 1)])
