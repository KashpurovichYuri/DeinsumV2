import unittest
from itertools import product

from gemm.model import Gemm, Update
from gemm.replay import Replay, replay
from gemm.soap import phase_bound, tiled_trace


class SoapGemmTest(unittest.TestCase):
    def test_projections_of_unequal_extents(self):
        projections = [set(), set(), set()]
        for i, j, k in product(range(2), range(3), range(5)):
            for projection, word in zip(projections, Update(i, j, k).words()):
                projection.add(word)
        self.assertEqual([len(p) for p in projections], [10, 15, 6])
        self.assertEqual(Update(1, 2, 4).words(), (("A", 1, 4), ("B", 4, 2), ("C", 1, 2)))

    def test_tiny_tiles(self):
        program = Gemm(2, 2, 2)
        args = program, [[1, 2], [3, 4]], [[5, 6], [7, 8]]
        for width, capacity, reads in ((1, 3, 16), (2, 8, 8)):
            result = replay(*args, capacity, tiled_trace(program, width))
            self.assertEqual(result, Replay([[19, 22], [43, 50]], reads, 4, capacity))
        for capacity in range(3, 9):
            self.assertEqual(phase_bound(program, capacity), 12)

    def test_nondivisible_rectangular_tile(self):
        program = Gemm(3, 2, 2)
        trace = tiled_trace(program, 2)
        result = replay(program, [[1, 2], [3, 4], [-1, 0]], [[5, 6], [7, 8]], 8, trace)
        self.assertEqual(result, Replay([[19, 22], [43, 50], [-5, -6]], 14, 6, 8))

    def test_phase_bound_above_compulsory_floor(self):
        program = Gemm(8, 8, 8)
        matrix = [[1] * 8 for _ in range(8)]
        result = replay(program, matrix, matrix, 8, tiled_trace(program, 2))
        self.assertEqual(result, Replay([[8] * 8 for _ in range(8)], 512, 64, 8))
        self.assertEqual(phase_bound(program, 8), 368)
