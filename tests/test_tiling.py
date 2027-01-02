"""Check the boundary between exact phase geometry and legal schedules."""

import unittest
from unittest.mock import patch

from deinsum import (
    BoxOrder, analyze_certified, gemm, propose_tile_seeds, replay, three_mm,
)


class TileSeedTests(unittest.TestCase):
    def test_seed_not_required_to_improve_floor_or_fit_memory(self):
        p = gemm(8,8,3)
        report = analyze_certified(p,16)
        self.assertIsNone(report.selected)
        with patch("deinsum.schedules.candidate_orders",side_effect=AssertionError("schedule search")):
            seed, = propose_tile_seeds(report)
        self.assertIn(seed.source,report.applicable)
        self.assertEqual(seed.sides,(("i",4),("j",4),("k",3)))
        self.assertEqual(seed.extent_adjustments,("k",))
        hint = BoxOrder(seed.statement,dict(seed.free_sides))
        # Independent replay measures peak even when the seed is too large.
        measured = replay(p,None,p.total_words,hint.trace(p))
        self.assertGreater(measured.peak,report.capacity)
        smaller = BoxOrder(seed.statement,{"i":3,"j":3})
        legal = replay(p,None,report.capacity,smaller.trace(p))
        self.assertLessEqual(report.lower_bound,legal.traffic)

    def test_exact_integer_geometry_and_missing_seed(self):
        p = gemm(8,8,8)
        seed, = propose_tile_seeds(analyze_certified(p,15))
        self.assertEqual(seed.sides,(("i",3),("j",3),("k",3)))
        self.assertEqual(seed.extent_adjustments,())
        self.assertEqual(propose_tile_seeds(analyze_certified(p,2)),())
        report = analyze_certified(three_mm(8,8,8,8,8),8)
        self.assertGreater(report.lower_bound,report.compulsory)
        self.assertEqual(propose_tile_seeds(report),())

    def test_einsum_stage_geometry_respects_proof_scope(self):
        from deinsum import declare_einsum
        d = declare_einsum("ij,jk,kl->il",dict(i=20,j=30,k=40,l=50))
        strict = d.analyze(64,recomputation=False,all_groups=True)
        with patch("deinsum.schedules.candidate_orders",side_effect=AssertionError("schedule search")):
            seeds = propose_tile_seeds(strict)
        self.assertEqual({s.statement for s in seeds},{"tmp0","result"})
        self.assertTrue(all(s.source in strict.applicable for s in seeds))
        self.assertTrue(all(n==8 for s in seeds for _,n in s.sides))
        repeated = d.analyze(64)
        self.assertEqual(propose_tile_seeds(repeated),())  # no eligible equality proof
        vertex = declare_einsum("abk,kcd->abcd",dict(a=20,b=30,k=40,c=10,d=20)).analyze(32,contract="vertex")
        seed, = propose_tile_seeds(vertex)
        self.assertEqual(seed.statement,"result")
        self.assertEqual(seed.reduction_axes,("k",))
        self.assertEqual(seed.source,vertex.candidates[0])
