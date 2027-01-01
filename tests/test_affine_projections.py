"""Check affine image and fibre certificates by exhaustive small lattices."""

from collections import Counter
from itertools import product, combinations
import unittest

from deinsum import AffinePairProjection


class AffineProjectionTests(unittest.TestCase):
    def test_exact_image_and_fibre_for_signed_and_nonprimitive_coefficients(self):
        for extents in ((1,1),(2,4),(3,3),(5,4)):
            for coefficients in ((1,1),(1,2),(1,5),(-2,4),(3,-2),(-6,-4)):
                with self.subTest(extents=extents,coefficients=coefficients):
                    p = AffinePairProjection(extents,coefficients,7)
                    points = list(product(*(range(n) for n in extents)))
                    histogram = Counter(p.address(q) for q in points)
                    self.assertEqual(p.maximum_fibre,max(histogram.values()))
                    self.assertEqual(p.box_image(),len(histogram))
                    self.assertEqual(p.injective,len(histogram)==len(points))
                    for u in range(extents[0]+1):
                        for v in range(extents[1]+1):
                            box = product(range(extents[0]-u,extents[0]),range(extents[1]-v,extents[1]))
                            self.assertEqual(p.box_image((u,v)),len({p.address(q) for q in box}))

    def test_subset_cardinality_bounds_and_stride_collision(self):
        for coefficients in ((1,1),(1,2),(2,-3)):
            p = AffinePairProjection((3,3),coefficients)
            points = tuple(product(range(3),repeat=2))
            for n in range(len(points)+1):
                lo,hi = p.bounds(n)
                for subset in combinations(points,n):
                    size = len({p.address(q) for q in subset})
                    self.assertLessEqual(lo,size)
                    self.assertLessEqual(size,hi)
        p = AffinePairProjection((3,2),(1,2))
        # Cardinality two on the window axis is not proof of injectivity.
        subset = tuple(product((0,2),(0,1)))
        self.assertEqual(len({p.address(q) for q in subset}),3)
        self.assertFalse(p.injective)
        self.assertEqual(p.box_image((2,2)),4)  # Consecutive windows are different.
        self.assertTrue(AffinePairProjection((2,2),(1,2)).injective)

    def test_invalid_extents_coefficients_or_subset_is_refused(self):
        with self.assertRaises(ValueError):
            AffinePairProjection((2,2),(0,1))
        p = AffinePairProjection((2,2),(1,1))
        with self.assertRaises(ValueError):
            p.bounds(5)
        with self.assertRaises(ValueError):
            p.address((2,0))
