"""dsmground.py: a smooth hillside must not be taken for buildings (Sarapul, 2026-11-26).

The patch in fixtures/dem_ground_sarapul.npz is the raw Copernicus GLO-30 z12 around 56.4767 N, 53.8176 E: a
smooth ~6% hillside with no surface object at its centre.  With slope_k 0.35 the opening read the centre ~10 m
low -- a ravine where a street and a car park are -- because the rise term was too weak to tell a real slope
from a block; the objects the patch does hold (the towers and the cut its west side) came down as they should.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dsmground as g  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "dem_ground_sarapul.npz")


class SarapulSlopeTest(unittest.TestCase):
    def setUp(self):
        z = np.load(FIX)
        self.a, self.px = z["a"], float(z["px"])
        self.c = len(self.a) // 2

    def test_the_hillside_keeps_its_height(self):
        """The centre (a smooth slope) comes back at the raw height, not 10 m down."""
        cut = self.a - g.ground(self.a, self.px)
        self.assertLess(cut[self.c, self.c], 1.5)

    def test_the_objects_it_holds_still_come_down(self):
        """The patch's real surface objects (its towers, its cut west side) are removed as before."""
        cut = self.a - g.ground(self.a, self.px)
        self.assertGreater(cut.max(), 20.0)

    def test_the_old_slope_term_dug_the_pit(self):
        """slope_k 0.35, the pre-2026-11-26 default, read the hillside 10 m low: why it was raised to 0.7."""
        cut = self.a - g.ground(self.a, self.px, slope_k=0.35)
        self.assertGreater(cut[self.c, self.c], 8.0)


if __name__ == "__main__":
    unittest.main()
