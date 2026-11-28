"""areamesh.triangulate / build: the paved areas' own polygon geometry (the game's ground .cdae)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import areamesh


def area2d(pts, tris):
    """Signed 2D area of the triangulation (CCW positive)."""
    p = np.asarray(pts, np.float64)
    t = np.asarray(tris, np.int64)
    a = p[t[:, 1]] - p[t[:, 0]]
    b = p[t[:, 2]] - p[t[:, 0]]
    return 0.5 * float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())


class TriangulateTest(unittest.TestCase):
    def test_square(self):
        pts = [[0, 0], [10, 0], [10, 10], [0, 10]]
        tris = areamesh.triangulate(pts)
        self.assertEqual(len(tris), 2)
        self.assertAlmostEqual(area2d(pts, tris), 100.0, places=9)   # counter-clockwise

    def test_clockwise_input_is_reoriented(self):
        pts = [[0, 0], [0, 10], [10, 10], [10, 0]]
        tris = areamesh.triangulate(pts)
        self.assertAlmostEqual(area2d(pts, tris), 100.0, places=9)

    def test_concave_l_shape(self):
        # an L: its own area, and every triangle inside it (no triangle crosses the notch)
        pts = [[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]]
        tris = areamesh.triangulate(pts)
        self.assertAlmostEqual(area2d(pts, tris), 10 * 4 + 4 * 6, places=9)
        for t in tris:
            cx = sum(pts[i][0] for i in t) / 3.0
            cy = sum(pts[i][1] for i in t) / 3.0
            self.assertTrue(cx <= 4 + 1e-9 or cy <= 4 + 1e-9)     # inside the L, not the notch (cx>4 and cy>4)

    def test_degenerate_is_empty(self):
        self.assertEqual(len(areamesh.triangulate([[0, 0], [1, 1]])), 0)
        self.assertEqual(len(areamesh.triangulate([[0, 0], [1, 0], [2, 0]])), 0)   # collinear

    def test_hole_ring_still_triangulates(self):
        # a ring sampled along a circle: a fan of triangles covering the disc
        n = 24
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pts = [[float(5 + 5 * np.cos(a)), float(5 + 5 * np.sin(a))] for a in ang]
        tris = areamesh.triangulate(pts)
        self.assertEqual(len(tris), n - 2)
        self.assertAlmostEqual(area2d(pts, tris), np.pi * 25, delta=1.0)


class BuildTest(unittest.TestCase):
    def test_positions_uv_and_materials(self):
        N = 32
        qgrid = np.zeros((N, N), np.uint16)
        z_base, max_height = 100.0, 655.36
        rings = [("pavers", [[2.0, 2.0], [10.0, 2.0], [10.0, 10.0], [2.0, 10.0]]),
                 ("asphalt", [[12.0, 2.0], [20.0, 2.0], [20.0, 10.0], [12.0, 10.0]])]
        P, T, UV, mats, TM = areamesh.build(rings, qgrid, z_base, max_height, square=1.0)
        self.assertEqual(mats, ["bne_eu_walk_pavers", "bne_eu_asphalt_walk"])
        self.assertEqual(len(P), 8)
        self.assertEqual(len(T), 4)
        self.assertEqual(list(TM).count(0), 2)          # two triangles of pavers
        self.assertEqual(list(TM).count(1), 2)          # two of asphalt
        # z: qgrid 0 -> z_base, plus the lift
        np.testing.assert_allclose(P[:, 2], areamesh.LIFT)
        # uv: world metres over the material's square
        self.assertAlmostEqual(UV[0][0], 2.0 / 1.8, places=9)
        self.assertAlmostEqual(UV[4][0], 12.0 / 4.0, places=9)

    def test_height_follows_the_quantised_grid(self):
        N = 16
        qgrid = np.zeros((N, N), np.uint16)
        qgrid[0:8, :] = 32768                            # the south half at half of maxHeight
        z_base, max_height = 50.0, 128.0
        rings = [("pavers", [[0.0, 2.0], [16.0, 2.0], [16.0, 6.0], [0.0, 6.0]])]
        P, _, _, _, _ = areamesh.build(rings, qgrid, z_base, max_height, square=1.0)
        z = P[:, 2]
        # height = z_base + 32768 * max_height / 65536, minus z_base (local), plus the lift
        np.testing.assert_allclose(z, 32768.0 * max_height / 65536.0 + areamesh.LIFT, atol=1e-6)

    def test_empty_rings(self):
        self.assertIsNone(areamesh.build([], np.zeros((4, 4), np.uint16), 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
