"""foundation.py: the plinth a placed model stands on (the lower tier's footprint carried down to the lowest
ground under it), so a slope leaves no gap under its walls."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import buildings as bld  # noqa: E402
import cdae  # noqa: E402
import foundation  # noqa: E402


class HullTest(unittest.TestCase):
    def test_square_is_counter_clockwise(self):
        h = foundation.hull([[0, 0], [4, 0], [4, 3], [0, 3], [2, 1]])
        self.assertEqual(len(h), 4)
        area = 0.5 * float(np.sum(h[:, 0] * np.roll(h[:, 1], -1) - np.roll(h[:, 0], -1) * h[:, 1]))
        self.assertGreater(area, 0.0)

    def test_collinear_and_repeated_points_are_dropped(self):
        h = foundation.hull([[0, 0], [1, 0], [2, 0], [2, 2], [0, 2], [0, 0]])
        self.assertEqual(len(h), 4)

    def test_too_few_points(self):
        self.assertEqual(len(foundation.hull([[0, 0], [1, 1]])), 2)


class OutlineTest(unittest.TestCase):
    def test_the_lower_tier_is_the_footprint(self):
        pos = np.array([
            [0, 0, 0], [10, 0, 0], [10, 6, 0], [0, 6, 0],      # ground floor
            [2, 2, 9], [8, 2, 9], [8, 4, 9], [2, 4, 9],        # a smaller upper tier
        ], float)
        h = foundation.outline(pos)
        self.assertEqual(len(h), 4)
        self.assertAlmostEqual(float(h[:, 0].max()), 10.0)    # the ground floor, not the roof

    def test_empty_mesh(self):
        self.assertEqual(len(foundation.outline(np.empty((0, 3)))), 0)


class DilateTest(unittest.TestCase):
    def test_pushes_each_vertex_outward(self):
        d = foundation.dilate([[3, 0], [0, 3], [-3, 0], [0, -3]], 2.0)
        self.assertAlmostEqual(float(d[0][0]), 5.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(d[0] - np.array([3.0, 0.0]))), 2.0, places=6)

    def test_no_margin_is_unchanged(self):
        pts = [[0, 0], [1, 0], [0, 1]]
        self.assertTrue(np.array_equal(foundation.dilate(pts, 0.0), np.asarray(pts, np.float64)))

    def test_a_non_ring_is_unchanged(self):
        pts = [[0, 0], [1, 1]]
        self.assertTrue(np.array_equal(foundation.dilate(pts, 2.0), np.asarray(pts, np.float64)))


class GroundRangeTest(unittest.TestCase):
    def test_ring_and_centre(self):
        zf, zl = foundation.ground_range(lambda x, y: 10.0 + 0.5 * x,
                                         [[0, 0], [10, 0], [10, 10], [0, 10]], 10.0)
        self.assertEqual(zf, 15.0)
        self.assertEqual(zl, 10.0)

    def test_a_non_ring_is_the_centre(self):
        self.assertEqual(foundation.ground_range(lambda x, y: 1.0, [[0, 0]], 7.0), (7.0, 7.0))

    def test_large_ring_is_capped(self):
        ring = [[float(i), 0.0] for i in range(200)]
        calls = []

        def g(x, y):
            calls.append((x, y))
            return y

        foundation.ground_range(g, ring, 0.0)
        self.assertLessEqual(len(calls), foundation.MAX_RING)


class SkirtTest(unittest.TestCase):
    def test_walls_span_the_drop_and_face_outward(self):
        P, T, N = foundation.skirt([[0, 0], [4, 0], [4, 4], [0, 4]], 10.0, 7.0)
        self.assertEqual(P.shape, (16, 3))
        self.assertEqual(T.shape, (8, 3))
        self.assertAlmostEqual(float(P[:, 2].min()), 7.0)
        self.assertAlmostEqual(float(P[:, 2].max()), 10.0)
        for tri in T:
            a, b, c = P[tri[0]], P[tri[1]], P[tri[2]]
            n = np.cross(b - a, c - a)
            n /= np.linalg.norm(n)
            mid = (a + b + c) / 3.0
            self.assertGreater(float(np.dot(n[:2], mid[:2] - np.array([2.0, 2.0]))), 0.0)

    def test_no_drop_leaves_nothing(self):
        self.assertEqual(foundation.skirt([[0, 0], [1, 0], [1, 1]], 5.0, 5.0), (None, None, None))

    def test_a_line_is_not_a_ring(self):
        self.assertEqual(foundation.skirt([[0, 0], [1, 1]], 5.0, 1.0), (None, None, None))


class WriteTest(unittest.TestCase):
    def test_writes_a_readable_cdae(self):
        with tempfile.TemporaryDirectory() as d:
            fw = foundation.write(d, "8", [[0, 0], [4, 0], [4, 4], [0, 4]], 10.0, 7.0)
            self.assertEqual(fw["shape"], "threedmr_8_foundation.cdae")
            self.assertEqual(fw["material"], "threedmr_8_foundation")
            shape = cdae.read(os.path.join(d, fw["shape"]))
            meshes = [m for m in shape["meshes"] if m["type"] == 0]
            self.assertEqual(len(meshes), 1)
            verts = cdae.mesh_arrays(meshes[0])["verts"]
            self.assertAlmostEqual(float(verts[:, 2].min()), 7.0)
            self.assertAlmostEqual(float(verts[:, 2].max()), 10.0)

    def test_nothing_to_write(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(foundation.write(d, "8", [[0, 0], [1, 1]], 10.0, 7.0))


class _Frame:
    """enu_to_geodetic hands the local x, y straight back as (la, lo), so the tests' ground sees the model's
    own local frame (a slope is then just a function of x)."""

    def enu_to_geodetic(self, x, y, z):
        return np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(z, np.float64)


class CustomModelFoundationTest(unittest.TestCase):
    """_custom_tile_entries: a house on a slope is set on the highest ground under its footprint, with a
    plinth carried down to the lowest ground under and just outside it - no void under a hanging house."""

    def test_a_house_on_a_slope_gets_a_plinth(self):
        pos = np.array([[0, 0, 0], [10, 0, 0], [10, 8, 0], [0, 8, 0],       # a 10 x 8 m ground floor ...
                        [0, 0, 9], [10, 0, 9], [10, 8, 9], [0, 8, 9]], float)   # ... 9 m tall
        custom = [{"id": 8, "xy": (0.0, 0.0)}]
        ground = lambda la, lo: 10.0 + 0.4 * np.asarray(la, np.float64)   # 4 m across the footprint (x -5..5)
        written = {}

        def write_model(out_dir, model_id, positions, tris, uvs, nrm, pngs, ground_z=None, **kw):
            written["ground_z"] = ground_z
            return {"shape": "threedmr_8.cdae", "texture": None, "material": "threedmr_8",
                    "has_alpha": False, "alpha_cutoff": None}

        mesh = (pos, np.zeros((8, 2)), np.zeros((12, 3), np.int64), None,
                [(None, None, None, False, None)], np.zeros(12, np.int64))
        with tempfile.TemporaryDirectory() as d:
            out_dir = os.path.join(d, "s1")
            os.makedirs(out_dir)
            with mock.patch("threedmr.fetch_model", return_value=b"glb"), \
                 mock.patch("threedmr.gltf_mesh", return_value=mesh), \
                 mock.patch("threedmr.write_model", side_effect=write_model), \
                 mock.patch("threedmr.update_materials", return_value=None):
                entries, _radii, _b = bld._custom_tile_entries(
                    _Frame(), custom, ground, out_dir, "/temp/beamngEarth/s1")
            # what the wiring computes from the same footprint and ground (a slope rising 0.4 m/m to the east)
            outline = foundation.outline(bld._centred(pos))
            g = lambda x, y: 10.0 + 0.4 * x
            z_floor, z_low_in = foundation.ground_range(g, outline, 10.0)
            _, z_low_out = foundation.ground_range(g, foundation.dilate(outline, foundation.PROBE_MARGIN_M), 10.0)
            z_low = min(z_low_in, z_low_out)
            self.assertGreater(z_floor, 10.0, "the floor rises to the highest ground, not the centre's own 10")
            self.assertLess(z_low, 10.0)
            # the model is bedded on that highest ground, so it sits on top of the terrain
            self.assertAlmostEqual(written["ground_z"], z_floor, places=4)
            fnd = [e for e in entries if "foundation" in e["shape"]]
            self.assertEqual(len(fnd), 1)
            self.assertFalse(fnd[0].get("col", True), "the plinth is drawn only")
            meshes = [m for m in cdae.read(os.path.join(out_dir, "threedmr_8_foundation.cdae"))["meshes"]
                      if m["type"] == 0]
            verts = cdae.mesh_arrays(meshes[0])["verts"]
            # its top hugs the model's bedded base (z_floor - 0.2), its foot sits under the lowest ground
            self.assertAlmostEqual(float(verts[:, 2].max()), z_floor - 0.2 + foundation.TOP_OVERLAP_M, places=4)
            self.assertAlmostEqual(float(verts[:, 2].min()), z_low - foundation.BOTTOM_MARGIN_M, places=4)
            self.assertGreater(float(verts[:, 2].max()), 9.5, "the top stays under the ground, not a kerb")
            self.assertLess(float(verts[:, 2].max()), z_floor)

    def test_a_flat_footprint_gets_no_plinth(self):
        pos = np.array([[0, 0, 0], [10, 0, 0], [10, 8, 0], [0, 8, 0],
                        [0, 0, 9], [10, 0, 9], [10, 8, 9], [0, 8, 9]], float)
        mesh = (pos, np.zeros((8, 2)), np.zeros((12, 3), np.int64), None,
                [(None, None, None, False, None)], np.zeros(12, np.int64))
        with tempfile.TemporaryDirectory() as d:
            out_dir = os.path.join(d, "s1")
            os.makedirs(out_dir)
            with mock.patch("threedmr.fetch_model", return_value=b"glb"), \
                 mock.patch("threedmr.gltf_mesh", return_value=mesh), \
                 mock.patch("threedmr.write_model", return_value={"shape": "threedmr_8.cdae", "texture": None,
                                                                  "material": "threedmr_8", "has_alpha": False,
                                                                  "alpha_cutoff": None}), \
                 mock.patch("threedmr.update_materials", return_value=None):
                entries, _radii, _b = bld._custom_tile_entries(
                    _Frame(), [{"id": 8, "xy": (0.0, 0.0)}], lambda la, lo: np.full(np.shape(la), 10.0),
                    out_dir, "/temp/beamngEarth/s1")
            self.assertEqual([e for e in entries if "foundation" in e["shape"]], [])


if __name__ == "__main__":
    unittest.main()