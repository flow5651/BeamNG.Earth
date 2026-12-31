import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import areaground
import geodesy
import surface

FRAME = geodesy.EnuFrame(56.477, 53.818)    # (Sarapul, the user's flowerbed's town)


def feature(area_type, ring, kind="park"):
    return {"type": "Feature",
            "properties": {"kind": kind, "layer": "X_quarter", "areaType": area_type},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def enu_ring(x0, y0, x1, y1):
    """A GeoJSON ring ([lon, lat]) of an ENU rectangle in FRAME."""
    x = np.array([x0, x1, x1, x0, x0], np.float64)
    y = np.array([y0, y0, y1, y1, y0], np.float64)
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, np.zeros(len(x)))
    return [[float(lo), float(la)] for la, lo in zip(lat, lon)]


class _FakeLand:
    """land_use Features stand-in: neutral area_type + lon/lat rings."""
    def __init__(self, rows):
        self.attrs = {"area_type": np.array([at for at, _ in rows], dtype=object)}
        self._rings = [np.asarray(ring, np.float64) for _, ring in rows]

    def __len__(self):
        return len(self._rings)

    def parts(self, i):
        return [[self._rings[i]]]


class _FakeMD:
    """MapData stand-in: one land_use layer for every cell (or none when ready is false)."""
    def __init__(self, rows=None, ready=True):
        self.feats = _FakeLand(rows) if rows is not None else None
        self.ready = ready
        self.asked = []

    def has(self, key, layer):
        self.asked.append((key, layer))
        return self.ready

    def cell(self, key, layers=(), kind="demand"):
        md = self

        class _Cell:
            layers = {"land_use": md.feats}
        return _Cell()


# the streaming source reads map cells: the box must be a real place's (one/few z14 cells), not the whole globe
BOX = (FRAME.lat0 - .002, FRAME.lat0 + .002, FRAME.lon0 - .002, FRAME.lon0 + .002)


class AreaGroundStreamTest(unittest.TestCase):
    def test_area_type_from_land_use_selects_the_same_groups(self):
        md = _FakeMD([
            ("green", enu_ring(0, 0, 2, 2)),
            ("flowerbed", enu_ring(2, 0, 4, 2)),
            ("paved", enu_ring(0, 2, 2, 4)),
            ("square", enu_ring(2, 2, 4, 4)),
            ("asphalt", enu_ring(4, 0, 6, 2)),
            ("paved", enu_ring(4, 2, 6, 4)),          # (Immersive_park_polygon_pedestrian_stone)
            ("beach", enu_ring(6, 0, 8, 2)),          # (Immersive_park_polygon_pedestrian_sand)
        ])
        pads = areaground.pads(*BOX, md=md)
        self.assertEqual((len(pads["grass"]), len(pads["pavers"]), len(pads["asphalt"]), len(pads["sand"])),
                         (2, 3, 1, 1))
        self.assertTrue(all(layer == "land_use" for _, layer in md.asked))

    def test_missing_land_use_cell_is_reported_not_fatal(self):
        md = _FakeMD(ready=False)
        missing = []
        pads = areaground.pads(*BOX, md=md, on_missing=missing.append)
        self.assertEqual(sum(len(v) for v in pads.values()), 0)
        self.assertGreaterEqual(len(missing), 1)
        self.assertTrue(all(layer == "land_use" for _, layer in md.asked))

    def test_local_rings_from_streamed_areas_and_park_paving(self):
        md = _FakeMD([("paved", enu_ring(8, 8, 16, 16)),
                      ("flowerbed", enu_ring(0, 0, 16, 16))])
        rings = areaground.local_rings(FRAME, *BOX, 8.0, 8.0, 16.0, md=md)
        self.assertEqual([name for name, _ in rings], ["pavers"])
        inside = rings[0][1]
        self.assertEqual(sorted(map(tuple, inside)), [(0.0, 0.0), (0.0, 8.0), (8.0, 0.0), (8.0, 8.0)])
        self.assertEqual(areaground.signature(md)[0], "stream")


class AreaGroundTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.path = os.path.join(self.dir, "areas.geojson")
        self._old = os.environ.get(areaground.ENV)
        os.environ[areaground.ENV] = self.path
        areaground._loaded = None
        self.addCleanup(self._restore)

    def _restore(self):
        if self._old is None:
            os.environ.pop(areaground.ENV, None)
        else:
            os.environ[areaground.ENV] = self._old
        areaground._loaded = None

    def write(self, features):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": features}, f)

    def test_area_type_selects_the_material_group(self):
        self.write([
            feature("green", enu_ring(0, 0, 2, 2)),
            feature("flowerbed", enu_ring(2, 0, 4, 2)),
            feature("paved", enu_ring(0, 2, 2, 4)),
            feature("square", enu_ring(2, 2, 4, 4), kind="ground"),
            feature("asphalt", enu_ring(4, 0, 6, 2)),
            feature("beach", enu_ring(4, 2, 6, 4)),          # (left to the land cover)
        ])
        pads = areaground.pads(-90., 90., -180., 180.)
        self.assertEqual((len(pads["grass"]), len(pads["pavers"]), len(pads["asphalt"])), (2, 2, 1))

    def test_pads_only_reach_the_ring_boxes(self):
        self.write([feature("green", enu_ring(0, 0, 2, 2))])
        la, lo, _ = FRAME.enu_to_geodetic(1., 1., 0.)
        near = areaground.pads(float(la) - .001, float(la) + .001, float(lo) - .001, float(lo) + .001)
        far = areaground.pads(float(la) + 1., float(la) + 1.001, float(lo) + 1., float(lo) + 1.001)
        self.assertEqual(len(near["grass"]), 1)
        self.assertEqual(sum(len(v) for v in far.values()), 0)

    def test_missing_dataset_is_off(self):
        os.environ[areaground.ENV] = os.path.join(self.dir, "nope.geojson")
        areaground._loaded = None
        pads = areaground.pads(-90., 90., -180., 180.)
        self.assertEqual(sum(len(v) for v in pads.values()), 0)
        self.assertIsNone(areaground.signature())

    def test_paint_ground_pads_paints_grass_and_leaves_the_paved_areas_to_the_mesh(self):
        # grass over the whole grid, a paved pedestrian area on the right, an asphalt road stripe inside it
        self.write([
            feature("flowerbed", enu_ring(0, 0, 16, 16)),
            feature("square", enu_ring(8, 0, 16, 16), kind="ground"),
        ])
        y, x = np.mgrid[0:16:2., 0:16:2.]
        lat, lon, _ = FRAME.enu_to_geodetic(x, y, np.zeros(x.shape))
        ground = np.full(x.shape, surface.DIRT, np.uint8)
        ground[0, 4] = surface.ASPHALT              # a painted road cell inside the paved area
        sf = surface.Surface(None)
        self.addCleanup(sf.close)
        out = sf.paint_ground_pads(ground, lat, lon)
        self.assertTrue(np.all(out[0:4, 0:2] == surface.GRASS))          # the flowerbed, left half
        # the pedestrian area's samples go back to the land cover: the paved areas are drawn as vector
        # meshes from their own rings (surface.paint_ground_pads' docstring), so the 1 m layer maps never
        # show their staircase
        self.assertTrue(np.all(out[0:4, 6:8] == surface.DIRT))
        self.assertEqual(out[0, 4], surface.ASPHALT)                     # the road is not painted over
        self.assertNotIn(surface.PAVERS, out)

    def test_a_flowerbed_inside_a_pedestrian_square_stays_grass(self):
        # the provider's own layering (the user's point): a small Flowerbed_quarter is inside a larger
        # Pedestrian_quarter; the narrower polygon must win, so the flowerbed stays grass.
        self.write([
            feature("square", enu_ring(0, 0, 16, 16), kind="ground"),
            feature("flowerbed", enu_ring(4, 4, 8, 8)),
        ])
        y, x = np.mgrid[0:16:2., 0:16:2.]
        lat, lon, _ = FRAME.enu_to_geodetic(x, y, np.zeros(x.shape))
        ground = np.full(x.shape, surface.DIRT, np.uint8)
        sf = surface.Surface(None)
        self.addCleanup(sf.close)
        out = sf.paint_ground_pads(ground, lat, lon)
        self.assertEqual(out[3, 3], surface.GRASS)           # inside the flowerbed
        self.assertEqual(out[6, 6], surface.DIRT)            # the pedestrian square: to the mesh, not the map
        self.assertNotIn(surface.PAVERS, out)

    def test_pavers_do_not_paint_over_an_already_paved_lot(self):
        self.write([feature("paved", enu_ring(0, 0, 16, 16))])
        y, x = np.mgrid[0:16:2., 0:16:2.]
        lat, lon, _ = FRAME.enu_to_geodetic(x, y, np.zeros(x.shape))
        ground = np.full(x.shape, surface.BRICK, np.uint8)
        sf = surface.Surface(None)
        self.addCleanup(sf.close)
        np.testing.assert_array_equal(sf.paint_ground_pads(ground, lat, lon), ground)

    def test_local_rings_are_block_local_clipped_and_pavers_only(self):
        # a block whose south-west corner is ENU (8, 8), 16 m square
        self.write([
            feature("square", enu_ring(8, 8, 16, 16), kind="ground"),    # inside: local [0, 8]^2
            feature("square", enu_ring(-8, 0, 24, 16), kind="ground"),   # over both sides: clipped in
            feature("flowerbed", enu_ring(0, 0, 16, 16)),                # grass: not exported
        ])
        rings = areaground.local_rings(FRAME, -90., 90., -180., 180., 8.0, 8.0, 16.0)
        self.assertEqual([name for name, _ in rings], ["pavers", "pavers"])   # largest (clipped) first
        for _, pts in rings:                                   # every vertex inside the block
            for x, y in pts:
                self.assertGreaterEqual(x, 0.0)
                self.assertLessEqual(x, 16.0)
                self.assertGreaterEqual(y, 0.0)
                self.assertLessEqual(y, 16.0)
        wide, inside = rings[0][1], rings[1][1]
        self.assertEqual(sorted(map(tuple, wide)), [(0.0, 0.0), (0.0, 8.0), (16.0, 0.0), (16.0, 8.0)])
        self.assertEqual(sorted(map(tuple, inside)), [(0.0, 0.0), (0.0, 8.0), (8.0, 0.0), (8.0, 8.0)])

    def test_local_rings_off_dataset_is_empty(self):
        os.environ[areaground.ENV] = os.path.join(self.dir, "nope.geojson")
        areaground._loaded = None
        self.assertEqual(areaground.local_rings(FRAME, -90., 90., -180., 180., 0., 0., 16.), [])

    def test_local_rings_keep_the_painters_order(self):
        # ordered(): the largest first, so the narrower polygon is drawn last (over it) — the mesh
        # keeps that order too, and with it the layering the masks paint
        self.write([feature("paved", enu_ring(0, 0, 16, 16)),
                    feature("paved", enu_ring(4, 4, 8, 8))])
        rings = areaground.local_rings(FRAME, -90., 90., -180., 180., 0.0, 0.0, 16.0)
        areas = [abs(0.5 * sum(pts[i][0] * pts[(i + 1) % len(pts)][1]
                               - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts))))
                 for _, pts in rings]
        self.assertEqual(len(areas), 2)
        self.assertGreater(areas[0], areas[1])         # largest first


if __name__ == "__main__":
    unittest.main()