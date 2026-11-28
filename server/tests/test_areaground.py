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

    def test_paint_ground_pads_turns_grass_into_pavers_but_keeps_roads(self):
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
        self.assertTrue(np.all(out[0:4, 6:8] == surface.PAVERS))         # the pedestrian area, right half
        self.assertEqual(out[0, 4], surface.ASPHALT)                     # the road is not painted over
        self.assertEqual(np.count_nonzero(out == surface.DIRT), 0)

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
        self.assertEqual(out[6, 6], surface.PAVERS)          # the pedestrian square around it
        self.assertNotIn(surface.DIRT, out)

    def test_pavers_do_not_paint_over_an_already_paved_lot(self):
        self.write([feature("paved", enu_ring(0, 0, 16, 16))])
        y, x = np.mgrid[0:16:2., 0:16:2.]
        lat, lon, _ = FRAME.enu_to_geodetic(x, y, np.zeros(x.shape))
        ground = np.full(x.shape, surface.BRICK, np.uint8)
        sf = surface.Surface(None)
        self.addCleanup(sf.close)
        np.testing.assert_array_equal(sf.paint_ground_pads(ground, lat, lon), ground)


if __name__ == "__main__":
    unittest.main()