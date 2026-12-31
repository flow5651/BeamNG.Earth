import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import geodesy
import roadmasks

FRAME = geodesy.EnuFrame(56.4705, 53.8074)    # Sarapul


def enu_ring(x0, y0, x1, y1):
    x = np.array([x0, x1, x1, x0, x0], np.float64)
    y = np.array([y0, y0, y1, y1, y0], np.float64)
    lat, lon, _ = FRAME.enu_to_geodetic(x, y, np.zeros(len(x)))
    return [[float(lo), float(la)] for la, lo in zip(lat, lon)]


def poly_feature(layer, ring):
    return {"type": "Feature",
            "properties": {"kind": "roadContour", "layer": layer},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def line_lonlat(x0, x1, y, n=3):
    xs = np.linspace(x0, x1, n)
    ys = np.full(n, y, np.float64)
    lat, lon, _ = FRAME.enu_to_geodetic(xs, ys, np.zeros(n))
    return lon, lat


class RoadMasksTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "roadwidth-contours.geojson")
        self._old = os.environ.get(roadmasks.ENV)
        os.environ[roadmasks.ENV] = self.path
        roadmasks.clear_cache()
        self.addCleanup(self._restore)

    def _restore(self):
        if self._old is None:
            os.environ.pop(roadmasks.ENV, None)
        else:
            os.environ[roadmasks.ENV] = self._old
        roadmasks.clear_cache()

    def write(self, features):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": features}, f)
        roadmasks.clear_cache()

    def test_width_and_lawn_from_masks(self):
        self.write([
            poly_feature("road_contour_surface", enu_ring(0, -4, 100, 4)),
            poly_feature("road_contour_lawn", enu_ring(0, 4, 100, 6.5)),
            poly_feature("road_contour_curb", enu_ring(0, 6.5, 100, 6.7)),
        ])
        lon, lat = line_lonlat(0, 100, 0, 3)
        p = roadmasks.profile(lon, lat, 7.0)
        self.assertTrue(p["any"])
        self.assertTrue(p["covered"].all())
        self.assertAlmostEqual(float(np.median(p["width"])), 8.0, delta=0.25)
        self.assertTrue(p["lawn_any"][1])
        self.assertFalse(p["lawn_any"][-1])
        self.assertAlmostEqual(float(np.median(p["lawn"][1])), 2.5, delta=0.35)
        self.assertTrue((p["lawn"][-1] == 0).all())

    def test_outside_coverage_falls_back(self):
        self.write([poly_feature("road_contour_surface", enu_ring(0, -4, 100, 4))])
        lon, lat = line_lonlat(0, 100, 80, 3)
        p = roadmasks.profile(lon, lat, 7.0)
        self.assertFalse(p["any"])
        self.assertTrue(np.isnan(p["width"]).all())
        self.assertEqual(roadmasks.signature()[0], roadmasks.VERSION)

    def test_junction_spike_filtered_and_short_gap_interpolated(self):
        self.write([
            poly_feature("road_contour_surface", enu_ring(0, -4, 45, 4)),
            # a wide junction polygon at x=45..50 (a 30 m spike)
            poly_feature("road_contour_surface", enu_ring(45, -15, 50, 15)),
            poly_feature("road_contour_surface", enu_ring(50, -4, 100, 4)),
        ])
        lon, lat = line_lonlat(0, 100, 0, 6)
        p = roadmasks.profile(lon, lat, 7.0)
        self.assertTrue(p["covered"].all())
        self.assertLess(float(np.max(p["width"])), 12.0)
        self.assertAlmostEqual(float(np.median(p["width"])), 8.0, delta=0.6)

    def test_missing_file_is_off(self):
        self.assertIsNone(roadmasks.signature())
        lon, lat = line_lonlat(0, 100, 0, 2)
        p = roadmasks.profile(lon, lat, 7.0)
        self.assertFalse(p["any"])


if __name__ == "__main__":
    unittest.main()
