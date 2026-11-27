"""sitesground: the ground under a building's footprint levelled (Russia's raw DSM: the roof in the heights).

A synthetic 40 x 40 m footprint whose raw DEM is a flat 3 m roof over it (103 m) and the yard round it (100 m):
inside the footprint the ground becomes the yard's plane, so the building's base (base_z = gmax of that ground)
stops standing on its own roof; the far field is untouched, and another country is left alone.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import geodesy  # noqa: E402
import polygon  # noqa: E402
import sitesground  # noqa: E402


LAT0, LON0 = 56.4756, 53.8157
HALF_M = 20.0
YARD_Z, ROOF_Z = 100.0, 103.0


def _ring_at(frame, ce, cn, half=HALF_M):
    e = np.array([-half, half, half, -half, -half]) + ce
    n = np.array([-half, -half, half, half, -half]) + cn
    lat, lon, _ = frame.enu_to_geodetic(e, n, np.zeros(len(e)))
    return np.column_stack((lon, lat))


def _ring(frame, half=HALF_M):
    return _ring_at(frame, 0.0, 0.0, half)


class _Dem:
    """A DEM that is the yard (YARD_Z) everywhere but a flat roof (ROOF_Z) inside the footprint."""

    def __init__(self, ring):
        self.ring = ring

    def sample(self, lat, lon, zoom, progress=None):
        lat = np.asarray(lat, np.float64)
        lon = np.asarray(lon, np.float64)
        shape = np.broadcast(lat, lon).shape
        la = np.broadcast_to(lat, shape).ravel()
        lo = np.broadcast_to(lon, shape).ravel()
        z = np.full(la.shape, YARD_Z)
        z[polygon.contains_points(self.ring, np.column_stack((lo, la)))] = ROOF_Z
        return z.reshape(shape) if shape else float(z[0])


class _MultiDem:
    """A DEM that is the yard (YARD_Z) everywhere but a flat roof (ROOF_Z) inside any of the given rings."""

    def __init__(self, rings):
        self.rings = rings

    def sample(self, lat, lon, zoom, progress=None):
        lat = np.asarray(lat, np.float64)
        lon = np.asarray(lon, np.float64)
        shape = np.broadcast(lat, lon).shape
        la = np.broadcast_to(lat, shape).ravel()
        lo = np.broadcast_to(lon, shape).ravel()
        z = np.full(la.shape, YARD_Z)
        for r in self.rings:
            z[polygon.contains_points(r, np.column_stack((lo, la)))] = ROOF_Z
        return z.reshape(shape) if shape else float(z[0])


class _Feats:
    def __init__(self, ring, fid="b1"):
        self._ring, self.ids = ring, [fid]

    def __len__(self):
        return 1

    def parts(self, i):
        return [[self._ring]]


class _MultiFeats:
    """Several footprints (id, lon/lat ring) of one map cell's "buildings" layer."""

    def __init__(self, pairs):
        self._rings, self.ids = [r for _, r in pairs], [fid for fid, _ in pairs]

    def __len__(self):
        return len(self._rings)

    def parts(self, i):
        return [[self._rings[i]]]


class _Cell:
    def __init__(self, feats):
        self.layers = {"buildings": feats}


class _Md:
    def __init__(self, feats):
        self._feats = feats

    def cell(self, key, layers=(), kind="demand"):
        return _Cell(self._feats)


class SitesGroundTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(LAT0, LON0)
        self.ring = _ring(self.frame)
        # the raw DSM's roof tail reaches 3 m past the walls (the footprint itself is where the map says)
        self.dem = _Dem(_ring(self.frame, HALF_M + 3.0))
        self.g = sitesground.SiteGrader(_Md(_Feats(self.ring)), self.dem, raw={"RU"},
                                        country_at=lambda la, lo: "RU")

    def _ll(self, e, n):
        lat, lon, _ = self.frame.enu_to_geodetic(np.asarray(e, float), np.asarray(n, float),
                                                 np.zeros(np.shape(e)))
        return lat, lon

    def test_the_roof_is_replaced_by_the_yard(self):
        la, lo = self._ll([0.0, 10.0, -10.0], [0.0, 5.0, -5.0])
        z = self.dem.sample(la, lo, 16)
        self.assertTrue(np.allclose(z, ROOF_Z))
        flat = self.g.apply(la, lo, z)
        self.assertTrue(np.allclose(flat, YARD_Z, atol=0.05), flat)

    def test_the_building_base_no_longer_stands_on_its_roof(self):
        la, lo = self._ll([-HALF_M + 1, HALF_M - 1], [-HALF_M + 1, HALF_M - 1])
        flat = self.g.apply(la, lo, self.dem.sample(la, lo, 16))
        self.assertAlmostEqual(float(np.max(flat)), YARD_Z, delta=0.05)     # base_z's gmax

    def test_the_ground_returns_to_the_dem_outside(self):
        la, lo = self._ll([HALF_M + 2.5, 200.0], [0.0, 200.0])
        z = self.dem.sample(la, lo, 16)
        out = self.g.apply(la, lo, z)
        self.assertGreater(float(out[0]), YARD_Z + 0.05)                    # the blend, not the plane yet
        self.assertLess(float(out[0]), ROOF_Z - 0.05)
        self.assertAlmostEqual(float(out[1]), YARD_Z, places=3)             # far away: untouched

    def test_another_country_is_left_alone(self):
        g = sitesground.SiteGrader(_Md(_Feats(self.ring)), self.dem, raw={"RU"},
                                   country_at=lambda la, lo: "DE")
        la, lo = self._ll([0.0], [0.0])
        z = self.dem.sample(la, lo, 16)
        self.assertAlmostEqual(float(g.apply(la, lo, z)[0]), ROOF_Z)

    def test_the_wrapped_dem_is_levelled(self):
        src = self.g.wrap(self.dem)
        la, lo = self._ll([0.0], [0.0])
        self.assertAlmostEqual(float(src.sample(la, lo, 16)[0]), YARD_Z, delta=0.05)

    def test_no_building_is_no_change(self):
        la, lo = self._ll([500.0], [500.0])
        z = self.dem.sample(la, lo, 16)
        self.assertAlmostEqual(float(self.g.apply(la, lo, z)[0]), float(z[0]))

    def test_the_dsm_roof_tail_is_not_the_ground(self):
        # A 40 x 40 m footprint whose DSM roof smears 12 m past the walls (a 30 m Copernicus pixel): a collar of
        # a few metres sat on the tail and the ground stayed high (Sarapul's 50 x 26 m block, 2026-11-27).
        ring = _ring(self.frame)
        dem = _MultiDem([_ring(self.frame, HALF_M + 12.0)])
        g = sitesground.SiteGrader(_Md(_MultiFeats([("b1", ring)])), dem, raw={"RU"},
                                   country_at=lambda la, lo: "RU")
        la, lo = self._ll([0.0], [0.0])
        flat = g.apply(la, lo, dem.sample(la, lo, 16))
        self.assertAlmostEqual(float(np.max(flat)), YARD_Z, delta=0.1, msg=flat)   # the yard, not the roof

    def test_a_neighbours_roof_is_not_the_ground(self):
        # b2 stands 4 m east of b1: b1's collar crosses b2's roof, which must not become b1's level.
        r1 = _ring(self.frame)
        r2 = _ring_at(self.frame, 2 * HALF_M + 4.0, 0.0)
        dem = _MultiDem([r1, r2])
        g = sitesground.SiteGrader(_Md(_MultiFeats([("b1", r1), ("b2", r2)])), dem, raw={"RU"},
                                   country_at=lambda la, lo: "RU")
        la, lo = self._ll([0.0], [0.0])
        flat = g.apply(la, lo, dem.sample(la, lo, 16))
        self.assertAlmostEqual(float(np.max(flat)), YARD_Z, delta=0.1, msg=flat)   # the yard, not b2's roof

    def test_the_rules_signature_is_stable(self):
        self.assertEqual(sitesground.signature(), sitesground.signature())
        self.assertEqual(len(sitesground.signature()), 16)


if __name__ == "__main__":
    unittest.main()