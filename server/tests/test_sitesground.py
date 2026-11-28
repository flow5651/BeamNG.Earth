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


def _ring_rect(frame, hw, hn):
    """A hw x hn half-size rectangle round the frame's origin (a parking lot: longer than wide)."""
    e = np.array([-hw, hw, hw, -hw, -hw])
    n = np.array([-hn, -hn, hn, hn, -hn])
    lat, lon, _ = frame.enu_to_geodetic(e, n, np.zeros(len(e)))
    return np.column_stack((lon, lat))


def _ring_subdiv_south(frame, hb):
    """A square whose south edge is cut into four segments (four collar rays on one line: a courtyard's shared wall)."""
    pts = [(-hb, -hb), (-hb / 2, -hb), (0.0, -hb), (hb / 2, -hb), (hb, -hb), (hb, hb), (-hb, hb)]
    e = np.array([p[0] for p in pts] + [pts[0][0]], float)
    n = np.array([p[1] for p in pts] + [pts[0][1]], float)
    lat, lon, _ = frame.enu_to_geodetic(e, n, np.zeros(len(e)))
    return np.column_stack((lon, lat))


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


class _BumpyDem:
    """The yard (YARD_Z) everywhere, a smooth dome (amp m at its centre, 0 at the ring's edges) inside the ring:
    the raw DSM on a parking lot, which the asphalt and the stall lines are painted on. slope_e / slope_n add a
    general fall across the whole yard (a lot on a hillside)."""

    def __init__(self, frame, ring, amp=1.0, w=60.0, h=40.0, slope_e=0.0, slope_n=0.0):
        self.frame, self.ring, self.amp, self.w, self.h = frame, ring, amp, w, h
        self.slope_e, self.slope_n = slope_e, slope_n

    def sample(self, lat, lon, zoom, progress=None):
        lat = np.asarray(lat, np.float64)
        lon = np.asarray(lon, np.float64)
        shape = np.broadcast(lat, lon).shape
        la = np.broadcast_to(lat, shape).ravel()
        lo = np.broadcast_to(lon, shape).ravel()
        e, n, _ = self.frame.geodetic_to_enu(la, lo, np.zeros(la.shape))
        z = np.full(la.shape, YARD_Z) + self.slope_e * e + self.slope_n * n
        ins = polygon.contains_points(self.ring, np.column_stack((lo, la)))
        if ins.any():
            z[ins] += self.amp * np.cos(np.pi * e[ins] / self.w) * np.cos(np.pi * n[ins] / self.h)
        return z.reshape(shape) if shape else float(z[0])


class _SlopeDem:
    """A yard falling at slope s to the north (a lot on a hillside), flat otherwise."""

    def __init__(self, frame, s=0.10):
        self.frame, self.s = frame, s

    def sample(self, lat, lon, zoom, progress=None):
        lat = np.asarray(lat, np.float64)
        lon = np.asarray(lon, np.float64)
        shape = np.broadcast(lat, lon).shape
        la = np.broadcast_to(lat, shape).ravel()
        lo = np.broadcast_to(lon, shape).ravel()
        _e, n, _ = self.frame.geodetic_to_enu(la, lo, np.zeros(la.shape))
        z = YARD_Z + self.s * n
        return z.reshape(shape) if shape else float(z[0])


class _Feats:
    def __init__(self, ring, fid="b1"):
        self._ring, self.ids = ring, [fid]
        self.kind = np.array([3])
        self.attrs = {}

    def __len__(self):
        return 1

    def parts(self, i):
        return [[self._ring]]


class _MultiFeats:
    """Several footprints (id, lon/lat ring) of one map cell's "buildings" layer."""

    def __init__(self, pairs):
        self._rings, self.ids = [r for _, r in pairs], [fid for fid, _ in pairs]
        self.kind = np.full(len(self._rings), 3)
        self.attrs = {}

    def __len__(self):
        return len(self._rings)

    def parts(self, i):
        return [[self._rings[i]]]


class _LotFeats:
    """The "infrastructure" layer's parking polygons (class "parking", kind 3)."""

    def __init__(self, pairs, cls="parking", surface=None):
        self._rings = [r for _, r in pairs]
        self.ids = [fid for fid, _ in pairs]
        self.kind = np.full(len(self._rings), 3)
        self.attrs = {"class": np.array([cls] * len(self._rings), dtype=object)}
        if surface is not None:
            self.attrs["surface"] = np.array([surface] * len(self._rings), dtype=object)

    def __len__(self):
        return len(self._rings)

    def parts(self, i):
        return [[self._rings[i]]]


class _Cell:
    def __init__(self, bld, lots=None):
        self.layers = {"buildings": bld, "infrastructure": lots}


class _Md:
    def __init__(self, feats, lots=None):
        self._feats, self._lots = feats, lots

    def cell(self, key, layers=(), kind="demand"):
        return _Cell(self._feats if "buildings" in layers else None,
                     self._lots if "infrastructure" in layers else None)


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

    def test_a_bad_plane_only_lowers_a_building_never_raises(self):
        # A collar that survived along one edge only (a shared wall, a courtyard: the neighbours left no yard) is
        # a line, not a plane: its fit tilts far past the ground round it. Sarapul's yard between two houses
        # (56.476055, 53.816114, 2026-11-27: "такие спайки рельефа надо сглаживать до общего уровня ... а тут
        # такая гора"): a building's ground is only lowered (its roof read to the yard), so the yard round it is
        # never raised into a hill; and the plane is clamped to the collar's levels, so the tilt's far side cannot
        # dig a pit either.
        lo0, lo1 = float(self.ring[:, 0].min()) - 0.001, float(self.ring[:, 0].max()) + 0.001
        la0, la1 = float(self.ring[:, 1].min()) - 0.001, float(self.ring[:, 1].max()) + 0.001
        bld, _ = self.g._items(la0, lo0, la1, lo1)
        key, bid, ring = bld[0]
        p = self.g._plan(key, bid, ring)
        self.assertIsNotNone(p.plane)
        la, lo = self._ll([-HALF_M + 1, HALF_M - 1, HALF_M + 5.0],      # two inside (the roof), one on the yard
                          [-HALF_M + 1, HALF_M - 1, 0.0])
        raw = np.asarray(self.dem.sample(la, lo, 16), float)
        for slope in (sitesground.SLOPE_MAX, -sitesground.SLOPE_MAX):   # the degenerate fit's cross slope, both ways
            mx, my, z0, _, _ = p.plane
            p.plane = (mx, my, z0, float(slope), 0.0)
            out = np.asarray(self.g.apply(la, lo, raw), float)
            self.assertTrue(np.all(out <= raw + 1e-6), (slope, out, raw))   # only lowered, never raised
            self.assertTrue(np.all(out >= p.zlo - sitesground.PLANE_MARGIN_M - 0.05), (slope, out))

    def test_a_parking_lot_is_levelled(self):
        # A 60 x 40 m lot painted on the ground (surface.paint_lots): the raw DSM's 1 m dome flattens to a plane,
        # so the asphalt and the stall lines do not follow it (Russia's raw DSM, 2026-11-27).
        lot = _ring_rect(self.frame, 30.0, 20.0)
        dem = _BumpyDem(self.frame, lot, amp=1.0, w=60.0, h=40.0)
        g = sitesground.SiteGrader(_Md(None, _LotFeats([("l1", lot)])), dem, raw={"RU"},
                                   country_at=lambda la, lo: "RU")
        la, lo = self._ll([0.0, 20.0, -20.0], [0.0, 10.0, -10.0])
        raw = dem.sample(la, lo, 16)
        self.assertGreater(float(np.ptp(raw)), 0.5)                 # the lot's own bump
        flat = g.apply(la, lo, raw)
        self.assertLess(float(np.ptp(flat)), 0.15, flat)            # a plane now
        self.assertGreater(float(flat.mean()), YARD_Z - 0.25)
        self.assertLess(float(flat.mean()), YARD_Z + 1.25)

    def test_a_lot_follows_its_own_slope_without_its_bumps(self):
        # A lot on a hillside (the user, 2026-11-27: "ровная плоскость по уклону, без бугров"): the plane is fitted
        # on the lot's OWN interior, so it keeps the lot's fall (not levelled flat) while the raw DSM's dome is
        # smoothed away -- the strip along the Kama fell ~7 % over 144 m.
        lot = _ring_rect(self.frame, 30.0, 20.0)
        dem = _BumpyDem(self.frame, lot, amp=1.0, w=60.0, h=40.0, slope_e=0.06)
        g = sitesground.SiteGrader(_Md(None, _LotFeats([("l1", lot)])), dem, raw={"RU"},
                                   country_at=lambda la, lo: "RU")
        e = np.array([-25.0, 0.0, 25.0])
        la, lo = self._ll(e, np.zeros(3))
        raw = np.asarray(dem.sample(la, lo, 16), float)
        flat = np.asarray(g.apply(la, lo, raw), float)
        self.assertGreater(float(np.ptp(raw)), 2.5)                     # the fall and the dome
        coef = np.polyfit(e, flat, 1)
        self.assertAlmostEqual(float(coef[0]), 0.06, delta=0.015)       # the lot's own fall, kept
        self.assertLess(float(np.ptp(flat - np.polyval(coef, e))), 0.15, flat)  # the bumps, smoothed away

    def test_a_collar_along_one_edge_cannot_tilt_the_plane(self):
        # A block walled in on three sides leaves the collar along one edge only -- a line, not a plane. The cross
        # fall cannot be read from the line out and must not be extrapolated as a 17 % tilt whose wedge cut through
        # the roof (the Sarapul courtyard's steps, 2026-11-27): the plane is clamped to what the collar's own levels
        # support. The same ring with its collar open all round reads the real fall.
        hb = 10.0
        r = _ring_subdiv_south(self.frame, hb)
        dem = _SlopeDem(self.frame, s=0.10)
        nb = [_ring_at(self.frame, 0.0, 2 * hb + 4.0), _ring_at(self.frame, 2 * hb + 4.0, 0.0),
              _ring_at(self.frame, -(2 * hb + 4.0), 0.0)]
        full = sitesground.SitePlan([r], lambda la, lo: dem.sample(la, lo, 16))
        line = sitesground.SitePlan([r], lambda la, lo: dem.sample(la, lo, 16), avoid=nb)
        self.assertIsNotNone(full.plane)
        self.assertIsNotNone(line.plane)
        s_full = float(np.hypot(full.plane[3], full.plane[4]))
        s_line = float(np.hypot(line.plane[3], line.plane[4]))
        self.assertAlmostEqual(s_full, 0.10, delta=0.02)                # the open collar reads the fall
        self.assertLess(s_line, 0.7 * s_full, (s_full, s_line))         # the line cannot: clamped well below

    def test_a_grass_lot_is_left_alone(self):
        lot = _ring_rect(self.frame, 30.0, 20.0)
        dem = _BumpyDem(self.frame, lot, amp=1.0, w=60.0, h=40.0)
        g = sitesground.SiteGrader(_Md(None, _LotFeats([("l1", lot)], surface="grass")), dem, raw={"RU"},
                                   country_at=lambda la, lo: "RU")
        la, lo = self._ll([0.0], [0.0])
        raw = dem.sample(la, lo, 16)
        self.assertAlmostEqual(float(g.apply(la, lo, raw)[0]), float(raw[0]))

    def test_a_house_in_a_lot_stands_on_its_own_ground(self):
        # The lot's ring wraps the house: its roof must not lift the lot's plane, and the house (applied after
        # the lot) stands on the yard, not on the lot's plane over its own roof.
        lot = _ring_rect(self.frame, 30.0, 20.0)
        house = _ring(self.frame, 10.0)
        dem = _MultiDem([house])
        g = sitesground.SiteGrader(_Md(_Feats(house), _LotFeats([("l1", lot)])), dem, raw={"RU"},
                                   country_at=lambda la, lo: "RU")
        la, lo = self._ll([0.0], [0.0])
        flat = g.apply(la, lo, dem.sample(la, lo, 16))
        self.assertAlmostEqual(float(flat[0]), YARD_Z, delta=0.1)

    def test_the_road_plans_ground_is_the_levelled_lot(self):
        # The plans' profiles (and the grading that follows them) are made on blockworker.plan_elev: it must be the
        # sites-levelled ground, or a flat lot's own aisles pull it back to the raw relief (the big parking lot,
        # 2026-11-27). The raw dome is 1 m high; the plans' ground must be the lot's plane.
        import types

        import blockworker
        lot = _ring_rect(self.frame, 30.0, 20.0)
        dem = _BumpyDem(self.frame, lot, amp=1.0, w=60.0, h=40.0)
        g = sitesground.SiteGrader(_Md(None, _LotFeats([("l1", lot)])), dem, raw={"RU"},
                                   country_at=lambda la, lo: "RU")
        la, lo = self._ll([0.0, 20.0, -20.0], [0.0, 10.0, -10.0])
        self.assertGreater(float(np.ptp(dem.sample(la, lo, 16))), 0.5)      # the raw lot is bumpy
        old = blockworker._s
        try:
            blockworker._s = types.SimpleNamespace(dem=dem, lids=None, sites=g)
            lev = np.asarray(blockworker.plan_elev(la, lo), np.float64)
        finally:
            blockworker._s = old
        self.assertLess(float(np.ptp(lev)), 0.15, lev)                     # the lot's plane, not the dome

    def test_the_rules_signature_is_stable(self):
        self.assertEqual(sitesground.signature(), sitesground.signature())
        self.assertEqual(len(sitesground.signature()), 16)


if __name__ == "__main__":
    unittest.main()