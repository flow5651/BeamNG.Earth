"""dem.py: the DSM ground filter keeps the raw DSM in Dem.raw_countries (Sarapul, 2026-11-26).

GLO-30 holds no building across Sarapul's centre (87-93 m, ~1 m over the crossroads) and the 400 m opening of
the ground filter reached the Kama valley 10-13 m below -- a ravine where a street and a car park are. The
rule is country-based; country_at (countrybounds.py) is stubbed here, so the test needs no border file.
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dem  # noqa: E402


def _xy(lat, lon, z=12):
    """The z12 tile (x, y) of (lat, lon) (EPSG:3857, the grid tile_lat_lon inverts)."""
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x % n, y


def _dem(countries):
    d = object.__new__(dem.Dem)             # _raw_ground touches nothing else
    d.raw_countries = frozenset(countries)
    d._raw_cache = {}
    return d


class RawCountriesTest(unittest.TestCase):
    def setUp(self):
        self._orig = dem.country_at
        self.addCleanup(lambda: setattr(dem, "country_at", self._orig))

    def test_tile_lat_lon_inverts_the_grid(self):
        for lat, lon in ((56.477, 53.817), (52.52, 13.40), (-33.87, 151.21)):
            tlat, tlon = dem.tile_lat_lon(*_xy(lat, lon))
            self.assertAlmostEqual(tlat, lat, delta=0.05)
            self.assertAlmostEqual(tlon, lon, delta=0.05)

    def test_a_listed_country_keeps_the_raw_dsm(self):
        dem.country_at = lambda lat, lon: "RU" if lat > 56 else "DE"
        d = _dem({"RU"})
        self.assertTrue(d._raw_ground(*_xy(56.477, 53.817)))
        self.assertFalse(d._raw_ground(*_xy(52.52, 13.40)))

    def test_no_countries_runs_the_filter_everywhere(self):
        dem.country_at = lambda lat, lon: "RU"
        self.assertFalse(_dem(set())._raw_ground(*_xy(56.477, 53.817)))

    def test_an_unknown_country_keeps_the_filter(self):
        dem.country_at = lambda lat, lon: None          # countrybounds' Absent: no border data
        self.assertFalse(_dem({"RU"})._raw_ground(*_xy(56.477, 53.817)))

    def test_the_lookup_is_cached_per_tile(self):
        calls = []
        dem.country_at = lambda lat, lon: calls.append((lat, lon)) or "RU"
        d = _dem({"RU"})
        for _ in range(3):
            d._raw_ground(*_xy(56.477, 53.817))
        self.assertEqual(len(calls), 1)

    def test_the_mirror_key_distinguishes_the_rule(self):
        """A raw-country tile and a filtered one must not share a decoded-mirror path."""
        def key(countries):
            d = object.__new__(dem.Dem)
            d.cache_dir, d.hkdtm, d.lidarbc, d.raw_countries = "/tmp/c", None, None, frozenset(countries)
            return d._mirror_path((12, 1000, 500))
        self.assertNotEqual(key({"RU"}), key(set()))
        self.assertNotEqual(key({"RU"}), key({"BY"}))


if __name__ == "__main__":
    unittest.main()
