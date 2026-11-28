"""server/imagery.py's Yandex source ("yandex"): the elliptical-Mercator (EPSG:3395) forward mapping and the
reprojection of its tiles into the server's Web-Mercator grid (every other consumer reads an ordinary 3857
tile). No network: a fake transport serves the elliptical tiles."""
import io
import math
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import imagery  # noqa: E402
import missindex  # noqa: E402
import netfetch  # noqa: E402

TILE = imagery.TILE
YANDEX_E = 0.08181919084262149


def reference_x(lon, z):
    return (lon / 360.0 + 0.5) * (1 << z) * TILE


def reference_y(lat, z):
    """The reference forward mapping (beamng src/core/mercator.mjs latToTileY, in pixels)."""
    s = math.sin(math.radians(lat))
    t = math.tan(math.pi / 4 + math.radians(lat) / 2) * ((1 - YANDEX_E * s) / (1 + YANDEX_E * s)) ** (YANDEX_E / 2)
    return (1 - math.log(t) / math.pi) / 2 * (1 << z) * TILE


class YandexTransport:
    """netfetch transport serving the Yandex elliptical tiles: a value ramp along the global Yandex pixel row
    (so a tile's vertical placement in the reprojected output is checkable), constant across x."""

    def __init__(self, present=True):
        self.present = present
        self.requests = []

    def request(self, url, headers, timeout):
        q = parse_qs(urlsplit(url).query)
        z, x, y = int(q["z"][0]), int(q["x"][0]), int(q["y"][0])
        self.requests.append((z, x, y))
        if not self.present:
            return 404, {}, b""
        rows = np.arange(TILE) + y * TILE
        a = ((rows // 2) % 256).astype(np.uint8).repeat(TILE).reshape(TILE, TILE)
        buf = io.BytesIO()
        Image.fromarray(np.stack([a, a, a], -1)).save(buf, "JPEG", quality=95)
        return 200, {}, buf.getvalue()


class YandexNet(imagery.Imagery):
    def __init__(self, cache_dir, transport, **kw):
        fast = {h: replace(p, rate=1e9, burst=1e9) for h, p in netfetch.POLICIES.items()}
        net = netfetch.Fetcher(transport=transport, sleep=lambda s: None, policies=fast)
        super().__init__(cache_dir, ("yandex",), fetcher=net, **kw)


class ProjectionTest(unittest.TestCase):
    def test_yandex_px_matches_the_elliptical_reference(self):
        for lat, lon, z in [(0.0, 0.0, 10), (56.85, 53.2, 19), (36.5785, -118.2923, 17), (-33.9, 151.2, 14)]:
            x, y = imagery.yandex_px(lat, lon, z)
            self.assertAlmostEqual(float(x), reference_x(lon, z), places=4)
            self.assertAlmostEqual(float(y), reference_y(lat, z), places=4)

    def test_x_is_the_web_mercator_grid_y_is_not(self):
        lat, lon, z = 56.85, 53.2, 19
        x, y = imagery.yandex_px(lat, lon, z)
        wx, wy = imagery.mercator_px(lat, lon, z)
        self.assertAlmostEqual(float(x), float(wx), places=6)     # Yandex shares the longitude grid
        self.assertGreater(abs(float(y) - float(wy)), TILE)       # ... but its latitude grid is shifted


class ReprojectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_tile_is_web_mercator_and_reads_the_shifted_yandex_rows(self):
        z, x, y = 17, 77_000, 43_000
        tr = YandexTransport()
        im = YandexNet(self.tmp.name, tr)
        self.addCleanup(im.close)
        data = im.raw(imagery.SOURCES["yandex"], z, x, y)
        self.assertIsNotNone(data)
        a = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        self.assertEqual(a.shape, (TILE, TILE, 3))
        # the Yandex tiles asked for are the ones under the 3857 tile's own columns, at the SHIFTED rows
        bx0, by0, bx1, by1 = imagery.mercator_bbox(z, x, y)
        latc = math.degrees(2 * math.atan(math.exp(((by0 + by1) / 2) / imagery.R_MERC)) - math.pi / 2)
        lonc = math.degrees(((bx0 + bx1) / 2) / imagery.R_MERC)
        ex, ey = imagery.yandex_px(latc, lonc, z)
        self.assertTrue(all(qx == int(ex // TILE) for _, qx, _ in tr.requests))
        self.assertIn(int(ey // TILE), [qy for _, _, qy in tr.requests])
        self.assertNotIn(y, [qy for _, _, qy in tr.requests])     # a spherical grid would have read (x, y)
        # the source ramp lands at the rows the projection says (within JPEG/bilinear blur)
        rows = by1 - (np.arange(TILE) + 0.5) / TILE * (by1 - by0)
        lat = np.degrees(2 * np.arctan(np.exp(rows / imagery.R_MERC)) - np.pi / 2)
        _, want_y = imagery.yandex_px(lat, np.full(TILE, lonc), z)
        expected = (np.floor(want_y) // 2) % 256
        got = a[:, 8, 0].astype(float)
        self.assertGreater(float((np.abs(got - expected) < 4).mean()), 0.9)

    def test_missing_tile_is_recorded_and_none(self):
        z, x, y = 17, 77_000, 43_000
        im = YandexNet(self.tmp.name, YandexTransport(present=False))
        self.addCleanup(im.close)
        self.assertIsNone(im.raw(imagery.SOURCES["yandex"], z, x, y))
        _, miss = im._paths(imagery.SOURCES["yandex"], z, x, y)
        self.assertTrue(missindex.known(miss))                   # remembered: the next source fills it

    def test_cached_reprojected_tile_is_served_without_network(self):
        z, x, y = 17, 77_000, 43_000
        tr = YandexTransport()
        im = YandexNet(self.tmp.name, tr)
        self.addCleanup(im.close)
        first = im.raw(imagery.SOURCES["yandex"], z, x, y)
        n = len(tr.requests)
        self.assertEqual(im.raw(imagery.SOURCES["yandex"], z, x, y), first)
        path, _ = im._paths(imagery.SOURCES["yandex"], z, x, y)
        self.assertTrue(os.path.exists(path))
        self.assertEqual(len(tr.requests), n)                    # the second read came from disk


if __name__ == "__main__":
    unittest.main()
