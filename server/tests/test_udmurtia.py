"""Udmurtia weighted DEM pack (server/udmurtia.py, server/dem.py, server/credits.py).

The fusion math follows Karavaev (2026): Table 2 global weights 1/WRMSE^2, local weights
1/(K eps)^2 and the weighted average; the tile pack is read on dem.py's z12 grid, overrides
Mapterhorn there without fetching it, mirrors apart (u<ident>) and is credited as dem:udmurtia.
Synthetic packs only; no network."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import credits  # noqa: E402
import dem as demmod  # noqa: E402
import geodesy  # noqa: E402
import udmurtia  # noqa: E402
from test_dem import TerrariumFetcher  # noqa: E402

SARAPUL = (12, 2660, 1265)
IZHEVSK = (12, 2653, 1257)


def make_pack(root, tiles, ident="testident0001", **doc_extra):
    """Write a synthetic pack at root; tiles: {(x, y): float32 [512, 512]}."""
    os.makedirs(root, exist_ok=True)
    rows = []
    for (x, y), a in tiles.items():
        p = os.path.join(root, "z12", str(x), f"{y}.f32z")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(udmurtia.pack_tile(np.asarray(a, np.float32)))
        rows.append([int(x), int(y)])
    doc = {"format": udmurtia.FORMAT, "release": udmurtia.RELEASE, "ident": ident,
           "bbox": [51.0, 55.0, 55.0, 59.0], "tiles": rows}
    doc.update(doc_extra)
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return doc


class FusionMathTest(unittest.TestCase):
    def test_table2_weights(self):
        w = udmurtia.weights_from_rmse({"a": 1.0, "b": 2.0})
        self.assertAlmostEqual(w["a"], 0.8)
        self.assertAlmostEqual(w["b"], 0.2)
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                udmurtia.weights_from_rmse({"a": bad})
        g = udmurtia.global_weights()
        self.assertEqual(set(g), set(udmurtia.UDGU_STATS))
        self.assertAlmostEqual(sum(g.values()), 1.0, places=12)
        # 1 / WRMSE^2, normalised (Table 2: GEDTM30 1.899, FABDEM 1.934, ...)
        for k, (rmse, _mae, _me) in udmurtia.UDGU_STATS.items():
            ratio = g[k] / g["fabdem"]
            want = (udmurtia.UDGU_STATS["fabdem"][0] / rmse) ** 2
            self.assertAlmostEqual(ratio, want, places=12)
        self.assertGreater(g["gedtm30"], g["fabdem"])
        self.assertGreater(g["fabdem"], g["merit"])
        self.assertGreater(g["merit"], g["nasadem"])
        self.assertGreater(g["nasadem"], g["eeko"])
        # only the sources present, renormalised
        g3 = udmurtia.global_weights(["fabdem", "gedtm30", "nasadem"])
        self.assertEqual(set(g3), {"fabdem", "gedtm30", "nasadem"})
        self.assertAlmostEqual(sum(g3.values()), 1.0, places=12)
        self.assertAlmostEqual(g3["fabdem"] / g3["gedtm30"], g["fabdem"] / g["gedtm30"], places=12)

    def test_local_weights(self):
        errs = {"a": np.array([1.0, 2.0, 4.0], np.float32), "b": np.array([2.0, 2.0, 2.0], np.float32)}
        w = udmurtia.local_weights(errs, {"a": 1.0, "b": 2.0})
        np.testing.assert_allclose(w["a"], 1.0 / np.array([1.0, 4.0, 16.0]), rtol=1e-6)
        np.testing.assert_allclose(w["b"], 1.0 / (2.0 * 2.0) ** 2 * np.ones(3), rtol=1e-6)
        # K scales the error so the predicted mean matches WMAE: bigger K -> smaller weight
        w2 = udmurtia.local_weights(errs, {"a": 2.0, "b": 2.0})
        np.testing.assert_allclose(w2["a"], w["a"] / 4.0, rtol=1e-6)
        # non-finite / tiny errors keep a finite weight (the smallest positive error, floor 1e-3)
        w3 = udmurtia.local_weights({"a": np.array([np.nan, np.inf, 0.0, 0.0001], np.float32)}, {"a": 1.0})
        self.assertTrue(np.isfinite(w3["a"]).all())
        self.assertTrue((w3["a"] > 0).all())
        self.assertAlmostEqual(float(w3["a"][3]), 1.0 / (1e-3) ** 2, delta=1.0)
        w4 = udmurtia.local_weights({"a": np.array([np.nan, np.inf], np.float32)}, {"a": 1.0})
        np.testing.assert_allclose(w4["a"], 1.0)
        with self.assertRaises(ValueError):
            udmurtia.local_weights(errs, {"a": 0.0, "b": 1.0})

    def test_fuse(self):
        a = np.array([[10.0, 10.0], [10.0, np.nan]], np.float32)
        b = np.array([[20.0, 20.0], [20.0, 20.0]], np.float32)
        out, ok = udmurtia.fuse({"a": a, "b": b}, {"a": 1.0, "b": 1.0})
        self.assertTrue(ok.all())
        np.testing.assert_allclose(out, [[15.0, 15.0], [15.0, 20.0]])
        out, ok = udmurtia.fuse({"a": a, "b": b}, {"a": 1.0, "b": 3.0})
        np.testing.assert_allclose(out, [[17.5, 17.5], [17.5, 20.0]])
        # explicit validity mask (a valid height that happens to be 0, or a masked source)
        m = np.array([[True, False], [True, True]])
        out, ok = udmurtia.fuse({"a": (np.zeros((2, 2), np.float32), m), "b": b}, {"a": 1.0, "b": 1.0})
        np.testing.assert_allclose(out, [[10.0, 20.0], [10.0, 10.0]])
        # per-cell weights broadcast over the tile
        wa = np.array([[1.0, 3.0], [1.0, 1.0]], np.float32)
        out, ok = udmurtia.fuse({"a": a, "b": b}, {"a": wa, "b": 1.0})
        np.testing.assert_allclose(out, [[15.0, 12.5], [15.0, 20.0]])
        # missing source / all invalid -> NaN and ok False there
        out, ok = udmurtia.fuse({"a": a, "b": None}, {"a": 1.0, "b": 1.0})
        self.assertFalse(ok[1, 1])
        self.assertTrue(np.isnan(out[1, 1]))
        self.assertTrue(ok[0, 0])
        out, ok = udmurtia.fuse({"a": None}, {"a": 1.0})
        self.assertEqual(out.shape, (0, 0))
        self.assertFalse(ok.any())

    def test_tile_grid(self):
        lat, lon = udmurtia.tile_axes(12, 2660, 1265, size=4)
        self.assertEqual(lat.shape, (4, 4))
        self.assertGreater(lat[0, 0], lat[-1, 0], "row 0 is north")
        self.assertLess(lon[0, 0], lon[0, -1], "columns run west to east")
        s, w, n, e = udmurtia.tile_bounds(12, 2660, 1265)
        self.assertAlmostEqual(w, 2660 / 4096 * 360 - 180, places=12)
        self.assertAlmostEqual(e, 2661 / 4096 * 360 - 180, places=12)
        self.assertTrue(s < 56.4766 < n and w < 53.8192 < e, "Sarapul centre is in 12/2660/1265")
        self.assertEqual(udmurtia.tiles_for_bbox((53.8192, 56.4766, 53.8193, 56.4767)), [(2660, 1265)])
        self.assertEqual(udmurtia.tiles_for_bbox((53.205, 56.852, 53.2051, 56.8521)), [(2653, 1257)])
        tiles = udmurtia.tiles_for_bbox((51.09, 55.82, 54.47, 58.58))
        self.assertEqual(len(tiles), 2301)
        self.assertIn((2660, 1265), tiles)
        self.assertIn((2653, 1257), tiles)
        with self.assertRaises(ValueError):
            udmurtia.tiles_for_bbox((1, 2, 0, 3))

    def test_pack_roundtrip(self):
        rng = np.random.default_rng(7)
        a = (rng.normal(120.0, 15.0, (512, 512))).astype(np.float32)
        a[0, 0] = np.nan
        b = udmurtia.unpack_tile(udmurtia.pack_tile(a))
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        m = ~np.isnan(a)
        np.testing.assert_array_equal(a[m], b[m])


class PackReadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(setattr, udmurtia, "_ACTIVE_IDENT", None)
        self.root = os.path.join(tmp.name, "udmurtia")

    def test_read_and_cache(self):
        a = np.full((512, 512), 83.5, np.float32)
        b = np.arange(512 * 512, dtype=np.float32).reshape(512, 512)
        make_pack(self.root, {SARAPUL[1:]: a, IZHEVSK[1:]: b}, ident="abc123def456")
        u = udmurtia.UdmurtiaDem(self.root)
        self.assertTrue(u.ok)
        self.assertEqual((u.ident, u.release), ("abc123def456", udmurtia.RELEASE))
        self.assertTrue(u.covers(*SARAPUL))
        self.assertFalse(u.covers(13, SARAPUL[1], SARAPUL[2]), "z12 pack only")
        self.assertFalse(u.covers(12, 0, 0), "outside the pack")
        h, ok = u.tile(*SARAPUL)
        np.testing.assert_array_equal(h, a)
        self.assertTrue(ok.all())
        os.remove(os.path.join(self.root, "z12", str(SARAPUL[1]), f"{SARAPUL[2]}.f32z"))
        h2, _ = u.tile(*SARAPUL)
        self.assertIs(h2, h, "cached in memory")
        h3, _ = u.tile(*IZHEVSK)
        np.testing.assert_array_equal(h3, b)
        # .npy fallback and NaN validity
        d = os.path.join(self.root, "z12", "2654")
        os.makedirs(d, exist_ok=True)
        arr = np.full((512, 512), 7.0, np.float32)
        arr[5, 6] = np.nan
        np.save(os.path.join(d, "1257.npy"), arr)
        doc = json.load(open(os.path.join(self.root, "manifest.json"), encoding="utf-8"))
        doc["tiles"].append([2654, 1257])
        json.dump(doc, open(os.path.join(self.root, "manifest.json"), "w", encoding="utf-8"))
        u2 = udmurtia.UdmurtiaDem(self.root)
        h4, ok4 = u2.tile(12, 2654, 1257)
        self.assertTrue(ok4[0, 0])
        self.assertFalse(ok4[5, 6])

    def test_bad_manifest(self):
        self.assertFalse(udmurtia.UdmurtiaDem(self.root).ok, "absent")
        os.makedirs(self.root, exist_ok=True)
        with open(os.path.join(self.root, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump({"format": "other/9", "tiles": [[1, 2]]}, fh)
        self.assertFalse(udmurtia.UdmurtiaDem(self.root).ok)
        with open(os.path.join(self.root, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump({"format": udmurtia.FORMAT, "tiles": []}, fh)
        self.assertFalse(udmurtia.UdmurtiaDem(self.root).ok)

    def test_open_dem_env(self):
        make_pack(self.root, {SARAPUL[1:]: np.zeros((512, 512), np.float32)})
        cache = os.path.dirname(self.root)
        env = {k: v for k, v in os.environ.items() if k not in ("BNE_UDMURTIA", "BNE_UDMURTIA_DEM")}
        with mock.patch.dict(os.environ, env, clear=True):
            u = udmurtia.open_dem(cache)
            self.assertIsNotNone(u)
            self.assertEqual(u.root, os.path.abspath(self.root) if os.path.isabs(self.root) else self.root)
            self.assertEqual(udmurtia.active_ident(), u.ident)
        with mock.patch.dict(os.environ, dict(env, BNE_UDMURTIA="0"), clear=True):
            self.assertIsNone(udmurtia.open_dem(cache))
            self.assertIsNone(udmurtia.active_ident())
        with mock.patch.dict(os.environ, dict(env, BNE_UDMURTIA_DEM="off"), clear=True):
            self.assertIsNone(udmurtia.open_dem(cache))
            self.assertIsNone(udmurtia.active_ident())
        with mock.patch.dict(os.environ, dict(env, BNE_UDMURTIA_DEM=self.root), clear=True):
            self.assertIsNotNone(udmurtia.open_dem("/nonexistent"))
            self.assertEqual(udmurtia.active_ident(), "testident0001")


class DemIntegrationTest(unittest.TestCase):
    """dem.py reads the pack at z12 without Mapterhorn, mirrors it apart and credits it."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(setattr, udmurtia, "_ACTIVE_IDENT", None)
        self.cache = os.path.join(tmp.name, "cache")
        self.dem_dir = os.path.join(self.cache, "dem")
        self.pack = os.path.join(self.dem_dir, "udmurtia")
        self.pattern = (120.0 + np.arange(512, dtype=np.float32)[None, :] * 0.01
                        + np.arange(512, dtype=np.float32)[:, None] * 0.02)
        make_pack(self.pack, {SARAPUL[1:]: self.pattern}, ident="pack0000abcd")
        self.env = mock.patch.dict(os.environ, {"BNE_UDMURTIA": "1"})
        self.env.start()
        os.environ.pop("BNE_UDMURTIA_DEM", None)
        self.addCleanup(self.env.stop)

    @mock.patch.object(demmod, "ENDPOINT_RELEASE", demmod.MT_RELEASE)
    def test_overrides_mapterhorn_and_mirrors_apart(self):
        f = TerrariumFetcher()
        dm = demmod.Dem(self.dem_dir, fetcher=f)
        self.assertIsNotNone(dm.udmurtia)
        self.assertIn("u" + "pack0000abcd", dm._mirror_path(SARAPUL))
        self.assertNotIn("upack0000abcd", dm._mirror_path((12, 1, 1)), "other tiles keep Mapterhorn's key")
        a = dm._load_tile(SARAPUL)
        np.testing.assert_allclose(a, self.pattern, atol=1e-4)
        self.assertEqual(f.calls, [], "the pack replaces Mapterhorn's tile whole (no fetch)")
        self.assertIn(SARAPUL, dm.udmurtia_served)
        self.assertTrue(os.path.exists(dm._mirror_path(SARAPUL)), "pack tile mirrored under u<ident>")
        # a second Dem reads the mirror and still credits the pack
        dm2 = demmod.Dem(self.dem_dir, fetcher=f)
        b = dm2._load_tile(SARAPUL)
        np.testing.assert_allclose(b, self.pattern, atol=1e-4)
        self.assertIn(SARAPUL, dm2.udmurtia_served)
        # credits: the z12 tile and a finer descendant (ancestor in udmurtia_served); the pack
        # replaces Mapterhorn, so the mirror hit must not also credit Mapterhorn
        frame = geodesy.EnuFrame(56.4766, 53.8192)
        ids = credits.tile_sources(frame, (-20.0, -20.0, 20.0, 20.0), dm2, 12, None)
        self.assertEqual(ids, {"dem:udmurtia"})
        zx, zy = demmod._tile_xy(56.4766, 53.8192, 16)
        ids16 = credits.tile_sources(frame, (-20.0, -20.0, 20.0, 20.0), dm2, 16, None)
        self.assertEqual(ids16, {"dem:udmurtia"})
        self.assertEqual(credits.label("dem:udmurtia"), "Udmurtia DEM fusion (UDGU)")
        self.assertIn("Karavaev", credits.full_label("dem:udmurtia"))
        # the active pack's ident enters the derived-data keys (plan / CIP / lidar identities)
        self.assertEqual(demmod.udmurtia_ident(), "pack0000abcd")
        self.assertIn("-upack0000abcd", demmod.provenance_id())

    @mock.patch.object(demmod, "ENDPOINT_RELEASE", demmod.MT_RELEASE)
    def test_finer_tiles_derive_from_pack_mirror_apart(self):
        """z16 inside the pack derives from its z12 ancestor (no Mapterhorn), mirrors under u<ident>
        and credits the pack after a mirror hit (stale pre-pack z16 mirror files are not read)."""
        zx, zy = demmod._tile_xy(56.4766, 53.8192, 16)
        fine = (16, zx, zy)
        f = TerrariumFetcher()
        dm = demmod.Dem(self.dem_dir, fetcher=f)
        self.assertIn("u" + "pack0000abcd", dm._mirror_path(fine))
        with mock.patch.dict(os.environ, {"BNE_UDMURTIA": "0"}):
            off = demmod.Dem(self.dem_dir, fetcher=TerrariumFetcher())
        self.assertNotIn("upack0000abcd", off._mirror_path(fine), "the pack changes the finer mirror key too")
        a = dm._load_tile(fine)
        self.assertEqual(a.shape, (512, 512))
        self.assertTrue(np.isfinite(a).all())
        self.assertEqual(f.calls, [], "no Mapterhorn/AWS fetch for the finer tile under the pack")
        self.assertIn(SARAPUL, dm.udmurtia_served)
        self.assertNotIn(fine, dm.served)
        self.assertTrue(os.path.exists(dm._mirror_path(fine)))
        dm2 = demmod.Dem(self.dem_dir, fetcher=f)
        b = dm2._load_tile(fine)
        np.testing.assert_allclose(b, a, atol=1e-4)
        self.assertIn(SARAPUL, dm2.udmurtia_served)
        frame = geodesy.EnuFrame(56.4766, 53.8192)
        ids = credits.tile_sources(frame, (-20.0, -20.0, 20.0, 20.0), dm2, 16, None)
        self.assertEqual(ids, {"dem:udmurtia"})

    @mock.patch.object(demmod, "ENDPOINT_RELEASE", demmod.MT_RELEASE)
    def test_off_switch(self):
        with mock.patch.dict(os.environ, {"BNE_UDMURTIA": "0"}):
            dm = demmod.Dem(self.dem_dir, fetcher=TerrariumFetcher())
            self.assertIsNone(dm.udmurtia)
            self.assertNotIn("upack0000abcd", dm._mirror_path(SARAPUL))

    @mock.patch.object(demmod, "ENDPOINT_RELEASE", demmod.MT_RELEASE)
    def test_partial_tile_blends_into_mapterhorn(self):
        """A tile with NaN cells keeps Mapterhorn's heights there (ok mask from the pack)."""
        part = self.pattern.copy()
        part[:10, :10] = np.nan
        make_pack(self.pack, {SARAPUL[1:]: part}, ident="packpartial1")
        f = TerrariumFetcher()
        dm = demmod.Dem(self.dem_dir, fetcher=f)
        a = dm._load_tile(SARAPUL)
        self.assertTrue(np.isfinite(a).all())
        self.assertAlmostEqual(float(a[0, 0]), float(100 + SARAPUL[1] % 1000), delta=5.0)
        self.assertAlmostEqual(float(a[200, 200]), float(self.pattern[200, 200]), delta=1e-3)
        self.assertTrue(f.calls, "Mapterhorn was read for the missing cells")


if __name__ == "__main__":
    unittest.main()
