"""Offline Udmurtia DEM pipeline tests: predictors, GeoTIFF mosaic sampling, tile fusion,
pack writing/resume, local error models (Random Forest) and control-point parsing.

No network: synthetic GeoTIFFs (mapfixtures.tiff_bytes) and constant/function samplers."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (os.path.join(ROOT, "server"), os.path.join(ROOT, "tools"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
import cog  # noqa: E402
import mapfixtures as mf  # noqa: E402
import udmurtia  # noqa: E402
import udmurtia_dem as pipe  # noqa: E402
import udmurtia_predictors as pred  # noqa: E402


class FuncSampler:
    def __init__(self, fn, label="fake"):
        self.fn = fn
        self.label = label
        self.name = label

    def sample(self, lat, lon):
        la, lo = np.broadcast_arrays(np.asarray(lat, np.float64), np.asarray(lon, np.float64))
        return np.asarray(self.fn(la, lo), np.float32), np.ones(la.shape, bool)


class ConstSampler:
    def __init__(self, value, ok=True, label="const"):
        self.value, self.ok, self.label, self.name = value, ok, label, label

    def sample(self, lat, lon):
        la, lo = np.broadcast_arrays(np.asarray(lat, np.float64), np.asarray(lon, np.float64))
        return (np.full(la.shape, self.value, np.float32),
                np.full(la.shape, self.ok, bool))


class PredictorsTest(unittest.TestCase):
    def test_grid_axes_and_sampling(self):
        bbox = (53.78, 56.46, 53.88, 56.52)
        lat, lon, meta = pred.grid_axes(bbox, 4.0)
        self.assertEqual((meta["rows"], meta["cols"]), (len(lat), len(lon)))
        self.assertTrue(lat[0] > lat[-1], "north to south")
        self.assertTrue(lon[0] < lon[-1], "west to east")
        self.assertAlmostEqual(float(lat[0]), bbox[3] - 0.5 * 4.0 / 3600.0, places=9)
        a = (np.arange(meta["rows"], dtype=np.float32)[:, None] * 100.0
             + np.arange(meta["cols"], dtype=np.float32)[None, :]).astype(np.float32)
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        got = pred.sample_grid(a, la, lo, meta)
        np.testing.assert_allclose(got, a, atol=1e-3)
        # bilinear at half-pixel offsets
        la2, lo2 = np.meshgrid(lat[:1] - 0.0, lon, indexing="ij")
        self.assertEqual(pred.sample_grid(a, la2, lo2, meta).shape, (1, meta["cols"]))
        # clamping outside the grid
        out = pred.sample_grid(a, np.array([lat[-1] - 10.0]), np.array([lon[0] - 10.0]), meta)
        self.assertEqual(float(out[0]), float(a[-1, 0]))

    def test_d8_accumulation_plane(self):
        h = np.tile(np.array([3.0, 2.0, 1.0], np.float32), (3, 1))    # descends east
        acc = pred.d8_accumulation(h, 30.0, 30.0)
        np.testing.assert_allclose(acc, np.tile(np.array([1.0, 2.0, 3.0], np.float32), (3, 1)))

    def test_predictors_on_plane_and_valley(self):
        lat, lon, meta = pred.grid_axes((53.80, 56.45, 53.82, 56.47), 1.0)
        rows, cols = meta["rows"], meta["cols"]
        dlat = meta["step"]
        mid = rows // 2
        # plane rising east: downhill west, slope constant
        h = (100.0 + 0.10 * (np.arange(cols, dtype=np.float64)[None, :] - cols / 2.0)
             * np.ones((rows, 1))).astype(np.float32)
        pr = pred.compute_predictors(h, lat, lon, tpi_radius=2, stream_cells=1e9)
        midlat = float(np.mean(lat))
        dx_m = 111320.0 * np.cos(np.radians(midlat)) * dlat
        dy_m = 111132.0 * dlat
        # gradient 0.10 m per column -> slope ~ atan(0.10 / dx_m); plane values are h in metres per cell
        want_slope = np.arctan(0.10 / dx_m)
        np.testing.assert_allclose(pr["slope"][mid, mid], want_slope, rtol=1e-2)
        self.assertAlmostEqual(float(pr["aspect_sin"][mid, mid]), -1.0, places=2)
        self.assertAlmostEqual(float(pr["aspect_cos"][mid, mid]), 0.0, places=2)
        self.assertAlmostEqual(float(pr["tri"][mid, mid]), float(np.sqrt(6 * 0.01)), places=3)
        self.assertAlmostEqual(float(pr["vrm"][mid, mid]), 0.0, places=4)
        self.assertAlmostEqual(float(pr["convergence"][mid, mid]), 0.0, places=3)
        self.assertAlmostEqual(float(pr["tpi"][mid, mid]), 0.0, places=3)
        cell_m = float(np.sqrt(dx_m * dy_m))
        self.assertAlmostEqual(float(pr["dist_water"][mid, mid]),
                               cell_m * max(rows, cols), delta=cell_m * 2)
        # flat DEM: no downhill, every cell accumulates itself
        flat = np.full((rows, cols), 50.0, np.float32)
        prf = pred.compute_predictors(flat, lat, lon, stream_cells=50.0)
        np.testing.assert_array_equal(prf["flow_acc"], np.ones((rows, cols), np.float32))
        self.assertTrue((np.abs(prf["slope"]) < 1e-6).all())
        # bowl / valley: concave -> positive convergence, flow accumulates to the middle, streams exist
        yy, xx = np.mgrid[0:rows, 0:cols]
        bowl = (100.0 + 0.05 * np.hypot(xx - cols / 2.0, yy - rows / 2.0)).astype(np.float32)
        prb = pred.compute_predictors(bowl, lat, lon, stream_cells=10.0)
        self.assertGreater(float(prb["convergence"][mid, mid]), 0.0)
        self.assertGreater(float(prb["flow_acc"].max()), 10.0)
        self.assertGreater(float(prb["vrm"].max()), 0.0)
        self.assertGreater(float(prb["tri"].max()), 0.0)
        self.assertEqual(float(prb["dist_water"][mid, mid]), 0.0, "the bowl's centre is a stream cell")
        # NaNs are filled, not propagated
        nanh = bowl.copy()
        nanh[0, 0] = np.nan
        prn = pred.compute_predictors(nanh, lat, lon)
        for v in prn.values():
            self.assertTrue(np.isfinite(v).all())

    def test_box_mean(self):
        a = np.ones((10, 10), np.float32) * 3.0
        np.testing.assert_allclose(pred._box_mean(a, 2), 3.0)
        a[5, 5] = 9.0
        m = pred._box_mean(a, 1)
        self.assertAlmostEqual(float(m[5, 5]), (8 * 3.0 + 9.0) / 9.0, places=5)
        self.assertAlmostEqual(float(m[5, 4]), (8 * 3.0 + 9.0) / 9.0, places=5)
        self.assertAlmostEqual(float(m[0, 0]), 3.0, places=5)


class SamplingTest(unittest.TestCase):
    def make_tiff(self, root, name, lon0, lat0, fn, **kw):
        w = h = 100
        tile = 32

        def tile_fn(tx, ty):
            rr, cc = np.mgrid[0:tile, 0:tile]
            gx = cc + tx * tile
            gy = rr + ty * tile
            lon = lon0 + (gx + 0.5) * 0.01
            lat = lat0 + 1.0 - (gy + 0.5) * 0.01
            return fn(lon, lat).astype(np.float32)
        opts = dict(pixel_scale=(0.01, 0.01), tiepoint=(lon0, lat0 + 1.0), epsg=4326, nodata=None)
        opts.update(kw)
        data = mf.tiff_bytes(w, h, tile, tile_fn, np.float32, **opts)
        p = os.path.join(root, name)
        with open(p, "wb") as fh:
            fh.write(data)
        return p

    def test_local_mosaic_sampling(self):
        def f(lon, lat):
            return 100.0 + 10.0 * (lon - 53.0) + 20.0 * (lat - 56.0)
        with tempfile.TemporaryDirectory() as d:
            p1 = self.make_tiff(d, "a.tif", 53.0, 56.0, f)
            p2 = self.make_tiff(d, "b.tif", 54.0, 56.0, f)
            cache = cog.TileCache(16 * 1024 * 1024)
            c1, c2 = pipe.open_local_cog(p1, cache), pipe.open_local_cog(p2, cache)
            ms = pipe.MosaicSampler([c1, c2], "test")
            lons = np.array([53.2, 53.99, 54.01, 54.8])
            lats = np.array([56.5, 56.5, 56.5, 56.5])
            v, ok = ms.sample(lats, lons)
            self.assertTrue(ok.all())
            np.testing.assert_allclose(v, f(lons, lats), atol=0.05)
            v2, ok2 = ms.sample(np.array([56.5, 57.5]), np.array([53.5, 53.5]))
            self.assertTrue(ok2[0])
            self.assertFalse(ok2[1], "outside both tiles")
            # directory form and nearest sampling
            ms2 = pipe.open_local_mosaic(d, "dir", cache)
            self.assertEqual(len(ms2.parts), 2)
            near = pipe.MosaicSampler([pipe.open_local_cog(p1, cache)], "n", nearest=True)
            lon, lat = 53.25, 56.75
            vn, okn = near.sample(np.array([lat]), np.array([lon]))
            self.assertTrue(okn[0])
            col = int(np.floor((lon - 53.0) / 0.01))
            row = int(np.floor((56.0 + 1.0 - lat) / 0.01))
            self.assertAlmostEqual(float(vn[0]), float(f(53.0 + (col + 0.5) * 0.01,
                                                            56.0 + 1.0 - (row + 0.5) * 0.01)), places=4)
            # projected GeoTIFFs are refused (the tool works in EPSG:4326)
            bad = self.make_tiff(d, "bad.tif", 53.0, 56.0, f, epsg=3857, projected=True)
            with self.assertRaises(ValueError):
                pipe.open_local_cog(bad, cache)
            # LocalRange reads byte ranges
            lr = pipe.LocalRange(p1)
            with open(p1, "rb") as fh:
                raw = fh.read()
            self.assertEqual(lr.read(10, 30), raw[10:30])
            self.assertEqual(lr.read(len(raw) - 5, len(raw) + 100), raw[-5:])

    def test_sample_source_grid(self):
        class Linear:
            def sample(self, lat, lon):
                la, lo = np.broadcast_arrays(np.asarray(lat), np.asarray(lon))
                return (la * 100.0 + lo).astype(np.float32), np.ones(la.shape, bool)
        lat = np.linspace(56.5, 56.4, 70)
        lon = np.linspace(53.7, 53.9, 40)
        out, ok = pipe.sample_source_grid(Linear(), lat, lon, band_rows=16)
        self.assertTrue(ok.all())
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        np.testing.assert_allclose(out, la * 100.0 + lo, rtol=1e-6)


class NamesTest(unittest.TestCase):
    def test_source_names(self):
        self.assertEqual(pipe.fabdem_tile_name(56, 53), "N56E053_FABDEM_V1-2.tif")
        self.assertEqual(pipe.fabdem_block_name(56, 53), "N50E050-N60E060_FABDEM_V1-2")
        self.assertEqual(pipe.nasadem_tile_name(56, 53), "NASADEM_HGT_n56e053.tif")
        tiles = pipe.degree_tiles(pipe.DEFAULT_BBOX)
        self.assertEqual(len(tiles), 16)
        self.assertIn((56, 53), tiles)
        self.assertIn((55, 51), tiles)
        self.assertIn((58, 54), tiles)
        self.assertEqual(len(pipe._tile_names((51.09, 55.82, 54.47, 58.58), 3)), 4)
        self.assertIn((54, 51), pipe._tile_names((51.09, 55.82, 54.47, 58.58), 3))
        self.assertIn((57, 54), pipe._tile_names((51.09, 55.82, 54.47, 58.58), 3))


class PackBuildTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.samplers = {
            "fabdem": ConstSampler(100.0, label="fabdem"),
            "gedtm30": ConstSampler(200.0, label="gedtm30"),
            "nasadem": ConstSampler(300.0, label="nasadem"),
        }
        self.sources = ["fabdem", "gedtm30", "nasadem"]
        self.weights = udmurtia.global_weights(self.sources)
        self.bbox = (53.78, 56.46, 53.88, 56.52)

    def test_build_and_read_pack(self):
        out = os.path.join(self.root, "pack")
        doc = pipe.build_pack(out, self.bbox, self.samplers, self.sources, self.weights,
                              tiles=[(2660, 1265)], extra_manifest={"note": "test"},
                              log=lambda *a: None)
        self.assertEqual(doc["format"], udmurtia.FORMAT)
        self.assertEqual(doc["tiles"], [[2660, 1265]])
        self.assertEqual(len(doc["ident"]), 12)
        self.assertEqual(doc["sources"], self.sources)
        self.assertEqual(doc["weighting"], "global")
        self.assertEqual(set(doc["stats"]), set(self.sources))
        self.assertIn("Karavaev", doc["citation"])
        self.assertIn("fabdem", doc["source_info"])
        self.assertAlmostEqual(sum(doc["weights"].values()), 1.0, places=9)
        u = udmurtia.UdmurtiaDem(out)
        self.assertTrue(u.ok)
        self.assertEqual(u.ident, doc["ident"])
        h, ok = u.tile(12, 2660, 1265)
        want = 100.0 * self.weights["fabdem"] + 200.0 * self.weights["gedtm30"] + \
            300.0 * self.weights["nasadem"]
        self.assertTrue(ok.all())
        np.testing.assert_allclose(h, want, atol=1e-4)
        # same config in another directory -> same ident (no timestamps in ident)
        out2 = os.path.join(self.root, "pack2")
        doc2 = pipe.build_pack(out2, self.bbox, self.samplers, self.sources, self.weights,
                               tiles=[(2660, 1265)], extra_manifest={"note": "test"},
                               log=lambda *a: None)
        self.assertEqual(doc2["ident"], doc["ident"])
        out3 = os.path.join(self.root, "pack3")
        doc3 = pipe.build_pack(out3, self.bbox, self.samplers, self.sources, self.weights,
                               tiles=[(2660, 1265)], log=lambda *a: None)
        self.assertNotEqual(doc3["ident"], doc["ident"], "manifest inputs are part of the ident")

    def test_resume_and_limit(self):
        out = os.path.join(self.root, "pack")
        calls = []
        orig = pipe.write_tile

        def counted(root, x, y, a):
            calls.append((x, y))
            return orig(root, x, y, a)
        with mock.patch.object(pipe, "write_tile", counted):
            d1 = pipe.build_pack(out, self.bbox, self.samplers, self.sources, self.weights,
                                 tiles=[(2660, 1265), (2661, 1265)], limit=1, log=lambda *a: None)
            self.assertEqual(len(d1["tiles"]), 1)
            self.assertEqual(len(calls), 1)
            d2 = pipe.build_pack(out, self.bbox, self.samplers, self.sources, self.weights,
                                 tiles=[(2660, 1265), (2661, 1265)], resume=True, log=lambda *a: None)
            self.assertEqual(len(d2["tiles"]), 2)
            self.assertEqual(len(calls), 2)
            d3 = pipe.build_pack(out, self.bbox, self.samplers, self.sources, self.weights,
                                 tiles=[(2660, 1265), (2661, 1265)], resume=True, log=lambda *a: None)
            self.assertEqual(len(calls), 2, "existing tiles are not rewritten")
            self.assertEqual(d3["tiles"], d2["tiles"])

    def test_missing_source_falls_back_and_nan_cells(self):
        class Masked(ConstSampler):
            def sample(self, lat, lon):
                v, ok = super().sample(lat, lon)
                ok = ok.copy()
                ok[0, 0] = False
                return v, ok
        samplers = dict(self.samplers)
        samplers["fabdem"] = Masked(100.0, label="fabdem")
        out = os.path.join(self.root, "pack")
        doc = pipe.build_pack(out, self.bbox, samplers, self.sources, self.weights,
                              tiles=[(2660, 1265)], log=lambda *a: None)
        self.assertEqual(doc["tiles"], [[2660, 1265]])
        h, ok = udmurtia.UdmurtiaDem(out).tile(12, 2660, 1265)
        self.assertTrue(ok[0, 0], "the other sources still give a height there")
        self.assertTrue(ok[1, 1])
        want = (200.0 * self.weights["gedtm30"] + 300.0 * self.weights["nasadem"]) / \
            (self.weights["gedtm30"] + self.weights["nasadem"])
        self.assertAlmostEqual(float(h[0, 0]), want, places=3)
        # a cell where every source is invalid is NaN/ok False; an empty tile is skipped
        samplers3 = {k: Masked(100.0, label=k) for k in self.sources}
        out3 = os.path.join(self.root, "pack_nan")
        pipe.build_pack(out3, self.bbox, samplers3, self.sources, self.weights,
                        tiles=[(2660, 1265)], log=lambda *a: None)
        h3, ok3 = udmurtia.UdmurtiaDem(out3).tile(12, 2660, 1265)
        self.assertFalse(ok3[0, 0])
        self.assertTrue(np.isnan(h3[0, 0]))
        self.assertTrue(ok3[1, 1])
        samplers2 = {k: ConstSampler(100.0, ok=False, label=k) for k in self.sources}
        out2 = os.path.join(self.root, "pack_empty")
        with self.assertRaises(RuntimeError):
            pipe.build_pack(out2, self.bbox, samplers2, self.sources, self.weights,
                            tiles=[(2660, 1265)], log=lambda *a: None)


class LocalMLTest(unittest.TestCase):
    def test_control_points_readers(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "pts.csv")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write("lat,lon,elevation\n56.5,53.8,100\n56.6,53.9,110\nbad,x,1\n56.7,54.0,\n")
            lat, lon, z = pipe.read_control_points(p)
            np.testing.assert_allclose(lat, [56.5, 56.6])
            np.testing.assert_allclose(lon, [53.8, 53.9])
            np.testing.assert_allclose(z, [100.0, 110.0])
            pj = os.path.join(d, "pts.json")
            with open(pj, "w", encoding="utf-8") as fh:
                json.dump([{"lat": 56.5, "lon": 53.8, "z": 100},
                           {"latitude": 56.6, "longitude": 53.9, "height": 110}], fh)
            lat2, lon2, z2 = pipe.read_control_points(pj)
            np.testing.assert_allclose(lat2, [56.5, 56.6])
            pg = os.path.join(d, "pts.geojson")
            with open(pg, "w", encoding="utf-8") as fh:
                json.dump({"type": "FeatureCollection", "features": [
                    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [53.8, 56.5]},
                     "properties": {"elevation": 100}}]}, fh)
            la3, lo3, z3 = pipe.read_control_points(pg)
            np.testing.assert_allclose(la3, [56.5])
            np.testing.assert_allclose(lo3, [53.8])
            np.testing.assert_allclose(z3, [100.0])
            with self.assertRaises(FileNotFoundError):
                pipe.read_control_points(os.path.join(d, "missing.csv"))

    def test_fit_and_local_fuse(self):
        rng = np.random.default_rng(11)
        n = 240
        lat = 56.5 + rng.uniform(-0.08, 0.08, n)
        lon = 53.8 + rng.uniform(-0.08, 0.08, n)
        ztrue = 100.0 + 10.0 * (lat - 56.5) + 5.0 * (lon - 53.8)

        def f_src(err):
            return lambda la, lo: (100.0 + 10.0 * (la - 56.5) + 5.0 * (lo - 53.8) + err(la, lo))

        samplers = {
            "fabdem": FuncSampler(f_src(lambda la, lo: 0.5 * (la - 56.5) * 10.0)),
            "gedtm30": FuncSampler(f_src(lambda la, lo: -0.5 + 4.0 * (lo - 53.8))),
            "nasadem": FuncSampler(f_src(lambda la, lo: -2.0 + 3.0 * (la - 56.5))),
        }
        sources = ["fabdem", "gedtm30", "nasadem"]
        X = np.zeros((n, len(pred.PREDICTOR_NAMES)), np.float32)
        X[:, 0] = (lat - 56.5) * 10.0
        X[:, 1] = (lon - 53.8) * 10.0
        models = pipe.fit_local_models(sources, samplers, lat, lon, ztrue, X, method="rf",
                                       signed_sources=("nasadem",), n_estimators=12,
                                       model_kwargs={"max_depth": 4}, log=lambda *a: None)
        self.assertEqual(set(models.models_abs), set(sources))
        self.assertIn("nasadem", models.models_signed)
        for k in sources:
            self.assertGreater(models.k_norm[k], 0.0)
            self.assertEqual(models.diagnostics[k]["n"], n)
        errs = models.predict_abs(X)
        for k in sources:
            self.assertEqual(errs[k].shape, (n,))
            self.assertTrue((errs[k] > 0).all())
        signed = models.predict_signed("nasadem", X)
        self.assertLess(float(signed.mean()), -0.5, "the -2 m bias is learned with its sign")
        # local fusion on a real z12 tile using synthetic predictor rasters
        lat_axis, lon_axis, meta = pred.grid_axes((53.78, 56.46, 53.88, 56.52), 4.0)
        pr = {k: np.zeros((meta["rows"], meta["cols"]), np.float32) for k in pred.PREDICTOR_NAMES}
        lc = ConstSampler(50.0, label="lc")
        can = ConstSampler(12.0, label="canopy")
        h, ok = pipe.fuse_tile_local(2660, 1265, samplers, sources, models, pr, meta, lc, can)
        self.assertEqual(h.shape, (512, 512))
        self.assertTrue(ok.all())
        la, lo = udmurtia.tile_axes(12, 2660, 1265, 512)
        truth = 100.0 + 10.0 * (la - 56.5) + 5.0 * (lo - 53.8)
        self.assertLess(float(np.mean(np.abs(h - truth))), 2.5)
        h2, ok2 = pipe.fuse_tile_local(2660, 1265, samplers, sources, models, pr, meta, lc, can,
                                       signed_correction=True)
        self.assertTrue(ok2.all())
        self.assertGreater(float(np.max(np.abs(h2 - h))), 1e-3, "signed correction changes the tile")
        # predictor_features_at shape and landcover/canopy columns
        Xt = pipe.predictor_features_at(pr, meta, la[::64, ::64], lo[::64, ::64], lc, can)
        self.assertEqual(Xt.shape[1], len(pred.PREDICTOR_NAMES))
        self.assertTrue(np.isfinite(Xt).all())


if __name__ == "__main__":
    unittest.main()
