"""pointobjects: the vector provider's trees and street furniture as the game's generic prop rows,
and its one-off sights as ordinary custom models (.cdae).

The provider's own vocabulary (2GIS sublayers, models) is mapped here; the mod only sees
ordinary CATALOG groups (`deciduous`, `conifer`, `bench`, ...) for rows and the tile's usual
`b3dmr` custom-model entries for sights, so its placement code stays provider-agnostic.
"""
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geodesy  # noqa: E402
import pointobjects  # noqa: E402
import roads  # noqa: E402

LAT, LON = 56.477021, 53.817180        # Sarapul (the research area)
FLAT_M = 100.0


def feature(sublayer, lon, lat, model="", rot=0.0, scale=None, url=None):
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": {"kind": "prop", "sublayer": sublayer, "model": model, "rot": rot,
                       "scale": scale, "url": url},
    }


def triangle_glb():
    """A minimal valid plain GLB (one triangle, no textures) for the bake tests."""
    pos = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 2]], np.float32)
    idx = np.array([0, 1, 2], np.uint32)
    bin_chunk = pos.tobytes() + idx.tobytes()
    js = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [-1, -1, 0], "max": [1, 1, 2]},
            {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12, "target": 34963},
        ],
        "buffers": [{"byteLength": len(bin_chunk)}],
    }
    jb = json.dumps(js, separators=(",", ":")).encode()
    jb += b" " * ((4 - len(jb) % 4) % 4)
    bb = bin_chunk + b"\0" * ((4 - len(bin_chunk) % 4) % 4)
    total = 12 + 8 + len(jb) + 8 + len(bb)
    return (struct.pack("<4sII", b"glTF", 2, total)
            + struct.pack("<I4s", len(jb), b"JSON") + jb
            + struct.pack("<I4s", len(bb), b"BIN\0") + bb)


class PointObjectsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old = os.environ.get(pointobjects.ENV)
        self.old_models = os.environ.get(pointobjects.MODELS_ENV)
        pointobjects._cache.update(path=None, mtime=None, data=None)
        pointobjects._xy.update(d=None, lat0=None, lon0=None, x=None, y=None)
        pointobjects._sxy.update(d=None, lat0=None, lon0=None, x=None, y=None)
        pointobjects._baked.clear()
        pointobjects._model_fail.clear()

    def tearDown(self):
        for key, old in ((pointobjects.ENV, self.old), (pointobjects.MODELS_ENV, self.old_models)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        pointobjects._cache.update(path=None, mtime=None, data=None)
        pointobjects._xy.update(d=None, lat0=None, lon0=None, x=None, y=None)
        pointobjects._sxy.update(d=None, lat0=None, lon0=None, x=None, y=None)
        pointobjects._baked.clear()
        pointobjects._model_fail.clear()

    def load(self, features, meta=None):
        p = os.path.join(self.tmp.name, "objects.geojson")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "_meta": meta or {}, "features": features}, f)
        os.environ[pointobjects.ENV] = p
        os.environ.pop(pointobjects.MODELS_ENV, None)
        pointobjects._cache.update(path=None, mtime=None, data=None)
        return p

    def model(self, name):
        """Put a triangle .glb in the dataset's own models folder (<dataset>-models)."""
        folder = os.path.splitext(os.environ[pointobjects.ENV])[0] + pointobjects.MODELS_SUFFIX
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, name + ".glb"), "wb") as f:
            f.write(triangle_glb())
        return folder

    def session(self):
        """A user folder with a session dir, as earthd gives the tile builders."""
        user = os.path.join(self.tmp.name, "user")
        out = os.path.join(user, "temp", "beamngEarth", "sid")
        os.makedirs(out, exist_ok=True)
        return user, out, "/temp/beamngEarth/sid"

    def test_mapping_uses_generic_game_groups(self):
        self.assertEqual(pointobjects._group_for("Model_tree_pine_point", ""), ("conifer", 12.0))
        self.assertEqual(pointobjects._group_for("Model_tree_birch_point", ""), ("deciduous", 11.0))
        self.assertEqual(pointobjects._group_for("Model_tree_shrubs_point", ""), ("shrub", 1.5))
        self.assertEqual(pointobjects._group_for("Model_tree_palms_point", ""), ("palm", 8.0))
        self.assertEqual(pointobjects._group_for("Bench_sans_back_Point3D", ""), ("bench", 0.9))
        self.assertEqual(pointobjects._group_for("Lamppost_Point3D", ""), ("streetlight", 9.0))
        # a monument the game has no stock counterpart for: no invented tree/bench
        self.assertIsNone(pointobjects._group_for("Low_zoom_sight", "fountain2_a"))
        self.assertIsNone(pointobjects._group_for("Unknown_sublayer", ""))

    def test_provider_model_wins_over_the_stock_group(self):
        """When the dataset ships the object's own GLB, it is baked as a custom model, not
        mapped to a stock game group (which the page can only draw as a marker without the game)."""
        frame = geodesy.EnuFrame(LAT, LON)
        la, lo = LAT + 0.00002, LON + 0.00002
        self.load([feature("Model_tree_pine_point", lo, la, model="summer_pine")])
        self.model("summer_pine")
        d = pointobjects.data()
        self.assertEqual(d["sight_model"], ["summer_pine"])
        self.assertEqual(len(d["sight_lon"]), 1)
        self.assertEqual(len(d["lon"]), 0, "no stock conifer row beside the baked model")

        def elev(a, b):
            return np.full(np.shape(a), FLAT_M)

        self.assertEqual(pointobjects.tile_rows(frame, 0, 0, elev), [])

    def test_rows_land_in_the_tile_and_at_the_ground(self):
        frame = geodesy.EnuFrame(LAT, LON)
        # slightly north-east of the anchor: inside tile (0, 0) of the anchor frame
        la, lo = LAT + 0.00002, LON + 0.00002
        self.load([feature("Model_tree_pine_point", lo, la, rot=1.0)])

        def elev(a, b):
            return np.full(np.shape(a), FLAT_M)

        rows = pointobjects.tile_rows(frame, 0, 0, elev)
        self.assertEqual(len(rows), 1)
        group, x, y, z, yaw, scale, height, rank = rows[0]
        self.assertEqual(group, "conifer")
        self.assertEqual(scale, 1.0)
        self.assertEqual(height, 12.0)
        self.assertAlmostEqual(z, FLAT_M, delta=0.5)
        self.assertTrue(np.isfinite(x) and np.isfinite(y))
        # another tile has no rows
        self.assertEqual(pointobjects.tile_rows(frame, 40, 40, elev), [])

    def test_trees_get_a_stable_yaw_furniture_keeps_the_mapped_rotation(self):
        frame = geodesy.EnuFrame(LAT, LON)
        la, lo = LAT + 0.00002, LON + 0.00002
        self.load([feature("Model_tree_pine_point", lo, la, rot=0.0),
                   feature("Bench_sans_back_Point3D", lo + 0.0001, la, rot=1.5)])

        def elev(a, b):
            return np.full(np.shape(a), FLAT_M)

        rows = pointobjects.tile_rows(frame, 0, 0, elev)
        by_group = {r[0]: r for r in rows}
        self.assertGreaterEqual(by_group["conifer"][4], 0.0)
        self.assertLess(by_group["conifer"][4], 360.0)
        self.assertAlmostEqual(by_group["bench"][4], 1.5 * 180.0 / np.pi, delta=0.2)

    def test_unmatched_objects_are_not_rows_but_are_kept_as_sights(self):
        frame = geodesy.EnuFrame(LAT, LON)
        la, lo = LAT + 0.00002, LON + 0.00002
        self.load([feature("Low_zoom_sight", lo, la, model="fountain2_a", rot=np.pi / 2, scale=1.5),
                   feature("Model_tree_deciduous_point", lo + 0.0001, la)])
        self.model("fountain2_a")     # (without its GLB a sight is not a bake candidate)

        def elev(a, b):
            return np.full(np.shape(a), FLAT_M)

        rows = pointobjects.tile_rows(frame, 0, 0, elev)
        self.assertEqual([r[0] for r in rows], ["deciduous"])
        d = pointobjects.data()
        self.assertEqual(d["sight_model"], ["fountain2_a"])
        self.assertAlmostEqual(float(d["sight_yaw"][0]), 90.0, delta=0.1)
        self.assertAlmostEqual(float(d["sight_scale"][0]), 1.5, delta=1e-6)
        self.assertEqual(pointobjects.tile_rows(frame, 40, 40, elev), [])

    def test_sight_bakes_a_custom_model_entry(self):
        frame = geodesy.EnuFrame(LAT, LON)
        la, lo = LAT + 0.00002, LON + 0.00002
        self.load([feature("Low_zoom_sight", lo, la, model="fountain2_a", rot=1.0)])
        self.model("fountain2_a")
        user, out, vfs = self.session()

        def elev(a, b):
            return np.full(np.shape(a), FLAT_M)

        entries = pointobjects.tile_entries(frame, 0, 0, elev, out, vfs)
        self.assertEqual(len(entries), 1)
        e = entries[0]
        cache_vfs = "/temp/beamngEarth/threedmr_cache"
        self.assertTrue(e["shape"].startswith(cache_vfs + "/threedmr_pobj_fountain2_a_"))
        self.assertTrue(e["shape"].endswith(".cdae"))
        self.assertAlmostEqual(e["pos"][2], FLAT_M, delta=0.5)
        shapes_dir = os.path.join(user, "temp", "beamngEarth", "threedmr_cache")
        self.assertTrue(os.path.exists(os.path.join(shapes_dir, os.path.basename(e["shape"]))))
        # the texture-less material is registered for the viewer too (and the model is cached in-process)
        mats = os.path.join(shapes_dir, "three_dmr.materials.json")
        self.assertTrue(os.path.exists(mats))
        self.assertEqual(pointobjects.tile_entries(frame, 0, 0, elev, out, vfs), entries)
        # a later session (a new in-process memo) reuses the shape instead of baking it again
        pointobjects._baked.clear()
        with mock.patch("threedmr.write_model", side_effect=AssertionError("re-baked")):
            self.assertEqual(pointobjects.tile_entries(frame, 0, 0, elev, out, vfs), entries)

    def test_sight_without_its_model_file_is_skipped(self):
        frame = geodesy.EnuFrame(LAT, LON)
        la, lo = LAT + 0.00002, LON + 0.00002
        self.load([feature("Low_zoom_sight", lo, la, model="fountain2_a")])
        user, out, vfs = self.session()

        def elev(a, b):
            return np.full(np.shape(a), FLAT_M)

        self.assertEqual(pointobjects.tile_entries(frame, 0, 0, elev, out, vfs), [])

    def test_sight_outside_the_tile_has_no_entry(self):
        frame = geodesy.EnuFrame(LAT, LON)
        la, lo = LAT + 0.00002, LON + 0.00002
        self.load([feature("Low_zoom_sight", lo, la, model="fountain2_a")])
        self.model("fountain2_a")
        user, out, vfs = self.session()

        def elev(a, b):
            return np.full(np.shape(a), FLAT_M)

        self.assertEqual(pointobjects.tile_entries(frame, 40, 40, elev, out, vfs), [])

    def test_no_dataset_is_off(self):
        os.environ[pointobjects.ENV] = os.path.join(self.tmp.name, "missing.geojson")
        pointobjects._cache.update(path=None, mtime=None, data=None)
        self.assertIsNone(pointobjects.data())
        frame = geodesy.EnuFrame(LAT, LON)
        self.assertEqual(pointobjects.tile_rows(frame, 0, 0, lambda a, b: np.zeros(np.shape(a))), [])
        self.assertEqual(pointobjects.tile_entries(frame, 0, 0, lambda a, b: np.zeros(np.shape(a)),
                                                  self.tmp.name, "/x"), [])


class _FakeResp:
    def __init__(self, body):
        self.body = body


class _FakeFetcher:
    """Map server stand-in: records GETs and answers with a plain GLB (or raises when asked to fail)."""

    def __init__(self, body=None, fail=False):
        self.body, self.fail = body, fail
        self.calls = []

    def get(self, url, kind="demand"):
        self.calls.append((url, kind))
        if self.fail:
            raise RuntimeError("map server down")
        return _FakeResp(self.body)


class _FakeYX:
    def __init__(self, points, raw_dir, fetcher):
        self._points, self.raw_dir, self.fetcher = points, raw_dir, fetcher

    def points(self, key, kind="demand"):
        return list(self._points)

    def model_url(self, model, plain=True):
        return f"http://map.local/api/glb/{model}.glb" + ("?plain=1" if plain else "")


class _FakeMD:
    def __init__(self, points, raw_dir, fetcher):
        self.raw_dir = raw_dir
        self.yandexosm = _FakeYX(points, raw_dir, fetcher)


def pt(sublayer, lon, lat, model="", rot=0.0, scale=None):
    """A streamed point record as yandexosm.Reader.points() returns it."""
    return {"lon": lon, "lat": lat, "sublayer": sublayer, "model": model,
            "rot": rot, "scale": scale, "spin": 0}


class PointObjectsStreamTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old = os.environ.get(pointobjects.ENV)
        self.old_models = os.environ.get(pointobjects.MODELS_ENV)
        pointobjects._xy.update(d=None, lat0=None, lon0=None, x=None, y=None)
        pointobjects._sxy.update(d=None, lat0=None, lon0=None, x=None, y=None)
        pointobjects._baked.clear()
        pointobjects._model_fail.clear()
        # (no legacy dataset in reach: the streaming path must not fall back to the repo's file)
        os.environ[pointobjects.ENV] = os.path.join(self.tmp.name, "missing.geojson")
        pointobjects._cache.update(path=None, mtime=None, data=None)

    def tearDown(self):
        for key, old in ((pointobjects.ENV, self.old), (pointobjects.MODELS_ENV, self.old_models)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        pointobjects._xy.update(d=None, lat0=None, lon0=None, x=None, y=None)
        pointobjects._sxy.update(d=None, lat0=None, lon0=None, x=None, y=None)
        pointobjects._baked.clear()
        pointobjects._model_fail.clear()

    def session(self):
        user = os.path.join(self.tmp.name, "user")
        out = os.path.join(user, "temp", "beamngEarth", "sid")
        os.makedirs(out, exist_ok=True)
        return user, out, "/temp/beamngEarth/sid"

    def test_stream_rows_fall_back_to_stock_groups_without_models(self):
        frame = geodesy.EnuFrame(LAT, LON)
        la, lo = LAT + 0.00002, LON + 0.00002
        points = [pt("Model_tree_pine_point", lo, la, model="summer_pine", rot=0.0),
                  pt("Bench_sans_back_Point3D", lo + 0.0001, la, rot=1.5)]
        md = _FakeMD(points, self.tmp.name, _FakeFetcher(fail=True))

        def elev(a, b):
            return np.full(np.shape(a), FLAT_M)

        rows = pointobjects.tile_rows(frame, 0, 0, elev, md=md)
        by_group = {r[0]: r for r in rows}
        self.assertEqual(sorted(by_group), ["bench", "conifer"])
        self.assertEqual(by_group["conifer"][6], 12.0)
        self.assertAlmostEqual(by_group["bench"][4], 1.5 * 180.0 / np.pi, delta=0.2)
        self.assertEqual(pointobjects.tile_rows(frame, 40, 40, elev, md=md), [])
        self.assertEqual(pointobjects.key(md)[:3], ("pointobjects-stream", pointobjects.VERSION, "yandex-9"))

    def test_stream_sight_fetches_plain_glb_once_and_caches_it(self):
        frame = geodesy.EnuFrame(LAT, LON)
        la, lo = LAT + 0.00002, LON + 0.00002
        fetcher = _FakeFetcher(body=triangle_glb())
        points = [pt("Low_zoom_sight", lo, la, model="fountain2_a", rot=np.pi / 2, scale=1.5)]
        md = _FakeMD(points, self.tmp.name, fetcher)

        def elev(a, b):
            return np.full(np.shape(a), FLAT_M)

        d = pointobjects.stream_data(md, frame, 0, 0)
        self.assertEqual(d["sight_model"], ["fountain2_a"])
        self.assertAlmostEqual(float(d["sight_yaw"][0]), 90.0, delta=0.1)
        self.assertAlmostEqual(float(d["sight_scale"][0]), 1.5, delta=1e-6)
        self.assertEqual(len(d["lon"]), 0, "a baked-model sight adds no stock row")
        self.assertEqual(len(fetcher.calls), 1)
        self.assertTrue(fetcher.calls[0][0].endswith("/api/glb/fountain2_a.glb?plain=1"))
        mp = pointobjects._stream_model_path(md, "fountain2_a")
        self.assertTrue(os.path.isfile(mp))
        # a second tile (or a rotated frame) reuses the cached file: no new request
        pointobjects.stream_data(md, frame, 0, 0)
        self.assertEqual(len(fetcher.calls), 1)
        key1 = pointobjects.key(md)
        self.assertIn(("fountain2_a.glb", os.path.getsize(mp), int(os.stat(mp).st_mtime)),
                      key1[3])
        # the sight bakes from the streamed model into a custom-model entry
        user, out, vfs = self.session()
        entries = pointobjects.tile_entries(frame, 0, 0, elev, out, vfs, md=md)
        self.assertEqual(len(entries), 1)
        self.assertIn("threedmr_pobj_fountain2_a_", entries[0]["shape"])
        self.assertAlmostEqual(entries[0]["pos"][2], FLAT_M, delta=0.5)

    def test_stream_bad_model_response_is_skipped_not_fatal(self):
        frame = geodesy.EnuFrame(LAT, LON)
        la, lo = LAT + 0.00002, LON + 0.00002
        fetcher = _FakeFetcher(body=b"not a glb at all")
        points = [pt("Low_zoom_sight", lo, la, model="fountain2_a"),
                  pt("Model_tree_pine_point", lo + 0.0001, la, model="summer_pine")]
        md = _FakeMD(points, self.tmp.name, fetcher)
        d = pointobjects.stream_data(md, frame, 0, 0)
        self.assertEqual(d["sight_model"], [])
        self.assertEqual(d["groups"], ["conifer"])
        self.assertFalse(os.path.exists(pointobjects._stream_model_path(md, "fountain2_a")))
        # the failed model is in the cooldown: the next call does not hammer the server
        n = len(fetcher.calls)
        pointobjects.stream_data(md, frame, 0, 0)
        self.assertEqual(len(fetcher.calls), n)


if __name__ == "__main__":
    unittest.main()