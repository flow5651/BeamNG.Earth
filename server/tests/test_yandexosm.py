"""The map vector layers from the project's own Yandex map-data server (yandexosm.py): parsing its OSM tiles into the
Features the roads, buildings, water and land use layers read, the class/subclass/oneway/width/level and
class/subtype/height mapping, the stable ids across tiles, the per-cell disk cache and the source switch
(mapdata._source). No network: a synthetic OSM XML body behind a fake fetcher.

    python3 -m unittest server.tests.test_yandexosm
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import mapcells  # noqa: E402
import mapdata  # noqa: E402
import mapgeom as mg  # noqa: E402
import maprasters  # noqa: E402
import netfetch  # noqa: E402
import yandexosm as yr  # noqa: E402


def _way(wid, tags, refs):
    tag = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
    nd = "".join(f'<nd ref="{r}"/>' for r in refs)
    return f'<way id="{wid}">{nd}{tag}</way>'


def _xml(ways, nodes, tagged=()):
    nd = "".join(f'<node id="{i}" lat="{lat}" lon="{lon}"/>' for i, (lon, lat) in nodes.items())
    for nid, lon, lat, tags in tagged:
        tg = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
        nd += f'\n<node id="{nid}" lat="{lat}" lon="{lon}">{tg}</node>'
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6" generator="test">\n'
            + nd + "\n" + "".join(ways) + "\n</osm>\n")


# id order is by feature id string ("yandex:-1" < "yandex:-2" < ...): -1 secondary link, -2 service aisle,
# -3 primary bridge, -4 footway sidewalk, -5 steps
NODES = {1: (53.00, 56.00), 2: (53.01, 56.00), 3: (53.02, 56.00), 4: (53.03, 56.00), 5: (53.04, 56.00),
         6: (53.05, 56.00), 7: (53.06, 56.00)}
# a square for the polygon layers (lon, lat), closed by repeating the first vertex
AREA_NODES = {10: (53.00, 56.00), 11: (53.01, 56.00), 12: (53.01, 56.01), 13: (53.00, 56.01)}
ALL_NODES = {**NODES, **AREA_NODES}
BODY = _xml([
    _way(-1, {"highway": "secondary_link"}, [1, 2]),
    _way(-2, {"highway": "service", "service": "parking_aisle"}, [2, 3]),
    _way(-3, {"highway": "primary", "oneway": "yes", "width": "7", "layer": "1", "bridge": "yes", "name": "Мира"},
         [3, 4]),
    _way(-4, {"highway": "footway", "footway": "sidewalk"}, [4, 5]),
    _way(-5, {"highway": "steps"}, [5, 6]),
    _way(-6, {"highway": "proposed"}, [6, 7]),      # not a road: left out
    # a road with a surface tag stays a road (not the land use layer)
    _way(-7, {"highway": "residential", "surface": "asphalt"}, [1, 2]),
    # the polygon layers
    _way(-10, {"building": "yes", "height": "9"}, [10, 11, 12, 13, 10]),
    _way(-20, {"natural": "water", "water": "river"}, [10, 11, 12, 13, 10]),
    _way(-30, {"leisure": "park", "area_type": "flowerbed"}, [10, 11, 12, 13, 10]),
    _way(-31, {"place": "square", "surface": "paving_stones"}, [10, 11, 12, 13, 10]),
    _way(-32, {"amenity": "parking"}, [10, 11, 12, 13, 10]),
    _way(-40, {"barrier": "fence"}, [10, 11]),      # not this source's: left out
], ALL_NODES, tagged=[
    (100, 53.005, 56.005, {"source": "2gis", "source:layer": "Model_tree_shrubs_point",
                           "3d_model": "summer_bush", "3d_rot": "1.5", "3d_scale": "0.28",
                           "3d_spin": "yes"}),
]).encode("utf-8")

KEY = mapcells.CellKey(14, 9000, 5000)
AREA_KEY = mapcells.cell_of(56.0, 53.0)


class FakeFetcher:
    def __init__(self, body):
        self.body, self.calls = body, []

    def get(self, url, kind="demand"):
        self.calls.append((url, kind))
        return netfetch.Response(200, self.body)


class ParseTest(unittest.TestCase):
    def setUp(self):
        nodes, ways = yr.parse(BODY)
        self.feats = yr.features(KEY, nodes, ways)

    def test_classes_and_order(self):
        self.assertEqual(list(self.feats.attrs["class"]),
                         ["secondary", "service", "primary", "footway", "steps", "residential"])
        self.assertEqual(len(self.feats), 6)                    # the proposed way and the areas are left out
        ids = [str(v) for v in self.feats.ids]
        self.assertEqual(ids, sorted(ids))                      # mapgeom.index bisects them

    def test_link_and_subclasses(self):
        sub = self.feats.rules["subclass"]
        got = {int(sub.feature[j]): str(sub.value[j]) for j in range(len(sub.feature))}
        self.assertEqual(got, {0: "link", 1: "parking_aisle", 3: "sidewalk"})

    def test_rules_of_the_primary(self):
        # rows are in feature order: -3 is the third
        fl = self.feats.rules["flags"]
        self.assertEqual([str(fl.value[j]) for j in range(len(fl.feature))], ["is_bridge"])
        self.assertEqual(int(fl.feature[0]), 2)
        self.assertEqual(float(self.feats.rules["level"].value[0]), 1.0)
        self.assertEqual(float(self.feats.rules["oneway"].value[0]), 1.0)
        self.assertEqual(float(self.feats.rules["width"].value[0]), 7.0)

    def test_osm_tags_and_attrs(self):
        self.assertEqual(str(self.feats.attrs["osm_highway"][2]), "primary")
        self.assertEqual(str(self.feats.attrs["osm_oneway"][2]), "yes")
        self.assertEqual(str(self.feats.attrs["osm_sidewalk"][3]), "")
        self.assertEqual(str(self.feats.attrs["name"][2]), "Мира")
        self.assertEqual(str(self.feats.attrs["subtype"][0]), "road")
        self.assertEqual(str(self.feats.attrs["src_dataset"][0]), "2gis")
        # cx/cy are the way's bbox centre (lon, lat): the primary runs 53.02 -> 53.03
        self.assertAlmostEqual(float(self.feats.attrs["cx"][2]), 53.025, places=5)
        self.assertAlmostEqual(float(self.feats.attrs["cy"][2]), 56.00, places=5)

    def test_geometry_layout_round_trips(self):
        self.assertEqual(self.feats.kind[0], mg.LINE)
        self.assertEqual(self.feats.n_coords, 12)               # 6 two-point ways
        back = mg.Features.from_arrays("roads", self.feats.to_arrays(""), "")
        self.assertEqual(list(back.ids), list(self.feats.ids))
        self.assertEqual(back.parts(0)[0][0].tolist(), [[53.00, 56.00], [53.01, 56.00]])

    def test_stable_ids_repeat(self):
        nodes, ways = yr.parse(BODY)
        again = yr.features(KEY, nodes, ways)
        self.assertEqual(list(again.ids), list(self.feats.ids))

    def test_road_class_edges(self):
        self.assertEqual(yr.road_class({"highway": "primary"}), ("primary", None))
        self.assertEqual(yr.road_class({"highway": "primary_link"}), ("primary", "link"))
        self.assertEqual(yr.road_class({"highway": "residential", "service": "driveway"}), ("residential", None))
        self.assertEqual(yr.road_class({"highway": "proposed"}), (None, None))
        self.assertEqual(yr.road_class({}), (None, None))


class AreaTest(unittest.TestCase):
    def setUp(self):
        self.nodes, self.ways = yr.parse(BODY)

    def test_buildings(self):
        f = yr.building_features(AREA_KEY, self.nodes, self.ways)
        self.assertEqual(len(f), 1)
        self.assertEqual(int(f.kind[0]), mg.POLYGON)
        self.assertEqual(str(f.attrs["class"][0]), "building")
        self.assertEqual(str(f.attrs["subtype"][0]), "building")
        self.assertAlmostEqual(float(f.attrs["height"][0]), 9.0, places=5)
        self.assertEqual(str(f.attrs["src_dataset"][0]), "2gis")
        self.assertEqual(str(f.attrs["src_record"][0]), "-10")
        # the ring is closed: its first and last vertices are the same
        ring = f.parts(0)[0][0]
        self.assertEqual(ring[0].tolist(), ring[-1].tolist())

    def test_water(self):
        f = yr.water_features(AREA_KEY, self.nodes, self.ways)
        self.assertEqual(len(f), 1)
        self.assertEqual(int(f.kind[0]), mg.POLYGON)
        self.assertEqual(str(f.attrs["class"][0]), "river")
        self.assertEqual(str(f.attrs["subtype"][0]), "water")
        self.assertFalse(bool(f.attrs["is_salt"][0]))

    def test_land_use_classes(self):
        f = yr.land_features(AREA_KEY, self.nodes, self.ways)
        self.assertEqual(len(f), 3)
        got = [(str(f.attrs["class"][i]), str(f.attrs["subtype"][i])) for i in range(len(f))]
        self.assertEqual(got, [("park", "land_use"), ("pedestrian", "pedestrian"), ("parking", "parking")])
        self.assertEqual(str(f.attrs["area_type"][0]), "flowerbed")
        self.assertEqual(str(f.attrs["area_type"][1]), "")

    def test_tagged_nodes_are_point_objects(self):
        self.assertEqual(len(yr._parse_all(BODY)[2]), 1)
        with tempfile.TemporaryDirectory() as d:
            fetcher = FakeFetcher(BODY)
            r = yr.Reader(d, fetcher, "http://127.0.0.1:8787/api/default")
            pts = r.points(AREA_KEY)
            self.assertEqual(len(pts), 1)
            p = pts[0]
            self.assertEqual((p["model"], p["sublayer"], p["spin"]), ("summer_bush", "Model_tree_shrubs_point", True))
            self.assertAlmostEqual(p["lon"], 53.005)
            self.assertAlmostEqual(p["lat"], 56.005)
            self.assertAlmostEqual(p["rot"], 1.5)
            self.assertAlmostEqual(p["scale"], 0.28)
            self.assertEqual(len(r.points(AREA_KEY)), 1)        # cached, not duplicated across server tiles
            # points are read one zoom finer than the cell (2GIS z15 has the street props; z14 only the sights)
            ptiles = yr.point_tiles(AREA_KEY)
            self.assertTrue(ptiles and all(t[0] == AREA_KEY.z + yr.POINT_ZOOM for t in ptiles))
            self.assertTrue(fetcher.calls and all(f"/tile/{AREA_KEY.z + yr.POINT_ZOOM}/" in u
                                                  for u, _ in fetcher.calls))
            self.assertEqual(r.model_url("summer_bush"),
                             "http://127.0.0.1:8787/api/glb/summer_bush.glb?plain=1")

    def test_fences_are_not_this_source(self):
        self.assertEqual(yr._layer_of({"barrier": "fence"}), None)
        self.assertEqual(yr._layer_of({"highway": "residential", "surface": "asphalt"}), "roads")
        self.assertEqual(yr._layer_of({"natural": "water"}), "water")
        self.assertEqual(yr._layer_of({"leisure": "park"}), "land_use")


class GridTest(unittest.TestCase):
    """Our cells are spherical Web Mercator (mapcells); the server's tiles are the Yandex ellipsoidal ones
    (src/core/mercator.mjs). A cell must be asked as the server's rows over its own ground, not as <cell.y>."""

    def test_a_cell_maps_to_an_ellipsoidal_row(self):
        # Sarapul, the game's anchor: cell z14 10641/5062 (spherical) is the server's rows 5076/5077 (ellipsoidal),
        # ~15 rows north of 5062 — asking 5062 would fetch a place far to the south
        key = mapcells.CellKey(14, 10641, 5062)
        tiles = yr.server_tiles(key)
        self.assertEqual(tiles, [(14, 10641, 5076), (14, 10641, 5077)])
        self.assertNotIn(key.y, [t[2] for t in tiles])
        _, lat0, _, lat1 = key.bounds()
        self.assertEqual(int(yr._ell_y(lat1, 14)), 5076)
        self.assertEqual(int(yr._ell_y(lat0, 14)), 5077)

    def test_rows_match_the_server_mercator(self):
        # the server's forward function, reproduced: row 5123 at z14 is lat 55.9058..55.9182 (not 55.727..55.739)
        self.assertAlmostEqual(yr._ell_y(55.91818, 14), 5123.0, delta=0.02)
        self.assertAlmostEqual(yr._ell_y(55.90584, 14), 5124.0, delta=0.02)

    def test_band_can_straddle_two_rows(self):
        # a cell whose band crosses a server row boundary asks both rows, and never more than two
        for y in (0, 5000, 5062, 9000):
            for x in (0, 10641):
                tiles = yr.server_tiles(mapcells.CellKey(14, x, y))
                self.assertIn(len(tiles), (1, 2))
                self.assertTrue(all(t[0] == 14 and t[1] == x for t in tiles))


class ReaderTest(unittest.TestCase):
    def test_query_caches_the_tile_on_disk(self):
        with tempfile.TemporaryDirectory() as d:
            f = FakeFetcher(BODY)
            r = yr.Reader(d, f, "http://127.0.0.1:8787/api/default")
            feats = r.query(KEY)
            self.assertEqual(len(feats), 6)
            tiles = yr.server_tiles(KEY)
            self.assertEqual(f.calls, [(f"http://127.0.0.1:8787/api/default/tile/{t[0]}/{t[1]}/{t[2]}.osm",
                                        "demand") for t in tiles])
            r.query(KEY)                                        # second call: from disk, no request
            self.assertEqual(len(f.calls), len(tiles))
            self.assertTrue(all(os.path.exists(r.path(t)) for t in tiles))

    def test_one_tile_serves_every_layer(self):
        with tempfile.TemporaryDirectory() as d:
            f = FakeFetcher(BODY)
            r = yr.Reader(d, f, "http://127.0.0.1:8787/api/default")
            self.assertEqual(len(r.query(AREA_KEY, "buildings")), 1)
            self.assertEqual(len(r.query(AREA_KEY, "water")), 1)
            self.assertEqual(len(r.query(AREA_KEY, "land_use")), 3)
            # buildings read the finer z15 tiles (point_tiles); the other layers share the cell's z14 tiles
            self.assertEqual(len(f.calls), len(yr.server_tiles(AREA_KEY)) + len(yr.point_tiles(AREA_KEY)))
            r.query(AREA_KEY, "buildings")                      # cached, no second request
            r.query(AREA_KEY, "water")
            self.assertEqual(len(f.calls), len(yr.server_tiles(AREA_KEY)) + len(yr.point_tiles(AREA_KEY)))


class SourceSwitchTest(unittest.TestCase):
    def test_source_and_path_follow_the_flag(self):
        old = yr.ON
        try:
            yr.ON = False
            self.assertEqual(mapdata._source("roads", "rel"), ("overture", "rel"))
            self.assertEqual(mapdata._source("water", "rel"), ("overture", "rel"))
            yr.ON = True
            for layer in ("roads", "buildings", "water", "land_use"):
                self.assertEqual(mapdata._source(layer, "rel"), ("yandex", yr.RELEASE))
            self.assertEqual(mapdata._source("infrastructure", "rel"), ("overture", "rel"))
            self.assertEqual(mapdata._source("landcover", "rel"), ("worldcover", maprasters.WORLDCOVER_RELEASE))
        finally:
            yr.ON = old

    def test_a_server_failure_stand_in_has_its_own_folder(self):
        # The Overture + OSM stand-in built while our map-data server is down must not overwrite the server's
        # cell (its roads inside Immersive_* parks are filtered by the server; Overture's are not).
        old = yr.ON
        try:
            yr.ON = True
            md = mapdata.MapData.__new__(mapdata.MapData)
            md.cache_dir = os.path.join(tempfile.gettempdir(), "bnge-test-cache")
            md.release = "rel"
            real = md.path(KEY, "roads")
            stand_in = md.path(KEY, "roads", parquet=True)
            self.assertNotEqual(real, stand_in)
            self.assertIn(os.sep + "yandex" + os.sep, real)
            self.assertIn("yandex-standin", stand_in)
            # Overture infrastructure kept unfiltered while the park polygons are unreachable has its own too
            self.assertNotEqual(md.path(KEY, "infrastructure"), md.path(KEY, "infrastructure", parquet=True))
            self.assertIn("overture-standin", md.path(KEY, "infrastructure", parquet=True))
        finally:
            yr.ON = old


class ImmersiveParkTest(unittest.TestCase):
    def test_immersive_polygons_are_fetched_cached_and_parsed(self):
        tiles = yr.server_tiles(KEY)
        park = {"type": "Feature",
                "properties": {"layer": "Immersive_park_polygon_road", "kind": "ground"},
                "geometry": {"type": "Polygon", "coordinates": [
                    [[56.0, 53.0], [56.02, 53.0], [56.02, 53.02], [56.0, 53.02], [56.0, 53.0]],
                    [[56.005, 53.005], [56.01, 53.005], [56.01, 53.01], [56.005, 53.01], [56.005, 53.005]],
                ]}}
        multi = {"type": "Feature",
                 "properties": {"layer": "Immersive_park_polygon_pedestrian_stone", "kind": "park"},
                 "geometry": {"type": "MultiPolygon", "coordinates": [
                     [[[56.03, 53.0], [56.04, 53.0], [56.04, 53.01], [56.03, 53.01], [56.03, 53.0]]],
                     [[[56.05, 53.0], [56.06, 53.0], [56.06, 53.01], [56.05, 53.01], [56.05, 53.0]]],
                 ]}}
        other = {"type": "Feature", "properties": {"layer": "Parking_area", "kind": "parking"},
                 "geometry": park["geometry"]}

        class Fetcher:
            def __init__(self):
                self.calls = []

            def get(self, url, kind="demand"):
                self.calls.append(url)
                feats = [park, multi, other] if len(self.calls) == 1 else []
                body = json.dumps({"type": "FeatureCollection", "features": feats}).encode("utf-8")
                return netfetch.Response(200, body)

        with tempfile.TemporaryDirectory() as d:
            fetcher = Fetcher()
            r = yr.Reader(d, fetcher, "http://127.0.0.1:8787/api/2gis")
            got = r.immersive_polygons(KEY)
            self.assertEqual(len(got), 3)                      # the Parking_area feature is not a park
            self.assertEqual(fetcher.calls, [r.immersive_url(t) for t in tiles])
            self.assertTrue(all(u.endswith(".immersive.json") for u in fetcher.calls))
            outer = got[0]["outer"]
            self.assertEqual(tuple(outer[0]), (56.0, 53.0))
            self.assertEqual(got[0]["bbox"], [56.0, 53.0, 56.02, 53.02])
            self.assertEqual(len(got[0]["holes"]), 1)
            self.assertEqual(got[0]["holes"][0][0].tolist(), [56.005, 53.005])
            self.assertEqual(got[2]["bbox"], [56.05, 53.0, 56.06, 53.01])
            # the second query is served from memory; every tile was kept on disk
            self.assertEqual(len(r.immersive_polygons(KEY)), 3)
            self.assertEqual(len(fetcher.calls), len(tiles))
            for t in tiles:
                self.assertTrue(os.path.isfile(r.immersive_path(t)))

    def test_immersive_polygons_are_deduplicated_across_tiles(self):
        # a cell spans two server rows and a polygon crossing the edge comes whole in both tiles: keep it once
        tiles = yr.server_tiles(KEY)
        self.assertGreaterEqual(len(tiles), 1)
        park = {"type": "Feature",
                "properties": {"layer": "Immersive_park_polygon_pedestrian_stone", "kind": "park"},
                "geometry": {"type": "Polygon", "coordinates": [
                    [[56.0, 53.0], [56.02, 53.0], [56.02, 53.02], [56.0, 53.02], [56.0, 53.0]]]}}

        class Fetcher:
            def get(self, url, kind="demand"):
                body = json.dumps({"type": "FeatureCollection", "features": [park]}).encode("utf-8")
                return netfetch.Response(200, body)

        with tempfile.TemporaryDirectory() as d:
            r = yr.Reader(d, Fetcher(), "http://127.0.0.1:8787/api/2gis")
            got = r.immersive_polygons(KEY)
            self.assertEqual(len(got), 1)
            self.assertEqual(got[0]["layer"], "Immersive_park_polygon_pedestrian_stone")


class OvertureParkingFilterTest(unittest.TestCase):
    @staticmethod
    def _rect(x0, y0, x1, y1):
        return np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], np.float64)

    def _features(self, ids, classes, rings):
        n = len(ids)
        coord_off = np.zeros(n + 1, np.int64)
        pos = 0
        for i, r in enumerate(rings):
            coord_off[i] = pos
            pos += len(r)
        coord_off[n] = pos
        lonlat = np.concatenate(rings, axis=0)
        nn = np.arange(n + 1, dtype=np.int64)
        cx = np.array([r[:, 0].mean() for r in rings])
        cy = np.array([r[:, 1].mean() for r in rings])
        rules = {"surface": mg.RuleTable(np.array([0, 3], np.int32), np.array(["asphalt", "grass"]),
                                         np.array([0.0, 0.0], np.float32), np.array([1.0, 1.0], np.float32))}
        return mg.Features("infrastructure", np.asarray(ids), np.full(n, mg.POLYGON, np.uint8),
                           nn, nn, coord_off, lonlat, None, None, None,
                           {"class": np.asarray(classes), "cx": cx, "cy": cy}, rules)

    def test_parking_inside_a_2gis_park_is_dropped(self):
        park_outer = self._rect(56.0, 53.0, 56.01, 53.01)
        parks = [{"outer": park_outer, "holes": [], "bbox": [56.0, 53.0, 56.01, 53.01]}]
        rings = [
            self._rect(56.002, 53.002, 56.008, 53.008),       # 0: parking fully inside the park
            self._rect(56.020, 53.002, 56.030, 53.008),       # 1: parking well outside
            self._rect(56.000, 53.002, 56.013, 53.008),       # 2: parking_space mostly inside (9/12 samples)
            self._rect(56.005, 53.002, 56.020, 53.008),       # 3: parking mostly outside (5/12 samples)
            self._rect(56.002, 53.002, 56.008, 53.008),       # 4: a building inside the park stays
            self._rect(56.002, 53.002, 56.008, 53.008),       # 5: parking in a park hole stays
        ]
        feats = self._features(["a", "b", "c", "d", "e", "f"],
                               ["parking", "parking", "parking_space", "parking", "building", "parking"],
                               rings)
        hole = [{"outer": park_outer, "holes": [self._rect(56.001, 53.001, 56.009, 53.009)],
                 "bbox": [56.0, 53.0, 56.01, 53.01]}]
        md = mapdata.MapData.__new__(mapdata.MapData)
        md.yandexosm = type("Y", (), {"immersive_polygons": lambda self, key, kind="demand": parks})()
        out, ok = md._drop_overture_parking_in_parks(KEY, feats, "demand")
        self.assertTrue(ok)
        self.assertEqual(out.ids.tolist(), ["b", "d", "e"])
        self.assertEqual(out.attrs["class"].tolist(), ["parking", "parking", "building"])
        self.assertEqual(out.coord_off[-1], len(out.lonlat))
        # rules follow their features: feature 0 is gone, feature 3 became feature 1
        self.assertEqual(out.rules["surface"].feature.tolist(), [1])
        self.assertEqual(out.rules["surface"].value.tolist(), ["grass"])
        # parking inside a park hole is not in the park
        md.yandexosm = type("Y", (), {"immersive_polygons": lambda self, key, kind="demand": hole})()
        kept, ok = md._drop_overture_parking_in_parks(KEY, feats, "demand")
        self.assertTrue(ok)
        self.assertIn("a", kept.ids.tolist())

    def test_unavailable_parks_keep_the_features(self):
        feats = self._features(["a"], ["parking"],
                               [self._rect(56.002, 53.002, 56.008, 53.008)])
        md = mapdata.MapData.__new__(mapdata.MapData)

        def boom(key, kind="demand"):
            raise RuntimeError("server down")

        md.yandexosm = type("Y", (), {"immersive_polygons": staticmethod(boom)})()
        out, ok = md._drop_overture_parking_in_parks(KEY, feats, "demand")
        self.assertFalse(ok)                                  # temporary stand-in, not the filtered cell cache
        self.assertEqual(out.ids.tolist(), ["a"])


class LandUseParkFilterTest(unittest.TestCase):
    @staticmethod
    def _rect(x0, y0, x1, y1):
        return np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], np.float64)

    def _features(self, ids, classes, rings):
        n = len(ids)
        coord_off = np.zeros(n + 1, np.int64)
        pos = 0
        for i, r in enumerate(rings):
            coord_off[i] = pos
            pos += len(r)
        coord_off[n] = pos
        lonlat = np.concatenate(rings, axis=0)
        nn = np.arange(n + 1, dtype=np.int64)
        cx = np.array([r[:, 0].mean() for r in rings])
        cy = np.array([r[:, 1].mean() for r in rings])
        return mg.Features("land_use", np.asarray(ids), np.full(n, mg.POLYGON, np.uint8),
                           nn, nn, coord_off, lonlat, None, None, None,
                           {"class": np.asarray(classes), "cx": cx, "cy": cy}, {})

    def test_2gis_land_use_inside_an_immersive_park_is_dropped(self):
        # the park footprint is the convex hull of the Immersive_* surfaces; ordinary 2GIS areas may sit
        # inside its holes (a flowerbed between the paths) or cover it whole (Pedestrian_quarter square)
        park_outer = self._rect(53.0, 56.0, 53.01, 56.01)
        parks = [{"outer": park_outer, "holes": [], "bbox": [53.0, 56.0, 53.01, 56.01]}]
        rings = [
            self._rect(53.002, 56.002, 53.008, 56.008),   # 0: square inside the park -> dropped
            self._rect(53.004, 56.004, 53.006, 56.006),   # 1: flowerbed in a gap between the park surfaces stays (grass)
            self._rect(52.995, 55.995, 53.015, 56.015),   # 2: big square enclosing the whole park -> dropped
            self._rect(53.02, 56.002, 53.03, 56.008),     # 3: parking outside the park stays
            self._rect(53.02, 56.02, 53.03, 56.03),       # 4: forest outside the park stays
        ]
        feats = self._features(["a", "b", "c", "d", "e"],
                               ["pedestrian", "flowerbed", "pedestrian", "parking", "forest"], rings)
        md = mapdata.MapData.__new__(mapdata.MapData)
        md.yandexosm = type("Y", (), {"immersive_polygons": lambda self, key, kind="demand": parks})()
        out, ok = md._drop_land_use_in_parks(KEY, feats, "demand")
        self.assertTrue(ok)
        self.assertEqual(out.ids.tolist(), ["b", "d", "e"])
        self.assertEqual(out.coord_off[-1], len(out.lonlat))
        # no parks in the cell: nothing is dropped
        md.yandexosm = type("Y", (), {"immersive_polygons": lambda self, key, kind="demand": []})()
        kept, ok = md._drop_land_use_in_parks(KEY, feats, "demand")
        self.assertTrue(ok)
        self.assertEqual(kept.ids.tolist(), ["a", "b", "c", "d", "e"])

    def test_immersive_park_surfaces_are_added_to_land_use(self):
        parks = [
            {"outer": self._rect(53.0, 56.0, 53.01, 56.01), "holes": [], "layer": "Immersive_park_polygon_pedestrian_stone",
             "bbox": [53.0, 56.0, 53.01, 56.01]},
            {"outer": self._rect(53.0, 56.0, 53.005, 56.005), "holes": [], "layer": "Immersive_park_polygon_pedestrian_asphalt",
             "bbox": [53.0, 56.0, 53.005, 56.005]},
            {"outer": self._rect(53.0, 56.0, 53.004, 56.004), "holes": [], "layer": "Immersive_park_polygon_road",
             "bbox": [53.0, 56.0, 53.004, 56.004]},
            {"outer": self._rect(53.0, 56.0, 53.003, 56.003), "holes": [], "layer": "Immersive_park_polygon_bike",
             "bbox": [53.0, 56.0, 53.003, 56.003]},
            {"outer": self._rect(53.0, 56.0, 53.002, 56.002), "holes": [], "layer": "Immersive_park_polygon_pedestrian_sand",
             "bbox": [53.0, 56.0, 53.002, 56.002]},
            {"outer": self._rect(53.0, 56.0, 53.001, 56.001), "holes": [], "layer": "Immersive_park_polygon_red",
             "bbox": [53.0, 56.0, 53.001, 56.001]},
        ]
        feats = self._features(["yandex:1"], ["flowerbed"],
                               [self._rect(53.02, 56.02, 53.03, 56.03)])
        md = mapdata.MapData.__new__(mapdata.MapData)
        md.yandexosm = type("Y", (), {"immersive_polygons": lambda self, key, kind="demand": parks})()
        out = md._add_park_surfaces(KEY, feats, "demand")
        self.assertEqual(len(out), 6)                  # the road polygon is left to earthd's roads/parking
        self.assertEqual(out.ids[0], "yandex:1")       # existing features stay first (ids stay ascending)
        at = [str(x) for x in out.attrs["area_type"]]
        sf = [str(x) for x in out.attrs["surface"]]
        cl = [str(x) for x in out.attrs["class"]]
        sub = [str(x) for x in out.attrs["subtype"]]
        self.assertEqual(at[1:], ["paved", "asphalt", "asphalt", "beach", "flowerbed"])
        self.assertEqual(sf[1:], ["paving_stones", "asphalt", "asphalt", "", ""])
        self.assertEqual(cl[1:], ["pedestrian", "pedestrian", "pedestrian", "beach", "flowerbed"])
        # subtype "land_use": surface.paint_plazas must not paint them as flat 1 m mask/photo slabs
        self.assertEqual(sub[1:], ["land_use"] * 5)
        # a feature with holes keeps them as rings of its polygon
        hole = [{"outer": self._rect(53.0, 56.0, 53.01, 56.01),
                 "holes": [self._rect(53.002, 56.002, 53.004, 56.004)],
                 "layer": "Immersive_park_polygon_pedestrian_stone", "bbox": [53.0, 56.0, 53.01, 56.01]}]
        md.yandexosm = type("Y", (), {"immersive_polygons": lambda self, key, kind="demand": hole})()
        got = md._add_park_surfaces(KEY, feats, "demand")
        ring_off = np.asarray(got.ring_off)
        self.assertEqual(int(ring_off[-1] - ring_off[-2]), 2)

    def test_unavailable_parks_keep_the_land_use(self):
        feats = self._features(["a"], ["pedestrian"],
                               [self._rect(53.002, 56.002, 53.008, 56.008)])
        md = mapdata.MapData.__new__(mapdata.MapData)

        def boom(key, kind="demand"):
            raise RuntimeError("server down")

        md.yandexosm = type("Y", (), {"immersive_polygons": staticmethod(boom)})()
        out, ok = md._drop_land_use_in_parks(KEY, feats, "demand")
        self.assertFalse(ok)
        self.assertEqual(out.ids.tolist(), ["a"])


class MissingNodeTest(unittest.TestCase):
    def test_a_way_with_a_lost_node_is_dropped_not_bridged(self):
        # a way whose ring references a node the document does not carry: connecting the rest would make a sliver
        # across the gap (the "giant sheets"); the way is dropped instead.
        body = _xml([
            _way(-10, {"building": "yes"}, [10, 11, 9999, 13, 10]),   # 9999 is not in the tile
            _way(-20, {"highway": "primary"}, [1, 2, 9999]),
        ], ALL_NODES)
        nodes, ways = yr.parse(body)
        self.assertEqual(len(yr.building_features(AREA_KEY, nodes, ways)), 0)
        self.assertEqual(len(yr.features(KEY, nodes, ways)), 0)


class ProvenanceTest(unittest.TestCase):
    def test_record_has_datasets(self):
        p = yr.provenance(7)
        self.assertEqual(p["id"], "2gis:map-data")
        self.assertEqual(p["datasets"], [{"dataset": "2gis", "license": "2GIS Terms of Use",
                                          "features": 7}])

    def test_two_layers_of_the_same_id_merge(self):
        # the four layers share one id: mapdata._cell_collect merges the second one's record by its datasets.
        # A record without `datasets` raised KeyError there and took the whole cell down (the map went blank).
        provs = {yr.provenance(10)["id"]: yr.provenance(10)}
        b = yr.provenance(5)
        merged = {(d["dataset"], d["license"]): d["features"] for d in provs[b["id"]]["datasets"]}
        for d in b.get("datasets", ()):
            k = (d["dataset"], d["license"])
            merged[k] = merged.get(k, 0) + d["features"]
        provs[b["id"]]["datasets"] = [{"dataset": x, "license": y, "features": n}
                                      for (x, y), n in sorted(merged.items())]
        self.assertEqual(provs[b["id"]]["datasets"], [{"dataset": "2gis", "license": "2GIS Terms of Use",
                                                       "features": 15}])


class DownTest(unittest.TestCase):
    def test_failed_request_cools_down(self):
        calls = []

        class Bad:
            def get(self, url, kind="demand"):
                calls.append(url)
                raise OSError("connection refused")

        with tempfile.TemporaryDirectory() as d:
            r = yr.Reader(d, Bad(), "http://127.0.0.1:8787/api/default")
            for _ in range(2):
                with self.assertRaises(Exception):
                    r.query(KEY)
            self.assertEqual(len(calls), 1)                     # the second query waits out the cooldown


if __name__ == "__main__":
    unittest.main()