"""The roads layer from the project's own Yandex map-data server (yandexroads.py): parsing its OSM tiles into the
Features roads.build_tile reads, the class/subclass/oneway/width/level mapping, the stable ids across tiles, the disk
cache and the source switch (mapdata._source). No network: a synthetic OSM XML body behind a fake fetcher.

    python3 -m unittest server.tests.test_yandexroads
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mapcells  # noqa: E402
import mapdata  # noqa: E402
import mapgeom as mg  # noqa: E402
import netfetch  # noqa: E402
import yandexroads as yr  # noqa: E402


def _way(wid, tags, refs):
    tag = "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
    nd = "".join(f'<nd ref="{r}"/>' for r in refs)
    return f'<way id="{wid}">{nd}{tag}</way>'


def _xml(ways, nodes):
    nd = "".join(f'<node id="{i}" lat="{lat}" lon="{lon}"/>' for i, (lon, lat) in nodes.items())
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6" generator="test">\n'
            + nd + "\n" + "".join(ways) + "\n</osm>\n")


# id order is by feature id string ("yandex:-1" < "yandex:-2" < ...): -1 secondary link, -2 service aisle,
# -3 primary bridge, -4 footway sidewalk, -5 steps
NODES = {1: (53.00, 56.00), 2: (53.01, 56.00), 3: (53.02, 56.00), 4: (53.03, 56.00), 5: (53.04, 56.00),
         6: (53.05, 56.00), 7: (53.06, 56.00)}
BODY = _xml([
    _way(-1, {"highway": "secondary_link"}, [1, 2]),
    _way(-2, {"highway": "service", "service": "parking_aisle"}, [2, 3]),
    _way(-3, {"highway": "primary", "oneway": "yes", "width": "7", "layer": "1", "bridge": "yes", "name": "Мира"},
         [3, 4]),
    _way(-4, {"highway": "footway", "footway": "sidewalk"}, [4, 5]),
    _way(-5, {"highway": "steps"}, [5, 6]),
    _way(-6, {"highway": "proposed"}, [6, 7]),      # not a road: left out
], NODES).encode("utf-8")

KEY = mapcells.CellKey(14, 9000, 5000)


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
        self.assertEqual(list(self.feats.attrs["class"]), ["secondary", "service", "primary", "footway", "steps"])
        self.assertEqual(len(self.feats), 5)                    # the proposed way is left out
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
        self.assertEqual(str(self.feats.attrs["src_dataset"][0]), "yandex")
        # cx/cy are the way's bbox centre (lon, lat): the primary runs 53.02 -> 53.03
        self.assertAlmostEqual(float(self.feats.attrs["cx"][2]), 53.025, places=5)
        self.assertAlmostEqual(float(self.feats.attrs["cy"][2]), 56.00, places=5)

    def test_geometry_layout_round_trips(self):
        self.assertEqual(self.feats.kind[0], mg.LINE)
        self.assertEqual(self.feats.n_coords, 10)               # 5 two-point ways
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


class ReaderTest(unittest.TestCase):
    def test_query_caches_the_tile_on_disk(self):
        with tempfile.TemporaryDirectory() as d:
            f = FakeFetcher(BODY)
            r = yr.Reader(d, f, "http://127.0.0.1:8787/api/default")
            feats = r.query(KEY)
            self.assertEqual(len(feats), 5)
            self.assertEqual(f.calls, [(f"http://127.0.0.1:8787/api/default/tile/{KEY.z}/{KEY.x}/{KEY.y}.osm",
                                        "demand")])
            r.query(KEY)                                        # second call: from disk, no request
            self.assertEqual(len(f.calls), 1)
            self.assertTrue(os.path.exists(r.path(KEY)))


class SourceSwitchTest(unittest.TestCase):
    def test_source_and_path_follow_the_flag(self):
        old = yr.ON
        try:
            yr.ON = False
            self.assertEqual(mapdata._source("roads", "rel"), ("overture", "rel"))
            yr.ON = True
            self.assertEqual(mapdata._source("roads", "rel"), ("yandex", yr.RELEASE))
            self.assertEqual(mapdata._source("buildings", "rel"), ("overture", "rel"))
        finally:
            yr.ON = old


if __name__ == "__main__":
    unittest.main()
