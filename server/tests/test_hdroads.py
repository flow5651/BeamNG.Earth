"""hdroads: the sidewalks along the external HD model's streets (BNE_HD_ROADS) and its bridges.

The model carries no sidewalks (its chunks are the carriageway and the junction fills), so
roads.build_tile makes them along its streets: the walk's curb stands on the road's edge.
Its elevated roads (`bridge`) are built as real decks, with piers and (in roadmesh) parapets, by the standard
bridge machinery instead of a flat ribbon on the ground.
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import geodesy  # noqa: E402
import hdroads  # noqa: E402
import roads  # noqa: E402
import sidewalks  # noqa: E402


LAT0, LON0 = 56.48, 53.78


def _geojson(frame, classes):
    """A GeoJSON whose roads run east along y = 0 from x = -100 m to 300 m, one per (class, width)."""
    features = []
    for cls, width, dy in classes:
        e = np.array([-100.0, 300.0])
        n = np.full(2, dy)
        lat, lon, _ = frame.enu_to_geodetic(e, n, np.zeros(2))
        features.append({"type": "Feature",
                         "properties": {"kind": "hd_road", "road_class": str(cls), "width_m": width},
                         "geometry": {"type": "LineString",
                                      "coordinates": [[float(lo), float(la)] for la, lo in zip(lat, lon)]}})
    return {"type": "FeatureCollection", "features": features}, (frame, )


class WalksTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(LAT0, LON0)
        self.tmp = tempfile.mkdtemp(prefix="hdroads-test-")
        self.path = os.path.join(self.tmp, "model.geojson")
        gj, _ = _geojson(self.frame, [(4, 8.0, 0.0), (8, 4.0, 40.0), (1, 11.0, 80.0)])
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(gj, f)
        hdroads.PATH = self.path
        hdroads._roads = None
        hdroads._frames.clear()
        hdroads._cont_frames.clear()
        hdroads._furn_frames.clear()
        hdroads._model = None
        hdroads._model_read = False

    def tearDown(self):
        hdroads.PATH = None
        hdroads._roads = None
        hdroads._frames.clear()
        hdroads._cont_frames.clear()
        hdroads._furn_frames.clear()
        hdroads._model = None
        hdroads._model_read = False
        for p in (self.path,):
            try:
                os.unlink(p)
            except OSError:
                pass
        try:
            os.rmdir(self.tmp)
        except OSError:
            pass

    def _walks(self, box):
        out = []
        elev = lambda la, lo: np.zeros(np.shape(la))
        n = hdroads.walks(self.frame, box, elev, out)
        return n, out

    def test_only_streets_get_walks(self):
        """The secondary (4) gets two walks; the service (8) and the motorway (1) none."""
        n, out = self._walks((-150.0, -50.0, 350.0, 100.0))
        self.assertEqual(n, 2, "one street, two sides")
        self.assertEqual(sorted(w["side"] for w in out), [-1, 1])
        self.assertTrue(all(w["fid"] == "hd4" for w in out))
        self.assertEqual({w["w"] for w in out}, {hdroads.WALK_W})

    def test_curb_stands_on_the_road_edge(self):
        """The curb is half the carriageway from its centre (sidewalks.run_geometry)."""
        _, out = self._walks((-150.0, -50.0, 350.0, 100.0))
        for w in out:
            curb, _ = sidewalks.run_geometry(w["pts"], w["side"], w["w"])
            # the road runs along y = 0: the curb's distance from it is the half width
            self.assertAlmostEqual(float(np.abs(curb[:, 1]).min()), 4.0, places=2)
            self.assertAlmostEqual(float(np.abs(curb[:, 1]).max()), 4.0, places=2)

    def test_ends_on_the_tile_edge_are_open(self):
        """A run cut by the tile's edge has no end cap there; a run that ends inside it does."""
        n, out = self._walks((50.0, -50.0, 150.0, 50.0))
        self.assertEqual(n, 2)
        for w in out:
            self.assertEqual(tuple(w["caps"]), (False, False), "both ends cut by the tile")
        n, out = self._walks((-150.0, -50.0, 350.0, 50.0))
        self.assertEqual(n, 2)
        for w in out:
            self.assertEqual(tuple(w["caps"]), (True, True), "the model's own end")

    def test_disabled_model_has_no_walks(self):
        hdroads.PATH = None
        n, out = self._walks((-150.0, -50.0, 350.0, 100.0))
        self.assertEqual((n, out), (0, []))


def _split_bridge_geojson(frame, cls=6, width=7.0):
    """One collinear bridge in three parts sharing their ends (the exporter splits a road at its vertices):
    x -100..20, 20..140, 140..300 along y = 0."""
    feats = []
    for a, b in ((-100.0, 20.0), (20.0, 140.0), (140.0, 300.0)):
        e = np.array([a, b])
        n = np.zeros(2)
        lat, lon, _ = frame.enu_to_geodetic(e, n, np.zeros(2))
        feats.append({"type": "Feature",
                      "properties": {"kind": "hd_road", "road_class": str(cls), "width_m": width,
                                     "bridge": 1, "max_zlev": 1, "min_zlev": 0},
                      "geometry": {"type": "LineString",
                                   "coordinates": [[float(lo), float(la)] for la, lo in zip(lat, lon)]}})
    return {"type": "FeatureCollection", "features": feats}


def _bridge_geojson(frame, cls=6, width=7.0, x0=-100.0, x1=300.0, dy=0.0):
    """A GeoJSON with one elevated road (its `bridge`/`max_zlev` properties) along y = dy."""
    e = np.array([x0, x1])
    n = np.full(2, dy)
    lat, lon, _ = frame.enu_to_geodetic(e, n, np.zeros(2))
    feat = {"type": "Feature",
            "properties": {"kind": "hd_road", "road_class": str(cls), "width_m": width,
                           "bridge": 1, "max_zlev": 1, "min_zlev": 0},
            "geometry": {"type": "LineString",
                         "coordinates": [[float(lo), float(la)] for la, lo in zip(lat, lon)]}}
    return {"type": "FeatureCollection", "features": [feat]}


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(LAT0, LON0)
        self.tmp = tempfile.mkdtemp(prefix="hdroads-bridge-")
        self.path = os.path.join(self.tmp, "model.geojson")
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(_bridge_geojson(self.frame), f)
        hdroads.PATH = self.path
        hdroads._roads = None
        hdroads._frames.clear()
        hdroads._cont_frames.clear()
        hdroads._furn_frames.clear()
        hdroads._model = None
        hdroads._model_read = False
        hdroads._model_box[0], hdroads._model_box[1] = None, False

    def tearDown(self):
        hdroads.PATH = None
        hdroads._roads = None
        hdroads._frames.clear()
        hdroads._cont_frames.clear()
        hdroads._furn_frames.clear()
        hdroads._model = None
        hdroads._model_read = False
        hdroads._model_box[0], hdroads._model_box[1] = None, False
        try:
            os.unlink(self.path)
        except OSError:
            pass
        try:
            os.rmdir(self.tmp)
        except OSError:
            pass

    @staticmethod
    def _flat(la, lo):
        return np.zeros(np.shape(la))

    def _valley_at(self, la, lo):
        """Ground 8 m down under the bridge's middle (as a river cut): the deck clears it and stands on piers."""
        e, _n, _ = self.frame.geodetic_to_enu(la, lo, 0.0)
        return np.where((np.asarray(e) > -20) & (np.asarray(e) < 220), -8.0, 0.0)

    def test_ground_chunks_skip_a_bridge(self):
        """A tile of bridge only: covered by the model (not None, no fall-back to OSM), but no flat ribbon."""
        self.assertEqual(hdroads.chunks(self.frame, 0, 0, (-128.0, -128.0, 128.0, 128.0), self._flat), [])

    def test_no_walks_on_a_bridge(self):
        out = []
        self.assertEqual(hdroads.walks(self.frame, (-128.0, -128.0, 128.0, 128.0), self._flat, out), 0)
        self.assertEqual(out, [])

    def test_bridge_is_a_fixed_deck(self):
        """The elevated road comes back from the standard machinery as deck chunks (fixed: their z is the deck's)."""
        chunks, _ = hdroads.bridge_chunks(self.frame, (-128.0, -128.0, 128.0, 128.0), self._flat, country="RU")
        decks = [c for c in chunks if c.get("deck") and not c.get("ctx")]
        self.assertTrue(decks)
        for c in decks:
            self.assertTrue(c["fixed"])
            self.assertEqual(c["deck"], True)
            self.assertTrue(str(c["fid"]).startswith("hd"))

    def test_deck_over_a_valley_stands_on_piers(self):
        _, piers = hdroads.bridge_chunks(self.frame, (-128.0, -128.0, 128.0, 128.0), self._valley_at, country="RU")
        self.assertTrue(piers, "an 8 m clear deck is carried by piers")
        self.assertTrue(all(p[4] - p[5] > 0 for p in piers), "every pier reaches the ground")

    def test_collinear_parts_are_one_deck(self):
        """The model splits a bridge at the exporter's vertices: the parts must reach the deck machinery as one span.
        Per-part decks put an abutment and a parapet cap at every split and the parapets zigzag (the Sarapul bridge)."""
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(_split_bridge_geojson(self.frame), f)
        hdroads._roads = None
        hdroads._frames.clear()
        chunks, _ = hdroads.bridge_chunks(self.frame, (-200.0, -200.0, 400.0, 400.0), self._flat, country="RU")
        decks = [c for c in chunks if c.get("deck") and not c.get("ctx")]
        self.assertEqual(len(decks), 1, "one bridge, one deck")
        xs = [p[0] for p in decks[0]["n"]]
        self.assertLessEqual(min(xs), -99.0)        # the whole stitched span, not the last part alone
        self.assertGreaterEqual(max(xs), 299.0)

    def _hill_at(self, la, lo):
        """A 5 m hill under the bridge's middle (the Sarapul bridge's hillside), 0 at both abutments."""
        e, _n, _ = self.frame.geodetic_to_enu(la, lo, 0.0)
        e = np.asarray(e)
        return np.where((e > -50) & (e < 250), 5.0, 0.0)

    def test_ground_under_a_deck_is_cut_for_a_smooth_span(self):
        """The bridge over a hillside: the ground under the deck is cut (the deck stays the straight span its
        abutments give), so the deck is not lifted over the hill as two humps (the Sarapul bridge, 2026-11-27)."""
        cut = hdroads.bridge_cut(self.frame, (-200.0, -200.0, 400.0, 400.0), self._hill_at)
        lat, lon, _ = self.frame.enu_to_geodetic(np.array([100.0, 100.0, 350.0]),
                                                 np.array([0.0, 20.0, 0.0]), np.zeros(3))
        z = cut(lat, lon, self._hill_at(lat, lon))
        self.assertLess(z[0], -0.2, "the ground under the deck is cut below the deck")
        self.assertAlmostEqual(float(z[1]), 5.0, msg="beside the deck the hill is kept")
        self.assertAlmostEqual(float(z[2]), 0.0, msg="past the abutment the ground is kept")
        chunks, _ = hdroads.bridge_chunks(
            self.frame, (-200.0, -200.0, 400.0, 400.0),
            lambda a, b: cut(a, b, self._hill_at(a, b)), country="RU")
        decks = [c for c in chunks if c.get("deck") and not c.get("ctx")]
        self.assertTrue(decks)
        zs = [p[2] for p in decks[0]["n"]]
        self.assertLess(max(zs) - min(zs), 0.2, "a smooth deck between the abutments, not one humped over the hill")

    def test_a_valley_under_a_deck_is_kept(self):
        """The cut only lowers the ground: the ground already below a deck (a river, a rail cutting) stays there."""
        cut = hdroads.bridge_cut(self.frame, (-200.0, -200.0, 400.0, 400.0), self._valley_at)
        lat, lon, _ = self.frame.enu_to_geodetic(np.array([100.0]), np.array([0.0]), np.zeros(1))
        z = cut(lat, lon, self._valley_at(lat, lon))
        self.assertAlmostEqual(float(z[0]), -8.0, msg="a valley under the deck is not filled")

    def test_the_far_tiles_ground_is_cut_under_a_deck(self):
        """The rendered near ground (the far tiles) goes through the same cut: without it the far tiles held the
        bridge's ridge over the deck (the Sarapul bridge, the user 2026-11-27)."""
        hill = self._hill_at

        class _Dem:
            def sample(self, la, lo, zoom, progress=None):
                return hill(la, lo)

        dem = _Dem()
        cut = hdroads.deck_cut_dem(dem, self.frame, (-200.0, -200.0, 400.0, 400.0), self._hill_at)
        self.assertIsNot(cut, dem, "the near far ground goes through the cut")
        lat, lon, _ = self.frame.enu_to_geodetic(np.array([100.0, 100.0, 350.0]),
                                                 np.array([0.0, 20.0, 0.0]), np.zeros(3))
        z = cut.sample(lat, lon, 16)
        self.assertLess(float(z[0]), -0.2, "under the deck the rendered ground is cut")
        self.assertAlmostEqual(float(z[1]), 5.0, msg="beside the deck the hill is kept")
        self.assertAlmostEqual(float(z[2]), 0.0, msg="past the abutment the ground is kept")
        far = _Dem()
        self.assertIs(hdroads.deck_cut_dem(far, self.frame, (5000.0, 5000.0, 5100.0, 5100.0), self._flat), far,
                      "no deck near: the far tile's ground is not wrapped")


def _marking_geojson(frame, cls=4, width=7.0, lanes=2, oneway=False):
    """A two-lane road along y = 0 (x -40..40) and a crosswalk route across it at x = 0 (its ends on the sidewalks).
    The model carries no marking geometry of its own (`marking_types` is empty), so the lines come from these lanes."""
    e = np.array([-40.0, 40.0])
    n = np.zeros(2)
    lat, lon, _ = frame.enu_to_geodetic(e, n, np.zeros(2))
    road = {"type": "Feature",
            "properties": {"kind": "hd_road", "road_class": str(cls), "width_m": width,
                           "lanes": lanes, "oneway": oneway},
            "geometry": {"type": "LineString",
                         "coordinates": [[float(lo), float(la)] for la, lo in zip(lat, lon)]}}
    e2 = np.zeros(2)
    n2 = np.array([-5.0, 5.0])
    lat2, lon2, _ = frame.enu_to_geodetic(e2, n2, np.zeros(2))
    cross = {"type": "Feature",
             "properties": {"kind": "hd_pedestrian_route", "route_class": "crosswalk"},
             "geometry": {"type": "LineString",
                          "coordinates": [[float(lo), float(la)] for la, lo in zip(lat2, lon2)]}}
    return {"type": "FeatureCollection", "features": [road, cross]}


class MarkingsTest(unittest.TestCase):
    """The painted lines the model does not carry: centre / lane / edge lines from its lanes, the crosswalks from
    its pedestrian routes."""

    def setUp(self):
        self.frame = geodesy.EnuFrame(LAT0, LON0)
        self.tmp = tempfile.mkdtemp(prefix="hdroads-marks-")
        self.path = os.path.join(self.tmp, "model.geojson")
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(_marking_geojson(self.frame), f)
        hdroads.PATH = self.path
        hdroads._roads = None
        hdroads._frames.clear()
        hdroads._crossings = None
        hdroads._cross_frames.clear()
        hdroads._cont_frames.clear()
        hdroads._furn_frames.clear()
        hdroads._model = None
        hdroads._model_read = False

    def tearDown(self):
        hdroads.PATH = None
        hdroads._roads = None
        hdroads._frames.clear()
        hdroads._crossings = None
        hdroads._cross_frames.clear()
        hdroads._cont_frames.clear()
        hdroads._furn_frames.clear()
        hdroads._model = None
        hdroads._model_read = False
        for name in os.listdir(self.tmp):
            try:
                os.unlink(os.path.join(self.tmp, name))
            except OSError:
                pass
        try:
            os.rmdir(self.tmp)
        except OSError:
            pass

    def _chunks(self):
        flat = lambda la, lo: np.zeros(np.shape(la))     # noqa: E731  (the ground is flat in the test)
        return hdroads.chunks(self.frame, 0, 0, (-100.0, -60.0, 100.0, 60.0), flat, country="RU")

    def test_centre_line_from_lanes(self):
        """A two-lane secondary gets a broken white centre line along y = 0 (the model has no marking_types)."""
        ch = self._chunks()
        centre = [c for c in ch if c["m"] == "line_white" and c["w"] <= 0.13]
        self.assertTrue(centre, "a centre line from the model's two lanes")
        for c in centre:
            y = float(np.abs(np.asarray(c["n"], np.float64)[:, 1]).max())
            self.assertLess(y, 0.05, "the centre line sits on the road's centre")

    def test_edge_lines_on_a_main_road(self):
        """A secondary also gets its solid edge lines, outside the sidewalk's curb (0.25 m in from the edge)."""
        edge = [c for c in self._chunks() if c["m"] == "line_white" and c["w"] > 0.13]
        self.assertEqual(len(edge), 2, "one edge line each side")
        ys = sorted(float(np.mean(np.asarray(c["n"], np.float64)[:, 1])) for c in edge)
        self.assertAlmostEqual(ys[0], -(7.0 / 2 - 0.25), places=2)
        self.assertAlmostEqual(ys[1], 7.0 / 2 - 0.25, places=2)

    def test_one_lane_road_has_no_centre_line(self):
        """A one-lane service road (class 8) gets no paint at all."""
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(_marking_geojson(self.frame, cls=8, width=4.0, lanes=1), f)
        hdroads._roads = None
        hdroads._frames.clear()
        self.assertEqual([c for c in self._chunks() if c["m"].startswith("line_")], [])

    def test_crosswalk_from_pedestrian_route(self):
        """The model's crosswalk pedestrian route becomes a crossing_white band across the road at x = 0."""
        cw = [c for c in self._chunks() if c["m"] == "crossing_white"]
        self.assertEqual(len(cw), 1)
        pts = np.asarray(cw[0]["n"], np.float64)
        self.assertEqual(cw[0]["w"], 3.0, "the band's width along the road")
        self.assertLess(float(np.abs(pts[:, 0]).max()), 0.05, "the band crosses the road at x = 0")
        self.assertGreater(float(np.abs(pts[:, 1]).max()), 2.0, "it spans the carriageway")


def _cross_geojson(frame, mouth=8.7, length=40.0):
    """Four 7 m streets E/N/W/S meeting at the frame's origin, each trimmed at its mouth (as the model's export
    leaves them: the `hd_road` ends `mouth` m from the node), one feature per road carrying its own id (the model's
    `cuts[].road`)."""
    legs = {"E": ((mouth, 0.0), (mouth + length, 0.0)),
            "N": ((0.0, mouth), (0.0, mouth + length)),
            "W": ((-mouth, 0.0), (-mouth - length, 0.0)),
            "S": ((0.0, -mouth), (0.0, -mouth - length))}
    feats = []
    for rid, (a, b) in legs.items():
        e = np.array([a[0], b[0]])
        n = np.array([a[1], b[1]])
        lat, lon, _ = frame.enu_to_geodetic(e, n, np.zeros(2))
        feats.append({"type": "Feature",
                      "properties": {"kind": "hd_road", "id": rid, "road_class": "4", "width_m": 7.0},
                      "geometry": {"type": "LineString",
                                   "coordinates": [[float(lo), float(la)] for la, lo in zip(lat, lon)]}})
    return {"type": "FeatureCollection", "features": feats}


def _cross_model(frame, mouth=8.7, half=3.5):
    """A four-way junction of 7 m streets at the frame's origin: the four mouths' cuts in the model's local metres
    (the model JSON's own frame, which for this frame's origin is its ENU to within a centimetre)."""
    m, h = mouth, half
    cuts = [{"road": "E", "left": [m, h], "right": [m, -h]},
            {"road": "N", "left": [h, m], "right": [-h, m]},
            {"road": "W", "left": [-m, h], "right": [-m, -h]},
            {"road": "S", "left": [h, -m], "right": [-h, -m]}]
    return {"origin": {"lon0": frame.lon0, "lat0": frame.lat0}, "roads": [],
            "intersections": [{"id": "ix0", "point": [0.0, 0.0], "roads": ["E", "N", "W", "S"],
                               "cuts": cuts}]}


def _t_geojson(frame, mouth=8.7, length=40.0, half=7.0, side_w=3.5, side_half=1.75):
    """A T: a two-way street (class 6, with sidewalks) running E-W, trimmed at both mouths, and a class-8 side
    road (no sidewalk) coming from the south, as the model leaves them. The node is on both centrelines."""
    legs = {"EWW": ((-mouth, 0.0), (-mouth - length, 0.0)),
            "EWE": ((mouth, 0.0), (mouth + length, 0.0)),
            "S": ((0.0, -mouth), (0.0, -mouth - length))}
    cls = {"EWW": 6, "EWE": 6, "S": 8}
    wid = {"EWW": half * 2, "EWE": half * 2, "S": side_w}
    lane = {"EWW": 2, "EWE": 2, "S": 1}
    feats = []
    for rid, (a, b) in legs.items():
        e = np.array([a[0], b[0]])
        n = np.array([a[1], b[1]])
        lat, lon, _ = frame.enu_to_geodetic(e, n, np.zeros(2))
        feats.append({"type": "Feature",
                      "properties": {"kind": "hd_road", "id": rid, "road_class": str(cls[rid]),
                                     "width_m": wid[rid], "lanes": lane[rid], "oneway": False},
                      "geometry": {"type": "LineString",
                                   "coordinates": [[float(lo), float(la)] for la, lo in zip(lat, lon)]}})
    return {"type": "FeatureCollection", "features": feats}


def _t_model(frame, mouth=8.7, half=7.0, side_half=1.75):
    """The T's mouths in the model's local metres (the node on both centrelines)."""
    cuts = [{"road": "EWW", "left": [-mouth, half], "right": [-mouth, -half]},
            {"road": "EWE", "left": [mouth, half], "right": [mouth, -half]},
            {"road": "S", "left": [side_half, -mouth], "right": [-side_half, -mouth]}]
    return {"origin": {"lon0": frame.lon0, "lat0": frame.lat0}, "roads": [],
            "intersections": [{"id": "ix0", "point": [0.0, 0.0], "roads": ["EWW", "EWE", "S"],
                               "cuts": cuts}]}


class CornersTest(unittest.TestCase):
    """The junction of the model's roads is built by the standard solver (`junctions.find`), as the OSM roads get
    theirs: first the roads are made continuous to the shared node (`_continuous_roads`: the model trims them at
    the mouths), then the solver's asphalt fill and its corner returns are used."""

    def setUp(self):
        self.frame = geodesy.EnuFrame(LAT0, LON0)
        self.tmp = tempfile.mkdtemp(prefix="hdroads-corners-")
        self.path = os.path.join(self.tmp, "model.geojson")
        self.model_path = os.path.join(self.tmp, "model.json")
        self._reset()

    def _reset(self):
        hdroads.PATH = self.path
        hdroads._roads = None
        hdroads._frames.clear()
        hdroads._cont_frames.clear()
        hdroads._furn_frames.clear()
        hdroads._model = None
        hdroads._model_read = False
        hdroads._jframes.clear()

    def tearDown(self):
        hdroads.PATH = None
        hdroads._roads = None
        hdroads._frames.clear()
        hdroads._cont_frames.clear()
        hdroads._furn_frames.clear()
        hdroads._model = None
        hdroads._model_read = False
        hdroads._jframes.clear()
        for name in os.listdir(self.tmp):
            try:
                os.unlink(os.path.join(self.tmp, name))
            except OSError:
                pass
        try:
            os.rmdir(self.tmp)
        except OSError:
            pass

    def _write(self, gj, model=None):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(gj, f)
        if model is not None:
            with open(self.model_path, "w", encoding="utf-8") as f:
                json.dump(model, f)
        else:
            try:
                os.unlink(self.model_path)
            except OSError:
                pass
        self._reset()

    def _furniture(self):
        return hdroads._junction_furniture(self.frame, (-60.0, -60.0, 60.0, 60.0))

    def test_roads_are_made_continuous_to_the_node(self):
        """The model trims each road at its mouth; the node is put back on the end nearest it, as OSM's ways meet."""
        self._write(_cross_geojson(self.frame), _cross_model(self.frame))
        cont = hdroads._continuous_roads(self.frame)
        self.assertEqual(len(cont), 4)
        for _fid, _cls, _width, xy, lvl, _lanes, _oneway in cont:
            self.assertEqual(lvl, 0.0)
            d = min(float(np.hypot(*xy[0])), float(np.hypot(*xy[-1])))
            self.assertLess(d, 1e-6, "an end of every road is the junction's node")

    def test_a_four_way_gets_the_solvers_corners_and_fills(self):
        """Every corner of a four-way is one curb return with a multi-point arc and an asphalt fill."""
        self._write(_cross_geojson(self.frame), _cross_model(self.frame))
        corners, jcuts, jlines = self._furniture()
        self.assertEqual(len(corners), 4, "one curb return per corner")
        for c in corners:
            arc = np.asarray(c["arc"], np.float64)
            outer = np.asarray(c["outer"], np.float64)
            inward = np.asarray(c["inward"], np.float64)
            fill = np.asarray(c["fill"], np.float64)
            self.assertGreaterEqual(len(arc), 2)
            self.assertEqual(arc.shape[1], 3)
            self.assertEqual(outer.shape[1], 3)
            self.assertEqual(inward.shape, (len(arc), 2))
            self.assertGreaterEqual(len(fill), 3, "the corner carries the junction's asphalt fill")
            self.assertEqual(fill.shape[1], 3)
        self.assertTrue(jcuts, "the sidewalks start away from the node")
        self.assertTrue(jlines, "the markings start away from the node")

    def test_walks_stop_at_the_cut_and_the_corners_join_them(self):
        """A run ends at the solver's cut (no end face there); the solver's corner pieces close the corner."""
        self._write(_cross_geojson(self.frame), _cross_model(self.frame))
        out = []
        n = hdroads.walks(self.frame, (-60.0, -60.0, 60.0, 60.0),
                          lambda la, lo: np.zeros(np.shape(la)), out)
        corners = [w for w in out if "corner" in w]
        runs = [w for w in out if "corner" not in w]
        self.assertEqual(len(corners), 4)
        self.assertTrue(runs)
        for w in runs:
            self.assertIn(False, tuple(w["caps"]), "the end at the junction cut has no end face")
        self.assertGreater(n, len(corners))

    def test_no_junction_model_means_no_corners(self):
        """Without the model's mouth cuts the trimmed roads do not meet, so the solver sees no junction."""
        self._write(_cross_geojson(self.frame), None)
        corners, _jcuts, _jlines = self._furniture()
        self.assertEqual(corners, [])

    def _chunks(self):
        flat = lambda la, lo: np.zeros(np.shape(la))     # noqa: E731  (the ground is flat in the test)
        return hdroads.chunks(self.frame, 0, 0, (-60.0, -60.0, 60.0, 60.0), flat, country="RU")

    def test_a_filled_four_way_keeps_the_solvers_fills(self):
        """The model's ring must not be laid over a junction the solver already fills: it would paint asphalt over
        the corner's sidewalk return. A four-way of streets keeps exactly its four corner fills."""
        self._write(_cross_geojson(self.frame), _cross_model(self.frame))
        poly = [c for c in self._chunks() if c.get("poly")]
        self.assertEqual(len(poly), 4, "the four solver corner fills, no ring")

    def test_an_unfilled_junction_gets_the_models_mouth_ring(self):
        """A side road without a sidewalk (class 8) gives the solver no corner (has_walk), and the two halves of a
        through road are never cornered together, so such a junction stays open: the ground shows through the
        wedge where the halves bend to the node. The model's own mouth ring is that junction's asphalt."""
        self._write(_t_geojson(self.frame), _t_model(self.frame))
        corners, _jcuts, _jlines = self._furniture()
        self.assertEqual(corners, [], "a class-8 arm gives the solver no corner")
        polys = [np.asarray(c["poly"], np.float64) for c in self._chunks() if c.get("poly")]
        self.assertTrue(polys, "the ring fills the junction the solver left open")

        def inside(pt, poly):
            x, y = pt
            px, py = poly[:, 0], poly[:, 1]
            ins, j = False, len(poly) - 1
            for i in range(len(poly)):
                if ((py[i] > y) != (py[j] > y)) and (
                        x < (px[j] - px[i]) * (y - py[i]) / ((py[j] - py[i]) or 1e-12) + px[i]):
                    ins = not ins
                j = i
            return ins

        self.assertTrue(any(inside((0.0, -4.5), p) for p in polys), "the side mouth's asphalt is filled")
        self.assertTrue(any(inside((3.0, -3.0), p) for p in polys), "the corner between the street and the arm")


if __name__ == "__main__":
    unittest.main()