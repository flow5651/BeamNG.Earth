"""An external HD road model served as the mod's own road tiles (roads.py).

The mod's roads are built from OpenStreetMap (`roads.build_tile`). With `BNE_HD_ROADS` set, a tile
that the external model covers is built from it instead: the same DecalRoad chunks roads.py makes
(`{"m": material, "w": width, "tl": texture length, "p": priority, "n": [[x, y, z], ...]}`), clipped,
simplified, densified and split exactly as the OSM ones, in the anchor's ENU frame. `build_tile`
returns them and the rest of the pipeline (the road mesh, the tile JSON the mod reads) carries on
unchanged, so both the mod and the viewer draw these roads.

The model is the beamng research project's class-based HD roads: a GeoJSON whose `hd_road`
LineStrings are [lon, lat] (the GeoJSON order) and whose properties carry the Russian functional
`road_class` and the measured `width_m`. It is read once per process.

The model trims a road at a junction's mouth (its export: `trimRoadsAtJunctions`). The mod's roads
are not trimmed: they run to the shared node, as OpenStreetMap's ways do, and the junction is built
by the very solver `roads.build_tile` gives the OSM roads (`junctions.find`): its asphalt fill, its
corner returns, and the points where each sidewalk and marking line starts (`jcuts` / `jlines`). The
model's own JSON beside it (its twin `.json`, or `BNE_HD_MODEL`) has each junction's mouth lines
(`intersections[].cuts`): they are used only to put the node back on each road's trimmed end
(`_continuous_roads`), so neighbouring roads meet at one point exactly as OSM's do.

A road the model marks elevated (`bridge`, `max_zlev` > 0: the exporter's flag) is not drawn as a flat ribbon:
`bridge_chunks` hands it to the standard bridge machinery (`roads.bridge_specs` / `roads._bridge_chunks`) as the
map feature it would be, so the tile gets a real deck with its parapets, girders and piers
(`roads.pier_sites`), built by the same code an OSM bridge is.

`CLASS_LOOK` is the "по классам" table: the DecalRoad look each class is drawn with. The model
carries no surface, so every class uses the stock asphalt decal today; the table is where a class
gets a different material (dirt, cobble, concrete) as soon as the model knows one. `CLASS_WIDTH` is
the width a class falls back to where the model leaves `width_m` out.

The model carries no painted geometry either (`marking_types` is empty on every `hd_road` and its
`markings` array is empty), so the tile's centre / lane / edge lines are generated from the model's
own `lanes` / `oneway` / `width_m` (the country's style: white in Russia, `markings.style`), and its
zebra crossings from the `hd_pedestrian_route` features whose `route_class` is "crosswalk".
"""
import dmath
import json
import logging
import os
import sys
import threading

import numpy as np

log = logging.getLogger("earthd.hdroads")

ENV = "BNE_HD_ROADS"
PATH = os.environ.get(ENV)          # a GeoJSON of hd_road features, or None (the tile keeps its OSM roads)
# The tile content's format, part of the revisit key beside the model's identity: bump it when the chunks this module
# builds change, so the tiles cached by the old builder are rebuilt (the stitched bridge decks, 2026-11-27).
CONTENT_FORMAT = 3
# The ground's format (bridge_cut: the ground under a deck cut for it): part of the block keys too, for the terrain
# cached before the cut would otherwise keep the deck a profile lifted over the ground under it.
TERRAIN_FORMAT = 1

# The stock West Coast USA asphalt (roads.LOOK["paved"]): what every class falls back to.
ASPHALT = {"m": "road_asphalt_2lane", "tl": 11.0, "p": 20}
# class -> (width m, look). Russian functional classes: 1 motorway .. 8 service, 9 other; "link" a ramp.
CLASS_WIDTH = {1: 11.0, 2: 9.0, 3: 8.0, 4: 7.5, 5: 6.5, 6: 6.0, 7: 6.0, 8: 4.0, 9: 5.0}
CLASS_LOOK = {c: dict(ASPHALT) for c in CLASS_WIDTH}
# Russian functional class -> the OSM/Overture class the standard bridge machinery reads (the deck's look, its
# width rules, markings): a bridge is built by roads.bridge_specs, which knows only these names (roads.STYLE).
CLASS_OSM = {1: "motorway", 2: "trunk", 3: "primary", 4: "secondary", 5: "tertiary",
             6: "residential", 7: "unclassified", 8: "service", 9: "unclassified"}
DEFAULT_WIDTH = 5.0
# m around a tile the model's bridge roads are read for its decks: enough for a whole bridge (and the parts joined to
# it) to be solved with the same abutments at both tile seams.
BRIDGE_REACH = 400.0
# m within which two bridge parts' ends count as meeting: the model splits a road at every junction mouth and its
# exporter's vertices, but one span must reach the deck machinery as one line (per-part decks put an abutment and a
# parapet cap at every split, a sawtooth deck: the Sarapul bridge, the user 2026-11-27).
BRIDGE_JOIN_M = 1.0
# A sidewalk runs along the model's streets (Russian classes 3 primary .. 7 local): not along the motorways and
# trunks (1, 2: no frontage) nor the service roads (8: parking aisles and driveways) nor "other" (9). The model
# carries no land cover, so its street classes stand for built-up land (the normal builder's roads.has_sidewalks
# asks WorldCover 50 as well, and a tile built before the cover arrived had no sidewalk at all).
WALK_CLASSES = {3, 4, 5, 6, 7}
WALK_W = 2.5                            # m (roads.SIDEWALK["w"]: the drawn sidewalk's width)
# The model carries no painted geometry (`marking_types` is empty on every `hd_road`), so the lines are drawn from its
# own lanes / oneway / width, the way roads.extras draws them from OpenStreetMap's lane tags. Classes 8 (parking
# aisles and driveways) and 9 (other) get none; a two-way road narrower than the country style's min_centre_m gets no
# centre line either. The country's style (markings.style: white in Russia) gives the colour, widths and patterns.
MARK_CLASSES = {1, 2, 3, 4, 5, 6, 7}
MARK_EDGE_CLASSES = {1, 2, 3, 4}        # a main road: a solid edge line outside the curb
MARK_EDGE_INSET = 0.25                  # m from the asphalt's edge (roads.EDGE_LINE["inset"])
# A crosswalk band: the material junctions.CROSSWALK draws the OSM zebra with, its width along the road.
CROSSWALK = {"m": "crossing_white", "tl": 4.8, "p": 3, "w": 3.0}
CROSSWALK_TRIM_M = 2.5                  # m off each end of a crossing route (it runs from sidewalk to sidewalk)
# m: a trimmed road's end this close to its junction mouth midpoint is the end the model cut, and the junction node
# is put back on it (`_continuous_roads`): the roads then meet at one point, as OpenStreetMap's ways do.
MOUTH_JOIN_M = 15.0
# m around a tile whose roads are handed to the junction solver (`junctions.find`): enough for a whole junction whose
# mouths reach into the tile from outside its box.
JUNCTION_REACH = 150.0
# The model's own JSON (the GeoJSON's twin `.json`, or $BNE_HD_MODEL): the junction mouth lines the GeoJSON leaves
# out. Read once per process; without it the roads stand alone (their mouths still overlap at the node).
MODEL_ENV = "BNE_HD_MODEL"
EARTH_R = 6371000.0                     # m (the model's equirectangular frame, the viewer's geo.js: makeWorld)
_M_PER_DEG = EARTH_R * dmath.pi / 180.0  # m per degree (times cos(lat0) along lon)

_lock = threading.Lock()
_roads = None                       # [(id, class (int), width (float), lon (n,), lat (n,), level, lanes, oneway)]
_frames = {}                        # (lat0, lon0) -> [(class, width, xy (n, 2)), ...]
FRAMES_KEPT = 8                     # anchor / geotile frames kept (one model, many frames over a session)
_model_box = [None, False]          # the model's (lon0, lat0, lon1, lat1), and whether it was read
_model = None                       # (lon0, lat0, [ring (k, 2) local]) of the junction mouths, or None
_model_read = False                 # (the model read once: a missing one is not looked for every tile)
_jframes = {}                       # (lat0, lon0) -> [xy (k, 2) in the frame's ENU]
_crossings = None                   # [(lon (n,), lat (n,))] of the model's crosswalk pedestrian routes, or None
_cross_frames = {}                  # (lat0, lon0) -> [xy (k, 2) in the frame's ENU]
_cont_frames = {}                   # (lat0, lon0) -> [(id, class, width, xy (n, 2), level, lanes, oneway)] continuous
_furn_frames = {}                   # (lat0, lon0, box) -> (corners, jcuts, jlines) of the standard junction solver


def enabled():
    """Whether an external model is configured and readable (checked once at import)."""
    return bool(PATH) and os.path.exists(PATH)


def key():
    """The revisit cache key part: the model's identity, () when disabled (so the OSM tiles' keys, and their
    cache, are unchanged; enabling the model invalidates only the tiles it covers). The junctions' JSON is part
    of it: adding it (or editing it) re-builds the tiles whose fill it changes."""
    if not enabled():
        return ()
    try:
        st = os.stat(PATH)
        out = (CONTENT_FORMAT, TERRAIN_FORMAT, os.path.abspath(PATH), int(st.st_mtime), int(st.st_size))
    except OSError:
        return ()
    m = _model_path()
    if m:
        try:
            ms = os.stat(m)
            out += (os.path.abspath(m), int(ms.st_mtime), int(ms.st_size))
        except OSError:
            pass
    return out


def _model_path():
    """The model's own JSON (the junction mouth lines): $BNE_HD_MODEL, else the GeoJSON's twin `.json` beside it."""
    p = os.environ.get(MODEL_ENV)
    if p:
        return p
    if PATH and PATH.endswith(".geojson"):
        twin = PATH[:-len(".geojson")] + ".json"
        if os.path.exists(twin):
            return twin
    return None


def _junction_ring(ix):
    """A junction's mouths as one ring of local-metre points, its centre first. The mouth lines (`cuts`) bound it:
    their points, sorted by the angle round the node, are where each road's carriageway ends. `_continuous_roads`
    uses the node (`ring[0]`) and the midpoint of each road's two mouth points to put the node back on the road's
    trimmed end, so neighbouring roads meet at one point as OpenStreetMap's ways do. Returns (ring, roads): roads[i]
    is the id of the road whose mouth ring[i] is on (None for the centre). None when fewer than three distinct mouth
    points (no area) or the model carries no cuts."""
    p = ix.get("point")
    pts, rids = [], []
    for c in ix.get("cuts") or ():
        rid = c.get("road")
        for side in ("left", "right"):
            q = c.get(side)
            if isinstance(q, (list, tuple)) and len(q) >= 2:
                pts.append((float(q[0]), float(q[1])))
                rids.append(rid)
    if len(pts) < 3:
        return None
    if isinstance(p, (list, tuple)) and len(p) >= 2:
        cx, cy = float(p[0]), float(p[1])
    else:
        cx = float(np.mean([q[0] for q in pts]))
        cy = float(np.mean([q[1] for q in pts]))
    order = sorted(range(len(pts)), key=lambda i: dmath.atan2(pts[i][1] - cy, pts[i][0] - cx))
    ring = [(cx, cy)]
    roads = [None]
    for i in order:
        q = pts[i]
        if dmath.hypot(q[0] - cx, q[1] - cy) < 0.2:             # (a mouth on the node itself: no area)
            continue
        if dmath.hypot(q[0] - ring[-1][0], q[1] - ring[-1][1]) < 0.2:
            continue                                            # (two mouths' points on one spot: one vertex)
        ring.append(q)
        roads.append(rids[i])
    return (ring, roads) if len(ring) >= 4 else None


def _read_model(path):
    """The model JSON's junctions as (lon0, lat0, [ring (k, 2) local metres]). Its `origin` is the equirectangular
    frame the coordinates are in (the viewer's geo.js makeWorld: x east, y north, metres)."""
    with open(path, "r", encoding="utf-8") as f:
        m = json.load(f)
    o = m.get("origin") or {}
    lon0, lat0 = float(o.get("lon0")), float(o.get("lat0"))
    rings = []
    for ix in m.get("intersections") or ():
        got = _junction_ring(ix)
        if got is not None:
            rings.append((np.asarray(got[0], np.float64), got[1]))
    if not rings:
        return None
    log.info("hdroads: %d junctions from %s", len(rings), path)
    return (lon0, lat0, rings)


def _junctions():
    """The model's junctions, read once per process (None when there is no model JSON or it has none)."""
    global _model, _model_read
    if not _model_read:
        with _lock:
            if not _model_read:
                _model_read = True
                p = _model_path()
                if p and os.path.exists(p):
                    try:
                        _model = _read_model(p)
                    except (OSError, ValueError) as e:
                        log.warning("hdroads: junctions %s: %s", p, e)
                        _model = None
    return _model



def _cls(value):
    """An `hd_road`'s road_class ('4', '4_link', '7', ...) as an int (its digits)."""
    try:
        return int(str(value).split("_")[0])
    except (TypeError, ValueError):
        return 9


def _load(path):
    """The `hd_road` features of a GeoJSON as [(id, class, width, lon (n,), lat (n,), level, lanes, oneway)].
    Coordinates are the GeoJSON order [lon, lat]; `width_m` is the carriageway width, the class table's fallback
    where it is missing. `level` is 0 for a road on the ground, else the bridge's level (the model's `bridge` flag,
    `max_zlev` when it is higher): those are built as decks by the standard bridge machinery. `lanes` / `oneway` are
    the model's own counts, which the road markings are drawn from (it carries no `marking_types`)."""
    with open(path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    out = []
    for feat in gj.get("features", ()):
        p = feat.get("properties") or {}
        if p.get("kind") != "hd_road":
            continue
        g = feat.get("geometry") or {}
        if g.get("type") != "LineString":
            continue
        coords = g.get("coordinates") or ()
        if len(coords) < 2:
            continue
        a = np.asarray(coords, np.float64)
        cls = _cls(p.get("road_class"))
        w = p.get("width_m")
        try:
            w = float(w)
        except (TypeError, ValueError):
            w = float(CLASS_WIDTH.get(cls, DEFAULT_WIDTH))
        lvl = 0.0
        if p.get("bridge"):
            try:
                lvl = max(1.0, float(p.get("max_zlev")))
            except (TypeError, ValueError):
                lvl = 1.0
        try:
            lanes = int(p.get("lanes"))
        except (TypeError, ValueError):
            lanes = 0
        out.append((str(p.get("id") or ""), cls, (w if w > 0.0 else float(CLASS_WIDTH.get(cls, DEFAULT_WIDTH))),
                    np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1]), lvl, lanes,
                    bool(p.get("oneway"))))
    return out


def roads():
    """The model's roads, read once per process (None before the first call)."""
    global _roads
    if _roads is None:
        with _lock:
            if _roads is None:
                _roads = _load(PATH) if enabled() else []
    return _roads


def _model_lonlat_box():
    """The model's (lon0, lat0, lon1, lat1), or None (no model): the cheap test that keeps a block or tile far from
    the model (the whole world's blocks are built) from converting every one of its roads to that frame's ENU."""
    with _lock:
        if _model_box[1]:
            return _model_box[0]
    data = roads()
    box = None
    if data:
        lo0 = min(float(np.min(r[3])) for r in data)
        lo1 = max(float(np.max(r[3])) for r in data)
        la0 = min(float(np.min(r[4])) for r in data)
        la1 = max(float(np.max(r[4])) for r in data)
        box = (lo0, la0, lo1, la1)
    with _lock:
        _model_box[0], _model_box[1] = box, True
    return box


def _frame_roads(frame):
    """The model's roads in the frame's ENU (east, north), cached per frame (the anchor, a geotile):
    [(id, class, width, xy (n, 2), level, lanes, oneway)]."""
    k = (round(float(frame.lat0), 7), round(float(frame.lon0), 7))
    with _lock:
        got = _frames.get(k)
    if got is not None:
        return got
    data = roads()
    out = []
    for fid, cls, width, lon, lat, lvl, lanes, oneway in data:
        e, n, _ = frame.geodetic_to_enu(lat, lon, 0.0)
        out.append((fid, cls, width, np.column_stack((np.asarray(e, np.float64), np.asarray(n, np.float64))),
                    lvl, lanes, oneway))
    with _lock:
        got = _frames.setdefault(k, out)
        while len(_frames) > FRAMES_KEPT:
            _frames.pop(next(iter(_frames)))
    return got


def _bbox_hits(pts, box):
    return not (pts[:, 0].max() < box[0] or pts[:, 0].min() > box[2]
                or pts[:, 1].max() < box[1] or pts[:, 1].min() > box[3])


def _frame_junctions(frame):
    """The model's junction rings in the frame's ENU (east, north), cached per frame. The model's local metres are
    its equirectangular frame about `origin` (the viewer's geo.js makeWorld), converted to lon/lat, then to this
    anchor's ENU: the two are not the same frame (the anchor lattice snaps to its own centre).
    [(ring (k, 2) with the centre first, roads (k,) the road whose mouth each point is on; None: the centre)]."""
    model = _junctions()
    if not model:
        return ()
    k = (round(float(frame.lat0), 7), round(float(frame.lon0), 7))
    with _lock:
        got = _jframes.get(k)
    if got is not None:
        return got
    lon0, lat0, rings = model
    cosA = dmath.cos(dmath.radians(lat0))
    out = []
    for ring, rids in rings:
        lon = lon0 + ring[:, 0] / (_M_PER_DEG * cosA)
        lat = lat0 + ring[:, 1] / _M_PER_DEG
        e, n, _ = frame.geodetic_to_enu(lat, lon, 0.0)
        out.append((np.column_stack((np.asarray(e, np.float64), np.asarray(n, np.float64))), rids))
    with _lock:
        got = _jframes.setdefault(k, out)
        while len(_jframes) > FRAMES_KEPT:
            _jframes.pop(next(iter(_jframes)))
    return got


def _continuous_roads(frame):
    """The model's roads in the frame's ENU, made continuous through the junctions, cached per frame:
    [(id, class, width, xy (n, 2), level, lanes, oneway)].
    The model trims a road at each junction's mouth; OpenStreetMap's ways run to the shared node. The node is put
    back on the end nearest each mouth (`MOUTH_JOIN_M`), so two neighbouring roads meet at one point exactly and
    the standard junction solver (`junctions.find`) sees one junction there, as it does for the OSM roads."""
    k = (round(float(frame.lat0), 7), round(float(frame.lon0), 7))
    with _lock:
        got = _cont_frames.get(k)
    if got is not None:
        return got
    base = _frame_roads(frame)
    at = {r[0]: i for i, r in enumerate(base) if r[0]}
    pre, post = {}, {}                  # road index -> the junction node put back on its (start, end)
    for ring, rids in _frame_junctions(frame):
        node = ring[0]
        mouths = {}
        for q, rid in zip(ring[1:], rids[1:]):
            if rid:
                mouths.setdefault(rid, []).append(q)
        for rid, qs in mouths.items():
            i = at.get(rid)
            if i is None:
                continue
            mid = np.mean(np.asarray(qs, np.float64), axis=0)
            xy = base[i][3]
            d0 = float(np.hypot(*(xy[0] - mid)))
            d1 = float(np.hypot(*(xy[-1] - mid)))
            if d0 <= d1:
                if d0 <= MOUTH_JOIN_M and i not in pre:
                    pre[i] = node
            elif d1 <= MOUTH_JOIN_M and i not in post:
                post[i] = node
    out = []
    for i, (fid, cls, width, xy, lvl, lanes, oneway) in enumerate(base):
        x = np.asarray(xy, np.float64)
        a, b = pre.get(i), post.get(i)
        if a is not None or b is not None:
            x = np.vstack(([a.reshape(1, 2)] if a is not None else []) + [x]
                          + ([b.reshape(1, 2)] if b is not None else []))
        out.append((fid, cls, width, x, lvl, lanes, oneway))
    with _lock:
        got = _cont_frames.setdefault(k, out)
        while len(_cont_frames) > FRAMES_KEPT:
            _cont_frames.pop(next(iter(_cont_frames)))
    return got


class _HdSpec:
    """The road fields the junction solver (`junctions.find`) reads, for one of the model's roads: the stand-in for
    roads.py's OSM spec. `street` and `walk` are None (the model carries no frontage or measured sidewalk), so the
    solver's walk_w is the sidewalk width; `kind` / `surf` are what roads._corner_look reads."""
    __slots__ = ("width", "cls", "oneway", "dir", "walk", "street", "roundabout",
                 "kind", "urban", "surf", "kmh", "gap", "link", "sides")

    def __init__(self, cls, width, oneway):
        self.width = float(width)
        self.cls = cls
        self.oneway = bool(oneway)
        self.dir = 0
        self.walk = None
        self.street = None
        self.roundabout = False
        self.kind = "paved"
        self.urban = True
        self.surf = None
        self.kmh = None
        self.gap = None
        self.link = False
        self.sides = None


def _junction_furniture(frame, box):
    """The junctions among the model's continuous roads near the tile, from the standard solver (`junctions.find`),
    exactly as roads.build_tile's OSM roads get theirs: (corners, jcuts, jlines). A corner carries its asphalt fill
    and its sidewalk return; jcuts / jlines say where a road's sidewalks / markings start from the node. Cached per
    (frame, box)."""
    import junctions
    k = (round(float(frame.lat0), 7), round(float(frame.lon0), 7),
         round(float(box[0]), 3), round(float(box[1]), 3), round(float(box[2]), 3), round(float(box[3]), 3))
    with _lock:
        got = _furn_frames.get(k)
    if got is not None:
        return got
    near = (box[0] - JUNCTION_REACH, box[1] - JUNCTION_REACH,
            box[2] + JUNCTION_REACH, box[3] + JUNCTION_REACH)
    rr = []
    for fid, cls, width, xy, lvl, _lanes, oneway in _continuous_roads(frame):
        if lvl > 0.0 or not fid or len(xy) < 2 or not _bbox_hits(xy, near):
            continue
        rr.append((fid, _HdSpec(cls, width, oneway), np.column_stack((xy, np.zeros(len(xy)))), 0.0))
    if rr:
        corners, jcuts, _cross, _ramps, jlines, _internal = junctions.find(
            rr, lambda sp: sp.cls in WALK_CLASSES, WALK_W, left_hand=False)
    else:
        corners, jcuts, jlines = [], {}, {}
    got = (corners, jcuts, jlines)
    with _lock:
        _furn_frames[k] = got
        while len(_furn_frames) > FRAMES_KEPT:
            _furn_frames.pop(next(iter(_furn_frames)))
    return got


def _load_crossings(path):
    """The model's crosswalks as [(lon (n,), lat (n,))]: its `hd_pedestrian_route` features whose route_class is
    "crosswalk". The model's own `markings` array is empty and `crossings` counts 0, but the zebra crossings are
    carried as pedestrian routes, so this is where they come from."""
    with open(path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    out = []
    for feat in gj.get("features", ()):
        p = feat.get("properties") or {}
        if p.get("kind") != "hd_pedestrian_route" or p.get("route_class") != "crosswalk":
            continue
        g = feat.get("geometry") or {}
        if g.get("type") != "LineString":
            continue
        coords = g.get("coordinates") or ()
        if len(coords) < 2:
            continue
        a = np.asarray(coords, np.float64)
        out.append((np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1])))
    return out


def crossings():
    """The model's crosswalks, read once per process ([] when it has none)."""
    global _crossings
    if _crossings is None:
        with _lock:
            if _crossings is None:
                _crossings = _load_crossings(PATH) if enabled() else []
    return _crossings


def _frame_crossings(frame):
    """The model's crosswalks in the frame's ENU (east, north), cached per frame."""
    k = (round(float(frame.lat0), 7), round(float(frame.lon0), 7))
    with _lock:
        got = _cross_frames.get(k)
    if got is not None:
        return got
    out = []
    for lon, lat in crossings():
        e, n, _ = frame.geodetic_to_enu(lat, lon, 0.0)
        out.append(np.column_stack((np.asarray(e, np.float64), np.asarray(n, np.float64))))
    with _lock:
        got = _cross_frames.setdefault(k, out)
        while len(_cross_frames) > FRAMES_KEPT:
            _cross_frames.pop(next(iter(_cross_frames)))
    return got


def _trim_line(xy, m):
    """A polyline's middle: m off each end (a crosswalk route runs from one sidewalk to the other, the zebra band
    lies over the carriageway). Kept whole when it is too short to trim."""
    xy = np.asarray(xy, np.float64)
    if len(xy) < 2 or m <= 0.0:
        return xy
    seg = np.hypot(*np.diff(xy, axis=0).T)
    total = float(seg.sum())
    if total <= 2.0 * m + 1.0:
        return xy
    d = np.r_[0.0, np.cumsum(seg)]

    def at(s):
        i = int(np.searchsorted(d, s, side="right") - 1)
        i = min(max(i, 0), len(seg) - 1)
        t = (s - d[i]) / seg[i] if seg[i] > 0.0 else 0.0
        return xy[i] + t * (xy[i + 1] - xy[i])

    pts = [at(m)]
    inner = xy[(d > m) & (d < total - m)]
    if len(inner):
        pts.extend(inner)
    pts.append(at(total - m))
    return np.asarray(pts, np.float64)


def _marks(roadsmod, cls, width, lanes, oneway, line, country, lon):
    """The centre / lane / edge lines of one road: [(look, width m, line (k, 3), pattern or None)]. The model's
    `lanes` are its own count (a two-lane road is one lane each way) and `width` its measured carriageway; the
    country's style (markings.style: white in Russia) gives the line widths and the dash patterns. A two-way road
    gets its centre line; classes outside MARK_CLASSES get none."""
    import markings
    if cls not in MARK_CLASSES or width < 3.0:
        return []
    st = markings.style(country, lon)
    urban = cls in WALK_CLASSES
    lw = (st.w_urban or st.w) if urban else st.w
    base = {"tl": roadsmod.EDGE_LINE["tl"], "p": roadsmod.CENTRE["p"]}
    drive = float(width)
    n = max(1, int(lanes) if lanes else (1 if oneway else 2))
    out = []
    if oneway and n >= 2:               # a lane line between the lanes of the one direction
        pat = st.lane_urban if urban else st.lane_rural
        step = drive / n
        for k in range(1, n):
            out.append(({**base, "m": "line_white", "kind": "lane"}, lw,
                        roadsmod.offset_polyline(line, -drive / 2 + k * step), pat))
    elif not oneway and n >= 4:         # two each way: the centre line and the lane lines
        pat = st.lane_urban if urban else st.lane_rural
        per = drive / 2 / (n // 2)
        for side in (1, -1):
            for k in range(1, n // 2):
                out.append(({**base, "m": "line_white", "kind": "lane"}, lw,
                            roadsmod.offset_polyline(line, side * k * per), pat))
    if not oneway and n >= 2 and drive >= st.min_centre_m:
        # the centre line: solid on four or more lanes, a broken one otherwise (the country's town pattern in town)
        out.append(({**base, "m": st.centre, "kind": "centre"}, lw, line,
                    None if n >= 4 else (st.centre_urban if urban else st.centre_rural)))
    if cls in MARK_EDGE_CLASSES and n >= 2:
        for side in (1, -1):
            out.append(({**base, "m": "line_white", "kind": "edge", "side": side}, st.edge,
                        roadsmod.offset_polyline(line, side * (drive / 2 - MARK_EDGE_INSET)), None))
    return out


def _mark_chunks(roadsmod, look, width, line, pattern, phase=0.0):
    """A marking's chunks: the line whole when solid, else its dashes (markings.dashes: real paint segments, so both
    the mod's DecalRoads and the viewer's baked mesh show a broken line). phase: m the line's point lies along the
    road it was cut from, so a dash's cycle carries on across a tile's edge instead of restarting there."""
    if pattern is None:
        return [roadsmod._chunk(look, width, line)]
    import markings
    return [roadsmod._chunk(look, width, piece) for piece in markings.dashes(line, pattern, phase=phase)]


def chunks(frame, tx, ty, box, elev, country=None):
    """The tile's road chunks from the external model, or None when it has none there (the OSM roads
    stand). box: the tile's own (x0, y0, x1, y1) in the frame (`roads.build_tile`'s own_box). elev(lat,
    lon) -> z, arrays in, arrays out (the ground the DecalRoad nodes take; the mod snaps them anyway).
    country: ISO code for the marking style (markings.style); the model's roads carry no painted geometry, so
    their centre / lane / edge lines and the crosswalks are generated here."""
    if not enabled():
        return None
    import roads as roadsmod         # (lazy: roads imports this module and calls chunks)
    import roadmarkings
    clip = (box[0] - roadsmod.OVERLAP, box[1] - roadsmod.OVERLAP,
            box[2] + roadsmod.OVERLAP, box[3] + roadsmod.OVERLAP)
    out = []
    covered = False
    import junctions
    corners, _jcuts, jlines = _junction_furniture(frame, box)
    for fid, cls, width, pts, lvl, lanes, oneway in _continuous_roads(frame):
        if not _bbox_hits(pts, clip):
            continue
        covered = True
        if lvl > 0.0:           # (a bridge: bridge_chunks draws its deck, not a flat ribbon on the ground under it)
            continue
        look = CLASS_LOOK.get(cls, ASPHALT)
        mcuts = jlines.get(fid, [])
        for piece in roadsmod.clip_polyline(pts, *clip):
            for c in roadsmod.split(roadsmod.densify(roadsmod.simplify(piece))):
                if len(c) < 2:
                    continue
                la, lo, _ = frame.enu_to_geodetic(c[:, 0], c[:, 1], 0.0)
                z = np.asarray(elev(la, lo), np.float64)
                line = np.column_stack((c, z))
                # the carriageway runs on through the junction (as the OSM ribbons do; the fill covers the wedges)
                out.append(roadsmod._chunk(look, width, line))
                # the painted lines of the road (the model has none of its own); the dashes' cycle carries on from
                # where this piece starts along the whole road (roadmarkings.phase: a tile's edge restarts nothing)
                for cut, _ends in junctions.apply_cuts(line, mcuts):
                    if len(cut) < 2:
                        continue                # (the markings start where the junction solver says: jlines)
                    phase = roadmarkings.phase(pts, cut[0, :2]) if len(pts) > 1 else 0.0
                    for mlook, mw, mline, pat in _marks(roadsmod, cls, width, lanes, oneway, cut,
                                                         country, float(np.mean(lo))):
                        out.extend(_mark_chunks(roadsmod, mlook, mw, mline, pat, phase))
    # the junctions: the standard solver's own asphalt fill (roads.build_tile's corners), a filled polygon
    # ("poly", "n": []: roadmesh.ribbons reads every chunk's n), the same chunk the OSM corners use.
    for c in corners:
        fill = c.get("fill")
        if fill is None:
            continue
        fill = np.asarray(fill, np.float64)
        if not _bbox_hits(fill[:, :2], clip):
            continue
        la, lo, _ = frame.enu_to_geodetic(fill[:, 0], fill[:, 1], 0.0)
        z = np.asarray(elev(la, lo), np.float64)
        out.append({"m": ASPHALT["m"], "w": 0.0, "tl": ASPHALT["tl"], "p": ASPHALT["p"], "n": [],
                    "poly": np.column_stack((fill[:, :2], z)).tolist()})
    # The junctions the solver left unfilled. Its corner needs a sidewalk on both roads (has_walk: the model's
    # one-lane/yard roads have none) and never spans the two halves of one road, so a junction whose through road
    # is split there stays open: the node sits at the crossing, a little off a merged road's centreline, and the
    # halves bend to it, leaving the ground through the wedge between them (the user's ix1432, 2026-11-27). The
    # model's own mouth ring is that junction's asphalt, so fill it where no corner did. A filled junction keeps
    # the solver's fills -- the ring would paint asphalt over its sidewalk returns.
    all_rings = _frame_junctions(frame)
    if all_rings:
        nodes = np.asarray([ring[0] for ring, _rids in all_rings], np.float64)
        filled = np.zeros(len(all_rings), bool)
        for c in corners:
            fill = c.get("fill")
            if fill is None:
                continue
            ctr = np.asarray(fill, np.float64)[:, :2].mean(axis=0)
            filled[int(np.argmin(((nodes - ctr) ** 2).sum(axis=1)))] = True
        for i, (ring, _rids) in enumerate(all_rings):
            if filled[i] or len(ring) < 4 or not _bbox_hits(ring, clip):
                continue
            la, lo, _ = frame.enu_to_geodetic(ring[:, 0], ring[:, 1], 0.0)
            z = np.asarray(elev(la, lo), np.float64)
            out.append({"m": ASPHALT["m"], "w": 0.0, "tl": ASPHALT["tl"], "p": ASPHALT["p"], "n": [],
                        "poly": np.column_stack((ring[:, :2], z)).tolist()})
    # the model's crosswalks (its `markings` array is empty, but the pedestrian routes carry the zebra crossings):
    # a band of the junctions.CROSSWALK material across the road, the OSM path's own crosswalk chunk.
    for line in _frame_crossings(frame):
        if not _bbox_hits(line, clip):
            continue
        trimmed = _trim_line(line, CROSSWALK_TRIM_M)
        if len(trimmed) < 2:
            continue
        la, lo, _ = frame.enu_to_geodetic(trimmed[:, 0], trimmed[:, 1], 0.0)
        z = np.asarray(elev(la, lo), np.float64)
        out.append(roadsmod._chunk(CROSSWALK, CROSSWALK["w"], np.column_stack((trimmed, z))))
    if out:
        log.debug("hdroads: tile %s_%s: %d chunks", tx, ty, len(out))
    return out if covered else None


def _stitch_bridge_parts(parts, tol):
    """Join the parts of one bridge whose ends meet (<= tol) into chains: [(k, xy)], for the model splits a road at
    the exporter's vertices and at junction mouths, while roads._bridge_chunks wants a whole span (a deck per short
    part puts an abutment and a parapet end at every split, and the parapets zigzag: the Sarapul bridge, the user
    2026-11-27). A chain is [(k, reversed), ...]; an isolated part, a loop and a fork stay as they are.
    parts: [(k, xy (m, 2))]."""
    n = len(parts)
    ends = [(parts[i][1][0], parts[i][1][-1]) for i in range(n)]
    raw = [dict() for _ in range(n)]        # part -> {its end (0 / 1): (the part it meets, that part's end)}
    for i in range(n):
        for ei in (0, 1):
            p = ends[i][ei]
            cand = [(j, ej) for j in range(n) if j != i for ej in (0, 1)
                    if float(np.hypot(*(p - ends[j][ej]))) <= tol]
            if len(cand) == 1:              # (an end shared by three parts is a fork: leave it alone)
                raw[i][ei] = cand[0]
    link = [dict() for _ in range(n)]       # (only a mutual match joins two parts)
    for i in range(n):
        for ei, (j, ej) in raw[i].items():
            if raw[j].get(ej) == (i, ei):
                link[i][ei] = (j, ej)

    def walk(i, entry):
        chain, used = [], set()
        while True:
            chain.append((parts[i][0], entry == 1))
            used.add(i)
            nxt = link[i].get(1 - entry)
            if nxt is None or nxt[0] in used:
                return chain, used
            i, entry = nxt

    out, seen = [], set()
    for i in range(n):
        free = [e for e in (0, 1) if e not in link[i]]
        if i in seen or not free:           # (a loop has no free end: left as parts below)
            continue
        chain, used = walk(i, free[0])
        seen |= used
        out.append(chain)
    for i in range(n):
        if i not in seen:
            out.append([(parts[i][0], False)])
    return out


def _bridge_features(frame, box):
    """The model's elevated roads near box as mapgeom.Features (the standard bridge machinery reads them:
    roads.bridge_specs / bridge_parts / _bridge_chunks): class, width and `is_bridge`, so a bridge gets the decks,
    piers and parapets of an OSM bridge. The parts of one span are stitched first (_stitch_bridge_parts). None when
    none is near."""
    import mapgeom
    reach = BRIDGE_REACH
    clip = (box[0] - reach, box[1] - reach, box[2] + reach, box[3] + reach)
    frm = _frame_roads(frame)
    by_k = {k: (cls, width, pts) for k, (_fid, cls, width, pts, lvl, _lanes, _oneway) in enumerate(frm) if lvl > 0.0}
    if not by_k:
        return None
    groups = {}                             # (class, width): the parts stitched only within their own kind
    for k, (cls, width, _pts) in by_k.items():
        groups.setdefault((cls, round(float(width), 1)), []).append(k)
    chains = []
    for (cls, _w), ks in sorted(groups.items()):
        for chain in _stitch_bridge_parts([(k, by_k[k][2]) for k in ks], BRIDGE_JOIN_M):
            if _bbox_hits(np.concatenate([by_k[k][2] for k, _r in chain]), clip):
                chains.append((cls, by_k[chain[0][0]][1], chain))
    if not chains:
        return None
    data = roads()
    coords, part_off, ring_off, coord_off = [], [0], [0], [0]
    ids, classes, widths, flags = [], [], [], []
    for cls, width, chain in sorted(chains, key=lambda c: c[2][0][0]):    # (ids ascending)
        for idx, (k, rev) in enumerate(chain):
            _fid, _c, _w, lon, lat, _lvl, _lanes, _oneway = data[k]
            seq = [(float(x), float(y)) for x, y in zip(lon, lat)]
            if rev:
                seq.reverse()
            coords.extend(seq[1:] if idx else seq)      # (the shared point once)
        coord_off.append(len(coords))
        ring_off.append(len(coord_off) - 1)
        part_off.append(len(ring_off) - 1)
        ids.append(f"hd{chain[0][0]:05d}")
        classes.append(CLASS_OSM.get(cls, "unclassified"))
        widths.append(float(width))
        flags.append((len(ids) - 1, "is_bridge"))
    n = len(ids)

    def text_rules(entries):
        f = np.array([e[0] for e in entries], np.int32)
        v = np.array([e[1] for e in entries], "<U32")
        a = np.array([e[2] if len(e) > 2 else 0.0 for e in entries], np.float32)
        b = np.array([e[3] if len(e) > 3 else 1.0 for e in entries], np.float32)
        return mapgeom.RuleTable(f, v, a, b)

    def float_rules(entries):
        f = np.array([e[0] for e in entries], np.int32)
        v = np.array([e[1] for e in entries], np.float32)
        a = np.array([e[2] if len(e) > 2 else 0.0 for e in entries], np.float32)
        b = np.array([e[3] if len(e) > 3 else 1.0 for e in entries], np.float32)
        return mapgeom.RuleTable(f, v, a, b)

    return mapgeom.Features(
        layer="roads", ids=np.array(ids), kind=np.full(n, mapgeom.LINE, np.uint8),
        part_off=np.array(part_off, np.int64), ring_off=np.array(ring_off, np.int64),
        coord_off=np.array(coord_off, np.int64), lonlat=np.array(coords, np.float64),
        attrs={"class": np.array(classes), "subtype": np.array(["road"] * n)},
        rules={"width": float_rules([(i, widths[i]) for i in range(n)]),
               "flags": text_rules(flags)})


def bridge_chunks(frame, box, elev, left_hand=False, country=None):
    """The model's bridge decks for one tile: chunks (deck surfaces, their lines, the context decks) and the piers
    (roads.pier_sites) of those decks. Real decks with parapets and girders, not the flat ribbon: the model's
    elevated roads are handed to roads.bridge_specs / _bridge_chunks as the map features they would be.
    Returns ([], []) when the model has no bridge near the tile."""
    import roads as roadsmod
    feats = _bridge_features(frame, box)
    if feats is None or len(feats) == 0:
        return [], []
    specs = roadsmod.bridge_specs(feats)
    bseen = {str(feats.ids[i]): (feats, i, specs[i]) for i in range(len(feats)) if specs[i] is not None}
    if not bseen:
        return [], []
    cells = [feats]
    ground_specs = roadsmod.road_specs(feats)
    walks = {}
    for fid, (bf, bi, _sp) in bseen.items():
        dwk = roadsmod.deck_walks(bf, bi, ground_specs, left_hand)
        if dwk:
            walks[fid] = dwk
    piers = []
    ch = roadsmod._bridge_chunks(frame, bseen, elev, box, None, cells, walks, None, None, None,
                                 left_hand=left_hand, country=country, piers_out=piers)
    return ch, piers


CUT_GAP_M = 0.45        # m the ground under a deck is lowered below it (the deck lifted off the ground: no z-fighting)
CUT_WIDTH_M = 3.0       # m past the deck's half width the cut fades out (its side slopes)
CUT_END_M = 5.0         # m from each abutment the cut fades to nothing (the deck meets the ground there)
CUT_PARAPET_M = 1.0     # m the parapets stand past the carriageway's half width


def bridge_cut(frame, box, elev, gap=CUT_GAP_M):
    """The ground under the model's bridge decks, lowered so the deck `roads._bridge_chunks` builds can be the smooth
    span its abutments alone give (roads.bridge_decks), not a profile lifted over the ground under it: a bridge over a
    hillside and a rail cutting had its deck rise over both, a roller-coaster of two humps (the Sarapul bridge, the
    user 2026-11-27). (la, lo, z) -> z: the ground under a deck `gap` below the deck within the deck's width, faded to
    nothing at the deck's ends (the abutments, where the deck meets the ground the road goes on from) and edges; ground
    already below a deck (a valley, the rail cutting) is kept. The terrain block and the road tile apply the same cut,
    so the deck (clamped to the ground under it by _bridge_chunks) is no longer lifted by the ground: it stays the
    straight span. Returns the ground untouched when no deck is near (the OSM tiles' ground is the same as before)."""
    import roads as roadsmod
    bb = _model_lonlat_box()
    if bb is None:
        return _no_cut
    la, lo, _ = frame.enu_to_geodetic(np.array([box[0], box[2], box[0], box[2]]),
                                      np.array([box[1], box[1], box[3], box[3]]), np.zeros(4))
    pad = 0.01                  # (~1 km: the model's own roads' reach past a block's edge is 400 m)
    if (float(np.max(la)) < bb[1] - pad or float(np.min(la)) > bb[3] + pad
            or float(np.max(lo)) < bb[0] - pad or float(np.min(lo)) > bb[2] + pad):
        return _no_cut
    feats = _bridge_features(frame, box)
    if feats is None or len(feats) == 0:
        return _no_cut
    specs = roadsmod.bridge_specs(feats)
    bseen = {str(feats.ids[i]): (feats, i, specs[i]) for i in range(len(feats)) if specs[i] is not None}
    decks = []
    for _fid, spec, xy, z, _lon in roadsmod.bridge_decks(frame, bseen, elev):
        if xy is None or len(xy) < 2 or not np.isfinite(z).all():
            continue
        decks.append((np.asarray(xy, np.float64), np.asarray(z, np.float64),
                      max(1.0, float(spec.width) / 2.0) + CUT_PARAPET_M))
    if not decks:
        return _no_cut
    return _DeckCut(frame, decks, float(gap))


def _no_cut(la, lo, z):
    """bridge_cut's no-op (no deck near: the ground is returned untouched)."""
    return z


class _DeckCut:
    """bridge_cut's cut function: the ground within a deck's footprint lowered to CUT_GAP_M below the deck's own
    height there, faded out at the abutments (CUT_END_M) and past the half width (CUT_WIDTH_M). Vectorised: a block's
    grid is sampled in chunks, so the cut is computed only for the samples in the decks' padded lat/lon boxes (the rest
    of a block is one cheap pair of comparisons)."""

    def __init__(self, frame, decks, gap):
        self.frame, self.gap = frame, float(gap)
        self.segs = []                  # (x0, y0, x1, y1, z0, z1, len, arc0, total, half) per deck
        la0 = lo0 = np.inf
        la1 = lo1 = -np.inf
        for xy, z, half in decks:
            dxy = np.diff(xy, axis=0)
            seg = np.hypot(dxy[:, 0], dxy[:, 1])
            ok = seg > 1e-6
            if not ok.any():
                continue
            arc = np.r_[0.0, np.cumsum(seg[ok])]
            self.segs.append((xy[:-1, 0][ok], xy[:-1, 1][ok], xy[1:, 0][ok], xy[1:, 1][ok],
                              z[:-1][ok], z[1:][ok], seg[ok], arc[:-1], float(arc[-1]), float(half)))
            la, lo, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], 0.0)
            pad = float(half) + CUT_WIDTH_M + CUT_END_M + 2.0
            dla = pad / 110540.0
            dlo = pad / (111320.0 * max(abs(float(np.cos(np.radians(np.mean(la))))), 0.02))
            la0 = min(la0, float(np.min(la)) - dla)
            lo0 = min(lo0, float(np.min(lo)) - dlo)
            la1 = max(la1, float(np.max(la)) + dla)
            lo1 = max(lo1, float(np.max(lo)) + dlo)
        self.box = (la0, lo0, la1, lo1) if self.segs else None

    def __call__(self, la, lo, z):
        if self.box is None:
            return z
        zf = np.asarray(z, np.float64)
        LA, LO = np.broadcast_arrays(np.asarray(la, np.float64), np.asarray(lo, np.float64))
        if zf.shape != LA.shape:            # (not the ground the grid sampled: leave it alone)
            return z
        flat_la, flat_lo = LA.ravel(), LO.ravel()
        mask = ((flat_la >= self.box[0]) & (flat_la <= self.box[2]) &
                (flat_lo >= self.box[1]) & (flat_lo <= self.box[3]))
        if not mask.any():
            return z
        px, py, _ = self.frame.geodetic_to_enu(flat_la[mask], flat_lo[mask], 0.0)
        tgt = zf.ravel()[mask].copy()
        for x0, y0, x1, y1, z0, z1, L, arc0, total, half in self.segs:
            best = np.full(px.shape, np.inf)
            bz = np.zeros(px.shape)
            bs = np.zeros(px.shape)
            for j in range(len(L)):
                dx, dy = x1[j] - x0[j], y1[j] - y0[j]
                t = ((px - x0[j]) * dx + (py - y0[j]) * dy) / (L[j] * L[j])
                np.clip(t, 0.0, 1.0, out=t)
                qx, qy = x0[j] + t * dx, y0[j] + t * dy
                d2 = (px - qx) ** 2 + (py - qy) ** 2
                m = d2 < best
                if not m.any():
                    continue
                best[m] = d2[m]
                bz[m] = z0[j] + t[m] * (z1[j] - z0[j])
                bs[m] = arc0[j] + t[m] * L[j]
            d = np.sqrt(best)
            w = 1.0 - np.clip((d - half) / CUT_WIDTH_M, 0.0, 1.0)              # 1 under the deck, 0 past its slope
            we = np.minimum(np.clip(bs / CUT_END_M, 0.0, 1.0),               # 0 at the abutments, 1 between
                            np.clip((total - bs) / CUT_END_M, 0.0, 1.0))
            cut = np.isfinite(best) & (w > 0.0) & (we > 0.0)
            if not cut.any():
                continue
            tgt[cut] = np.minimum(tgt[cut], bz[cut] - self.gap * w[cut] * we[cut])
        out = zf.ravel().copy()
        out[mask] = tgt
        return out.reshape(zf.shape)


class _DeckCutDem:
    """dem.Dem with sample() lowered under the model's bridge decks (bridge_cut): a far tile's rendered near ground
    goes through it, as the terrain block's does, so the deck has no hump of the hill under it."""

    def __init__(self, dem, cut):
        self._dem, self._cut = dem, cut

    def sample(self, lat, lon, zoom, progress=None):
        base = self._dem.sample(lat, lon, zoom, progress) if progress is not None else self._dem.sample(lat, lon, zoom)
        return self._cut(lat, lon, base)

    def __getattr__(self, name):
        return getattr(self._dem, name)


def deck_cut_dem(dem, frame, box, elev):
    """The dem with the ground under the model's bridge decks lowered (bridge_cut) for a far tile; `dem` itself when
    the model is off or no deck is near. The rendered near ground then matches the terrain block and the deck of the
    road tile (without it the far tiles held the bridge's ridge over the deck: the Sarapul bridge, the user
    2026-11-27)."""
    if not enabled():
        return dem
    cut = bridge_cut(frame, box, elev)
    return dem if cut is _no_cut else _DeckCutDem(dem, cut)


def walks(frame, box, elev, out, skin_margin=0.0):
    """The sidewalk runs along the model's streets for one tile, appended to out (roads.build_tile's walks: the
    one the sidewalk mesh, sidewalks.py, is built from): each street's two walks, their centrelines offset from
    the road's edge by WALK_W / 2, so the curb stands on the carriageway's edge (sidewalks.run_geometry). The
    model has no sidewalks of its own, so a tile it covers would otherwise be built bare: this is the sidewalks
    `roads.build_tile` makes from OpenStreetMap, cut where the standard junction solver (`junctions.find`) puts a
    junction's mouths (`jcuts`) and joined by its corner returns.
    box: the tile's own (x0, y0, x1, y1) in the frame; skin_margin: a geotile's (roads.build_tile's, the runs
    reach past its box so the skin clips them at the tile's quad). Returns how many runs were added."""
    import roads as roadsmod
    import junctions
    x0, y0, x1, y1 = box
    cut = (x0 - skin_margin, y0 - skin_margin, x1 + skin_margin, y1 + skin_margin)

    def on_edge(p):                 # (an end on the tile's edge goes on in the next tile: no end face there)
        return (p[0] <= cut[0] + 1e-6 or p[0] >= cut[2] - 1e-6
                or p[1] <= cut[1] + 1e-6 or p[1] >= cut[3] - 1e-6)

    corners, jcuts, _jlines = _junction_furniture(frame, box)
    n = 0
    for fid, cls, width, pts, lvl, _lanes, _oneway in _continuous_roads(frame):
        if lvl > 0.0 or cls not in WALK_CLASSES:      # (no sidewalk run at the ground under a deck)
            continue
        for piece in roadsmod.clip_polyline(pts, *cut):
            piece = roadsmod.densify(roadsmod.simplify(piece))
            if len(piece) < 2:
                continue
            la, lo, _ = frame.enu_to_geodetic(piece[:, 0], piece[:, 1], 0.0)
            z = np.asarray(elev(la, lo), np.float64)
            line = np.column_stack((piece, z))
            for side in (1, -1):
                for run_line, (j0, j1) in junctions.apply_cuts(line, jcuts.get((fid, side), [])):
                    if len(run_line) < 2:
                        continue
                    run = roadsmod.offset_polyline(run_line, side * (width / 2 + WALK_W / 2))
                    if len(run) < 2:
                        continue
                    # (an end cut at a junction is joined by the corner return: no end face there)
                    out.append({"pts": run, "side": side, "w": WALK_W, "ramps": [], "median": False,
                                "caps": (not j0 and not on_edge(run[0]), not j1 and not on_edge(run[-1])),
                                "fid": f"hd{cls}"})
                    n += 1
    nc = 0
    for c in corners:               # (the solver's own corner returns, the OSM path's curb pieces)
        arc = np.asarray(c.get("arc"), np.float64)
        if arc.ndim != 2 or len(arc) < 2 or not _bbox_hits(arc[:, :2], cut):
            continue
        out.append({"corner": {"arc": arc,
                               "outer": np.asarray(c.get("outer"), np.float64).reshape(-1, 3),
                               "inward": np.asarray(c.get("inward"), np.float64).reshape(-1, 2),
                               "ramps": list(c.get("ramps") or ())},
                    "w": WALK_W})
        nc += 1
    if n or nc:
        log.debug("hdroads: walks at (%.1f, %.1f): %d runs, %d corners", box[0], box[1], n, nc)
    return n + nc


# --- the tiles as files (a hand-run export of the model in the mod's own format) --------------------------------
TILE = 256.0            # m, as roads.py (the mod's anchor tiles)


def snap_anchor(lat, lon):
    """geodesy.lua snapAnchor: the anchor lattice the mod's frames sit on (so the tiles line up)."""
    if abs(lat) > 85.0:
        return lat, lon
    snap = 0.01
    lat = dmath.floor(lat / snap + 0.5) * snap
    c = dmath.cos(dmath.radians(lat))
    k = 1
    while c * k * 2 <= 1.0 + 1e-12 and k < 128:
        k *= 2
    step = snap * k
    lon = dmath.floor(lon / step + 0.5) * step
    if lon >= 180.0:
        lon -= 360.0
    elif lon < -180.0:
        lon += 360.0
    return round(lat, 6), round(lon, 6)


def write_tiles(path, out_dir, lat=None, lon=None):
    """Write the model's roads as the mod's road tiles (`roads_<tx>_<ty>.json`, {"v", "chunks"}) in the
    anchor frame, plus a manifest. A hand-run export: the served path is roads.build_tile (BNE_HD_ROADS).
    lat / lon: the anchor (default: the snap of the model's middle). Returns the manifest."""
    import geodesy
    import roads as roadsmod
    global PATH, _roads, _model, _model_read, _crossings
    PATH = path
    _roads = _load(path)
    _model, _model_read = None, False        # (the junctions read afresh: PATH changed)
    _crossings = None                        # (the crosswalks too)
    _frames.clear()
    _cont_frames.clear()
    _furn_frames.clear()
    _jframes.clear()
    _cross_frames.clear()
    data = _roads
    if not data:
        raise SystemExit(f"no hd_road features in {path}")
    if lat is None or lon is None:
        lat = float(np.mean(np.concatenate([r[3] for r in data])))
        lon = float(np.mean(np.concatenate([r[2] for r in data])))
    lat, lon = snap_anchor(lat, lon)        # (the anchor lattice: pass the place, as the viewer does)
    frame = geodesy.EnuFrame(lat, lon)
    os.makedirs(out_dir, exist_ok=True)
    xs, ys = [], []
    for _fid, _cls_, _w, lo, la, _lvl, _lanes, _oneway in data:
        e, n, _ = frame.geodetic_to_enu(la, lo, 0.0)
        xs.append(np.asarray(e, np.float64))
        ys.append(np.asarray(n, np.float64))
    tx0, tx1 = int(np.floor(min(x.min() for x in xs) / TILE)), int(np.floor(max(x.max() for x in xs) / TILE))
    ty0, ty1 = int(np.floor(min(y.min() for y in ys) / TILE)), int(np.floor(max(y.max() for y in ys) / TILE))
    zero = lambda la, lo: np.zeros(np.shape(la))     # noqa: E731  (the standalone export has no DEM)
    tiles, features = [], 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            box = roadsmod.tile_bbox(tx, ty)
            cs = chunks(frame, tx, ty, box, zero) or []
            cs += [c for c in bridge_chunks(frame, box, zero)[0] if not c.get("ctx")]   # (decks, not the context)
            if not cs:
                continue
            features += len(cs)
            with open(os.path.join(out_dir, f"roads_{tx}_{ty}.json"), "w", encoding="utf-8") as f:
                json.dump({"v": 1, "chunks": cs}, f, separators=(",", ":"))
            tiles.append(f"{tx}_{ty}")
    manifest = {"source": os.path.abspath(path), "anchor": [lat, lon], "tile": TILE,
                "tiles": tiles, "chunks": features, "class_width": CLASS_WIDTH,
                "class_look": {str(k): v for k, v in CLASS_LOOK.items()},
                "note": "roads_<tx>_<ty>.json in the anchor's ENU frame; z is 0 (the mod snaps nodes to the ground); "
                        "a `poly` chunk (a junction fill) carries no nodes and belongs to the road mesh only"}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(description="Export a class-based HD road GeoJSON as the mod's road tiles.")
    ap.add_argument("--roads", default=PATH, help="the hd_road GeoJSON (or $BNE_HD_ROADS)")
    ap.add_argument("--out", default=os.path.join("_data", "hd-roads"))
    ap.add_argument("--anchor", help="lat,lon (default: the snap of the model's middle)")
    a = ap.parse_args(argv)
    if not a.roads:
        raise SystemExit("no --roads and $BNE_HD_ROADS is empty")
    lat = lon = None
    if a.anchor:
        lat, lon = (float(v) for v in a.anchor.split(","))
    m = write_tiles(a.roads, a.out, lat, lon)
    print(f"{len(m['tiles'])} tiles, {m['chunks']} chunks, anchor {m['anchor']} -> {a.out}")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    _main(sys.argv[1:])
