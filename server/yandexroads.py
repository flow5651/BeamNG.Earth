"""Roads (and their sidewalks and stairs) from the project's own map-data server, in place of Overture's
transportation theme and OpenStreetMap's tags (the user: "яндекс дороги ... с нашего сервера", "просто поменять
ссылку в beamngearth на наш сервер").

The mod talks to our server only — it does not know which upstream source produced a road, a sidewalk or a stair.
The beamng research project's src/server (routes/providers.mjs) serves its neutral, already-merged stream as OSM
XML, one z14 tile at a time:

    GET <BNE_MAP_SERVER>/tile/<z>/<x>/<y>.osm

BNE_MAP_SERVER is the server's base, e.g. http://127.0.0.1:8787 (a plain base gets `/api/default`, the neutral
stream the render itself sees; `BNE_YANDEX_ROADS` is still read as the old name). The mod asks for no particular
provider: whatever the server put in the neutral stream — carriageways, sidewalks, stairs — comes out as ordinary
OSM ways. A way's `highway` is the functional class (motorway ... service), a sidewalk is `highway=footway` +
`footway=sidewalk`, stairs `highway=steps`; oneway/width/name/layer/bridge/tunnel come with it. The way id is stable
per feature (source:sourceId), so a road crossing a cell edge is one road in both cells.

This module parses that XML into the roads layer's Features — the same class/subclass/name/oneway/width/level the
Overture rows carry — so everything downstream (roads.build_tile, grading, parking, sitesground) is unchanged. Only
the roads layer comes from here: buildings, land use and water stay as they are. Off unless BNE_MAP_SERVER (or the
legacy BNE_YANDEX_ROADS) names the server; elsewhere Overture + OSM remain the source."""

import os
import re
import threading
import xml.etree.ElementTree as ET
from urllib.parse import urlsplit

import numpy as np

import mapgeom as mg

def _base_from_env():
    """The server's base from BNE_MAP_SERVER (legacy: BNE_YANDEX_ROADS). A bare base gets the neutral stream
    `/api/default`, so the mod never picks a provider; an explicit `/api/<name>` is kept as given."""
    raw = (os.environ.get("BNE_MAP_SERVER") or os.environ.get("BNE_YANDEX_ROADS") or "").strip().rstrip("/")
    if raw and "/api/" not in raw:
        raw += "/api/default"
    return raw


BASE = _base_from_env()
ON = bool(BASE)
RELEASE = "yandex-2"        # bump when the mapping below or the server's output changes (the cache folder is per release)
PROVENANCE = {
    "id": "yandex:transportation",
    "name": "The project's own map-data server (road model)",
    "release": RELEASE,
    "attribution": "© Yandex",
    "licence": "Yandex Maps terms of use",
    "url": BASE or "https://yandex.ru/maps",
}

# OSM highway values a road model's ways carry (research: core/convert/osm.mjs). earthd builds the drive classes
# (roads.STYLE's motorway ... service) and, from this source only, the walkways (footway, path, steps, pedestrian:
# roads.STYLE's footway/path/steps/pedestrian, _spec_inputs keeps them to src_dataset "yandex"). The rest (cycleway,
# bridleway, ...) it passes through as their class, left out downstream as Overture's.
HIGHWAYS = frozenset((
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
    "living_street", "service", "track", "pedestrian", "footway", "path", "steps", "cycleway",
    "bridleway", "busway", "raceway",
))


def _num(v):
    """A leading number of a tag value ("7 m" / "23'" -> 7 / 23), or None."""
    if v is None:
        return None
    m = re.match(r"^-?\d+(?:\.\d+)?", str(v).strip())
    return float(m.group()) if m else None


def parse(body):
    """(nodes {id: (lon, lat)}, ways [{"id", "tags", "refs"}]) of an OSM XML body, ways in id order (mapgeom wants
    sorted ids; the server's ids are stable and negative)."""
    root = ET.fromstring(body)
    nodes = {}
    ways = []
    for el in root:
        if el.tag == "node":
            nodes[int(el.get("id"))] = (float(el.get("lon")), float(el.get("lat")))
        elif el.tag == "way":
            tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
            refs = [int(nd.get("ref")) for nd in el.findall("nd")]
            ways.append({"id": int(el.get("id")), "tags": tags, "refs": refs})
    ways.sort(key=lambda w: w["id"])
    return nodes, ways


def road_class(tags):
    """(class, subclass) of a way's tags, or (None, None) when it is no road for the roads layer: `*_link` -> the
    base class with subclass "link"; `service=parking_aisle` / a sidewalk keep their subclass; a walkway
    (footway, steps, path, pedestrian) is its own class, built from this source only (roads.WALK_CLASSES)."""
    hw = str(tags.get("highway") or "").strip().lower()
    sub = None
    if hw.endswith("_link"):
        hw, sub = hw[:-5], "link"
    if hw not in HIGHWAYS:
        return None, None
    if hw == "service" and tags.get("service"):
        sub = str(tags["service"])
    if hw == "footway" and str(tags.get("footway") or "").strip().lower() == "sidewalk":
        sub = "sidewalk"
    return hw, sub


def _flag(tags):
    if str(tags.get("bridge") or "") == "yes":
        return "is_bridge"
    if str(tags.get("tunnel") or "") == "yes":
        return "is_tunnel"
    return None


def _fid(way_id):
    """The feature id of a way: the way id itself (stable per feature, source:sourceId on the server side), prefixed
    so it cannot collide with Overture's GERS ids."""
    return f"yandex:{way_id}"


def features(key, nodes, ways):
    """The roads Features of one OSM tile: one line per road way, with the class/subclass/name/oneway/width/level the
    roads layer's spec kernels read (roads._spec_inputs) plus the OSM tags (osm_highway, osm_oneway, osm_sidewalk,
    osm_surface, osm_lanes). `own`/`clipped` are left to MapData (the cell that owns the feature's centre builds it).
    The features are sorted by id (mapgeom.Features.index reads them by bisection)."""
    rows = []
    for w in ways:
        cls, sub = road_class(w["tags"])
        if cls is None:
            continue
        coords = [nodes[r] for r in w["refs"] if r in nodes]
        if len(coords) < 2:
            continue
        rows.append((w, cls, sub, np.array(coords, np.float64)))
    rows.sort(key=lambda r: _fid(r[0]["id"]))
    n = len(rows)
    ids = mg.text_column([_fid(r[0]["id"]) for r in rows])
    kind = np.full(n, mg.LINE, np.uint8)
    part_off = np.arange(n + 1, dtype=np.int64)
    ring_off = np.arange(n + 1, dtype=np.int64)
    counts = np.array([len(r[3]) for r in rows], np.int64)
    coord_off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    lonlat = np.vstack([r[3] for r in rows]) if n else np.zeros((0, 2), np.float64)
    centre = lambda axis: [float((r[3][:, axis].min() + r[3][:, axis].max()) / 2.0) for r in rows]
    attrs = {
        "class": mg.text_column([r[1] for r in rows]),
        "subtype": mg.text_column(["road"] * n),
        "name": mg.text_column([r[0]["tags"].get("name") for r in rows]),
        "src_dataset": mg.text_column(["yandex"] * n),
        "src_record": mg.text_column([str(r[0]["id"]) for r in rows]),
        "osm_highway": mg.text_column([r[0]["tags"].get("highway") for r in rows]),
        "osm_oneway": mg.text_column([r[0]["tags"].get("oneway") for r in rows]),
        "osm_sidewalk": mg.text_column([r[0]["tags"].get("sidewalk") for r in rows]),
        "osm_surface": mg.text_column([r[0]["tags"].get("surface") for r in rows]),
        "osm_lanes": mg.float_column([_num(r[0]["tags"].get("lanes")) for r in rows]),
        "cx": mg.float_column(centre(0)),
        "cy": mg.float_column(centre(1)),
    }
    flags, level, oneway, width, subclass = [], [], [], [], []
    for i, (w, _cls, sub, _xy) in enumerate(rows):
        t = w["tags"]
        if (f := _flag(t)) is not None:
            flags.append((i, f, None))
        if (lv := _num(t.get("layer"))) and lv != 0.0:
            level.append((i, float(lv), None))
        ow = str(t.get("oneway") or "").strip().lower()
        if ow in ("yes", "1", "true"):
            oneway.append((i, 1.0, None))
        elif ow == "-1":
            oneway.append((i, -1.0, None))
        if (wd := _num(t.get("width"))) is not None:
            width.append((i, float(wd), None))
        if sub:
            subclass.append((i, sub, None))
    rules = {}
    for name, rows_, vkind in (("flags", flags, "text"), ("level", level, "float"), ("oneway", oneway, "float"),
                               ("width", width, "float"), ("subclass", subclass, "text")):
        if rows_:
            rules[name] = mg.rule_table(rows_, vkind)
    return mg.Features("roads", ids, kind, part_off, ring_off, coord_off, lonlat, None, None, None, attrs, rules)


class Reader:
    """The server's roads tiles: one small OSM XML read a cell on demand, kept on disk per cell and release."""

    DIR = "yandexroads"

    def __init__(self, raw_dir, fetcher, base=BASE):
        self.raw_dir, self.fetcher, self.base = raw_dir, fetcher, base.rstrip("/")

    def url(self, key):
        return f"{self.base}/tile/{key.z}/{key.x}/{key.y}.osm"

    def path(self, key):
        return os.path.join(self.raw_dir, self.DIR, f"v{RELEASE}", str(key.z), str(key.x), f"{key.y}.osm")

    def body(self, key, kind="demand"):
        """The cell's OSM XML: from disk, else one request. The server answers a tile for every cell it covers; a cell
        with no roads answers an empty <osm>, kept too (not asked again)."""
        p = self.path(key)
        try:
            with open(p, "rb") as f:
                return f.read()
        except FileNotFoundError:
            pass
        if self.fetcher is None:
            raise RuntimeError("yandexroads: no fetcher")
        body = self.fetcher.get(self.url(key), kind=kind).body
        tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(tmp, "wb") as f:
            f.write(body)
        os.replace(tmp, p)
        return body

    def query(self, key, kind="demand"):
        """The cell's roads as the roads layer's Features (mapdata._build)."""
        nodes, ways = parse(self.body(key, kind))
        return features(key, nodes, ways)


def register_policy():
    """A permissive policy for the configured server host (a host of our own, not a third party's): the map's cells
    ask it a tile each, ahead of the player. Registered once, lazily (netfetch's POLICIES is module state)."""
    import netfetch
    host = urlsplit(BASE).hostname if BASE else ""
    if host and host not in netfetch.POLICIES:
        netfetch.POLICIES[host] = netfetch.HostPolicy(
            rate=50.0, burst=200.0, max_conc=8, daily_budget=None, allow_prefetch=True, offline_ok=True,
            miss_ttl=None, timeout=120.0, **netfetch.TILE_HOST)
