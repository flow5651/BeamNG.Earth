"""The vector map data (roads, buildings, water, land use) from the project's own map-data server, in place of
Overture's themes and OpenStreetMap's tags (the user: "яндекс дороги ... с нашего сервера", "все данные должны
идти с нашего сервера в osm формате Здания, земля, вода, landcover").

The mod talks to our server only — it does not know which upstream source produced a road, a building, a water
body or a patch of land. The beamng research project's src/server (routes/providers.mjs, core/convert/osm.mjs)
serves its neutral, already-merged stream as OSM XML, one tile at a time:

    GET <BNE_MAP_SERVER>/tile/<z>/<x>/<y>.osm

BNE_MAP_SERVER is the server's base, e.g. http://127.0.0.1:8787/api/2gis (a plain base gets `/api/2gis`, the 2GIS
provider of our server, so the map data is 2GIS and not the merged Yandex/OSM stream; `BNE_YANDEX_ROADS` is still read
as the old name). One cell's tile(s) are parsed
into the Features of the layers (LAYERS). The server's y is the ELLIPSOIDAL Mercator (EPSG:3395,
beamng src/core/mercator.mjs), the mod's cell y the spherical one (mapcells): server_tiles() asks the rows over
the cell's ground, not <cell.y> (a ~15-row / 20 km shift at the game's latitudes — the wrong row would give an
empty cell, every feature there owned by another one):

    roads      highway=* carriageways, sidewalks (footway=sidewalk), stairs (steps), walkways (path/pedestrian)
    buildings  building=* (a closed way), with height / building:levels where the server knows them
    water      natural=water (polygons); waterway lines are left out (the layer holds areas)
    land_use   leisure=park, natural=wood/scrub/... , landuse=*, place=square, amenity=parking (areas)

A way's `highway` is the road's functional class, a sidewalk is `highway=footway` + `footway=sidewalk`, stairs
`highway=steps`; oneway/width/name/layer/bridge/tunnel come with it. The way id is stable per feature
(source:sourceId), so a feature crossing a tile edge is one feature in both tiles. The polygon layers are clipped
to the cell (mapdata._build_yandex), so every cell owns its piece of an area that spans several of them. Area ways
carry the neutral `area_type` tag (the provider's area semantics), so the material group is chosen without the
provider's sublayer names.

Tagged nodes are kept too: a `prop`/`instance` node carries `3d_model`, `3d_rot` (radians), `3d_scale` and
`3d_spin`, which Reader.points() turns into the point objects streamed to the road tiles (pointobjects.py).

Where our server has no feature of a layer in a cell, mapdata._build falls back to Overture + OSM for that layer
("догружать по тайлам"): a gap in our stream (a rural cell, an upstream outage) never leaves the world empty.
Off everywhere unless BNE_MAP_SERVER (or the legacy BNE_YANDEX_ROADS) names the server; elsewhere Overture + OSM
remain the source. The land cover raster (worldcover) stays as it is: it is a raster, not something an OSM tile
carries."""

import json
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from urllib.parse import urlsplit

import numpy as np

import mapgeom as mg


def _base_from_env():
    """The server's base from BNE_MAP_SERVER (legacy: BNE_YANDEX_ROADS). A bare base gets the 2GIS provider
    `/api/2gis` (the map data is 2GIS, not the merged Yandex/OSM stream); an explicit `/api/<name>` is kept as given."""
    raw = (os.environ.get("BNE_MAP_SERVER") or os.environ.get("BNE_YANDEX_ROADS") or "").strip().rstrip("/")
    if raw and "/api/" not in raw:
        raw += "/api/2gis"
    return raw


BASE = _base_from_env()
ON = bool(BASE)
RELEASE = "2gis-11"         # bump when the mapping below or the server's output changes (the cache folder is per release;
                            # 4: the provenance records now carry the datasets mapdata._cell_collect merges on;
                            # 5: the server's node ids are hashes of the coordinates (no cross-tile vertex mix-ups);
                            # 6: unique way ids (a building's contour line no longer replaces its polygon, which
                            #    left half the houses missing in the viewer);
                            # 8: the server's .osm export is the full stream (no LOD): at cell zoom 14 its
                            #    merged tile had dropped every building (and other detail), so cells fell
                            #    back to Overture);
                            # 9: area_type on land use ways and 3d_model/3d_rot/3d_scale/3d_spin point nodes
                            #    (the area material groups and point objects stream in the tiles);
                            # 10 (2gis-2): the stream is the server's 2GIS provider (/api/2gis), not the
                            #    merged Yandex/OSM stream; buildings read z15 tiles (2GIS z14 has none);
                            #    rows tag src_dataset "2gis" (no Overture/OSM fallback for roads/sidewalks));
                            # 11 (2gis-3): the server's .osm stream skips the 2GIS Immersive_* park
                            #    layers and roads/paths inside them (our scene overlay draws those);
                            # 12 (2gis-4): at map zoom z14 the server takes those park polygons from
                            #    z15 (2GIS has no Immersive_* layers at z14), so roads inside a park
                            #    no longer leak into earthd's map cells;
                            # 13 (2gis-5): Parking_area polygons inside a park are skipped too (the
                            #    scene draws Immersive_park_polygon_road + its markings; earthd was
                            #    adding a second amenity=parking asphalt with its own stalls);
                            # 14 (2gis-6): Overture infrastructure parking inside a 2GIS park dropped by
                            #    mapdata (its stalls/asphalt painted over the park's own);
                            # 15 (2gis-7): the server's z14 .osm stream now carries the z15 Pedestrian_road*
                            #    walkways (sidewalks/stairs/bridges: 2GIS z14 has none), walk widths, and
                            #    park_footpath as highway=path (not detached sidewalk fragments).
                            # 16 (2gis-8): regular 2GIS area layers (Pedestrian_quarter, Flowerbed_quarter,
                            #    Internal_*) inside an Immersive_* park are skipped too (the .osm stream and
                            #    mapdata's land_use filter over the park footprint): earthd was paving the
                            #    whole park as a huge plaza and painting flowerbeds over the scene's
                            #    immersive park surfaces.
                            # 17 (2gis-9): only the ordinary 2GIS paved areas (Pedestrian_quarter squares) are
                            #    skipped; flowerbeds/lawns stay (grass in the park). mapdata adds the
                            #    Immersive_park_polygon_* surfaces to land_use (paths/plazas as paving_stones,
                            #    roads/bike as asphalt, sand as beach, playgrounds as flowerbeds), so earthd
                            #    draws the park's own realistic paths, lawns and sand (areaground/areamesh).
                            # 18 (2gis-10): the park surfaces keep subtype "land_use" (not a pedestrian plaza:
                            #    surface.paint_plazas no longer paints them into the 1 m mask/photo as flat
                            #    slabs; the textured areas mesh draws the paved ones), the Immersive road
                            #    polygons are no longer turned into flat asphalt (earthd builds the streets and
                            #    parking lots from the road/parking features inside the park), and the park
                            #    polygons are de-duplicated across the cell's tiles.
                            # 19 (2gis-11): sidewalks along the park's streets (Pedestrian_road footway inside
                            #    the Immersive road polygons) stay in the OSM stream too — only the park's own
                            #    paths (walk: path) are left to the Immersive surfaces.
# The layers this source serves (the vector layers it can fill); landcover/canopy stay rasters from their own sources.
LAYERS = ("roads", "buildings", "water", "land_use")

PROVENANCE = {
    "id": "2gis:map-data",
    "name": "The project's own 2GIS map-data stream (roads, buildings, water, land use)",
    "release": RELEASE,
    "attribution": "© 2GIS",
    "licence": "2GIS Terms of Use",
    "url": BASE or "https://2gis.ru",
}


def provenance(features):
    """The provenance record of one layer's Features (overture.sources_provenance's shape). The `datasets` key is
    what mapdata._cell_collect merges on when several layers share the id — and the four layers here DO share it
    (`2gis:map-data`), so a missing datasets would raise there and take the whole cell down (that is exactly how
    the map stopped loading when the bridge first ran for real)."""
    rec = dict(PROVENANCE)
    rec["datasets"] = [{"dataset": "2gis", "license": PROVENANCE["licence"], "features": int(features)}]
    return rec

# OSM highway values a road model's ways carry (research: core/convert/osm.mjs). earthd builds the drive classes
# (roads.STYLE's motorway ... service) and, from this source only, the walkways (footway, path, steps, pedestrian:
# roads.STYLE's footway/path/steps/pedestrian, _spec_inputs keeps them to src_dataset "2gis"/legacy "yandex"). The rest (cycleway,
# bridleway, ...) it passes through as their class, left out downstream as Overture's.
HIGHWAYS = frozenset((
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
    "living_street", "service", "track", "pedestrian", "footway", "path", "steps", "cycleway",
    "bridleway", "busway", "raceway",
))

# natural=* land values the land_use layer keeps as areas (the server maps the 2GIS areas' areaType to them).
LAND_NATURAL = frozenset(("wood", "scrub", "heath", "grassland", "sand", "rock", "shingle", "beach", "wetland",
                          "bare_ground", "fell", "moor", "glacier"))


def _num(v):
    """A leading number of a tag value ("7 m" / "23'" -> 7 / 23), or None."""
    if v is None:
        return None
    m = re.match(r"^-?\d+(?:\.\d+)?", str(v).strip())
    return float(m.group()) if m else None


def _parse_all(body):
    """(nodes {id: (lon, lat)}, ways [...], points [{"id", "lon", "lat", "tags"}]) of an OSM XML body, ways in id
    order (mapgeom wants sorted ids; the server's ids are stable and negative). Only nodes carrying tags are kept
    as points (the road/area vertices have none)."""
    root = ET.fromstring(body)
    nodes = {}
    ways = []
    points = {}
    for el in root:
        if el.tag == "node":
            nid = int(el.get("id"))
            lon, lat = float(el.get("lon")), float(el.get("lat"))
            nodes[nid] = (lon, lat)
            tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
            if tags:
                points[nid] = {"id": nid, "lon": lon, "lat": lat, "tags": tags}
        elif el.tag == "way":
            tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
            refs = [int(nd.get("ref")) for nd in el.findall("nd")]
            ways.append({"id": int(el.get("id")), "tags": tags, "refs": refs})
    ways.sort(key=lambda w: w["id"])
    return nodes, ways, [points[k] for k in sorted(points)]


def parse(body):
    """(nodes {id: (lon, lat)}, ways [{"id", "tags", "refs"}]) of an OSM XML body, ways in id order (mapgeom wants
    sorted ids; the server's ids are stable and negative)."""
    nodes, ways, _points = _parse_all(body)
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
        if any(r not in nodes for r in w["refs"]):
            continue                # (a lost node: skip the way, rather than bridge the gap into a stray segment)
        coords = [nodes[r] for r in w["refs"]]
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
        "src_dataset": mg.text_column(["2gis"] * n),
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


# --- the polygon layers (buildings, water, land use) -----------------------------------------------
# The columns each layer's Features carry, the same as Overture's rows (overture.LAYERS): everything downstream
# (buildings.py, surface.py, areaprops.py) reads them unchanged. Missing tags -> None ("" / NaN).
_COLUMNS = {
    "buildings": {
        "text": ("subtype", "class", "name", "src_dataset", "src_record", "roof_shape", "roof_orientation",
                 "roof_material", "roof_color", "facade_material", "facade_color", "height_src"),
        "float": ("height", "min_height", "num_floors", "num_floors_underground", "min_floor", "level",
                  "roof_height", "roof_direction"),
        "bool": ("is_underground", "has_parts"),
    },
    "water": {
        "text": ("subtype", "class", "name", "src_dataset", "src_record", "tags"),
        "float": ("level",),
        "bool": ("is_salt", "is_intermittent"),
    },
    "land_use": {
        "text": ("subtype", "class", "name", "src_dataset", "src_record", "surface", "area_type", "tags"),
        "float": ("level", "elevation"),
        "bool": (),
    },
}


def _ring(nodes, refs):
    """The closed ring of a way's refs (lon, lat), or None when it is not a polygon (a missing node, fewer than
    three distinct vertices). The server's areas come closed (first vertex repeated); a way read as open is closed
    here, so a clipped piece still comes out a polygon."""
    if any(r not in nodes for r in refs):
        return None                 # (a lost node: no ring, rather than one bridged across the gap)
    coords = [nodes[r] for r in refs]
    if len(coords) < 3:
        return None
    ring = np.array(coords, np.float64)
    if not np.array_equal(ring[0], ring[-1]):
        ring = np.vstack([ring, ring[0]])
    return ring if len(ring) >= 4 else None


def _layer_of(tags):
    """Which layer a way belongs to, or None (a fence, an embankment, a 3D-model node's way: not this source's)."""
    if tags.get("building"):
        return "buildings"
    if str(tags.get("natural") or "").lower() == "water":
        return "water"          # (an area; a waterway=* line is not: the layer holds water bodies)
    if tags.get("highway"):
        return "roads"
    if (tags.get("landuse") or tags.get("leisure") or tags.get("natural") or tags.get("surface")
            or str(tags.get("place") or "") == "square" or str(tags.get("amenity") or "") == "parking"):
        return "land_use"
    return None


def _land_class(tags):
    """(class, subtype) of a land_use way's tags: Overture's land_use classes where OSM has an equivalent
    (surface.py reads the grass set and the "pedestrian" subtype; areaprops.py reads construction/parking)."""
    lu = str(tags.get("landuse") or "").strip().lower()
    if lu:
        return (lu, "pedestrian") if lu in ("pedestrian", "plaza") else (lu, "land_use")
    le = str(tags.get("leisure") or "").strip().lower()
    if le:
        return le, "land_use"
    nat = str(tags.get("natural") or "").strip().lower()
    if nat == "wood":
        return "forest", "land_use"
    if nat:
        return nat, "land_use"
    if str(tags.get("amenity") or "").strip().lower() == "parking":
        return "parking", "parking"
    if str(tags.get("place") or "").strip().lower() == "square":
        return "pedestrian", "pedestrian"
    return "pedestrian", "pedestrian"       # (a paved area with only surface=*: a square / pedestrian zone)


def _tags_json(tags):
    """The way's tags (minus the server's own source:* bookkeeping) as the layer's `tags` column: areaprops.py
    parses it for the construction / parking places."""
    keep = {k: v for k, v in tags.items() if not k.startswith("source")}
    return json.dumps(keep, sort_keys=True, ensure_ascii=False)


def _polygon_features(layer, key, rows, clip):
    """Features of a polygon layer from (fid, ring, attrs) rows, clipped to the cell when clip. The features are
    sorted by id; `clipped` marks the pieces cut to the cell (mapdata._build_yandex owns them where they lie)."""
    cols = _COLUMNS[layer]
    out = []
    for fid, ring, a in rows:
        cx = float((ring[:, 0].min() + ring[:, 0].max()) / 2.0)
        cy = float((ring[:, 1].min() + ring[:, 1].max()) / 2.0)
        parts, changed = [[ring]], False
        if clip:
            parts, changed = mg.clip_polygon_parts(parts, key.bounds())
            if not parts:
                continue
        out.append((fid, (mg.POLYGON, parts), a, cx, cy, changed))
    out.sort(key=lambda r: r[0])
    if not out:
        return mg.empty(layer)
    f = mg.build(layer, mg.text_column([r[0] for r in out]), [r[1] for r in out])
    f.attrs["cx"] = mg.float_column([r[3] for r in out])
    f.attrs["cy"] = mg.float_column([r[4] for r in out])
    for c in cols["text"]:
        f.attrs[c] = mg.text_column([r[2].get(c) for r in out])
    for c in cols["float"]:
        f.attrs[c] = mg.float_column([r[2].get(c) for r in out])
    for c in cols["bool"]:
        f.attrs[c] = mg.bool_column([r[2].get(c) for r in out])
    f.clipped = np.array([r[5] for r in out], bool)
    return f


def _area_ways(nodes, ways, layer):
    """(way, tags, ring) of every closed way of the layer."""
    for w in ways:
        t = w["tags"]
        if _layer_of(t) != layer:
            continue
        ring = _ring(nodes, w["refs"])
        if ring is not None:
            yield w, t, ring


def building_features(key, nodes, ways):
    """The buildings layer's Features of one OSM tile: one polygon per building way, with the class/height the
    layer's kernels read (buildings.py). Clipping is left to the layer's reader (buildings are clipped like
    Overture's: not at all; a building's bbox centre owns it)."""
    rows = []
    for w, t, ring in _area_ways(nodes, ways, "buildings"):
        cls = str(t.get("building") or "").strip().lower()
        cls = "building" if cls in ("", "yes", "1", "true", "building") else cls
        h = _num(t.get("height"))
        rows.append((_fid(w["id"]), ring, {
            "subtype": "building", "class": cls, "name": t.get("name"),
            "src_dataset": "2gis", "src_record": str(w["id"]),
            "height": h, "min_height": _num(t.get("min_height")),
            "num_floors": _num(t.get("building:levels")),
            "num_floors_underground": _num(t.get("building:levels:underground")),
            "min_floor": _num(t.get("building:min_level")), "level": _num(t.get("layer")),
            "is_underground": str(t.get("location") or "").strip().lower() == "underground", "has_parts": False,
            "roof_shape": t.get("roof:shape"), "roof_height": _num(t.get("roof:height")),
            "roof_direction": _num(t.get("roof:direction")), "roof_orientation": t.get("roof:orientation"),
            "roof_material": t.get("roof:material"), "roof_color": t.get("roof:colour"),
            "facade_material": t.get("building:material"), "facade_color": t.get("building:colour"),
            "height_src": "2gis" if h is not None else None,
        }))
    return _polygon_features("buildings", key, rows, clip=False)


def water_features(key, nodes, ways):
    """The water layer's Features of one OSM tile (natural=water areas), clipped to the cell."""
    rows = []
    for w, t, ring in _area_ways(nodes, ways, "water"):
        cls = str(t.get("water") or "water").strip().lower() or "water"
        rows.append((_fid(w["id"]), ring, {
            "subtype": "water", "class": cls, "name": t.get("name"),
            "src_dataset": "2gis", "src_record": str(w["id"]), "level": _num(t.get("layer")),
            "is_salt": str(t.get("salt") or "").strip().lower() == "yes",
            "is_intermittent": str(t.get("intermittent") or "").strip().lower() in ("yes", "1", "true"),
            "tags": _tags_json(t),
        }))
    return _polygon_features("water", key, rows, clip=True)


def land_features(key, nodes, ways):
    """The land_use layer's Features of one OSM tile (park / natural / landuse / square / parking areas), clipped
    to the cell."""
    rows = []
    for w, t, ring in _area_ways(nodes, ways, "land_use"):
        cls, sub = _land_class(t)
        rows.append((_fid(w["id"]), ring, {
            "subtype": sub, "class": cls, "name": t.get("name"),
            "src_dataset": "2gis", "src_record": str(w["id"]), "surface": t.get("surface"),
            "area_type": t.get("area_type"),
            "level": _num(t.get("layer")), "elevation": _num(t.get("ele")), "tags": _tags_json(t),
        }))
    return _polygon_features("land_use", key, rows, clip=True)


_BUILDERS = {"roads": features, "buildings": building_features, "water": water_features, "land_use": land_features}


# The grid: our server's tiles are the Yandex ones, an ELLIPSOIDAL Mercator (EPSG:3395, src/core/mercator.mjs), while
# the cells of this mod are the spherical Web Mercator of mapcells. X is the same formula in both; Y is not — at the
# latitudes of the game the server's row is ~15 rows (z14; ~0.2° / 20 km) off a spherical one, so asking tile
# <cell.y> would return a place far to the south (and every feature there is owned by another cell: an empty map).
# server_tiles() maps a mod cell to the server's rows over the same ground.
_ELL_E = 0.08181919084262149        # (WGS84 eccentricity)


def _ell_y(lat, z):
    """A latitude -> the server's fractional ellipsoidal tile Y (north = 0), as mercator.latToTileY."""
    phi = math.radians(lat)
    s = math.sin(phi)
    y = (1.0 - math.log(math.tan(math.pi / 4.0 + phi / 2.0)
                        * ((1.0 - _ELL_E * s) / (1.0 + _ELL_E * s)) ** (_ELL_E / 2.0)) / math.pi) / 2.0
    return y * (1 << z)


def server_tiles(key):
    """The server's tiles (z, x, y) covering the mod cell key (mapcells.CellKey): the same zoom and x column (the
    lon scheme matches), the server's ellipsoidal rows over the cell's latitude band — one row, two when the band
    straddles a boundary. Every feature of the cell is in one of them (the server returns a feature crossing a tile
    edge whole)."""
    _, lat0, _, lat1 = key.bounds()
    z = key.z
    y_north = int(math.floor(_ell_y(lat1, z)))
    y_south = int(math.floor(_ell_y(lat0, z)))
    return [(z, key.x, y) for y in range(y_north, y_south + 1)]


POINT_ZOOM = 1        # point objects are read one server zoom finer than the map-data cell


def point_tiles(key):
    """The server's tiles covering the mod cell key for its POINT OBJECTS: one zoom finer than the cell
    (point_tiles(z15) of a z14 cell), because the 2GIS source tiles at the cell's own z14 carry only the low-zoom
    sights — the street trees, benches and lamps live in the z15 source (the provider's SRC_Z = 15). The
    provider's lon/x scheme matches the cell grid; the rows are ellipsoidal, so a cell spans up to 2 x 2 tiles."""
    lon0, lat0, lon1, lat1 = key.bounds()
    z = key.z + POINT_ZOOM
    n = 1 << z
    x0 = int(math.floor((lon0 + 180.0) / 360.0 * n))
    x1 = int(math.floor((lon1 + 180.0) / 360.0 * n - 1e-9))
    y_north = int(math.floor(_ell_y(lat1, z)))
    y_south = int(math.floor(_ell_y(lat0, z)))
    x0, x1 = max(0, min(n - 1, x0)), max(0, min(n - 1, max(x0, x1)))
    return [(z, x, y) for x in range(x0, x1 + 1) for y in range(y_north, y_south + 1)]


class Reader:
    """The server's tiles: one small OSM XML read a cell on demand, kept on disk per server tile and release, and
    parsed once in memory for every layer of that cell (roads, buildings, water, land use share the same tiles)."""

    DIR = "yandexosm"
    DOWN_S = 30.0            # (a failed request: no other cell asks the server again for this long)

    def __init__(self, raw_dir, fetcher, base=BASE):
        self.raw_dir, self.fetcher, self.base = raw_dir, fetcher, base.rstrip("/")
        self._tile_memo = {}
        self._cell_memo = {}
        self._imm_memo = {}
        self._memo_lock = threading.Lock()
        self._down_until = 0.0

    def url(self, tile):
        z, x, y = tile
        return f"{self.base}/tile/{z}/{x}/{y}.osm"

    def origin(self):
        """The server's scheme://host[:port] (the /api/glb model route lives at the server's root, not under
        the provider's base)."""
        u = urlsplit(self.base)
        return f"{u.scheme}://{u.netloc}" if u.scheme and u.netloc else ""

    def model_url(self, model, plain=True):
        """The server's GLB model URL for a provider model id (plain=1: decompressed from Draco, as the mod's
        glTF reader needs it)."""
        from urllib.parse import quote
        root = self.origin()
        if not root:
            return None
        return f"{root}/api/glb/{quote(str(model), safe='')}.glb" + ("?plain=1" if plain else "")

    def path(self, tile):
        z, x, y = tile
        return os.path.join(self.raw_dir, self.DIR, f"v{RELEASE}", str(z), str(x), f"{y}.osm")

    def body(self, tile, kind="demand"):
        """A server tile's OSM XML: from disk, else one request. A tile with no features answers an empty <osm>,
        kept too (not asked again)."""
        return self._disk_fetch(self.url(tile), self.path(tile), kind)

    @staticmethod
    def _read_cached(p):
        """File p's bytes, or None when missing or briefly locked by another worker's replace (Windows)."""
        for attempt in range(3):
            try:
                with open(p, "rb") as f:
                    return f.read()
            except FileNotFoundError:
                return None
            except PermissionError:
                if attempt == 2:
                    return None
                time.sleep(0.02)
        return None

    def _disk_fetch(self, url, p, kind="demand"):
        """A server response kept in file p (one request on a miss; the cooldown after a failed request). A cache
        read/write race (Windows: another cell worker replacing p while we open it) never loses the fetched body."""
        cached = self._read_cached(p)
        if cached is not None:
            return cached
        if self.fetcher is None:
            raise RuntimeError("yandexosm: no fetcher")
        if time.monotonic() < self._down_until:
            raise RuntimeError("yandexosm: the server is down (cooling down after a failed request)")
        try:
            body = self.fetcher.get(url, kind=kind).body
        except Exception:
            self._down_until = time.monotonic() + self.DOWN_S
            raise
        tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(body)
            try:
                os.replace(tmp, p)
            except PermissionError:
                # Windows: on a cold cache several cell workers ask for the same tile at once, and one of
                # them is reading p while another replaces it (WinError 5). The tile we fetched is still
                # valid: use it, and keep p if someone already published a copy.
                cached = self._read_cached(p)
                return body if cached is None else cached
            return body
        except OSError:
            return body        # (cache write refused: the fetched body is still good)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass

    def immersive_url(self, tile):
        z, x, y = tile
        return f"{self.base}/tile/{z}/{x}/{y}.immersive.json"

    def immersive_path(self, tile):
        z, x, y = tile
        return os.path.join(self.raw_dir, self.DIR, f"v{RELEASE}", "immersive", str(z), str(x), f"{y}.json")

    def immersive_polygons(self, key, kind="demand"):
        """The 2GIS Immersive_* park polygons of the mod cell key: [{"outer": (n, 2) lon,lat, "holes": [...],
        "bbox": [x0, y0, x1, y1]}]. The map-data server serves them per tile (on z14 they are taken from z15: the
        2GIS tiles of the cell's own zoom have no Immersive_* layers). They are not map features: mapdata uses
        them only to keep other sources' overlays (Overture infrastructure parking lots and their stall paint)
        out of the park the scene backend draws. Raises on a server failure (the caller logs and skips filtering)."""
        with self._memo_lock:
            got = self._imm_memo.get(key)
        if got is not None:
            return got
        out = []
        seen = set()
        for tile in server_tiles(key):
            body = self._disk_fetch(self.immersive_url(tile), self.immersive_path(tile), kind)
            doc = json.loads(body.decode("utf-8"))
            for f in doc.get("features") or ():
                p = f.get("properties") or {}
                if not str(p.get("layer") or "").strip().lower().startswith("immersive_"):
                    continue
                g = f.get("geometry") or {}
                polys = ([g["coordinates"]] if g.get("type") == "Polygon"
                         else g.get("coordinates") if g.get("type") == "MultiPolygon" else [])
                for poly in polys or ():
                    if not poly or len(poly[0]) < 3:
                        continue
                    outer = np.asarray(poly[0], np.float64)
                    layer = str(p.get("layer") or "")
                    # the cell spans two server rows and the server returns a polygon crossing the edge whole
                    # in both tiles: keep it once (the same layer and outline rounded to ~10 cm)
                    dedup = (layer, len(outer), np.round(outer, 6).tobytes())
                    if dedup in seen:
                        continue
                    seen.add(dedup)
                    holes = [np.asarray(h, np.float64) for h in poly[1:] if len(h) >= 3]
                    out.append({"outer": outer, "holes": holes, "layer": layer,
                                "bbox": [float(outer[:, 0].min()), float(outer[:, 1].min()),
                                         float(outer[:, 0].max()), float(outer[:, 1].max())]})
        with self._memo_lock:
            if len(self._imm_memo) >= 128:
                self._imm_memo.clear()
            self._imm_memo[key] = out
        return out

    def _parsed_tile(self, tile, kind):
        """(nodes, ways, points) of one server tile, parsed once and kept in memory (the tile serves every layer,
        and the neighbouring cells that share it). A bounded memo: a long drive does not hold every tile it
        passed."""
        with self._memo_lock:
            got = self._tile_memo.get(tile)
        if got is not None:
            return got
        got = _parse_all(self.body(tile, kind))
        with self._memo_lock:
            if len(self._tile_memo) >= 128:
                self._tile_memo.clear()
            self._tile_memo[tile] = got
        return got

    def _parsed(self, key, kind, tiles=None, memo_key=None):
        """(nodes, ways, points) of the mod cell key: the server's tiles over it, their nodes merged and their ways
        and tagged nodes kept once by id (a feature crossing a tile edge is in both tiles). tiles=None reads the
        cell's own zoom (server_tiles); a finer tile set (point_tiles) passes its own memo_key."""
        mk = key if memo_key is None else memo_key
        with self._memo_lock:
            got = self._cell_memo.get(mk)
        if got is not None:
            return got
        nodes, ways, points = {}, {}, {}
        for tile in (server_tiles(key) if tiles is None else tiles):
            n, ws, pts = self._parsed_tile(tile, kind)
            nodes.update(n)
            for w in ws:
                ways[w["id"]] = w
            for p in pts:
                points[p["id"]] = p
        got = (nodes, sorted(ways.values(), key=lambda w: w["id"]),
               [points[k] for k in sorted(points)])
        with self._memo_lock:
            if len(self._cell_memo) >= 128:
                self._cell_memo.clear()
            self._cell_memo[mk] = got
        return got

    def points(self, key, kind="demand"):
        """The cell's tagged point objects (prop/instance nodes with 3d_model) as
        [{"lon", "lat", "sublayer", "model", "rot", "scale", "spin"}]. The neutral tags of convert/osm.mjs:
        source:layer -> sublayer, 3d_model/3d_rot/3d_scale/3d_spin. Read from point_tiles(key) (one zoom finer
        than the cell: the 2GIS z15 source is where the street props are), deduped by node id across tiles."""
        pts_by_id = {}
        for tile in point_tiles(key):
            _n, _w, pts = self._parsed_tile(tile, kind)
            for p in pts:
                pts_by_id[p["id"]] = p
        out = []
        for p in [pts_by_id[k] for k in sorted(pts_by_id)]:
            t = p["tags"]
            model = str(t.get("3d_model") or "").strip()
            if not model:
                continue
            rot = _num(t.get("3d_rot"))
            scale = _num(t.get("3d_scale"))
            if scale is None or scale <= 0.0:
                scale = 1.0
            out.append({
                "lon": p["lon"], "lat": p["lat"],
                "sublayer": str(t.get("source:layer") or t.get("sublayer") or ""),
                "model": model,
                "rot": 0.0 if rot is None else float(rot),
                "scale": float(scale),
                "spin": str(t.get("3d_spin") or "").strip().lower() in ("yes", "1", "true"),
            })
        return out

    def query(self, key, layer="roads", kind="demand"):
        """The cell's Features of one layer (mapdata._build_yandex). Buildings are read one zoom finer
        (point_tiles, 2GIS z15): the 2GIS z14 source tiles carry no buildings, only low-zoom roads/areas/sights."""
        builder = _BUILDERS.get(layer)
        if builder is None:
            raise ValueError(f"yandexosm: no layer {layer!r}")
        if layer == "buildings":
            tiles = point_tiles(key)
            nodes, ways, _points = self._parsed(key, kind, tiles=tiles, memo_key=(key, "buildings"))
        else:
            nodes, ways, _points = self._parsed(key, kind)
        return builder(key, nodes, ways)


def register_policy(fetcher=None):
    """A permissive policy for the configured server host (a host of our own, not a third party's): the map's cells
    ask it a tile each, ahead of the player. Registered once, lazily (netfetch's POLICIES is module state); a fetcher
    made before this call keeps a snapshot of POLICIES, so pass it here to give it the policy too (else its prefetch
    requests answer PolicyDenied, the reader cools down for DOWN_S and the cells fall back to Overture + OSM)."""
    import netfetch
    host = urlsplit(BASE).hostname if BASE else ""
    if not host:
        return
    pol = netfetch.POLICIES.get(host)
    if pol is None:
        pol = netfetch.HostPolicy(
            rate=50.0, burst=200.0, max_conc=8, daily_budget=None, allow_prefetch=True, offline_ok=True,
            miss_ttl=None, timeout=120.0, **netfetch.TILE_HOST)
        netfetch.POLICIES[host] = pol
    if fetcher is not None:
        fetcher.policies[host] = pol
