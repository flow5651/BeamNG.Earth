"""2GIS area polygons on the terrain's material layers.

The user, 2026-11-28: «теперь нужно чтоб рельеф покрывался текстурой плитки и травы и
росла трава в игре там где 2гис тротуары и трава в парках например Flowerbed_quarter».

The drawn block paints its per-sample material layers (surface.py): the mod gives each
layer its own detail/base texture and its own ground model (terrain.lua `M.LOOKS`), and
GroundCover grows the 3D grass on `bngEarthGroundGrass`/`Lawn` (groundcover.lua `M.DEFS`).
This module feeds those layers the provider's area polygons, by the neutral `areaType`
the viewer already shows (the beamng repo's `src/sources/twogis/features.mjs`):

    green/forest/lawn/flowerbed/park/wood/football/tennis/sportGround -> GRASS   (grass, 3D grass)
    paved/square                                                     -> PAVERS  (paver tiles)
    asphalt                                                          -> ASPHALT
    beach/sand                                                       -> SAND    (sand texture/mask)

The grass is painted into the layer maps; the paved areas are not (surface.paint_ground_pads paints
them only to identify the samples, then puts them back to the land cover): they are drawn from their
own polygons instead, since a 1 m mask cannot hold a straight edge. The rings go to the viewer
(native/viewer/web/areas.js) and to the game's render-only ground shape (server/areamesh.py).

The polygons are the exporter's `_data/2gis-areas.geojson` (the beamng repo's
`src/tools/twogis-areas.mjs`); without the file the feature is simply off. The file is
read once per process and the painters are a pure function of it: the same dataset always
paints the same samples. `kind`/`layer`/`model` are the provider's, never the mod's.
"""
import hashlib
import json
import logging
import math
import os
import threading

import numpy as np

import mapcells

log = logging.getLogger("earthd.areaground")

VERSION = 2                     # (bump when the dataset's meaning or the material split changes)
ENV = "BNE_2GIS_AREAS"
CELL = 0.005                    # degrees: the query grid (a block touches a handful of cells)

# The provider's areaType (features.mjs `AREA_TYPES`) -> the block's material group. A group
# maps to surface.MATERIALS by name in surface.paint_ground_pads (GRASS, PAVERS, ASPHALT, SAND);
# a provider type absent here (embankment, the coloured playgrounds, water) leaves the land
# cover alone.
GRASS = frozenset({"green", "forest", "lawn", "flowerbed", "park", "wood",
                   "football", "tennis", "sportGround"})
PAVERS = frozenset({"paved", "square"})
ASPHALT = frozenset({"asphalt"})
SAND = frozenset({"beach", "sand"})
GROUPS = (("grass", GRASS), ("pavers", PAVERS), ("asphalt", ASPHALT), ("sand", SAND))
_GROUP_OF = {t.lower(): name for name, types in GROUPS for t in types}

_lock = threading.Lock()
_loaded = None                  # (signature, groups, flat, grid) once per process


def _default_path():
    env = os.environ.get(ENV)
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # (an explicit copy in the repo; the exporter is a hand-run bridge, not a sibling read:
    # a test run must not depend on what is in another checkout.)
    return os.path.join(root, "_data", "2gis-areas.geojson")


def path():
    return _default_path()


def _signature(p):
    try:
        st = os.stat(p)
    except OSError:
        return None
    return (VERSION, p, int(st.st_mtime_ns), int(st.st_size))


def _rings(geometry):
    """The outer rings ([[lon, lat], ...]) of a GeoJSON Polygon/MultiPolygon (holes are left filled: the
    provider's areas have none that matter to a 2 m ground sample)."""
    if not isinstance(geometry, dict):
        return []
    kind = geometry.get("type")
    coords = geometry.get("coordinates")
    if kind == "Polygon":
        polys = [coords]
    elif kind == "MultiPolygon":
        polys = coords
    else:
        return []
    return [poly[0] for poly in (polys or ()) if poly and poly[0] and len(poly[0]) >= 3]


def _arrays(ring):
    """A provider ring ([[lon, lat], ...]) as (lat (k,), lon (k,)) arrays (the painters' order)."""
    a = np.asarray(ring, np.float64)
    return np.ascontiguousarray(a[:, 1]), np.ascontiguousarray(a[:, 0])


def _ring_area(la, lo):
    """The ring's area (degrees squared: only the order matters, a flowerbed is drawn over the square it
    sits in)."""
    return .5 * abs(float(np.dot(lo[:-1], la[1:]) - np.dot(lo[1:], la[:-1])))


def _cell(lat, lon):
    return int(math.floor(lat / CELL)), int(math.floor(lon / CELL))


def _load():
    """(signature, groups, flat, grid) once per file (path, mtime, size). An item is
    (lat0, lon0, lat1, lon1, ring); flat is [(group, item)]; grid maps a (lat cell, lon cell) to the
    flat indices whose box reaches it. Rings stay provider lists (the numpy arrays are built only for
    the few hundred a block touches: converting all 32k at load cost ~2 s of the first block)."""
    global _loaded
    p = _default_path()
    sig = _signature(p)
    empty = {"grass": [], "pavers": [], "asphalt": [], "sand": []}
    if sig is None:
        return None, empty, [], {}
    with _lock:
        if _loaded is not None and _loaded[0] == sig:
            return _loaded
    groups = {"grass": [], "pavers": [], "asphalt": [], "sand": []}
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for feat in data.get("features") or ():
            at = (feat.get("properties") or {}).get("areaType")
            group = next((name for name, types in GROUPS if at in types), None)
            if group is None:
                continue
            for ring in _rings(feat.get("geometry")):
                xs = [pt[0] for pt in ring]
                ys = [pt[1] for pt in ring]
                groups[group].append((min(ys), min(xs), max(ys), max(xs), ring))
    except Exception as e:          # (a broken file: the feature is off, never the block)
        log.warning("2GIS areas %s: %s: %s (off)", p, type(e).__name__, e)
        groups = {"grass": [], "pavers": [], "asphalt": [], "sand": []}
    flat, grid = [], {}
    for name, items in groups.items():
        for it in items:
            n = len(flat)
            flat.append((name, it))
            r0, c0 = _cell(it[0], it[1])
            r1, c1 = _cell(it[2], it[3])
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    grid.setdefault((r, c), []).append(n)
    with _lock:
        _loaded = (sig, groups, flat, grid)
    log.info("2GIS areas: %d grass, %d pavers, %d asphalt, %d sand rings from %s",
             len(groups["grass"]), len(groups["pavers"]), len(groups["asphalt"]), len(groups["sand"]), p)
    return _loaded


def _feature_items(feats):
    """[(group, item)] of one land_use Features layer of mapdata: every area whose neutral `area_type`
    is one of the material groups. Cached on the Features object (the layer is decoded once per cell and
    reused by every block reading it)."""
    got = getattr(feats, "_areaground_items", None)
    if got is not None:
        return got
    items = []
    if feats is not None and len(feats):
        at = feats.attrs.get("area_type")
        for i in range(len(feats)):
            a = str(at[i]).strip().lower() if at is not None and str(at[i]) != "" else ""
            group = _GROUP_OF.get(a)
            if group is None:
                continue
            for part in feats.parts(i):
                if not part:
                    continue
                ring = np.asarray(part[0], np.float64)
                if len(ring) < 3:
                    continue
                lon, lat = ring[:, 0], ring[:, 1]
                items.append((group, (float(lat.min()), float(lon.min()),
                                      float(lat.max()), float(lon.max()), ring)))
    try:
        feats._areaground_items = items
    except Exception:
        pass
    return items


def _stream_items(md, la0, la1, lo0, lo1, kind="background", on_missing=None):
    """[(group, item)] from the map data's land_use cells (yandexosm tiles) reaching the box. A cell not in
    the cache names itself to on_missing (the caller queues it and marks the build not kept) and is skipped."""
    try:
        keys = mapcells.cells_for_bbox(float(la0), float(lo0), float(la1), float(lo1))
    except ValueError:
        return []
    out = []
    for key in keys:
        if not md.has(key, "land_use"):
            if on_missing is not None:
                on_missing(key)
            continue
        try:
            feats = md.cell(key, layers=("land_use",), kind=kind).layers.get("land_use")
        except Exception as e:
            log.debug("2GIS areas: land_use %s: %s: %s", key, type(e).__name__, e)
            continue
        if feats is not None:
            out.extend(_feature_items(feats))
    return out


def _items(la0, la1, lo0, lo1, md=None, on_missing=None, kind="background"):
    """[(group, item)] whose boxes reach the box (degrees), de-duplicated across the grid cells."""
    if md is not None:
        return _stream_items(md, la0, la1, lo0, lo1, kind=kind, on_missing=on_missing)
    _, _, flat, grid = _load()
    if not flat:
        return []
    r0, c0 = _cell(la0, lo0)
    r1, c1 = _cell(la1, lo1)
    if (r1 - r0 + 1) * (c1 - c0 + 1) <= len(grid):
        cells = (((r, c), grid[(r, c)]) for r in range(r0, r1 + 1)
                 for c in range(c0, c1 + 1) if (r, c) in grid)
    else:                           # (a whole-world box: walk the few populated cells, not the empty ones)
        cells = (((r, c), ns) for (r, c), ns in grid.items() if r0 <= r <= r1 and c0 <= c <= c1)
    seen = set()
    out = []
    for _, ns in cells:
        for n in ns:
            if n in seen:
                continue
            seen.add(n)
            name, it = flat[n]
            if it[2] >= la0 and it[0] <= la1 and it[3] >= lo0 and it[1] <= lo1:
                out.append((name, it))
    return out


def signature(md=None):
    """The dataset's identity for the disk block cache (path, mtime, size; VERSION), or None when off.
    With map data (md): the streamed land_use layer's identity (the map server's release; its own versions
    are part of the block cache's key too). A rebuilt dataset invalidates every block so the new layers are
    painted; the painters below are pure, so no other state is needed."""
    if md is not None:
        try:
            import yandexosm
            rel = yandexosm.RELEASE if getattr(md, "yandexosm", None) is not None else None
        except Exception:
            rel = None
        return ("stream", VERSION, rel)
    return _signature(_default_path())


def pads(la0, la1, lo0, lo1, md=None, on_missing=None, kind="background"):
    """{"grass": [(lat (k,), lon (k,))], "pavers": [...], "asphalt": [...], "sand": [...]} of the rings whose
    boxes reach the box (degrees). Never raises: a missing or broken dataset is simply no pads."""
    out = {"grass": [], "pavers": [], "asphalt": [], "sand": []}
    for name, it in _items(la0, la1, lo0, lo1, md=md, on_missing=on_missing, kind=kind):
        out[name].append(_arrays(it[4]))
    return out


def ordered(la0, la1, lo0, lo1, md=None, on_missing=None, kind="background"):
    """[(lat (k,), lon (k,), group)] of the rings whose boxes reach the box (degrees), largest first. The
    painter draws the later rings over the earlier, so the narrower polygon wins: a flowerbed inside a
    pedestrian square stays grass, a paved path inside a park stays paved. With `md` the areas come from
    the map data's land_use layer; without it, the legacy static dataset."""
    items = []
    for name, it in _items(la0, la1, lo0, lo1, md=md, on_missing=on_missing, kind=kind):
        la, lo = _arrays(it[4])
        items.append((_ring_area(la, lo), la, lo, name))
    items.sort(key=lambda it: it[0], reverse=True)
    return [(la, lo, name) for _, la, lo, name in items]


def _clip(poly, x0, y0, x1, y1):
    """Sutherland–Hodgman: the part of a ring [[x, y], ...] inside the rectangle, or []."""
    def cut_x(a, b, x):
        return (x, a[1] + ((x - a[0]) / (b[0] - a[0])) * (b[1] - a[1]))

    def cut_y(a, b, y):
        return (a[0] + ((y - a[1]) / (b[1] - a[1])) * (b[0] - a[0]), y)
    for inside, cut in ((lambda p: p[0] >= x0, lambda a, b: cut_x(a, b, x0)),
                        (lambda p: p[0] <= x1, lambda a, b: cut_x(a, b, x1)),
                        (lambda p: p[1] >= y0, lambda a, b: cut_y(a, b, y0)),
                        (lambda p: p[1] <= y1, lambda a, b: cut_y(a, b, y1))):
        if not poly:
            return []
        out = []
        for i, a in enumerate(poly):
            b = poly[(i + 1) % len(poly)]
            if inside(a):
                out.append(a)
            if inside(a) != inside(b):
                out.append(cut(a, b))
        poly = out
    return poly


def local_rings(frame, la0, la1, lo0, lo1, x0, y0, size, groups=("pavers", "asphalt"),
                md=None, on_missing=None, kind="background"):
    """[(group, [[x, y], ...])] of the rings in the box, in block-local metres (x east, y north, the
    block's south-west corner at (x0, y0) in `frame`'s ENU), clipped to [0, size]^2 and rounded to
    1 cm. `groups` picks the material groups (ordered: the same rings, the same order, the mask
    painters use). The mesh drawn from these is the polygon's own line; the cover made from them
    clears the mask's raster edge beneath it. Never raises: no dataset is simply no rings."""
    out = []
    for la, lo, name in ordered(la0, la1, lo0, lo1, md=md, on_missing=on_missing, kind=kind):
        if name not in groups:
            continue
        e, n, _ = frame.geodetic_to_enu(np.asarray(la, np.float64), np.asarray(lo, np.float64), 0.0)
        ring = [[round(float(a - x0), 2), round(float(b - y0), 2)] for a, b in zip(e, n)]
        ring = _clip(ring, 0.0, 0.0, size, size)
        pts = []
        for x, y in ring:
            if not pts or [x, y] != pts[-1]:
                pts.append([x, y])
        if len(pts) >= 2 and pts[0] == pts[-1]:      # (the GeoJSON ring's closing point)
            pts.pop()
        if len(pts) >= 3:
            out.append((name, pts))
    return out


def digest(la0, la1, lo0, lo1, md=None, on_missing=None, kind="background"):
    """A hash of the dataset identity and the rings in the box (tests/keys that want a per-box value)."""
    h = hashlib.sha256(repr(signature(md)).encode())
    for name, it in _items(la0, la1, lo0, lo1, md=md, on_missing=on_missing, kind=kind):
        la, lo = _arrays(it[4])
        h.update(name.encode() + b"\0")
        h.update(la.tobytes() + b"|" + lo.tobytes() + b";")
    return h.digest()