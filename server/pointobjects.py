"""External point objects (trees, street furniture, sights) on a road tile.

The data come from a neutral GeoJSON built by the provider side (the beamng research
repo's `src/tools/twogis-objects.mjs`, source 2GIS): one Point per object with
`kind`, `sublayer`, `model`, `rot` (radians), `scale` and `url`. Nothing here is known
to the mod: this module is the adapter that turns the provider's own vocabulary into
things the game already understands.

Two kinds of placement:

* **The provider's own model** — when the dataset ships the object's GLB, that
  model is baked into a `.cdae` and announced as an ordinary custom model entry
  (`roads.write_tile`'s "b3dmr": `{shape, pos}`), exactly like a 3dmr.eu model: a
  tree is the 2GIS tree, a bench its bench. The provider's model id never reaches
  the mod. Models are read from `<dataset>-models/<model>.glb` (`BNE_POINT_MODELS`
  overrides the folder), written by the exporter already decompressed from Draco
  (threedmr.gltf_mesh cannot read Draco).

* **Stock shapes** — an object whose GLB the dataset does not ship (or a model
  whose bake is refused) is mapped to the game's own generic groups (`deciduous`,
  `conifer`, `bench`, `streetlight`, ...) and becomes an ordinary prop row
  (`trees.lua`'s [group, x, y, z, yaw, scale, height, rank]). The mod only ever
  sees a CATALOG group, so its placement code stays provider-agnostic.

Entries go beside the tile's other custom models, so the revisit cache and the
mod's custom-model placer carry them too; stock rows go into the road tile's
`props` beside `worldprops.tile_props`' stock towers/containers, through the same
pipeline (furniture.off_buildings, parking clear-of, bridge stubs, the tile JSON's
`props.items`/`props.groups`).

With map data (BNE_MAP_SERVER): the points come from the same streamed OSM
tiles as roads/areas (yandexosm.Reader.points: the `3d_model`/`3d_rot`/
`3d_scale` tags of the server's prop nodes); the provider's GLB is fetched from
the map server's `/api/glb/<model>.glb?plain=1` (decompressed from Draco) and
cached under the map-data cache. The static GeoJSON (`BNE_POINT_OBJECTS`,
`_data/2gis-objects.geojson`) stays only as the legacy/test fallback when no
map data / map server is configured.
"""
import hashlib
import json
import logging
import os
import re
import threading
import time

import numpy as np

log = logging.getLogger("earthd.pointobjects")

VERSION = 4            # (bump when the mapping, the rows or the baked entries change: part of the revisit key)
ENV = "BNE_POINT_OBJECTS"
MODELS_ENV = "BNE_POINT_MODELS"
MODELS_SUFFIX = "-models"

# --- provider vocabulary -> the game's generic groups -------------------------
# sublayer (2GIS) -> (group, height m). Height is the item's target size: trees.lua
# picks the stock variant nearest it and scales that variant to it.
_TREES = {
    "Model_tree_deciduous_point": ("deciduous", 9.0),
    "Model_tree_deciduous_low_point": ("deciduous", 4.0),
    "Model_tree_deciduous_growth_point": ("deciduous", 3.0),
    "Model_tree_deciduous_wide_crown_point": ("deciduous", 13.0),
    "Model_tree_birch_point": ("deciduous", 11.0),
    "Model_tree_apple_point": ("deciduous", 3.5),
    "Model_tree_fruit_garden_point": ("deciduous", 4.0),
    "Model_tree_willow_point": ("deciduous", 9.0),
    "Model_tree_weeping_willow_point": ("deciduous", 9.0),
    "Model_tree_sakura_point": ("deciduous", 5.0),
    "Model_tree_coniferous_point": ("conifer", 12.0),
    "Model_tree_pine_point": ("conifer", 12.0),
    "Model_tree_narrow_tall_point": ("conifer", 14.0),
    "Model_tree_palms_point": ("palm", 8.0),
    "Model_tree_palm_low_point": ("palm", 5.0),
    "Model_tree_palm_lush_crown_tall_point": ("palm", 10.0),
    "Model_tree_shrubs_point": ("shrub", 1.5),
    "Model_tree_lilac_point": ("shrub", 2.5),
    "Model_tree_maralnik_point": ("shrub", 1.2),
    "Model_tree_mimosa_point": ("shrub", 2.0),
    "Model_tree_vineyard_point": ("vine", 2.6),
}
_OBJECTS = {
    "Bench_sans_back_Point3D": ("bench", 0.9),
    "Bench_with_back_Point3D": ("bench", 0.9),
    "Lamppost_LD_Point3D": ("streetlight", 9.0),
    "Lamppost_HD_Point3D": ("streetlight", 9.0),
    "Lamppost_HS_Point3D": ("streetlight", 9.0),
    "Lamppost_Point3D": ("streetlight", 9.0),
    "Stone_gray_1m": ("rock", 1.0),
}
# Low_zoom_sight carries the model's own name in `model` (bench1, fountain2_a, ...).
# Monuments, fountains, swings, pavilions and other one-off sights have no stock
# counterpart: they are baked from the provider's GLB instead of becoming a wrong bench.
_SIGHT = {
    "bench": ("bench", 0.9),
    "lamppost": ("streetlight", 9.0),
}

# Trees are spun by the provider (rot 0): a per-position yaw keeps the population
# from all facing one way. Furniture keeps the mapped rotation.
_SPIN_GROUPS = {"deciduous", "conifer", "palm", "shrub", "vine"}
# A model this large is not a street object; refuse a runaway mesh rather than
# write a multi-hundred-metre .cdae into the tile (threedmr also caps triangles).
MAX_SIGHT_M = 200.0


def _hash01(lon, lat, salt=0):
    """Deterministic 0..1 for a position (stable across runs, no random module)."""
    sx = int(round(float(lon) * 1e6)) + 0x9E3779B1
    sy = int(round(float(lat) * 1e6)) + (salt * 0x85EBCA6B)
    x = (sx ^ sy) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return (x & 0xFFFFFFFF) / 0xFFFFFFFF


def _group_for(sublayer, model):
    """(group, height) for a provider object, or None when the game has no stock counterpart."""
    hit = _TREES.get(sublayer) or _OBJECTS.get(sublayer)
    if hit:
        return hit
    # (the provider adds sublayer variants over time: a tree stays a tree, whatever its name)
    s = str(sublayer or "").lower()
    if s.startswith("model_tree_"):
        m = str(model or "").lower()
        s = s + " " + m
        if "palm" in s:
            return ("palm", 8.0)
        if "vine" in s:
            return ("vine", 2.6)
        if any(k in s for k in ("shrub", "bush", "lilac", "maralnik", "mimosa")):
            return ("shrub", 1.5)
        if any(k in s for k in ("pine", "conifer", "spruce", "fir")):
            return ("conifer", 12.0)
        return ("deciduous", 9.0)
    if "bench" in s:
        return ("bench", 0.9)
    if "lamppost" in s or "lamp_post" in s:   # (not every "...light": a traffic light is not a street lamp)
        return ("streetlight", 9.0)
    if "stone" in s or "rock" in s:
        return ("rock", 1.0)
    if sublayer == "Low_zoom_sight":
        m = str(model or "").lower()
        for prefix, val in _SIGHT.items():
            if m.startswith(prefix):
                return val
        return None
    return None


def _sight_of(pr):
    """(model, yaw deg, scale) of a point whose own GLB the dataset ships, or None.

    Any provider Point with a model name is a custom-model candidate; `data` only
    routes one here when its `.glb` is present (`_bake_sight` re-checks per tile, so a
    dataset may arrive without its models folder: the stock rows still work, the
    sights simply wait)."""
    model = str(pr.get("model") or "").strip()
    if not model or "/" in model or "\\" in model or model in (".", ".."):
        return None
    rot = pr.get("rot")
    yaw = float(rot) * 180.0 / np.pi if isinstance(rot, (int, float)) and np.isfinite(rot) else 0.0
    sc = pr.get("scale")
    try:
        scale = float(sc)
    except (TypeError, ValueError):
        scale = 1.0
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    # (5-degree buckets: two benches facing ~the same way share one baked .cdae and
    # material instead of each adding a variant; the eye cannot tell 2.5 degrees)
    yaw = round(yaw / 5.0) * 5.0
    return model, round(yaw, 1), round(min(max(scale, 0.2), 10.0), 4)


# --- dataset ------------------------------------------------------------------

_cache = {"path": None, "mtime": None, "data": None}
# The near tiles of one anchor share a frame (one EnuFrame per tile object, same lat0/lon0):
# converting all points for every tile is ~1 ms, worth keeping. The data reference in the key
# keeps a reloaded dataset from reusing a stale conversion.
_xy = {"d": None, "lat0": None, "lon0": None, "x": None, "y": None}
_sxy = {"d": None, "lat0": None, "lon0": None, "x": None, "y": None}


def _enu_xy(frame, d):
    if _xy["d"] is d and _xy["lat0"] == frame.lat0 and _xy["lon0"] == frame.lon0:
        return _xy["x"], _xy["y"]
    x, y, _ = frame.geodetic_to_enu(d["lat"], d["lon"], 0.0)
    _xy.update(d=d, lat0=frame.lat0, lon0=frame.lon0, x=x, y=y)
    return x, y


def _sight_enu_xy(frame, d):
    """The custom sights' local x/y (a separate cache: a tile asks for the stock rows on
    every build, the sights only when it has a session folder to bake into)."""
    if _sxy["d"] is d and _sxy["lat0"] == frame.lat0 and _sxy["lon0"] == frame.lon0:
        return _sxy["x"], _sxy["y"]
    x, y, _ = frame.geodetic_to_enu(d["sight_lat"], d["sight_lon"], np.zeros(len(d["sight_lon"])))
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    _sxy.update(d=d, lat0=frame.lat0, lon0=frame.lon0, x=x, y=y)
    return x, y


def _default_path():
    env = os.environ.get(ENV)
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # (an explicit copy in the repo; the provider-side exporter prints the BNE_POINT_OBJECTS line.
    # The sibling checkout is NOT read implicitly: a test run must not depend on what is in it.)
    return os.path.join(root, "_data", "2gis-objects.geojson")


def path():
    return _default_path()


def models_dir():
    """The folder of the dataset's own decompressed GLBs (`<dataset>-models`, BNE_POINT_MODELS)."""
    env = os.environ.get(MODELS_ENV)
    if env:
        return env
    p = _default_path()
    return os.path.splitext(p)[0] + MODELS_SUFFIX


def model_path(model):
    """The .glb of a provider model, or None for a name that could escape the folder."""
    name = str(model or "")
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        return None
    return os.path.join(models_dir(), name + ".glb")


def _stream_enabled(md):
    """True when the map data has the streamed OSM tiles (the server's prop nodes)."""
    return md is not None and getattr(md, "yandexosm", None) is not None


def stream_models_dir(md):
    """Where the streamed provider models are cached (under the map-data raw cache, kept across sessions)."""
    raw = getattr(md, "raw_dir", None)
    if not raw:
        return models_dir()
    return os.path.join(raw, "pointobjects-models")


def _safe_model(model):
    name = str(model or "")
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        return None
    return name


def _stream_model_path(md, model):
    name = _safe_model(model)
    if not name or md is None:
        return None
    return os.path.join(stream_models_dir(md), name + ".glb")


_model_lock = threading.Lock()
_model_fail = {}            # model -> monotonic time before which a failed fetch is not retried
_MODEL_FAIL_S = 60.0


def _ensure_model(md, model):
    """The cached plain GLB of a streamed provider model, fetched from the map server once if absent.
    Returns the file path or None (no name / server down / not a GLB)."""
    mp = _stream_model_path(md, model)
    if not mp:
        return None
    try:
        if os.path.isfile(mp) and os.path.getsize(mp) >= 12:
            return mp
    except OSError:
        pass
    name = os.path.basename(mp).rsplit(".glb", 1)[0]
    now = time.monotonic()
    with _model_lock:
        if _model_fail.get(name, 0.0) > now:
            return None
    yx = getattr(md, "yandexosm", None)
    url = yx.model_url(model) if yx is not None and hasattr(yx, "model_url") else None
    fetcher = getattr(yx, "fetcher", None) if yx is not None else None
    if not url or fetcher is None:
        return None
    try:
        resp = fetcher.get(url, kind="demand")
        body = bytes(resp.body)
        if len(body) < 12 or body[:4] != b"glTF":
            raise ValueError("not a GLB")
        os.makedirs(os.path.dirname(mp), exist_ok=True)
        tmp = f"{mp}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as f:
            f.write(body)
        os.replace(tmp, mp)
        with _model_lock:
            _model_fail.pop(name, None)
        return mp
    except Exception as ex:
        with _model_lock:
            _model_fail[name] = time.monotonic() + _MODEL_FAIL_S
        log.debug("point object model %s: %s", model, ex)
        return None


def key(md=None):
    """Revisit-cache signature: a road tile is rebuilt when the dataset or its models change.

    With map data / the streamed tiles: the release and the cached streamed models' signature.
    No dataset: an empty part, so a map that never had point objects keeps its old keys
    (the feature is off, and must not invalidate the whole revisit cache)."""
    if _stream_enabled(md):
        try:
            import yandexosm
            rel = yandexosm.RELEASE
        except Exception:
            rel = None
        parts = ["pointobjects-stream", VERSION, rel]
        try:
            folder = stream_models_dir(md)
            sig = []
            for name in sorted(os.listdir(folder)):
                if not name.endswith(".glb"):
                    continue
                st = os.stat(os.path.join(folder, name))
                sig.append((name, st.st_size, int(st.st_mtime)))
            parts.append(tuple(sig))
        except OSError:
            parts.append(None)
        return tuple(parts)
    p = _default_path()
    if not os.path.exists(p):
        return ()
    parts = ["pointobjects", VERSION, p]
    try:
        st = os.stat(p)
        parts += [int(st.st_mtime), st.st_size]
    except OSError:
        parts += [None]
    # (the models' own signature: adding or replacing a .glb changes the baked shape)
    try:
        folder = models_dir()
        sig = []
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".glb"):
                continue
            st = os.stat(os.path.join(folder, name))
            sig.append((name, st.st_size, int(st.st_mtime)))
        parts.append(tuple(sig))
    except OSError:
        parts.append(None)
    return tuple(parts)


def data():
    """The dataset as numpy arrays, or None.

    Stock rows: lon, lat, height, yaw, rank, group (group ids index `groups`).
    Custom sights: sight_lon, sight_lat, sight_model (a list of names), sight_yaw,
    sight_scale. Read once per process, re-read when the file's mtime changes."""
    p = _default_path()
    try:
        st = os.stat(p)
        mtime = st.st_mtime
    except OSError:
        return None
    if _cache["data"] is not None and _cache["path"] == p and _cache["mtime"] == mtime:
        return _cache["data"]
    try:
        with open(p, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except Exception as ex:
        log.warning("point objects: %s: %s", p, ex)
        return None
    lon, lat, h, yaw, rank, gname = [], [], [], [], [], []
    s_lon, s_lat, s_model, s_yaw, s_scale = [], [], [], [], []
    for f in doc.get("features") or []:
        if (f.get("geometry") or {}).get("type") != "Point":
            continue
        c = f["geometry"]["coordinates"]
        if not (isinstance(c, list) and len(c) >= 2):
            continue
        pr = f.get("properties") or {}
        lo, la = float(c[0]), float(c[1])
        if not (np.isfinite(lo) and np.isfinite(la)):
            continue
        # The provider's own GLB, when the dataset ships it, is baked into a .cdae and placed
        # as a custom model: the tree, bench or lamppost is the one 2GIS made, not a stock
        # game shape picked by a generic group (the groups' stock shapes are what the page
        # draws as markers without the game). Without the GLB the stock row below still
        # places a generic object.
        mp = model_path(pr.get("model"))
        if mp and os.path.isfile(mp):
            sight = _sight_of(pr)
            if sight is not None:
                s_lon.append(lo)
                s_lat.append(la)
                s_model.append(sight[0])
                s_yaw.append(sight[1])
                s_scale.append(sight[2])
                continue
        hit = _group_for(pr.get("sublayer"), pr.get("model"))
        if not hit:
            continue
        group, height = hit
        rot = pr.get("rot")
        rot = float(rot) if isinstance(rot, (int, float)) and np.isfinite(rot) else 0.0
        y = rot * 180.0 / np.pi
        if group in _SPIN_GROUPS:
            y = _hash01(lo, la, 7) * 360.0
        lon.append(lo)
        lat.append(la)
        h.append(float(height))
        yaw.append(round(y, 1))
        rank.append(round(_hash01(lo, la, 13), 4))
        gname.append(group)
    groups = sorted(set(gname))
    gid = {g: i for i, g in enumerate(groups)}
    out = {
        "lon": np.asarray(lon, np.float64),
        "lat": np.asarray(lat, np.float64),
        "height": np.asarray(h, np.float64),
        "yaw": np.asarray(yaw, np.float64),
        "rank": np.asarray(rank, np.float64),
        "group": np.asarray([gid[g] for g in gname], np.int32),
        "groups": groups,
        "sight_lon": np.asarray(s_lon, np.float64),
        "sight_lat": np.asarray(s_lat, np.float64),
        "sight_model": s_model,
        "sight_yaw": np.asarray(s_yaw, np.float64),
        "sight_scale": np.asarray(s_scale, np.float64),
    }
    _cache.update(path=p, mtime=mtime, data=out)
    if len(out["lon"]) or len(out["sight_lon"]):
        log.info("point objects: %d placed (%d groups), %d custom model(s) from %s", len(out["lon"]),
                 len(groups), len(out["sight_lon"]), p)
    return out


def _stream_points(md, frame, tx, ty, kind="demand"):
    """The streamed point records of the map cells under the tile (the same OSM tiles the roads read)."""
    import roads
    out, seen = [], set()
    for key_ in roads.cells_of_tile(frame, tx, ty):
        try:
            recs = md.yandexosm.points(key_, kind=kind)
        except Exception as ex:
            log.debug("point objects: cell %s: %s: %s", key_, type(ex).__name__, ex)
            continue
        for r in recs:
            k = (round(float(r["lon"]), 7), round(float(r["lat"]), 7),
                 r.get("model"), r.get("sublayer"))
            if k in seen:
                continue
            seen.add(k)
            out.append(r)
    return out


def stream_data(md, frame, tx, ty):
    """The tile's point objects as the static data()'s arrays, from the streamed map cells (the same shape:
    stock rows + custom sights whose model came from the map server). None when the tile has none."""
    if not _stream_enabled(md):
        return None
    recs = _stream_points(md, frame, tx, ty)
    if not recs:
        return None
    lon, lat, h, yaw, rank, gname = [], [], [], [], [], []
    s_lon, s_lat, s_model, s_yaw, s_scale = [], [], [], [], []
    for pr in recs:
        lo, la = float(pr["lon"]), float(pr["lat"])
        model = str(pr.get("model") or "").strip()
        if model and _ensure_model(md, model):
            sight = _sight_of(pr)
            if sight is not None:
                s_lon.append(lo)
                s_lat.append(la)
                s_model.append(sight[0])
                s_yaw.append(sight[1])
                s_scale.append(sight[2])
                continue
        hit = _group_for(pr.get("sublayer"), model)
        if not hit:
            continue
        group, height = hit
        rot = pr.get("rot")
        rot = float(rot) if isinstance(rot, (int, float)) and np.isfinite(rot) else 0.0
        y = rot * 180.0 / np.pi
        if group in _SPIN_GROUPS:
            y = _hash01(lo, la, 7) * 360.0
        lon.append(lo)
        lat.append(la)
        h.append(float(height))
        yaw.append(round(y, 1))
        rank.append(round(_hash01(lo, la, 13), 4))
        gname.append(group)
    groups = sorted(set(gname))
    gid = {g: i for i, g in enumerate(groups)}
    return {
        "lon": np.asarray(lon, np.float64),
        "lat": np.asarray(lat, np.float64),
        "height": np.asarray(h, np.float64),
        "yaw": np.asarray(yaw, np.float64),
        "rank": np.asarray(rank, np.float64),
        "group": np.asarray([gid[g] for g in gname], np.int32),
        "groups": groups,
        "sight_lon": np.asarray(s_lon, np.float64),
        "sight_lat": np.asarray(s_lat, np.float64),
        "sight_model": s_model,
        "sight_yaw": np.asarray(s_yaw, np.float64),
        "sight_scale": np.asarray(s_scale, np.float64),
        "_stream": True,
    }


def _data_for(md, frame, tx, ty):
    """The tile's data: streamed map tiles with map data, else the legacy static dataset."""
    if _stream_enabled(md):
        return stream_data(md, frame, tx, ty)
    return data()


def tile_rows(frame, tx, ty, elev, data_=None, md=None):
    """The tile's objects as prop rows [group, x, y, z, yaw, scale, height, rank].

    frame: the tile's ENU frame (geodesy.EnuFrame); elev(lat, lon) the ground.
    With md the objects stream from the map-data tiles; without it the legacy static dataset.
    Returns [] when the dataset has nothing here (or is off)."""
    d = data_ if data_ is not None else _data_for(md, frame, tx, ty)
    if not d or not len(d["lon"]):
        return []
    import roads

    lon, lat = d["lon"], d["lat"]
    # x, y of the local tangent plane do not depend on the height: place with 0 first and
    # sample the ground only for the few points that fall in this tile.
    x, y = _enu_xy(frame, d)
    box = roads.tile_bbox(tx, ty)
    sel = np.flatnonzero(roads.box_owns(box, x, y))
    if not len(sel):
        return []
    la, lo = lat[sel], lon[sel]
    gx, gy, gz = frame.geodetic_to_enu(la, lo, np.asarray(elev(la, lo), np.float64))
    gz = np.asarray(gz, np.float64)
    rows = []
    for k, i in enumerate(sel.tolist()):
        g = d["groups"][int(d["group"][i])]
        rows.append([
            g, round(float(gx[k]), 2), round(float(gy[k]), 2), round(float(gz[k]), 2),
            float(d["yaw"][i]), 1.0, round(float(d["height"][i]), 2), float(d["rank"][i]),
        ])
    return rows


# --- custom models (the sights with no stock shape) ---------------------------------

# (out_dir, cid) -> [shape names] baked by this process: a tile and another tile with the
# same model and orientation share one .cdae (write_model centres the mesh, so the shape is
# position-independent; the entry's pos is what places it).
_baked = {}


def _cid(model, yaw, scale, src=""):
    """A stable, filename-safe id for a baked (model, yaw, scale) variant. src: the model file's own
    (size, mtime), so a changed model gets a new shape instead of the cached one (the shapes are kept
    across sessions now)."""
    safe = re.sub(r"[^A-Za-z0-9_]", "_", str(model))[:40] or "model"
    h = hashlib.sha1(f"{model}|{yaw:.1f}|{scale:.4f}|{src}".encode("utf-8")).hexdigest()[:8]
    return f"pobj_{safe}_{h}"


def _tex_to_png(tex, ext):
    """A glTF texture's raw bytes re-encoded to PNG (the engine's TSStatic materials need
    one), or None for an untextured material/slot (tex is None)."""
    if tex is None:
        return None
    if ext != "jpeg":
        return tex
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.open(io.BytesIO(tex)).save(buf, "PNG")
    return buf.getvalue()


def _section_mat_tex(sec_res, factors, has_alphas, alpha_cutoffs, double_sideds,
                     emissives=None, extras=None):
    """[(material, texture name or None, factor, has_alpha, alpha_cutoff, double_sided, emissive, extras)]
    of one threedmr.write_model section result (single- or multi-material); emissives/extras are the slots'
    MaterialSlot attributes (None when not given or plain 6-tuple slots)."""
    if emissives is None:
        emissives = [None] * len(factors)
    if extras is None:
        extras = [None] * len(factors)
    if "materials" in sec_res:
        return list(zip(sec_res["materials"], sec_res["textures"], factors, sec_res["has_alpha"],
                        sec_res["alpha_cutoff"], double_sideds, emissives, extras))
    return [(sec_res["material"], sec_res.get("texture"), factors[0], sec_res["has_alpha"],
             sec_res["alpha_cutoff"], double_sideds[0], emissives[0], extras[0])]


def _bake_sight(out_dir, cache_dir, user_dir, tex_vfs_dir, glb_path, model, cid, yaw, scale):
    """Bake one (model, yaw, scale) into out_dir, register its materials, and return its
    entries ([{shape}]). out_dir is the persistent threedmr_cache (tile_entries' own choice), so a
    later session finds the shape there and skips the bake; its texture(s) go there too
    (tex_cache_dir=cache_dir). The model is bedded on its own floor at z 0 (its base 0.2 m below
    the entry's z; support=False, so _support_z does not sink a crown into the ground)
    and centred, so every instance just supplies its own ground pos."""
    import threedmr

    os.makedirs(out_dir, exist_ok=True)
    shape_name = f"threedmr_{cid}.cdae"
    if (out_dir, cid) in _baked:
        return [{"shape": n} for n in _baked[(out_dir, cid)]]
    if os.path.exists(os.path.join(out_dir, shape_name)):
        shapes = [shape_name]
        for k in range(1, 64):      # (a split model's sections, threedmr.write_model's _s<k>)
            n = f"threedmr_{cid}_s{k}.cdae"
            if not os.path.exists(os.path.join(out_dir, n)):
                break
            shapes.append(n)
        _baked[(out_dir, cid)] = shapes
        return [{"shape": n} for n in shapes]
    with open(glb_path, "rb") as f:
        glb = f.read()
    pos, uvs, tris, nrm, textures, tri_materials = threedmr.gltf_mesh(glb, model_id=model)
    if not len(pos) or not len(tris):
        raise threedmr.UnsupportedModelError(f"point object {model}: empty mesh")
    pos = np.asarray(pos, np.float64)
    if scale != 1.0:
        pos = pos * float(scale)
    if yaw:
        pos = threedmr.rotate_xz(pos, yaw)
    dx = float(pos[:, 0].max() - pos[:, 0].min()) if len(pos) else 0.0
    dy = float(pos[:, 1].max() - pos[:, 1].min()) if len(pos) else 0.0
    if max(dx, dy) > MAX_SIGHT_M:
        raise threedmr.UnsupportedModelError(
            f"point object {model}: {dx:.0f} x {dy:.0f} m, wider than {MAX_SIGHT_M:.0f} m")
    pngs = [_tex_to_png(t[0], t[1]) for t in textures]
    factors = [t[2] for t in textures]
    has_alphas = [t[3] for t in textures]
    alpha_cutoffs = [t[4] for t in textures]
    double_sideds = [bool(t[5]) if len(t) > 5 else True for t in textures]
    emissives = [getattr(t, "emissive", None) for t in textures]
    slot_extras = [getattr(t, "extras", None) for t in textures]
    if len(pngs) == 1:
        res = threedmr.write_model(out_dir, cid, pos, tris, uvs, nrm, pngs[0], 0.0,
                                   has_alpha=has_alphas[0], alpha_cutoff=alpha_cutoffs[0],
                                   tex_cache_dir=cache_dir, support=False)
    else:
        res = threedmr.write_model(out_dir, cid, pos, tris, uvs, nrm, pngs, 0.0,
                                   tri_materials=tri_materials, has_alpha=has_alphas,
                                   alpha_cutoff=alpha_cutoffs, tex_cache_dir=cache_dir, support=False)
    sections = res.get("sections", [res])
    viewer_mats = []
    for sec in sections:
        for (material, tex_name, factor, has_alpha, alpha_cutoff, double_sided,
             emissive, extras) in _section_mat_tex(
                sec, factors, has_alphas, alpha_cutoffs, double_sideds, emissives, slot_extras):
            texture_vfs = f"{tex_vfs_dir}/{tex_name}" if tex_name else None
            threedmr.update_materials(user_dir, material, texture_vfs, factor, has_alpha, alpha_cutoff,
                                      double_sided=double_sided, emissive=emissive, extras=extras)
            viewer_mats.append((material, texture_vfs, factor, has_alpha, alpha_cutoff, double_sided,
                                emissive, extras))
    threedmr.write_viewer_materials(cache_dir, viewer_mats)
    _baked[(out_dir, cid)] = [sec["shape"] for sec in sections]
    log.info("point object %s: baked %s (%d section(s))", model, res["shape"], len(sections))
    return [{"shape": sec["shape"]} for sec in sections]


def tile_entries(frame, tx, ty, elev, out_dir, vfs_dir, data_=None, md=None):
    """The tile's custom-model sights as roads.write_tile's entries ([{shape, pos}]).

    frame: the tile's ENU frame; elev(lat, lon) the ground; out_dir: the session folder
    (its name gives the user dir and the cache root); vfs_dir: its game path. The .cdae goes
    into the persistent threedmr_cache beside the models' textures (and the viewer's material
    file), never swept with a session, so a later session finds the shape and skips the bake.
    With md the sights stream from the map-data tiles (models fetched from the map server);
    without it the legacy static dataset.
    Returns [] when there is nothing here, no models folder, or the model files are missing."""
    if not (out_dir and vfs_dir):
        return []
    d = data_ if data_ is not None else _data_for(md, frame, tx, ty)
    if not d or not len(d["sight_lon"]):
        return []
    import roads

    box = roads.tile_bbox(tx, ty)
    x, y = _sight_enu_xy(frame, d)
    sel = np.flatnonzero(roads.box_owns(box, x, y))
    if not len(sel):
        return []
    # out_dir = <user_dir>/temp/beamngEarth/<sid> (as buildings._custom_tile_entries)
    user_dir = os.path.dirname(os.path.dirname(os.path.dirname(out_dir)))
    cache_dir = os.path.dirname(out_dir)
    tex_vfs_dir = vfs_dir.rsplit("/", 1)[0] + "/threedmr_cache"
    shapes_dir = os.path.join(cache_dir, "threedmr_cache")   # (a session sweep never touches it)
    entries = []
    stream = bool(d.get("_stream"))
    for i in sel.tolist():
        model = d["sight_model"][i]
        mp = _stream_model_path(md, model) if stream else model_path(model)
        if not mp or not os.path.isfile(mp):
            continue
        try:
            st = os.stat(mp)
        except OSError:
            continue
        la, lo = float(d["sight_lat"][i]), float(d["sight_lon"][i])
        gz = float(np.asarray(elev(la, lo), np.float64))
        cid = _cid(model, float(d["sight_yaw"][i]), float(d["sight_scale"][i]),
                   f"{st.st_size}:{int(st.st_mtime)}")
        try:
            secs = _bake_sight(shapes_dir, cache_dir, user_dir, tex_vfs_dir, mp, model, cid,
                               float(d["sight_yaw"][i]), float(d["sight_scale"][i]))
        except Exception as ex:      # (one bad model must not lose the tile's others)
            log.warning("point object %s: %s: %s", model, type(ex).__name__, ex)
            continue
        pos = [round(float(x[i]), 2), round(float(y[i]), 2), round(gz, 2)]
        for sec in secs:
            entries.append({"shape": f"{tex_vfs_dir}/{sec['shape']}", "pos": list(pos)})
    return entries