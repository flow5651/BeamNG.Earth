"""Regional bare-earth DEM for the Udmurt Republic (UDGU weighted DEM fusion).

The base map here is built offline by tools/udmurtia_dem.py following Karavaev N.V. (2026),
"Metodika sozdaniya tsifrovoy modeli relyefa Udmurtii" (Vestnik UdGU, 36(1), 55-69,
DOI 10.35634/2412-9518-2026-36-1-55-69):

    z(x, y) = sum_k w_k(x, y) z_k(x, y) / sum_k w_k(x, y)

with the five sources FABDEM v1.2, GEDTM30, MERIT DEM, NASADEM and a Topo-to-Raster DEM from
EEKO vectors.  The published global accuracy for Udmurtia (Table 2) defines the constant
weights w_k = 1 / WRMSE_k^2 of the baseline model; tools/udmurtia_dem.py can also fit the local
error maps (Random Forest / XGBoost) of the paper when control points are supplied.  MERIT DEM
(password after registration) and EEKO (Roskadastr request) are optional local inputs, so the
default reproducible build uses the three openly downloadable sources FABDEM, GEDTM30 and
NASADEM.

The tile pack lives under <cache>/dem/udmurtia (or BNE_UDMURTIA_DEM):

    manifest.json                    what was built, the weights and the source metadata
    z12/<x>/<y>.f32z                 float32 512 x 512, Web-Mercator z12, row 0 north
                                     (earthfast f32_pack; .npy is read as a fallback)

dem.Dem overlays these tiles on Mapterhorn at z12; finer Mapterhorn/AWS tiles derive from that
z12 ancestor as everywhere else.  BNE_UDMURTIA=0 or BNE_UDMURTIA_DEM=off disables the pack.
"""
import hashlib
import json
import logging
import math
import os
import threading
from collections import OrderedDict

import numpy as np

import fast

log = logging.getLogger("earthd.udmurtia")

TILE = 512
ZOOM = 12                       # dem.GLOBAL_ZOOM: the tile level the pack is written at
SOURCE = "udmurtia"
FORMAT = "bne.udmurtia-dem/1"
RELEASE = "udgu-2026"
ENV = "BNE_UDMURTIA_DEM"
OFF = ("", "off", "0", "false", "no", "none")

# Table 2 of Karavaev (2026): weighted accuracy of the source DEMs over Udmurtia
# (117085 control points; EEKO heights carried weight 0.1).  WRMSE / WMAE / ME in metres.
UDGU_STATS = {
    "fabdem": (1.934, 1.081, 0.064),
    "gedtm30": (1.899, 1.092, 0.563),
    "merit": (2.303, 1.502, -1.270),
    "nasadem": (2.836, 2.015, -0.737),
    "eeko": (3.734, 2.774, 0.670),
}

# The sources shipped in the default open build and their licences (manifest/docs).
SOURCE_INFO = {
    "fabdem": {
        "name": "FABDEM v1.2",
        "licence": "CC BY-NC-SA 4.0 (University of Bristol / Fathom); commercial use by licence",
        "attribution": "Neal J., Hawker L. FABDEM V1-2, University of Bristol, 2023, "
                       "DOI 10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn",
    },
    "gedtm30": {
        "name": "GEDTM30 v1.2",
        "licence": "CC BY 4.0",
        "attribution": "Ho Y.-F., Hengl T. Global Ensemble Digital Terrain Model 30 m (GEDTM30), "
                       "2025-2026, DOI 10.5281/zenodo.18887460",
    },
    "merit": {
        "name": "MERIT DEM v1.0.3",
        "licence": "CC BY-NC 4.0 or ODbL 1.0 (University of Tokyo)",
        "attribution": "Yamazaki D. et al. A high-accuracy map of global terrain elevations, "
                       "GRL 44, 2017, DOI 10.1002/2017GL072874",
    },
    "nasadem": {
        "name": "NASADEM HGT v001",
        "licence": "NASA data, cite DOI 10.5067/MEASURES/NASADEM/NASADEM_HGT.001",
        "attribution": "NASA JPL, NASADEM Merged DEM Global 1 arc second V001, 2020",
    },
    "eeko": {
        "name": "EEKO Topo-to-Raster DEM",
        "licence": "Roskadastr / PPK Roskadastr terms (obtained on request)",
        "attribution": "Unified Electronic Cartographic Basis (EEKO), topo maps 1:100 000, "
                       "interpolated with ArcGIS Pro Topo-to-Raster; supplied by the user",
    },
}

UDGU_CITATION = (
    "Karavaev N.V. Metodika sozdaniya tsifrovoy modeli relyefa Udmurtii // Vestnik Udmurtskogo "
    "universiteta. Seriya Biologiya. Nauki o Zemle. 2026. T. 36, vyp. 1. S. 55-69. "
    "DOI 10.35634/2412-9518-2026-36-1-55-69"
)


def weights_from_rmse(rmse):
    """Normalised inverse-variance weights w_k = (1 / RMSE_k^2) / sum(1 / RMSE_j^2). Pure."""
    vals = {}
    for k, v in rmse.items():
        v = float(v)
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f"RMSE for {k!r} must be a positive finite number, got {v!r}")
        vals[k] = 1.0 / (v * v)
    total = sum(vals.values())
    return {k: v / total for k, v in vals.items()}


def global_weights(names=None):
    """The paper's constant baseline weights (Table 2) for the named sources (all by default)."""
    names = list(UDGU_STATS) if names is None else list(names)
    return weights_from_rmse({k: UDGU_STATS[k][0] for k in names})


def local_weights(errors, k_norm):
    """Spatial weights of the paper: w_k = 1 / (K_k * eps_k)^2.

    errors: {name: array-like of predicted absolute errors eps_k}; k_norm: {name: K_k}
    (K_k = MAE_k / mean(|eps_k|)).  Returns {name: float32 array}; non-finite / non-positive
    errors are replaced by the smallest positive predicted error so a DEM always keeps a weight.
    Pure."""
    out = {}
    for name, eps in errors.items():
        a = np.asarray(eps, np.float32)
        k = float(k_norm[name])
        if not math.isfinite(k) or k <= 0:
            raise ValueError(f"K for {name!r} must be positive, got {k!r}")
        good = np.isfinite(a) & (a > 0)
        eps_safe = np.where(good, a, np.nan)
        if good.any():
            eps_safe = np.where(good, a, float(np.nanmin(eps_safe)))
        else:
            eps_safe = np.ones_like(a, np.float32)
        eps_safe = np.maximum(eps_safe, 1e-3)
        out[name] = (1.0 / (k * eps_safe) ** 2).astype(np.float32)
    return out


def fuse(values, weights):
    """Weighted average of DEM arrays with optional per-cell weights.

    values: {name: array} or {name: (array, valid_mask)}; entries with None are ignored.
    weights: {name: scalar or array broadcastable to the value shape}.  Points where no
    source is valid (or the total weight is zero) are NaN in the result; the returned mask is
    True where a height was produced.  Designed for float32 512x512 tiles and for small test
    arrays alike.  Pure (besides NumPy)."""
    arrs = {}
    masks = {}
    for name, item in values.items():
        if item is None or name not in weights:
            continue
        if isinstance(item, tuple):
            a, ok = item
        else:
            a, ok = item, None
        a = np.asarray(a, np.float32)
        if ok is None:
            ok = np.isfinite(a)
        else:
            ok = np.asarray(ok, bool) & np.isfinite(a)
        arrs[name] = a
        masks[name] = ok
    if not arrs:
        return np.full((0, 0), np.nan, np.float32), np.zeros((0, 0), bool)
    shape = next(iter(arrs.values())).shape
    total = np.zeros(shape, np.float64)
    wsum = np.zeros(shape, np.float64)
    for name, a in arrs.items():
        w = np.asarray(weights[name], np.float64)
        if w.ndim == 0:
            w = np.full(shape, float(w), np.float64)
        else:
            w = np.broadcast_to(w, shape)
        w = np.where(w > 0, w, 0.0)
        m = masks[name] & (w > 0)
        total[m] += w[m] * a[m]
        wsum[m] += w[m]
    out = np.full(shape, np.nan, np.float32)
    ok = wsum > 0
    out[ok] = (total[ok] / wsum[ok]).astype(np.float32)
    return out, ok


def weights_mean(weights, values=None):
    """Arithmetic mean of weight arrays (used for normalising predicted error maps)."""
    if not weights:
        return 0.0
    return float(np.mean([np.asarray(w, np.float64).mean() for w in weights.values()]))


def tile_axes(z, x, y, size=TILE):
    """Pixel-centre lat / lon grids [size, size] of Web-Mercator tile (z, x, y), row 0 north.

    Matches hrdem.tile_lat_lon / dem's tile grid (fast dem_tile_axes) to float32 precision."""
    n = 2 ** z
    lon = (x + (np.arange(size, dtype=np.float64) + 0.5) / size) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * (y + (np.arange(size, dtype=np.float64) + 0.5)
                                                              / size) / n))))
    return np.broadcast_to(lat[:, None], (size, size)), np.broadcast_to(lon[None, :], (size, size))


def tile_bounds(z, x, y):
    """(south, west, north, east) of tile (z, x, y)."""
    n = 2 ** z
    lat = lambda yy: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yy / n))))    # noqa: E731
    return lat(y + 1), x / n * 360.0 - 180.0, lat(y), (x + 1) / n * 360.0 - 180.0


def tiles_for_bbox(bbox, z=ZOOM):
    """All Web-Mercator tiles (x, y) at zoom z intersecting bbox=(west, south, east, north)."""
    w, s, e, n = map(float, bbox)
    if not (w < e and s < n):
        raise ValueError(f"bad bbox {bbox!r}")
    return sorted(set(_tiles_in_bbox(w, s, e, n, z)))


def _tiles_in_bbox(w, s, e, n, z):
    # tile x from longitude, y from Mercator latitude
    nt = 2 ** z

    def xy(lat, lon):
        x = int(math.floor((lon + 180.0) / 360.0 * nt))
        y = int(math.floor((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * nt))
        return x, y

    x0, y0 = xy(n, w)
    x1, y1 = xy(s, e)
    x0 = max(0, min(nt - 1, x0))
    x1 = max(0, min(nt - 1, x1))
    y0 = max(0, min(nt - 1, y0))
    y1 = max(0, min(nt - 1, y1))
    return [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]


def pack_tile(a):
    """Packed bytes of a 512x512 float32 tile (earthfast f32_pack; lossless)."""
    fast.require(146, "the packed DEM mirror (f32_pack)")
    return bytes(fast._ef.f32_pack(np.ascontiguousarray(a, np.float32).ravel()))


def unpack_tile(data):
    """Heap array (512, 512) float32 of pack_tile's bytes."""
    fast.require(146, "the packed DEM mirror (f32_pack)")
    a = np.asarray(fast._ef.f32_unpack(data), dtype=np.float32)
    if a.size != TILE * TILE:
        raise ValueError(f"packed Udmurtia tile holds {a.size} values, expected {TILE * TILE}")
    return np.ascontiguousarray(a.reshape(TILE, TILE), np.float32)


class UdmurtiaDem:
    """Read-only access to a built Udmurtia tile pack (see module docstring)."""

    def __init__(self, root):
        self.root = str(root)
        self.ok = False
        self.ident = ""
        self.release = RELEASE
        self.bbox = None
        self.tiles = frozenset()
        self.manifest = None
        self._lock = threading.Lock()
        self._cache = OrderedDict()
        try:
            with open(os.path.join(self.root, "manifest.json"), "rb") as fh:
                raw = fh.read()
            doc = json.loads(raw.decode("utf-8"))
            if doc.get("format") != FORMAT:
                raise ValueError(f"unknown format {doc.get('format')!r}")
            tiles = doc.get("tiles")
            if not isinstance(tiles, list) or not tiles:
                raise ValueError("manifest has no tiles")
            ts = frozenset((int(t[0]), int(t[1])) for t in tiles)
            self.manifest = doc
            self.tiles = ts
            self.ident = str(doc.get("ident") or hashlib.sha256(raw).hexdigest()[:12])
            self.release = str(doc.get("release") or RELEASE)
            self.bbox = tuple(doc["bbox"]) if doc.get("bbox") else None
            self.ok = True
        except FileNotFoundError:
            log.debug("Udmurtia DEM pack not built at %s", self.root)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as e:
            log.warning("Udmurtia DEM pack at %s is unusable: %s", self.root, e)

    def covers(self, z, x, y):
        return bool(self.ok and z == ZOOM and (int(x), int(y)) in self.tiles)

    def _path(self, x, y):
        base = os.path.join(self.root, "z12", str(int(x)), str(int(y)))
        for ext in (".f32z", ".npy"):
            if os.path.exists(base + ext):
                return base + ext
        return None

    def tile(self, z, x, y):
        """(heights float32 [512, 512], valid bool [512, 512]) on dem.py's grid, or None."""
        if not self.covers(z, x, y):
            return None
        key = (int(x), int(y))
        with self._lock:
            got = self._cache.get(key)
            if got is not None:
                self._cache.move_to_end(key)
        if got is None:
            path = self._path(*key)
            if path is None:
                return None
            try:
                if path.endswith(".f32z"):
                    with open(path, "rb") as fh:
                        a = unpack_tile(fh.read())
                else:
                    a = np.asarray(np.load(path, allow_pickle=False), np.float32)
                    if a.shape != (TILE, TILE):
                        raise ValueError(f"tile {key} has shape {a.shape}")
                    a = np.ascontiguousarray(a)
            except (OSError, ValueError) as e:
                log.warning("Udmurtia DEM tile %s/%s/%s unreadable: %s", ZOOM, x, y, e)
                return None
            ok = np.isfinite(a)
            if not ok.any():
                return None
            got = (a, ok)
            with self._lock:
                self._cache[key] = got
                while len(self._cache) > 16:
                    self._cache.popitem(last=False)
        return got

    def close(self):
        self._cache.clear()


_ACTIVE_IDENT = None


def active_ident():
    """Ident of the Udmurtia pack the last open_dem() loaded (None: no pack / disabled)."""
    return _ACTIVE_IDENT


def open_dem(cache_dir):
    """UdmurtiaDem from BNE_UDMURTIA_DEM (path, or off/0) else <cache_dir>/udmurtia; None if off/absent.

    BNE_UDMURTIA=0 (or off/false/no) disables the pack as well.  The loaded ident is kept in
    active_ident() so plan / CIP keys derived from the heights change with the pack."""
    global _ACTIVE_IDENT
    _ACTIVE_IDENT = None
    if os.environ.get("BNE_UDMURTIA", "1").strip().lower() in OFF:
        return None
    v = os.environ.get(ENV)
    if v is not None:
        s = v.strip()
        if s.lower() in OFF:
            return None
        root = s
    else:
        root = os.path.join(cache_dir, "udmurtia")
    u = UdmurtiaDem(root)
    if u.ok:
        _ACTIVE_IDENT = u.ident
        return u
    return None
