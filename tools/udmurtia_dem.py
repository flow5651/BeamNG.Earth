#!/usr/bin/env python3
"""Build the Udmurtia fused DEM tile pack for earthd (server/udmurtia.py).

The method follows Karavaev N.V. (2026), "Metodika sozdaniya tsifrovoy modeli relyefa
Udmurtii", Vestnik UdGU 36(1), 55-69, DOI 10.35634/2412-9518-2026-36-1-55-69:

    z(x, y) = sum_k w_k(x, y) z_k(x, y) / sum_k w_k(x, y)

* Global weighting (default, fully reproducible from the paper's Table 2):
  w_k = 1 / WRMSE_k^2 over the sources present.  The default open build uses the
  three freely downloadable sources FABDEM v1.2, GEDTM30 v1.2 and NASADEM; MERIT DEM
  (registration) and EEKO Topo-to-Raster (Roskadastr request) can be added as local
  GeoTIFF inputs (`--merit-dem`, `--eeko-dem`).
* Local ML weighting (`--method rf|xgb --control-points FILE`): absolute height errors
  of every source are predicted from terrain / land-cover predictors (Table 3 of the
  paper, computed here from FABDEM + ESA WorldCover + ETH Global Canopy Height 2020),
  then w_k = 1 / (K_k eps_k)^2 with K_k = WMAE_k / mean(|eps_k|).  `--signed-correction`
  additionally trains signed-error models for MERIT/NASADEM and subtracts the predicted
  signed error from those sources before fusion (the paper's best variant).

Output pack layout (read by server/udmurtia.py, overlaid by server/dem.py on z12):

    <out>/manifest.json              format bne.udmurtia-dem/1, ident, weights, sources, tiles
    <out>/z12/<x>/<y>.f32z           float32 512 x 512, Web-Mercator z12, row 0 north

Usage (default Udmurtia bbox with ~3 km margin, 2301 z12 tiles):

    python tools/udmurtia_dem.py --out ~/.cache/beamng-earth/dem/udmurtia \
        --source-cache ~/.cache/beamng-earth/udmurtia-src --resume

No GDAL/rasterio is needed: GeoTIFFs are read through server/cog.py (range reads for
remote COGs, local file reads for FABDEM/NASADEM and optional local inputs).  All
inputs must be north-up EPSG:4326 GeoTIFFs; the paper's GSK-2011/23.11 m grid is
replaced by the z12 Web-Mercator grid earthd actually serves (~10.7 m at 56 N).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT / "server"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
try:        # (first: numpy's AVX-512 kernels held back before anything imports numpy)
    import npyfirst  # noqa: E402,F401
except ImportError:
    pass

import cog  # noqa: E402
import netfetch  # noqa: E402
import rangeread  # noqa: E402
import udmurtia  # noqa: E402
import udmurtia_predictors as predictors  # noqa: E402

TILE = udmurtia.TILE
ZOOM = udmurtia.ZOOM
DEFAULT_BBOX = (51.09, 55.82, 54.47, 58.58)     # Udmurtia OSM outline + ~3 km margin
DEFAULT_SOURCES = ("fabdem", "gedtm30", "nasadem")
SOURCE_ORDER = ("fabdem", "gedtm30", "merit", "nasadem", "eeko")
SIGNED_SOURCES = ("merit", "nasadem")

FABDEM_BASE = "https://huggingface.co/buckets/links-ads/fabdem/resolve/tiles/{block}/{name}"
GEDTM30_URL = ("https://s3.opengeohub.org/global/dtm/v1.2/"
               "gedtm_rf_m_30m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif")
NASADEM_BASE = "https://opentopography.s3.sdsc.edu/raster/NASADEM/NASADEM_be/{name}"
WORLDCOVER_BASE = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                   "ESA_WorldCover_10m_2021_v200_{name}_Map.tif")
CANOPY_BASE = ("https://s3-west.nrp-nautilus.io/public-land-cover/canopy-height-2020/"
               "height/tiles/ETH_GlobalCanopyHeight_10m_2020_{name}_Map.tif")

CACHE_BYTES = 128 * 1024 * 1024        # decoded GeoTIFF blocks kept in memory


# --- names and downloads -------------------------------------------------------------------------
def _lat_tag(v):
    return f"{'N' if v >= 0 else 'S'}{abs(int(v)):02d}"


def _lon_tag(v):
    return f"{'E' if v >= 0 else 'W'}{abs(int(v)):03d}"


def fabdem_tile_name(lat, lon):
    return f"{_lat_tag(lat)}{_lon_tag(lon)}_FABDEM_V1-2.tif"


def fabdem_block_name(lat, lon):
    la0 = int(math.floor(lat / 10.0) * 10)
    lo0 = int(math.floor(lon / 10.0) * 10)
    return f"{_lat_tag(la0)}{_lon_tag(lo0)}-{_lat_tag(la0 + 10)}{_lon_tag(lo0 + 10)}_FABDEM_V1-2"


def nasadem_tile_name(lat, lon):
    return f"NASADEM_HGT_{_lat_tag(lat).lower()}{_lon_tag(lon).lower()}.tif"


def degree_tiles(bbox):
    """(lat, lon) integer south-west corners of the 1-degree source tiles covering bbox."""
    w, s, e, n = map(float, bbox)
    return [(la, lo) for la in range(int(math.floor(s)), int(math.floor(n)) + 1)
            for lo in range(int(math.floor(w)), int(math.floor(e)) + 1)]


def download_file(url, dest, *, timeout=120, log=print, tries=3):
    """Fetch url to dest (kept when already present); returns dest."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    last = None
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BeamNG.Earth udmurtia_dem/1"})
            total = 0
            with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    total += len(chunk)
            if total <= 0:
                raise IOError("empty response")
            os.replace(part, dest)
            return dest
        except Exception as e:      # (network errors, HTTP errors, short reads)
            last = e
            log(f"download failed ({attempt}/{tries}): {url}: {e}")
            try:
                os.remove(part)
            except OSError:
                pass
            if attempt < tries:
                time.sleep(min(5 * attempt, 15))
    raise RuntimeError(f"cannot download {url}: {last}")


def ensure_fabdem(source_cache, bbox, log=print):
    """Local paths of the FABDEM 1-degree tiles covering bbox (downloaded when absent)."""
    out = []
    for la, lo in degree_tiles(bbox):
        name = fabdem_tile_name(la, lo)
        block = fabdem_block_name(la, lo)
        url = FABDEM_BASE.format(block=block, name=name)
        out.append(download_file(url, os.path.join(source_cache, "fabdem", name), log=log))
    return out


def ensure_nasadem(source_cache, bbox, log=print):
    """Local paths of the NASADEM 1-degree tiles covering bbox (downloaded when absent)."""
    out = []
    for la, lo in degree_tiles(bbox):
        name = nasadem_tile_name(la, lo)
        out.append(download_file(NASADEM_BASE.format(name=name),
                                 os.path.join(source_cache, "nasadem", name), log=log))
    return out


# --- local / remote GeoTIFF sampling --------------------------------------------------------------
class LocalRange:
    """rangeread.RemoteFile stand-in over a local file (Cog reads its header and tiles)."""

    def __init__(self, path):
        self.path = str(path)
        self.size = os.path.getsize(self.path)

    def read(self, start, end, kind="demand"):
        start, end = max(0, int(start)), min(int(end), self.size)
        if end <= start:
            return b""
        with open(self.path, "rb") as fh:
            fh.seek(start)
            return fh.read(end - start)


def cog_bounds(c):
    """(west, south, east, north) of a north-up Cog; raises when it has no georeferencing."""
    if c.x0 is None or c.sx is None or c.sy is None or c.sx <= 0 or c.sy <= 0:
        raise ValueError("GeoTIFF has no north-up pixel georeferencing")
    return (float(c.x0), float(c.y0 - c.height * c.sy),
            float(c.x0 + c.width * c.sx), float(c.y0))


def open_local_cog(path, tiles=None):
    c = cog.Cog(LocalRange(path), tiles=tiles)
    if c.epsg not in (None, 4326):
        raise ValueError(f"{path}: EPSG:{c.epsg} is not supported; provide a north-up EPSG:4326 GeoTIFF")
    return c


def open_remote_cog(url, cache_dir, fetcher, tiles=None):
    remote = rangeread.RemoteFile(url, None, cache_dir, fetcher)
    c = cog.Cog(remote, tiles=tiles)
    if c.epsg not in (None, 4326):
        raise ValueError(f"{url}: EPSG:{c.epsg} is not supported")
    return c


def sample_cog_points(c, lat, lon, *, nearest=False, chunk=300000):
    """Values and validity of c at WGS84 lat/lon arrays (bilinear, or nearest pixel)."""
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    shape = np.broadcast_shapes(lat.shape, lon.shape)
    la, lo = np.broadcast_arrays(lat, lon)
    fl, fo = la.ravel(), lo.ravel()
    out = np.full(fl.size, np.nan, np.float32)
    ok = np.zeros(fl.size, bool)
    for i in range(0, fl.size, chunk):
        sl = slice(i, min(fl.size, i + chunk))
        col, row = c.pixel_of(fo[sl], fl[sl])
        if nearest:
            v, o = c.sample_nearest(col, row)
        else:
            v, o = c.sample_bilinear(col - 0.5, row - 0.5)
        out[sl], ok[sl] = v, o
    return out.reshape(shape), ok.reshape(shape)


class CogSampler:
    """A single Cog as a sampler: sample(lat, lon) -> (float32 values, bool valid)."""

    def __init__(self, c, label="cog", nearest=False):
        self.cog = c
        self.label = label
        self.name = label
        self.nearest = nearest

    def sample(self, lat, lon):
        return sample_cog_points(self.cog, lat, lon, nearest=self.nearest)


class MosaicSampler:
    """Several non-overlapping north-up Cogs; each point is sampled from the file holding it."""

    def __init__(self, cogs, label="mosaic", nearest=False):
        self.label = label
        self.name = label
        self.nearest = nearest
        self.parts = [(c, cog_bounds(c)) for c in cogs]

    def sample(self, lat, lon):
        lat = np.asarray(lat, np.float64)
        lon = np.asarray(lon, np.float64)
        shape = np.broadcast_shapes(lat.shape, lon.shape)
        la, lo = np.broadcast_arrays(lat, lon)
        fl, fo = la.ravel(), lo.ravel()
        out = np.full(fl.size, np.nan, np.float32)
        ok = np.zeros(fl.size, bool)
        for c, (w, s, e, n) in self.parts:
            inside = (fo >= w - 1e-12) & (fo <= e + 1e-12) & (fl >= s - 1e-12) & (fl <= n + 1e-12) & ~ok
            if not inside.any():
                continue
            idx = np.nonzero(inside)[0]
            v, o = sample_cog_points(c, fl[idx], fo[idx], nearest=self.nearest)
            if o.any():
                gi = idx[o]
                out[gi] = v[o]
                ok[gi] = True
        return out.reshape(shape), ok.reshape(shape)


def open_local_mosaic(path, label, tiles=None):
    """MosaicSampler over a GeoTIFF file or a directory of GeoTIFFs."""
    p = Path(path)
    if p.is_dir():
        files = sorted(str(q) for q in p.iterdir() if q.suffix.lower() in (".tif", ".tiff"))
    elif p.is_file():
        files = [str(p)]
    else:
        raise FileNotFoundError(path)
    if not files:
        raise ValueError(f"{path}: no GeoTIFF files")
    return MosaicSampler([open_local_cog(f, tiles=tiles) for f in files], label)


def sample_source_grid(sampler, lat_axis, lon_axis, band_rows=64):
    """Sampler values on a regular north-up grid (rows lat_axis, cols lon_axis), in row bands."""
    rows, cols = len(lat_axis), len(lon_axis)
    out = np.full((rows, cols), np.nan, np.float32)
    ok = np.zeros((rows, cols), bool)
    for r0 in range(0, rows, band_rows):
        r1 = min(rows, r0 + band_rows)
        la = np.broadcast_to(np.asarray(lat_axis[r0:r1], np.float64)[:, None], (r1 - r0, cols))
        lo = np.broadcast_to(np.asarray(lon_axis, np.float64)[None, :], (r1 - r0, cols))
        v, o = sampler.sample(la, lo)
        out[r0:r1], ok[r0:r1] = v, o
    return out, ok


def _tile_names(bbox, step=3):
    w, s, e, n = map(float, bbox)
    la0 = int(math.floor(s / step)) * step
    la1 = int(math.floor(n / step)) * step
    lo0 = int(math.floor(w / step)) * step
    lo1 = int(math.floor(e / step)) * step
    return [(la, lo) for la in range(la0, la1 + 1, step) for lo in range(lo0, lo1 + 1, step)]


def open_tile_mosaic(bbox, url_tmpl, cache_subdir, source_cache, fetcher, tiles, label, nearest=False,
                     log=print):
    """Remote 3-degree COG mosaic (ESA WorldCover, ETH canopy height) covering bbox."""
    cogs = []
    for la, lo in _tile_names(bbox, 3):
        name = f"{_lat_tag(la)}{_lon_tag(lo)}"
        try:
            c = open_remote_cog(url_tmpl.format(name=name),
                                os.path.join(source_cache, cache_subdir, name), fetcher, tiles)
            cogs.append(c)
        except Exception as e:      # (a missing tile / network trouble: predictor simply absent there)
            log(f"{label} tile {name} unavailable: {e}")
    if not cogs:
        return None
    return MosaicSampler(cogs, label, nearest=nearest)


# --- control points and local ML models -----------------------------------------------------------
def read_control_points(path):
    """(lat, lon, z) float64 arrays from CSV/TSV or JSON/GeoJSON control points.

    CSV columns (case-insensitive): lat/latitude, lon/longitude, elevation/z/height/h.
    JSON: a list of objects with those keys or a GeoJSON FeatureCollection of Point features."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    rows = []
    if p.suffix.lower() in (".json", ".geojson"):
        doc = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and doc.get("type") == "FeatureCollection":
            for f in doc.get("features", []):
                g = f.get("geometry") or {}
                pr = f.get("properties") or {}
                if g.get("type") != "Point":
                    continue
                c = g.get("coordinates") or []
                if len(c) >= 2:
                    rows.append((pr.get("lat", c[1]), pr.get("lon", c[0]),
                                 pr.get("elevation", pr.get("z", pr.get("height", pr.get("h"))))))
        elif isinstance(doc, list):
            for it in doc:
                if isinstance(it, dict):
                    rows.append((it.get("lat", it.get("latitude")), it.get("lon", it.get("longitude")),
                                 it.get("elevation", it.get("z", it.get("height", it.get("h"))))))
        else:
            raise ValueError(f"{path}: expected a JSON list or GeoJSON FeatureCollection")
    else:
        with open(p, newline="", encoding="utf-8-sig") as fh:
            sample = fh.read(4096)
            fh.seek(0)
            delim = "\t" if "\t" in sample.splitlines()[0] and "," not in sample.splitlines()[0] else ","
            rd = csv.DictReader(fh, delimiter=delim)
            if not rd.fieldnames:
                raise ValueError(f"{path}: empty CSV")
            names = {n.strip().lower(): n for n in rd.fieldnames}

            def pick(*keys):
                for k in keys:
                    if k in names:
                        return names[k]
                return None
            c_lat, c_lon = pick("lat", "latitude", "y"), pick("lon", "longitude", "x")
            c_z = pick("elevation", "elev", "z", "height", "h", "elevation_m", "высота")
            if not (c_lat and c_lon and c_z):
                raise ValueError(f"{path}: CSV needs lat, lon and elevation/z columns, got {rd.fieldnames}")
            for row in rd:
                try:
                    rows.append((float(row[c_lat]), float(row[c_lon]), float(row[c_z])))
                except (TypeError, ValueError):
                    continue
    out = []
    for la, lo, z in rows:
        try:
            la, lo, z = float(la), float(lo), float(z)
        except (TypeError, ValueError):
            continue
        if math.isfinite(la) and math.isfinite(lo) and math.isfinite(z) and -90 <= la <= 90 and -180 <= lo <= 180:
            out.append((la, lo, z))
    if not out:
        raise ValueError(f"{path}: no valid control points (lat, lon, elevation)")
    arr = np.asarray(out, np.float64)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def predictor_features_at(pr, meta, lat, lon, lc_sampler=None, canopy_sampler=None):
    """Predictor matrix [N, len(PREDICTOR_NAMES)] at lat/lon (Table 3 of the paper)."""
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    shape = np.broadcast_shapes(lat.shape, lon.shape)
    cols = []
    for name in predictors.PREDICTOR_NAMES:
        if name == "landcover":
            if lc_sampler is None:
                a = np.zeros(shape, np.float32)
            else:
                v, ok = lc_sampler.sample(lat, lon)
                a = np.where(ok, v, 0.0).astype(np.float32)
        elif name == "canopy":
            if canopy_sampler is None:
                a = np.zeros(shape, np.float32)
            else:
                v, ok = canopy_sampler.sample(lat, lon)
                a = np.where(ok, v, 0.0).astype(np.float32)
        else:
            a = predictors.sample_grid(pr[name], lat, lon, meta).astype(np.float32)
        cols.append(np.asarray(a, np.float32).ravel())
    return np.column_stack(cols).astype(np.float32)


def make_regressor(method, n_estimators=None, random_state=0, **kwargs):
    """RF / XGBoost regressor with the paper's settings (overridable for tests)."""
    if method == "rf":
        from sklearn.ensemble import RandomForestRegressor
        kw = dict(n_estimators=n_estimators or 150, max_depth=20, min_samples_split=5,
                  min_samples_leaf=2, n_jobs=-1, random_state=random_state)
        kw.update(kwargs)
        return RandomForestRegressor(**kw)
    if method == "xgb":
        try:
            from xgboost import XGBRegressor
        except ImportError as e:
            raise RuntimeError("xgboost is required for --method xgb (pip install xgboost)") from e
        kw = dict(n_estimators=n_estimators or 200, max_depth=10, learning_rate=0.07,
                  n_jobs=-1, random_state=random_state)
        kw.update(kwargs)
        return XGBRegressor(**kw)
    raise ValueError(f"unknown ML method {method!r} (use rf or xgb)")


class LocalModels:
    """Fitted absolute (and optional signed) error models for every source DEM."""

    def __init__(self, sources, models_abs, models_signed, k_norm, diagnostics, method):
        self.sources = list(sources)
        self.models_abs = models_abs
        self.models_signed = models_signed
        self.k_norm = k_norm
        self.diagnostics = diagnostics
        self.method = method

    def predict_abs(self, X):
        out = {}
        for name in self.sources:
            p = np.asarray(self.models_abs[name].predict(X), np.float32)
            out[name] = np.maximum(np.abs(p), 1e-3)
        return out

    def predict_signed(self, name, X):
        m = self.models_signed.get(name)
        if m is None:
            return np.zeros(len(X), np.float32)
        return np.asarray(m.predict(X), np.float32)


def fit_local_models(sources, samplers, lat, lon, z, X, method="rf", signed_sources=(), *,
                     n_estimators=None, model_kwargs=None, log=print):
    """Fit absolute error models (and signed ones for signed_sources) on control points."""
    model_kwargs = model_kwargs or {}
    lat, lon, z = (np.asarray(a, np.float64) for a in (lat, lon, z))
    X = np.asarray(X, np.float32)
    if X.ndim != 2 or X.shape[0] != lat.size:
        raise ValueError(f"feature matrix {X.shape} does not match {lat.size} control points")
    models_abs, models_signed, k_norm, diag = {}, {}, {}, {}
    for name in sources:
        v, ok = samplers[name].sample(lat, lon)
        good = np.asarray(ok, bool) & np.isfinite(v) & np.isfinite(z)
        if int(good.sum()) < 2:
            raise ValueError(f"source {name!r}: fewer than 2 valid control points ({int(good.sum())})")
        err = (v[good] - z[good]).astype(np.float64)
        Xg = X[good]
        m = make_regressor(method, n_estimators=n_estimators, **model_kwargs)
        m.fit(Xg, np.abs(err))
        pred_abs = np.maximum(np.abs(np.asarray(m.predict(Xg), np.float64)), 1e-3)
        wmae = udmurtia.UDGU_STATS[name][1]
        k_norm[name] = float(wmae / max(float(pred_abs.mean()), 1e-3))
        models_abs[name] = m
        diag[name] = {"n": int(good.sum()), "mae": float(np.abs(err).mean()),
                      "rmse": float(np.sqrt((err * err).mean())), "k": k_norm[name]}
        if name in signed_sources:
            sm = make_regressor(method, n_estimators=n_estimators, **model_kwargs)
            sm.fit(Xg, err)
            models_signed[name] = sm
        log(f"local model {name}: n={diag[name]['n']} MAE={diag[name]['mae']:.3f} m "
            f"K={k_norm[name]:.3f}")
    return LocalModels(sources, models_abs, models_signed, k_norm, diag, method)


# --- tile fusion and pack writing ------------------------------------------------------------------
def fuse_tile_global(x, y, samplers, sources, weights, *, tile=TILE):
    """(heights, valid) 512x512 z12 tile (x, y) by global weighted averaging."""
    lat, lon = udmurtia.tile_axes(ZOOM, x, y, tile)
    vals = {}
    for name in sources:
        v, ok = samplers[name].sample(lat, lon)
        vals[name] = (v, ok) if ok.any() else None
    return udmurtia.fuse(vals, weights)


def fuse_tile_local(x, y, samplers, sources, models, pr, meta, lc_sampler=None, canopy_sampler=None,
                    *, signed_correction=False, tile=TILE):
    """(heights, valid) 512x512 z12 tile fused with locally predicted error weights."""
    lat, lon = udmurtia.tile_axes(ZOOM, x, y, tile)
    X = predictor_features_at(pr, meta, lat, lon, lc_sampler, canopy_sampler)
    errs = models.predict_abs(X)
    errors = {k: v.reshape(tile, tile) for k, v in errs.items()}
    weights = udmurtia.local_weights(errors, models.k_norm)
    vals = {}
    for name in sources:
        v, ok = samplers[name].sample(lat, lon)
        if signed_correction and name in models.models_signed:
            v = (v - models.predict_signed(name, X).reshape(tile, tile)).astype(np.float32)
        vals[name] = (v, ok) if ok.any() else None
    return udmurtia.fuse(vals, weights)


def tile_path(root, x, y, ext=".f32z"):
    return os.path.join(str(root), "z12", str(int(x)), f"{int(y)}{ext}")


def write_tile(root, x, y, a):
    """Write float32 [512, 512] tile a as z12/<x>/<y>.f32z (atomic replace)."""
    path = tile_path(root, x, y)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(udmurtia.pack_tile(a))
    os.replace(tmp, path)
    return path


def compute_ident(cfg):
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def build_pack(out_dir, bbox, samplers, sources, weights, *, method="global", tile_fuser=None,
               tiles=None, resume=False, limit=0, extra_manifest=None, log=print):
    """Fuse the tiles of bbox into out_dir (pack + manifest); returns the manifest dict.

    samplers: {source name: sampler}; tile_fuser(x, y) -> (heights, valid) (defaults to global
    fusion with `weights`).  tiles: optional explicit [(x, y)] list; default tiles_for_bbox(bbox).
    resume: keep existing .f32z tiles; limit: process at most N missing tiles (smoke tests)."""
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        raise ValueError("bbox must be (west, south, east, north)")
    bbox = tuple(float(v) for v in bbox)
    planned = list(tiles) if tiles is not None else udmurtia.tiles_for_bbox(bbox, ZOOM)
    planned = sorted(set((int(x), int(y)) for x, y in planned))
    order = sorted(planned, key=lambda t: (t[1], t[0]))        # row-major: reuses source blocks
    if tile_fuser is None:
        def tile_fuser(x, y):
            return fuse_tile_global(x, y, samplers, sources, weights)
    os.makedirs(os.path.join(str(out_dir), "z12"), exist_ok=True)
    done, written, failed = [], 0, 0
    todo = [t for t in order if not (resume and os.path.exists(tile_path(out_dir, *t)))]
    if limit and limit > 0:
        todo = todo[:int(limit)]
    total = len(todo)
    t0 = time.monotonic()
    for i, (x, y) in enumerate(todo, 1):
        try:
            a, ok = tile_fuser(x, y)
        except Exception as e:      # (a bad tile does not abort the whole regional build)
            failed += 1
            log(f"tile {ZOOM}/{x}/{y} failed: {type(e).__name__}: {e}")
            continue
        if a is None or not np.isfinite(a).any():
            log(f"tile {ZOOM}/{x}/{y}: no valid heights, skipped")
            continue
        a = np.ascontiguousarray(a, np.float32)
        write_tile(out_dir, x, y, a)
        done.append((x, y))
        written += 1
        if i == 1 or i % 25 == 0 or i == total:
            dt = time.monotonic() - t0
            rate = i / dt if dt > 0 else 0.0
            eta = (total - i) / rate if rate > 0 else 0.0
            log(f"[{i}/{total}] tile {ZOOM}/{x}/{y}  {rate:.2f} tiles/s  ETA {eta / 60:.1f} min")
    present = sorted(set(done) | {(x, y) for x, y in planned
                                  if os.path.exists(tile_path(out_dir, x, y))})
    if not present:
        raise RuntimeError("no tiles were written")
    cfg = {
        "format": udmurtia.FORMAT,
        "zoom": ZOOM,
        "tile": TILE,
        "bbox": list(bbox),
        "weighting": method,
        "sources": list(sources),
        "weights": {k: round(float(v), 12) for k, v in sorted(weights.items())},
        "tiles": [list(t) for t in present],
    }
    if extra_manifest:
        for k, v in extra_manifest.items():
            if k not in ("ident", "tiles", "format", "zoom", "tile", "bbox"):
                cfg[k] = v
    ident = compute_ident(cfg)
    doc = {
        "format": udmurtia.FORMAT,
        "release": udmurtia.RELEASE,
        "ident": ident,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zoom": ZOOM,
        "tile": TILE,
        "bbox": list(bbox),
        "weighting": method,
        "sources": list(sources),
        "weights": {k: float(v) for k, v in sorted(weights.items())},
        "stats": {k: {"wrmse": udmurtia.UDGU_STATS[k][0], "wmae": udmurtia.UDGU_STATS[k][1],
                      "me": udmurtia.UDGU_STATS[k][2]} for k in sources},
        "source_info": {k: udmurtia.SOURCE_INFO[k] for k in sources},
        "citation": udmurtia.UDGU_CITATION,
        "tiles": [list(t) for t in present],
    }
    if extra_manifest:
        doc.update(extra_manifest)
    doc["ident"] = ident
    doc["tiles"] = [list(t) for t in present]
    man = os.path.join(str(out_dir), "manifest.json")
    tmp = f"{man}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1, sort_keys=False)
        fh.write("\n")
    os.replace(tmp, man)
    log(f"pack {out_dir}: {len(present)} tiles, ident {ident}, {written} written, {failed} failed")
    return doc


# --- CLI -------------------------------------------------------------------------------------------
def _parse_signed(text):
    return tuple(s.strip() for s in str(text or "").split(",") if s.strip())


def _open_sources(args, samplers, sources, source_cache, fetcher, tiles, log):
    """Download/open the source DEMs into samplers; returns the ordered source names."""
    fab_paths = ensure_fabdem(source_cache, args.bbox, log=log)
    samplers["fabdem"] = MosaicSampler([open_local_cog(p, tiles) for p in fab_paths], "fabdem")
    nas_paths = ensure_nasadem(source_cache, args.bbox, log=log)
    samplers["nasadem"] = MosaicSampler([open_local_cog(p, tiles) for p in nas_paths], "nasadem")
    gedtm_cache = os.path.join(source_cache, "gedtm")
    samplers["gedtm30"] = CogSampler(
        open_remote_cog(GEDTM30_URL, gedtm_cache, fetcher, tiles), "gedtm30")
    if args.merit_dem:
        samplers["merit"] = open_local_mosaic(args.merit_dem, "merit", tiles)
    if args.eeko_dem:
        samplers["eeko"] = open_local_mosaic(args.eeko_dem, "eeko", tiles)
    return [n for n in SOURCE_ORDER if n in samplers and (n in DEFAULT_SOURCES or
                                                          (n == "merit" and args.merit_dem) or
                                                          (n == "eeko" and args.eeko_dem))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.path.expanduser("~/.cache/beamng-earth"), "dem", "udmurtia"),
                    help="output pack directory (earthd reads <cache>/dem/udmurtia by default)")
    ap.add_argument("--bbox", nargs=4, type=float, default=list(DEFAULT_BBOX), metavar=("W", "S", "E", "N"),
                    help="west south east north in degrees (default: Udmurtia + ~3 km)")
    ap.add_argument("--source-cache", default=os.path.join(os.path.expanduser("~/.cache/beamng-earth"),
                                                           "udmurtia-src"),
                    help="directory for downloaded FABDEM/NASADEM tiles and COG block caches")
    ap.add_argument("--merit-dem", default=None, help="optional MERIT DEM GeoTIFF file or directory (EPSG:4326)")
    ap.add_argument("--eeko-dem", default=None, help="optional EEKO Topo-to-Raster GeoTIFF file/dir (EPSG:4326)")
    ap.add_argument("--method", choices=("global", "rf", "xgb"), default="global",
                    help="global Table-2 weights (default) or local error-model weighting")
    ap.add_argument("--control-points", default=None, help="CSV/JSON/GeoJSON control points for --method rf|xgb")
    ap.add_argument("--signed-correction", action="store_true",
                    help="with --method rf|xgb: subtract predicted signed error from MERIT/NASADEM")
    ap.add_argument("--signed-sources", default=",".join(SIGNED_SOURCES),
                    help="sources corrected by --signed-correction (default: merit,nasadem)")
    ap.add_argument("--predictor-step-arcsec", type=float, default=4.0,
                    help="grid step of terrain predictor rasters for local ML (default: 4 arcsec)")
    ap.add_argument("--trees", type=int, default=None, help="override the number of trees (tests)")
    ap.add_argument("--no-landcover", action="store_true", help="do not sample ESA WorldCover predictors")
    ap.add_argument("--no-canopy", action="store_true", help="do not sample ETH canopy-height predictors")
    ap.add_argument("--resume", action="store_true", help="keep already written .f32z tiles")
    ap.add_argument("--limit", type=int, default=0, help="process at most N tiles (smoke test)")
    args = ap.parse_args(argv)

    def log(msg):
        print(f"[udmurtia_dem] {msg}", flush=True)

    args.out = os.path.abspath(os.path.expanduser(args.out))
    args.source_cache = os.path.abspath(os.path.expanduser(args.source_cache))
    os.makedirs(args.source_cache, exist_ok=True)
    if args.method != "global" and not args.control_points:
        ap.error("--method rf/xgb needs --control-points FILE")

    fetcher = netfetch.Fetcher()
    tiles_cache = cog.TileCache(CACHE_BYTES)
    samplers = {}
    sources = _open_sources(args, samplers, list(DEFAULT_SOURCES), args.source_cache, fetcher, tiles_cache, log)
    weights = udmurtia.global_weights(sources)
    log(f"sources: {', '.join(sources)}; global weights: " +
        ", ".join(f"{k}={v:.4f}" for k, v in weights.items()))

    tile_fuser = None
    extra = {
        "generator": "tools/udmurtia_dem.py",
        "grid": "Web-Mercator z12 512x512 (EPSG:3857 tiles, WGS84 lat/lon)",
        "method": "Karavaev (2026) weighted fusion; Table 2 global weights" if args.method == "global"
                  else f"Karavaev (2026) local error weights ({args.method})",
    }
    if args.method != "global":
        lat_c, lon_c, z_c = read_control_points(args.control_points)
        log(f"control points: {lat_c.size}")
        log(f"sampling FABDEM on predictor grid ({args.predictor_step_arcsec:g} arcsec)...")
        lat_axis, lon_axis, meta = predictors.grid_axes(args.bbox, args.predictor_step_arcsec)
        fab_h, fab_ok = sample_source_grid(samplers["fabdem"], lat_axis, lon_axis)
        if not fab_ok.any():
            raise RuntimeError("FABDEM has no valid values on the predictor grid")
        log(f"computing terrain predictors on {len(lat_axis)}x{len(lon_axis)} grid...")
        pr = predictors.compute_predictors(fab_h, lat_axis, lon_axis)
        lc_sampler = canopy_sampler = None
        if not args.no_landcover:
            lc_sampler = open_tile_mosaic(args.bbox, WORLDCOVER_BASE, "worldcover", args.source_cache,
                                          fetcher, tiles_cache, "worldcover", nearest=True, log=log)
        if not args.no_canopy:
            canopy_sampler = open_tile_mosaic(args.bbox, CANOPY_BASE, "canopy", args.source_cache,
                                              fetcher, tiles_cache, "canopy", nearest=True, log=log)
        log("extracting predictor features at control points...")
        X = predictor_features_at(pr, meta, lat_c, lon_c, lc_sampler, canopy_sampler)
        signed_sources = _parse_signed(args.signed_sources) if args.signed_correction else ()
        models = fit_local_models(sources, samplers, lat_c, lon_c, z_c, X, args.method,
                                  signed_sources, n_estimators=args.trees, log=log)
        extra.update({
            "local_ml": {
                "method": args.method,
                "control_points": str(args.control_points),
                "n_control_points": int(lat_c.size),
                "predictor_step_arcsec": float(args.predictor_step_arcsec),
                "predictors": list(predictors.PREDICTOR_NAMES),
                "signed_correction": bool(args.signed_correction),
                "signed_sources": list(signed_sources),
                "trees": args.trees,
                "diagnostics": models.diagnostics,
                "k_norm": models.k_norm,
            },
        })

        def tile_fuser(x, y):
            return fuse_tile_local(x, y, samplers, sources, models, pr, meta, lc_sampler,
                                   canopy_sampler, signed_correction=args.signed_correction)

    manifest = build_pack(args.out, args.bbox, samplers, sources, weights, method=args.method,
                          tile_fuser=tile_fuser, resume=args.resume, limit=args.limit,
                          extra_manifest=extra, log=log)
    print(json.dumps({"out": args.out, "ident": manifest["ident"], "tiles": len(manifest["tiles"]),
                      "weighting": manifest["weighting"], "weights": manifest["weights"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
