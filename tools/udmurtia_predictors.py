"""Morphometric, hydrological and land-surface predictors for the Udmurtia DEM fusion.

The predictor set follows Table 3 of Karavaev (2026): slope, aspect (sin/cos), convergence index,
TPI, TRI, VRM, D8 flow accumulation, TWI, distance to potential streams (flow accumulation > 500
cells), geomorphons, ESA WorldCover land cover and ETH Global Canopy Height 2020.  The pipeline
(udmurtia_dem.py) adds the land-cover and canopy predictors from their own COGs; this module
computes the terrain-based ones on a regular lat/lon grid derived from FABDEM.

The formulas approximate the SAGA GIS / ArcGIS Pro implementations used by the paper (Horn
3x3 slope/aspect, 3x3 TRI and VRM, a box-window TPI, D8 steepest descent, Euclidean distance to
the derived stream network).  Geomorphons are not computed (the paper's top predictors are
canopy height, VRM, TRI, aspect, distance to streams, land cover and convergence; geomorphons
only enter the lower ranks).  scipy is required (`pip install scipy`).
"""
import math

import numpy as np


def grid_axes(bbox, step_arcsec):
    """Grid centres for bbox=(west, south, east, north) at step_arcsec (north-to-south, west-to-east).

    Returns (lat [rows], lon [cols], meta) where meta has west/north/step/rows/cols; the grid
    covers the bbox from its north-west corner with half-cell offsets, possibly extending a
    fraction of a cell past the east/south edge."""
    w, s, e, n = map(float, bbox)
    step = float(step_arcsec) / 3600.0
    if step <= 0:
        raise ValueError("step must be positive")
    rows = int(math.ceil((n - s) / step))
    cols = int(math.ceil((e - w) / step))
    lat = n - (np.arange(rows, dtype=np.float64) + 0.5) * step
    lon = w + (np.arange(cols, dtype=np.float64) + 0.5) * step
    return lat, lon, {"west": w, "north": n, "step": step, "rows": rows, "cols": cols}


def sample_grid(a, lat, lon, meta):
    """Bilinear sample of a north-up predictor array a at lat/lon arrays (clamped at edges)."""
    a = np.asarray(a, np.float32)
    rows, cols = a.shape
    step, west, north = meta["step"], meta["west"], meta["north"]
    row = (north - np.asarray(lat, np.float64)) / step - 0.5
    col = (np.asarray(lon, np.float64) - west) / step - 0.5
    row = np.clip(row, 0.0, rows - 1.0)
    col = np.clip(col, 0.0, cols - 1.0)
    r0 = np.floor(row).astype(np.int64)
    c0 = np.floor(col).astype(np.int64)
    r1 = np.minimum(r0 + 1, rows - 1)
    c1 = np.minimum(c0 + 1, cols - 1)
    fr = (row - r0).astype(np.float32)
    fc = (col - c0).astype(np.float32)
    out = ((a[r0, c0] * (1 - fr) + a[r1, c0] * fr) * (1 - fc)
           + (a[r0, c1] * (1 - fr) + a[r1, c1] * fr) * fc)
    return np.asarray(out, np.float32)


def _shift(a, dr, dc):
    """a shifted so out[i, j] = a[i + dr, j + dc] with edge values repeated."""
    out = np.empty_like(a)
    h, w = a.shape
    if dr >= 0:
        out[:h - dr] = a[dr:]
        out[h - dr:] = a[-1]
    else:
        out[-dr:] = a[:h + dr]
        out[:-dr] = a[0]
    if dc >= 0:
        tmp = out[:, :w - dc].copy()
        out[:, :w - dc] = out[:, dc:]
        out[:, w - dc:] = tmp[:, -1:]
    elif dc < 0:
        tmp = out[:, -dc:].copy()
        out[:, -dc:] = out[:, :w + dc]
        out[:, :-dc] = tmp[:, :1]
    return out


def _box_mean(a, r):
    """Mean over a (2r+1)^2 box (integral image; no scipy needed)."""
    h, w = a.shape
    pad = np.pad(a.astype(np.float64), r, mode="edge")
    cs = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    k = 2 * r + 1
    s = cs[k:k + h, k:k + w] - cs[:h, k:k + w] - cs[k:k + h, :w] + cs[:h, :w]
    return (s / (k * k)).astype(np.float32)


def _neighbours(h):
    """Rows/cols 3x3 neighbours z1..z9 (z1 NW, z2 N, z3 NE, ... z9 SE), edges repeated."""
    return [_shift(h, dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]


def _gradients(h, dy_m, dx_m):
    """Horn 3x3 gradients dz/dx (east positive) and dz/dy (south positive)."""
    z1, z2, z3, z4, z5, z6, z7, z8, z9 = _neighbours(h)
    dzdx = ((z3 + 2 * z6 + z9) - (z1 + 2 * z4 + z7)) / (8.0 * dx_m)
    dzdy = ((z7 + 2 * z8 + z9) - (z1 + 2 * z2 + z3)) / (8.0 * dy_m)
    return dzdx, dzdy, (z1, z2, z3, z4, z5, z6, z7, z8, z9)


def d8_accumulation(h, dy_m, dx_m):
    """D8 flow accumulation (number of upstream cells, including the cell itself)."""
    h = np.asarray(h, np.float32)
    rows, cols = h.shape
    n = rows * cols
    # fill non-finite with a low value so NaNs do not break order
    hh = np.where(np.isfinite(h), h, np.nanmin(h[h > -1e20]) if np.isfinite(h).any() else 0.0)
    best = np.zeros((rows, cols), np.float32)
    down = np.full((rows, cols), -1, np.int64)
    for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        nb = _shift(hh, dr, dc)
        dist = math.hypot(dr * dy_m, dc * dx_m)
        drop = (hh - nb) / dist
        # only strictly downhill and strictly steeper than the best so far
        better = (drop > best) & (drop > 0)
        if better.any():
            idx = np.nonzero(better)
            r = idx[0] + dr
            c = idx[1] + dc
            ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
            rr, cc = idx[0][ok], idx[1][ok]
            best[rr, cc] = drop[rr, cc]
            down[rr, cc] = (np.clip(r[ok], 0, rows - 1) * cols + np.clip(c[ok], 0, cols - 1))
    flat_down = down.ravel()
    order = np.argsort(hh.ravel(), kind="mergesort")[::-1]
    acc = np.ones(n, np.float64)
    for i in order:
        j = flat_down[i]
        if j >= 0:
            acc[j] += acc[i]
    return acc.reshape(rows, cols).astype(np.float32)


def _distance_to_streams(streams, cell_m):
    """Euclidean distance (metres) to the nearest True cell (chamfer fallback when scipy is absent)."""
    try:
        from scipy.ndimage import distance_transform_edt
        if streams.any():
            return (distance_transform_edt(~streams) * cell_m).astype(np.float32)
        return np.full(streams.shape, np.float32(cell_m * max(streams.shape)), np.float32)
    except ImportError:
        # two-pass chamfer (3-4 metric): good enough for a predictor
        d = np.where(streams, 0.0, np.inf).astype(np.float64)
        h, w = d.shape
        for r in range(h):
            for c in range(w):
                v = d[r, c]
                if r > 0:
                    v = min(v, d[r - 1, c] + 3)
                    if c > 0:
                        v = min(v, d[r - 1, c - 1] + 4)
                    if c + 1 < w:
                        v = min(v, d[r - 1, c + 1] + 4)
                if c > 0:
                    v = min(v, d[r, c - 1] + 3)
                d[r, c] = v
        for r in range(h - 1, -1, -1):
            for c in range(w - 1, -1, -1):
                v = d[r, c]
                if r + 1 < h:
                    v = min(v, d[r + 1, c] + 3)
                    if c > 0:
                        v = min(v, d[r + 1, c - 1] + 4)
                    if c + 1 < w:
                        v = min(v, d[r + 1, c + 1] + 4)
                if c + 1 < w:
                    v = min(v, d[r, c + 1] + 3)
                d[r, c] = v
        return (d / 3.0 * cell_m).astype(np.float32)


def compute_predictors(h, lat_axis, lon_axis, *, tpi_radius=3, stream_cells=500.0):
    """Terrain predictors of a north-up DEM h [len(lat_axis), len(lon_axis)].

    Returns {name: float32 array}: slope, aspect_sin, aspect_cos, convergence, tpi, tri, vrm,
    flow_acc, twi, dist_water.  lat_axis descends from north, lon_axis ascends east."""
    h = np.asarray(h, np.float32)
    if h.ndim != 2 or h.shape != (len(lat_axis), len(lon_axis)):
        raise ValueError(f"DEM shape {h.shape} does not match grid {(len(lat_axis), len(lon_axis))}")
    if not np.isfinite(h).all():
        fill = float(np.nanmedian(h)) if np.isfinite(h).any() else 0.0
        h = np.where(np.isfinite(h), h, fill).astype(np.float32)
    # metres per pixel (mean latitude; north-south spacing is nearly constant, east-west varies
    # by ~2 % over Udmurtia)
    dlat = abs(float(lat_axis[0] - lat_axis[1])) if len(lat_axis) > 1 else 1.0 / 3600.0
    dlon = abs(float(lon_axis[1] - lon_axis[0])) if len(lon_axis) > 1 else 1.0 / 3600.0
    mid_lat = float(np.mean(lat_axis))
    dy_m = 111132.0 * dlat
    dx_m = max(1.0, 111320.0 * math.cos(math.radians(mid_lat)) * dlon)

    dzdx, dzdy, nbs = _gradients(h, dy_m, dx_m)
    slope = np.arctan(np.hypot(dzdx, dzdy))
    aspect = np.arctan2(-dzdx, dzdy)       # clockwise from north (downslope direction)
    aspect_sin = np.sin(aspect)
    aspect_cos = np.cos(aspect)
    # convergence index: positive where flow converges (concave valley), negative on ridges
    z1, z2, z3, z4, z5, z6, z7, z8, z9 = nbs
    lap = (z2 + z4 + z6 + z8 - 4.0 * z5)
    convergence = (lap / (dx_m * dy_m)).astype(np.float32)
    tpi = (h - _box_mean(h, max(1, int(tpi_radius)))).astype(np.float32)
    sq = np.zeros_like(h, np.float64)
    for k in range(9):
        if k != 4:
            sq += (nbs[k] - z5) ** 2
    tri = np.sqrt(sq).astype(np.float32)
    # Vector Ruggedness Measure (Sappington et al. 2007): dispersion of unit surface normals
    nx = -dzdx
    ny = -dzdy
    nz = np.ones_like(nx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    mx, my, mz = _box_mean(nx, 1), _box_mean(ny, 1), _box_mean(nz, 1)
    vrm = (1.0 - np.sqrt(mx * mx + my * my + mz * mz)).astype(np.float32)

    flow = d8_accumulation(h, dy_m, dx_m)
    cell_area = dx_m * dy_m
    tanb = np.maximum(np.tan(slope), 1e-3)
    twi = np.log(np.maximum(flow * cell_area, cell_area) / tanb).astype(np.float32)
    streams = flow > float(stream_cells)
    dist_water = _distance_to_streams(streams, math.sqrt(cell_area))
    return {
        "slope": slope.astype(np.float32),
        "aspect_sin": aspect_sin.astype(np.float32),
        "aspect_cos": aspect_cos.astype(np.float32),
        "convergence": convergence,
        "tpi": tpi,
        "tri": tri,
        "vrm": vrm,
        "flow_acc": flow,
        "twi": twi,
        "dist_water": dist_water,
    }


PREDICTOR_NAMES = ("slope", "aspect_sin", "aspect_cos", "convergence", "tpi", "tri", "vrm",
                   "flow_acc", "twi", "dist_water", "landcover", "canopy")
