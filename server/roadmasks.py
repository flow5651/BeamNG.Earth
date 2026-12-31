"""Panorama road-width and lawn masks on the ground (drop-in `roadwidth-contours.geojson`).

The beamng scene pipeline measures road width and the strips beside the road from
panoramas (`data/roadwidth/contours.geojson`: `road_contour_surface` polygons of the
carriageway, `road_contour_lawn` strips of grass between the carriageway and a
sidewalk). This module reads that dataset (the exporter is `tools/node/roadwidth-masks.mjs`,
the same file under `_data/roadwidth-contours.geojson`, env `BNE_ROADWIDTH_MASKS`) and
gives a road's profile along its centreline:

    width at stations every <= 1 m (perpendicular intersection with the road polygons),
    spike filter (junctions), linear interpolation across short gaps,
    lawn width on each side (+1 left, -1 right of the line) from the lawn strips.

Outside the masks' coverage a road keeps its own width (`spec.width` / tapers). Where the
masks cover a road, the generated sidewalk is the Russian standard 2.0 m (GOST) and the
lawn is a setback between the carriageway and the sidewalk; `surface.paint_roads` paints
the lawn GRASS and the road asphalt at the measured width.

The file is read once per process (path, mtime, size) and the profiles are pure functions
of it; `signature()` is part of the disk block cache keys so a rebuilt dataset repaints.
The intersections and filters are vectorised over the stations (a block has hundreds of
roads: the Python per-station loops took ~18 s of a block's road paint).
"""
import json
import logging
import math
import os
import threading
import warnings
from collections import OrderedDict

import numpy as np

log = logging.getLogger("earthd.roadmasks")

VERSION = 1
ENV = "BNE_ROADWIDTH_MASKS"
CELL = 0.002                    # degrees: polygon query grid
MAX_HALF_M = 16.0               # m from the centreline the perpendicular ray reaches (road width / 2 + slack)
ROAD_TOL_M = 1.5                # m the centreline may sit off the mask polygon (mapped axis vs panorama mask)
MAX_WIDTH_M = 22.0              # wider measured intervals are junctions / neighbouring polygons
MIN_WIDTH_M = 1.5
GAP_MAX_M = 40.0                # gaps up to this long between measured stations are interpolated
LAWN_MIN_M = 0.3
LAWN_MAX_M = 8.0
LAWN_GAP_M = 1.5                # m the lawn strip may start beyond the carriageway edge
GOST_WALK_M = 2.0               # Russian standard sidewalk width (the beamng contours' sidewalk_default_width_m)
PROFILE_STEP_M = 1.0
EXTEND_M = 25.0                 # m a vertex just outside a covered span takes the nearest measured width
CACHE_KEPT = 2048

_lock = threading.Lock()
_loaded = None                  # (signature, surfaces, lawns, grid) once per process
_bbox = None                    # (lo0, la0, lo1, la1) of every mask polygon, for the early out far from the data
_cache = OrderedDict()          # geometry key -> profile (see profile)


def _default_path():
    env = os.environ.get(ENV)
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "_data", "roadwidth-contours.geojson")


def path():
    return _default_path()


def _signature(p):
    try:
        st = os.stat(p)
    except OSError:
        return None
    return (VERSION, p, int(st.st_mtime_ns), int(st.st_size))


def signature():
    """The dataset's identity for the disk block cache (path, mtime, size; VERSION), or None when off."""
    return _signature(_default_path())


def _rings(geometry):
    """The polygon rings ([[lon, lat], ...]) of a GeoJSON Polygon / MultiPolygon."""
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
    out = []
    for poly in polys or ():
        for ring in poly or ():
            if ring and len(ring) >= 4:
                out.append(ring)
    return out


def _poly(rings):
    """A polygon's rings as local metric edges (origin, kx, ky) plus its lon/lat box."""
    pts = [np.asarray(r, np.float64)[:, :2] for r in rings]
    allp = np.concatenate(pts, axis=0)
    lo0, la0 = float(allp[:, 0].mean()), float(allp[:, 1].mean())
    kx = 111320.0 * math.cos(math.radians(la0))
    ky = 110540.0
    a_list, e_list = [], []
    for r in pts:
        if len(r) < 2:
            continue
        if float(np.hypot(*(r[0] - r[-1]))) > 1e-9:
            r = np.vstack([r, r[:1]])
        loc = np.column_stack([(r[:, 0] - lo0) * kx, (r[:, 1] - la0) * ky])
        a_list.append(loc[:-1])
        e_list.append(loc[1:] - loc[:-1])
    if not a_list:
        return None
    a = np.concatenate(a_list, axis=0)
    e = np.concatenate(e_list, axis=0)
    bx = a[:, 0]
    by = a[:, 1]
    ex2 = bx + e[:, 0]
    ey2 = by + e[:, 1]
    box = (float(allp[:, 0].min()), float(allp[:, 1].min()), float(allp[:, 0].max()), float(allp[:, 1].max()))
    return {"a": a, "e": e, "origin": (lo0, la0), "kx": kx, "ky": ky, "bbox": box,
            "ex0": np.minimum(bx, ex2), "ex1": np.maximum(bx, ex2),
            "ey0": np.minimum(by, ey2), "ey1": np.maximum(by, ey2)}


def _cell(lon, lat):
    return int(math.floor(lon / CELL)), int(math.floor(lat / CELL))


def _load():
    """(signature, surfaces, lawns, grid) once per file (path, mtime, size). surfaces/lawns: lists of
    _poly dicts; grid: (lon cell, lat cell) -> (surface indices, lawn indices)."""
    global _loaded, _bbox
    p = _default_path()
    sig = _signature(p)
    if sig is None:
        return None, [], [], {}
    with _lock:
        if _loaded is not None and _loaded[0] == sig:
            return _loaded
    surfaces, lawns, grid = [], [], {}
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for feat in data.get("features") or ():
            props = feat.get("properties") or {}
            layer = props.get("layer")
            if layer == "road_contour_surface":
                dst = surfaces
            elif layer == "road_contour_lawn":
                dst = lawns
            else:
                continue
            rings = _rings(feat.get("geometry"))
            if not rings:
                continue
            poly = _poly(rings)
            if poly is None:
                continue
            dst.append(poly)
    except Exception as e:          # (a broken file: the feature is off, never the block)
        log.warning("road width masks %s: %s: %s (off)", p, type(e).__name__, e)
        surfaces, lawns = [], []
    for kind, polys in ((0, surfaces), (1, lawns)):
        for i, poly in enumerate(polys):
            lo0, la0, lo1, la1 = poly["bbox"]
            c0, r0 = _cell(lo0, la0)
            c1, r1 = _cell(lo1, la1)
            for c in range(c0, c1 + 1):
                for r in range(r0, r1 + 1):
                    slot = grid.setdefault((c, r), ([], []))
                    slot[kind].append(i)
    boxes = [poly["bbox"] for poly in surfaces + lawns]
    _bbox = (min(b[0] for b in boxes), min(b[1] for b in boxes),
             max(b[2] for b in boxes), max(b[3] for b in boxes)) if boxes else None
    with _lock:
        _loaded = (sig, surfaces, lawns, grid)
    log.info("road width masks: %d road polygons, %d lawn polygons from %s", len(surfaces), len(lawns), p)
    return _loaded


def _candidates(loaded, kind, lo0, la0, lo1, la1, margin_m):
    """Indices of the polygons (kind 0 road, 1 lawn) whose boxes reach the lon/lat box grown by margin_m."""
    _, surfaces, lawns, grid = loaded
    polys = surfaces if kind == 0 else lawns
    if not polys:
        return []
    lat_m = margin_m / 110540.0
    lon_m = margin_m / (111320.0 * max(math.cos(math.radians(0.5 * (la0 + la1))), 1e-6))
    c0, r0 = _cell(lo0 - lon_m, la0 - lat_m)
    c1, r1 = _cell(lo1 + lon_m, la1 + lat_m)
    got = set()
    for c in range(c0, c1 + 1):
        for r in range(r0, r1 + 1):
            slot = grid.get((c, r))
            if slot is not None:
                got.update(slot[kind])
    out = []
    for i in got:
        b = polys[i]["bbox"]
        if b[2] < lo0 - lon_m or b[0] > lo1 + lon_m or b[3] < la0 - lat_m or b[1] > la1 + lat_m:
            continue
        out.append(i)
    out.sort()
    return out


def _poly_chunks(poly, lon_s, lat_s, nx_s, ny_s, max_abs):
    """Yield (stations index array, tau matrix (r, edges), hit matrix (r, edges)) of the polygon's
    edges crossed by the perpendicular lines of the stations in its local metric box."""
    plo0, pla0 = poly["origin"]
    pkx, pky = poly["kx"], poly["ky"]
    px = (lon_s - plo0) * pkx
    py = (lat_s - pla0) * pky
    pb = poly["bbox"]
    bx0 = (pb[0] - plo0) * pkx - max_abs
    bx1 = (pb[2] - plo0) * pkx + max_abs
    by0 = (pb[1] - pla0) * pky - max_abs
    by1 = (pb[3] - pla0) * pky + max_abs
    near = (px >= bx0) & (px <= bx1) & (py >= by0) & (py <= by1)
    idx = np.flatnonzero(near)
    if len(idx) == 0:
        return
    # only the polygon's edges that reach the stations' box (a big surface polygon has ~1000 edges,
    # a road sees a few dozen of them)
    sx0 = float(px[idx].min()) - max_abs
    sx1 = float(px[idx].max()) + max_abs
    sy0 = float(py[idx].min()) - max_abs
    sy1 = float(py[idx].max()) + max_abs
    em = (poly["ex1"] >= sx0) & (poly["ex0"] <= sx1) & (poly["ey1"] >= sy0) & (poly["ey0"] <= sy1)
    if not em.any():
        return
    if em.all():
        ax, ay = poly["a"][:, 0], poly["a"][:, 1]
        ex, ey = poly["e"][:, 0], poly["e"][:, 1]
    else:
        ax, ay = poly["a"][em, 0], poly["a"][em, 1]
        ex, ey = poly["e"][em, 0], poly["e"][em, 1]
    chunk = max(1, min(256, int(4_000_000 // max(1, len(ax)))))
    for s0 in range(0, len(idx), chunk):
        jj = idx[s0:s0 + chunk]
        pxj, pyj = px[jj], py[jj]
        nxj, nyj = nx_s[jj], ny_s[jj]
        den = nxj[:, None] * ey[None, :] - nyj[:, None] * ex[None, :]
        ok = np.abs(den) > 1e-12
        sden = np.where(ok, den, 1.0)
        apx = ax[None, :] - pxj[:, None]
        apy = ay[None, :] - pyj[:, None]
        tau = (apx * ey[None, :] - apy * ex[None, :]) / sden
        u = (apx * nyj[:, None] - apy * nxj[:, None]) / sden
        hit = ok & (u >= 0.0) & (u < 1.0) & (np.abs(tau) <= max_abs)
        yield jj, tau, hit


def _intervals_of(taus):
    ts = np.sort(np.asarray(taus, np.float64))
    out = []
    for j in range(len(ts) // 2):
        a, b = float(ts[2 * j]), float(ts[2 * j + 1])
        if b - a >= 0.2:
            out.append((a, b))
    return out


def _width_stations(polys, lon_s, lat_s, nx_s, ny_s, max_abs, tol=ROAD_TOL_M):
    """Carriageway width per station (NaN where none): the interval holding the centreline, else the
    nearest within tol, widest on a tie; computed vectorised over stations and polygons."""
    n = len(lon_s)
    bd = np.full(n, np.inf)
    bw = np.zeros(n)
    for poly in polys:
        for jj, tau, hit in _poly_chunks(poly, lon_s, lat_s, nx_s, ny_s, max_abs):
            cnt = hit.sum(axis=1)
            m2 = cnt == 2
            if m2.any():
                r = np.flatnonzero(m2)
                h2 = hit[r]
                t = tau[r]
                a = np.where(h2, t, np.inf).min(axis=1)
                b = np.where(h2, t, -np.inf).max(axis=1)
                w = b - a
                dist = np.where((a <= 0.0) & (0.0 <= b), 0.0, np.minimum(np.abs(a), np.abs(b)))
                ok = (w >= 0.2) & (dist <= tol)
                if ok.any():
                    gj = jj[r]
                    cur_d, cur_w = bd[gj], bw[gj]
                    better = ok & ((dist < cur_d) | ((dist == cur_d) & (w > cur_w)))
                    if better.any():
                        gb = gj[better]
                        bd[gb] = dist[better]
                        bw[gb] = w[better]
            if (cnt > 2).any():
                for r in np.flatnonzero(cnt > 2):
                    ivs = _intervals_of(tau[r][hit[r]])
                    best = None
                    for a, b in ivs:
                        dist = 0.0 if a <= 0.0 <= b else min(abs(a), abs(b))
                        if dist > tol:
                            continue
                        key = (dist, -(b - a))
                        if best is None or key < best[0]:
                            best = (key, b - a)
                    if best is not None:
                        gj = int(jj[r])
                        d, w = best[0][0], best[1]
                        if d < bd[gj] or (d == bd[gj] and w > bw[gj]):
                            bd[gj] = d
                            bw[gj] = w
    out = np.full(n, np.nan)
    ok = np.isfinite(bd)
    out[ok] = bw[ok]
    return out


def _lawn_stations(polys, lon_s, lat_s, nx_s, ny_s, max_abs, h_st):
    """Lawn widths per side (+1 left, -1 right) at the stations: the widest strip that starts at the
    carriageway edge h_st (up to LAWN_GAP_M beyond it) and is LAWN_MIN..LAWN_MAX m wide."""
    n = len(lon_s)
    left = np.zeros(n)
    right = np.zeros(n)
    for poly in polys:
        for jj, tau, hit in _poly_chunks(poly, lon_s, lat_s, nx_s, ny_s, max_abs):
            cnt = hit.sum(axis=1)
            m2 = cnt == 2
            if m2.any():
                r = np.flatnonzero(m2)
                h2 = hit[r]
                t = tau[r]
                a = np.where(h2, t, np.inf).min(axis=1)
                b = np.where(h2, t, -np.inf).max(axis=1)
                gj = jj[r]
                h = h_st[gj]
                for side in (1, -1):
                    if side < 0:
                        sa, sb = -b, -a
                    else:
                        sa, sb = a, b
                    w = sb - np.maximum(sa, h)
                    cond = (sb > h + 0.2) & (sa <= h + LAWN_GAP_M) & (w >= LAWN_MIN_M) & (w <= LAWN_MAX_M)
                    if cond.any():
                        dst = left if side > 0 else right
                        cur = dst[gj]
                        upd = cond & (w > cur)
                        if upd.any():
                            dst[gj[upd]] = w[upd]
            if (cnt > 2).any():
                for r in np.flatnonzero(cnt > 2):
                    gj = int(jj[r])
                    h = float(h_st[gj])
                    ivs = _intervals_of(tau[r][hit[r]])
                    for side in (1, -1):
                        best = 0.0
                        for a, b in ivs:
                            sa, sb = (a, b) if side > 0 else (-b, -a)
                            if sb <= h + 0.2 or sa > h + LAWN_GAP_M:
                                continue
                            w = sb - max(sa, h)
                            if LAWN_MIN_M <= w <= LAWN_MAX_M and w > best:
                                best = w
                        if best > 0.0:
                            dst = left if side > 0 else right
                            if best > dst[gj]:
                                dst[gj] = best
    return left, right


def _rolling_median(vals, win):
    """Rolling nanmedian over a 1-D array ignoring NaN (NaN where the window holds no finite value)."""
    n = len(vals)
    if n == 0 or win <= 1:
        return np.asarray(vals, np.float64).copy()
    half = win // 2
    pad = np.pad(np.asarray(vals, np.float64), (half, half), constant_values=np.nan)
    W = np.lib.stride_tricks.sliding_window_view(pad, win)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(W, axis=1)


def _fill_short_gaps(s, vals, gap_max):
    """Linear interpolation of NaNs between finite stations when the gap along s is <= gap_max."""
    out = vals.copy()
    fin = np.isfinite(vals)
    idx = np.flatnonzero(fin)
    if len(idx) < 2:
        return out
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a <= 1:
            continue
        if float(s[b] - s[a]) <= gap_max:
            out[a + 1:b] = np.interp(s[a + 1:b], [s[a], s[b]], [vals[a], vals[b]])
    return out


def _sample_back(s_st, vals, s_orig):
    """Values at the original vertices from the stations: linear within a contiguous finite span;
    a vertex just outside the covered span (within EXTEND_M) takes the nearest measured width, else NaN."""
    out = np.full(len(s_orig), np.nan)
    fin = np.isfinite(vals)
    if not fin.any():
        return out
    fin_idx = np.flatnonzero(fin)
    first_s, last_s = float(s_st[fin_idx[0]]), float(s_st[fin_idx[-1]])
    for j, so in enumerate(s_orig):
        if so < first_s:
            if first_s - so <= EXTEND_M:
                out[j] = vals[fin_idx[0]]
            continue
        if so > last_s:
            if so - last_s <= EXTEND_M:
                out[j] = vals[fin_idx[-1]]
            continue
        k = int(np.searchsorted(s_st, so, side="right")) - 1
        if k < 0:
            k = 0
        if k >= len(s_st) - 1:
            if fin[-1]:
                out[j] = vals[-1]
            continue
        if fin[k] and fin[k + 1]:
            t = (so - s_st[k]) / max(s_st[k + 1] - s_st[k], 1e-9)
            out[j] = vals[k] + t * (vals[k + 1] - vals[k])
        elif fin[k] and abs(float(s_st[k] - so)) < 1e-6:
            out[j] = vals[k]
        elif fin[k + 1] and abs(float(s_st[k + 1] - so)) < 1e-6:
            out[j] = vals[k + 1]
        else:
            before = fin_idx[fin_idx < k]
            after = fin_idx[fin_idx > k]
            db = so - float(s_st[before[-1]]) if len(before) else float("inf")
            da = float(s_st[after[0]]) - so if len(after) else float("inf")
            if min(db, da) <= EXTEND_M:
                out[j] = vals[before[-1]] if db <= da else vals[after[0]]
    return out


def _smooth_finite(vals, win):
    """Rolling median over finite values (keeping NaN)."""
    out = vals.copy()
    fin = np.isfinite(vals)
    if fin.sum() < 3:
        return out
    idx = np.flatnonzero(fin)
    out[idx] = _rolling_median(vals[idx], win)
    return out


def _empty_profile(k, base_width):
    return {
        "width": np.full(k, np.nan),
        "covered": np.zeros(k, bool),
        "any": False,
        "lawn": {1: np.zeros(k), -1: np.zeros(k)},
        "lawn_any": {1: False, -1: False},
        "base_width": float(base_width),
    }


def _profile_uncached(lon, lat, base_width):
    lon = np.asarray(lon, np.float64)
    lat = np.asarray(lat, np.float64)
    k = len(lon)
    prof = _empty_profile(k, base_width)
    if k < 2:
        return prof
    loaded = _load()
    sig, surfaces, lawns, grid = loaded
    if sig is None or (not surfaces and not lawns):
        return prof
    if _bbox is not None:
        pad_lat = (MAX_HALF_M + LAWN_MAX_M) / 110540.0
        pad_lon = (MAX_HALF_M + LAWN_MAX_M) / (111320.0 * max(math.cos(math.radians(float(lat.mean()))), 1e-6))
        if (float(lon.max()) < _bbox[0] - pad_lon or float(lon.min()) > _bbox[2] + pad_lon
                or float(lat.max()) < _bbox[1] - pad_lat or float(lat.min()) > _bbox[3] + pad_lat):
            return prof
    lo0, la0 = float(lon.mean()), float(lat.mean())
    kx = 111320.0 * math.cos(math.radians(la0))
    ky = 110540.0
    x = (lon - lo0) * kx
    y = (lat - la0) * ky
    dx, dy = np.diff(x), np.diff(y)
    seg = np.hypot(dx, dy)
    s_orig = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(s_orig[-1])
    if L < 0.25:
        return prof
    n = max(1, int(math.ceil(L / PROFILE_STEP_M)))
    ss = np.linspace(0.0, L, n + 1)
    sx = np.interp(ss, s_orig, x)
    sy = np.interp(ss, s_orig, y)
    tx = np.gradient(sx)
    ty = np.gradient(sy)
    tl = np.hypot(tx, ty)
    tl[tl < 1e-12] = 1.0
    tx /= tl
    ty /= tl
    nx, ny = -ty, tx            # left normal
    lon_s = lo0 + sx / kx
    lat_s = la0 + sy / ky

    # carriageway widths along the stations
    raw_st = np.full(len(ss), np.nan)
    road_idx = _candidates(loaded, 0, float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max()),
                           MAX_HALF_M)
    if road_idx:
        polys = [surfaces[i] for i in road_idx]
        raw_st = _width_stations(polys, lon_s, lat_s, nx, ny, MAX_HALF_M)
        raw_st[raw_st > MAX_WIDTH_M] = np.nan
        raw_st[raw_st < MIN_WIDTH_M] = np.nan
        if np.isfinite(raw_st).any():
            med_all = float(np.nanmedian(raw_st))
            lim_hi = min(MAX_WIDTH_M, med_all * 1.8 + 1.5)
            raw_st[raw_st > lim_hi] = np.nan
            raw_st[raw_st < max(MIN_WIDTH_M, med_all * 0.3)] = np.nan
            loc = _rolling_median(raw_st, 31)
            with np.errstate(invalid="ignore"):
                spike = np.isfinite(raw_st) & np.isfinite(loc) & (
                    (raw_st > loc * 1.6 + 1.5) | (raw_st < loc * 0.4))
            raw_st[spike] = np.nan
            raw_st = _fill_short_gaps(ss, raw_st, GAP_MAX_M)
            raw_st = _smooth_finite(raw_st, 5)
            if np.isfinite(raw_st).any():
                w_orig = _sample_back(ss, raw_st, s_orig)
                prof["width"] = w_orig
                prof["covered"] = np.isfinite(w_orig)
                prof["any"] = bool(prof["covered"].any())

    # lawn strips on each side of the road
    if lawns:
        lawn_idx = _candidates(loaded, 1, float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max()),
                               MAX_HALF_M + LAWN_MAX_M)
        if lawn_idx:
            polys = [lawns[i] for i in lawn_idx]
            h_st = np.where(np.isfinite(raw_st), raw_st / 2.0, float(base_width) / 2.0)
            left, right = _lawn_stations(polys, lon_s, lat_s, nx, ny, MAX_HALF_M + LAWN_MAX_M, h_st)
            for side, vals in ((1, left), (-1, right)):
                vals[vals < LAWN_MIN_M] = 0.0
                sm = _rolling_median(vals, 5)
                sm[~np.isfinite(sm)] = 0.0
                sm[sm < LAWN_MIN_M] = 0.0
                sm = np.clip(sm, 0.0, LAWN_MAX_M)
                lo = np.interp(s_orig, ss, sm)
                lo[lo < LAWN_MIN_M] = 0.0
                prof["lawn"][side] = lo
                prof["lawn_any"][side] = bool(float(lo.max()) > LAWN_MIN_M)
    return prof


def profile(lon, lat, base_width=7.0):
    """The road profile along the polyline (lon, lat arrays): width at each vertex (NaN where the
    masks do not cover it), covered flags, lawn widths per side (+1 left / -1 right of the line),
    and whether any mask coverage exists. Cached by geometry and base width."""
    lon = np.asarray(lon, np.float64).reshape(-1)
    lat = np.asarray(lat, np.float64).reshape(-1)
    k = len(lon)
    if k < 2:
        return _empty_profile(k, base_width)
    key = (np.round(lon * 1e6).astype(np.int64).tobytes(),
           np.round(lat * 1e6).astype(np.int64).tobytes(), int(round(float(base_width) * 100.0)))
    with _lock:
        got = _cache.get(key)
        if got is not None:
            _cache.move_to_end(key)
            return got
    prof = _profile_uncached(lon, lat, base_width)
    with _lock:
        _cache[key] = prof
        while len(_cache) > CACHE_KEPT:
            _cache.popitem(last=False)
    return prof


def active():
    """Whether a road-mask dataset is present."""
    return signature() is not None


def clear_cache():
    """Drop the in-process profile cache and dataset (tests, a rebuilt file)."""
    global _loaded, _bbox
    with _lock:
        _cache.clear()
        _loaded = None
        _bbox = None
