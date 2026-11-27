"""The ground under the buildings levelled (Russia's raw DSM, 2026-11-27).

    sg = SiteGrader(md, dem)                 # md: mapdata.MapData (its "buildings" layers), dem: dem.Dem
    z = sg.apply(lat, lon, z_dem)            # the raw-DSM heights with the ground under the near buildings levelled
    src = sg.wrap(dem)                       # a dem.Dem-like sampler: sample(lat, lon, zoom) levelled

Why: where the heights are the raw surface model (dem.RAW_GROUND_COUNTRIES, Russia: the DSM ground filter is
off for the Kama valley, dem.py), the model's own roof stands in the heights over a large building. Sarapul's
1632 m2 house read +2.6 m over the yard round it (2026-11-27: "под этим зданием ... выпуклость рельефа изза
здания"), and the block under it, the building's floor (base_z = gmax of that ground, buildings.py) and the
far field all stood on the roof. Here each footprint's ground is read just OUTSIDE it (the collar: the yard or
the street), fitted as a plane and clamped in slope; inside the footprint the heights take that plane, and they
return to the DEM over BLEND_M outside (a smoothstep, so no step at the walls). The collar is the raw dem's
(never ground(): no recursion), so every process, block, road tile and far tile reads the same level.

The collar must reach past the DSM's own roof tail: a 30 m (Copernicus GLO-30) pixel smears a building's roof
~one pixel out over the yard, so a collar of a few metres is still on the roof. Sarapul's 50 x 26 m block
(2026-11-27: "земля под домом = крыша DSM") read a 7.3 m collar at 89.2 m while its yard was 88.0 m -- the
model stood with its floor at 88.0 and the terrain over it at 89.2. COLLAR_OF_R scales the collar with the
footprint (a big roof smears farther); COLLAR_MIN_M keeps a small one off the tail, COLLAR_MAX_M keeps a huge
warehouse from reading the next street. Collar points inside another near footprint are left out too: a row of
houses' shared walls would otherwise fit the neighbour's roof.
"""
import logging
import math
import threading

import numpy as np
import dmath
import dnp

import dem as demmod
import mapcells
import polygon

log = logging.getLogger("earthd.sitesground")

COLLAR_MIN_M = 8.0          # the ground is read at least this far outside a footprint (past the DSM's roof tail)
COLLAR_OF_R = 1.0           # ... and farther for a big one: this many of its equivalent radius (sqrt(area/pi))
COLLAR_MAX_M = 48.0         # ... but never so far that a huge footprint reads the next street (a 30 m pixel's tail)
COLLAR_STEPS = (1.0, 1.7)   # ... at these two distances (a plane is fitted on a few, not one row)
BLEND_M = 8.0               # the ground returns to the DEM over this far outside the footprint (busyard's)
SLOPE_MAX = 0.30            # the collar's plane is clamped to this slope (a roof ridge or a bad pick must not tilt it)
MIN_AREA_M2 = 20.0          # a smaller footprint (a shed, a kiosk) carries no roof in the DSM: left alone
MAX_CELLS = 64              # map cells read for one apply()'s box (a block or a far tile, never a continent)
PLANS_MAX = 4096            # footprints' fitted planes kept (a city's, then the oldest reused)
AVOID_MAX = 64              # neighbour footprints whose roofs the collar leaves out (the nearest ones)
KY = 110574.0               # m per degree of latitude (busyard's)
RULES_VERSION = 1           # bump when the levelling rules change in a way the caches must rebuild for


def _area_m(ring):
    """The footprint's area (m2) from its lon/lat ring (local flat approximation)."""
    la0 = float(ring[:, 1].mean())
    lo0 = float(ring[:, 0].mean())
    kx = 111320.0 * dmath.cos(math.radians(la0))
    x = (ring[:, 0] - lo0) * kx
    y = (ring[:, 1] - la0) * KY
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _ring_dist(ring, pts):
    """Distance (k,) from points to a ring's edges (busyard._ring_dist)."""
    a = ring
    b = np.roll(ring, -1, axis=0)
    ab = b - a
    ab2 = np.maximum((ab * ab).sum(1), 1e-9)
    t = np.clip(((pts[:, None, 0] - a[None, :, 0]) * ab[None, :, 0] + (pts[:, None, 1] - a[None, :, 1]) * ab[None, :, 1])
                / ab2[None, :], 0.0, 1.0)
    qx = a[None, :, 0] + t * ab[None, :, 0]
    qy = a[None, :, 1] + t * ab[None, :, 1]
    return dnp.hypot(qx - pts[:, None, 0], qy - pts[:, None, 1]).min(1)


class SitePlan:
    """One footprint's level ground: its rings (local metres round lat0, lon0) and the plane z = z0 + gx x + gy y
    fitted to the collar just outside them. avoid: the lon/lat rings of the near footprints whose own roofs the
    collar must not read (a row of houses shares walls, and the DSM's tail of the next roof is no ground either)."""

    def __init__(self, rings, dem_sample, avoid=()):
        allla = np.concatenate([np.asarray(r[:, 1], float) for r in rings])
        alllo = np.concatenate([np.asarray(r[:, 0], float) for r in rings])
        self.lat0, self.lon0 = float(allla.mean()), float(alllo.mean())
        self.kx = 111320.0 * dmath.cos(math.radians(self.lat0))
        self.rings = [np.column_stack(((np.asarray(r[:, 0], float) - self.lon0) * self.kx,
                                       (np.asarray(r[:, 1], float) - self.lat0) * KY)) for r in rings]
        self.lo = np.min([r.min(0) for r in self.rings], axis=0)
        self.hi = np.max([r.max(0) for r in self.rings], axis=0)
        self.bbs = [(r.min(0), r.max(0)) for r in self.rings]
        # the footprint's lon/lat box (for the apply's coarse cell index)
        self.bb = (self.lat0 + self.lo[1] / KY, self.lon0 + self.lo[0] / self.kx,
                   self.lat0 + self.hi[1] / KY, self.lon0 + self.hi[0] / self.kx)
        self.plane = None
        area = sum(_area_m(np.asarray(r, float)) for r in rings)
        r_eq = math.sqrt(max(area, 1.0) / math.pi)
        collar_m = min(COLLAR_MAX_M, max(COLLAR_MIN_M, COLLAR_OF_R * r_eq))
        self._avoid = [np.column_stack(((np.asarray(r[:, 0], float) - self.lon0) * self.kx,
                                        (np.asarray(r[:, 1], float) - self.lat0) * KY))
                       for r in avoid if len(r) >= 3]
        collar = self._collar(collar_m)
        if collar is None or len(collar) < 3:      # (a courtyard or a dense block: the neighbours left no yard)
            collar = self._collar(collar_m, avoid=False)
        if collar is None or len(collar) < 3:
            return
        la = self.lat0 + collar[:, 1] / KY
        lo = self.lon0 + collar[:, 0] / self.kx
        z = np.asarray(dem_sample(la, lo), float).ravel()
        ok = np.isfinite(z)
        collar, z = collar[ok], z[ok]
        if len(z) < 3:
            return
        mx, my = collar.mean(0)
        A = np.column_stack((collar[:, 0] - mx, collar[:, 1] - my, np.ones(len(collar))))
        coef, *_ = dnp.lstsq(A, z, rcond=None)
        res = z - dnp.matmul(A, coef)
        keep = np.abs(res) <= max(2.0 * float(res.std()), 0.5)     # (a tree, a wall, a neighbour's roof: left out)
        if keep.sum() >= 3:
            coef, *_ = dnp.lstsq(A[keep], z[keep], rcond=None)
        gxy = np.array(coef[:2], float)
        g = float(dnp.hypot(*gxy))
        if g > SLOPE_MAX:
            gxy *= SLOPE_MAX / g
        z0 = float(np.mean(z[keep] - (collar[keep, 0] - mx) * gxy[0] - (collar[keep, 1] - my) * gxy[1]))
        self.plane = (float(mx), float(my), z0, float(gxy[0]), float(gxy[1]))

    def _collar(self, d, avoid=True):
        """The points just outside the rings: each edge's midpoint pushed out by d and COLLAR_STEPS[-1] d, the side
        that is outside the footprint (the other side is over the roof). avoid: leave out the points inside a near
        neighbour's footprint too (its own roof is no ground); the fallback when that leaves nothing."""
        out = []
        for r in self.rings:
            if len(r) < 3:
                continue
            a = r
            b = np.roll(r, -1, axis=0)
            e = b - a
            ln = dnp.hypot(e[:, 0], e[:, 1])
            ok = ln > 1e-6
            if not ok.any():
                continue
            t = e[ok] / ln[ok, None]
            n = np.column_stack((-t[:, 1], t[:, 0]))
            mid = (a[ok] + b[ok]) / 2.0
            for s in COLLAR_STEPS:
                out.append(mid + n * (d * s))
                out.append(mid - n * (d * s))
        if not out:
            return None
        q = np.vstack(out)
        inside = np.zeros(len(q), bool)
        for r, (lo, hi) in zip(self.rings, self.bbs):
            m = (q[:, 0] >= lo[0]) & (q[:, 0] <= hi[0]) & (q[:, 1] >= lo[1]) & (q[:, 1] <= hi[1]) & ~inside
            if m.any():
                idx = np.flatnonzero(m)
                inside[idx[polygon.contains_points(r, q[idx])]] = True
        for r in (self._avoid if avoid else ()):     # (a neighbour's own roof is not this one's yard)
            if inside.all():
                break
            lo, hi = r.min(0), r.max(0)
            m = (q[:, 0] >= lo[0]) & (q[:, 0] <= hi[0]) & (q[:, 1] >= lo[1]) & (q[:, 1] <= hi[1]) & ~inside
            if m.any():
                idx = np.flatnonzero(m)
                inside[idx[polygon.contains_points(r, q[idx])]] = True
        q = q[~inside]
        return q if len(q) else None

    def inside(self, pts):
        out = np.zeros(len(pts), bool)
        for r, (lo, hi) in zip(self.rings, self.bbs):
            m = (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]) & ~out
            if m.any():
                idx = np.flatnonzero(m)
                out[idx[polygon.contains_points(r, pts[idx])]] = True
        return out

    def weight(self, pts):
        """(k,) 1 inside the footprint, falling to 0 over BLEND_M outside it."""
        w = np.zeros(len(pts))
        ins = self.inside(pts)
        w[ins] = 1.0
        rest = np.flatnonzero(~ins)
        if len(rest):
            d = np.full(len(rest), 1e9)
            q = pts[rest]
            for r, (lo, hi) in zip(self.rings, self.bbs):
                m = (q[:, 0] >= lo[0] - BLEND_M) & (q[:, 0] <= hi[0] + BLEND_M) & \
                    (q[:, 1] >= lo[1] - BLEND_M) & (q[:, 1] <= hi[1] + BLEND_M)
                if m.any():
                    d[m] = np.minimum(d[m], _ring_dist(r, q[m]))
            t = np.clip(1.0 - d / BLEND_M, 0.0, 1.0)
            w[rest] = t * t * (3.0 - 2.0 * t)
        return w


class SiteGrader:
    """The ground under the buildings (like busyard.YardGrader's yards): apply(lat, lon, z) gives z with every
    footprint's ground near the points levelled; wrap(dem) a dem.Dem-like sampler that does the same. The
    footprints are the map cells' "buildings" layer (read on demand and kept); the raw dem is what the collar is
    read from. Only the countries that keep the raw DSM (dem.RAW_GROUND_COUNTRIES) are touched."""

    def __init__(self, md, dem, raw=None, country_at=None):
        self.md = md
        self.dem = dem
        self.raw = frozenset(demmod.RAW_GROUND_COUNTRIES if raw is None else raw)
        self._country = country_at if country_at is not None else demmod.country_at
        self._cells = {}            # cell key -> ((building id, ring lon/lat, la0, la1, lo0, lo1), ...)
        self._plans = {}            # (cell key, building id) -> SitePlan
        self._lock = threading.Lock()

    @property
    def enabled(self):
        return self.md is not None and bool(self.raw)

    def _cell(self, key):
        with self._lock:
            got = self._cells.get(key)
        if got is not None:
            return got
        items = []
        try:
            f = self.md.cell(key, layers=("buildings",), kind="demand").layers.get("buildings")
        except Exception as e:          # (an unreadable or missing cell: no flattening here, never no block)
            log.debug("sites: %s: %s: %s", key, type(e).__name__, e)
            f = None
        if f is not None and len(f):
            lat0, lon0 = demmod.tile_lat_lon(key.x, key.y, key.z)
            ids = getattr(f, "ids", None)
            for i in range(len(f)):
                parts = f.parts(i)
                if not parts or not parts[0]:
                    continue
                ring = np.asarray(parts[0][0], np.float64)
                if len(ring) < 3 or _area_m(ring) < MIN_AREA_M2:
                    continue
                items.append((ids[i] if ids is not None else i, ring,
                              float(ring[:, 1].min()), float(ring[:, 1].max()),
                              float(ring[:, 0].min()), float(ring[:, 0].max())))
        items = tuple(items)
        with self._lock:
            if len(self._cells) > 256:
                self._cells.pop(next(iter(self._cells)))
            self._cells[key] = items
        return items

    def _items(self, la0, lo0, la1, lo1):
        """The footprints whose box reaches the points' box (their cells' layer), as (cell key, id, ring)."""
        dla = BLEND_M / KY
        dlo = BLEND_M / (111320.0 * max(dmath.cos(math.radians((la0 + la1) / 2.0)), 1e-6))
        try:
            keys = mapcells.cells_for_bbox(la0 - dla, lo0 - dlo, la1 + dla, lo1 + dlo, max_cells=MAX_CELLS)
        except ValueError:
            return []
        out = []
        seen = set()
        for k in keys:
            for bid, ring, b_la0, b_la1, b_lo0, b_lo1 in self._cell(k):
                if b_la1 < la0 - dla or b_la0 > la1 + dla or b_lo1 < lo0 - dlo or b_lo0 > lo1 + dlo:
                    continue
                if isinstance(bid, str):        # (a building in two cells' layers is levelled once)
                    if bid in seen:
                        continue
                    seen.add(bid)
                out.append((k, bid, ring))
        return out

    def _neighbours(self, key, bid, ring):
        """The near footprints' rings (lon/lat) whose own roofs this one's collar must not read: those whose box
        reaches this footprint's box widened by the collar's reach (COLLAR_MAX_M, the biggest one's)."""
        la0, la1 = float(ring[:, 1].min()), float(ring[:, 1].max())
        lo0, lo1 = float(ring[:, 0].min()), float(ring[:, 0].max())
        la_c, lo_c = (la0 + la1) / 2.0, (lo0 + lo1) / 2.0
        kx = 111320.0 * max(dmath.cos(math.radians(la_c)), 1e-6)
        dla = (COLLAR_MAX_M * COLLAR_STEPS[-1] + BLEND_M) / KY
        dlo = (COLLAR_MAX_M * COLLAR_STEPS[-1] + BLEND_M) / kx
        near = []
        for other_bid, other_ring, b_la0, b_la1, b_lo0, b_lo1 in self._cell(key):
            if other_bid == bid:
                continue
            if b_la1 < la0 - dla or b_la0 > la1 + dla or b_lo1 < lo0 - dlo or b_lo0 > lo1 + dlo:
                continue
            d = (other_ring[:, 1].mean() - la_c) ** 2 * KY ** 2 + (other_ring[:, 0].mean() - lo_c) ** 2 * kx ** 2
            near.append((d, other_ring))
        near.sort(key=lambda t: t[0])
        return [r for _, r in near[:AVOID_MAX]]

    def _plan(self, key, bid, ring):
        k = (key, bid)
        with self._lock:
            p = self._plans.get(k)
        if p is not None:
            return p
        zoom = demmod.zoom_for(float(ring[:, 1].mean()), 2.0)
        avoid = self._neighbours(key, bid, ring)
        p = SitePlan([ring], lambda la, lo: self.dem.sample(la, lo, zoom), avoid=avoid)
        with self._lock:
            self._plans[k] = p
            while len(self._plans) > PLANS_MAX:
                self._plans.pop(next(iter(self._plans)))
        return p

    def apply(self, lat, lon, z):
        """z with the ground under the buildings near the points levelled (z itself when none is near; any
        shape, or a scalar)."""
        if not self.enabled:
            return z
        la = np.asarray(lat, np.float64)
        lo = np.asarray(lon, np.float64)
        if la.size == 0:
            return z
        shape = np.broadcast(la, lo).shape
        la1 = np.broadcast_to(la, shape).ravel()
        lo1 = np.broadcast_to(lo, shape).ravel()
        la_min, la_max = float(la1.min()), float(la1.max())
        lo_min, lo_max = float(lo1.min()), float(lo1.max())
        try:
            if self._country((la_min + la_max) / 2.0, (lo_min + lo_max) / 2.0) not in self.raw:
                return z
            items = self._items(la_min, lo_min, la_max, lo_max)
        except Exception as e:
            log.debug("sites: items: %s: %s", type(e).__name__, e)
            return z
        if not items:
            return z
        out = np.array(np.broadcast_to(np.asarray(z, np.float64), shape), np.float64).ravel()
        # a coarse cell index of the points, so each footprint tests only its own neighbourhood (a block's
        # 262k-point grid at ~300 footprints was 1.7 s a chunk without it)
        cell_m = 32.0
        kxr = 111320.0 * max(dmath.cos(math.radians((la_min + la_max) / 2.0)), 1e-6)
        dla = cell_m / KY
        dlo = cell_m / kxr
        ncols = max(1, int(math.floor((lo_max - lo_min) / dlo)) + 1)
        ci = np.clip(np.floor((lo1 - lo_min) / dlo).astype(np.int64), 0, ncols - 1)
        cj = np.floor((la1 - la_min) / dla).astype(np.int64)
        key = cj * ncols + ci
        order = np.argsort(key, kind="stable")
        skey = key[order]
        for key_, bid, ring in items:
            p = self._plan(key_, bid, ring)
            if p.plane is None:
                continue
            b_la0, b_lo0, b_la1, b_lo1 = p.bb
            i0 = int(math.floor((b_lo0 - BLEND_M / kxr - lo_min) / dlo))
            i1 = int(math.floor((b_lo1 + BLEND_M / kxr - lo_min) / dlo))
            j0 = int(math.floor((b_la0 - BLEND_M / KY - la_min) / dla))
            j1 = int(math.floor((b_la1 + BLEND_M / KY - la_min) / dla))
            parts = []
            for jj in range(max(0, j0), min(int(cj.max()), j1) + 1):
                base = jj * ncols
                for ii in range(max(0, i0), min(ncols - 1, i1) + 1):
                    k_ = base + ii
                    a = int(np.searchsorted(skey, k_, "left"))
                    b = int(np.searchsorted(skey, k_, "right"))
                    if b > a:
                        parts.append(order[a:b])
            if not parts:
                continue
            idx = parts[0] if len(parts) == 1 else np.concatenate(parts)
            x = (lo1[idx] - p.lon0) * p.kx
            y = (la1[idx] - p.lat0) * KY
            near = (x >= p.lo[0] - BLEND_M) & (x <= p.hi[0] + BLEND_M) & \
                   (y >= p.lo[1] - BLEND_M) & (y <= p.hi[1] + BLEND_M)
            if not near.any():
                continue
            sel = idx[near]
            pts = np.column_stack(((lo1[sel] - p.lon0) * p.kx, (la1[sel] - p.lat0) * KY))
            w = p.weight(pts)
            mx, my, z0, gx, gy = p.plane
            zp = z0 + (pts[:, 0] - mx) * gx + (pts[:, 1] - my) * gy
            hit = w > 0.0
            if hit.any():
                out[sel[hit]] = out[sel[hit]] + w[hit] * (zp[hit] - out[sel[hit]])
        res = out.reshape(shape)
        return float(res) if res.ndim == 0 else res

    def wrap(self, dem):
        return _SiteDem(self, dem)


class _SiteDem:
    """dem.Dem with sample() passed through apply(); everything else delegates (like grading.GradedDem)."""

    def __init__(self, grader, dem):
        self._grader, self._dem = grader, dem

    def sample(self, lat, lon, zoom, progress=None):
        base = self._dem.sample(lat, lon, zoom, progress) if progress is not None else self._dem.sample(lat, lon, zoom)
        return self._grader.apply(lat, lon, base)

    def __getattr__(self, name):
        return getattr(self._dem, name)


_signature = []


def signature():
    """The levelling rules' fingerprint: the cached ground (the terrain blocks, the road/far tiles, the baked
    models) that stands on it holds this, so a change of the rules rebuilds them. The code key covers this file
    too (revisit.source_closure); this covers a packaged build's rules-only change and the raw-country switch."""
    if not _signature:
        import hashlib
        import json
        _signature.append(hashlib.sha1(json.dumps(
            [RULES_VERSION, COLLAR_MIN_M, COLLAR_OF_R, COLLAR_MAX_M, list(COLLAR_STEPS), BLEND_M, SLOPE_MAX,
             MIN_AREA_M2, sorted(demmod.RAW_GROUND_COUNTRIES)], sort_keys=True).encode()).hexdigest()[:16])
    return _signature[0]


def load(md, dem):
    """The process's grader, or None: no map data (no footprints to read), or no country keeps the raw DSM."""
    if md is None or not demmod.RAW_GROUND_COUNTRIES:
        return None
    try:
        return SiteGrader(md, dem)
    except Exception as e:          # (never no terrain for a filter)
        log.warning("sites: no ground under the buildings (%s: %s)", type(e).__name__, e)
        return None