"""The ground under the flat areas levelled (Russia's raw DSM, 2026-11-27).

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

A building's ground is only lowered (its roof, read in the raw DSM, to the yard the collar reads); it is never
raised over the ground round it, so a footprint whose plane came out too high cannot lift the yard between the
houses -- a collar that survived along one edge only (a shared wall, a courtyard: the neighbours left no yard)
is a line, not a plane, and its fit tilts far past the ground read round it (Sarapul's 56.476055, 53.816114,
2026-11-27: "такие спайки рельефа надо сглаживать до общего уровня ... а тут такая гора"). The plane is also
clamped to the collar's own levels (PLANE_MARGIN_M, its PLANE_TRIM_PC..100-PLANE_TRIM_PC percentiles: a lone roof
tail or a tree is left out), so the same bad fit cannot dig a pit on the far side either. And its slope is
clamped to what the collar read: SLOPE_SUPPORT * (the collar's level span) / (the collar's extent) -- a collar
along one edge only supports little across the site, so the 17%-clamped tilt that crossed the roof and cut a
wedge through it (a Sarapul courtyard between the houses, whose ground stepped, 2026-11-27) is bounded. A
well-fit plane (a real slope, a lot) stays within its collar's levels, so neither bound touches it. The flat
paved areas below are flattened both ways (their asphalt is painted on the ground): only the buildings are
one-sided.

The same holds for the flat paved areas: a parking lot's asphalt and stall lines are painted on the ground
itself (surface.paint_lots, parking.finish_markings), so the raw DSM's bumps show through them. A lot's plane is
fitted on its OWN interior (LOT_SAMPLE_M apart, its bumps -- what the fit must smooth away -- left out where a
neighbour building's roof stands), not on a collar up to 48 m outside it (the 144 m lot along the Kama read its
slope from outside its own ground): the lot keeps its own fall (the user, 2026-11-27: "ровная плоскость по
уклону, без бугров") as a plane, and the bins below it are cut or filled to it. Buildings are applied after the
lots, so a house stands on its own ground, whatever lot polygon it sits in. Only the paved lots (class
"parking"; grass and gravel left alone).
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
SLOPE_SUPPORT = 1.0         # ... and to the slope the collar's own levels support: (zhi - zlo) / its extent. A collar
                            # that survived along one edge only (a shared wall, a courtyard) fits a line, and its
                            # 17 %-clamped tilt crossed the roof (part cut, part kept: the Sarapul courtyard's steps,
                            # 2026-11-27); the levels read over the collar span only this much across the site.
PLANE_MARGIN_M = 0.5        # ... and to this far outside the levels the collar read (a collar along one edge only
                            # fits a line, not a plane: its extrapolation must not run away from the ground read
                            # round the footprint -- neither a hill over the yard nor a pit under it)
PLANE_TRIM_PC = 10.0        # the levels are the collar's PLANE_TRIM_PC..100-PLANE_TRIM_PC percentiles: a lone roof
                            # tail or a tree (one collar ray) is not the site's ground, and must not lift the plane
LOT_SAMPLE_M = 4.0          # a parking lot's plane is fitted on the DEM every this INSIDE its own ring (not on the
                            # collar outside: the lot itself is the area to flatten, and its own bumps are what the
                            # fit must smooth away -- a 144 m embankment lot read its slope from 48 m outside it)
LOT_MAX_SAMPLES = 2000      # ... capped (a big lot's grid: a few thousand samples, not a cell's whole raster)
MIN_AREA_M2 = 20.0          # a smaller footprint (a shed, a kiosk) carries no roof in the DSM: left alone
LOT_LAYER = "infrastructure"   # the parking lots' layer (Overture; class "parking", painted on the ground)
LOT_MIN_AREA_M2 = 40.0      # a smaller parking polygon is a bay or a shed's apron: left alone
MAX_CELLS = 64              # map cells read for one apply()'s box (a block or a far tile, never a continent)
PLANS_MAX = 4096            # footprints' fitted planes kept (a city's, then the oldest reused)
AVOID_MAX = 64              # neighbour footprints whose roofs the collar leaves out (the nearest ones)
KY = 110574.0               # m per degree of latitude (busyard's)
RULES_VERSION = 5           # bump when the levelling rules change in a way the caches must rebuild for (3: the road
                            # plans' ground is the levelled surface, so the tiles that stand on it rebuild too;
                            # 4: a building's ground is only lowered, never raised, and its plane is clamped to the
                            # collar's levels -- a bad pick flattens, it neither builds a hill nor digs a pit;
                            # 5: a parking lot is fitted on its own interior (its bumps smoothed away, its slope
                            # kept) and every plane is clamped to the slope the collar's levels support)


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
    fitted to the collar just outside them (a parking lot: fitted on its own interior instead). avoid: the lon/lat
    rings of the near footprints whose own roofs the collar must not read (a row of houses shares walls, and the
    DSM's tail of the next roof is no ground either). use_inside: a flat paved area (a parking lot) -- its own
    ground is the area to flatten, so the fit samples inside it; a building's inside is its roof and is left out.
    The slope is clamped to what the fit points support (SLOPE_SUPPORT): a collar along one edge only is a line
    whose perpendicular tilt is not read from anything."""

    def __init__(self, rings, dem_sample, avoid=(), use_inside=False):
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
        self.zlo = self.zhi = None      # the collar's trimmed levels (the plane is clamped to these: PLANE_MARGIN_M)
        area = sum(_area_m(np.asarray(r, float)) for r in rings)
        r_eq = math.sqrt(max(area, 1.0) / math.pi)
        collar_m = min(COLLAR_MAX_M, max(COLLAR_MIN_M, COLLAR_OF_R * r_eq))
        self._avoid = [np.column_stack(((np.asarray(r[:, 0], float) - self.lon0) * self.kx,
                                        (np.asarray(r[:, 1], float) - self.lat0) * KY))
                       for r in avoid if len(r) >= 3]
        pts = self._fit_points(collar_m, use_inside)
        if pts is None or len(pts) < 3:
            return
        la = self.lat0 + pts[:, 1] / KY
        lo = self.lon0 + pts[:, 0] / self.kx
        z = np.asarray(dem_sample(la, lo), float).ravel()
        ok = np.isfinite(z)
        pts, z = pts[ok], z[ok]
        if len(z) < 3:
            return
        mx, my = pts.mean(0)
        A = np.column_stack((pts[:, 0] - mx, pts[:, 1] - my, np.ones(len(pts))))
        coef, *_ = dnp.lstsq(A, z, rcond=None)
        res = z - dnp.matmul(A, coef)
        keep = np.abs(res) <= max(2.0 * float(res.std()), 0.5)     # (a tree, a wall, a neighbour's roof: left out)
        if keep.sum() >= 3:
            coef, *_ = dnp.lstsq(A[keep], z[keep], rcond=None)
        gxy = np.array(coef[:2], float)
        zk = z[keep] if keep.any() else z
        self.zlo, self.zhi = (float(v) for v in np.percentile(zk, [PLANE_TRIM_PC, 100.0 - PLANE_TRIM_PC]))
        # the plane may not tilt past what the collar's own levels support across the site: a collar along one edge
        # only fits a line, and its 17 %-clamped tilt cut a wedge through the roof (the Sarapul courtyard's steps)
        ext = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 1.0)
        cap = min(SLOPE_MAX, SLOPE_SUPPORT * max(float(np.ptp(zk)), 0.0) / ext)
        g = float(dnp.hypot(*gxy))
        if g > cap:
            gxy *= cap / g
        z0 = float(np.mean(z[keep] - (pts[keep, 0] - mx) * gxy[0] - (pts[keep, 1] - my) * gxy[1]))
        self.plane = (float(mx), float(my), z0, float(gxy[0]), float(gxy[1]))

    def _fit_points(self, collar_m, use_inside):
        """The points the plane is fitted on: a parking lot's own interior (its bumps are what the fit smooths away,
        and its slope is the lot's own, not a collar 48 m out); else the collar just outside the footprint (a
        building's inside is its roof, never the fit)."""
        if use_inside:
            inside = self._interior_grid()
            if inside is not None and len(inside) >= 3:
                return inside
        collar = self._collar(collar_m, keep_inside=use_inside)
        if collar is None or len(collar) < 3:     # (a courtyard or a dense block: the neighbours left no yard)
            collar = self._collar(collar_m, avoid=False, keep_inside=use_inside)
        return collar

    def _interior_grid(self):
        """A grid of points inside the rings (LOT_SAMPLE_M apart, LOT_MAX_SAMPLES capped), the near buildings' own
        roofs left out -- the parking lot's own surface, whose plane is fitted (its bumps smoothed away)."""
        step = LOT_SAMPLE_M
        w, h = float(self.hi[0] - self.lo[0]), float(self.hi[1] - self.lo[1])
        while ((w / step + 1.0) * (h / step + 1.0)) > LOT_MAX_SAMPLES:
            step *= 1.5
        xs = np.arange(self.lo[0], self.hi[0] + step, step)
        ys = np.arange(self.lo[1], self.hi[1] + step, step)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.column_stack((gx.ravel(), gy.ravel()))
        pts = pts[self.inside(pts)]
        if not len(pts):
            return None
        drop = np.zeros(len(pts), bool)
        for r in self._avoid:                       # (a neighbour's roof inside the lot's ring is no asphalt)
            if len(r) < 3 or drop.all():
                continue
            lo, hi = r.min(0), r.max(0)
            m = (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]) & ~drop
            if m.any():
                idx = np.flatnonzero(m)
                drop[idx[polygon.contains_points(r, pts[idx])]] = True
        pts = pts[~drop]
        return pts if len(pts) else None

    def _collar(self, d, avoid=True, keep_inside=False):
        """The points just outside the rings: each edge's midpoint pushed out by d and COLLAR_STEPS[-1] d, the side
        that is outside the footprint (the other side is over the roof). avoid: leave out the points inside a near
        neighbour's footprint too (its own roof is no ground); the fallback when that leaves nothing. keep_inside:
        keep the points inside its own ring (a parking lot's own surface, which is the area to flatten)."""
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
        drop = np.zeros(len(q), bool)
        if not keep_inside:                 # (a building's inside is its roof: never the fit)
            for r, (lo, hi) in zip(self.rings, self.bbs):
                m = (q[:, 0] >= lo[0]) & (q[:, 0] <= hi[0]) & (q[:, 1] >= lo[1]) & (q[:, 1] <= hi[1]) & ~drop
                if m.any():
                    idx = np.flatnonzero(m)
                    drop[idx[polygon.contains_points(r, q[idx])]] = True
        for r in (self._avoid if avoid else ()):     # (a neighbour's own roof is not this one's yard, even inside a lot)
            if drop.all():
                break
            lo, hi = r.min(0), r.max(0)
            m = (q[:, 0] >= lo[0]) & (q[:, 0] <= hi[0]) & (q[:, 1] >= lo[1]) & (q[:, 1] <= hi[1]) & ~drop
            if m.any():
                idx = np.flatnonzero(m)
                drop[idx[polygon.contains_points(r, q[idx])]] = True
        q = q[~drop]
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
    """The ground under the flat areas (like busyard.YardGrader's yards): apply(lat, lon, z) gives z with every
    flat area's ground near the points levelled -- the buildings (their roofs stand in the raw DSM) and the paved
    parking lots (their asphalt and stall lines are painted on the ground); wrap(dem) a dem.Dem-like sampler that
    does the same. The footprints are the map cells' "buildings" and "infrastructure" layers (read on demand and
    kept); the raw dem is what the collar is read from. Only the countries that keep the raw DSM
    (dem.RAW_GROUND_COUNTRIES) are touched."""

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
        """The cell's (buildings, parking lots): (id, lon/lat ring, la0, la1, lo0, lo1) each."""
        with self._lock:
            got = self._cells.get(key)
        if got is not None:
            return got
        try:
            layers = self.md.cell(key, layers=("buildings", LOT_LAYER), kind="demand").layers
        except Exception as e:          # (an unreadable or missing cell: no flattening here, never no block)
            log.debug("sites: %s: %s: %s", key, type(e).__name__, e)
            try:                        # (the houses still levelled: a lot layer must not take them with it)
                layers = self.md.cell(key, layers=("buildings",), kind="demand").layers
            except Exception as e2:
                log.debug("sites: %s: %s: %s", key, type(e2).__name__, e2)
                layers = {}
        got = (self._parse(layers.get("buildings"), lot=False),
               self._parse(layers.get(LOT_LAYER), lot=True))
        with self._lock:
            if len(self._cells) > 256:
                self._cells.pop(next(iter(self._cells)))
            self._cells[key] = got
        return got

    @staticmethod
    def _parse(f, lot):
        """A layer's footprints, (id, lon/lat ring, la0, la1, lo0, lo1) each: the buildings, or the paved parking
        lots (the infrastructure polygons of class "parking"; grass, gravel and dirt left alone)."""
        out = []
        if f is None or not len(f):
            return ()
        ids = getattr(f, "ids", None)
        min_area = LOT_MIN_AREA_M2 if lot else MIN_AREA_M2
        cls = None
        if lot:
            import parking as parkingmod
            cls = f.attrs.get("class")
        for i in range(len(f)):
            if lot:
                if f.kind[i] != 3 or cls is None or str(cls[i]) not in parkingmod.LOT_CLASSES:
                    continue
                if parkingmod.lot_unpaved(f, i):
                    continue
            parts = f.parts(i)
            if not parts or not parts[0]:
                continue
            ring = np.asarray(parts[0][0], np.float64)
            if len(ring) < 3 or _area_m(ring) < min_area:
                continue
            out.append((ids[i] if ids is not None else i, ring,
                        float(ring[:, 1].min()), float(ring[:, 1].max()),
                        float(ring[:, 0].min()), float(ring[:, 0].max())))
        return tuple(out)

    def _items(self, la0, lo0, la1, lo1):
        """The footprints whose box reaches the points' box, (buildings, parking lots) of (cell key, id, ring)."""
        dla = BLEND_M / KY
        dlo = BLEND_M / (111320.0 * max(dmath.cos(math.radians((la0 + la1) / 2.0)), 1e-6))
        try:
            keys = mapcells.cells_for_bbox(la0 - dla, lo0 - dlo, la1 + dla, lo1 + dlo, max_cells=MAX_CELLS)
        except ValueError:
            return (), ()
        b_out, l_out = [], []
        b_seen, l_seen = set(), set()
        for k in keys:
            bld, lots = self._cell(k)
            for items, out, seen in ((bld, b_out, b_seen), (lots, l_out, l_seen)):
                for bid, ring, b_la0, b_la1, b_lo0, b_lo1 in items:
                    if b_la1 < la0 - dla or b_la0 > la1 + dla or b_lo1 < lo0 - dlo or b_lo0 > lo1 + dlo:
                        continue
                    if isinstance(bid, str):    # (one in two cells' layers is levelled once)
                        if bid in seen:
                            continue
                        seen.add(bid)
                    out.append((k, bid, ring))
        return tuple(b_out), tuple(l_out)

    def _neighbours(self, key, bid, ring):
        """The near buildings' rings (lon/lat) whose own roofs this one's collar must not read: those whose box
        reaches this footprint's box widened by the collar's reach (COLLAR_MAX_M, the biggest one's)."""
        la0, la1 = float(ring[:, 1].min()), float(ring[:, 1].max())
        lo0, lo1 = float(ring[:, 0].min()), float(ring[:, 0].max())
        la_c, lo_c = (la0 + la1) / 2.0, (lo0 + lo1) / 2.0
        kx = 111320.0 * max(dmath.cos(math.radians(la_c)), 1e-6)
        dla = (COLLAR_MAX_M * COLLAR_STEPS[-1] + BLEND_M) / KY
        dlo = (COLLAR_MAX_M * COLLAR_STEPS[-1] + BLEND_M) / kx
        near = []
        bld, _ = self._cell(key)            # (a lot's collar crosses a house's roof too: never the fit)
        for other_bid, other_ring, b_la0, b_la1, b_lo0, b_lo1 in bld:
            if other_bid == bid:
                continue
            if b_la1 < la0 - dla or b_la0 > la1 + dla or b_lo1 < lo0 - dlo or b_lo0 > lo1 + dlo:
                continue
            d = (other_ring[:, 1].mean() - la_c) ** 2 * KY ** 2 + (other_ring[:, 0].mean() - lo_c) ** 2 * kx ** 2
            near.append((d, other_ring))
        near.sort(key=lambda t: t[0])
        return [r for _, r in near[:AVOID_MAX]]

    def _plan(self, key, bid, ring, use_inside=False):
        k = (key, "l" if use_inside else "b", bid)
        with self._lock:
            p = self._plans.get(k)
        if p is not None:
            return p
        zoom = demmod.zoom_for(float(ring[:, 1].mean()), 2.0)
        avoid = self._neighbours(key, bid, ring)
        p = SitePlan([ring], lambda la, lo: self.dem.sample(la, lo, zoom), avoid=avoid, use_inside=use_inside)
        with self._lock:
            self._plans[k] = p
            while len(self._plans) > PLANS_MAX:
                self._plans.pop(next(iter(self._plans)))
        return p

    def apply(self, lat, lon, z):
        """z with the ground under the flat areas near the points levelled (the buildings and the parking lots;
        z itself when none is near; any shape, or a scalar)."""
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
            bld, lots = self._items(la_min, lo_min, la_max, lo_max)
        except Exception as e:
            log.debug("sites: items: %s: %s", type(e).__name__, e)
            return z
        if not bld and not lots:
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
        # the lots first (a lot's plane under a house), then the houses themselves (the house's own ground wins)
        jobs = [(key_, bid, ring, True) for key_, bid, ring in lots]
        jobs += [(key_, bid, ring, False) for key_, bid, ring in bld]
        for key_, bid, ring, use_inside in jobs:
            p = self._plan(key_, bid, ring, use_inside)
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
            # (the plane may not leave the collar's trimmed levels: a collar along one edge fits a line, whose
            # extrapolation across the site would be a hill -- clamp it to the sampled levels, PLANE_MARGIN_M)
            if p.zlo is not None:
                zp = np.clip(zp, p.zlo - PLANE_MARGIN_M, p.zhi + PLANE_MARGIN_M)
            cur = out[sel]
            if not use_inside:          # (a building's ground is only lowered -- its roof read to the yard; it must
                zp = np.minimum(zp, cur)    # never raise the ground round it: a bad plane once built a hill there)
            hit = w > 0.0
            if hit.any():
                out[sel[hit]] = cur[hit] + w[hit] * (zp[hit] - cur[hit])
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
             SLOPE_SUPPORT, PLANE_MARGIN_M, PLANE_TRIM_PC, LOT_SAMPLE_M, LOT_MAX_SAMPLES,
             MIN_AREA_M2, LOT_LAYER, LOT_MIN_AREA_M2,
             sorted(demmod.RAW_GROUND_COUNTRIES)],
            sort_keys=True).encode()).hexdigest()[:16])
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