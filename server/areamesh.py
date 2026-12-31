"""The ground's paved areas (2GIS pavers and asphalt) as a render-only mesh, for the game and beside the
viewer's own copy.

The terrain block is a 1 m sample grid (terrain.lua, write_ter): its layer maps cannot hold a straight
diagonal edge, they step along the samples. surface.paint_ground_pads therefore leaves the paved areas to
this mesh (their samples go back to the land cover they were painted over), and the mod draws it over the
terrain as a TSStatic with collisionType None (the terrain keeps the physics, its surface under the mesh is
the land cover). The viewer builds the same rings itself (native/viewer/web/areas.js), from the JSON this
module writes beside the shape.

The rings are areaground.local_rings': block-local metres (x east, y north), clipped to the block, rounded
to 1 cm. The mesh follows the same quantised heights the terrain uses (heightmap.heights' formula), so it
lies on the ground with a hair's lift, and its uv is world metres over the material's square."""
import json
import logging
import os

import numpy as np

import areaground
import cdae
import fast
import geodesy
import heightmap

log = logging.getLogger("earthd.areamesh")

# group -> (the mod's pavement material (art/.../eu_surfaces), the texture's world square in metres). The
# materials are the mod's own walk set: a TSStatic's material, not a TerrainMaterial's.
MATERIAL = {"pavers": ("bne_eu_walk_pavers", 1.8),
            "asphalt": ("bne_eu_asphalt_walk", 4.0)}
MATERIAL_ORDER = ("pavers", "asphalt")
LIFT = 0.06          # m above the quantised ground (the viewer's ground.LIFT)


def _height(qgrid, z_base, max_height, x, y, square):
    """Bilinear quantised height (heightmap.heights' formula) at block-local (x, y) m: qgrid's row 0 is the
    block's south (write_ter), so sample (gx, gy) is at (gx * square, gy * square)."""
    n = qgrid.shape[0]
    fx = min(n - 1.0001, max(0.0, x / square))
    fy = min(n - 1.0001, max(0.0, y / square))
    i, j = int(fx), int(fy)
    tx, ty = fx - i, fy - j
    q = ((qgrid[j, i] * (1 - tx) + qgrid[j, i + 1] * tx) * (1 - ty)
         + (qgrid[j + 1, i] * (1 - tx) + qgrid[j + 1, i + 1] * tx) * ty)
    return float(z_base) + float(q) * (max_height / 65536.0)


def _in_tri(p, a, b, c):
    """True when p is inside (or on) the triangle abc: a point on an edge must not eat an ear."""
    d1 = (p[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (p[1] - b[1])
    d2 = (p[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (p[1] - c[1])
    d3 = (p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1])
    return not (((d1 < -1e-9) or (d2 < -1e-9) or (d3 < -1e-9))
                and ((d1 > 1e-9) or (d2 > 1e-9) or (d3 > 1e-9)))


def triangulate(pts):
    """Ear-clip a simple polygon ([[x, y], ...], no closing point) into (m, 3) index triples, counter-
    clockwise seen from above (+z), or an empty (0, 3) array. 2GIS rings are simple; a collinear or
    degenerate tail (an empty ear) is dropped, leaving what was cut."""
    n = len(pts)
    if n < 3:
        return np.zeros((0, 3), np.int64)
    area = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    idx = list(range(n)) if area >= 0 else list(range(n))[::-1]
    out = []
    guard = 4 * n * n + 16
    while len(idx) > 3 and guard > 0:
        guard -= 1
        m = len(idx)
        ear = -1
        for k in range(m):
            a, b, c = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            pa, pb, pc = pts[a], pts[b], pts[c]
            cross = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
            if cross <= 1e-12:          # (reflex or collinear: not an ear)
                continue
            if any(j != a and j != b and j != c and _in_tri(pts[j], pa, pb, pc) for j in idx):
                continue
            ear = k
            out.append((a, b, c))
            break
        if ear < 0:
            break                        # (a degenerate ring: keep the ears already cut)
        idx.pop(ear)
    if len(idx) == 3:
        a, b, c = idx
        pa, pb, pc = pts[a], pts[b], pts[c]
        cross = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if cross > 1e-12:                # (a collinear tail is a zero-area triangle: drop it)
            out.append((a, b, c))
    return np.asarray(out, np.int64) if out else np.zeros((0, 3), np.int64)


def build(rings, qgrid, z_base, max_height, square=heightmap.SQUARE):
    """(positions (n, 3), tris (m, 3), uvs (n, 2), materials (list), tri_materials (m,)) of the paved rings,
    or None when nothing triangulates. z is the quantised ground minus z_base (the mesh is placed at zBase
    like the terrain block), so the shape's own heights are small; uv is world metres / the material's
    square, from the block's south-west corner (the shapes share the one origin)."""
    mats = [MATERIAL[g][0] for g in MATERIAL_ORDER]
    index = {g: i for i, g in enumerate(MATERIAL_ORDER)}
    P, UV, T, M = [], [], [], []
    for group, pts in rings:
        if group not in index:
            continue
        tris = triangulate(pts)
        if not len(tris):
            continue
        tile = MATERIAL[group][1]
        base = len(P)
        for x, y in pts:
            P.append((x, y, _height(qgrid, z_base, max_height, x, y, square) - z_base + LIFT))
            UV.append((x / tile, y / tile))
        T.append(tris + base)
        M.append(np.full(len(tris), index[group], np.int64))
    if not P:
        return None
    return (np.asarray(P, np.float64), np.concatenate(T), np.asarray(UV, np.float64), mats,
            np.concatenate(M))


def write(out_dir, areas_name, ground_name, rings, qgrid, z_base, max_height, square=heightmap.SQUARE):
    """Write the viewer's areas JSON (areas_name) and the game's ground .cdae (ground_name) of `rings` into
    out_dir; returns (areas_name, ground_name) with the shape name None when it could not be built."""
    out = [{"g": group, "r": [c for pt in pts for c in pt]} for group, pts in rings]
    tmp = os.path.join(out_dir, areas_name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"v": 1, "rings": out}, f, separators=(",", ":"))
        os.replace(tmp, os.path.join(out_dir, areas_name))
    except OSError as e:
        log.debug("2GIS areas: %s: %s", type(e).__name__, e)
        return None, None
    built = build(rings, qgrid, z_base, max_height, square)
    if built is None:
        return areas_name, None
    P, T, UV, mats, TM = built
    try:
        cdae.write(os.path.join(out_dir, ground_name), P, T, uvs=UV, material=mats,
                   tri_materials=TM, object_name="ground")
    except Exception as e:              # (no mesh rather than no ground)
        log.debug("2GIS ground mesh: %s: %s", type(e).__name__, e)
        return areas_name, None
    return areas_name, ground_name


def cached_keep(frame, cx, cy, size, qgrid):
    """A minimal `keep` for export() of a block read from the disk cache: the lat/lon bounds of the block
    (export only needs their min/max) and the quantised heights qgrid."""
    xs, ys = heightmap.sample_coords(cx, cy, size)
    xs = xs[[0, size // 2, size - 1]]
    ys = ys[[0, size // 2, size - 1]]
    if type(frame) is geodesy.EnuFrame:          # (as heightmap.surface: the native frame or any fallback)
        lat, lon = fast._ef.block_coordinates(xs, ys, frame.origin, frame.rot)
    else:
        lat, lon, _ = frame.enu_to_geodetic(xs, ys[:, None], 0.0)
        lat, lon = (np.broadcast_to(np.asarray(a, np.float64), (len(ys), len(xs))) for a in (lat, lon))
    return {"lat": lat, "lon": lon, "qgrid": qgrid}


def export(out_dir, aid, cx, cy, frame, keep, size, z_base, max_height, square=heightmap.SQUARE, md=None):
    """The block's paved areas as (areas_name, ground_name) written into out_dir, or (None, None) when it
    has no paved area. `keep` is heightmap.generate's grids (lat, lon, qgrid), cx/cy the block's centre in
    `frame`'s ENU (m), size its edge in samples. With `md`, the areas come from the map data's land_use
    layer (yandexosm tiles); without it, the legacy static dataset. Never raises: no areas rather than no
    ground."""
    half = size * square / 2
    try:
        la = np.asarray(keep["lat"], np.float64)
        lo = np.asarray(keep["lon"], np.float64)
        rings = areaground.local_rings(frame, float(la.min()), float(la.max()),
                                       float(lo.min()), float(lo.max()),
                                       cx - half, cy - half, size * square, md=md)
    except Exception as e:
        log.debug("2GIS areas: %s: %s", type(e).__name__, e)
        return None, None
    if not rings:
        return None, None
    return write(out_dir, "areas_%s_%s_%s.json" % (aid, cx, cy), "ground_%s_%s_%s.cdae" % (aid, cx, cy),
                 rings, keep["qgrid"], z_base, max_height, square)
