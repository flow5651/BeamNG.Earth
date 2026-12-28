"""Standalone terrain + Yandex HD road square (GLB) from the BeamNG.Earth pipeline.

Builds one 1024 m terrain block centred on ``--lat/--lon`` exactly as the game does
(graded DEM heightmap, road grading, satellite ground photo) and embeds the Yandex
HD road network (vmap3 ``hd_road_surface`` + ``hd_road_marking_l/a``, optional
roadside layers from ``hd_road_surface_border``/``hd_road_vegetation``/``vegetation``)
into that relief: the terrain is first graded to the whole HD corridor (road
surfaces, median, tram, curb/sidewalk shelf and pedestrian surfaces averaged to
one smooth cross-section height and blended into the surrounding terrain over
shoulders; lawns excluded), then every HD vertex is projected with
``geodesy.EnuFrame(lat, lon)``, clipped to the square, subdivided and draped onto
the drawn terrain triangles (asphalt +2.5 cm, tram +3.5 cm, divider +3.7 cm,
markings +5.5 cm, curb/sidewalk by the swept profile heights, pedestrian +17.5 cm,
lawns +1.3 cm) with adaptive local clearance for flat groups.  No OSM road meshes
and no buildings are exported.  Writes a self-contained glTF 2.0 binary (.glb),
its sidecar georeference JSON and the pipeline's 16-bit heightmap PNG.

    python tools/export_land_glb.py --lat 56.860935 --lon 53.177611 ^
        --hd-tiles <vmap3 tiles dir> --out out/izhevsk/terrain-hd-road.glb ^
        --map-server http://127.0.0.1:8787

``--hd-tiles`` runs ``node node/hd/export-glb.mjs --wgs84 ...`` (the exporter from
the research repo, ``--hd-script`` / ``$BNGE_HD_EXPORT`` overrides its path) to
get WGS84 triangles; ``--hd-json`` takes a prebuilt ``hd-road-wgs84/1.0`` JSON.
``--roads osm`` keeps the legacy OSM ``roads_tile``/``roadmesh`` road meshes,
``--roads none`` exports terrain only.

The map-data server (fork Yandex/OSM stream, BNE_MAP_SERVER) supplies roads,
walkways, buildings (for street widths only; no buildings are exported) and
land use.  Imagery is rendered by server/imagery.py (default source: yandex).
Terrain comes from the same blockworker / heightmap / grading path the game
server uses.

Outputs:
  <out>.glb            terrain mesh + textured ground + draped HD surface/markings
  <out>.json           origin, bbox, local ENU <-> glTF formula, heightmap params, HD stats
  <out>_heightmap.png  exact pipeline heightmap (1024 x 1024, 16-bit, row 0 = north)
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.normpath(os.path.join(HERE, "..", "server"))
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)

# HD road surface sits this far above the terrain triangles; adaptively raised per spot where the 2 m terrain mesh
# creases could poke through a flat HD triangle (build_hd_layer).
HD_BASE_LIFT = 0.025


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lat", type=float, required=True, help="block centre latitude (WGS84)")
    ap.add_argument("--lon", type=float, required=True, help="block centre longitude (WGS84)")
    ap.add_argument("--out", required=True, help="output .glb path (sidecar .json / _heightmap.png beside it)")
    ap.add_argument("--cache", default=os.path.normpath(os.path.join(HERE, "..", "_cache")),
                    help="BeamNG.Earth cache directory (DEM, map data, imagery, revisit); default <repo>/_cache")
    ap.add_argument("--map-server", default=os.environ.get("BNE_MAP_SERVER") or "http://127.0.0.1:8787",
                    help="fork map-data server base URL (sets BNE_MAP_SERVER)")
    ap.add_argument("--imagery", default="yandex", help="imagery chain (comma separated, default: yandex)")
    ap.add_argument("--texture-px", type=int, default=2048, help="ground texture edge in pixels (default 2048)")
    ap.add_argument("--terrain-step", type=float, default=2.0,
                    help="terrain mesh sample spacing in metres (default 2; heightmap stays 1 m)")
    ap.add_argument("--no-surface", action="store_true",
                    help="disable surface.py land cover (faster, but no inferred town sidewalks/widths)")
    ap.add_argument("--roads", choices=("hd", "osm", "none"), default="hd",
                    help="road geometry: hd = Yandex vmap3 HD network draped onto the relief (default); "
                         "osm = legacy pipeline roads_tile meshes; none = terrain only")
    ap.add_argument("--hd-json", default=None,
                    help="pre-generated hd-road-wgs84/1.0 JSON (node node/hd/export-glb.mjs --wgs84 ...)")
    ap.add_argument("--hd-tiles", default=None,
                    help="directory with vmap3_*.bin tiles; runs the Node HD exporter to build --hd-json")
    ap.add_argument("--hd-z", type=int, default=18, help="vmap3 zoom of --hd-tiles (default 18)")
    ap.add_argument("--hd-script", default=os.environ.get("BNGE_HD_EXPORT"),
                    help="path to node/hd/export-glb.mjs (default: ../beamng/node/hd/export-glb.mjs if present)")
    ap.add_argument("--hd-node", default="node", help="node executable for --hd-tiles (default: node)")
    ap.add_argument("--hd-step", type=float, default=1.5,
                    help="max HD triangle edge (m) used to subdivide before draping onto the terrain (default 1.5)")
    ap.add_argument("--no-hd-grade", action="store_true",
                    help="skip grading the terrain to the whole HD road corridor (roads will follow the raw DEM/OSM grading)")
    ap.add_argument("--no-hd-roadside", action="store_true",
                    help="do not export roadside layers (curbs, sidewalks, pedestrian surfaces, lawns) next to HD roads")
    ap.add_argument("--hd-grade-radius", type=float, default=55.0,
                    help="disk radius (m) for averaging the graded ground across the HD road corridor (default 55)")
    ap.add_argument("--hd-grade-blend", type=float, default=25.0,
                    help="cut/fill blend distance (m) from the HD corridor to the surrounding terrain (default 25)")
    ap.add_argument("--keep-sat", action="store_true", help="also save the raw rendered satellite JPEG beside the GLB")
    ap.add_argument("--verbose", action="store_true", help="show pipeline warnings and per-tile progress")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def preflight_map_server(base):
    base = (base or "").strip().rstrip("/")
    if not base:
        return
    if "/api/" not in base:
        url = base + "/api/default/tile/0/0/0.osm"
    else:
        url = base + "/tile/0/0/0.osm"
    try:
        urllib.request.urlopen(url, timeout=10).read(1)
    except urllib.error.HTTPError:
        return                      # a 404 still means the server answers
    except Exception as e:
        raise SystemExit(f"map-data server is not reachable at {base} ({e}); start it "
                         f"(e.g. `node node/server/main.mjs` in the research repo) or pass --map-server")


# --- material table for the standalone GLB (linear RGBA, roughness, metallic) -------------------------------
def material_look(name):
    n = str(name).lower()
    if "puddle" in n:
        return None                             # game-only wet spots
    if "line_white" in n or n.endswith("_white"):
        return (0.871, 0.871, 0.839, 1.0), 0.65, 0.0
    if "line_yellow" in n or "yellow" in n:
        return (0.863, 0.539, 0.027, 1.0), 0.65, 0.0
    if "marking_blue" in n:
        return (0.0284, 0.1589, 0.6308, 1.0), 0.65, 0.0
    if "marking_red" in n:
        return (0.6867, 0.0703, 0.0603, 1.0), 0.65, 0.0
    if n == "road_median":
        return (0.2705, 0.2789, 0.2542, 1.0), 0.90, 0.0
    if n == "tram_bed":
        return (0.1329, 0.1413, 0.1384, 1.0), 0.90, 0.0
    if "asphalt" in n:
        return (0.0437, 0.0482, 0.0545, 1.0), 0.92, 0.0
    if "cobble" in n or "cobblestone" in n or "sett" in n or "brick" in n:
        return (0.24, 0.22, 0.19, 1.0), 0.90, 0.0
    if "sidewalk" in n:
        return (0.42, 0.41, 0.38, 1.0), 0.88, 0.0
    if "curb" in n or "kerb" in n:
        return (0.36, 0.36, 0.34, 1.0), 0.88, 0.0
    if "lawn" in n or "grass" in n:
        return (0.174, 0.304, 0.084, 1.0), 0.95, 0.0
    if "tactile" in n:
        return (0.55, 0.44, 0.10, 1.0), 0.80, 0.0
    if "crossing" in n or "zebra" in n:
        return (0.75, 0.75, 0.72, 1.0), 0.80, 0.0
    if "gutter" in n:
        return (0.30, 0.30, 0.29, 1.0), 0.88, 0.0
    if "drain" in n or "metal" in n:
        return (0.08, 0.08, 0.08, 1.0), 0.50, 0.60
    if "rail" in n or "sleeper" in n or "ballast" in n:
        return (0.11, 0.10, 0.09, 1.0), 0.80, 0.30
    if "gravel" in n:
        return (0.33, 0.30, 0.25, 1.0), 1.00, 0.0
    if "dirt" in n:
        return (0.20, 0.16, 0.12, 1.0), 1.00, 0.0
    if "concrete" in n or "deck" in n or "highway" in n:
        return (0.33, 0.33, 0.32, 1.0), 0.90, 0.0
    if "tram" in n:
        return (0.13, 0.14, 0.14, 1.0), 0.90, 0.0
    if "wear" in n or "crack" in n or "pothole" in n or "oil" in n or "patch" in n or "leaves" in n:
        return None
    return (0.35, 0.35, 0.35, 1.0), 0.85, 0.0


def compute_normals(pos, tris):
    import numpy as np
    n = np.zeros_like(pos, dtype=np.float64)
    if len(tris):
        p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        for k in range(3):
            np.add.at(n, tris[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    bad = ln[:, 0] < 1e-12
    n[bad] = (0.0, 1.0, 0.0)
    ln[bad] = 1.0
    return (n / ln).astype(np.float32)


def add_glb_mesh(glb, name, material_name, pos, uvs, tris, material_lookup, normals=None):
    """Append one mesh (positions in glTF space, triangles CCW) to the GLB builder."""
    import numpy as np
    pos = np.asarray(pos, np.float64)
    uvs = np.asarray(uvs, np.float64)
    tris = np.asarray(tris, np.int64)
    if not len(tris):
        return 0
    if normals is None:
        normals = compute_normals(pos, tris)
    normals = np.asarray(normals, np.float32)
    pos32 = pos.astype(np.float32)
    uv32 = uvs.astype(np.float32)
    idx = tris.astype(np.uint32).reshape(-1)
    mat = material_lookup(material_name)
    glb.add_mesh(name, mat["name"], pos32, normals, uv32, idx)
    return len(tris)


def _clip_poly_rect(poly, xmin, ymin, xmax, ymax):
    """Sutherland-Hodgman: convex polygon [(E, N), ...] clipped to an axis-aligned rectangle."""
    eps = 1e-9
    out = list(poly)

    def clip(inside, intersect):
        nonlocal out
        if not out:
            return
        res = []
        n = len(out)
        for i in range(n):
            cur = out[i]
            prev = out[(i - 1) % n]
            ci, pi = inside(cur), inside(prev)
            if ci:
                if not pi:
                    res.append(intersect(prev, cur))
                res.append(cur)
            elif pi:
                res.append(intersect(prev, cur))
        out = res

    def ix(x0):
        def f(a, b):
            d = b[0] - a[0]
            if abs(d) < 1e-15:
                return (x0, a[1])
            t = (x0 - a[0]) / d
            return (x0, a[1] + t * (b[1] - a[1]))
        return f

    def iy(y0):
        def f(a, b):
            d = b[1] - a[1]
            if abs(d) < 1e-15:
                return (a[0], y0)
            t = (y0 - a[1]) / d
            return (a[0] + t * (b[0] - a[0]), y0)
        return f

    clip(lambda p: p[0] >= xmin - eps, ix(xmin))
    clip(lambda p: p[0] <= xmax + eps, ix(xmax))
    clip(lambda p: p[1] >= ymin - eps, iy(ymin))
    clip(lambda p: p[1] <= ymax + eps, iy(ymax))
    return out


def _subdivide_tri(a, b, c, max_edge, max_depth=14):
    """Split a CCW ENU triangle at the longest-edge midpoints until every edge <= max_edge."""
    out = []
    stack = [(a, b, c, 0)]
    while stack:
        a, b, c, d = stack.pop()
        lab = math.hypot(b[0] - a[0], b[1] - a[1])
        lbc = math.hypot(c[0] - b[0], c[1] - b[1])
        lca = math.hypot(a[0] - c[0], a[1] - c[1])
        m = max(lab, lbc, lca)
        if m <= max_edge or d >= max_depth:
            out.append((a, b, c))
            continue
        if lab >= lbc and lab >= lca:
            mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
            stack.append((mid, b, c, d + 1))
            stack.append((a, mid, c, d + 1))
        elif lbc >= lca:
            mid = ((b[0] + c[0]) * 0.5, (b[1] + c[1]) * 0.5)
            stack.append((a, mid, c, d + 1))
            stack.append((a, b, mid, d + 1))
        else:
            mid = ((c[0] + a[0]) * 0.5, (c[1] + a[1]) * 0.5)
            stack.append((mid, b, c, d + 1))
            stack.append((a, b, mid, d + 1))
    return out


def grade_hd_corridor(u, hd_data, frame, half, radius_m=55.0, blend_m=25.0):
    """Grade the terrain heightfield to the whole HD road corridor (carriageways, median, tram,
    curb + sidewalk shelf and explicit pedestrian surfaces).

    The pipeline's OSM grading only flattens the OSM road strips: a wide Yandex HD avenue (two
    carriageways with a median, often wider than the OSM way) otherwise sits on the raw DEM slope,
    giving bumps and a big height difference between the two sides of one road.  The swept sidewalk
    shelf (~3 m beyond the carriageway edge) is graded too, so the slab and curb sit flat on the
    terrain instead of being cut by a slope.

    Here the HD corridor surfaces are rasterized into a mask (groups with ``grade_terrain: false``,
    i.e. lawns, are skipped); the target height is the average of the current ground over the mask
    points within ``radius_m`` (larger than the corridor width, so both carriageways, the median and
    the sidewalk shelf average to the same cross-section height and bumps are smoothed along the
    road), and the terrain is replaced by that target inside the mask and blended back to the
    surrounding ground over ``blend_m`` (cut/fill shoulders).
    """
    import numpy as np
    from PIL import Image, ImageDraw
    size = int(u.shape[1])
    square = 2.0 * half / size
    scale = 1.0 / square
    img = Image.new("L", (size, int(u.shape[0])), 0)
    draw = ImageDraw.Draw(img)
    ntri = 0
    for key, group in (hd_data.get("groups") or {}).items():
        if key.startswith("markings_"):
            continue
        # Lawns/land cover sit on the raw terrain (grade_terrain=false); flattening the mask under the whole
        # landcover_lawn polygon would grade entire city blocks flat.
        if group.get("grade_terrain") is False:
            continue
        pos_ll = np.asarray(group["positions"], np.float64)
        idx = np.asarray(group["indices"], np.int64).reshape(-1, 3)
        if not len(idx):
            continue
        e_arr, n_arr, _ = frame.geodetic_to_enu(pos_ll[:, 1], pos_ll[:, 0], 0.0)
        e_arr = np.asarray(e_arr, np.float64)
        n_arr = np.asarray(n_arr, np.float64)
        px = (e_arr + half) * scale
        py = (n_arr + half) * scale
        for i0, i1, i2 in idx:
            draw.polygon([(float(px[i0]), float(py[i0])), (float(px[i1]), float(py[i1])),
                          (float(px[i2]), float(py[i2]))], fill=255)
            ntri += 1
    mask = np.asarray(img) > 0
    if not mask.any():
        return u, {"applied": False, "reason": "empty mask"}
    try:
        from scipy.ndimage import binary_dilation, distance_transform_edt
        from scipy.signal import fftconvolve
    except Exception:
        binary_dilation = distance_transform_edt = fftconvolve = None
    if binary_dilation is not None:
        mask = binary_dilation(mask, iterations=1)
    else:
        m = mask
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            mask = mask | np.roll(m, (dy, dx), axis=(0, 1))
    r = int(math.ceil(radius_m * scale))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    kernel = ((xx * xx + yy * yy) <= (radius_m * scale) ** 2).astype(np.float64)
    if fftconvolve is not None:
        num = fftconvolve(u * mask, kernel, mode="same")
        den = fftconvolve(mask.astype(np.float64), kernel, mode="same")
    else:
        # numpy FFT fallback (zero-padded linear convolution, 'same' crop)
        hh_, ww_ = u.shape
        kh, kw = kernel.shape
        fh = 1 << int(math.ceil(math.log2(hh_ + kh - 1)))
        fw = 1 << int(math.ceil(math.log2(ww_ + kw - 1)))
        def conv(a):
            ap = np.zeros((fh, fw), np.float64)
            ap[:hh_, :ww_] = a
            kp = np.zeros((fh, fw), np.float64)
            kp[:kh, :kw] = kernel
            full = np.fft.irfft2(np.fft.rfft2(ap) * np.fft.rfft2(kp), s=(fh, fw))
            return full[r:r + hh_, r:r + ww_]
        num = conv(u * mask)
        den = conv(mask.astype(np.float64))
    target = np.where(den > 1e-9, num / np.maximum(den, 1e-9), u)
    if distance_transform_edt is not None:
        dist_m = distance_transform_edt(~mask) * square
    else:
        dist_m = np.zeros(u.shape, np.float64)
        cur = mask.copy()
        for d in range(1, int(math.ceil(blend_m / square)) + 1):
            nxt = cur.copy()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nxt = nxt | np.roll(cur, (dy, dx), axis=(0, 1))
            ring = nxt & ~cur
            dist_m[ring] = d * square
            cur = nxt
        dist_m[~mask & (cur == False)] = blend_m + square  # noqa: E712
        dist_m[dist_m == 0] = blend_m + square
        dist_m[mask] = 0.0
    s = np.clip(dist_m / float(blend_m), 0.0, 1.0)
    w = np.where(mask, 1.0, 1.0 - s * s * (3.0 - 2.0 * s))
    out = u + (target - u) * w
    diff = np.abs(out - u)
    stats = {
        "applied": True,
        "method": "disk average of the ground over the HD corridor mask (road surfaces, median, tram, curb, "
                  "sidewalk and pedestrian surfaces; lawns excluded via grade_terrain=false), "
                  "smoothstep blend to the surrounding terrain",
        "mask_area_m2": round(float(mask.sum()) * square * square, 1),
        "surface_triangles": int(ntri),
        "disk_radius_m": float(radius_m),
        "blend_width_m": float(blend_m),
        "max_change_m": round(float(diff.max()), 3),
        "changed_area_over_5cm_m2": round(float((diff > 0.05).sum()) * square * square, 1),
    }
    return out, stats


def build_clearance_grid(surface_meshes, ground_y, half, res=0.5, dilate_cells=1):
    """Grid (res m) of the road-surface top above the bare terrain (terrain plane + adaptive raise), for markings.

    The marking vertices get this offset added to the terrain height (via clearance_at(E, N), bilinear), so a
    marking stays ~3 cm above the actual asphalt triangle plane even where the flat road triangle spans a
    terrain crease and lies above (or below) the 2 m terrain mesh. Outside the road the offset is zero.
    """
    import numpy as np
    size = int(round(2.0 * half / res)) + 1
    top_grid = np.full((size, size), -1e9, np.float32)
    for md in surface_meshes:
        if md is None:
            continue
        verts = md["verts"]
        tri = md["tri"]
        top_base = md["top_base"]
        for i0, i1, i2 in tri:
            x0, y0 = verts[i0]
            x1, y1 = verts[i1]
            x2, y2 = verts[i2]
            r0, r1, r2 = float(top_base[i0]), float(top_base[i1]), float(top_base[i2])
            minx, maxx = min(x0, x1, x2), max(x0, x1, x2)
            miny, maxy = min(y0, y1, y2), max(y0, y1, y2)
            ix0 = max(0, int(math.floor((minx + half) / res)))
            ix1 = min(size - 1, int(math.ceil((maxx + half) / res)))
            iy0 = max(0, int(math.floor((miny + half) / res)))
            iy1 = min(size - 1, int(math.ceil((maxy + half) / res)))
            if ix1 < ix0 or iy1 < iy0:
                continue
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-12:
                continue
            xs = -half + np.arange(ix0, ix1 + 1) * res
            ys = -half + np.arange(iy0, iy1 + 1) * res
            X, Y = np.meshgrid(xs, ys)
            w0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / den
            w1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / den
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if not inside.any():
                continue
            vals = w0 * r0 + w1 * r1 + w2 * r2
            sub = top_grid[iy0:iy1 + 1, ix0:ix1 + 1]
            np.maximum(sub, np.where(inside, vals, -1e9), out=sub)
    xs = -half + np.arange(size) * res
    X, Y = np.meshgrid(xs, xs)
    terrain_grid = np.asarray(ground_y(X, Y), np.float64).astype(np.float32)
    covered = top_grid > -1e8
    grid = np.where(covered, np.maximum(top_grid - terrain_grid, 0.0), 0.0).astype(np.float32)
    for _ in range(dilate_cells):
        g = grid.copy()
        g[1:, :] = np.maximum(g[1:, :], grid[:-1, :])
        g[:-1, :] = np.maximum(g[:-1, :], grid[1:, :])
        g[:, 1:] = np.maximum(g[:, 1:], grid[:, :-1])
        g[:, :-1] = np.maximum(g[:, :-1], grid[:, 1:])
        grid = g

    def clearance_at(E, N):
        E = np.asarray(E, np.float64)
        N = np.asarray(N, np.float64)
        gx = np.clip((E + half) / res, 0.0, size - 1.0)
        gy = np.clip((N + half) / res, 0.0, size - 1.0)
        ix = np.minimum(np.floor(gx).astype(np.int64), size - 2)
        iy = np.minimum(np.floor(gy).astype(np.int64), size - 2)
        tx = gx - ix
        ty = gy - iy
        v = ((1 - ty) * (1 - tx) * grid[iy, ix] + (1 - ty) * tx * grid[iy, ix + 1]
             + ty * (1 - tx) * grid[iy + 1, ix] + ty * tx * grid[iy + 1, ix + 1]).astype(np.float64)
        # запас поверх полотна на случай билинейной погрешности между узлами сетки
        return v + 0.01 * np.clip(v / 0.005, 0.0, 1.0)

    return grid, clearance_at


def build_hd_layer(glb, key, group, frame, half, ground_y, base_lift, max_edge, extra_ground=None):
    """One HD group (already triangulated in flat WGS84 lon/lat) -> draped ENU mesh in the GLB.

    Every vertex is projected with the exact geodetic tangent frame (same as the terrain),
    clipped to the block square, subdivided so triangles follow the relief, and put
    ``base_lift + y_offset_m`` above the terrain surface at that point.
    """
    import numpy as np
    pos_ll = np.asarray(group["positions"], np.float64)
    tris_in = np.asarray(group["indices"], np.int64).reshape(-1, 3)
    if not len(tris_in):
        return None, None
    e_arr, n_arr, _ = frame.geodetic_to_enu(pos_ll[:, 1], pos_ll[:, 0], 0.0)
    e_arr = np.asarray(e_arr, np.float64)
    n_arr = np.asarray(n_arr, np.float64)
    lift = float(base_lift) + float(group.get("y_offset_m", 0.0))
    heights_rel = group.get("heights_m")
    profile = heights_rel is not None and len(heights_rel) == len(pos_ll)
    if profile:
        heights_rel = np.asarray(heights_rel, np.float64)
    rect = (-half, -half, half, half)
    tris_out = []
    tri_h_out = []
    for i0, i1, i2 in tris_in:
        pts = [(float(e_arr[i0]), float(n_arr[i0])),
               (float(e_arr[i1]), float(n_arr[i1])),
               (float(e_arr[i2]), float(n_arr[i2]))]
        hfun = None
        if profile:
            # heights_m are defined per source vertex; they are affine over each source triangle, so every
            # clipped/subdivided vertex gets the exact profile height from that plane.
            (x0, y0), (x1, y1), (x2, y2) = pts
            hv0, hv1, hv2 = float(heights_rel[i0]), float(heights_rel[i1]), float(heights_rel[i2])
            det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(det) > 1e-12:
                c1 = ((hv1 - hv0) * (y2 - y0) - (hv2 - hv0) * (y1 - y0)) / det
                c2 = ((x1 - x0) * (hv2 - hv0) - (x2 - x0) * (hv1 - hv0)) / det
                c0 = hv0 - c1 * x0 - c2 * y0
                hfun = lambda x, y, c0=c0, c1=c1, c2=c2: c0 + c1 * x + c2 * y
            else:
                hm = (hv0 + hv1 + hv2) / 3.0
                hfun = lambda x, y, hm=hm: hm
        es = (pts[0][0], pts[1][0], pts[2][0])
        ns = (pts[0][1], pts[1][1], pts[2][1])
        if max(es) < rect[0] or min(es) > rect[2] or max(ns) < rect[1] or min(ns) > rect[3]:
            continue
        poly = _clip_poly_rect(pts, *rect)
        if len(poly) < 3:
            continue
        for k in range(1, len(poly) - 1):
            a, b, c = poly[0], poly[k], poly[k + 1]
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(area) < 1e-7:
                continue
            if area < 0:
                b, c = c, b
            for ta, tb, tc in _subdivide_tri(a, b, c, max_edge):
                ta_area = 0.5 * ((tb[0] - ta[0]) * (tc[1] - ta[1]) - (tb[1] - ta[1]) * (tc[0] - ta[0]))
                if ta_area > 1e-4:
                    tris_out.append((ta, tb, tc))
                    if hfun is not None:
                        tri_h_out.append((float(hfun(*ta)), float(hfun(*tb)), float(hfun(*tc))))
    if not tris_out:
        return None, None
    vmap = {}
    verts_en = []
    verts_h = []
    vlist = []
    indices = []
    area_m2 = 0.0
    for ti, (a, b, c) in enumerate(tris_out):
        area_m2 += 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        th = tri_h_out[ti] if profile else None
        for j, p in enumerate((a, b, c)):
            k = (round(p[0], 4), round(p[1], 4))
            if profile:
                k = (k[0], k[1], round(th[j], 3))
            vi = vmap.get(k)
            if vi is None:
                vi = len(verts_en)
                vmap[k] = vi
                verts_en.append(p)
                if profile:
                    verts_h.append(th[j])
            vlist.append(vi)
    verts_en = np.asarray(verts_en, np.float64)
    tri_idx = np.asarray(vlist, np.int64).reshape(-1, 3)
    ground_rel = np.asarray(ground_y(verts_en[:, 0], verts_en[:, 1]), np.float64)   # glTF y of the terrain surface
    inherited_max = 0.0
    if extra_ground is not None:
        inh = np.asarray(extra_ground(verts_en[:, 0], verts_en[:, 1]), np.float64)
        inherited_max = float(inh.max()) if len(inh) else 0.0
        ground_rel = ground_rel + inh
    if profile:
        y_vert = ground_rel + lift + np.asarray(verts_h, np.float64)
    else:
        y_vert = ground_rel + lift

    def base_ground(e, n):
        g = np.asarray(ground_y(e, n), np.float64)
        if extra_ground is not None:
            g = g + np.asarray(extra_ground(e, n), np.float64)
        return g

    # Адаптивный запас над рельефом: между вершинами треугольник дороги плоский, а рельеф — кусочно-линейный
    # на сетке 2 м, поэтому на перегибе рельеф может выступить сквозь полотно. Сэмплируем рельеф внутри
    # каждого треугольника (барицентрическая сетка) и локально приподнимаем вершины, пока плоскость не
    # окажется всюду выше рельефа. Одна-две итерации: подъём вершин только увеличивает плоскость соседей.
    # Профильные группы (бордюр/тротуар, heights_m) не поднимаем: их высоты заданы профилем (низ бордюра
    # утоплен в грунт, плита приподнята на 15 см), и рельеф под ними выровнен развёрткой коридора.
    base_y = y_vert.copy()
    raised_tris_total = 0
    if not profile:
        clearance_safety = 0.008
        clearance_level = 10
        bary = []
        for bi in range(clearance_level + 1):
            for bj in range(clearance_level + 1 - bi):
                bary.append((bi / clearance_level, bj / clearance_level,
                             1.0 - (bi + bj) / clearance_level))
        bary = np.asarray(bary, np.float64)
        chunk = 20000
        for _pass in range(3):
            any_raised = False
            v_raise = np.zeros(len(y_vert), np.float64)
            for start in range(0, len(tri_idx), chunk):
                sl = tri_idx[start:start + chunk]
                if not len(sl):
                    continue
                tri_xy = verts_en[sl]                                  # (T, 3, 2)
                samples_xy = np.einsum("bk,tkc->tbc", bary, tri_xy)    # (T, B, 2)
                plane_y = np.einsum("bk,tk->tb", bary, y_vert[sl])     # (T, B)
                terrain_y = base_ground(samples_xy[:, :, 0], samples_xy[:, :, 1])
                poke = (terrain_y - plane_y).max(axis=1)
                need = np.where(poke > 1e-4, poke + clearance_safety, 0.0)
                if np.any(need > 0):
                    any_raised = True
                    if _pass == 0:
                        raised_tris_total += int((need > 0).sum())
                    for k in range(3):
                        np.maximum.at(v_raise, sl[:, k], need)
            if not any_raised:
                break
            y_vert = y_vert + v_raise
    extra_raise = y_vert - base_y
    pos_g = np.stack([verts_en[:, 0], y_vert, -verts_en[:, 1]], axis=1)
    nrm = compute_normals(pos_g, tri_idx)
    uv = np.zeros((len(verts_en), 2), np.float64)
    mat_name = "hd_" + str(group.get("material") or key)
    lk = material_look(str(group.get("material") or key))
    if lk is None:
        color, rough, metal = (0.35, 0.35, 0.35, 1.0), 0.85, 0.0
    else:
        color, rough, metal = lk
    glb.material(mat_name, {"color": color, "roughness": rough, "metallic": metal})
    glb.add_mesh(f"hd_{key}", mat_name, pos_g, nrm, uv, tri_idx.reshape(-1).astype(np.uint32))
    stats = {
        "key": key,
        "material": mat_name,
        "source_material": group.get("material"),
        "features": int(group.get("features", 0)),
        "triangles": int(len(tri_idx)),
        "vertices": int(len(verts_en)),
        "area_m2": round(float(area_m2), 1),
        "lift_above_terrain_m": round(lift, 4),
        "extra_clearance_max_m": round(float(extra_raise.max()), 4),
        "extra_clearance_mean_m": round(float(extra_raise.mean()), 4),
        "inherited_road_clearance_max_m": round(inherited_max, 4),
        "raised_triangles": int(raised_tris_total),
        "bounds_enu_m": [float(verts_en[:, 0].min()), float(verts_en[:, 1].min()),
                         float(verts_en[:, 0].max()), float(verts_en[:, 1].max())],
        "y_min_m": float(pos_g[:, 1].min()),
        "y_max_m": float(pos_g[:, 1].max()),
    }
    if profile:
        stats["height_profile"] = True
        stats["height_range_m"] = [round(float(heights_rel.min()), 4), round(float(heights_rel.max()), 4)]
    if group.get("grade_terrain") is False:
        stats["grade_terrain"] = False
    mesh_data = {"verts": verts_en, "tri": tri_idx, "raise": extra_raise, "top_base": ground_rel + extra_raise}
    return stats, mesh_data


class GlbBuilder:
    def __init__(self):
        self.buffer = bytearray()
        self.buffer_views = []
        self.accessors = []
        self.meshes = []
        self.nodes = []
        self.materials = []
        self.material_index = {}
        self.textures = []
        self.images = []
        self.samplers = []

    def material(self, name, look):
        if name in self.material_index:
            return self.material_index[name]
        pbr = {"metallicFactor": float(look.get("metallic", 0.0)),
               "roughnessFactor": float(look.get("roughness", 0.85))}
        if "texture" in look:
            pbr["baseColorTexture"] = {"index": int(look["texture"])}
            pbr["metallicFactor"] = 0.0
            pbr["roughnessFactor"] = 1.0
        else:
            pbr["baseColorFactor"] = [float(v) for v in look["color"]]
        m = {"name": name, "pbrMetallicRoughness": pbr}
        if look.get("double_sided"):
            m["doubleSided"] = True
        self.materials.append(m)
        self.material_index[name] = len(self.materials) - 1
        return self.material_index[name]

    def _view(self, data, target=None):
        while len(self.buffer) % 4:
            self.buffer.append(0)
        off = len(self.buffer)
        self.buffer.extend(data)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        self.buffer_views.append(bv)
        return len(self.buffer_views) - 1

    def _accessor(self, view, comp_type, count, atype, mn=None, mx=None):
        a = {"bufferView": view, "componentType": comp_type, "count": int(count), "type": atype}
        if mn is not None:
            a["min"] = [float(v) for v in mn]
            a["max"] = [float(v) for v in mx]
        self.accessors.append(a)
        return len(self.accessors) - 1

    def add_embedded_jpeg(self, jpeg_bytes):
        bv = self._view(jpeg_bytes)
        self.images.append({"bufferView": bv, "mimeType": "image/jpeg"})
        self.samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071})
        self.textures.append({"source": len(self.images) - 1, "sampler": len(self.samplers) - 1})
        return len(self.textures) - 1

    def add_mesh(self, name, material_name, pos, normals, uvs, idx):
        import numpy as np
        v_pos = self._view(pos.astype("<f4").tobytes(), 34962)
        a_pos = self._accessor(v_pos, 5126, len(pos), "VEC3",
                               pos.min(axis=0).tolist(), pos.max(axis=0).tolist())
        v_nrm = self._view(normals.astype("<f4").tobytes(), 34962)
        a_nrm = self._accessor(v_nrm, 5126, len(normals), "VEC3")
        v_uv = self._view(uvs.astype("<f4").tobytes(), 34962)
        a_uv = self._accessor(v_uv, 5126, len(uvs), "VEC2")
        v_idx = self._view(idx.astype("<u4").tobytes(), 34963)
        a_idx = self._accessor(v_idx, 5125, len(idx), "SCALAR")
        mi = self.material_index[material_name]
        self.meshes.append({"name": name, "primitives": [{
            "attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "TEXCOORD_0": a_uv},
            "indices": a_idx, "material": mi, "mode": 4}]})
        self.nodes.append({"name": name, "mesh": len(self.meshes) - 1})
        return len(self.meshes) - 1

    def write(self, path, generator="BeamNG.Earth export_land_glb.py"):
        while len(self.buffer) % 4:
            self.buffer.append(0)
        doc = {
            "asset": {"version": "2.0", "generator": generator},
            "scene": 0,
            "scenes": [{"name": "land_square", "nodes": list(range(len(self.nodes)))}],
            "nodes": self.nodes,
            "meshes": self.meshes,
            "materials": self.materials,
            "accessors": self.accessors,
            "bufferViews": self.buffer_views,
            "buffers": [{"byteLength": len(self.buffer)}],
        }
        if self.textures:
            doc["textures"] = self.textures
            doc["images"] = self.images
            doc["samplers"] = self.samplers
        js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        while len(js) % 4:
            js += b" "
        bin_chunk = bytes(self.buffer)
        total = 12 + 8 + len(js) + 8 + len(bin_chunk)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, total))
            f.write(struct.pack("<II", len(js), 0x4E4F534A))
            f.write(js)
            f.write(struct.pack("<II", len(bin_chunk), 0x004E4942))
            f.write(bin_chunk)


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()

    os.environ["BNGE_GROUND_SQUARE"] = "1"
    os.environ["BNGE_ROADS_IN_GROUND"] = "0"       # carriageways as GLB geometry (not painted only into the ground)
    os.environ["BNE_PUDDLES"] = "off"              # game-only wet-spot mesh
    os.environ["BNE_HD_ROADS"] = "0"
    os.environ["BNE_MAP_SERVER"] = args.map_server
    preflight_map_server(args.map_server)

    log_level = logging.WARNING if (args.verbose and not args.quiet) else logging.ERROR
    import numpy as np
    from PIL import Image
    import blockworker
    import cdae
    import dem as demmod
    import geodesy
    import grading
    import heightmap
    import imagery
    import roads as roadsmod

    lat, lon = float(args.lat), float(args.lon)
    out_path = os.path.abspath(args.out)
    out_dir = os.path.dirname(out_path)
    stem = os.path.splitext(os.path.basename(out_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = os.path.abspath(args.cache)
    os.makedirs(cache_dir, exist_ok=True)
    work_dir = os.path.join(cache_dir, "land-export", f"{lat:.6f}_{lon:.6f}")
    raw_dir = os.path.join(work_dir, "tiles")
    os.makedirs(raw_dir, exist_ok=True)

    def say(*a):
        if not args.quiet:
            print(f"[{time.time() - t_start:6.1f}s]", *a, flush=True)

    say("init blockworker (grading, road widths, surface%s)" % ("" if not args.no_surface else " off"))
    blockworker.init(cache_dir, offline=False, roads=True, grading=True, road_widths=True,
                     surface=not args.no_surface, warm_q=None, log_level=log_level, roads_in_ground=False)
    aid = 1
    frame = geodesy.EnuFrame(lat, lon)
    g, chunks = blockworker._s.anchor(aid, lat, lon)
    zoom = int(demmod.zoom_for(lat, 1.25, demmod.FINE_ZOOM))

    def elev(la, lo):
        z = blockworker._s.dem.sample(la, lo, zoom)
        z = blockworker.ground(frame, la, lo, z, g)
        return g.apply(la, lo, z, grading.ROAD_LIFT) if g is not None else z

    half = heightmap.SIZE * heightmap.SQUARE / 2.0          # 512 m
    side = 2.0 * half                                       # 1024 m

    # --- Yandex HD road network (vmap3 hd_road_surface + markings), WGS84 geometry -----------------------------
    hd_data = None
    hd_json_path = None
    if args.roads == "hd":
        hd_json_path = os.path.abspath(args.hd_json) if args.hd_json else None
        if hd_json_path is None:
            if not args.hd_tiles:
                raise SystemExit("--roads hd needs --hd-tiles <vmap3 tiles dir> (or a prebuilt --hd-json); "
                                 "use --roads osm for the legacy OSM road meshes")
            script = args.hd_script
            if not script:
                guess = os.path.normpath(os.path.join(HERE, "..", "..", "beamng", "node", "hd", "export-glb.mjs"))
                script = guess if os.path.exists(guess) else None
            if not script or not os.path.exists(script):
                raise SystemExit("HD exporter node/hd/export-glb.mjs not found; pass --hd-script <path> or --hd-json")
            hd_json_path = os.path.join(work_dir, "hd-road.wgs84.json")
            cmd = [args.hd_node, script, "--dir", os.path.abspath(args.hd_tiles), "--z", str(args.hd_z),
                   "--at", f"{lon},{lat}", "--size", f"{side:.3f}", "--wgs84", hd_json_path]
            if args.no_hd_roadside:
                cmd.append("--no-roadside")
            say("HD road export: " + " ".join(cmd))
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL if args.quiet else None)
        with open(hd_json_path, encoding="utf-8") as f:
            hd_data = json.load(f)
        say("HD road geometry: %d groups, %d triangles, %d features (%s)"
            % (len(hd_data.get("groups") or {}),
               sum(int(g.get("triangles", 0)) for g in (hd_data.get("groups") or {}).values()),
               sum(int(g.get("features", 0)) for g in (hd_data.get("groups") or {}).values()),
               os.path.basename(hd_json_path)))

    say("terrain heightmap %dx%d (quantum search)" % (heightmap.SIZE, heightmap.SIZE))
    keep = {}
    t0 = time.time()
    u = heightmap.grid_u(frame, elev, 0.0, 0.0, heightmap.SIZE, keep)
    grade_stats = None
    if args.roads == "hd" and hd_data is not None and not args.no_hd_grade:
        t_grade = time.time()
        u, grade_stats = grade_hd_corridor(u, hd_data, frame, half,
                                           radius_m=float(args.hd_grade_radius),
                                           blend_m=float(args.hd_grade_blend))
        say("HD corridor grading: mask %.0f m2, disk R=%.0f m, blend %.0f m, max change %.2f m, "
            "changed >5cm %.0f m2 (%.1fs)"
            % (grade_stats.get("mask_area_m2", 0), grade_stats.get("disk_radius_m", 0),
               grade_stats.get("blend_width_m", 0), grade_stats.get("max_change_m", 0),
               grade_stats.get("changed_area_over_5cm_m2", 0), time.time() - t_grade))
    q = heightmap.block_q(float(u.max() - u.min()))
    hm_png = os.path.join(work_dir, "heightmap.png")
    q_used, z_base, max_height, qgrid = heightmap.write_png(hm_png, u, q)
    hh = heightmap.heights(qgrid, z_base, max_height)          # [gy, gx], gy=0 south, gx=0 west
    say("terrain ready in %.1fs: relief %.2f m, q=1/%.0f m, zBase=%.2f, maxHeight=%.1f"
        % (time.time() - t0, float(u.max() - u.min()), 1.0 / q_used, z_base, max_height))

    # --- OSM road tiles covering the block (legacy --roads osm; HD uses vmap3 geometry instead) ----------------
    tiles = []
    if args.roads == "osm":
        t0 = time.time()
        tx0 = int(math.floor(-half / roadsmod.TILE))
        tx1 = int(math.ceil(half / roadsmod.TILE))
        ty0 = tx0
        ty1 = tx1
        vfs_dir = "/temp/bne-land-export"
        total_tiles = (tx1 - tx0) * (ty1 - ty0)
        n_tile = 0
        for tx in range(tx0, tx1):
            for ty in range(ty0, ty1):
                n_tile += 1
                res = blockworker.roads_tile(aid, lat, lon, zoom, tx, ty, raw_dir, vfs_dir,
                                             True, blockworker_DETAIL_LIFT(), False, False, True, q_used, False,
                                             wear=0)
                tiles.append(((tx, ty), res))
                say("road tile %d/%d (%d,%d) -> %d chunks" % (n_tile, total_tiles, tx, ty, int(res[1])))
        say("road tiles ready in %.1fs" % (time.time() - t0))

    # --- satellite ground photo --------------------------------------------------------------------------------
    t0 = time.time()
    chain = tuple(s.strip() for s in args.imagery.split(",") if s.strip())
    im = imagery.Imagery(os.path.join(cache_dir, "imagery-export"), chain=chain)
    pending = set()
    rgb, used = im.render(frame, -half, -half, side, int(args.texture_px), pending)
    rgb = np.asarray(rgb, np.uint8)
    im_attribution = im.attribution()
    jpeg_buf = io.BytesIO()
    Image.fromarray(rgb).save(jpeg_buf, format="JPEG", quality=88, subsampling=0)
    jpeg_bytes = jpeg_buf.getvalue()
    if args.keep_sat:
        with open(os.path.join(out_dir, stem + "_satellite.jpg"), "wb") as f:
            f.write(jpeg_bytes)
    say("ground photo %dx%d from %s in %.1fs (%d bytes jpeg)"
        % (rgb.shape[1], rgb.shape[0], {k: int(v) for k, v in used.items()}, time.time() - t0, len(jpeg_bytes)))

    # --- assemble GLB ------------------------------------------------------------------------------------------
    glb = GlbBuilder()
    tex_index = glb.add_embedded_jpeg(jpeg_bytes)
    glb.material("terrain_satellite", {"name": "terrain_satellite", "texture": tex_index})
    mat_stats = {}

    def material_lookup(name):
        if name not in mat_stats:
            lk = material_look(name)
            if lk is None:
                mat_stats[name] = None
                return None
            color, rough, metal = lk
            mat_name = "road_" + name
            glb.material(mat_name, {"color": color, "roughness": rough, "metallic": metal})
            mat_stats[name] = {"name": mat_name, "triangles": 0, "vertices": 0}
        return mat_stats.get(name)

    # terrain grid (uniform over [-half, half], bilinear from the quantised pipeline heightmap, clamped on the far edge)
    step = float(args.terrain_step)
    if step <= 0 or step > heightmap.SQUARE * 16:
        raise SystemExit("--terrain-step out of range")
    n = int(round(side / step)) + 1
    xs = np.linspace(-half, half, n)
    ys = np.linspace(-half, half, n)
    fx = np.clip(xs + half, 0.0, heightmap.SIZE - 1.0)
    fy = np.clip(ys + half, 0.0, heightmap.SIZE - 1.0)
    ix0 = np.floor(fx).astype(np.int64)
    iy0 = np.floor(fy).astype(np.int64)
    ix1 = np.minimum(ix0 + 1, heightmap.SIZE - 1)
    iy1 = np.minimum(iy0 + 1, heightmap.SIZE - 1)
    tx_ = (fx - ix0)[None, :]
    ty_ = (fy - iy0)[:, None]
    hgrid = ((1 - ty_) * (1 - tx_) * hh[np.ix_(iy0, ix0)] + (1 - ty_) * tx_ * hh[np.ix_(iy0, ix1)]
             + ty_ * (1 - tx_) * hh[np.ix_(iy1, ix0)] + ty_ * tx_ * hh[np.ix_(iy1, ix1)])
    z0 = float(hh[heightmap.SIZE // 2, heightmap.SIZE // 2])   # vertical datum: quantised ground at block centre
    grid_step = side / (n - 1)                                 # actual spacing of xs/ys (uniform)

    def ground_y(E, N):
        """Terrain mesh height (glTF y = U - z0) at ENU points, exactly on the drawn triangles."""
        E = np.asarray(E, np.float64)
        N = np.asarray(N, np.float64)
        gx = np.clip((E + half) / grid_step, 0.0, n - 1.0)
        gy = np.clip((N + half) / grid_step, 0.0, n - 1.0)
        ix = np.minimum(np.floor(gx).astype(np.int64), n - 2)
        iy = np.minimum(np.floor(gy).astype(np.int64), n - 2)
        tx = gx - ix
        ty = gy - iy
        h00 = hgrid[iy, ix]
        h10 = hgrid[iy, ix + 1]
        h01 = hgrid[iy + 1, ix]
        h11 = hgrid[iy + 1, ix + 1]
        # terrain triangles are (v00, v10, v01) and (v10, v11, v01): interpolate on their planes, not bilinear
        h1 = h00 + tx * (h10 - h00) + ty * (h01 - h00)
        h2 = h11 + (1.0 - tx) * (h01 - h11) + (1.0 - ty) * (h10 - h11)
        return np.where(tx + ty <= 1.0, h1, h2) - z0

    XX, YY = np.meshgrid(xs, ys)                              # [j, i], j south->north
    pos = np.stack([XX, hgrid - z0, -YY], axis=-1).reshape(-1, 3).astype(np.float32)
    uv = np.stack([(XX + half) / side, (half - YY) / side], axis=-1).reshape(-1, 2).astype(np.float32)
    dy, dx = np.gradient(hgrid, ys, xs)
    nrm = np.stack([-dx, np.ones_like(hgrid), dy], axis=-1).reshape(-1, 3)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = nrm.astype(np.float32)
    jj, ii = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    v00 = (jj * n + ii).ravel()
    v10 = (jj * n + ii + 1).ravel()
    v01 = ((jj + 1) * n + ii).ravel()
    v11 = ((jj + 1) * n + ii + 1).ravel()
    tris_t = np.stack([np.stack([v00, v10, v01], axis=1), np.stack([v10, v11, v01], axis=1)], axis=1).reshape(-1, 3)
    # terrain mesh is added directly (material terrain_satellite already registered above)
    glb.add_mesh("terrain", "terrain_satellite", pos, nrm, uv, tris_t.astype(np.uint32).reshape(-1))
    terrain_tris = int(len(tris_t))
    say("terrain mesh: %d samples (%g m step), %d triangles, relief y %.2f..%.2f m (datum %.2f m ENU)"
        % (n * n, step, terrain_tris, float(hgrid.min() - z0), float(hgrid.max() - z0), z0))

    # --- road geometry ------------------------------------------------------------------------------------------
    tile_records = []
    hd_stats = []
    total_road_tris = 0
    if args.roads == "hd":
        # Yandex vmap3 HD surface + markings, exact ENU projection, clipped to the square, subdivided and
        # draped onto the same terrain triangles (base lift + per-group offset: markings above asphalt).
        hd_groups = hd_data.get("groups") or {}
        hd_step = float(args.hd_step)
        if not (hd_step > 0):
            raise SystemExit("--hd-step must be > 0")
        road_surface_keys = ("road_surface", "road_median", "road_tram")
        surface_keys = sorted(k for k in hd_groups if k in road_surface_keys)
        marking_keys = sorted(k for k in hd_groups if k.startswith("markings_"))
        roadside_keys = sorted(k for k in hd_groups if k not in surface_keys and k not in marking_keys)
        surface_meshes = []
        for key in surface_keys:
            st, md = build_hd_layer(glb, key, hd_groups[key], frame, half, ground_y, HD_BASE_LIFT, hd_step, None)
            if st is not None:
                hd_stats.append(st)
                total_road_tris += st["triangles"]
                surface_meshes.append(md)
        clearance_at = None
        if marking_keys and surface_meshes:
            # Запас разметки считается только по дорожному полотну (асфальт/медиана/трамвай), без бордюров,
            # тротуаров, пешеходных поверхностей и газонов.
            _, clearance_at = build_clearance_grid(surface_meshes, ground_y, half)
        for key in marking_keys:
            st, md = build_hd_layer(glb, key, hd_groups[key], frame, half, ground_y, HD_BASE_LIFT, hd_step,
                                    clearance_at)
            if st is not None:
                hd_stats.append(st)
                total_road_tris += st["triangles"]
        # Придорожные слои: бордюр/тротуар (профиль heights_m, высоты не поднимаются адаптивно),
        # пешеходные поверхности (+0.15 м), газоны (grade_terrain=false, драпируются на рельеф) и
        # газонные разделители (road_lawn, материал hd_lawn).
        # Профильные группы лежат на выровненной полке коридора: им достаточно шага 4 м (мельче — только
        # лишние треугольники вдоль длинных прямых кромок); остальные слои — обычный --hd-step.
        profile_step = max(hd_step, 4.0)
        for key in roadside_keys:
            grp = hd_groups[key]
            step_key = profile_step if grp.get("heights_m") is not None else hd_step
            st, md = build_hd_layer(glb, key, grp, frame, half, ground_y, HD_BASE_LIFT, step_key, None)
            if st is not None:
                hd_stats.append(st)
                total_road_tris += st["triangles"]
        hd_stats.sort(key=lambda s: s["key"])
        say("HD road layers: %d triangles, %s"
            % (total_road_tris, ", ".join(f"{s['key']}={s['triangles']}({s['area_m2']:.0f}m2)" for s in hd_stats)))
        for s in hd_stats:
            if s.get("extra_clearance_max_m", 0) > 0 or s.get("inherited_road_clearance_max_m", 0) > 0:
                say("  clearance %s: +%.3f m max (mean %.4f), inherited %.3f m, raised tris %d"
                    % (s["key"], s.get("extra_clearance_max_m", 0), s.get("extra_clearance_mean_m", 0),
                       s.get("inherited_road_clearance_max_m", 0), s.get("raised_triangles", 0)))
    elif args.roads == "osm":
        # road / walk / deck / rail shapes of every tile, decoded from the pipeline's .cdae files
        for (tx, ty), res in tiles:
            meta_name = f"roads_{aid}_{tx}_{ty}.json"
            meta_path = os.path.join(raw_dir, meta_name)
            if not os.path.exists(meta_path):
                continue
            with open(meta_path, encoding="utf-8") as f:
                data = json.load(f)
            tile_records.append({"tile": [tx, ty], "bbox_enu_m": list(roadsmod.tile_bbox(tx, ty)),
                                 "parts": sorted(k for k, v in data.items() if isinstance(v, dict) and "shape" in v)})
            for key in ("road", "walk", "deck", "tunnel", "rail", "rail2", "rail3"):
                entry = data.get(key)
                if not isinstance(entry, dict) or not entry.get("shape"):
                    continue
                shape_path = os.path.join(raw_dir, os.path.basename(entry["shape"]))
                if not os.path.exists(shape_path):
                    continue
                shape = cdae.read(shape_path)
                geo = cdae.drawn_triangles([m for m in shape["meshes"] if m["type"] == 0])
                if geo is None:
                    continue
                P, UV, T, M = geo
                P = np.asarray(P, np.float64).copy()
                origin = entry.get("pos", [0.0, 0.0, 0.0])
                P[:, 0] += float(origin[0])
                P[:, 1] += float(origin[1])
                names = [m["name"] for m in shape["materials"]]
                for k, mname in enumerate(names):
                    lk = material_lookup(mname)
                    if lk is None:
                        continue
                    sel = M == k
                    if not sel.any():
                        continue
                    tri = T[sel]
                    used_v, inv = np.unique(tri.reshape(-1), return_inverse=True)
                    Pw = P[used_v]
                    UVw = np.asarray(UV, np.float64)[used_v]
                    tri_w = inv.reshape(-1, 3)
                    # ENU (E, N, U) -> glTF (x=E, y=U-z0, z=-N); proper rotation keeps CCW winding
                    pos_g = np.stack([Pw[:, 0], Pw[:, 2] - z0, -Pw[:, 1]], axis=1)
                    nrm_g = compute_normals(pos_g, tri_w)
                    glb.add_mesh(f"{key}__{tx}_{ty}__{mname}", mat_stats[mname]["name"], pos_g, nrm_g, UVw,
                                 tri_w.reshape(-1))
                    mat_stats[mname]["triangles"] += int(len(tri_w))
                    mat_stats[mname]["vertices"] += int(len(used_v))
                    total_road_tris += int(len(tri_w))
        say("road layers: %d triangles, materials: %s"
            % (total_road_tris, ", ".join(f"{k}={v['triangles']}" for k, v in mat_stats.items() if v)))

    # copy heightmap PNG beside the GLB
    hm_out = os.path.join(out_dir, stem + "_heightmap.png")
    shutil.copyfile(hm_png, hm_out)

    glb.write(out_path)

    # --- sidecar georeference ----------------------------------------------------------------------------------
    latc, lonc, _ = frame.enu_to_geodetic(np.array([-half, half, -half, half]),
                                          np.array([-half, -half, half, half]), 0.0)
    latc, lonc = np.asarray(latc, float), np.asarray(lonc, float)
    la_e, lo_e, _ = frame.enu_to_geodetic(np.array([100.0, 0.0]), np.array([0.0, 100.0]), 0.0)
    kx = 100.0 / float(np.asarray(lo_e)[0] - lon)
    ky = 100.0 / float(np.asarray(la_e)[1] - lat)
    elev_origin = float(elev(np.array([lat]), np.array([lon]))[0])
    if args.roads == "hd":
        roads_block = {
            "mode": "hd",
            "source": hd_data.get("source", "yandex-vmap3 hd_road_surface + hd_road_marking_l/a"),
            "attribution": hd_data.get("attribution"),
            "geometry_json": os.path.basename(hd_json_path) if hd_json_path else None,
            "zoom": hd_data.get("zoom"),
            "tiles_read": hd_data.get("tiles_read"),
            "features": hd_data.get("features"),
            "roadside": hd_data.get("roadside"),
            "surface_types_seen": hd_data.get("surface_types_seen"),
            "marking_colors": hd_data.get("marking_colors"),
            "marking_widths_cm": hd_data.get("marking_widths_cm"),
            "skipped": hd_data.get("skipped"),
            "draped_onto_terrain": True,
            "terrain_grading": grade_stats,
            "subdivision_max_edge_m": float(args.hd_step),
            "base_lift_above_terrain_m": float(HD_BASE_LIFT),
            "adaptive_clearance_safety_m": 0.008,
            "marking_clearance_margin_m": 0.025,
            "source_pipeline": "vmap3 WGS84 lon/lat -> geodesy.EnuFrame(lat, lon) -> clipped to the square -> "
                               "subdivided -> y = terrain mesh height + lift (same triangles as the relief)",
            "layers": hd_stats,
            "total_triangles": int(total_road_tris),
        }
        layer_list = ["terrain"] + ["hd_" + s["key"] for s in hd_stats]
        notes = [
            "Terrain relief is the BeamNG.Earth pipeline's graded ground (blockworker elev: DEM + grading.ROAD_LIFT), "
            "then graded to the whole HD corridor (road surfaces, median, tram, curb/sidewalk shelf and pedestrian "
            "surfaces; lawns excluded) with a disk-averaged cross-section and blended cut/fill shoulder, so both "
            "carriageways of a divided road share one smooth height and the sidewalk shelf sits flat.",
            "Road surface and markings are Yandex vmap3 HD geometry (hd_road_surface / hd_road_marking_l / "
            "hd_road_marking_a), projected with geodesy.EnuFrame and draped onto the terrain triangles with "
            "adaptive local clearance so the relief never pokes through the road surface.",
            "Roadside geometry is generated from Yandex vmap3 (hd_road_surface_border free road edges swept with the "
            "BeamNG.Earth sidewalk profile, hd_road_surface type=pedestrian, vegetation-lawn land cover; "
            "hd_road_vegetation lawn recolours vegetated dividers/islands) by node/hd/export-glb.mjs; curb/sidewalk "
            "carry per-vertex profile heights (heights_m).",
            "No OSM road meshes, buildings or props are exported; only lawn land cover from the listed vmap3 layers "
            "is included. Map buildings are only used internally for street widths/grading.",
            "glTF y=0 is the quantised terrain at the block centre; add vertical_datum_enu_m for ENU U / WGS84 height.",
        ]
    elif args.roads == "osm":
        roads_block = {
            "mode": "osm",
            "tiles": tile_records,
            "roof_style": "pipeline roadmesh (asphalt, markings, sidewalks, shoulders); road wear and puddles off",
            "materials": {k: v for k, v in mat_stats.items() if v},
            "total_triangles": int(total_road_tris),
        }
        layer_list = ["terrain", "road_surface", "road_markings", "sidewalks", "shoulders", "decks", "rail"]
        notes = [
            "Terrain relief and road heights are the BeamNG.Earth pipeline's graded ground (blockworker elev: DEM + grading.ROAD_LIFT).",
            "No buildings, props or vegetation are exported. Map buildings are only used internally for street widths.",
            "glTF y=0 is the quantised terrain at the block centre; add vertical_datum_enu_m for ENU U / WGS84 height.",
        ]
    else:
        roads_block = {"mode": "none", "total_triangles": 0}
        layer_list = ["terrain"]
        notes = ["Terrain only; no road meshes are exported."]
    gen_parts = ["blockworker", "heightmap"]
    if args.roads == "hd":
        gen_parts += ["hd_road(vmap3)", "imagery"]
    elif args.roads == "osm":
        gen_parts += ["roads_tile", "roadmesh", "imagery"]
    else:
        gen_parts += ["imagery"]
    sidecar = {
        "format": "bne-land-glb/1.0",
        "glb": os.path.basename(out_path),
        "generator": "BeamNG.Earth tools/export_land_glb.py (" + " + ".join(gen_parts) + ")",
        "origin": {"lat": lat, "lon": lon, "enu_frame": "geodesy.EnuFrame(lat, lon) tangent plane"},
        "square": {
            "side_m": side,
            "center_enu_m": [0.0, 0.0],
            "bbox_enu_m": [-half, -half, half, half],
            "terrain_mesh_step_m": step,
            "terrain_mesh_samples": n,
            "terrain_triangles": terrain_tris,
        },
        "bbox": {
            "lonMin": float(lonc.min()), "latMin": float(latc.min()),
            "lonMax": float(lonc.max()), "latMax": float(latc.max()),
        },
        "local_projection": {
            "type": "local ENU tangent frame (WGS84) around origin",
            "meters_per_degree_lon": kx,
            "meters_per_degree_lat": ky,
            "wgs84_to_local": "E=(lon-origin.lon)*meters_per_degree_lon; N=(lat-origin.lat)*meters_per_degree_lat",
            "gltf_from_local": "x=E; y=U - vertical_datum_enu_m; z=-N",
            "gltf_axes": {"x": "east", "y": "up", "z": "south (-north)"},
            "vertical_datum_enu_m": z0,
            "origin_dem_elevation_m": elev_origin,
            "enu_u_to_geodetic_height_m": "h ~= U + (E^2+N^2)/(2*R), R=6371000 (approximate)",
        },
        "heightmap": {
            "png": os.path.basename(hm_out),
            "size": int(heightmap.SIZE),
            "square_m": float(heightmap.SQUARE),
            "cx": 0.0, "cy": 0.0,
            "zBase": float(z_base), "maxHeight": float(max_height), "q": float(q_used),
            "minU": float(u.min()), "maxU": float(u.max()),
            "relief_m": float(u.max() - u.min()),
            "row_order": "row 0 = north (pipeline PNG); model datum z0 = height at block centre",
        },
        "terrain": {
            "material": "terrain_satellite",
            "texture_px": [int(rgb.shape[1]), int(rgb.shape[0])],
            "texture_source": {k: int(v) for k, v in used.items()},
            "imagery_attribution": im_attribution,
            "min_y_m": float(hgrid.min() - z0),
            "max_y_m": float(hgrid.max() - z0),
        },
        "roads": roads_block,
        "layers": layer_list,
        "buildings": False,
        "notes": notes,
    }
    json_path = os.path.join(out_dir, stem + ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, ensure_ascii=False, indent=2)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    say("wrote %s (%.2f MB), %s, %s" % (out_path, size_mb, json_path, hm_out))
    return 0


def blockworker_DETAIL_LIFT():
    """DETAIL_ROAD_LIFT without importing earthd (0.025 m above the drawn graded block)."""
    return 0.025


if __name__ == "__main__":
    raise SystemExit(main())
