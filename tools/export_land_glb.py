"""Standalone terrain + road square (GLB) from the BeamNG.Earth pipeline.

Builds one 1024 m terrain block centred on ``--lat/--lon`` exactly as the game does
(graded DEM heightmap, road grading, road-mesh tiles with markings, walkways and
satellite ground photo) and writes a self-contained glTF 2.0 binary (.glb), its
sidecar georeference JSON and the pipeline's 16-bit heightmap PNG.

    python tools/export_land_glb.py --lat 56.860935 --lon 53.177611 ^
        --out out/izhevsk/terrain-road.glb --map-server http://127.0.0.1:8787

The map-data server (fork Yandex/OSM stream, BNE_MAP_SERVER) supplies roads,
walkways, buildings (for street widths only; no buildings are exported) and
land use.  Imagery is rendered by server/imagery.py (default source: yandex).
Nothing is built on the side: this is the same blockworker / heightmap /
roads.build_tile / roadmesh code path the game server uses.

Outputs:
  <out>.glb            terrain mesh + textured ground + road/walk/deck/rail meshes
  <out>.json           origin, bbox, local ENU <-> glTF formula, heightmap params, stats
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
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.normpath(os.path.join(HERE, "..", "server"))
if SERVER not in sys.path:
    sys.path.insert(0, SERVER)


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
    if "asphalt" in n:
        return (0.0437, 0.0482, 0.0545, 1.0), 0.92, 0.0
    if "cobble" in n or "cobblestone" in n or "sett" in n or "brick" in n:
        return (0.24, 0.22, 0.19, 1.0), 0.90, 0.0
    if "sidewalk" in n:
        return (0.42, 0.41, 0.38, 1.0), 0.88, 0.0
    if "curb" in n or "kerb" in n:
        return (0.36, 0.36, 0.34, 1.0), 0.88, 0.0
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
    say("terrain heightmap %dx%d (quantum search)" % (heightmap.SIZE, heightmap.SIZE))
    keep = {}
    t0 = time.time()
    u = heightmap.grid_u(frame, elev, 0.0, 0.0, heightmap.SIZE, keep)
    q = heightmap.block_q(float(u.max() - u.min()))
    hm_png = os.path.join(work_dir, "heightmap.png")
    q_used, z_base, max_height, qgrid = heightmap.write_png(hm_png, u, q)
    hh = heightmap.heights(qgrid, z_base, max_height)          # [gy, gx], gy=0 south, gx=0 west
    say("terrain ready in %.1fs: relief %.2f m, q=1/%.0f m, zBase=%.2f, maxHeight=%.1f"
        % (time.time() - t0, float(u.max() - u.min()), 1.0 / q_used, z_base, max_height))

    # --- road tiles covering the block -------------------------------------------------------------------------
    t0 = time.time()
    tiles = []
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

    # road / walk / deck / rail shapes of every tile, decoded from the pipeline's .cdae files
    tile_records = []
    total_road_tris = 0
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
                glb.add_mesh(f"{key}__{tx}_{ty}__{mname}", mat_stats[mname]["name"], pos_g, nrm_g, UVw, tri_w.reshape(-1))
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
    sidecar = {
        "format": "bne-land-glb/1.0",
        "glb": os.path.basename(out_path),
        "generator": "BeamNG.Earth tools/export_land_glb.py (blockworker + heightmap + roads_tile + roadmesh + imagery)",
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
        "roads": {
            "tiles": tile_records,
            "roof_style": "pipeline roadmesh (asphalt, markings, sidewalks, shoulders); road wear and puddles off",
            "materials": {k: v for k, v in mat_stats.items() if v},
            "total_triangles": int(total_road_tris),
        },
        "layers": ["terrain", "road_surface", "road_markings", "sidewalks", "shoulders", "decks", "rail"],
        "buildings": False,
        "notes": [
            "Terrain relief and road heights are the BeamNG.Earth pipeline's graded ground (blockworker elev: DEM + grading.ROAD_LIFT).",
            "No buildings, props or vegetation are exported. Map buildings are only used internally for street widths.",
            "glTF y=0 is the quantised terrain at the block centre; add vertical_datum_enu_m for ENU U / WGS84 height.",
        ],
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
