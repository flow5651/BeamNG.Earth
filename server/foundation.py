"""The plinth a placed model stands on: the model is set on top of the highest ground under its footprint,
the plinth carried straight down to the lowest ground under (and just around) it - so a slope leaves no void
under a hanging house.

A user's report (2026-11-27, Sarapul): a 3dmr/passport house was bedded on the ground under its centre
(threedmr.write_model, ground_z - 0.2), so on a slope it hung over the lower side with nothing under it.

    outline = foundation.outline(centred_pos)                  # (k, 2) convex hull of the lower tier
    z_floor, z_low_in = foundation.ground_range(ground_at_xy, outline, z)
    _, z_low_out = foundation.ground_range(ground_at_xy, foundation.dilate(outline, foundation.PROBE_MARGIN_M), z)
    res = foundation.write(out_dir, "8", outline, z_floor - 0.2 + foundation.TOP_OVERLAP_M,
                           min(z_low_in, z_low_out) - foundation.BOTTOM_MARGIN_M)
    threedmr.update_materials(user_dir, res["material"], None, factor=list(foundation.COLOR_RGB))

The caller then beds the model at z_floor (so its floor sits on the highest ground). ground_at_xy(x, y) is
the ground in the model's own local frame (its bbox centre on the origin, the way threedmr.write_model
centres it). The skirt is a plain colour (no texture: a concrete plinth), its own .cdae beside the model's,
so the model itself is left exactly as the upload made it.
"""
import os

import numpy as np

import cdae

COLOR_RGB = (0.47, 0.46, 0.43)   # a weathered concrete plinth
TIER_M = 2.0                     # the ground floor band above the model's own z.min() ...
TIER_SHARE = 0.10                # ... capped at this share of the model's height (a small model's whole mesh)
MIN_DROP_M = 0.02                # a smaller floor-to-lowest-ground drop needs no plinth (a flat site's
                                 # 0.2 m bedding leaves the ground everywhere above the floor: no void)
TOP_OVERLAP_M = 0.02             # the skirt reaches this far above the model's bedded floor: a hairline of
                                 # overlap (no seam), well below the ground it is bedded into (no kerb)
BOTTOM_MARGIN_M = 0.15           # ... and this far below the lowest ground (buried, no hairline gap)
PROBE_MARGIN_M = 1.5             # the ground is probed this far outside the footprint too: a site's levelling
                                 # ramps from its plane back to the natural terrain just beyond the walls,
                                 # and the skirt (at the walls) has to reach that ramp
MAX_RING = 32                    # ground samples per footprint ring (a huge outline kept cheap)


def hull(xy):
    """Convex hull of xy ((n, 2)), counter-clockwise, without repeated/collinear points ((k, 2)). The
    monotone chain busstations.hull uses, with the orientation made explicit (the skirt's outward normals
    depend on it)."""
    pts = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in np.asarray(xy, np.float64).reshape(-1, 2)})
    if len(pts) < 3:
        return np.asarray(pts, np.float64).reshape(-1, 2)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    h = np.asarray(lo[:-1] + up[:-1], np.float64).reshape(-1, 2)
    area = 0.5 * float(np.sum(h[:, 0] * np.roll(h[:, 1], -1) - np.roll(h[:, 0], -1) * h[:, 1]))
    return h if area > 0 else h[::-1]


def outline(pos, tier_m=TIER_M, share=TIER_SHARE):
    """The model's ground-floor footprint: the convex hull of its lower tier's XY. pos ((n, 3)) is already
    centred the way threedmr.write_model centres it (its bbox centre on the origin), so the result is in the
    same local frame. (k, 2); k < 3 when the mesh has no usable footprint."""
    P = np.asarray(pos, np.float64).reshape(-1, 3)
    if not len(P):
        return np.empty((0, 2))
    zmin = float(P[:, 2].min())
    band = min(float(tier_m), float(share) * float(P[:, 2].max() - zmin))
    lower = P[P[:, 2] <= zmin + max(band, 0.05), :2]
    return hull(lower if len(lower) >= 3 else P[:, :2])


def dilate(outline_xy, margin):
    """The outline pushed outward by margin (each vertex along its own direction from the footprint's
    centroid): what ground_range probes, so the skirt reaches the collar a site's levelling blends into just
    outside the walls - while the skirt itself stays at the walls. (k, 2), unchanged for margin <= 0 or a
    non-ring."""
    pts = np.asarray(outline_xy, np.float64).reshape(-1, 2)
    if len(pts) < 3 or margin <= 0:
        return pts
    d = pts - pts.mean(axis=0)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    n[n == 0.0] = 1.0
    return pts + d / n * float(margin)


def ground_range(ground_at_xy, outline_xy, z_centre):
    """(the highest ground under the footprint, the lowest): ground_at_xy(x, y) -> z samples the outline's
    ring (the convex footprint's extremes are on it), and the ground under the model's centre z_centre is
    counted too. Both the same plain float when the outline is not a ring."""
    pts = np.asarray(outline_xy, np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return float(z_centre), float(z_centre)
    step = max(1, int(np.ceil(len(pts) / MAX_RING)))
    zs = [float(ground_at_xy(float(x), float(y))) for x, y in pts[::step]]
    zs.append(float(z_centre))
    return max(zs), min(zs)


def skirt(outline_xy, z_top, z_bottom):
    """(positions (v, 3), tris (t, 3), normals (v, 3)) of the outline's vertical walls from z_top down to
    z_bottom, outward-facing - or (None, None, None) for an outline that is not a ring or an empty drop."""
    pts = np.asarray(outline_xy, np.float64).reshape(-1, 2)
    if len(pts) < 3 or z_top <= z_bottom:
        return None, None, None
    P, T, N = [], [], []
    for i in range(len(pts)):
        x0, y0 = float(pts[i][0]), float(pts[i][1])
        x1, y1 = float(pts[(i + 1) % len(pts)][0]), float(pts[(i + 1) % len(pts)][1])
        dx, dy = x1 - x0, y1 - y0
        ln = float(np.hypot(dx, dy))
        if ln < 1e-6:
            continue
        nx, ny = dy / ln, -dx / ln     # the right-hand side of a CCW edge: outward
        b = len(P)
        P += [[x0, y0, z_top], [x1, y1, z_top], [x1, y1, z_bottom], [x0, y0, z_bottom]]
        N += [[nx, ny, 0.0]] * 4
        T += [[b, b + 2, b + 1], [b, b + 3, b + 2]]
    if not T:
        return None, None, None
    return np.asarray(P, np.float64), np.asarray(T, np.int64), np.asarray(N, np.float64)


def write(out_dir, name_id, outline_xy, z_top, z_bottom, material=None):
    """Write threedmr_<name_id>_foundation.cdae (a plain-colour plinth) into out_dir. Returns
    {"shape", "material"}, or None when the outline leaves no skirt to write."""
    P, T, N = skirt(outline_xy, z_top, z_bottom)
    if P is None:
        return None
    material = material or f"threedmr_{name_id}_foundation"
    shape = f"threedmr_{name_id}_foundation.cdae"
    cdae.write(os.path.join(out_dir, shape), P, T, normals=N, material=material,
               object_name=material, close=False)
    return {"shape": shape, "material": material}