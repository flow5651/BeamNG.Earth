// The drawn block's mapped paved areas as vector meshes: the 2GIS pavers and asphalt rings the server
// exports beside the heightmap (server/earthd.py `_area_rings`, announced as terrain_msg "areas"), in
// block-local metres. They are drawn from the polygons themselves, triangulated and laid on the block's
// heights, so a sidewalk's edge is the straight (or curved) line it was drawn from, not the 1 m
// staircase the terrain layer masks can only hold (the game's masks stay the physics; these are the
// drawn surface). The same rings fill a 1 m cover that ground.packMasks removes from its overlay, so the
// raster edge underneath never peeks out beside the mesh. Grass areas are left to the masks (the game's
// GroundCover grows its 3D grass on them).
//
// The names are the provider-neutral groups areaground.py already maps (pavers, asphalt); nothing here
// knows the provider.
import * as THREE from 'three'
import { details, TILE_M } from './ground.js'

const TEX = { pavers: 'pavers', asphalt: 'asphalt' }   // group -> ground.js details() texture
const LIFT = 0.06                                      // m over the block's vertices (z-fight guard)

/** A parsed areas file's rings ({"rings": [{g, r: [x0, y0, x1, y1, ...]}]}) or null. */
export function parseAreas(json) {
  if (!json || !Array.isArray(json.rings)) return null
  const out = json.rings.filter(a => a && TEX[a.g] && Array.isArray(a.r) && a.r.length >= 6)
  return out.length ? out : null
}

/** The rings filled into one 1 m cover (row 0 = south, 1 = a vector area there), grown one sample so
 * the mask's staircase (at most half a cell past the polygon) is cleared too. */
export function rasterize(rings, N, s) {
  const cv = document.createElement('canvas')
  cv.width = cv.height = N
  const ctx = cv.getContext('2d', { willReadFrequently: true })
  ctx.fillStyle = '#000'
  ctx.fillRect(0, 0, N, N)
  ctx.fillStyle = '#fff'
  for (const { r } of rings) {
    ctx.beginPath()
    for (let k = 0; k < r.length; k += 2) {
      const x = r[k] / s, y = N - 1 - r[k + 1] / s     // the canvas' row 0 is north
      if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
    }
    ctx.closePath()
    ctx.fill()
  }
  const px = ctx.getImageData(0, 0, N, N).data
  const north = new Uint8Array(N * N)
  for (let i = 0; i < N * N; i++) north[i] = px[i * 4] > 127 ? 1 : 0
  const grown = new Uint8Array(N * N)
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    if (!north[y * N + x]) continue
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = y + dy, xx = x + dx
      if (yy >= 0 && yy < N && xx >= 0 && xx < N) grown[yy * N + xx] = 1
    }
  }
  const out = new Uint8Array(N * N)      // flip to row 0 = south (the packed texture's)
  for (let y = 0; y < N; y++) out.set(grown.subarray(y * N, y * N + N), (N - 1 - y) * N)
  return out
}

/** The area meshes over the block: every ring triangulated (the vector contour), each vertex on the
 * block's height, uv tiled by world metres as the mask texture is. One mesh per group. */
export function mesh(rings, block) {
  const { heights, N, s } = block
  const made = details()
  const byGroup = new Map()
  for (const { g, r } of rings) {
    let list = byGroup.get(g)
    if (!list) byGroup.set(g, list = [])
    list.push(r)
  }
  const out = new THREE.Group()
  for (const [g, list] of byGroup) {
    const pos = [], uv = [], idx = []
    const tile = TILE_M[TEX[g]] || 2
    for (const r of list) {
      const contour = []
      for (let k = 0; k < r.length; k += 2) contour.push(new THREE.Vector2(r[k], r[k + 1]))
      let tris
      try { tris = THREE.ShapeUtils.triangulateShape(contour, []) } catch (e) { continue }
      if (!tris || !tris.length) continue
      const base = pos.length / 3
      for (const p of contour) {
        pos.push(p.x, p.y, heightAt(heights, N, s, p.x, p.y) + LIFT)
        uv.push(p.x / tile, p.y / tile)
      }
      for (const t of tris) idx.push(base + t[0], base + t[1], base + t[2])
    }
    if (!idx.length) continue
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2))
    geo.setIndex(idx)
    geo.computeVertexNormals()
    const mat = new THREE.MeshLambertMaterial({ map: made[TEX[g]], side: THREE.DoubleSide })
    const m = new THREE.Mesh(geo, mat)
    m.renderOrder = 2                 // over the mask overlay
    m.receiveShadow = true
    m.raycast = () => {}              // the ground is not pickable
    out.add(m)
  }
  return out
}

/** The block's height at local (x, y), bilinear on the sample grid (heights[i] = [gy * N + gx], gy from
 * the south), clamped at the block's edge. */
export function heightAt(heights, N, s, x, y) {
  const fx = Math.min(N - 1.001, Math.max(0, x / s))
  const fy = Math.min(N - 1.001, Math.max(0, y / s))
  const x0 = Math.floor(fx), y0 = Math.floor(fy)
  const tx = fx - x0, ty = fy - y0
  const o = y0 * N + x0
  const h00 = heights[o], h10 = heights[o + 1], h01 = heights[o + N], h11 = heights[o + N + 1]
  return (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty
}