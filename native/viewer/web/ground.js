// The drawn block's ground surfaces: grass, pavers and asphalt laid over the block's ground photo,
// as the game's detail mode does (server/surface.py writes one mask per material beside the
// heightmap; terrain_msg sends them as "layers" and "materials"). The masks carry the neutral
// material names, never the provider: grass (lawn, golf too), pavers (brick, cobbles) and asphalt.
//
// The game's own terrain textures live in the game install, which the viewer need not have, so the
// textures here are made in the page and tile by world metres. The overlay is drawn as a normal
// transparent surface: where the mask names a material it paints the material's colour and texture
// over the ground (COVER of the way), so a park reads as grass and a square as slabs, not as the
// photo with a faint grain over it. Samples that are neither grass, pavers nor asphalt stay clear.
//
// The masks reach the ground on the terrain's 1 m sample grid (surface.paint_area_pads rasterises the
// 2GIS polygons onto it), so a diagonal sidewalk edge would arrive as a 1 m staircase. The paved areas
// (pavers and asphalt) are therefore drawn as their real vector rings over the terrain (areas.js), and
// the mask's own samples there are cleared (packMasks' `cover`), so the raster edge never shows. What
// stays in the mask is the raw land cover (grass, the base asphalt) at the terrain's own grid.
import * as THREE from 'three'

// material group in the packed mask
export const NONE = 0
export const GRASS = 1
export const PAVERS = 2
export const ASPHALT = 3
export const SAND = 4

const RE_GRASS = /grass|lawn|golf/i
const RE_PAVERS = /paver|brick|cobble|sett|plaza/i
const RE_ASPHALT = /asphalt/i
const RE_SAND = /sand|beach/i

/** The material name (surface.py MATERIALS, e.g. "bngEarthGroundGrass") -> its detail group. Pure. */
export function groupOf(name) {
  const n = String(name || '')
  if (/bunker|sand|beach/i.test(n)) return RE_SAND.test(n) && !/bunker/i.test(n) ? SAND : NONE
  if (RE_PAVERS.test(n)) return PAVERS
  if (RE_ASPHALT.test(n)) return ASPHALT
  if (RE_GRASS.test(n)) return GRASS
  return NONE
}

/** The block's masks packed into one weight texture: one RGBA sample per terrain sample, r = the share
 * of GRASS, g = PAVERS, b = ASPHALT, a = SAND (a byte each), row 0 = south (the ground geometry's v = 0). A later
 * material over an earlier one wins (the game's layer order: a 2GIS square over the land cover), so a
 * sample carries exactly one material. `cover`, when given (row 0 = south, 1 = a vector area there),
 * clears every group: those samples are drawn as the area polygons' meshes instead. `load(path)` gives
 * a decoded greyscale PNG ({width, height, values}, row 0 = north). Null when no material is used. */
export async function packMasks(layers, materials, load, cover) {
  if (!Array.isArray(layers) || !Array.isArray(materials)) return null
  const groups = materials.map(m => groupOf(Array.isArray(m) ? m[0] : m))
  const parts = []
  let w = 0, h = 0
  for (let i = 0; i < layers.length && i < groups.length; i++) {
    if (groups[i] === NONE) continue
    const img = await load(layers[i])
    if (!img || !img.width || !img.height) return null
    if (!w) { w = img.width; h = img.height }
    if (img.width === w && img.height === h) parts.push({ values: img.values, ch: groups[i] - 1 })
  }
  if (!w || !parts.length) return null
  const masks = [new Uint8Array(w * h), new Uint8Array(w * h), new Uint8Array(w * h), new Uint8Array(w * h)]
  for (const { values, ch } of parts) {        // (the block's order: a later material wins)
    const own = masks[ch]
    for (let y = 0; y < h; y++) {              // (the PNG's row 0 is north; the texture's is south)
      const dst = (h - 1 - y) * w, src = y * w
      for (let x = 0; x < w; x++) if (values[src + x] > 127) {
        const k = dst + x
        masks[0][k] = masks[1][k] = masks[2][k] = masks[3][k] = 0
        own[k] = 1
      }
    }
  }
  const data = new Uint8Array(w * h * 4)      // r = grass, g = pavers, b = asphalt, a = sand
  for (let ch = 0; ch < 4; ch++) {
    const own = masks[ch]
    for (let i = 0; i < w * h; i++) {
      data[i * 4 + ch] = (!cover || !cover[i]) && own[i] ? 255 : 0
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.UnsignedByteType)
  tex.minFilter = tex.magFilter = THREE.LinearFilter
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping
  tex.needsUpdate = true
  return { texture: tex, width: w, height: h }
}

// --- the textures ------------------------------------------------------------------------------
const SIZE = 256
let _made = null

function canvas(size = SIZE) {
  const c = document.createElement('canvas')
  c.width = c.height = size
  return c
}

function speckle(ctx, size, amp) {
  const img = ctx.getImageData(0, 0, size, size)
  const d = img.data
  for (let i = 0; i < d.length; i += 4) {
    const n = (Math.random() - 0.5) * amp
    d[i] = Math.max(0, Math.min(255, d[i] + n))
    d[i + 1] = Math.max(0, Math.min(255, d[i + 1] + n))
    d[i + 2] = Math.max(0, Math.min(255, d[i + 2] + n))
  }
  ctx.putImageData(img, 0, 0)
}

// short blades: dark and light strokes, wrapped at the tile's edges so the repeat has no seam
function blades(ctx, size, n, dark, light) {
  ctx.lineWidth = 1
  for (let k = 0; k < n; k++) {
    const x = Math.random() * size, y = Math.random() * size, hgt = 3 + Math.random() * 9
    const c = Math.random() < 0.5 ? dark : light
    ctx.strokeStyle = `rgba(${c[0]},${c[1]},${c[2]},0.75)`
    for (const dx of [0, -size, size]) {
      ctx.beginPath()
      ctx.moveTo(x + dx, y)
      ctx.lineTo(x + dx + (Math.random() - 0.5) * 1.5, y + hgt)
      ctx.stroke()
    }
  }
}

function grassCanvas() {
  const c = canvas(), g = c.getContext('2d')
  g.fillStyle = '#557a30'; g.fillRect(0, 0, SIZE, SIZE)
  speckle(g, SIZE, 60)
  blades(g, SIZE, SIZE * 5, [48, 74, 30], [131, 163, 84])
  return c
}

// a running-bond course of slabs: grout lines darker, each slab its own shade
function paversCanvas() {
  const c = canvas(), g = c.getContext('2d')
  g.fillStyle = '#6a655f'; g.fillRect(0, 0, SIZE, SIZE)          // grout
  const T = SIZE / 4, G = 3
  for (let row = 0; row < 4; row++) {
    const off = (row & 1) ? T / 2 : 0
    for (let col = -1; col < 5; col++) {
      const s = 158 + Math.random() * 46
      const x = col * T + off + G / 2, y = row * T + G / 2
      g.fillStyle = `rgb(${s | 0},${(s - 6) | 0},${(s - 16) | 0})`
      g.fillRect(x, y, T - G, T - G)
      if (x < 0) g.fillRect(x + SIZE, y, T - G, T - G)            // (the wrapped half-slab of an odd row)
      if (x + T > SIZE) g.fillRect(x - SIZE, y, T - G, T - G)
    }
  }
  speckle(g, SIZE, 24)
  return c
}

function sandCanvas() {
  const c = canvas(), g = c.getContext('2d')
  g.fillStyle = '#c9b98f'; g.fillRect(0, 0, SIZE, SIZE)
  speckle(g, SIZE, 34)
  for (let k = 0; k < 900; k++) {                     // grains
    const s = 170 + Math.random() * 55
    g.fillStyle = `rgba(${s | 0},${(s - 12) | 0},${(s - 45) | 0},0.55)`
    g.fillRect(Math.random() * SIZE, Math.random() * SIZE, 1 + Math.random() * 1.5, 1 + Math.random() * 1.5)
  }
  return c
}

function asphaltCanvas() {
  const c = canvas(), g = c.getContext('2d')
  g.fillStyle = '#3b3e41'; g.fillRect(0, 0, SIZE, SIZE)
  speckle(g, SIZE, 30)
  for (let k = 0; k < 300; k++) {                     // the chips
    const s = 48 + Math.random() * 34
    g.fillStyle = `rgb(${s | 0},${s | 0},${(s - 3) | 0})`
    g.fillRect(Math.random() * SIZE, Math.random() * SIZE, 1 + Math.random() * 2, 1 + Math.random() * 2)
  }
  return c
}

function texOf(c) {
  const t = new THREE.CanvasTexture(c)
  t.wrapS = t.wrapT = THREE.RepeatWrapping
  t.colorSpace = THREE.SRGBColorSpace       // the shader samples it in linear, three decodes it
  t.anisotropy = 4
  t.userData.shared = true
  return t
}

/** The surface textures (made once per page). */
export function details() {
  if (_made) return _made
  _made = {
    grass: texOf(grassCanvas()), pavers: texOf(paversCanvas()),
    asphalt: texOf(asphaltCanvas()), sand: texOf(sandCanvas()),
  }
  return _made
}

// m per repeat of each texture (the grain of a lawn, a slab, a road, a beach)
export const TILE_M = { grass: 1.5, pavers: 1.8, asphalt: 4.0, sand: 2.0 }
// how much of the ground the surface covers (1 = the photo is hidden, 0 = the photo only)
export const COVER = { grass: 0.72, pavers: 0.82, asphalt: 0.5, sand: 0.8 }

/** The overlay material: the weight texture gives each sample's material (or a border's half-and-half
 * blend of two), and the surface paints its colour and texture over the ground the given share of the
 * way (a normal transparent pass; three decodes the textures and blends in the output colour space
 * for us). A border sample fades the ground through a little, so the seam is soft. */
export function overlayMaterial(weights) {
  const d = details()
  const mat = new THREE.MeshLambertMaterial({ transparent: true, depthWrite: false, fog: false })
  mat.polygonOffset = true
  mat.polygonOffsetFactor = -2
  mat.polygonOffsetUnits = -4
  mat.map = d.grass              // (only to have uv / vMapUv declared; the shader pumps every texture)
  mat.customProgramCacheKey = () => 'bne-ground'
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uWeights = { value: weights }
    shader.uniforms.uPavers = { value: d.pavers }
    shader.uniforms.uAsphalt = { value: d.asphalt }
    shader.uniforms.uSand = { value: d.sand }
    shader.uniforms.uTile = { value: new THREE.Vector4(TILE_M.grass, TILE_M.pavers, TILE_M.asphalt, TILE_M.sand) }
    shader.uniforms.uCover = { value: new THREE.Vector4(COVER.grass, COVER.pavers, COVER.asphalt, COVER.sand) }
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec2 vGroundXZ;')
      .replace('#include <begin_vertex>',
        '#include <begin_vertex>\n  vGroundXZ = (modelMatrix * vec4(transformed, 1.0)).xy;')
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        uniform sampler2D uWeights, uPavers, uAsphalt, uSand;
        uniform vec4 uTile, uCover;
        varying vec2 vGroundXZ;`)
      .replace('#include <map_fragment>', `
        // r = grass, g = pavers, b = asphalt, a = sand (map is the grass texture, sampled by the material);
        // the weights add up to at most one, and a border sample reads half of each, so the seam blends
        vec4 w = texture2D(uWeights, vMapUv);
        float total = w.r + w.g + w.b + w.a;
        diffuseColor = vec4(0.0);
        if (total > 0.001) {
          vec3 c = w.r * texture2D(map, vGroundXZ / uTile.x).rgb
                 + w.g * texture2D(uPavers, vGroundXZ / uTile.y).rgb
                 + w.b * texture2D(uAsphalt, vGroundXZ / uTile.z).rgb
                 + w.a * texture2D(uSand, vGroundXZ / uTile.w).rgb;
          float cover = (w.r * uCover.x + w.g * uCover.y + w.b * uCover.z + w.a * uCover.w) / total;
          diffuseColor = vec4(c / total, cover * min(total, 1.0));
        }`)
  }
  return mat
}
