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
import * as THREE from 'three'

// material group in the packed mask (a byte per sample: group * 85)
export const NONE = 0
export const GRASS = 1
export const PAVERS = 2
export const ASPHALT = 3

const RE_GRASS = /grass|lawn|golf/i
const RE_PAVERS = /paver|brick|cobble|sett|plaza/i
const RE_ASPHALT = /asphalt/i

/** The material name (surface.py MATERIALS, e.g. "bngEarthGroundGrass") -> its detail group. Pure. */
export function groupOf(name) {
  const n = String(name || '')
  if (/bunker|sand|beach/i.test(n)) return NONE
  if (RE_PAVERS.test(n)) return PAVERS
  if (RE_ASPHALT.test(n)) return ASPHALT
  if (RE_GRASS.test(n)) return GRASS
  return NONE
}

/** The block's masks packed into one texture: one byte per sample, group * 85 (GRASS 85, PAVERS 170,
 * ASPHALT 255, NONE 0), row 0 = south (the ground geometry's v = 0). `load(path)` gives a decoded
 * greyscale PNG ({width, height, values}, row 0 = north). Returns null when the block uses none of
 * the textured materials. */
export async function packMasks(layers, materials, load) {
  if (!Array.isArray(layers) || !Array.isArray(materials)) return null
  const groups = materials.map(m => groupOf(Array.isArray(m) ? m[0] : m))
  const parts = []
  let w = 0, h = 0
  for (let i = 0; i < layers.length && i < groups.length; i++) {
    if (groups[i] === NONE) continue
    const img = await load(layers[i])
    if (!img || !img.width || !img.height) return null
    if (!w) { w = img.width; h = img.height }
    if (img.width === w && img.height === h) parts.push({ values: img.values, g: groups[i] * 85 })
  }
  if (!w || !parts.length) return null
  const data = new Uint8Array(w * h)      // 0 = none
  for (const { values, g } of parts) {
    for (let y = 0; y < h; y++) {          // (the PNG's row 0 is north; the texture's is south)
      const dst = (h - 1 - y) * w, src = y * w
      for (let x = 0; x < w; x++) if (values[src + x] > 127) data[dst + x] = g
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RedFormat, THREE.UnsignedByteType)
  tex.minFilter = tex.magFilter = THREE.NearestFilter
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

/** The three surface textures (made once per page). */
export function details() {
  if (_made) return _made
  _made = { grass: texOf(grassCanvas()), pavers: texOf(paversCanvas()), asphalt: texOf(asphaltCanvas()) }
  return _made
}

// m per repeat of each texture (the grain of a lawn, a slab, a road)
export const TILE_M = { grass: 1.5, pavers: 1.8, asphalt: 4.0 }
// how much of the ground the surface covers (1 = the photo is hidden, 0 = the photo only)
export const COVER = { grass: 0.72, pavers: 0.82, asphalt: 0.5 }

/** The overlay material: the mask picks the material, and the surface paints its colour and texture
 * over the ground the given share of the way (a normal transparent pass; three decodes the textures
 * and blends in the output colour space for us). */
export function overlayMaterial(mask) {
  const d = details()
  const mat = new THREE.MeshLambertMaterial({ transparent: true, depthWrite: false, fog: false })
  mat.polygonOffset = true
  mat.polygonOffsetFactor = -2
  mat.polygonOffsetUnits = -4
  mat.map = d.grass              // (only to have uv / vMapUv declared; the shader picks per sample)
  mat.customProgramCacheKey = () => 'bne-ground'
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uMask = { value: mask }
    shader.uniforms.uPavers = { value: d.pavers }
    shader.uniforms.uAsphalt = { value: d.asphalt }
    shader.uniforms.uTile = { value: new THREE.Vector3(TILE_M.grass, TILE_M.pavers, TILE_M.asphalt) }
    shader.uniforms.uCover = { value: new THREE.Vector3(COVER.grass, COVER.pavers, COVER.asphalt) }
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec2 vGroundXZ;')
      .replace('#include <begin_vertex>',
        '#include <begin_vertex>\n  vGroundXZ = (modelMatrix * vec4(transformed, 1.0)).xy;')
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        uniform sampler2D uMask, uPavers, uAsphalt;
        uniform vec3 uTile, uCover;
        varying vec2 vGroundXZ;`)
      .replace('#include <map_fragment>', `
        // map (grass) is sampled by the material; the mask picks which surface this sample is
        float gGroup = texture2D(uMask, vMapUv).r;
        float cover = 0.0;
        if (gGroup > 0.17 && gGroup < 0.5) {
          diffuseColor = texture2D(map, vGroundXZ / uTile.x); cover = uCover.x;
        } else if (gGroup >= 0.5 && gGroup < 0.83) {
          diffuseColor = texture2D(uPavers, vGroundXZ / uTile.y); cover = uCover.y;
        } else if (gGroup >= 0.83) {
          diffuseColor = texture2D(uAsphalt, vGroundXZ / uTile.z); cover = uCover.z;
        } else {
          diffuseColor = vec4(0.0);
        }
        diffuseColor.a = cover;`)
  }
  return mat
}
