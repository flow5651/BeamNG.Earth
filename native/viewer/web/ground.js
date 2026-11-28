// The drawn block's ground detail: the surface materials' textures laid over the block's ground
// photo, as the game's detail mode does (server/surface.py writes one mask per material beside the
// heightmap; terrain_msg sends them as "layers" and "materials"). The masks carry the neutral
// material names, never the provider: grass (lawn, golf too), pavers (brick, cobbles) and asphalt.
//
// The game's own terrain textures live in the game install, which the viewer need not have, so the
// textures here are made in the page and tile by world metres. The overlay multiplies the ground
// under it (THREE.MultiplyBlending): the photo keeps its colour, the texture adds the grain and the
// joints, and samples that are neither grass, pavers nor asphalt are left exactly as they were.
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

// the mean of a canvas's luminance in 0..1 (the overlay divides by it, so the photo's tone stays)
function meanOf(ctx, size) {
  const d = ctx.getImageData(0, 0, size, size).data
  let s = 0
  for (let i = 0; i < d.length; i += 4) s += 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2]
  return Math.max(0.02, s / (d.length / 4) / 255)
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
function blades(ctx, size, n) {
  ctx.lineWidth = 1
  for (let k = 0; k < n; k++) {
    const x = Math.random() * size, y = Math.random() * size, hgt = 3 + Math.random() * 9
    const tone = Math.random() < 0.5 ? 70 + Math.random() * 40 : 150 + Math.random() * 55
    ctx.strokeStyle = `rgba(${tone | 0},${tone | 0},${tone | 0},0.7)`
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
  g.fillStyle = '#818181'; g.fillRect(0, 0, SIZE, SIZE)
  speckle(g, SIZE, 70)
  blades(g, SIZE, SIZE * 5)
  return c
}

// a running-bond course of slabs: grout lines darker, each slab its own shade
function paversCanvas() {
  const c = canvas(), g = c.getContext('2d')
  g.fillStyle = '#4a4a4a'; g.fillRect(0, 0, SIZE, SIZE)          // grout
  const T = SIZE / 4, G = 2
  for (let row = 0; row < 4; row++) {
    const off = (row & 1) ? T / 2 : 0
    for (let col = -1; col < 5; col++) {
      const shade = 110 + Math.random() * 42
      const x = col * T + off + G / 2, y = row * T + G / 2
      g.fillStyle = `rgb(${shade | 0},${shade | 0},${shade | 0})`
      g.fillRect(x, y, T - G, T - G)
      // (the wrapped half-slab of an odd row)
      if (x < 0) g.fillRect(x + SIZE, y, T - G, T - G)
      if (x + T > SIZE) g.fillRect(x - SIZE, y, T - G, T - G)
    }
  }
  speckle(g, SIZE, 30)
  return c
}

function asphaltCanvas() {
  const c = canvas(), g = c.getContext('2d')
  g.fillStyle = '#808080'; g.fillRect(0, 0, SIZE, SIZE)
  speckle(g, SIZE, 54)
  for (let k = 0; k < 260; k++) {                     // the darker chips
    const tone = 95 + Math.random() * 25
    g.fillStyle = `rgb(${tone | 0},${tone | 0},${tone | 0})`
    g.fillRect(Math.random() * SIZE, Math.random() * SIZE, 1 + Math.random() * 2, 1 + Math.random() * 2)
  }
  return c
}

function texOf(c) {
  const t = new THREE.CanvasTexture(c)
  t.wrapS = t.wrapT = THREE.RepeatWrapping
  t.colorSpace = THREE.NoColorSpace
  t.anisotropy = 4
  t.userData.shared = true
  return t
}

/** The three detail textures and their means (made once per page). */
export function details() {
  if (_made) return _made
  const grass = grassCanvas(), pavers = paversCanvas(), asphalt = asphaltCanvas()
  _made = {
    grass: texOf(grass), pavers: texOf(pavers), asphalt: texOf(asphalt),
    mean: {
      grass: meanOf(grass.getContext('2d'), SIZE),
      pavers: meanOf(pavers.getContext('2d'), SIZE),
      asphalt: meanOf(asphalt.getContext('2d'), SIZE),
    },
  }
  return _made
}

// m per repeat of each texture (the grain of a lawn, a slab, a road)
export const TILE_M = { grass: 1.6, pavers: 2.0, asphalt: 4.0 }
// how far the texture moves the photo's tone (1 = the texture's own contrast over its mean)
export const STRENGTH = { grass: 0.62, pavers: 0.58, asphalt: 0.34 }

/** The overlay material: multiplies the ground by the detail texture the packed mask selects. */
export function overlayMaterial(mask) {
  const d = details()
  return new THREE.ShaderMaterial({
    uniforms: {
      uMask: { value: mask },
      uGrass: { value: d.grass }, uPavers: { value: d.pavers }, uAsphalt: { value: d.asphalt },
      uTile: { value: new THREE.Vector3(TILE_M.grass, TILE_M.pavers, TILE_M.asphalt) },
      uMean: { value: new THREE.Vector3(d.mean.grass, d.mean.pavers, d.mean.asphalt) },
      uStrength: { value: new THREE.Vector3(STRENGTH.grass, STRENGTH.pavers, STRENGTH.asphalt) },
    },
    vertexShader: `
      varying vec2 vMaskUv;
      varying vec2 vXZ;
      void main() {
        vMaskUv = uv;
        vec4 w = modelMatrix * vec4(position, 1.0);
        vXZ = w.xy;
        gl_Position = projectionMatrix * viewMatrix * w;
      }`,
    fragmentShader: `
      uniform sampler2D uMask, uGrass, uPavers, uAsphalt;
      uniform vec3 uTile, uMean, uStrength;
      varying vec2 vMaskUv;
      varying vec2 vXZ;
      float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
      void main() {
        float g = texture2D(uMask, vMaskUv).r;
        float d = 1.0, m = 1.0, s = 0.0;
        if (g > 0.17 && g < 0.5) {
          d = lum(texture2D(uGrass, vXZ / uTile.x).rgb); m = uMean.x; s = uStrength.x;
        } else if (g >= 0.5 && g < 0.83) {
          d = lum(texture2D(uPavers, vXZ / uTile.y).rgb); m = uMean.y; s = uStrength.y;
        } else if (g >= 0.83) {
          d = lum(texture2D(uAsphalt, vXZ / uTile.z).rgb); m = uMean.z; s = uStrength.z;
        }
        float f = m > 0.0 ? clamp(d / m, 0.4, 1.9) : 1.0;
        f = mix(1.0, f, s);
        gl_FragColor = vec4(vec3(f), 1.0);
      }`,
    transparent: true,
    blending: THREE.MultiplyBlending,
    depthWrite: false,
    depthTest: true,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -4,
  })
}