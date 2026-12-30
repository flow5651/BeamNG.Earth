// The research overlay: our own world from the Python scene backend (twin/scene, scene.cell/1.0)
// at the data server: HD roads (2GIS + Yandex, intersections, measured widths, parking), road
// signs and traffic lights, trees by our tree areas, street props, plus our built GLB houses.
// The viewer generates nothing: it decodes the finished scene.bin buffers and GLB models from
// the research server (http://127.0.0.1:8787 by default, ?research= or window.BNGE_RESEARCH_SERVER)
// and drapes them onto earthd's ground in the current anchor's world.
import * as THREE from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js'
import { accessor, cellKey, cellOf, dedupeBuiltModels, roadFallbackLayer } from './research-scene.js'

const DEFAULT_SERVER = 'http://127.0.0.1:8787'
const CELL_Z = 16            // z16 cells already carry signs (sidecar from z>=16), HD roads, trees and props
const RING = 1               // 3x3 cells around the camera's ground point
const MAX_CONCURRENT = 4     // cell requests in flight at once (the Python service pool is shared)
const MAX_RANGE_M = 40000    // our data server covers one city; elsewhere there is nothing to draw
const BUILT_RANGE_M = 1500   // our built GLB houses shown around the camera
const BUILT_LOAD_CONCURRENCY = 2  // nearest first; big GLBs (churches/malls) must not block the street
const CELL_RETRY_MS = 2000
const DRACO_PATH = '/vendor/draco/gltf/'   // vendored decoder of the matching three.js release

// Metres above earthd's terrain per backend layer (avoids z-fighting with its ground and roads).
const LIFT = {
  hd_roads: 0.16,
  markings: 0.26,            // painted lines stay just above the draped ground/HD road surface
  roads: 0.20,               // fallback when a cell has no hd_roads mesh
  ground: 0.10,
  signs: 0.04,
  fences: 0.06,
  power: 0.06,
  stairs: 0.06,
  props: 0.06,
}

// Flat 2GIS surfaces (ground, roads, water, markings) arrive as a handful of huge polygons and
// long ribbons: draping only their original vertices onto the terrain leaves the triangle
// interiors as flat planes that cut under hills, so the relief pokes through the surface. The
// drape splits such triangles along their longest edge until the bilinear terrain agrees with
// the triangle within DRAPE_TOL (and no edge is longer than DRAPE_MAX_EDGE), sampling heightAt
// at every new vertex. Flat ground stops at the edge cap and needs no error-driven refinement.
const DRAPE_TOL = 0.04
const DRAPE_MAX_EDGE = 24
const DRAPE_MIN_EDGE = 1.0
// Longest-edge bisection of an equilateral triangle shrinks the longest edge by only ~0.866
// per split (not 0.5), so a 500 m cell polygon needs ~40 levels to reach the 1 m floor. The
// depth is only a safety stop; DRAPE_MAX_EDGE / DRAPE_MIN_EDGE / DRAPE_TOL end the recursion.
const DRAPE_MAX_DEPTH = 64
// When the terrain heights change after a cell was built (provisional block -> graded block,
// far tiles streaming in), moving the existing vertices is not enough: the old subdivision may
// not fit the new relief. A triangle interior off the terrain by more than this schedules a
// rebuild from the cached cell buffer (adaptive subdivision runs again on the current heights).
const REBUILD_TOL = 0.06
const REBUILD_DELAY_MS = 600
// A cell keeps the terrain heights at a few probe points (the cell bbox grid). When the block
// or far tiles move, comparing the probes is cheap (25 heightAt calls) while scanning every
// vertex/triangle of every cell on each terrain tick cost ~1 s and stalled the loading.
const PROBE_GRID = 5
const PROBE_TOL = 0.03

// Flat 2GIS-style vector surfaces (asphalt, paving, parks, parking, water, roads, markings)
// are drawn unlit with their palette colours exactly as given, like the 2GIS map, instead of
// being washed out by the scene sun/hemisphere lights. Buildings, signs and GLB props keep
// their lit materials.
const SURFACE_MATERIAL_RE = /^mat_(?:ground|park|parking|asphalt|paving|playground|embankment|water|marking|road|road_hd)$/

function isSurfaceMaterial(id) {
  return SURFACE_MATERIAL_RE.test(String(id || ''))
}

// Ground surfaces are coplanar-ish overlays a few centimetres apart (2GIS immersive parks: the
// pedestrian-zone base under the lawn, paths, playground outlines and asphalt). A depth buffer at
// the viewer's far plane cannot separate millimetres at a few hundred metres, so they z-fight
// and the base polygon can win over the lawn. Draw them without depth writes in the 2GIS stacking
// order: the terrain/roads/buildings already wrote depth, and the later ground layer wins.
const GROUND_ORDER = {
  mat_ground: 10,
  mat_embankment: 11,
  mat_park: 12,
  mat_paving: 13,
  mat_asphalt: 14,
  mat_parking: 15,
  mat_playground: 16,
  mat_water: 17,
}

function groundOrder(id) {
  return GROUND_ORDER[String(id || '')] || 0
}

function isGroundSurface(id) {
  return groundOrder(id) > 0
}

function srgbToLinear(v) {
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4)
}

// scene.cell layer -> overlay group. `hd_roads` replaces the flat `roads` layer (it carries
// lanes, markings, intersections and pockets, and already skips ordinary roads inside
// immersive polygons); raw `roads` is only the fallback for cells without HD roads.
// Raw `buildings` are not drawn: earthd draws them itself. `markings` are the painted
// lines of the 2GIS immersive layer (parking bays, lane lines) and belong to the roads group.
const LAYER_GROUP = {
  hd_roads: 'roads',
  markings: 'roads',
  ground: 'ground',
  signs: 'signs',
  fences: 'props',
  power: 'props',
  stairs: 'props',
}

function serverBase() {
  try {
    const q = new URLSearchParams(location.search).get('research')
    if (q) return q.replace(/\/+$/, '')
  } catch { /* no location (tests) */ }
  const g = typeof window !== 'undefined' && window.BNGE_RESEARCH_SERVER
  return String(g || DEFAULT_SERVER).replace(/\/+$/, '')
}

function distM(lat1, lon1, lat2, lon2) {
  const mlat = 111320
  const mlon = 111320 * Math.cos((lat1 * Math.PI) / 180)
  return Math.hypot((lat2 - lat1) * mlat, (lon2 - lon1) * mlon)
}

export class Research {
  constructor(world, root) {
    this.world = world
    this.base = serverBase()
    this.error = ''
    this.dirty = true
    this.rebuildAt = 0
    this.builtFor = null
    this.centerKey = ''
    this.cells = new Map()        // "z/x/y" -> { key, z, x, y, status, manifest, buffer, ... }
    this.wanted = new Set()
    this.inflight = 0
    this.textures = new Map()     // resolved URL -> THREE.Texture (shared across cells)
    this.modelCache = new Map()   // key -> Promise<THREE.Group>
    this.dracoLoader = new DRACOLoader().setDecoderPath(DRACO_PATH)
    this.atlas = null
    this.atlasPromise = null
    this.builtCatalog = null
    this.builtFetching = false
    this.builtRetryAt = 0
    this.built = new Map()        // name -> { entry, proto, loading, retryAt, holder }

    this.group = new THREE.Group()
    this.group.name = 'research'
    this.roads = new THREE.Group()
    this.ground = new THREE.Group()
    this.water = new THREE.Group()
    this.signs = new THREE.Group()
    this.props = new THREE.Group()
    this.buildings = new THREE.Group()
    const groups = [
      ['roads', this.roads], ['ground', this.ground], ['water', this.water], ['signs', this.signs],
      ['props', this.props], ['buildings', this.buildings],
    ]
    for (const [name, g] of groups) {
      g.name = `research:${name}`
      this.group.add(g)
    }
    root.add(this.group)
  }

  markDirty() { this.dirty = true }

  url(path) {
    if (/^https?:\/\//i.test(path)) return path
    return this.base + (path.startsWith('/') ? path : `/${path}`)
  }

  // Called from the frame loop every 0.25 s.
  update() {
    const world = this.world
    const a = world.anchor
    if (!a) return
    if (!world.block && !world.farDone) return       // no ground heights yet
    const [ax, ay] = a.geodeticToWorld(a.lat, a.lon, 0)
    if (Math.hypot(ax, ay) > MAX_RANGE_M) {
      if (this.builtFor !== a) { this.clearAll(); this.builtFor = a }
      return
    }
    const lat = world.lat != null ? world.lat : a.lat
    const lon = world.lon != null ? world.lon : a.lon
    const c = cellOf(lat, lon, CELL_Z)
    const key = cellKey(c.z, c.x, c.y)
    const want = new Set()
    for (let dy = -RING; dy <= RING; dy++) {
      for (let dx = -RING; dx <= RING; dx++) want.add(cellKey(c.z, c.x + dx, c.y + dy))
    }
    const anchorChanged = this.builtFor !== a
    const setChanged = want.size !== this.wanted.size || [...want].some((k) => !this.wanted.has(k))
    if (anchorChanged || this.dirty || setChanged) {
      if (anchorChanged) {
        // Frame changed: rebuild cells from their cached buffers in the new anchor (no refetch).
        this.disposeCells(true)
        this.removeBuiltHolders()
      } else if (this.dirty) {
        // Only the ground heights moved (block / far tile): a few probe points tell whether a
        // cell's terrain really changed. A stale cell is rebuilt from its cached buffer once
        // the terrain has settled; until then the already shown mesh stays in place.
        let stale = false
        const block = world.block || null
        for (const cell of this.cells.values()) {
          if (!cell.active) continue
          let changed = (cell.blockRef ?? null) !== block
          const probes = cell.probes || []
          if (!changed) {
            if (!probes.length) changed = true
            else for (const p of probes) {
              const h = world.heightAt(p.x, p.y)
              if (h == null || Math.abs(h - p.h) > PROBE_TOL) { changed = true; break }
            }
          }
          cell.stale = changed
          if (changed) stale = true
        }
        if (stale) this.rebuildAt = performance.now() + REBUILD_DELAY_MS
        else this.rebuildAt = 0
      }
      if (anchorChanged || setChanged) this.dropUnwanted(want)
      this.wanted = want
      this.builtFor = a
      this.centerKey = key
      this.dirty = false
    }
    // Debounced rebuild of cells whose drape was built against other terrain heights. While
    // earthd is still streaming the far field / grading the block, keep waiting: rebuilding on
    // every intermediate terrain update made the map load several times slower.
    if (this.rebuildAt && performance.now() >= this.rebuildAt) {
      // A changed physics block moves the ground the surfaces sit on: rebuild those cells at
      // once so the map does not look buried under the new terrain while far tiles still stream.
      // A change from far tiles only can wait until the far field is not busy.
      const block = world.block || null
      let blockDirty = false
      for (const cell of this.cells.values()) {
        if (cell.active && (cell.blockRef ?? null) !== block) { blockDirty = true; break }
      }
      if (world.terrainBusy?.() && !blockDirty) {
        this.rebuildAt = performance.now() + 250
      } else {
        this.rebuildAt = 0
        for (const cell of this.cells.values()) {
          if (!cell.active || !cell.stale) continue
          const origin = cell.manifest?.origin
          if (!Array.isArray(origin) || origin.length < 2) continue
          const [ox, oy] = a.geodeticToWorld(origin[1], origin[0], 0)
          if (world.heightAt(ox, oy) == null) continue
          this.disposeCellGroup(cell)
        }
      }
    }
    this.pump()
    this.buildReady(a)
    this.ensureBuilt(a, lat, lon)
  }

  // --- scene.cell loading --------------------------------------------------------------------

  pump() {
    const now = performance.now()
    for (const key of this.wanted) {
      let cell = this.cells.get(key)
      if (!cell) {
        const [z, x, y] = key.split('/').map(Number)
        cell = { key, z, x, y, status: 'idle', manifest: null, buffer: null, retryAt: 0 }
        this.cells.set(key, cell)
      }
      if (cell.status === 'error' && now >= cell.retryAt) cell.status = 'idle'
      if (cell.status !== 'idle' || this.inflight >= MAX_CONCURRENT) continue
      this.fetchCell(cell)
    }
  }

  async fetchCell(cell) {
    cell.status = 'loading'
    this.inflight += 1
    const base = `${this.base}/api/scene/${cell.z}/${cell.x}/${cell.y}`
    try {
      const [mr, br] = await Promise.all([
        fetch(`${base}/manifest.json`, { cache: 'no-store' }),
        fetch(`${base}/scene.bin`, { cache: 'no-store' }),
      ])
      if (!mr.ok) throw new Error(`manifest ${mr.status}`)
      if (!br.ok) throw new Error(`scene.bin ${br.status}`)
      const manifest = await mr.json()
      const buffer = await br.arrayBuffer()
      if (manifest?.contract !== 'scene.cell/1.0') throw new Error('not scene.cell/1.0')
      cell.manifest = manifest
      cell.buffer = buffer
      cell.status = 'ready'
      cell.retryAt = 0
    } catch (e) {
      cell.status = 'error'
      cell.error = String(e?.message || e)
      cell.retryAt = performance.now() + CELL_RETRY_MS
      this.error = cell.error
    } finally {
      this.inflight -= 1
    }
  }

  dropUnwanted(want) {
    for (const [key, cell] of this.cells) {
      if (want.has(key)) continue
      this.disposeCellGroup(cell)
      this.cells.delete(key)
    }
  }

  disposeCellGroup(cell) {
    cell.active = false
    for (const m of cell.meshes || []) m.removeFromParent()
    for (const h of cell.holders || []) h.removeFromParent()
    for (const g of cell.geometries || []) g.dispose()
    for (const m of cell.materials || []) m.dispose()
    cell.meshes = []
    cell.holders = []
    cell.geometries = []
    cell.materials = []
    cell.drape = []
    cell.stale = false
    cell.probes = null
    cell.blockRef = null
  }

  disposeCells(keepBuffers) {
    for (const cell of this.cells.values()) this.disposeCellGroup(cell)
    if (!keepBuffers) {
      for (const cell of this.cells.values()) { cell.manifest = null; cell.buffer = null; cell.status = 'idle' }
    }
  }

  clearAll() {
    this.disposeCells(false)
    this.removeBuiltHolders()
    this.cells.clear()
    this.wanted = new Set()
    this.centerKey = ''
  }

  // Move the already built overlay onto the current ground heights (after a block or far tile
  // update). Geometry x/y and instance x/y stay; only z follows the terrain.
  redrape() {
    const world = this.world
    const drapeObject = (o) => {
      const d = o.userData?.researchDrape
      if (!d) return
      const h = world.heightAt(d.x, d.y)
      if (h != null) o.position.z = h + d.zOff
    }
    for (const cell of this.cells.values()) {
      if (!cell.active) continue
      let stale = false
      for (const entry of cell.drape || []) {
        const pos = entry.geom.getAttribute('position')
        if (!pos) continue
        for (let i = 0; i < pos.count; i++) {
          const h = world.heightAt(pos.getX(i), pos.getY(i))
          if (h != null) pos.setZ(i, h + entry.zOff[i])
        }
        pos.needsUpdate = true
        entry.geom.computeBoundingSphere()
        // Flat surfaces are non-indexed triangles; check that their interior still matches the
        // current terrain (the vertices follow it, but the old subdivision may be too coarse).
        // Only an error that can actually make the terrain poke through the surface (or lift
        // the surface noticeably) warrants a rebuild; a small curvature residual at the min
        // edge is hidden by the layer's own lift.
        if (entry.surface && !stale) {
          const errTol = Math.max(REBUILD_TOL, (entry.lift ?? 0.1) + 0.01)
          for (let i = 0; i + 2 < pos.count; i += 3) {
            const x = (pos.getX(i) + pos.getX(i + 1) + pos.getX(i + 2)) / 3
            const y = (pos.getY(i) + pos.getY(i + 1) + pos.getY(i + 2)) / 3
            const z = (pos.getZ(i) + pos.getZ(i + 1) + pos.getZ(i + 2)) / 3
            const h = world.heightAt(x, y)
            if (h == null) continue
            const off = (entry.zOff[i] + entry.zOff[i + 1] + entry.zOff[i + 2]) / 3
            if (Math.abs(z - (h + off)) > errTol) { stale = true; break }
          }
        }
      }
      cell.stale = stale
      for (const h of cell.holders || []) drapeObject(h)
    }
    for (const b of this.built.values()) if (b.holder) drapeObject(b.holder)
  }

  // --- building meshes in the anchor frame ---------------------------------------------------

  textureOf(url) {
    const resolved = this.url(url)
    let tex = this.textures.get(resolved)
    if (!tex) {
      tex = new THREE.TextureLoader().load(resolved)
      tex.colorSpace = THREE.SRGBColorSpace
      tex.anisotropy = 4
      this.textures.set(resolved, tex)
    }
    return tex
  }

  materialOf(def) {
    const opacity = def.opacity ?? 1
    const alphaTest = def.alphaTest ?? 0
    const transparent = def.transparent ?? (opacity < 1 || alphaTest > 0 || !!def.alphaMap)
    const side = def.doubleSided ? THREE.DoubleSide : THREE.FrontSide
    const unlit = isSurfaceMaterial(def.id)
    const groundSurface = isGroundSurface(def.id)
    const common = {
      vertexColors: true,
      side,
      transparent,
      opacity,
      alphaTest,
      depthWrite: !groundSurface,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    }
    const mat = unlit
      ? new THREE.MeshBasicMaterial(common)
      : new THREE.MeshStandardMaterial({
        ...common,
        roughness: def.roughness ?? 0.9,
        metalness: def.metallic ?? 0,
      })
    if (unlit) mat.toneMapped = false
    if (typeof def.baseColorMap === 'string' && def.baseColorMap) {
      mat.map = this.textureOf(def.baseColorMap)
      mat.color.setRGB(1, 1, 1)
    }
    if (Array.isArray(def.baseColorFactor)) mat.color.fromArray(def.baseColorFactor)
    if (Array.isArray(def.emissiveFactor) && mat.emissive) mat.emissive.fromArray(def.emissiveFactor)
    mat.name = def.id || ''
    return mat
  }

  buildReady(a) {
    const now = performance.now()
    for (const key of this.wanted) {
      const cell = this.cells.get(key)
      if (!cell || cell.status !== 'ready' || cell.active) continue
      if (cell.retryAt && now < cell.retryAt) continue
      const ok = this.buildCell(a, cell)
      if (!ok) cell.retryAt = now + CELL_RETRY_MS
    }
  }

  // Decode one primitive of a flat 2GIS surface, split its oversized triangles along the longest
  // edge (so the relief cannot poke through the flat interior) and drape every vertex onto the
  // terrain. Colours are decoded from sRGB to linear for the unlit palette material.
  drapeSurfacePrimitive(prim, buffer, ox, oy, lift, world, h0) {
    const src = accessor(buffer, prim.attributes.position)
    const count = src.length / 3
    const colRef = prim.attributes?.color
    const srcColor = colRef ? accessor(buffer, colRef) : null
    const colSize = colRef ? (colRef.itemSize ?? 4) : 0
    const rawScale = colRef?.componentType === 'uint8' ? 1 / 255 : 1
    const lin = srcColor ? new Float32Array(srcColor.length) : null
    if (srcColor) {
      for (let i = 0; i < srcColor.length; i++) {
        if (colSize === 4 && i % 4 === 3) lin[i] = srcColor[i] * rawScale
        else lin[i] = srgbToLinear(srcColor[i] * rawScale)
      }
    }
    const uvRef = prim.attributes?.uv
    const srcUv = uvRef ? accessor(buffer, uvRef) : null
    const uvSize = uvRef ? (uvRef.itemSize ?? 2) : 0
    const heightOf = (lx, ly) => {
      const h = world.heightAt(ox + lx, oy + ly)
      return h == null ? h0 : h
    }
    const makeVertex = (i) => {
      const lx = src[3 * i], ly = src[3 * i + 1], lz = src[3 * i + 2]
      let c = null
      if (lin) {
        c = new Array(colSize)
        for (let k = 0; k < colSize; k++) c[k] = lin[i * colSize + k]
      }
      let uv = null
      if (srcUv) {
        uv = new Array(uvSize)
        for (let k = 0; k < uvSize; k++) uv[k] = srcUv[i * uvSize + k]
      }
      return { lx, ly, lz, h: heightOf(lx, ly), c, uv }
    }
    const mixVertex = (a, b) => {
      const lx = (a.lx + b.lx) / 2, ly = (a.ly + b.ly) / 2
      const v = { lx, ly, lz: (a.lz + b.lz) / 2, h: heightOf(lx, ly), c: null, uv: null }
      if (a.c) {
        v.c = new Array(a.c.length)
        for (let k = 0; k < a.c.length; k++) v.c[k] = (a.c[k] + b.c[k]) / 2
      }
      if (a.uv) {
        v.uv = new Array(a.uv.length)
        for (let k = 0; k < a.uv.length; k++) v.uv[k] = (a.uv[k] + b.uv[k]) / 2
      }
      return v
    }
    const outPos = [], outCol = [], outUv = [], outOff = []
    const emit = (v) => {
      outPos.push(ox + v.lx, oy + v.ly, v.h + v.lz + lift)
      outOff.push(v.lz + lift)
      if (lin) for (let k = 0; k < v.c.length; k++) outCol.push(v.c[k])
      if (srcUv) for (let k = 0; k < v.uv.length; k++) outUv.push(v.uv[k])
    }
    const edgeErr = (a, b) => {
      const mx = (a.lx + b.lx) / 2, my = (a.ly + b.ly) / 2
      return Math.abs(heightOf(mx, my) - (a.h + b.h) / 2)
    }
    const MIN2 = DRAPE_MIN_EDGE * DRAPE_MIN_EDGE
    const MAX2 = DRAPE_MAX_EDGE * DRAPE_MAX_EDGE
    const stack = []
    const pushTri = (a, b, c, depth) => stack.push([a, b, c, depth])
    const idx = prim.indices ? accessor(buffer, prim.indices) : null
    const triCount = idx ? Math.floor(idx.length / 3) : Math.floor(count / 3)
    for (let t = 0; t < triCount; t++) {
      const i0 = idx ? idx[3 * t] : 3 * t
      const i1 = idx ? idx[3 * t + 1] : 3 * t + 1
      const i2 = idx ? idx[3 * t + 2] : 3 * t + 2
      stack.length = 0
      pushTri(makeVertex(i0), makeVertex(i1), makeVertex(i2), 0)
      while (stack.length) {
        const [a, b, c, depth] = stack.pop()
        const abx = a.lx - b.lx, aby = a.ly - b.ly
        const bcx = b.lx - c.lx, bcy = b.ly - c.ly
        const cax = c.lx - a.lx, cay = c.ly - a.ly
        const ab2 = abx * abx + aby * aby
        const bc2 = bcx * bcx + bcy * bcy
        const ca2 = cax * cax + cay * cay
        let longest = 0, max2 = ab2
        if (bc2 > max2) { longest = 1; max2 = bc2 }
        if (ca2 > max2) { longest = 2; max2 = ca2 }
        if (max2 <= MIN2 || depth >= DRAPE_MAX_DEPTH) {
          emit(a); emit(b); emit(c)
          continue
        }
        // While an edge is still over the length cap, split it without sampling errors: the
        // error checks cost up to 4 heightAt calls per node and most splits are cap-driven.
        let split = max2 > MAX2
        if (!split) {
          if (edgeErr(a, b) > DRAPE_TOL || edgeErr(b, c) > DRAPE_TOL || edgeErr(c, a) > DRAPE_TOL) {
            split = true
          } else {
            const cx = (a.lx + b.lx + c.lx) / 3, cy = (a.ly + b.ly + c.ly) / 3
            const cErr = Math.abs(heightOf(cx, cy) - (a.h + b.h + c.h) / 3)
            split = cErr > DRAPE_TOL
          }
        }
        if (!split) {
          emit(a); emit(b); emit(c)
          continue
        }
        // Always bisect the longest edge (Rivara): every level shrinks the longest edge by at
        // most ~0.866 (never below MIN_EDGE), so the depth is bounded and no sliver lineage can
        // keep splitting a short error edge forever.
        const v = [a, b, c]
        const o = v[(longest + 2) % 3]
        const m = mixVertex(v[longest], v[(longest + 1) % 3])
        pushTri(v[longest], m, o, depth + 1)
        pushTri(m, v[(longest + 1) % 3], o, depth + 1)
      }
    }
    const geom = new THREE.BufferGeometry()
    geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(outPos), 3))
    if (lin) geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(outCol), colSize, false))
    if (srcUv) geom.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(outUv), uvSize))
    return { geom, zOff: new Float32Array(outOff) }
  }

  // Decode one cell's meshes, drape every vertex onto the ground and collect instances.
  buildCell(a, cell) {
    const world = this.world
    const { manifest, buffer } = cell
    const origin = manifest.origin
    if (!Array.isArray(origin) || origin.length < 2) return false
    const [ox, oy] = a.geodeticToWorld(origin[1], origin[0], 0)
    const h0 = world.heightAt(ox, oy)
    if (h0 == null) return false

    const materialsByDef = new Map()
    const cellMats = []
    const cellGeoms = []
    const drape = []
    const built = []
    const definitions = new Map((manifest.materials || []).map((m) => [m.id, m]))

    const cleanup = () => {
      for (const g of cellGeoms) g.dispose()
      for (const m of cellMats) m.dispose()
    }

    const roadFallback = roadFallbackLayer(manifest)
    for (const meshDef of manifest.meshes || []) {
      const def = definitions.get(meshDef.material) || { id: meshDef.material }
      let groupName = meshDef.layer === 'roads'
        ? (roadFallback === 'roads' ? 'roads' : undefined)
        : LAYER_GROUP[meshDef.layer]
      // Water is its own switch: it stays on when the ground and parking overlay is hidden,
      // and the ground layer's pastel fills never draw over the rivers (mat_water is the
      // provider-neutral surface material of the scene backend).
      if (groupName === 'ground' && def.id === 'mat_water') groupName = 'water'
      if (!groupName) continue
      const target = this[groupName]
      let mat = materialsByDef.get(def.id)
      if (!mat) {
        mat = this.materialOf(def)
        materialsByDef.set(def.id, mat)
        cellMats.push(mat)
      }
      const lift = LIFT[meshDef.layer] ?? 0.1
      const surface = isSurfaceMaterial(def.id)
      for (const prim of meshDef.primitives || []) {
        const refPos = prim.attributes?.position
        if (!refPos) continue
        let geom, zOff
        if (surface) {
          // Flat 2GIS surfaces are unlit: split big triangles and drape them so the terrain
          // never pokes through the polygon interior (and keep colours linear, sRGB decoded).
          const builtPrim = this.drapeSurfacePrimitive(prim, buffer, ox, oy, lift, world, h0)
          geom = builtPrim.geom
          zOff = builtPrim.zOff
        } else {
          const src = accessor(buffer, refPos)
          const n = src.length / 3
          const pos = new Float32Array(src.length)
          zOff = new Float32Array(n)
          for (let i = 0; i < n; i++) {
            const lx = src[3 * i], ly = src[3 * i + 1], lz = src[3 * i + 2]
            const wx = ox + lx, wy = oy + ly
            const h = world.heightAt(wx, wy)
            pos[3 * i] = wx
            pos[3 * i + 1] = wy
            pos[3 * i + 2] = (h == null ? h0 : h) + lz + lift
            zOff[i] = lz + lift
          }
          geom = new THREE.BufferGeometry()
          geom.setAttribute('position', new THREE.BufferAttribute(pos, 3))
          if (prim.attributes?.normal) {
            const r = prim.attributes.normal
            geom.setAttribute('normal', new THREE.BufferAttribute(accessor(buffer, r), r.itemSize ?? 3))
          } else {
            geom.computeVertexNormals()
          }
          if (prim.attributes?.color) {
            const r = prim.attributes.color
            const srcColor = accessor(buffer, r)
            geom.setAttribute('color', new THREE.BufferAttribute(srcColor, r.itemSize ?? 4, !!r.normalized))
          }
          if (prim.attributes?.uv) {
            const r = prim.attributes.uv
            geom.setAttribute('uv', new THREE.BufferAttribute(accessor(buffer, r), r.itemSize ?? 2))
          }
          if (prim.indices) geom.setIndex(new THREE.BufferAttribute(accessor(buffer, prim.indices), 1))
        }
        drape.push({ geom, zOff, surface, lift })
        cellGeoms.push(geom)
        const mesh = new THREE.Mesh(geom, mat)
        mesh.name = `research ${meshDef.layer} ${meshDef.id}`
        mesh.renderOrder = groundOrder(def.id)
        mesh.userData = { layer: meshDef.layer, featureIds: !!prim.featureIds }
        built.push([target, mesh])
      }
    }

    for (const [target, mesh] of built) target.add(mesh)
    cell.meshes = built.map(([, mesh]) => mesh)
    cell.geometries = cellGeoms
    cell.materials = cellMats
    cell.drape = drape
    cell.holders = []
    cell.active = true
    cell.stale = false
    cell.probes = this.collectProbes(a, cell, world, h0)
    cell.blockRef = world.block || null
    cell.buildId = (cell.buildId || 0) + 1
    const buildId = cell.buildId

    // GLB instances from the backend: props/trees (layer props) and generated houses (instances).
    for (const inst of manifest.instances || []) {
      if (!inst?.model) continue
      const targetName = inst.layer === 'instances' ? 'buildings' : 'props'
      this.placeInstance(a, cell, inst, ox, oy, targetName, buildId)
    }
    return true
  }

  // Terrain heights at a few points across the cell: the cheap signature of the ground the
  // cell was draped onto. If any probe moves, the cell's meshes are rebuilt on the new terrain.
  collectProbes(a, cell, world, h0) {
    const out = []
    const push = (lat, lon) => {
      const [x, y] = a.geodeticToWorld(lat, lon, 0)
      const h = world.heightAt(x, y)
      out.push({ x, y, h: h == null ? h0 : h })
    }
    const bb = cell.manifest?.bbox
    if (Array.isArray(bb) && bb.length >= 4) {
      const [lon0, lat0, lon1, lat1] = bb
      const n = PROBE_GRID - 1
      for (let j = 0; j < PROBE_GRID; j++) {
        for (let i = 0; i < PROBE_GRID; i++) {
          push(lat0 + (lat1 - lat0) * (j / n), lon0 + (lon1 - lon0) * (i / n))
        }
      }
    } else {
      const o = cell.manifest?.origin
      if (Array.isArray(o) && o.length >= 2) push(o[1], o[0])
    }
    return out
  }

  placeInstance(a, cell, inst, ox, oy, targetName, buildId) {
    const p = inst.position || [0, 0, 0]
    const px = ox + (+p[0] || 0), py = oy + (+p[1] || 0), pz = +p[2] || 0
    this.loadModel(inst.model).then((proto) => {
      if (!proto || !cell.active || cell.buildId !== buildId || this.cells.get(cell.key) !== cell) return
      const h = this.world.heightAt(px, py)
      if (h == null) return
      const holder = new THREE.Group()
      holder.name = `research inst ${inst.model}`
      const clone = proto.clone(true)
      clone.rotation.x = Math.PI / 2            // glTF Y-up -> ENU Z-up (same as the research viewer)
      holder.add(clone)
      const zOff = pz + LIFT.props
      holder.position.set(px, py, h + zOff)
      holder.userData.researchDrape = { x: px, y: py, zOff }
      holder.rotation.z = inst.yaw || 0
      holder.scale.setScalar(inst.scale || 1)
      this[targetName].add(holder)
      cell.holders.push(holder)
    }).catch((e) => console.warn('research model', inst.model, e?.message || e))
  }

  // --- GLB models from the research server ---------------------------------------------------

  async modelUrl(id) {
    if (!this.atlasPromise) {
      this.atlasPromise = fetch(this.url('/api/models'), { cache: 'no-store' })
        .then((r) => (r.ok ? r.json() : { models: {} }))
        .then((d) => { this.atlas = d?.models || {} })
        .catch(() => { this.atlas = {} })
    }
    await this.atlasPromise
    const raw = this.atlas?.[id]?.url || `/api/glb/${encodeURIComponent(id)}.glb`
    return this.url(raw)
  }

  loadModel(id) {
    const key = `id:${id}`
    if (!this.modelCache.has(key)) {
      const p = this.modelUrl(id).then((url) => this.loadUrlModel(`url:${url}`, url))
      this.modelCache.set(key, p)
      p.catch(() => this.modelCache.delete(key))
    }
    return this.modelCache.get(key)
  }

  loadUrlModel(key, url) {
    if (!this.modelCache.has(key)) {
      const loader = new GLTFLoader()
      loader.setDRACOLoader(this.dracoLoader)
      const p = loader.loadAsync(url).then((gltf) => {
        const root = gltf.scene || gltf.scenes?.[0]
        if (!root) throw new Error(`empty model ${url}`)
        return root
      })
      this.modelCache.set(key, p)
      p.catch(() => this.modelCache.delete(key))
    }
    return this.modelCache.get(key)
  }

  // --- our built GLB houses (data/buildings) -------------------------------------------------

  removeBuiltHolders() {
    for (const b of this.built.values()) {
      if (b.holder) { b.holder.removeFromParent(); b.holder = null }
    }
    for (const o of [...this.buildings.children]) {
      if (o.name.startsWith('research building ')) o.removeFromParent()
    }
  }

  ensureBuilt(a, lat, lon) {
    if (!this.builtCatalog) {
      if (this.builtFetching || performance.now() < this.builtRetryAt) return
      this.builtFetching = true
      fetch(this.url('/api/built/models'), { cache: 'no-store' })
        .then((r) => (r.ok ? r.json() : { models: [] }))
        .then((d) => { this.builtCatalog = dedupeBuiltModels(Array.isArray(d?.models) ? d.models : []) })
        .catch(() => { this.builtRetryAt = performance.now() + 5000 })
        .finally(() => { this.builtFetching = false })
      return
    }
    const now = performance.now()
    const near = new Set()
    const toLoad = []
    const toPlace = []
    for (const entry of this.builtCatalog) {
      if (!entry || !Number.isFinite(entry.lat) || !Number.isFinite(entry.lon) || !entry.glb) continue
      const d = distM(lat, lon, entry.lat, entry.lon)
      if (d > BUILT_RANGE_M) continue
      near.add(entry.name)
      let b = this.built.get(entry.name)
      if (!b) { b = { entry, proto: null, loading: false, retryAt: 0, holder: null }; this.built.set(entry.name, b) }
      if (b.holder) continue
      if (b.proto) { toPlace.push([d, b]); continue }
      if (!b.loading && now >= b.retryAt) toLoad.push([d, b])
    }
    // Load nearest houses first, a couple at a time: one 20 MB church must not
    // stall the small houses next to the camera.
    let loading = 0
    for (const b of this.built.values()) if (b.loading) loading += 1
    toLoad.sort((p, q) => p[0] - q[0])
    for (const [, b] of toLoad) {
      if (loading >= BUILT_LOAD_CONCURRENCY) break
      loading += 1
      b.loading = true
      this.loadUrlModel(`built:${b.entry.name}`, this.url(b.entry.glb))
        .then((proto) => { b.proto = proto })
        .catch((e) => { b.retryAt = performance.now() + 5000; console.warn('research building', b.entry.name, e?.message || e) })
        .finally(() => { b.loading = false })
    }
    toPlace.sort((p, q) => p[0] - q[0])
    for (const [, b] of toPlace) {
      const entry = b.entry
      const [x, y] = a.geodeticToWorld(entry.lat, entry.lon, 0)
      const h = this.world.heightAt(x, y)
      if (h == null) continue
      const holder = new THREE.Group()
      holder.name = `research building ${entry.name}`
      const clone = b.proto.clone(true)
      clone.rotation.x = Math.PI / 2              // package frame: glTF x=E, y=U, z=-N
      holder.add(clone)
      holder.position.set(x, y, h + 0.03)
      holder.userData.researchDrape = { x, y, zOff: 0.03 }
      this.buildings.add(holder)
      b.holder = holder
    }
    for (const [name, b] of this.built) {
      if (near.has(name)) continue
      if (b.holder) { b.holder.removeFromParent(); b.holder = null }
      this.built.delete(name)
    }
  }
}
