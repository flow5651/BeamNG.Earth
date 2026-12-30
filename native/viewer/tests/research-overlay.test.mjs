// Decode/build checks for the research overlay with a minimal three.js stub.
// Run: node --test native/viewer/tests/research-overlay.test.mjs
import test from 'node:test'
import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'

const THREE_STUB = `
export class Vector3 {
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z }
  set(x, y, z) { this.x = x; this.y = y; this.z = z; return this }
  setScalar(v) { this.x = v; this.y = v; this.z = v; return this }
}
export class Color {
  constructor() { this.r = 1; this.g = 1; this.b = 1 }
  setRGB(r, g, b) { this.r = r; this.g = g; this.b = b; return this }
  fromArray(a) { this.r = a[0]; this.g = a[1]; this.b = a[2]; return this }
}
export class Group {
  constructor() {
    this.name = ''
    this.children = []
    this.position = new Vector3()
    this.rotation = new Vector3()
    this.scale = new Vector3(1, 1, 1)
    this.userData = {}
  }
  add(o) { this.children.push(o); o.parent = this; return this }
  removeFromParent() {
    if (!this.parent) return this
    this.parent.children = this.parent.children.filter((c) => c !== this)
    this.parent = null
    return this
  }
}
export class BufferAttribute {
  constructor(array, itemSize, normalized = false) {
    this.array = array
    this.itemSize = itemSize
    this.normalized = normalized
    this.needsUpdate = false
  }
  get count() { return this.array.length / this.itemSize }
  getX(i) { return this.array[i * this.itemSize] }
  getY(i) { return this.array[i * this.itemSize + 1] }
  getZ(i) { return this.array[i * this.itemSize + 2] }
  setZ(i, v) { this.array[i * this.itemSize + 2] = v }
}
export class BufferGeometry {
  constructor() { this.attributes = {}; this.index = null; this.disposed = false }
  setAttribute(name, attr) { this.attributes[name] = attr; return this }
  getAttribute(name) { return this.attributes[name] }
  setIndex(index) { this.index = index; return this }
  computeVertexNormals() { this.normalsComputed = true }
  computeBoundingSphere() { this.boundingSphere = true }
  dispose() { this.disposed = true }
}
export class Mesh extends Group {
  constructor(geometry, material) {
    super()
    this.geometry = geometry
    this.material = material
  }
}
export class MeshStandardMaterial {
  constructor(opts = {}) {
    Object.assign(this, opts)
    this.color = new Color()
    this.emissive = new Color()
    this.map = null
    this.name = ''
    this.disposed = false
    this.isStandard = true
  }
  dispose() { this.disposed = true }
}
export class MeshBasicMaterial {
  constructor(opts = {}) {
    Object.assign(this, opts)
    this.color = new Color()
    this.map = null
    this.name = ''
    this.toneMapped = true
    this.disposed = false
    this.isBasic = true
  }
  dispose() { this.disposed = true }
}
export class TextureLoader {
  load(url) { return { isTexture: true, url, colorSpace: null, anisotropy: 0 } }
}
export const SRGBColorSpace = 'srgb'
export const DoubleSide = 2
export const FrontSide = 0
`

const GLTF_STUB = `
export class GLTFLoader {
  setDRACOLoader(loader) { this.dracoLoader = loader; return this }
  async loadAsync(url) { return { scene: { url } } }
}
`

const DRACO_STUB = `
export class DRACOLoader {
  setDecoderPath(path) { this.path = path; return this }
  setDecoderConfig(config) { this.config = config; return this }
}
`

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === 'three') return { url: 'stub:three', shortCircuit: true }
    if (specifier === 'three/addons/loaders/GLTFLoader.js') {
      return { url: 'stub:gltf', shortCircuit: true }
    }
    if (specifier === 'three/addons/loaders/DRACOLoader.js') {
      return { url: 'stub:draco', shortCircuit: true }
    }
    return nextResolve(specifier, context)
  },
  load(url, context, nextLoad) {
    if (url === 'stub:three') return { format: 'module', source: THREE_STUB, shortCircuit: true }
    if (url === 'stub:gltf') return { format: 'module', source: GLTF_STUB, shortCircuit: true }
    if (url === 'stub:draco') return { format: 'module', source: DRACO_STUB, shortCircuit: true }
    return nextLoad(url, context)
  },
})

const { Research } = await import('../web/research.js')
const { cellOf, cellKey } = await import('../web/research-scene.js')

const LAT0 = 56.477
const LON0 = 53.817
const KX = 111320 * Math.cos((LAT0 * Math.PI) / 180)
const KY = 111320

function makeWorld() {
  return {
    anchor: {
      lat: LAT0,
      lon: LON0,
      geodeticToWorld(lat, lon, z = 0) {
        return [(lon - LON0) * KX, (lat - LAT0) * KY, z]
      },
    },
    heightAt(x, y) { return 10 + x * 0.01 - y * 0.02 },
    lat: LAT0,
    lon: LON0,
  }
}

function makeRoot() {
  return {
    children: [],
    add(o) { this.children.push(o); return this },
  }
}

function posRef(count, byteOffset = 0) {
  return {
    buffer: 'scene.bin',
    byteOffset,
    componentType: 'float32',
    count,
    itemSize: 3,
  }
}

function makeBuffer(values) {
  const a = new Float32Array(values)
  return a.buffer.slice(0)
}

test('buildCell: вершины сцены драпируются на рельеф и получают подъём слоя', async () => {
  const world = makeWorld()
  const research = new Research(world, makeRoot())
  const lonO = LON0 + 0.0001
  const latO = LAT0 + 0.0001
  const origin = [lonO, latO]
  const [ox, oy] = world.anchor.geodeticToWorld(latO, lonO, 0)
  const positions = [1, 2, 3, -4, 5, 6, 7, -8, 9]
  const manifest = {
    contract: 'scene.cell/1.0',
    origin,
    materials: [{
      id: 'mat-hd',
      alphaTest: 0.4,
      baseColorFactor: [0.2, 0.3, 0.4],
      roughness: 0.7,
      baseColorMap: '/view/data/signs/x.png',
    }],
    meshes: [{
      id: 'm0',
      layer: 'ground',
      material: 'mat-hd',
      primitives: [{ attributes: { position: posRef(3) } }],
    }],
  }
  const cell = {
    key: '16/1/1', z: 16, x: 1, y: 1,
    status: 'ready', manifest, buffer: makeBuffer(positions),
  }
  assert.equal(research.buildCell(world.anchor, cell), true)
  assert.equal(cell.active, true)
  assert.equal(research.ground.children.length, 1)
  const mesh = research.ground.children[0]
  assert.match(mesh.name, /research ground m0/)
  const got = Array.from(mesh.geometry.attributes.position.array)
  for (let i = 0; i < 3; i++) {
    const lx = positions[3 * i]
    const ly = positions[3 * i + 1]
    const lz = positions[3 * i + 2]
    const wx = ox + lx
    const wy = oy + ly
    assert.ok(Math.abs(got[3 * i] - wx) < 1e-4)
    assert.ok(Math.abs(got[3 * i + 1] - wy) < 1e-4)
    assert.ok(Math.abs(got[3 * i + 2] - (world.heightAt(wx, wy) + lz + 0.10)) < 1e-4)
  }
  const mat = mesh.material
  assert.equal(mat.alphaTest, 0.4)
  assert.equal(mat.transparent, true)
  assert.deepEqual([mat.color.r, mat.color.g, mat.color.b], [0.2, 0.3, 0.4])
  assert.equal(mat.map.url, 'http://127.0.0.1:8787/view/data/signs/x.png')
  assert.equal(mat.map.colorSpace, 'srgb')
  assert.equal(mat.map.anisotropy, 4)
  assert.equal(mat.name, 'mat-hd')
})

test('buildCell: наши дороги (hd_roads/roads) не рисуются, их строит earthd', async () => {
  const world = makeWorld()
  const origin = [LON0, LAT0]
  const buf = makeBuffer([0, 0, 0, 1, 0, 0, 0, 1, 0])
  const base = {
    contract: 'scene.cell/1.0',
    origin,
    materials: [{ id: 'mat', baseColorFactor: [1, 1, 1] }],
  }
  const mesh = (id, layer) => ({
    id, layer, material: 'mat',
    primitives: [{ attributes: { position: posRef(3) } }],
  })

  const r1 = new Research(world, makeRoot())
  const cell1 = {
    key: '16/1/1', z: 16, x: 1, y: 1, status: 'ready',
    manifest: { ...base, meshes: [mesh('raw-roads', 'roads'), mesh('g', 'ground')] },
    buffer: buf,
  }
  assert.equal(r1.buildCell(world.anchor, cell1), true)
  assert.equal(r1.ground.children.length, 1)
  assert.match(r1.ground.children[0].name, /research ground g/)

  const r2 = new Research(world, makeRoot())
  const cell2 = {
    key: '16/1/1', z: 16, x: 1, y: 1, status: 'ready',
    manifest: { ...base, meshes: [mesh('hd', 'hd_roads'), mesh('raw-roads', 'roads')] },
    buffer: buf,
  }
  assert.equal(r2.buildCell(world.anchor, cell2), true)
  assert.equal(r2.ground.children.length, 0)
  assert.equal(r2.roads, undefined)
})

test('buildCell: markings go to ground and 2GIS surfaces use the unlit palette material', async () => {
  const world = makeWorld()
  const research = new Research(world, makeRoot())
  const origin = [LON0, LAT0]
  const buf = makeBuffer([0, 0, 0, 1, 0, 0, 0, 1, 0])
  const cell = {
    key: '16/1/1', z: 16, x: 1, y: 1, status: 'ready',
    manifest: {
      contract: 'scene.cell/1.0',
      origin,
      materials: [{ id: 'mat_marking' }, { id: 'mat_asphalt' }, { id: 'mat_sign_frame' }],
      meshes: [
        { id: 'm-mark', layer: 'markings', material: 'mat_marking', primitives: [{ attributes: { position: posRef(3) } }] },
        { id: 'm-ground', layer: 'ground', material: 'mat_asphalt', primitives: [{ attributes: { position: posRef(3) } }] },
        { id: 'm-sign', layer: 'signs', material: 'mat_sign_frame', primitives: [{ attributes: { position: posRef(3) } }] },
      ],
    },
    buffer: buf,
  }
  assert.equal(research.buildCell(world.anchor, cell), true)
  assert.equal(research.ground.children.length, 2)
  const marking = research.ground.children.find((m) => /markings m-mark/.test(m.name))
  assert.ok(marking)
  assert.equal(marking.material.isBasic, true)
  assert.equal(marking.material.toneMapped, false)
  assert.equal(marking.material.depthWrite, false)
  assert.equal(marking.renderOrder, 20)
  const ground = research.ground.children.find((m) => /ground m-ground/.test(m.name))
  assert.equal(ground.material.isBasic, true)
  assert.equal(ground.material.toneMapped, false)
  assert.equal(ground.material.depthWrite, false)
  assert.equal(ground.renderOrder, 14)
  const sign = research.signs.children[0]
  assert.equal(sign.material.isStandard, true)
})

test('buildCell: ground overlays draw in 2GIS stacking order without depth writes', async () => {
  const world = makeWorld()
  const research = new Research(world, makeRoot())
  const buf = makeBuffer([0, 0, 0, 1, 0, 0, 0, 1, 0])
  const ids = ['mat_ground', 'mat_park', 'mat_paving', 'mat_asphalt', 'mat_playground', 'mat_water', 'mat_marking']
  const cell = {
    key: '16/1/1', z: 16, x: 1, y: 1, status: 'ready',
    manifest: {
      contract: 'scene.cell/1.0',
      origin: [LON0, LAT0],
      materials: ids.map((id) => ({ id })),
      meshes: ids.map((id, i) => ({
        id: `m${i}`, layer: 'ground', material: id,
        primitives: [{ attributes: { position: posRef(3) } }],
      })),
    },
    buffer: buf,
  }
  assert.equal(research.buildCell(world.anchor, cell), true)
  const byName = new Map([...research.ground.children, ...research.water.children]
    .map((m) => [m.material.name, m]))
  for (const id of ids) {
    assert.equal(byName.get(id).material.depthWrite, false, id)
  }
  const order = (id) => byName.get(id).renderOrder
  assert.ok(order('mat_ground') < order('mat_park'))
  assert.ok(order('mat_park') < order('mat_paving'))
  assert.ok(order('mat_paving') < order('mat_asphalt'))
  assert.ok(order('mat_asphalt') < order('mat_playground'))
  assert.ok(order('mat_playground') < order('mat_water'))
  assert.ok(order('mat_water') < order('mat_marking'))
})

test('buildCell: big surface polygons are split and draped so the relief cannot poke through', async () => {
  const world = makeWorld()
  world.heightAt = (x, y) => 10 + 0.003 * x * x + 0.002 * y * y
  const research = new Research(world, makeRoot())
  const origin = [LON0, LAT0]
  // One 200 x 200 m quad (two huge triangles) on a strongly curved hill.
  const positions = [
    -100, -100, 0, 100, -100, 0, 100, 100, 0,
    -100, -100, 0, 100, 100, 0, -100, 100, 0,
  ]
  const cell = {
    key: '16/1/1', z: 16, x: 1, y: 1, status: 'ready',
    manifest: {
      contract: 'scene.cell/1.0',
      origin,
      materials: [{ id: 'mat_paving' }],
      meshes: [{
        id: 'm-paving', layer: 'ground', material: 'mat_paving',
        primitives: [{ attributes: { position: posRef(6) } }],
      }],
    },
    buffer: makeBuffer(positions),
  }
  assert.equal(research.buildCell(world.anchor, cell), true)
  const mesh = research.ground.children[0]
  const pos = mesh.geometry.attributes.position
  assert.ok(pos.count > 18, 'the huge triangles must be subdivided')
  const arr = pos.array
  let maxEdge = 0, maxPoke = 0
  for (let t = 0; t < pos.count / 3; t++) {
    const a = [arr[9 * t], arr[9 * t + 1], arr[9 * t + 2]]
    const b = [arr[9 * t + 3], arr[9 * t + 4], arr[9 * t + 5]]
    const c = [arr[9 * t + 6], arr[9 * t + 7], arr[9 * t + 8]]
    maxEdge = Math.max(maxEdge, Math.hypot(a[0] - b[0], a[1] - b[1]), Math.hypot(b[0] - c[0], b[1] - c[1]), Math.hypot(c[0] - a[0], c[1] - a[1]))
    for (const [u, v, g] of [[1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]]) {
      const x = a[0] * u + b[0] * v + c[0] * g
      const y = a[1] * u + b[1] * v + c[1] * g
      const z = a[2] * u + b[2] * v + c[2] * g
      maxPoke = Math.max(maxPoke, world.heightAt(x, y) - z)
    }
  }
  assert.ok(maxEdge <= 26, `edges stay near the 24 m cap, got ${maxEdge}`)
  // + 0.10 m ground lift: the terrain may come within the 4 cm drape tolerance but never poke through.
  assert.ok(maxPoke < 0.10, `terrain poked ${maxPoke} m through the surface`)
})

test('redrape: new terrain heights move built meshes and instances without refetching', async () => {
  const world = makeWorld()
  let base = 10
  world.heightAt = (x, y) => base + x * 0.01 - y * 0.02
  const research = new Research(world, makeRoot())
  const origin = [LON0 + 0.0001, LAT0 + 0.0001]
  const positions = [1, 2, 3, -4, 5, 6, 7, -8, 9]
  const manifest = {
    contract: 'scene.cell/1.0',
    origin,
    materials: [{ id: 'mat-hd', roughness: 0.7 }],
    meshes: [{
      id: 'm0', layer: 'ground', material: 'mat-hd',
      primitives: [{ attributes: { position: posRef(3) } }],
    }],
  }
  const cell = {
    key: '16/1/1', z: 16, x: 1, y: 1, status: 'ready',
    manifest, buffer: makeBuffer(positions),
  }
  assert.equal(research.buildCell(world.anchor, cell), true)
  research.cells.set(cell.key, cell)
  const mesh = research.ground.children[0]
  const holder = {
    position: { x: 5, y: 6, z: 0 },
    userData: { researchDrape: { x: 5, y: 6, zOff: 0.06 } },
  }
  cell.holders.push(holder)

  base = 25
  research.redrape()

  assert.equal(research.ground.children[0], mesh)
  assert.equal(cell.active, true)
  assert.equal(cell.status, 'ready')
  assert.ok(cell.buffer)
  const got = mesh.geometry.attributes.position.array
  const [ox, oy] = world.anchor.geodeticToWorld(origin[1], origin[0], 0)
  for (let i = 0; i < 3; i++) {
    const wx = ox + positions[3 * i]
    const wy = oy + positions[3 * i + 1]
    assert.ok(Math.abs(got[3 * i + 2] - (world.heightAt(wx, wy) + positions[3 * i + 2] + 0.10)) < 1e-4)
  }
  assert.ok(Math.abs(holder.position.z - (world.heightAt(5, 6) + 0.06)) < 1e-4)
  assert.equal(mesh.geometry.attributes.position.needsUpdate, true)
  assert.equal(mesh.geometry.boundingSphere, true)
})

test('dirty update: a terrain change keeps the cell and buffer, then rebuilds from the cache', async () => {
  const world = makeWorld()
  let base = 10
  world.heightAt = (x, y) => base + x * 0.01 - y * 0.02
  world.block = { heights: null }
  world.farDone = { type: 'far_done' }
  world.lat = LAT0
  world.lon = LON0
  const research = new Research(world, makeRoot())
  research.builtCatalog = []
  const c = cellOf(LAT0, LON0, 16)
  const centerKey = cellKey(c.z, c.x, c.y)
  const origin = [LON0 + 0.0001, LAT0 + 0.0001]
  const positions = [0, 0, 0, 2, 0, 0, 0, 2, 0]
  const manifest = {
    contract: 'scene.cell/1.0',
    origin,
    materials: [{ id: 'mat-ground', roughness: 0.9 }],
    meshes: [{
      id: 'm0', layer: 'ground', material: 'mat-ground',
      primitives: [{ attributes: { position: posRef(3) } }],
    }],
  }
  const cell = {
    key: centerKey, z: c.z, x: c.x, y: c.y, status: 'ready',
    manifest, buffer: makeBuffer(positions),
  }
  assert.equal(research.buildCell(world.anchor, cell), true)
  research.cells.set(centerKey, cell)
  research.wanted = new Set()
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const key = cellKey(c.z, c.x + dx, c.y + dy)
      research.wanted.add(key)
      if (key !== centerKey) research.cells.set(key, { key, status: 'loading' })
    }
  }
  research.builtFor = world.anchor
  research.centerKey = centerKey
  research.dirty = true
  const mesh = research.ground.children[0]
  const buffer = cell.buffer
  const firstBuildId = cell.buildId

  base = 30
  research.update()

  assert.equal(research.dirty, false)
  assert.equal(research.cells.get(centerKey), cell)
  assert.equal(cell.status, 'ready')
  assert.equal(cell.buffer, buffer)
  assert.equal(cell.active, true)
  assert.equal(cell.stale, true)
  assert.equal(research.ground.children[0], mesh, 'the old mesh stays until the deferred rebuild')
  assert.ok(research.rebuildAt > performance.now())

  research.rebuildAt = performance.now() - 1
  research.update()
  assert.equal(research.cells.get(centerKey), cell)
  assert.equal(cell.status, 'ready')
  assert.equal(cell.buffer, buffer)
  assert.equal(cell.active, true)
  assert.equal(cell.stale, false)
  assert.ok(cell.buildId > firstBuildId)
  assert.ok(research.ground.children[0].geometry.attributes.position.array[2] > 29)
})

test('dirty update: terrain that stops fitting the old subdivision is rebuilt from the cached buffer', async () => {
  const world = makeWorld()
  let curved = false
  world.heightAt = (x, y) => curved ? 10 + 0.002 * x * x + 0.0015 * y * y : 10 + 0.01 * x - 0.02 * y
  world.block = { heights: null }
  world.farDone = { type: 'far_done' }
  world.lat = LAT0
  world.lon = LON0
  const research = new Research(world, makeRoot())
  research.builtCatalog = []
  const c = cellOf(LAT0, LON0, 16)
  const centerKey = cellKey(c.z, c.x, c.y)
  const origin = [LON0, LAT0]
  const dLat = 100 / KY, dLon = 100 / KX
  const bbox = [LON0 - dLon, LAT0 - dLat, LON0 + dLon, LAT0 + dLat]
  const positions = [
    -100, -100, 0, 100, -100, 0, 100, 100, 0,
    -100, -100, 0, 100, 100, 0, -100, 100, 0,
  ]
  const manifest = {
    contract: 'scene.cell/1.0',
    origin,
    bbox,
    materials: [{ id: 'mat_paving' }],
    meshes: [{
      id: 'm0', layer: 'ground', material: 'mat_paving',
      primitives: [{ attributes: { position: posRef(6) } }],
    }],
  }
  const cell = {
    key: centerKey, z: c.z, x: c.x, y: c.y, status: 'ready',
    manifest, buffer: makeBuffer(positions),
  }
  assert.equal(research.buildCell(world.anchor, cell), true)
  research.cells.set(centerKey, cell)
  research.wanted = new Set([centerKey])
  research.builtFor = world.anchor
  research.centerKey = centerKey
  const oldMesh = research.ground.children[0]
  const firstBuildId = cell.buildId

  curved = true
  research.dirty = true
  research.update()
  assert.equal(cell.active, true)
  assert.equal(cell.stale, true)
  assert.equal(research.ground.children[0], oldMesh, 'the old mesh stays until the deferred rebuild')
  assert.ok(research.rebuildAt > performance.now(), 'the rebuild is debounced while terrain may still stream')

  research.rebuildAt = performance.now() - 1
  research.update()
  assert.equal(cell.active, true)
  assert.ok(cell.buildId > firstBuildId, 'the cell was rebuilt from the cached buffer')
  assert.notEqual(research.ground.children[0], oldMesh)
  assert.equal(research.ground.children[0], research.ground.children[0])
  const pos = research.ground.children[0].geometry.attributes.position
  let maxPoke = 0
  for (let t = 0; t < pos.count / 3; t++) {
    const x = (pos.getX(3 * t) + pos.getX(3 * t + 1) + pos.getX(3 * t + 2)) / 3
    const y = (pos.getY(3 * t) + pos.getY(3 * t + 1) + pos.getY(3 * t + 2)) / 3
    const z = (pos.getZ(3 * t) + pos.getZ(3 * t + 1) + pos.getZ(3 * t + 2)) / 3
    maxPoke = Math.max(maxPoke, world.heightAt(x, y) - z)
  }
  assert.ok(maxPoke < 0.10, `terrain poked ${maxPoke} m through the rebuilt surface`)
})
