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
  }
}
export class BufferGeometry {
  constructor() { this.attributes = {}; this.index = null; this.disposed = false }
  setAttribute(name, attr) { this.attributes[name] = attr; return this }
  setIndex(index) { this.index = index; return this }
  computeVertexNormals() { this.normalsComputed = true }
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
      layer: 'hd_roads',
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
  assert.equal(research.roads.children.length, 1)
  assert.equal(research.ground.children.length, 0)
  const mesh = research.roads.children[0]
  assert.match(mesh.name, /research hd_roads m0/)
  const got = Array.from(mesh.geometry.attributes.position.array)
  for (let i = 0; i < 3; i++) {
    const lx = positions[3 * i]
    const ly = positions[3 * i + 1]
    const lz = positions[3 * i + 2]
    const wx = ox + lx
    const wy = oy + ly
    assert.ok(Math.abs(got[3 * i] - wx) < 1e-4)
    assert.ok(Math.abs(got[3 * i + 1] - wy) < 1e-4)
    assert.ok(Math.abs(got[3 * i + 2] - (world.heightAt(wx, wy) + lz + 0.18)) < 1e-4)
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

test('buildCell: без hd_roads рисуется плоский слой roads, с hd_roads — нет', async () => {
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
  assert.equal(r1.roads.children.length, 1)
  assert.match(r1.roads.children[0].name, /research roads raw-roads/)
  assert.equal(r1.ground.children.length, 1)

  const r2 = new Research(world, makeRoot())
  const cell2 = {
    key: '16/1/1', z: 16, x: 1, y: 1, status: 'ready',
    manifest: { ...base, meshes: [mesh('hd', 'hd_roads'), mesh('raw-roads', 'roads')] },
    buffer: buf,
  }
  assert.equal(r2.buildCell(world.anchor, cell2), true)
  assert.equal(r2.roads.children.length, 1)
  assert.match(r2.roads.children[0].name, /research hd_roads hd/)
})
