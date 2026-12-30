// Pure numeric checks for the scene.cell raw-data loader helpers (no three.js/DOM).
// Run: node --test native/viewer/tests/research-scene.test.mjs
import test from 'node:test'
import assert from 'node:assert/strict'
import {
  accessor, builtDistM, cellKey, cellOf, dedupeBuiltModels, roadFallbackLayer, tileX, tileY,
} from '../web/research-scene.js'

test('cellOf: Сарапул (центр) попадает в z16-ячейку 16/42565/20309', () => {
  const c = cellOf(56.477, 53.817, 16)
  assert.equal(c.z, 16)
  assert.equal(c.x, 42565)
  assert.equal(c.y, 20309)
  assert.equal(cellKey(c.z, c.x, c.y), '16/42565/20309')
  // соседняя по долготе ячейка — ровно на единицу по x
  const lonEdge = (c.x + 1) * 360 / 2 ** 16 - 180
  const e = cellOf(56.477, lonEdge + 1e-6, 16)
  assert.equal(e.x, c.x + 1)
  assert.equal(e.y, c.y)
})

test('tileX/tileY: эллипсоидальный Меркатор и границы мира', () => {
  assert.ok(Math.abs(tileX(0, 0) - 0.5) < 1e-12)
  assert.ok(Math.abs(tileY(0, 0) - 0.5) < 1e-12)
  assert.equal(tileX(-180, 0), 0)
  assert.equal(tileX(180, 0), 1)
  assert.ok(tileY(60, 0) < 0.5)
  assert.ok(tileY(-60, 0) > 0.5)
})

test('roadFallbackLayer: hd_roads заменяет плоский слой roads, иначе фолбэк', () => {
  const cell = (...layers) => ({ meshes: layers.map((layer) => ({ layer })) })
  assert.equal(roadFallbackLayer(cell('hd_roads', 'roads', 'ground')), null)
  assert.equal(roadFallbackLayer(cell('roads', 'ground')), 'roads')
  assert.equal(roadFallbackLayer(cell('ground')), null)
  assert.equal(roadFallbackLayer(null), null)
})

test('dedupeBuiltModels: одна модель на дом, ручная важнее авто', () => {
  const lat = 56.474194
  const lon = 53.813133
  const models = [
    { name: 'yandex_1524522006', buildingId: 'yandex:1524522006', lat, lon, polygons: 23348, sizeBytes: 3650188, glb: '/a' },
    { name: 'yandex-1524522006-complex', buildingId: 'manual:yandex-1524522006-complex', lat, lon, sizeBytes: 14544380, glb: '/b' },
    { name: 'xxl-gorkogo-15a', buildingId: 'manual:xxl-gorkogo-15a', lat: 56.475518, lon: 53.815289, polygons: 21189, glb: '/c' },
    { name: 'xxl-scratch-step', buildingId: 'yandex:1524520955', lat: 56.475507, lon: 53.815223, polygons: 21224, glb: '/d' },
    { name: 'yandex_1524520955', buildingId: 'yandex:1524520955', lat: 56.475507, lon: 53.815223, polygons: 14233, glb: '/e' },
    { name: 'far-house', buildingId: 'yandex:1', lat: 56.4760, lon: 53.8170, polygons: 100, glb: '/f' },
    { name: 'broken', lat, lon },
  ]
  const got = dedupeBuiltModels(models)
  assert.deepEqual(got.map((e) => e.name).sort(), ['far-house', 'xxl-gorkogo-15a', 'yandex-1524522006-complex'])
  assert.ok(Math.abs(builtDistM(lat, lon, lat, lon)) < 1e-9)
  assert.ok(builtDistM(56.475518, 53.815289, 56.475507, 53.815223) < 10)
})

test('accessor: читает типизированные массивы и проверяет границы', () => {
  const bin = new ArrayBuffer(64)
  const f = new Float32Array(bin, 0, 6)
  f.set([1, -2, 3, 4.5, 6, 7])
  const u = new Uint32Array(bin, 24, 2)
  u.set([10, 20])
  const ref = { componentType: 'float32', byteOffset: 0, count: 2, itemSize: 3 }
  const arr = accessor(bin, ref)
  assert.ok(arr instanceof Float32Array)
  assert.deepEqual(Array.from(arr), [1, -2, 3, 4.5, 6, 7])

  assert.deepEqual(Array.from(accessor(bin, {
    componentType: 'uint32', byteOffset: 24, count: 2, itemSize: 1,
  })), [10, 20])

  assert.throws(() => accessor(bin, {
    componentType: 'float32', byteOffset: 60, count: 2, itemSize: 3,
  }), /outside scene\.bin/)
  assert.throws(() => accessor(bin, {
    componentType: 'float64', byteOffset: 0, count: 1, itemSize: 1,
  }), /unknown componentType/)
  assert.throws(() => accessor(bin, null), /missing accessor/)
})
