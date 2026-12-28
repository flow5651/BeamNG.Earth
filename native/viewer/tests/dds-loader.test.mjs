// DDSLoader: DXGI BC1 (what earthd's far tiles ship) parses; unsupported formats stay empty
// so world.js loadTexture rejects them instead of letting three.js throw while uploading.
// Run: node --test native/viewer/tests/dds-loader.test.mjs
import test from 'node:test'
import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { pathToFileURL } from 'node:url'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

const here = path.dirname(fileURLToPath(import.meta.url))
const threeUrl = pathToFileURL(path.resolve(here, '../web/vendor/three.module.min.js')).href
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === 'three') return { url: threeUrl, shortCircuit: true }
    return nextResolve(specifier, context)
  },
})

const THREE = await import(threeUrl)
const { DDSLoader } = await import('../web/vendor/DDSLoader.js')

function makeDds(dxgiFormat, width = 4, height = 4) {
  const bytes = new Uint8Array(148 + 8)
  const u32 = new Uint32Array(bytes.buffer)
  bytes.set(Buffer.from('DDS '), 0)
  u32[1] = 124                    // header size
  u32[2] = 0x1000 | 0x20000       // caps + mipmap count
  u32[3] = height
  u32[4] = width
  u32[7] = 1                      // mipmap count
  u32[21] = 0x30315844            // 'DX10'
  u32[32] = dxgiFormat            // extended header: DXGI format
  bytes.fill(0xff, 148)
  return bytes.buffer
}

test('DDSLoader parses DXGI 72 (BC1 sRGB) used by earthd far tiles', () => {
  const dds = new DDSLoader().parse(makeDds(72), true)
  assert.equal(dds.format, THREE.RGB_S3TC_DXT1_Format)
  assert.equal(dds.width, 4)
  assert.equal(dds.height, 4)
  assert.equal(dds.mipmaps.length, 1)
  assert.equal(dds.mipmaps[0].width, 4)
  assert.equal(dds.mipmaps[0].height, 4)
})

test('DDSLoader leaves an unsupported DXGI format empty (caller rejects it)', () => {
  const dds = new DDSLoader().parse(makeDds(999), true)
  assert.equal(dds.format, null)
  assert.equal(dds.mipmaps.length, 0)
})
