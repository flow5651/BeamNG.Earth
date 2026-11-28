// The research overlay: the beamng project's own model at one place — HD road centrelines, road signs
// detected in panoramas (plates from the project's SVGs) and poles/lamps from panoramas. Local dev data
// only (/research/bundle.json, git-excluded), drawn in the current anchor's world like osm.js does.
// Toggles: the panel's Research group; the data is not part of the game and never sent to earthd.
import * as THREE from 'three'

const URL = '/research/bundle.json'
const ROAD_LIFT = 0.18
const MAX_RANGE_M = 40000          // the bundle is a small place: elsewhere there is nothing to draw
const ROAD_COLORS = {
  1: 0xe0457b, 2: 0xf08a3c, 3: 0xf2c94c, 4: 0xa6d94f, 5: 0x54c784, 6: 0xb9c2cc, 7: 0xd8dde3, 8: 0xc2cad2,
}
const roadColor = c => ROAD_COLORS[c] ?? 0xb0b8c0

const textureLoader = new THREE.TextureLoader()
const textures = new Map()         // img -> THREE.Texture (shared across rebuilds)

function textureOf(img) {
  let t = textures.get(img)
  if (!t) {
    t = textureLoader.load(`/research/signs/${encodeURIComponent(img)}`)
    t.colorSpace = THREE.SRGBColorSpace
    t.anisotropy = 4
    textures.set(img, t)
  }
  return t
}

// merge helpers: the overlay is one mesh per material, not one per object (thousands of them)
function merged() {
  const pos = [], uv = [], idx = []
  return {
    pos, uv, idx,
    quad(a, b, c, d, u0 = 0, v0 = 0, u1 = 1, v1 = 1) {
      const i = pos.length / 3
      pos.push(...a, ...b, ...c, ...d)
      uv.push(u0, v0, u1, v0, u1, v1, u0, v1)
      idx.push(i, i + 1, i + 2, i, i + 2, i + 3)
    },
    geometry() {
      const g = new THREE.BufferGeometry()
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
      if (uv.length) g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2))
      g.setIndex(idx)
      g.computeVertexNormals()
      return g
    },
  }
}

export class Research {
  constructor(world, root) {
    this.world = world
    this.data = null
    this.error = ''
    this.builtFor = null
    this.dirty = false
    this.group = new THREE.Group()
    this.group.name = 'research'
    this.roads = new THREE.Group()
    this.signs = new THREE.Group()
    this.poles = new THREE.Group()
    for (const g of [this.roads, this.signs, this.poles]) this.group.add(g)
    this.roads.name = 'research:roads'
    this.signs.name = 'research:signs'
    this.poles.name = 'research:poles'
    root.add(this.group)
    this.load()
  }

  async load() {
    try {
      const r = await fetch(URL, { cache: 'no-cache' })
      if (!r.ok) { this.error = `${r.status} ${r.statusText}`; return }
      this.data = await r.json()
      this.dirty = true
      this.world.emit?.('research', this.data.counts)
      console.info('research overlay:', this.data.counts)
    } catch (e) {
      this.error = String(e)
      console.warn('research overlay: no data:', e)
    }
  }

  markDirty() { this.dirty = true }

  // called from the frame loop (a quarter second at a time): builds once the anchor (and its ground) is here
  update() {
    if (!this.data) return
    const a = this.world.anchor
    if (!a) return
    if (!this.dirty && this.builtFor === a) return
    if (!this.world.block && !this.world.farDone) return     // no heights yet: wait for the first ground
    this.build(a)
  }

  build(a) {
    const data = this.data
    const [cx, cy] = a.geodeticToWorld(data.center[0], data.center[1], 0)
    if (Math.hypot(cx, cy) > MAX_RANGE_M) {                  // a place far from the bundle: nothing to draw
      this.clear()
      this.builtFor = a
      this.dirty = false
      return
    }
    this.clear()
    this.buildRoads(a, data.roads)
    this.buildJunctions(a, data.junctions || [])
    this.buildSigns(a, data.signs)
    this.buildPoles(a, data.poles)
    this.builtFor = a
    this.dirty = false
  }

  clear() {
    for (const g of [this.roads, this.signs, this.poles]) {
      for (const o of [...g.children]) {
        o.removeFromParent()
        o.geometry?.dispose()
        o.material?.dispose()
      }
    }
  }

  ground(x, y) {
    const h = this.world.heightAt(x, y)
    return h == null ? null : h
  }

  // --- HD road centrelines: a ribbon per road, the model's width, altitude from the ground under
  // it; a road above ground (max_zlev > 0) spans as a bridge deck instead (see deckOver) ---
  buildRoads(a, roads) {
    const world = this.world
    const pos = [], col = [], idx = []
    const c = new THREE.Color()
    for (const r of roads) {
      const p = r.pts.map(([lon, lat]) => {
        const [x, y] = a.geodeticToWorld(lat, lon, 0)
        const z = world.heightAt(x, y)
        return z == null ? null : [x, y, z]
      })
      if (p.some(v => !v)) continue                        // partly outside the ground we have: next build
      // Мост/эстакада (max_zlev > 0): дека идёт прямой между землёй на концах, а
      // не ползёт по рельефу — иначе над рекой/оврагом лента проваливается вниз.
      if (+r.max_zlev > 0) deckOver(p)
      for (const q of p) q[2] += ROAD_LIFT
      const w = Math.max(1, +r.width || 3.5) / 2
      const base = pos.length / 3
      c.setHex(roadColor(r.cls))
      for (let i = 0; i < p.length; i++) {
        const q = p[i]
        const p0 = p[Math.max(0, i - 1)], p1 = p[Math.min(p.length - 1, i + 1)]
        let tx = p1[0] - p0[0], ty = p1[1] - p0[1]
        const len = Math.hypot(tx, ty) || 1
        tx /= len; ty /= len
        const nx = -ty, ny = tx                             // left of the direction of travel
        pos.push(q[0] + nx * w, q[1] + ny * w, q[2], q[0] - nx * w, q[1] - ny * w, q[2])
        col.push(c.r, c.g, c.b, c.r, c.g, c.b)
      }
      for (let i = 0; i + 1 < p.length; i++) {
        const k = base + i * 2
        idx.push(k, k + 1, k + 3, k, k + 3, k + 2)
      }
    }
    if (!idx.length) return
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
    g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3))
    g.setIndex(idx)
    const m = new THREE.MeshBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0.6, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
    })
    const mesh = new THREE.Mesh(g, m)
    mesh.name = 'research roads'
    mesh.renderOrder = 4
    this.roads.add(mesh)
  }

  // --- junctions: the model trims every road at its mouth, so the asphalt would show a hole
  // where the mouths meet. Its `cuts` (the twin `.json`) give each road's mouth line; their
  // points, ordered round the node, bound the junction, and a fan stitched from the node fills
  // it. The fill sits a hair under the ribbons and earlier in the render order, so seams do not
  // z-fight; junction mouths on a slope follow the ground under each point ---
  buildJunctions(a, junctions) {
    const world = this.world
    const pos = [], col = [], idx = []
    const c = new THREE.Color()
    for (const j of junctions) {
      const [jx, jy] = a.geodeticToWorld(j.point[0], j.point[1], 0)
      const zj = world.heightAt(jx, jy)
      if (zj == null) continue
      const mouths = []
      for (const m of j.mouths || []) {
        for (const [lat, lon] of [[m[0], m[1]], [m[2], m[3]]]) {
          const [x, y] = a.geodeticToWorld(lat, lon, 0)
          if (!mouths.some((q) => Math.hypot(q[0] - x, q[1] - y) < 0.2)) mouths.push([x, y])
        }
      }
      if (mouths.length < 3) continue                 // degenerate mouth: no area to fill
      mouths.sort((p, q) => Math.atan2(p[1] - jy, p[0] - jx) - Math.atan2(q[1] - jy, q[0] - jx))
      c.setHex(roadColor(j.cls))                      // the fill takes its main arm's class colour
      const base = pos.length / 3
      pos.push(jx, jy, zj + ROAD_LIFT - 0.02)
      col.push(c.r, c.g, c.b)
      for (const m of mouths) {
        const z = world.heightAt(m[0], m[1])
        pos.push(m[0], m[1], (z == null ? zj : z) + ROAD_LIFT - 0.02)
        col.push(c.r, c.g, c.b)
      }
      for (let i = 0; i < mouths.length; i++) {
        idx.push(base, base + 1 + i, base + 1 + ((i + 1) % mouths.length))
      }
    }
    if (!idx.length) return
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
    g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3))
    g.setIndex(idx)
    const m = new THREE.MeshBasicMaterial({
      vertexColors: true, transparent: true, opacity: 0.6, side: THREE.DoubleSide,
      depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
    })
    const mesh = new THREE.Mesh(g, m)
    mesh.name = 'research junctions'
    mesh.renderOrder = 3
    this.roads.add(mesh)
  }

  // --- signs: one merged plate per image (the SVG), a merged post for all of them ---
  buildSigns(a, signs) {
    const byImage = new Map()                            // img -> merged plate geometry
    const posts = merged()
    const d = new THREE.Vector3(), n = new THREE.Vector3(), up = new THREE.Vector3(0, 0, 1)
    const center = new THREE.Vector3()
    for (const s of signs) {
      if (!s.img) continue
      const [x, y] = a.geodeticToWorld(s.lat, s.lon, 0)
      const z = this.ground(x, y)
      if (z == null) continue
      const yaw = (s.yaw || 0) * Math.PI / 180
      n.set(Math.sin(yaw), Math.cos(yaw), 0)             // the plate's normal: the azimuth it faces
      d.set(Math.cos(yaw), -Math.sin(yaw), 0)            // the plate's own right-hand side
      const w = Math.max(0.2, +s.w || 0.7), hh = Math.max(0.2, +s.hh || 0.7)
      const h = Math.max(hh / 2 + 0.4, +s.h || 2)
      center.set(x, y, z + h)
      // corners, with u to the viewer's right (the plate faces n, so its right is -d)
      const left = center.clone().addScaledVector(d, w / 2)
      const right = center.clone().addScaledVector(d, -w / 2)
      const lo = center.clone().addScaledVector(up, -hh / 2)
      const hi = center.clone().addScaledVector(up, hh / 2)
      const q = mergedFor(byImage, s.img)
      q.quad(
        [left.x, left.y, lo.z], [right.x, right.y, lo.z], [right.x, right.y, hi.z], [left.x, left.y, hi.z],
        0, 0, 1, 1)
      // the post from the ground to the plate's lower edge (a thin square prism, cheap to merge)
      const pr = 0.045, top = z + h - hh / 2
      posts.quad([x - pr, y - pr, z], [x + pr, y - pr, z], [x + pr, y - pr, top], [x - pr, y - pr, top])
      posts.quad([x + pr, y + pr, z], [x - pr, y + pr, z], [x - pr, y + pr, top], [x + pr, y + pr, top])
      posts.quad([x + pr, y - pr, z], [x + pr, y + pr, z], [x + pr, y + pr, top], [x + pr, y - pr, top])
      posts.quad([x - pr, y + pr, z], [x - pr, y - pr, z], [x - pr, y - pr, top], [x - pr, y + pr, top])
    }
    const postMat = new THREE.MeshLambertMaterial({ color: 0x8d949d })
    if (posts.idx.length) {
      const mesh = new THREE.Mesh(posts.geometry(), postMat)
      mesh.name = 'research sign posts'
      this.signs.add(mesh)
    } else postMat.dispose()
    for (const [img, q] of byImage) {
      if (!q.idx.length) continue
      const mat = new THREE.MeshBasicMaterial({
        map: textureOf(img), transparent: true, alphaTest: 0.08, side: THREE.DoubleSide, depthWrite: true,
      })
      const mesh = new THREE.Mesh(q.geometry(), mat)
      mesh.name = `research signs ${img}`
      this.signs.add(mesh)
    }
  }

  // --- poles: a merged cylinder set (lamps and utility poles with their heads) ---
  buildPoles(a, poles) {
    const q = merged(), head = merged()
    for (const p of poles) {
      const [x, y] = a.geodeticToWorld(p.lat, p.lon, 0)
      const z = this.ground(x, y)
      if (z == null) continue
      const h = Math.max(2, +p.height || 9)
      cylinder(q, x, y, z, h, 0.1)
      if (p.kind === 'lamp') head.quad([x - 0.3, y - 0.09, z + h], [x + 0.3, y - 0.09, z + h],
        [x + 0.3, y - 0.09, z + h + 0.16], [x - 0.3, y - 0.09, z + h + 0.16])
      else if (p.kind === 'utility') {
        const arm = 0.7
        head.quad([x - arm, y - 0.06, z + h - 0.5], [x + arm, y - 0.06, z + h - 0.5],
          [x + arm, y - 0.06, z + h - 0.36], [x - arm, y - 0.06, z + h - 0.36])
      }
    }
    if (q.idx.length) {
      const m = new THREE.MeshLambertMaterial({ color: 0x7d838b })
      const mesh = new THREE.Mesh(q.geometry(), m)
      mesh.name = 'research poles'
      this.poles.add(mesh)
    }
    if (head.idx.length) {
      const m = new THREE.MeshBasicMaterial({ color: 0x3b4048, side: THREE.DoubleSide })
      const mesh = new THREE.Mesh(head.geometry(), m)
      mesh.name = 'research pole heads'
      this.poles.add(mesh)
    }
  }
}

function mergedFor(map, key) {
  let q = map.get(key)
  if (!q) { q = merged(); map.set(key, q) }
  return q
}

// Мост: высоту деки задаём прямой между берегами (землёй на концах полотна),
// но ниже рельефа не опускаем — подходы и берега остаются на земле. Дека
// рисуется той же лентой, что и дорога, только над руслом/оврагом.
function deckOver(p) {
  const n = p.length
  if (n < 2) return
  const z0 = p[0][2], z1 = p[n - 1][2]
  for (let i = 0; i < n; i++) {
    const deck = z0 + (z1 - z0) * (i / (n - 1))
    if (deck > p[i][2]) p[i][2] = deck
  }
}

// a vertical cylinder of radius r, from z to z + h, as 6 quads (merged, no THREE.CylinderGeometry copies)
function cylinder(q, x, y, z, h, r) {
  const N = 6
  for (let i = 0; i < N; i++) {
    const a0 = (i / N) * Math.PI * 2, a1 = ((i + 1) / N) * Math.PI * 2
    const x0 = x + Math.cos(a0) * r, y0 = y + Math.sin(a0) * r
    const x1 = x + Math.cos(a1) * r, y1 = y + Math.sin(a1) * r
    q.quad([x0, y0, z], [x1, y1, z], [x1, y1, z + h], [x0, y0, z + h])
  }
}