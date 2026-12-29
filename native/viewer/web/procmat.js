// Procedural stand-ins for the game's stock building textures (the mod's bne_bld_* materials reference
// /assets/materials/... from BeamNG.drive): without a game folder the viewer still draws ordinary
// buildings with windows, roofs, brick, stone and panels instead of flat white boxes.
//
// The sheets follow the UV layout of server/buildings.py: TILE_PX_M = 12 m per 1024 px, four 256 px
// floor bands (0: tall windows on plaster, 1: square windows on panels, 2: sash windows on plaster,
// 3: sash windows on red brick), and the shopfront / curtain-wall sheets of bne_bld_shop / bne_bld_office.
// Textures are not flipped (v runs down the image), matching textures.js and the shapes' UVs.
import * as THREE from 'three'

const cache = new Map()

function rng(seed) {
  let s = seed >>> 0
  return () => {
    s = (s + 0x6d2b79f5) >>> 0
    let t = s
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function makeTex(key, w, h, draw) {
  if (typeof document === 'undefined') return null
  let t = cache.get(key)
  if (t) return t
  const cv = document.createElement('canvas')
  cv.width = w; cv.height = h
  const ctx = cv.getContext('2d')
  draw(ctx, w, h)
  t = new THREE.CanvasTexture(cv)
  t.flipY = false
  t.wrapS = t.wrapT = THREE.RepeatWrapping
  t.colorSpace = THREE.SRGBColorSpace
  t.anisotropy = 8
  t.minFilter = THREE.LinearMipmapLinearFilter
  t.magFilter = THREE.LinearFilter
  t.generateMipmaps = true
  t.name = `proc:${key}`
  t.needsUpdate = true
  cache.set(key, t)
  return t
}

// per-pixel fill with a little grain so a flat tint does not look like paper
function grain(ctx, x, y, w, h, r, g, b, amp, seed) {
  const img = ctx.createImageData(w, h)
  const d = img.data
  const rand = rng(seed)
  for (let i = 0, n = w * h; i < n; i++) {
    const k = (rand() - 0.5) * 2 * amp
    d[i * 4] = Math.max(0, Math.min(255, r + k))
    d[i * 4 + 1] = Math.max(0, Math.min(255, g + k))
    d[i * 4 + 2] = Math.max(0, Math.min(255, b + k))
    d[i * 4 + 3] = 255
  }
  ctx.putImageData(img, x, y)
}

function windowPane(ctx, x, y, w, h, o = {}) {
  const frame = o.frame || '#dedbd2'
  const fb = o.border != null ? o.border : Math.max(3, Math.round(Math.min(w, h) * 0.065))
  if (o.sill !== false) {
    ctx.fillStyle = 'rgba(35, 32, 28, 0.28)'
    ctx.fillRect(x - 2, y + h, w + 4, Math.max(3, Math.round(h * 0.035)))
  }
  ctx.fillStyle = frame
  ctx.fillRect(x, y, w, h)
  const g = ctx.createLinearGradient(x, y, x + w * 0.35, y + h)
  g.addColorStop(0, o.glassTop || '#5c7282')
  g.addColorStop(0.5, o.glass || '#3a4a56')
  g.addColorStop(1, o.glassBot || '#28343d')
  ctx.fillStyle = g
  ctx.fillRect(x + fb, y + fb, w - 2 * fb, h - 2 * fb)
  // a light sky reflection in the upper part of the glass
  ctx.fillStyle = 'rgba(190, 210, 220, 0.16)'
  ctx.fillRect(x + fb, y + fb, w - 2 * fb, Math.max(2, Math.round((h - 2 * fb) * 0.28)))
  const cols = o.cols || 2, rows = o.rows || 2
  ctx.fillStyle = frame
  const mw = Math.max(2, Math.round(w * 0.028)), mh = Math.max(2, Math.round(h * 0.024))
  for (let c = 1; c < cols; c++) ctx.fillRect(Math.round(x + (w * c) / cols - mw / 2), y + fb, mw, h - 2 * fb)
  for (let r = 1; r < rows; r++) ctx.fillRect(x + fb, Math.round(y + (h * r) / rows - mh / 2), w - 2 * fb, mh)
  if (o.curtain) {
    // a few curtains / blinds drawn at the top of some windows (town houses, offices)
    ctx.fillStyle = 'rgba(226, 221, 208, 0.45)'
    ctx.fillRect(x + fb, y + fb, w - 2 * fb, Math.round((h - 2 * fb) * o.curtain))
  }
}

// --- facades -------------------------------------------------------------------------------------------------------
function facadeSheet() {
  return makeTex('bne_bld_facade', 1024, 1024, ctx => {
    // band 0: tall windows on plaster, 3 bays of 4 m
    grain(ctx, 0, 0, 1024, 256, 228, 224, 215, 7, 101)
    for (let b = 0; b < 3; b++) {
      const bay = 1024 / 3, cx = bay * (b + 0.5)
      windowPane(ctx, Math.round(cx - 64), 28, 128, 188, { cols: 2, rows: 3, curtain: 0.12 })
    }
    // band 1: square windows on concrete panels, 4 bays of 3 m
    grain(ctx, 0, 256, 1024, 256, 204, 204, 199, 6, 102)
    ctx.fillStyle = 'rgba(55, 55, 55, 0.22)'
    ctx.fillRect(0, 256, 1024, 4); ctx.fillRect(0, 380, 1024, 3)
    for (let b = 0; b < 4; b++) {
      const bay = 256, cx = bay * (b + 0.5)
      windowPane(ctx, Math.round(cx - 66), 256 + 48, 132, 132, { cols: 2, rows: 2, curtain: 0.2 })
    }
    // band 2: sash windows on plaster, 5 bays of 2.4 m (bays 1 and 4 stay plain: the sheet's "open" bays)
    grain(ctx, 0, 512, 1024, 256, 229, 226, 218, 7, 103)
    // (the sheet's darkened base / plinth strips under each band)
    ctx.fillStyle = 'rgba(70, 66, 58, 0.16)'
    ctx.fillRect(0, 748, 1024, 20)
    for (const b of [0, 2, 3]) {
      const bay = 1024 / 5, cx = bay * (b + 0.5)
      // WIN_UV of server/buildings.py: bay 0, x 53..154, local y 45..238 (sash + sill)
      windowPane(ctx, Math.round(cx - 50), 512 + 45, 101, 193, { cols: 2, rows: 2, curtain: 0.1 })
    }
    // band 3: sash windows on red brick, 5 bays of 2.4 m
    brickBackground(ctx, 0, 768, 1024, 256, 148, 78, 58, 30, 14, 104)
    ctx.fillStyle = 'rgba(50, 35, 30, 0.16)'
    ctx.fillRect(0, 1004, 1024, 20)
    for (const b of [0, 2, 3]) {
      const bay = 1024 / 5, cx = bay * (b + 0.5)
      windowPane(ctx, Math.round(cx - 50), 768 + 45, 101, 193, { cols: 2, rows: 2, frame: '#e6e2d6', curtain: 0.1 })
    }
  })
}

function brickBackground(ctx, x0, y0, w, h, r, g, b, bw, bh, seed) {
  const rand = rng(seed)
  ctx.fillStyle = `rgb(${r + 32}, ${g + 34}, ${b + 30})`       // mortar
  ctx.fillRect(x0, y0, w, h)
  for (let row = 0, y = y0; y < y0 + h; row++, y += bh) {
    const off = row % 2 ? bw / 2 : 0
    for (let x = x0 - off; x < x0 + w; x += bw) {
      const k = 0.82 + rand() * 0.3
      ctx.fillStyle = `rgb(${Math.round(r * k)}, ${Math.round(g * k)}, ${Math.round(b * k)})`
      ctx.fillRect(Math.round(x + 1), y + 1, bw - 2, bh - 2)
    }
  }
}

// --- shopfronts and curtain walls ------------------------------------------------------------------------------------
function shopSheet() {
  return makeTex('bne_bld_shop', 1024, 1024, ctx => {
    grain(ctx, 0, 0, 1024, 512, 172, 184, 192, 5, 201)
    for (let band = 0; band < 2; band++) {
      const y0 = band * 256
      for (let b = 0; b < 4; b++) {
        const bay = 256, cx = bay * (b + 0.5)
        windowPane(ctx, Math.round(cx - 100), y0 + 22, 200, 210, { frame: '#cfd6da', border: 5, cols: 2, rows: 2, curtain: 0.18 })
      }
    }
    // band 2: shopfront with awnings, 2 bays of 6 m
    grain(ctx, 0, 512, 1024, 256, 186, 182, 174, 6, 202)
    for (let b = 0; b < 2; b++) {
      const x0 = b * 512
      // display window + recessed door
      windowPane(ctx, x0 + 30, 512 + 66, 310, 174, { frame: '#3a3f42', border: 6, cols: 2, rows: 1, glassTop: '#6a8494', glass: '#40525f', curtain: 0.1 })
      windowPane(ctx, x0 + 372, 512 + 66, 104, 190, { frame: '#33383b', border: 5, cols: 1, rows: 2, glassTop: '#5b7382', glass: '#364550' })
      // striped awning over the shopfront
      const aw = ['#7a2f2a', '#d8d0bd']
      for (let k = 0, x = x0 + 18; x < x0 + 494; k++, x += 34) {
        ctx.fillStyle = aw[k % 2]
        ctx.fillRect(x, 512 + 12, Math.min(34, x0 + 494 - x), 44)
      }
      ctx.fillStyle = 'rgba(0, 0, 0, 0.25)'
      ctx.fillRect(x0 + 18, 512 + 56, 476, 5)
      // sign band under the awning
      ctx.fillStyle = '#2c3238'
      ctx.fillRect(x0 + 30, 512 + 62, 446, 3)
    }
    // band 3: plain render (upper floors / returns)
    grain(ctx, 0, 768, 1024, 256, 214, 210, 200, 6, 203)
    ctx.fillStyle = 'rgba(60, 56, 50, 0.14)'
    ctx.fillRect(0, 1004, 1024, 20)
  })
}

function officeSheet() {
  return makeTex('bne_bld_office', 1024, 1024, ctx => {
    grain(ctx, 0, 0, 1024, 1024, 160, 174, 185, 5, 301)
    const baysByBand = [5, 4, 5, 4]
    for (let band = 0; band < 4; band++) {
      const y0 = band * 256, n = baysByBand[band], bay = 1024 / n
      // floor slab
      ctx.fillStyle = '#b9c2c8'
      ctx.fillRect(0, y0, 1024, 22)
      ctx.fillStyle = 'rgba(35, 44, 52, 0.4)'
      ctx.fillRect(0, y0 + 22, 1024, 4)
      for (let b = 0; b < n; b++) {
        const x0 = Math.round(b * bay)
        const g = ctx.createLinearGradient(x0, y0 + 26, x0 + bay, y0 + 256)
        g.addColorStop(0, '#7f97a8')
        g.addColorStop(0.45, '#516676')
        g.addColorStop(1, '#3d4e5b')
        ctx.fillStyle = g
        ctx.fillRect(x0 + 4, y0 + 26, Math.ceil(bay) - 8, 222)
        ctx.fillStyle = 'rgba(210, 228, 238, 0.16)'
        ctx.fillRect(x0 + 4, y0 + 26, Math.ceil(bay) - 8, 70)
        // mullion
        ctx.fillStyle = '#c7d0d6'
        ctx.fillRect(Math.round(x0 + bay / 2) - 3, y0 + 26, 6, 222)
        ctx.fillRect(x0, y0 + 26, 4, 222)
      }
    }
  })
}

function lobbySheet() {
  return makeTex('bne_bld_lobby', 1024, 1024, ctx => {
    grain(ctx, 0, 0, 1024, 1024, 88, 104, 116, 5, 401)
    for (let b = 0; b < 3; b++) {
      const x0 = Math.round((1024 / 3) * b) + 8
      const w = Math.round(1024 / 3) - 16
      windowPane(ctx, x0, 24, w, 976, { frame: '#2c3236', border: 8, cols: 2, rows: 3, glassTop: '#728d9e', glass: '#455a69', glassBot: '#33424d' })
    }
  })
}

// --- plain walls and roofs -------------------------------------------------------------------------------------------
function plasterTex() {
  return makeTex('bne_bld_stucco', 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, 232, 228, 220, 8, 501)
    const rand = rng(502)
    ctx.fillStyle = 'rgba(120, 114, 104, 0.06)'
    for (let k = 0; k < 90; k++) ctx.fillRect(rand() * 256 | 0, rand() * 256 | 0, 6 + rand() * 26, 1 + rand() * 2)
  })
}

function sidingTex() {
  return makeTex('bne_bld_siding', 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, 230, 226, 216, 6, 601)
    for (let y = 0; y < 256; y += 32) {
      ctx.fillStyle = 'rgba(255, 255, 255, 0.10)'
      ctx.fillRect(0, y + 1, 256, 3)
      ctx.fillStyle = 'rgba(40, 34, 28, 0.30)'
      ctx.fillRect(0, y + 30, 256, 2)
      const rand = rng(610 + y)
      ctx.fillStyle = 'rgba(90, 74, 56, 0.06)'
      for (let k = 0; k < 10; k++) ctx.fillRect(rand() * 256 | 0, y + 4 + rand() * 24 | 0, 20 + rand() * 60, 1)
    }
  })
}

function panelTex() {
  return makeTex('bne_bld_panel', 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, 222, 222, 218, 7, 701)
    ctx.fillStyle = 'rgba(60, 60, 60, 0.28)'
    for (let k = 0; k <= 256; k += 128) { ctx.fillRect(k % 256, 0, 3, 256); ctx.fillRect(0, k % 256, 256, 3) }
    ctx.fillStyle = 'rgba(255, 255, 255, 0.12)'
    for (let k = 0; k <= 256; k += 128) { ctx.fillRect((k + 3) % 256, 0, 2, 256); ctx.fillRect(0, (k + 3) % 256, 256, 2) }
    const rand = rng(702)
    ctx.fillStyle = 'rgba(50, 50, 50, 0.16)'
    for (let k = 0; k < 40; k++) ctx.fillRect(rand() * 256 | 0, rand() * 256 | 0, 1 + rand() * 2, 1 + rand() * 2)
  })
}

function ribsTex(key, base, seed, period = 32, vertical = true) {
  return makeTex(key, 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, base, base + 1, base + 2, 5, seed)
    for (let p = 0; p < 256; p += period) {
      for (let d = 0; d < period; d++) {
        const t = d / period
        const a = Math.round(38 * (0.5 - Math.abs(t - 0.35)) * 1.4)
        ctx.fillStyle = a >= 0 ? `rgba(255,255,255,${a / 255})` : `rgba(0,0,0,${-a / 255})`
        if (vertical) ctx.fillRect(p + d, 0, 1, 256)
        else ctx.fillRect(0, p + d, 256, 1)
      }
      ctx.fillStyle = 'rgba(35, 38, 42, 0.34)'
      if (vertical) ctx.fillRect(p + period - 2, 0, 2, 256)
      else ctx.fillRect(0, p + period - 2, 256, 2)
    }
  })
}

function roofSlateTex(key, seed, r, g, b, rounded = false) {
  return makeTex(key, 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, r, g, b, 7, seed)
    const rand = rng(seed + 1)
    const tw = 32, th = 32
    for (let row = 0, y = 0; y < 256; row++, y += th) {
      const off = row % 2 ? tw / 2 : 0
      ctx.fillStyle = 'rgba(30, 34, 38, 0.32)'
      ctx.fillRect(0, y + th - 3, 256, 3)
      for (let x = -off; x < 256; x += tw) {
        const k = 0.86 + rand() * 0.26
        ctx.fillStyle = `rgba(${Math.round(r * k)},${Math.round(g * k)},${Math.round(b * k)},0.55)`
        if (rounded) {
          ctx.beginPath(); ctx.roundRect(x + 2, y + 1, tw - 4, th - 3, 10); ctx.fill()
        } else ctx.fillRect(x + 1, y + 1, tw - 2, th - 3)
        ctx.fillStyle = 'rgba(25, 28, 32, 0.28)'
        ctx.fillRect(x, y, 2, th)
      }
    }
  })
}

function roofShingleTex() {
  return makeTex('bne_bld_roof_shingle', 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, 208, 200, 188, 7, 801)
    const rand = rng(802)
    const tw = 32, th = 40
    for (let row = 0, y = 0; y < 256; row++, y += th) {
      const off = row % 2 ? tw / 2 : 0
      for (let x = -off; x < 256; x += tw) {
        const k = 0.84 + rand() * 0.3
        ctx.fillStyle = `rgba(${Math.round(206 * k)},${Math.round(196 * k)},${Math.round(182 * k)},0.6)`
        ctx.fillRect(x + 1, y + 2, tw - 2, th - 4)
        ctx.fillStyle = 'rgba(40, 30, 22, 0.26)'
        ctx.fillRect(x, y, 2, th); ctx.fillRect(x, y + th - 3, tw, 3)
      }
    }
  })
}

function roofFlatTex() {
  return makeTex('bne_bld_roof_flat', 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, 196, 196, 194, 14, 901)
    const rand = rng(902)
    ctx.fillStyle = 'rgba(60, 60, 60, 0.12)'
    for (let k = 0; k < 180; k++) ctx.fillRect(rand() * 256 | 0, rand() * 256 | 0, 1 + rand() * 2, 1 + rand() * 2)
    ctx.fillStyle = 'rgba(230, 230, 226, 0.12)'
    for (let k = 0; k < 100; k++) ctx.fillRect(rand() * 256 | 0, rand() * 256 | 0, 1 + rand() * 2, 1 + rand() * 2)
  })
}

function stoneTex() {
  return makeTex('bne_bld_stone', 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, 178, 172, 160, 5, 1001)
    const rand = rng(1002)
    const bw = 64, bh = 32
    for (let row = 0, y = 0; y < 256; row++, y += bh) {
      const off = row % 2 ? bw / 2 : 0
      for (let x = -off; x < 256; x += bw) {
        const k = 0.84 + rand() * 0.3
        ctx.fillStyle = `rgb(${Math.round(206 * k)},${Math.round(202 * k)},${Math.round(192 * k)})`
        ctx.fillRect(x + 2, y + 2, bw - 4, bh - 4)
      }
    }
  })
}

function rubbleTex() {
  return makeTex('bne_bld_stone_rubble', 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, 150, 144, 134, 6, 1101)
    const rand = rng(1102)
    for (let k = 0; k < 60; k++) {
      const w = 22 + rand() * 26, h = 14 + rand() * 18
      const x = rand() * 256, y = rand() * 256
      const v = 190 + rand() * 38
      ctx.fillStyle = `rgb(${Math.round(v)},${Math.round(v * 0.97)},${Math.round(v * 0.9)})`
      ctx.beginPath(); ctx.roundRect(x, y, w, h, 6); ctx.fill()
      if (x + w > 256) { ctx.beginPath(); ctx.roundRect(x - 256, y, w, h, 6); ctx.fill() }
      if (y + h > 256) { ctx.beginPath(); ctx.roundRect(x, y - 256, w, h, 6); ctx.fill() }
    }
  })
}

function brickWallTex() {
  return makeTex('bne_bld_brick', 256, 256, ctx => brickBackground(ctx, 0, 0, 256, 256, 152, 76, 56, 62, 26, 1201))
}

function cinderTex() {
  return makeTex('bne_bld_cinder', 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, 206, 204, 196, 7, 1301)
    ctx.fillStyle = 'rgba(70, 68, 62, 0.36)'
    for (let y = 0; y < 256; y += 64) ctx.fillRect(0, y, 256, 4)
    for (let row = 0, y = 0; y < 256; row++, y += 64) {
      const off = row % 2 ? 64 : 0
      for (let x = -off; x < 256; x += 128) ctx.fillRect((x + 256) % 256, y, 4, 64)
    }
    ctx.fillStyle = 'rgba(50, 48, 44, 0.10)'
    for (let k = 0; k < 120; k++) ctx.fillRect((k * 53) % 256, (k * 97) % 256, 3, 2)
  })
}

function marbleTex() {
  return makeTex('bne_bld_marble', 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, 232, 231, 227, 4, 1401)
    const rand = rng(1402)
    ctx.strokeStyle = 'rgba(140, 142, 146, 0.22)'
    for (let k = 0; k < 14; k++) {
      ctx.lineWidth = 0.6 + rand() * 1.4
      ctx.beginPath()
      let x = rand() * 256, y = rand() * 256
      ctx.moveTo(x, y)
      for (let s = 0; s < 5; s++) { x += (rand() - 0.5) * 60; y += (rand() - 0.5) * 60; ctx.lineTo(x, y) }
      ctx.stroke()
    }
  })
}

function glasshouseTex() {
  return makeTex('bne_bld_glasshouse', 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, 190, 212, 218, 4, 1501)
    ctx.fillStyle = '#d6dadd'
    for (let k = 0; k < 256; k += 64) { ctx.fillRect(k, 0, 4, 256); ctx.fillRect(0, k, 256, 4) }
    ctx.fillStyle = 'rgba(255, 255, 255, 0.18)'
    for (let k = 0; k < 256; k += 64) ctx.fillRect(k + 4, 0, 2, 256)
  })
}

function woodRoofTex() {
  return makeTex('bne_bld_roof_wood', 256, 256, ctx => {
    grain(ctx, 0, 0, 256, 256, 196, 180, 158, 7, 1601)
    const rand = rng(1602)
    for (let y = 0; y < 256; y += 24) {
      ctx.fillStyle = 'rgba(55, 40, 26, 0.3)'
      ctx.fillRect(0, y + 22, 256, 2)
      ctx.fillStyle = 'rgba(255, 244, 224, 0.10)'
      ctx.fillRect(0, y + 1, 256, 2)
      for (let k = 0; k < 12; k++) {
        ctx.fillStyle = 'rgba(90, 68, 44, 0.10)'
        ctx.fillRect((rand() * 256) | 0, y + 3 + (rand() * 17) | 0, 16 + rand() * 48, 1)
      }
    }
  })
}

// --- table of the mod's building materials ----------------------------------------------------------
function texOf(kind) {
  switch (kind) {
    case 'facade': return facadeSheet()
    case 'shop': return shopSheet()
    case 'office': return officeSheet()
    case 'lobby': return lobbySheet()
    case 'stucco': return plasterTex()
    case 'siding': return sidingTex()
    case 'panel': return panelTex()
    case 'metalwall': return ribsTex('bne_bld_metalwall', 218, 1701, 32, true)
    case 'roof_flat': return roofFlatTex()
    case 'roof_slate': return roofSlateTex('bne_bld_roof_slate', 1801, 204, 205, 207, false)
    case 'roof_slate_dark': return roofSlateTex('bne_bld_roof_slate_dark', 1802, 150, 152, 156, false)
    case 'roof_slate_round': return roofSlateTex('bne_bld_roof_slate_round', 1803, 198, 200, 204, true)
    case 'roof_shingle': return roofShingleTex()
    case 'roof_metal': return ribsTex('bne_bld_roof_metal', 218, 1901, 42, true)
    case 'roof_corrugated': return ribsTex('bne_bld_roof_corrugated', 216, 1902, 28, true)
    case 'roof_tiles': return roofSlateTex('bne_bld_roof_tiles', 1903, 212, 202, 190, true)
    case 'roof_wood': return woodRoofTex()
    case 'stone': return stoneTex()
    case 'stone_rubble': return rubbleTex()
    case 'brick': return brickWallTex()
    case 'cinder': return cinderTex()
    case 'marble': return marbleTex()
    case 'glasshouse': return glasshouseTex()
    default: return null
  }
}

const KINDS = [
  [/^bne_bld_facade$/, 'facade'],
  [/^bne_bld_fac_/, 'facade'],
  [/^bne_bld_shop$/, 'shop'],
  [/^bne_bld_office$/, 'office'],
  [/^bne_bld_lobby$/, 'lobby'],
  [/^bne_bld_stucco$/, 'stucco'],
  [/^bne_bld_siding$/, 'siding'],
  [/^bne_bld_panel$/, 'panel'],
  [/^bne_bld_metalwall$/, 'metalwall'],
  [/^bne_bld_roof_flat$/, 'roof_flat'],
  [/^bne_bld_roof_slate_round$/, 'roof_slate_round'],
  [/^bne_bld_roof_slate_dark$/, 'roof_slate_dark'],
  [/^bne_bld_roof_slate$/, 'roof_slate'],
  [/^bne_bld_roof_shingle$/, 'roof_shingle'],
  [/^bne_bld_roof_metal$/, 'roof_metal'],
  [/^bne_bld_roof_corrugated$/, 'roof_corrugated'],
  [/^bne_bld_roof_tiles$/, 'roof_tiles'],
  [/^bne_bld_roof_wood$/, 'roof_wood'],
  [/^bne_bld_stone_rubble$/, 'stone_rubble'],
  [/^bne_bld_stone$/, 'stone'],
  [/^bne_bld_brick$/, 'brick'],
  [/^bne_bld_cinder$/, 'cinder'],
  [/^bne_bld_marble$/, 'marble'],
  [/^bne_bld_glasshouse$/, 'glasshouse'],
]

// A fallback look for a material name that the game would texture from its stock content: the map
// (a CanvasTexture), the base colour (white: the buildings' own colours come as vertex colours) and
// whether the vertex colours tint the map. null when the name is not one of the building materials.
export function proceduralFor(name) {
  if (!name || !name.startsWith('bne_bld_')) return null
  if (name === 'bne_bld_sky' || name === 'bne_bld_skywin') {
    return { map: null, color: 0x1c1f24, vertexColors: false, roughness: 0.9, metalness: 0 }
  }
  for (const [re, kind] of KINDS) {
    if (!re.test(name)) continue
    const map = texOf(kind)
    if (!map) return null
    const roof = kind.startsWith('roof_')
    return { map, color: 0xffffff, vertexColors: true, roughness: roof ? 0.82 : 0.9, metalness: 0 }
  }
  return null
}
