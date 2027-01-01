// The picture of a probe: its shanks as viz draws them, and beside each contact row the units that the sort has found there, one dot each.
// Across there is no time and no value, only how many. While a probe is being sorted, its contacts fill from the tip.
import {h} from '/draw.js'

const SHANK = 22, SIDE = 40, TOP = 8, SHOULDER = 9, TIP = 22, GAP = 9     // pixels. SIDE is for the depth on the left
const LARGE = 11, SMALL = 5                                              // from one dot to the next, in both directions

const range = count => Array.from({length: count}, (_, i) => i)
const smallest = (values, least = 1) => [...new Set(values)].sort((a, b) => a - b).reduce((best, v, i, all) => i && v - all[i - 1] >= least ? Math.min(best, v - all[i - 1]) : best, Infinity)

// Where everything is, for a picture of this size. seen: what the server says about the contacts and units. largest: for the dots, so
// that they are the same for all probes
export function places(seen, width, height, largest = LARGE) {
  const depths = seen.contacts.map(c => c[1]), low = Math.min(...depths), high = Math.max(...depths)
  const room = height - TOP - SHOULDER - TIP - 4, scale = room / Math.max(high - low, 60), y = depth => TOP + 4 + room - (depth - low) * scale
  const slot = (width - SIDE) / seen.shanks, shank = Math.min(SHANK, slot * .4), left = k => SIDE + k * slot
  let rows, across, step = largest + .5
  do {        // the dots are as large as the longest row lets them
    step -= .5
    rows = new Map()
    for (const unit of seen.units ?? []) {
      const key = `${unit[2]} ${Math.round(y(unit[1]) / step)}`
      rows.has(key) ? rows.get(key).push(unit) : rows.set(key, [unit])
    }
    across = Math.min(step, Math.max(slot - shank - GAP - 12, 8) / Math.max(1, ...[...rows.values()].map(row => row.length)))
  } while (across < step && step > SMALL)
  const dots = [...rows].flatMap(([key, row]) => {
    const [k, at] = key.split(' ').map(Number)
    return row.sort((a, b) => b[3] - a[3] || b[5] - a[5]).map((unit, i) => ({unit, x: left(k) + shank + GAP + (i + .3) * across, y: at * step, on: k}))
  })
  return {shank, low, high, room, scale, y, left, across, dots, step, round: step * .39, width, height}
}

// part: how far the sort is, or null
export function picture(seen, probe, at, name) {
  const {shank, y, left, dots, width, height, low, high, room} = at
  const bottom = TOP + 4 + room + SHOULDER, across = x => 3 + x / seen.wide * (shank - 6)
  const wide = Math.min(6, smallest(seen.contacts.map(c => c[0])) / seen.wide * (shank - 6) - 1), tall = Math.min(6, Math.max(1.3, smallest(seen.contacts.map(c => c[1])) * at.scale - 1))
  const boxes = k => seen.contacts.filter(c => c[2] === k).map(c =>
    `M${(left(k) + across(c[0]) - wide / 2).toFixed(1)} ${(y(c[1]) - tall / 2).toFixed(1)}h${wide.toFixed(1)}v${tall.toFixed(1)}h${(-wide).toFixed(1)}z`).join('')
  const shade = k => probe.colour && seen.shanks > 1 ? `${probe.colour}${k % 4 + 1}` : probe.colour || 'none'
  const level = probe.part == null ? null : TOP + (bottom + TIP - TOP) * (1 - probe.part), filling = level != null
  return h('svg', {viewBox: `0 0 ${width} ${height}`, width, height, 'aria-hidden': 'true'},
    filling && h('clipPath', {id: `fill ${name}`.replaceAll(' ', '-')}, h('rect', {x: 0, y: level.toFixed(1), width, height})),
    ticks(low, high).map(depth => h('g.tick', {}, h('line', {x1: SIDE - 9, x2: SIDE - 5, y1: y(depth), y2: y(depth)}),
      h('text', {x: SIDE - 13, y: y(depth) + 4, 'text-anchor': 'end'}, depth >= 1000 || high >= 2000 ? `${+(depth / 1000).toFixed(2)}` : depth))),
    h('text.unit', {x: SIDE - 13, y: bottom + TIP - 6, 'text-anchor': 'end'}, high >= 2000 ? 'mm' : 'µm'),
    range(seen.shanks).map(k => {
      const x = left(k), body = `M${x} ${TOP - 4}h${shank}V${bottom}l${-shank / 2} ${TIP}l${-shank / 2} ${-TIP}z`, here = boxes(k)
      return h(`g.c${shade(k)}`, {}, h('path.shank', {d: body}), here && h('path.contacts', {d: here}),
        filling && here && h('g.filled', {'clip-path': `url(#${`fill ${name}`.replaceAll(' ', '-')})`}, h('path.shank', {d: body}), h('path.contacts', {d: here})),
        filling && here && h('path.now', {d: `M${x - 4} ${level.toFixed(1)}h${shank + 8}`}))
    }),
    h('g.units', {}, dots.map(({unit, x, y, on}) => h(`circle.c${shade(on)}${unit[3] ? '.good' : ''}`, {cx: x.toFixed(1), cy: y.toFixed(1), r: at.round.toFixed(1)}))),
    h('g.other'), h('g.print'),       // what page.js draws on top: another session, and the contacts that hear a unit
    h('circle.ring', {r: (at.round + 2.5).toFixed(1), cx: -9, cy: -9}))
}

function ticks(low, high) {
  const rough = Math.max(high - low, 60) / 5, ten = 10 ** Math.floor(Math.log10(rough)), step = [1, 2, 5, 10].map(n => n * ten).find(n => n >= rough)
  return range(Math.floor(high / step) + 1).map(i => i * step).filter(depth => depth >= low)
}

// The good units of another session as rings in the same rows. They only compare how many there were at each
// height, not which are the same neuron
export function rings(at, other) {
  const rows = new Map()
  return (other.units ?? []).filter(unit => unit[3]).map(unit => {
    const row = Math.round(at.y(unit[1]) / at.step), key = `${unit[2]} ${row}`, i = rows.get(key) ?? 0
    rows.set(key, i + 1)
    return h('circle', {cx: (at.left(unit[2]) + at.shank + GAP + (i + .3) * at.across).toFixed(1), cy: (row * at.step).toFixed(1), r: (at.round + .5).toFixed(1)})
  })
}

// The contacts that hear a unit, the brighter the larger it is there. Most contacts do not hear it, so what is usual is only noise
export function footprint(at, seen, sizes) {
  const noise = [...sizes].sort((a, b) => a - b)[sizes.length >> 1], most = Math.max(...sizes) - noise || 1, across = x => 3 + x / seen.wide * (at.shank - 6)
  return seen.contacts.map(([x, height, k], i) => [x, height, k, (sizes[i] - noise) / most]).filter(one => one[3] > .2).map(([x, height, k, part]) => h('circle', {cx: (at.left(k) + across(x)).toFixed(1), cy: at.y(height).toFixed(1),
    r: (1.5 + 3.5 * part).toFixed(1), opacity: part.toFixed(2)}))
}

// The next unit above (1) or below (-1) on the same shank, good ones only. Without a unit: the best one
export function next(at, unit, way) {
  const good = at.dots.map(dot => dot.unit).filter(other => other[3])
  if (!unit) return good.sort((a, b) => b[5] - a[5])[0]
  const order = (a, b) => (a[1] - b[1] || a[4] - b[4]) * way
  return good.filter(other => other[2] === unit[2] && order(other, unit) > 0).sort(order)[0]
}

// The dot under the pointer, or null
export function nearest(at, x, y) {
  let best = null, far = 10
  for (const dot of at.dots) {
    const away = Math.hypot(dot.x - x, dot.y - y)
    if (away < far) [best, far] = [dot, away]
  }
  return best
}
