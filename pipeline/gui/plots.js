// The small pictures in the sheet on the right: what the spikes of a unit look like, when it fires again, and how the sync pulses land.
import {h} from '/draw.js'

const nice = most => [1, 2, 5, 10].map(n => n * 10 ** Math.floor(Math.log10(Math.max(most, 1e-9)))).findLast(n => n <= most)

// The mean spike on each contact around the largest one, each where the contact is on the shank. One scale for all
export function waves(unit, contacts, width = 300, height = 300) {
  const shown = Object.entries(unit.waves).map(([i, wave]) => ({wave, x: contacts[i][0], y: contacts[i][1]}))
  const xs = [...new Set(shown.map(one => one.x))].sort((a, b) => a - b), ys = shown.map(one => one.y), low = Math.min(...ys), high = Math.max(...ys)
  const all = shown.flatMap(one => one.wave), top = Math.max(...all), deep = Math.min(...all), most = top - deep || 1
  const wide = width / xs.length, rows = new Set(ys).size, tall = Math.min(height / rows * 1.7, height / 2), scale = tall / most
  const room = height - tall, y = at => top * scale + 4 + (high - at) / (high - low || 1) * (room - 24)
  const along = wide * .84, bar = nice(most * .5), best = shown.reduce((a, b) => Math.max(...a.wave) - Math.min(...a.wave) >= Math.max(...b.wave) - Math.min(...b.wave) ? a : b)
  const ms = unit.fs / 1000 / (best.wave.length - 1) * along
  return h('svg.waves', {viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': `The mean spike on ${shown.length} contacts, at most ${Math.round(most)} µV`},
    shown.map(one => h(`path${one === best ? '.best' : ''}`, {d: 'M' + one.wave.map((value, i) => `${(xs.indexOf(one.x) * wide + i / (one.wave.length - 1) * along).toFixed(1)} ${(y(one.y) - value * scale).toFixed(1)}`).join('L')})),
    h('path.scale', {d: `M${width - ms - 30} ${height - 6 - bar * scale}V${height - 6}h${ms}`}),
    h('text', {x: width - ms - 24, y: height - 12 - bar * scale / 2 + 4}, `${bar} µV`), h('text', {x: width - 25, y: height - 2}, '1 ms'))
}

// How often the unit fires so many milliseconds before and after one of its spikes. A real neuron has a gap in the middle
export function again(lags, width = 300, height = 96) {
  const most = Math.max(...lags, 1), wide = width / lags.length / 2, floor = height - 18
  const bar = (i, n) => `M${(width / 2 + i * wide + .25).toFixed(2)} ${floor}v${(-n / most * (floor - 2)).toFixed(1)}h${(wide - .5).toFixed(2)}V${floor}z`
  return h('svg.bars', {viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': 'Milliseconds between its spikes'},
    h('path', {d: lags.map((n, i) => bar(i, n) + bar(-i - 1, n)).join('')}),
    h('path.floor', {d: `M0 ${floor + .5}H${width}`}), [[0, '−50', 'start'], [width / 2, '0', 'middle'], [width, '50 ms', 'end']].map(([x, words, side]) => h('text', {x, y: height - 3, 'text-anchor': side}, words)))
}

// How many pulses land how early or late. Even one that is alone can be seen
export function pulses(one, width = 300, height = 110) {
  const most = Math.max(...one.counts, 1), wide = width / one.counts.length, floor = height - 18
  return h('svg.bars', {viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': 'How early or late the pulses land'},
    h('path', {d: one.counts.map((n, i) => n ? `M${(i * wide + .75).toFixed(1)} ${floor}v${(-Math.max(n / most * (floor - 2), 2.5)).toFixed(1)}h${(wide - 1.5).toFixed(1)}V${floor}z` : '').join('')}),
    h('path.floor', {d: `M0 ${floor + .5}H${width}`}), [[0, `${one.limit} µs early`, 'start'], [width / 2, '0', 'middle'], [width, `${one.limit} µs late`, 'end']].map(([x, words, side]) => h('text', {x, y: height - 3, 'text-anchor': side}, words)))
}
