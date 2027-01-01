// Plays a session: every unit lights up when it fires, and moves with the tissue. All recordings together take 20 seconds, however long
// they are. Time goes by, so it needs no axis.
const TAKES = 20

const last = path => path.split(/[\\/]/).filter(Boolean).at(-1)

// data: {probe: what the server says}, recordings: paths in their order
export function start(data, recordings) {
  const long = recordings.map(path => Math.max(0, ...Object.values(data).map(one => one.seconds[one.names.indexOf(last(path))] ?? 0)))
  const firsts = Object.fromEntries(Object.entries(data).map(([probe, one]) => [probe, one.bins.map((_, i) => one.bins.slice(0, i).reduce((a, b) => a + b, 0))]))
  return {data, names: recordings.map(last), long, all: long.reduce((a, b) => a + b, 0), firsts, at: 0, on: true}
}

export const goOn = (play, seconds) => { play.at = Math.min(play.at + seconds / TAKES * play.all, play.all) }

// Which recording it is in, and how many seconds after its start
export function now(play) {
  let i = 0, at = play.at
  while (i < play.long.length - 1 && at >= play.long[i]) at -= play.long[i++]
  return [i, Math.min(at, play.long[i])]
}
export const jump = (play, i) => { play.at = play.long.slice(0, i).reduce((a, b) => a + b, 0) }

// The piece of a probe's numbers that is now, and how far it is to the next. null if this probe was not recorded then
function piece(play, probe) {
  const one = play.data[probe], [i, at] = now(play), mine = one.names.indexOf(play.names[i])
  if (mine < 0) return null
  const far = Math.min(at / play.long[i] * one.bins[mine], one.bins[mine] - 1e-6), first = play.firsts[probe][mine]
  return [first + Math.floor(far), far % 1, far < one.bins[mine] - 1 ? 1 : 0]
}

function between(at, by, height) {       // like Kilosort, so beyond the last height it goes on as before
  if (by.length < 2) return by[0]
  const i = Math.min(Math.max(at.findLastIndex(one => one <= height), 0), at.length - 2)
  return by[i] + (by[i + 1] - by[i]) * (height - at[i]) / (at[i + 1] - at[i])
}

// Sets the dots of a probe to this moment. circles: in the order of at.dots, where probe.js has put them
export function show(play, probe, circles, at) {
  const one = play.data[probe], found = piece(play, probe)
  at.dots.forEach(({unit}, i) => {
    const {style} = circles[i], digits = found && one.rates[`${unit[6]} ${unit[4]}`], moves = one.moves[unit[6]]
    const rate = digits ? (+digits[found[0]] * (1 - found[1]) + +digits[found[0] + found[2]] * found[1]) / 9 : 0
    style.opacity = ((unit[3] ? .1 : .05) + (unit[3] ? .9 : .4) * rate).toFixed(2)
    style.translate = found && moves ? `0 ${(-between(moves.at, moves.by[found[0]], unit[1]) * at.scale).toFixed(1)}px` : ''
    style.scale = (.75 + .6 * rate).toFixed(2)
  })
}

export function clear(circles) {
  for (const {style} of circles) style.opacity = style.translate = style.scale = ''
}

const mean = all => all.reduce((a, b) => a + b, 0) / all.length

// How far the tissue is from where the sort has put it, and how far it moves in all. null without a drift correction
export function moved(play, probe) {
  const one = play.data[probe], found = piece(play, probe), known = one.moves.filter(Boolean)
  if (!found || !known.length) return null
  one.ways ??= known[0].by.map((_, i) => mean(known.map(folder => mean(folder.by[i]))))
  return [one.ways[found[0]], Math.max(...one.ways) - Math.min(...one.ways)]
}
