// The page: the list of sessions on the left, and the probes of the open one. It asks the server every second how things are and draws
// the answer. All words and all decisions come from view.py and server.py, here is only what belongs to this window.
import {draw, h} from '/draw.js'
import {again, pulses, waves} from '/plots.js'
import {footprint, nearest, next, picture, places, rings} from '/probe.js'
import * as replay from '/replay.js'
import * as setup from '/setup.js'

const my = {open: decodeURIComponent(location.hash.slice(1)), list: null, seen: null, probes: {}, space: [], log: null, sheet: null, asks: null, ripe: true,
  says: '', late: false, busy: '', trouble: '', adding: false, pointed: {}, size: [0, 0], turn: 0, following: null, doing: false,
  play: null, unit: null, clock: null, other: null, time: null, again: null,       // what moves or is looked at closely: see "A closer look" and "Time"
  first: null}        // whether the folders are chosen for the first time now
const pictures = new Map(), areas = new Map()     // what was drawn already, and where the dots of each probe are

// ── Asking ────────────────────────────────────────────────────

async function ask(what, said = {}) {
  const answer = await (await fetch(`/${what}?${new URLSearchParams(said)}`)).json()
  if (answer.error) throw new Error(answer.error)
  return answer
}

async function readList() {
  const turn = my.turn, {found, late} = await ask('sessions')
  if (turn !== my.turn || !found) return
  my.list = found
  if (my.first === null) {
    my.first = !(found.ready && found.folders.raw) && !found.sessions.some(one => one.tone !== 'new')
    if (my.first) begin()
  }
  my.slow = late
  if (!my.doing && !found.sessions.some(one => one.id === my.open) && !my.open.startsWith('line:')) {
    const first = found.sessions.find(one => one.tone === 'run') ?? found.sessions[0]
    open(first?.id ?? '')
  }
  paint()
}

async function readSession() {
  const turn = my.turn, id = my.open
  if (!id) return
  try {
    const {found, late} = await ask('session', {of: id})
    if (turn !== my.turn || id !== my.open) return
    Object.assign(my, {late, trouble: '', seen: found ?? my.seen})
    if (found && my.again?.done) my.again.fresh = true
  } catch (error) {
    if (turn !== my.turn || id !== my.open) return
    Object.assign(my, {trouble: error.message, seen: null})
  }
  for (const probe of my.seen?.probes ?? []) {
    const key = `${id} ${probe.name}`
    if (my.probes[key]?.stamp === probe.stamp) continue
    const before = my.probes[key]
    my.probes[key] = {...before, stamp: probe.stamp}
    ask('probe', {of: id, probe: probe.name}).then(({found}) => {
      if (!found) return delete my.probes[key]        // it takes long, so ask again
      my.probes[key] = {...found, stamp: probe.stamp, new: before?.contacts && !before.units && found.units}
      paint()
    }, () => my.probes[key] = {contacts: [], units: null, stamp: probe.stamp})
  }
  paint()
}

async function readSlowly() {
  const turn = my.turn, id = my.open
  if (my.seen?.go.do?.[0] === 'start') {
    const {found} = await ask('space', {of: id})
    if (turn === my.turn) my.space = found ?? []
  } else my.space = []
  paint()
}

async function readLog() {
  if (my.sheet?.kind !== 'log' || !my.open) return
  const sheet = my.sheet, {found} = await ask('log', sheet.probe ? {of: my.open, probe: sheet.probe} : {of: my.open})
  if (sheet === my.sheet) my.log = found
  paint()
}

// Asks until the answer is there. Reading a long sort can take a few seconds
async function wait(what, said) {
  for (;;) {
    const {found, late} = await ask(what, said)
    if (!late) return found
    await new Promise(done => setTimeout(done, 300))
  }
}

// Every question again after so many seconds, but never twice at a time. Less often if nobody looks
function every(seconds, fn) {
  let going = false, last = 0
  const go = async () => {
    if (going || Date.now() - last < (document.hidden ? 10 : 1) * seconds * 1000 - 50) return
    going = true
    last = Date.now()
    try { await fn(); my.gone = false } catch (error) { error instanceof TypeError ? my.gone = true : say(error.message); paint() }
    going = false
  }
  setInterval(go, 250)
  return () => { last = 0; go() }
}
const soon = [every(1, readSession), every(3, readList), every(15, readSlowly), every(2, readLog)]
const refresh = () => soon.forEach(again => again())

// ── Doing ─────────────────────────────────────────────────────

// Clicks go to the server one after the other. So a start comes after the folder that you have typed just before, and does not happen
// if that folder was refused.
const CLOSES = ['recording', 'probe', 'start', 'again', 'both', 'remove']      // the server ends viz before these
let last = Promise.resolve(true)
function act(verb, said = {}, {busy = '', needs = false, then} = {}) {
  const of = my.open, turn = last
  return last = (async () => {
    const worked = await turn
    if (needs && !worked) return true
    my.doing = true         // new recordings can get another name now
    if (busy) { my.busy = busy; paint() }
    if (CLOSES.includes(verb)) aside(of)
    let answer
    try {
      const id = of.startsWith('new:') && my.following?.[0] === of ? my.following[1] : of
      answer = await (await fetch(`/${verb}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({of: id, ...said})})).json()
    } catch { answer = {error: 'The page has no connection. Start it again with the command gui'} }
    my.busy = ''
    my.doing = false
    my.turn++
    if (my.again) Object.assign(my.again, {of: answer.id ?? my.again.of, done: true})
    say(answer.error)
    if (answer.id && answer.id !== of) {
      my.following = [of, answer.id]        // new recordings are a session now
      if (my.open === of) open(answer.id, true)
    }
    if (answer.question && my.open === (answer.id ?? of)) question(answer.question)
    else if (!answer.error) my.asks = null
    then?.(answer)
    refresh()
    paint()
    return !answer.error
  })()
}

let timer
function say(words = '') {
  my.says = words
  clearTimeout(timer)
  if (words) timer = setTimeout(() => { my.says = ''; paint() }, 12000)
}

function question(asked) {
  my.asks = asked
  my.ripe = false         // or a double click would answer it
  setTimeout(() => { my.ripe = true; paint() }, 500)
}

function open(id, same = false) {
  if (id === my.open && (my.seen || !id)) return
  Object.assign(my, {open: id, seen: same ? my.seen : null, asks: null, trouble: '', adding: false, late: false, space: [], log: null, play: null, unit: null, clock: null, other: null, turn: my.turn + 1})
  if (!same) my.sheet = null
  my.time = null
  if (!same) my.again = null
  history.replaceState(null, '', id ? `#${encodeURIComponent(id)}` : '#')
  refresh()
  paint()
}

const sheet = (kind, probe) => () => {
  my.sheet = my.sheet?.kind === kind && my.sheet.probe === probe ? null : {kind, probe}
  my.log = my.unit = null
  soon[3]()
  paint()
}
const close = () => { my.sheet = my.unit = null; tell({unit: []}); paint() }

// ── A closer look ─────────────────────────────────────────────
// Play shows the session from its beginning to its end. A click on a dot opens its unit, a click on the clock how its pulses land, and
// the pointer on another session in the list draws the units of that one over these.

async function play() {
  if (my.play) { my.play.on = !my.play.on; return roll() }
  const id = my.open, {seen} = my
  my.busy = 'Reading the spikes'
  paint()
  try {
    const data = Object.fromEntries(await Promise.all(seen.probes.filter(one => one.plays).map(async one => [one.name, await wait('replay', {of: id, probe: one.name})])))
    if (id === my.open) my.play = replay.start(data, seen.recordings.map(one => one.path))
  } catch (error) { say(error.message) }
  my.busy = ''
  roll()
}

function roll() {
  paint()
  const mine = my.play
  if (!mine?.on) return
  let before = null, painted = 0
  const step = at => {
    if (my.play !== mine || !mine.on) return
    replay.goOn(mine, before === null ? 0 : Math.min((at - before) / 1000, .1))
    before = at
    if (mine.at >= mine.all) return end()
    light()
    if (at - painted > 100) { painted = at; paint() }       // the words
    requestAnimationFrame(step)
  }
  requestAnimationFrame(step)
}

const end = () => { my.play = null; paint() }

// ── Time ──────────────────────────────────────────────────────
// viz shows when, and stands beside the probes. It is a page of its own, from when.py, and both tell each other what you look at.
// A sort needs the files and the graphics card for itself. So viz steps aside, and comes back to the same moment when it is over.

const dark = matchMedia('(prefers-color-scheme: dark)')

// From one picture to the next without a jump, where the browser can
function glide() {
  if (!document.startViewTransition || document.hidden || matchMedia('(prefers-reduced-motion: reduce)').matches) return paint()
  document.startViewTransition(() => { paintNow(); paintNow() }).ready.catch(() => {})      // the second time with the size that is left
}

async function time(at) {
  my.again = null
  if (my.time) { my.time = my.play = null; return glide() }
  const id = my.open, mine = my.time = {address: '', ready: false, later: [], at: 0}
  my.play = null
  if (at > 0) tell({time: at})
  glide()
  try {
    const {address} = await wait('time', {of: id, theme: dark.matches ? 'dark' : 'light'})
    if (my.time !== mine) return
    mine.address = address
    paint()
    const data = Object.fromEntries(await Promise.all(my.seen.probes.filter(one => one.plays).map(async one => [one.name, await wait('replay', {of: id, probe: one.name})])))
    if (my.time === mine && Object.keys(data).length) mine.replay = {...replay.start(data, my.seen.recordings.map(one => one.path)), on: false}
  } catch (error) {
    if (my.time !== mine) return
    say(error.message)
    if (!mine.address) my.time = null
  }
  paint()
}

function aside(of, done = false) {
  if (my.time && my.open === of) { my.again = {of, at: my.time.at, done}; my.time = my.play = null; glide() }
  else if (my.again) Object.assign(my.again, {done, fresh: false})
}

function back() {
  const {again, seen} = my
  if (again?.fresh && again.of === my.open && seen?.timed && !my.time && !my.asks && !my.busy) time(again.at)
}

// What viz should show: {unit: [plot, number]}, or nothing of it with [], and {time, span, sync}
function tell(said) {
  if (!my.time) return
  if (!my.time.ready) return my.time.later.push(said)
  document.querySelector('iframe').contentWindow.postMessage(said, my.time.address)
}

const SHANK = 10000         // as in when.py
const plotted = (probe, unit) => tell({unit: [`${probe} units`, unit[6] * SHANK + unit[4]]})

addEventListener('message', event => {
  const mine = my.time, frame = document.querySelector('iframe')
  if (!mine?.address || event.source !== frame?.contentWindow || event.origin !== new URL(mine.address).origin) return
  const {ready, time, playing, selection} = event.data
  if (ready) { mine.ready = true; mine.later.splice(0).forEach(tell); paint() }
  if (playing != null) mine.playing = playing
  if (time != null) mine.at = time
  if (mine.replay && (time != null || playing != null)) {      // while viz plays, the units light up here too
    if (time != null) mine.replay.at = Math.max(0, Math.min(time, mine.replay.all * .9999))
    my.play = mine.playing ? mine.replay : null
    light()
    paint()
  }
  const [plot, number] = selection ?? [], probe = plot?.match(/^(.*) units$/)?.[1]
  const unit = probe && my.probes[`${my.open} ${probe}`]?.units?.find(one => one[6] * SHANK + one[4] === number)
  if (unit && !(my.unit?.probe === probe && same(my.unit.unit, unit))) look(probe, unit)
})
dark.addEventListener('change', () => { if (my.time) { const {at} = my.time; my.time = null; time(at) } })

const figure = name => document.querySelector(`.probe[data-name="${CSS.escape(name)}"] .figure`)

// The dots as they are at this moment of the replay, or as always
function light() {
  for (const {name} of my.seen?.probes ?? []) {
    const box = figure(name), circles = box?.querySelectorAll('.units circle'), at = areas.get(name), lit = my.play?.data[name]
    if (!circles?.length || circles.length !== at?.dots.length) continue
    if (lit) replay.show(my.play, name, circles, at)
    else if (box.lit) replay.clear(circles)
    box.lit = Boolean(lit)
  }
}

// What is drawn over the picture of a probe: another session, and where the open unit can be heard
function cover() {
  for (const {name, colour} of my.seen?.probes ?? []) {
    const box = figure(name), at = areas.get(name), found = my.probes[`${my.open} ${name}`]
    if (!box?.querySelector('.print') || !at) continue
    const other = my.other?.probes?.[name], mine = my.unit?.probe === name ? my.unit : null, dot = mine && at.dots.find(one => same(one.unit, mine.unit))
    const drawn = [my.other?.id, Boolean(other), mine?.unit[4], mine?.unit[6], Boolean(mine?.found), at.width, at.height, found?.stamp].join()
    if (box.covered === drawn && box.at === at) continue
    if (box.at !== at) { my.pointed[name] = null; ['cx', 'cy'].forEach(side => box.querySelector('.ring').setAttribute(side, -9)) }
    Object.assign(box, {covered: drawn, at})
    draw(box.querySelector('.other'), other && found && other.shanks === found.shanks ? rings(at, other) : [])
    draw(box.querySelector('.print'), mine && found ? [...(mine.found?.sizes ? footprint(at, found, mine.found.sizes) : []),
      dot && h('circle.chosen', {cx: dot.x, cy: dot.y, r: at.round + 3})].filter(Boolean) : [])
  }
}

const same = (one, other) => one[4] === other[4] && one[6] === other[6]

async function look(probe, unit) {
  if (!unit) return
  const mine = my.unit = {probe, unit, found: null}
  my.sheet = {kind: 'unit'}
  plotted(probe, unit)
  paint()
  try { mine.found = await wait('unit', {of: my.open, probe, unit: unit[4], folder: unit[6]}) } catch (error) { mine.trouble = error.message }
  paint()
}

const clock = probe => async () => {
  sheet('clock', probe)()
  const mine = my.sheet
  my.clock = null
  if (!mine) return
  let found
  try { found = await wait('clock', {of: my.open, probe}) } catch (error) { found = {trouble: error.message} }
  if (mine === my.sheet) my.clock = found
  paint()
}

let pointing
function compare(one) {
  clearTimeout(pointing)
  if (my.other) { my.other = null; paint() }
  if (!one || one.id === my.open || !one.counts.length || !my.seen) return
  pointing = setTimeout(async () => {
    const mine = my.other = {id: one.id, name: one.name, probes: {}}
    await Promise.all(my.seen.probes.map(({name}) => wait('probe', {of: one.id, probe: name}).then(found => { if (found.units) mine.probes[name] = found }, () => {})))
    if (my.other === mine) paint()
  }, 200)
}

// ── The list ──────────────────────────────────────────────────

const list = () => h('nav', {'aria-label': 'Sessions'},
  h('ol', {onkeydown: walk}, (my.list?.sessions ?? []).map(one => {
    const now = one.id === my.open && my.seen ? {...one, ...my.seen.line, ...(my.seen.fresh ? {tone: 'new', says: 'new'} : {})} : one
    return h('li', {key: one.id}, h(`button.${now.tone}`, {onclick: () => { compare(); if (my.list.ready) my.first = false; open(one.id) }, onpointerenter: event => event.pointerType === 'mouse' && compare(one), onpointerleave: () => compare(), 'aria-current': one.id === my.open && !my.first ? 'true' : null, title: now.name},
      h('span', {}, now.name),
      now.counts.length ? h('b', {title: 'Good units of each probe'}, now.counts.map(([colour, count]) => h(`i.c${colour || 'none'}`, {}, count))) : h('small', {}, now.says),
      now.part != null && h('span.row', {'aria-hidden': 'true'}, squares(ROW, Math.floor(now.part * ROW), 'run'))))
  })),
  my.list && (my.list.folders.raw || my.list.sessions.length > 0) && !my.first && h('button.raw', {onclick: () => { setup.choose(shared); setup.learn(shared); sheet('folders')() }, 'aria-expanded': String(my.sheet?.kind === 'folders')},
    h('small', {}, my.list.away ? 'The recordings cannot be reached' : 'New recordings from'), h('span', {title: my.list.folders.raw}, my.list.folders.raw.split(/[\\/]/).filter(Boolean).slice(-2).join(' / ') || 'Choose a folder')))

function walk(event) {
  const step = {ArrowDown: 1, ArrowUp: -1}[event.key], all = [...event.currentTarget.querySelectorAll('button')]
  if (!step) return
  event.preventDefault()
  const next = all[all.indexOf(document.activeElement) + step]
  next?.focus()
  next?.click()
}

// ── The session ───────────────────────────────────────────────

const GO = {start: 'Starting', stop: 'Stopping'}

function top(seen) {
  const {go} = seen, [verb, words] = go.do ?? []
  return h('header', {},
    h('h1', {}, seen.name),
    my.asks ? asks(my.asks) : h('div.go', {key: 'go'},
      h(`p${go.wrong ? '.bad' : ''}`, {}, my.busy ? `${my.busy} …` : go.says, !my.busy && go.more && h('small', {}, go.more),
        !my.busy && my.space.map(words => h('small.bad', {}, words))),
      verb && h(`button.main${verb === 'open' ? '.calm' : ''}`, {disabled: Boolean(my.busy), onclick: () => act(verb, {}, {busy: GO[verb], needs: verb === 'start'})}, words)),
    recordings(seen),
    h('div.more', {}, (seen.timed || seen.locked) && h('button', {key: 'time', disabled: !seen.timed, title: seen.timed ? 'The recordings, the ADC and the spikes over time, in viz' : my.again ? 'viz comes back when this is done' : 'viz can open again when this is done', onclick: () => time(), 'aria-expanded': String(Boolean(my.time))}, 'viz'),
      my.play && !my.time && h('button', {key: 'end', onclick: end}, 'End'),
      !my.time && seen.probes.some(one => one.plays) && h('button', {key: 'play', disabled: Boolean(my.busy), title: 'See the units fire, from the beginning to the end', onclick: play}, my.play?.on ? 'Pause' : my.play ? 'Go on' : 'Play'),
      h('button', {onclick: my.sheet?.kind === 'log' ? close : sheet('log'), 'aria-expanded': String(my.sheet?.kind === 'log')}, 'Log'),
      h('button', {onclick: sheet('settings'), 'aria-expanded': String(my.sheet?.kind === 'settings')}, 'Settings')))
}

const asks = asked => h('div.go.asks', {key: 'asks', role: 'alertdialog', 'aria-label': asked.title},
  h('p', {}, asked.title, h('small', {}, asked.text)),
  h('button', {onclick: () => { my.asks = null; paint() }}, 'Cancel'),
  h('button.main.calm', {disabled: !my.ripe, onclick: () => asked.again ? act('again', {probe: asked.again, sure: true}, {busy: 'Starting'})
    : act('start', {replace: asked.replace}, {busy: 'Starting', needs: true})}, asked.again ? 'Sort again' : 'Replace'),
  asked.replace && h('button.main', {disabled: !my.ripe, onclick: () => act('both', {}, {busy: 'Starting', needs: true})}, 'Keep both'))

const two = n => String(n).padStart(2, '0')
const span = s => s < 3600 ? `${Math.floor(s / 60)}:${two(Math.floor(s % 60))}` : `${Math.floor(s / 3600)}:${two(Math.floor(s / 60) % 60)}:${two(Math.floor(s % 60))}`

// The recordings of a session in their order. Drag one to another place, or use the arrow keys
function recordings(seen) {
  const own = seen.recordings, loose = my.list?.loose ?? [], can = !seen.locked && !my.play, [playing, at] = my.play ? replay.now(my.play) : []
  const keys = (one, i) => event => {
    const to = {ArrowLeft: i - 1, ArrowRight: i + 1}[event.key]
    if (to >= 0 && to < own.length) act('recording', {recording: one.path, to})
    else if (event.key === 'Delete' && own.length > 1) act('recording', {recording: one.path})
  }
  const there = i => my.time ? tell({time: own[i].at}) : (replay.jump(my.play, i), light(), paint())
  return h('ol.recordings', {'aria-label': 'Recordings'}, own.map((one, i) => h(`li${one.missing ? '.bad' : ''}${i === playing ? '.playing' : ''}`, {
    key: one.path, title: one.missing || one.path, onclick: my.play || my.time?.ready ? () => there(i) : null, draggable: can && own.length > 1 ? 'true' : null, tabindex: can && own.length > 1 ? 0 : null, onkeydown: can ? keys(one, i) : null,
    ondragstart: event => event.dataTransfer.setData('text/plain', one.path), ondragover: event => can && event.preventDefault(),
    ondrop: event => { event.preventDefault(); const path = event.dataTransfer.getData('text/plain'); if (own.some(o => o.path === path) && path !== one.path) act('recording', {recording: path, to: i}) }},
    one.name, h('small', {}, i === playing ? `${span(at)} of ${one.long}` : one.long), can && own.length > 1 && h('button.x', {'aria-label': `Leave out ${one.name}`, title: 'Leave out', tabindex: -1, onclick: () => act('recording', {recording: one.path})}))),
    can && loose.some(one => !own.some(o => o.path === one.path)) && h('li.add', {key: 'add'},
      h('button', {onclick: () => { my.adding = !my.adding; paint() }, 'aria-expanded': String(my.adding)}, 'Add'),
      my.adding && h('div.menu', {}, loose.filter(one => !own.some(o => o.path === one.path)).map(one =>
        h('button', {key: one.path, disabled: Boolean(one.missing), title: one.missing || one.path, onclick: () => { my.adding = false; act('recording', {recording: one.path, to: 'time'}) }}, one.name)))))
}

// ── How far it is ─────────────────────────────────────────────
// A row of squares for each probe, a group for each step: those in the colour of the probe are done, the yellow one is now.

const ROW = 24         // squares of a run in the list

const squares = (all, full, tone) => Array.from({length: all}, (_, i) => h(`i${tone === 'done' || i < full ? '.full' : tone === 'run' && i === full ? '.on' : tone === 'bad' && i === full ? '.wrong' : ''}`))

const blocks = groups => groups?.length > 0 && h('div.row', {role: 'img', 'aria-label': groups.map(one => one.title).join(', ')},
  groups.map(one => h('span', {key: one.step, title: one.title, style: `flex:0 1 ${one.squares * 14 - 2}px`}, squares(one.squares, one.full, one.tone))))

// ── The probes ────────────────────────────────────────────────

function probe(one, seen, size, largest) {
  const key = `${my.open} ${one.name}`, found = my.probes[key], pointed = my.pointed[one.name]
  const unit = pointed && found?.units?.includes(pointed.unit) ? pointed.unit : null
  let drawn
  if (found?.contacts?.length && size[0] > 80 && size[1] > 80) {
    const name = [key, found.stamp, size, largest, one.part, one.colour].join(), before = pictures.get(key)
    if (before?.name !== name || before.found !== found) {
      const at = places(found, ...size, largest)
      areas.set(one.name, at)
      pictures.set(key, {name, found, drawn: picture(found, one, at, one.name)})
    }
    areas.set(one.name, areas.get(one.name) ?? places(found, ...size, largest))
    drawn = pictures.get(key).drawn
  }
  const point = event => {
    const box = event.currentTarget.getBoundingClientRect(), at = areas.get(one.name), dot = at && nearest(at, event.clientX - box.left, event.clientY - box.top)
    const ring = event.currentTarget.querySelector('.ring')
    ring?.setAttribute('cx', dot?.x ?? -9)
    ring?.setAttribute('cy', dot?.y ?? -9)
    if (dot?.unit !== my.pointed[one.name]?.unit) { my.pointed[one.name] = dot; paint() }
  }
  const other = my.other?.probes?.[one.name], moved = my.play?.data[one.name] && replay.moved(my.play, one.name)
  const words = unit ? h('span', {}, `Unit ${unit[4]}, ${unit[3] ? 'good' : 'not good'}`, h('small', {}, `${unit[5].toLocaleString('en')} spikes, ${Math.round(unit[1])} µm above the tip`))
    : other ? h('span', {}, one.small, h('small', {}, `${other.units.filter(unit => unit[3]).length} in ${my.other.name}, the rings`))
    : moved ? h('span', {}, `Tissue ${Math.abs(moved[0]) < .5 ? 'in place' : `${Math.abs(moved[0]).toFixed(0)} µm ${moved[0] > 0 ? 'up' : 'down'}`}`, h('small', {}, `moves over ${moved[1].toFixed(0)} µm in all`)) : h('span', {}, one.small)
  const keys = event => {
    const way = {ArrowUp: 1, ArrowDown: -1, Enter: 0}[event.key], at = areas.get(one.name)
    if (way == null || !at) return
    event.preventDefault()
    look(one.name, next(at, my.unit?.probe === one.name ? my.unit.unit : null, way))
  }
  return h(`section.probe.c${one.colour || 'none'}${one.off ? '.off' : ''}`, {key: one.name, 'data-name': one.name, 'aria-label': one.label},
    h('header', {}, h('h2', {}, one.label),
      !seen.locked && h('button', {onclick: () => act('probe', {probe: one.name, on: one.off})}, one.off ? 'Take along' : 'Leave out')),
    h(`p.found.${one.tone}`, {}, one.big && h('strong', {}, one.big),
      words),
    h('div.blocks', {}, blocks(one.blocks)),
    h('div.figure', {onpointermove: point, onpointerleave: point, class: `${found?.new ? 'new' : ''} ${unit ? 'at' : ''}`.trim(), onclick: () => look(one.name, my.pointed[one.name]?.unit),
      onkeydown: keys, tabindex: found?.units?.length ? 0 : null, role: found?.units?.length ? 'group' : null, 'aria-label': found?.units?.length ? `Units of ${one.label}. Arrow up and down go through the good ones` : null}, drawn),
    h('dl', {}, one.rows.map(row => h(`div.${row.tone}`, {key: row.what, title: row.title}, h('dt', {}, row.what), h('dd', {}, row.opens ? h('button', {onclick: clock(one.name), 'aria-expanded': String(my.sheet?.kind === 'clock' && my.sheet.probe === one.name)}, row.says) : row.says, row.why && h('small', {}, row.why))))),
    h('div.notes', {}, one.why && h(`p.why.${one.tone}`, {}, one.why), one.note && h('p.why', {}, one.note)),
    h('footer', {}, [one, ...one.rows].some(row => row.tone === 'bad') && h('button', {onclick: sheet('log', one.name)}, 'Show the log'),
      one.again && h('button', {onclick: () => act('again', {probe: one.name})}, 'Sort again')))
}

// The same for all probes, or one with few units would look like one with many
let sized = {}
function dotSize(all, size) {
  if (sized.size !== String(size) || sized.all.length !== all.length || sized.all.some((found, i) => found !== all[i]))
    sized = {size: String(size), all, largest: Math.min(...all.map(found => places(found, ...size).step), 11)}
  return sized.largest
}

function stage() {
  const {seen} = my
  if (my.list && (my.first || !my.open)) return welcome()
  if (my.trouble) return h('article', {key: 'stage'}, h('div.empty', {}, h('h1', {}, my.list?.sessions.find(one => one.id === my.open)?.name), h('p.bad', {}, my.trouble)))
  if (!seen) return h('article', {key: 'stage'}, h('div.empty', {}, h('p', {}, my.late ? 'Waiting for the server …' : 'Reading …')))
  const many = Math.max(seen.probes.length, 1), {size} = my
  const largest = dotSize(seen.probes.map(one => my.probes[`${my.open} ${one.name}`]).filter(found => found?.units), size)
  return h('article', {key: 'stage'}, top(seen),
    h('div.both', {class: my.time ? 'timed' : ''}, h('div.probes', {style: `--many:${many}`}, seen.probes.map(one => probe(one, seen, size, largest))),
      my.time && h('div.time', {key: 'time'}, !my.time.ready && h('p.note', {key: 'wait'}, 'Starting viz …'), my.time.address && h('iframe', {key: my.time.address, class: my.time.ready ? 'ready' : '', src: my.time.address, title: 'viz: the session over time'}))),
    (seen.adc || seen.adc_blocks.length > 0) && h(`div.adc.${seen.adc?.tone ?? ''}`, {key: 'adc'}, h('b', {}, 'ADC'), blocks(seen.adc_blocks),
      seen.adc && h('span', {}, seen.adc.says, seen.adc.why && h('small', {}, seen.adc.why), seen.adc.tone === 'bad' && h('button', {onclick: sheet('log', 'OneBox-ADC')}, 'Show the log'))))
}

// The first time there is nothing to show, so it asks for the three folders
const shared = {wait, act, paint, say}

function begin() {
  const {raw, local_output: results} = my.list.folders, next = !raw ? 'raw' : !results ? 'local_output' : 'remote_output'
  setup.choose(shared, next, next, my.list.folders[next])
  setup.learn(shared)
}

const welcome = () => h('article', {key: 'welcome'}, my.first ? h('div.empty.first', {key: 'first'}, h('h1', {}, 'Set up the pipeline'), setup.folders(shared, my.list.folders, {first: true, done: () => { my.first = false }}))
  : h('div.empty', {key: 'none'}, h('h1', {}, 'No new recordings'), h('p', {}, my.list.away || `A recording shows up here as soon as it is in ${my.list.folders.raw}`)))

// ── The sheet on the right: a log or settings ─────────────────

function folder(label, name, value, set, more) {
  const key = `${my.open} ${name}`, opened = setup.chooses(key)
  return h('div', {key: name}, h('label', {}, label, h('span.folder', {},
    h('input', {value, placeholder: more, spellcheck: 'false', onchange: event => set(event.target.value.trim())}),
    h('button', {type: 'button', 'aria-expanded': String(opened), onclick: () => opened ? setup.choose(shared) : setup.choose(shared, key, name, value)}, 'Browse'))),
    opened && setup.picker(shared, name, at => { setup.choose(shared); set(at) }))
}

const choice = (label, options, now, set, locked) => h('div.choice', {role: 'group', 'aria-label': label}, h('span', {}, label), h('span', {}, options.map(([value, words]) =>
  h('button', {type: 'button', disabled: locked, 'aria-pressed': String(value === now), onclick: () => value !== now && set(value)}, words))))

function settings() {
  const {seen} = my, said = seen.settings, locked = seen.locked, set = name => value => act('set', {name, value})
  return [locked && h('p.note', {}, 'Nothing can be changed while it is in the line.'), h('form', {onsubmit: event => event.preventDefault(), inert: locked, key: seen.id},
    h('label', {key: 'name'}, 'Name', h('input', {value: said.run_name, disabled: said.keeps_name, title: said.keeps_name ? 'The results are in a folder with this name' : null, spellcheck: 'false',
      onchange: event => set('run_name')(event.target.value.trim())})),
    folder('Results', 'local_output', said.local_output, set('local_output')),
    folder('Copy to', 'remote_output', said.remote_output, set('remote_output'), 'nowhere'),
    said.remote_output && choice('Joined recordings', [[true, 'Copy'], [false, 'Keep here']], said.copy_joined, set('copy_joined')),
    said.remote_output && choice('Files that are there', [['newer', 'Update'], ['skip-all', 'Keep'], ['all', 'Overwrite']], said.copy_mode, set('copy_mode')),
    choice('Shanks', [[false, 'Sort together'], [true, 'Sort each']], said.per_shank, set('per_shank')),
    h('label', {key: 'eeg'}, 'EEG, samples per second', h('input', {value: said.target_fs, placeholder: 'no EEG', inputmode: 'decimal',
      onchange: event => set('target_fs')(event.target.value.trim() === '' ? null : Number(event.target.value.replace(',', '.')) || event.target.value)})),
    !seen.fresh && !seen.id.startsWith('line:') && h('button.remove', {type: 'button', onclick: () => act('remove', {}, {then: answer => answer.error || open('')})}, 'Remove from the list'),
    !seen.fresh && !seen.id.startsWith('line:') && h('p.note', {}, 'The results stay in their folder.'))]
}

const logs = () => [h('div.pick', {role: 'group', 'aria-label': 'Log of'}, [['', 'All'], ...my.seen.probes.map(one => [one.name, one.label]), ...(my.seen.has_adc ? [['OneBox-ADC', 'ADC']] : [])].map(([name, words]) =>
  h('button', {'aria-pressed': String((my.sheet.probe ?? '') === name), onclick: () => (my.sheet.probe ?? '') !== name && sheet('log', name || undefined)()}, words))), log()]

const log = () => !my.log ? h('p.note', {}, 'Reading …') : !my.log.some(part => part.lines.length) ? h('p.note', {}, 'Nothing has run yet.')
  : h('div.lines', {key: `log ${my.open} ${my.sheet.probe}`, tabindex: 0}, my.log.map(part => [part.step && h('h3', {key: part.step}, part.step),
    part.lines.map(([at, who, words, wrong]) => h(`p${wrong ? '.bad' : ''}`, {}, h('time', {}, at), who && h('b', {}, who), h('span', {}, words)))]))

const facts = all => h('dl', {}, all.map(([what, value, title]) => h('div', {key: what, title}, h('dt', {}, what), h('dd', {}, value))))

function unitSheet() {
  const {probe, unit, found, trouble} = my.unit, seen = my.probes[`${my.open} ${probe}`]
  if (trouble) return h('p.bad', {}, trouble)
  if (!found) return h('p.note', {}, 'Reading its spikes …')
  return [found.sizes ? waves(found, seen.contacts) : h('p.note', {}, 'Its spikes cannot be drawn, because the joined recording is not on this computer.'),
    facts([found.sizes && ['Size', `${Math.round(Math.max(...found.sizes))} µV`, 'From the lowest to the highest point of its mean spike, where it is largest'], ['Place', `${Math.round(unit[1])} µm above the tip${seen.shanks > 1 ? `, shank ${unit[2] + 1}` : ''}`],
      ['Fires', `${(found.spikes / found.seconds).toPrecision(2) * 1} times per second`, `${found.spikes.toLocaleString('en')} spikes`],
      ['Too early', `${(found.early * 100).toFixed(1)} % of its spikes`, 'They come less than 2 ms after the one before, which one neuron alone hardly does']].filter(Boolean)), again(found.lags),
    h('p.note', {}, 'Time from each of its spikes to its others')]
}

function clockSheet() {
  const found = my.clock, {seen} = my
  if (!found) return h('p.note', {}, 'Reading the pulses …')
  if (found.trouble) return h('p.bad', {}, found.trouble)
  return [found.recordings.map((one, i) => h('section', {key: i}, h('h3', {}, one.name), one.pulses ? pulses(one) : null, one.outside[0] + one.outside[1] > 0 && h('p.bad', {}, `${one.outside[0] + one.outside[1]} land farther away`),
    facts([['Pulses', one.pulses.toLocaleString('en')], one.worst && ['Worst', `${Math.abs(one.worst[0]) >= 1000 ? `${(Math.abs(one.worst[0]) / 1000).toFixed(1)} ms` : `${Math.round(Math.abs(one.worst[0]))} µs`} ${one.worst[0] < 0 ? 'early' : 'late'}, at ${span(one.worst[1])}`, 'Since the start of this recording'],
      one.gains !== null && ['Probe clock', `${Math.abs(one.gains) < .05 ? 'as fast as the ADC' : `${Math.abs(one.gains).toFixed(1)} ms per hour ${one.gains > 0 ? 'fast' : 'slow'}`}`, 'Before the correction']].filter(Boolean)), one.worst && seen.timed && h('button.quiet', {onclick: async () => {
      const go = {time: one.worst[2], span: .5, sync: true}
      if (!my.time) time()
      tell(go)
    }}, 'See it in viz'))),
    found.plot && h('a', {href: `/drift.png?${new URLSearchParams({of: my.open, probe: my.sheet.probe})}`, target: '_blank'}, 'Drift over time')]
}

function side() {
  const {sheet: now, seen} = my
  if (!now || now.kind !== 'folders' && !seen) return null
  const label = name => seen?.probes.find(one => one.name === name)
  const [title, body, colour] = {unit: () => [`Unit ${my.unit.unit[4]}, ${my.unit.unit[3] ? 'good' : 'not good'}`, unitSheet(), label(my.unit.probe)?.colour], clock: () => [`Clock of ${label(now.probe)?.label}`, clockSheet(), label(now.probe)?.colour],
    log: () => ['Log', logs()], settings: () => ['Settings', settings()], folders: () => ['Folders for new sessions', setup.folders(shared, my.list.folders)]}[now.kind]()
  return h(`aside.${now.kind}.c${colour || 'none'}`, {key: now.kind, 'aria-label': title}, h('header', {}, h('h2', {}, title), h('button.x', {'aria-label': 'Close', title: 'Close', onclick: close})), body)
}

// ── Drawing ───────────────────────────────────────────────────

let asked = false
function paint() {
  if (!asked) requestAnimationFrame(() => { asked = false; paintNow() })
  asked = true
}

function paintNow() {
  const old = document.querySelector('.lines'), end = old && old.scrollTop + old.clientHeight > old.scrollHeight - 30
  const toast = my.gone ? 'The page has no connection. Start it again with the command gui' : my.says || (my.late && my.seen ? 'Waiting for the server …' : '')
  draw(document.body, [h('main', {class: my.sheet ? 'two' : ''}, list(), stage(), side()), toast && h(`p.toast${my.says || my.gone ? '.bad' : ''}`, {role: 'status'}, toast)].filter(Boolean))
  const now = document.querySelector('.lines')
  if (now && now !== old && my.sheet.probe) (now.querySelector('.bad') ?? now.lastElementChild).scrollIntoView({block: 'center'})      // what went wrong
  else if (now && (end || now !== old)) now.scrollTop = now.scrollHeight
  if (my.time && my.seen && !my.seen.timed) aside(my.open, true)       // it is being sorted again
  back()
  light()
  cover()
  document.title = my.seen ? `${my.seen.name}` : 'Pipeline'
  measure()
}

// A picture fills what the words leave of the window
const watch = new ResizeObserver(measure)
function measure() {
  const all = document.querySelector('.probes'), figures = [...document.querySelectorAll('.figure')]
  if (!all || !figures.length) return
  if (watch.all !== all) { watch.disconnect(); watch.observe(all); watch.all = all }
  const size = [figures[0].clientWidth, Math.min(...figures.map(one => one.clientHeight))]
  if (size.some((value, i) => Math.abs(value - my.size[i]) >= 1)) { my.size = size; paint() }
}

addEventListener('keydown', event => {
  const typing = event.target.closest?.('input,button,a')
  if (event.key === ' ' && !typing && !my.time && (my.play || my.seen?.probes.some(one => one.plays)) && !my.busy) { event.preventDefault(); return play() }
  if (my.play && !my.time && !typing && ['ArrowLeft', 'ArrowRight'].includes(event.key)) {
    my.play.at = Math.max(0, Math.min(my.play.all * .999, my.play.at + my.play.all * (event.key === 'ArrowLeft' ? -.02 : .02)))
    return paint()
  }
  if (event.key !== 'Escape') return
  if (my.asks || my.adding) Object.assign(my, {asks: null, adding: false})
  else if (my.sheet) return close()
  else if (my.time) return time()
  else my.play = null
  paint()
})
addEventListener('hashchange', () => open(decodeURIComponent(location.hash.slice(1))))
document.addEventListener('visibilitychange', () => document.hidden || refresh())
paint()
