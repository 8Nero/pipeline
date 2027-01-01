// The page: the list of sessions on the left, and the probes of the open one. It asks the server every second how things are and draws
// the answer. All words and all decisions come from view.py and server.py, here is only what belongs to this window.
import {draw, h} from '/draw.js'
import {nearest, picture, places} from '/probe.js'

const my = {open: decodeURIComponent(location.hash.slice(1)), list: null, seen: null, probes: {}, space: [], log: null, sheet: null, asks: null, ripe: true,
  says: '', late: false, busy: '', trouble: '', adding: false, pointed: {}, size: [0, 0], turn: 0, following: null}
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
  my.slow = late
  if (!found.sessions.some(one => one.id === my.open) && !my.open.startsWith('line:')) {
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
let last = Promise.resolve(true)
function act(verb, said = {}, {busy = '', needs = false, then} = {}) {
  const of = my.open, turn = last
  return last = (async () => {
    const worked = await turn
    if (needs && !worked) return true
    if (busy) { my.busy = busy; paint() }
    let answer
    try {
      const id = of.startsWith('new:') && my.following?.[0] === of ? my.following[1] : of
      answer = await (await fetch(`/${verb}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({of: id, ...said})})).json()
    } catch { answer = {error: 'The page has no connection. Start it again with the command gui'} }
    my.busy = ''
    my.turn++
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
  Object.assign(my, {open: id, seen: same ? my.seen : null, asks: null, trouble: '', adding: false, late: false, space: [], log: null, turn: my.turn + 1})
  if (!same) my.sheet = null
  history.replaceState(null, '', id ? `#${encodeURIComponent(id)}` : '#')
  refresh()
  paint()
}

const sheet = (kind, probe) => () => {
  my.sheet = my.sheet?.kind === kind && my.sheet.probe === probe ? null : {kind, probe}
  my.log = null
  soon[3]()
  paint()
}
const close = () => { my.sheet = null; paint() }

// ── The list ──────────────────────────────────────────────────

const list = () => h('nav', {'aria-label': 'Sessions'},
  h('ol', {onkeydown: walk}, (my.list?.sessions ?? []).map(one => {
    const now = one.id === my.open && my.seen ? {...one, ...my.seen.line, ...(my.seen.fresh ? {tone: 'new', says: 'new'} : {})} : one
    return h('li', {key: one.id}, h(`button.${now.tone}`, {onclick: () => open(one.id), 'aria-current': one.id === my.open ? 'true' : null, title: now.name},
      h('span', {}, now.name),
      now.counts.length ? h('b', {title: 'Good units of each probe'}, now.counts.map(([colour, count]) => h(`i.c${colour || 'none'}`, {}, count))) : h('small', {}, now.says)))
  })),
  my.list && (my.list.folders.raw || my.list.sessions.length > 0) && h('button.raw', {onclick: sheet('folders'), 'aria-expanded': String(my.sheet?.kind === 'folders')},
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
    h('div.more', {}, h('button', {onclick: my.sheet?.kind === 'log' ? close : sheet('log'), 'aria-expanded': String(my.sheet?.kind === 'log')}, 'Log'),
      h('button', {onclick: sheet('settings'), 'aria-expanded': String(my.sheet?.kind === 'settings')}, 'Settings')))
}

const asks = asked => h('div.go.asks', {key: 'asks', role: 'alertdialog', 'aria-label': asked.title},
  h('p', {}, asked.title, h('small', {}, asked.text)),
  h('button', {onclick: () => { my.asks = null; paint() }}, 'Cancel'),
  h('button.main.calm', {disabled: !my.ripe, onclick: () => asked.again ? act('again', {probe: asked.again, sure: true}, {busy: 'Starting'})
    : act('start', {replace: asked.replace}, {busy: 'Starting', needs: true})}, asked.again ? 'Sort again' : 'Replace'),
  asked.replace && h('button.main', {disabled: !my.ripe, onclick: () => act('both', {}, {busy: 'Starting', needs: true})}, 'Keep both'))

// The recordings of a session in their order. Drag one to another place, or use the arrow keys
function recordings(seen) {
  const own = seen.recordings, loose = my.list?.loose ?? [], can = !seen.locked
  const keys = (one, i) => event => {
    const to = {ArrowLeft: i - 1, ArrowRight: i + 1}[event.key]
    if (to >= 0 && to < own.length) act('recording', {recording: one.path, to})
    else if (event.key === 'Delete' && own.length > 1) act('recording', {recording: one.path})
  }
  return h('ol.recordings', {'aria-label': 'Recordings'}, own.map((one, i) => h(`li${one.missing ? '.bad' : ''}`, {
    key: one.path, title: one.missing || one.path, draggable: can && own.length > 1 ? 'true' : null, tabindex: can && own.length > 1 ? 0 : null, onkeydown: can ? keys(one, i) : null,
    ondragstart: event => event.dataTransfer.setData('text/plain', one.path), ondragover: event => can && event.preventDefault(),
    ondrop: event => { event.preventDefault(); const path = event.dataTransfer.getData('text/plain'); if (own.some(o => o.path === path) && path !== one.path) act('recording', {recording: path, to: i}) }},
    one.name, h('small', {}, one.long), can && own.length > 1 && h('button.x', {'aria-label': `Leave out ${one.name}`, title: 'Leave out', tabindex: -1, onclick: () => act('recording', {recording: one.path})}))),
    can && loose.some(one => !own.some(o => o.path === one.path)) && h('li.add', {key: 'add'},
      h('button', {onclick: () => { my.adding = !my.adding; paint() }, 'aria-expanded': String(my.adding)}, 'Add'),
      my.adding && h('div.menu', {}, loose.filter(one => !own.some(o => o.path === one.path)).map(one =>
        h('button', {key: one.path, disabled: Boolean(one.missing), title: one.missing || one.path, onclick: () => { my.adding = false; act('recording', {recording: one.path, to: 'time'}) }}, one.name)))))
}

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
  return h(`section.probe.c${one.colour || 'none'}${one.off ? '.off' : ''}`, {key: one.name, 'aria-label': one.label},
    h('header', {}, h('h2', {}, one.label),
      !seen.locked && h('button', {onclick: () => act('probe', {probe: one.name, on: one.off})}, one.off ? 'Take along' : 'Leave out')),
    h(`p.found.${one.tone}`, {}, one.big && h('strong', {}, one.big),
      unit ? h('span', {}, `Unit ${unit[4]}, ${unit[3] ? 'good' : 'not good'}`, h('small', {}, `${unit[5].toLocaleString('en')} spikes, ${Math.round(unit[1])} µm above the tip`)) : h('span', {}, one.small)),
    h('div.figure', {onpointermove: point, onpointerleave: point, class: found?.new ? 'new' : ''}, drawn),
    h('dl', {}, one.rows.map(row => h(`div.${row.tone}`, {key: row.what, title: row.title}, h('dt', {}, row.what), h('dd', {}, row.says, row.why && h('small', {}, row.why))))),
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
  if (my.trouble) return h('article', {key: 'stage'}, h('div.empty', {}, h('h1', {}, my.list?.sessions.find(one => one.id === my.open)?.name), h('p.bad', {}, my.trouble)))
  if (!my.open && my.list) return welcome()
  if (!seen) return h('article', {key: 'stage'}, h('div.empty', {}, h('p', {}, my.late ? 'Waiting for the server …' : 'Reading …')))
  const many = Math.max(seen.probes.length, 1), {size} = my
  const largest = dotSize(seen.probes.map(one => my.probes[`${my.open} ${one.name}`]).filter(found => found?.units), size)
  return h('article', {key: 'stage'}, top(seen),
    h('div.probes', {style: `--many:${many}`}, seen.probes.map(one => probe(one, seen, size, largest))),
    seen.adc && h(`p.adc.${seen.adc.tone}`, {}, h('b', {}, 'ADC'), seen.adc.says, seen.adc.why && h('small', {}, seen.adc.why),
      seen.adc.tone === 'bad' && h('button', {onclick: sheet('log', 'OneBox-ADC')}, 'Show the log')))
}

// The first time there is nothing to show, so it asks for the three folders
const welcome = () => h('article', {key: 'welcome'}, h('div.empty', {},
  my.list.ready && my.list.folders.raw ? [h('h1', {}, 'No new recordings'), h('p', {}, my.list.away || `A recording shows up here as soon as it is in ${my.list.folders.raw}`)]
    : [h('h1', {}, 'Where are your recordings?'), folders()]))

// ── The sheet on the right: a log or settings ─────────────────

const folder = (label, title, value, set, more) => h('label', {key: label}, label, h('span.folder', {},
  h('input', {value, placeholder: more, spellcheck: 'false', onchange: event => set(event.target.value.trim())}),
  h('button', {type: 'button', onclick: () => act('browse', {title, start: value || ''}, {then: answer => answer.folder && set(answer.folder)})}, 'Browse')))

const folders = () => {
  const said = my.list.folders, set = name => value => act('folders', {[name]: value})
  return h('form', {onsubmit: event => event.preventDefault()},
    folder('Recordings', 'Folder with the recordings', said.raw, set('raw'), 'the folder where Open Ephys saves'),
    folder('Results', 'Folder for the results', said.local_output, set('local_output'), 'a folder on this computer'),
    folder('Copy to', 'Folder for the copies', said.remote_output, set('remote_output'), 'nowhere'))
}

const choice = (label, options, now, set, locked) => h('div.choice', {role: 'group', 'aria-label': label}, h('span', {}, label), h('span', {}, options.map(([value, words]) =>
  h('button', {type: 'button', disabled: locked, 'aria-pressed': String(value === now), onclick: () => value !== now && set(value)}, words))))

function settings() {
  const {seen} = my, said = seen.settings, locked = seen.locked, set = name => value => act('set', {name, value})
  return [locked && h('p.note', {}, 'Nothing can be changed while it is in the line.'), h('form', {onsubmit: event => event.preventDefault(), inert: locked, key: seen.id},
    h('label', {key: 'name'}, 'Name', h('input', {value: said.run_name, disabled: said.keeps_name, title: said.keeps_name ? 'The results are in a folder with this name' : null, spellcheck: 'false',
      onchange: event => set('run_name')(event.target.value.trim())})),
    folder('Results', 'Folder for the results', said.local_output, set('local_output')),
    folder('Copy to', 'Folder for the copy', said.remote_output, set('remote_output'), 'nowhere'),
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

function side() {
  const {sheet: now, seen} = my
  if (!now || now.kind !== 'folders' && !seen) return null
  const [title, body] = {log: () => ['Log', logs()], settings: () => ['Settings', settings()], folders: () => ['Folders for new sessions', folders()]}[now.kind]()
  return h(`aside.${now.kind}`, {key: now.kind, 'aria-label': title}, h('header', {}, h('h2', {}, title), h('button.x', {'aria-label': 'Close', title: 'Close', onclick: close})), body)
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
  if (event.key !== 'Escape') return
  if (my.asks || my.adding) Object.assign(my, {asks: null, adding: false})
  else my.sheet = null
  paint()
})
addEventListener('hashchange', () => open(decodeURIComponent(location.hash.slice(1))))
document.addEventListener('visibilitychange', () => document.hidden || refresh())
paint()
