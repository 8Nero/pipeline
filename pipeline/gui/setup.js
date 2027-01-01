// The folders for new sessions, and how to choose one. Each folder is one line, and the one that you choose now opens below its line. The
// first time they come one after the other.
import {h} from '/draw.js'

const FOLDERS = [
  {name: 'raw', label: 'Recordings', title: 'Where are your recordings?', hint: 'The folder where Open Ephys saves. New recordings in it show up by themselves.'},
  {name: 'local_output', label: 'Results', title: 'Where should the results go?', hint: 'A fast disk in this computer, with as much space as the recordings take.'},
  {name: 'remote_output', label: 'Copy to', title: 'Copy the results to a server?', hint: 'Every session is copied there when it is done.', none: 'No copy'}]

const open = {key: null, seen: null, making: false}         // the folder that is being chosen, and what is in it
let facts = {}, computer = null

// page: {wait, act, paint, say}, from page.js
async function go(page, name, at) {
  const key = open.key
  try {
    const seen = await page.wait('places', {at, name})
    if (key === open.key) Object.assign(open, {seen, making: false})
  } catch (error) { page.say(error.message) }
  page.paint()
}

export function choose(page, key, name, value) {
  Object.assign(open, {key, seen: null, making: false})
  page.paint()
  if (key) go(page, name, value ?? '')
}
export const chooses = key => open.key === key

// What is to say about the folders, and whether this computer can sort
export async function learn(page) {
  page.wait('chosen').then(found => { facts = found; page.paint() }, () => {})
  if (!computer?.good) page.wait('computer').then(found => { computer = found; page.paint() }, () => {})
}

// Walks through the folders of this computer. use: gets the one that you take
export function picker(page, name, use, none) {
  const {seen, making} = open, to = at => () => go(page, name, at)
  if (!seen) return h('div.picker', {key: 'picker'}, h('p.note', {}, 'Reading …'))
  const walk = event => {
    const step = {ArrowDown: 1, ArrowUp: -1}[event.key], all = [...event.currentTarget.querySelectorAll('button')]
    if (step) { event.preventDefault(); all[all.indexOf(document.activeElement) + step]?.focus() }
  }
  const make = event => {
    event.preventDefault()
    page.act('make', {at: seen.at, name: event.target.elements[0].value.trim()}, {then: answer => answer.folder && go(page, name, answer.folder)})
  }
  return h('div.picker', {key: 'picker'},
    h('input', {'aria-label': 'Folder', value: seen.at, placeholder: 'Choose below, or paste a folder', spellcheck: 'false', onchange: event => go(page, name, event.target.value.trim())}),
    h('ol.places', {key: seen.at, onkeydown: walk}, seen.up != null && h('li.up', {key: '..'}, h('button', {type: 'button', onclick: to(seen.up)}, 'Up')),
      seen.inside.map(one => h('li', {key: one.path}, h('button', {type: 'button', title: one.path, onclick: to(one.path)}, one.name))),
      seen.recordings.map(one => h('li.recording', {key: `recording ${one}`}, one))),
    making ? h('form.making', {key: 'making', onsubmit: make}, h('input', {'aria-label': 'Name of the new folder', placeholder: 'Name of the new folder', spellcheck: 'false', autofocus: true}), h('button.main.calm', {}, 'Create'),
      h('button.quiet', {type: 'button', onclick: () => { open.making = false; page.paint() }}, 'Cancel'))
      : h('div.take', {key: 'take'}, h('p', {}, seen.says),
        none && h('button.quiet', {type: 'button', onclick: () => use('')}, none),
        seen.good && name !== 'raw' && h('button.quiet', {type: 'button', onclick: () => { open.making = true; page.paint(); requestAnimationFrame(() => document.querySelector('.making input')?.focus()) }}, 'New folder'),
        h('button.main', {type: 'button', disabled: !seen.good, onclick: () => use(seen.at)}, 'Use this folder')))
}

const short = path => path.split(/[\\/]/).filter(Boolean).slice(-2).join(' / ') || path

// said: the folders as they are. first: whether they come one after the other, and then done() comes at the end
export function folders(page, said, {first = false, done} = {}) {
  const take = (one, i) => value => page.act('folders', {[one.name]: value}, {then: answer => {
    if (answer.error) return
    learn(page)
    const next = first && FOLDERS[i + 1]
    choose(page, next ? next.name : null, next?.name, next && said[next.name])
    if (first && !next) done()
  }})
  const at = FOLDERS.findIndex(one => one.name === open.key)
  return h('div.folders', {key: 'folders'}, FOLDERS.map((one, i) => h('section', {key: one.name, class: i === at ? 'open' : ''},
    i === at ? [h('h3', {}, one.title), h('p.note', {}, one.hint), picker(page, one.name, take(one, i), one.none)]
      : h('button.line', {disabled: first && i > at, onclick: () => choose(page, one.name, one.name, said[one.name]), title: said[one.name] || null}, h('span', {}, one.label),
        h('b', {}, said[one.name] ? short(said[one.name]) : first && i > at ? '' : one.none ?? 'Choose'), h('small', {}, said[one.name] ? facts[one.name] : '')))),
    h(`p.computer${computer && !computer.good ? '.bad' : ''}`, {}, computer ? computer.says : 'Looking for the graphics card …'))
}
