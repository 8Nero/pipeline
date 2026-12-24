// Draws a Neuropixels probe the way viz does: <probe-map data-map="...">, with what plots.probe_map() gives.
// The strength of a contact says what the sort has found there: a good unit, only other units, or none. The colours are in style.css.
const range = n => [...Array(n).keys()]
const LARGEST = 12, SCALE = 46                  // the largest a contact gets, and the room for the numbers of µm on the left
const TOP = 12, SHOULDER = 10, TIP = 16         // how far the outline goes on above the highest contact and below the lowest
const END = SHOULDER + TIP

// Where everything goes in w x h. dot: one pixel of the screen. The rows lie on whole ones, or uneven gaps would look like data.
function layout({shanks, columns, step, row, contacts}, w, h, dot) {
  const heights = contacts.map(c => c[3]), low = Math.min(...heights), high = Math.max(...heights)
  const snap = v => Math.round(v / dot) * dot
  const first = TOP + .5, below = END + (shanks > 1 ? 24 : 1)
  let scale = Math.min(1, (h - first - below) / (high - low || 1))      // never more than 1 pixel for 1 µm
  const even = Math.floor(row * scale / dot + 1e-6) * dot / row
  if (even >= .8 * scale) scale = even                                  // if that costs little height
  const slot = (w - SCALE) / shanks, room = .52 * slot / columns, apart = step * scale, gap = columns > 2 ? 2 : 3
  const between = apart < 2 * dot ? 0 : Math.max(dot, snap(Math.max(apart - LARGEST, apart - room, Math.min(1.6, .35 * apart))))
  const tall = Math.max(dot, snap(apart) - between)
  const usual = Math.min((26 - (columns - 1) * gap) / columns, tall < 5 ? 36 / tall : tall + 2)       // wider if they are flat
  const wide = Math.max(dot, snap(Math.min(LARGEST, room, Math.max(tall, usual))))
  const across = columns * (wide + gap) - gap, half = Math.ceil(across / 2 + 5.5), pitch = Math.min(slot, 2 * half + 26)
  const last = snap(first + (high - low) * scale)
  const middle = k => snap(SCALE - 9 + pitch * (k + .5)), at = um => last - (um - low) * scale
  return {
    low, high, scale, first, last, half, wide, middle, at, tall: Math.max(tall, Math.min(2, 1.5 * apart)),
    left: c => snap(middle(c[1]) - across / 2 + c[2] * (wide + gap)),
    top: c => snap(at(c[3]) - apart / 2 + 1e-6) + Math.floor(between / 2 / dot) * dot       // half a pixel always goes the same way
  }
}

const level = ([, , , , units, good], sorted) => !sorted || units && !good ? 'others' : units ? 'good' : 'none'
const says = (units, good) => units ? `${good} good of ${units}` : 'no units'

customElements.define('probe-map', class extends HTMLElement {
  static observedAttributes = ['data-map']
  #map
  #place
  #size = new ResizeObserver(() => this.#draw())
  #screen

  connectedCallback() {
    this.#size.observe(this)
    this.#watch()
    this.onpointermove = e => this.#point(e)
    this.onpointerleave = () => this.#tell()
  }
  disconnectedCallback() {
    this.#size.disconnect()
    this.#screen.onchange = null
  }
  attributeChangedCallback() {
    this.#map = JSON.parse(this.dataset.map)
    if (this.isConnected) this.#draw()
  }

  // Another screen can have other pixels, and then the rows need new places.
  #watch() {
    this.#screen = matchMedia(`(resolution: ${devicePixelRatio}dppx)`)
    this.#screen.onchange = () => { this.#watch(); this.#draw() }
  }

  #draw() {
    const w = this.clientWidth, h = this.clientHeight, {shanks, sorted, contacts} = this.#map
    if (!w || !h) return
    const {low, high, scale, first, last, half, wide, tall, middle, at, left, top} = this.#place = layout(this.#map, w, h, 1 / devicePixelRatio)
    const outline = k => {
      const [l, r] = [middle(k) - half + .5, middle(k) + half - .5]
      return `M${l} ${first - TOP}H${r}V${last + SHOULDER}L${middle(k)} ${last + SHOULDER + TIP}L${l} ${last + SHOULDER}z`
    }
    const round = tall > 6 ? 2 : tall >= 4 ? 1 : 0
    const box = c => `<rect class="${level(c, sorted)}" x="${left(c)}" y="${top(c)}" width="${wide}" height="${tall}" rx="${round}"/>`
    const ORDER = ['none', 'others', 'good']            // where contacts are so dense that they overlap, the strongest stays in view
    const boxes = [...contacts].sort((a, b) => ORDER.indexOf(level(a, sorted)) - ORDER.indexOf(level(b, sorted))).map(box)
    const unit = [10, 20, 50, 100, 200, 500, 1000, 2000].find(n => n * scale >= 64) ?? 5000, edge = middle(0) - half
    const marks = range(Math.floor(high / unit) - Math.ceil(low / unit) + 1).map(i => (Math.ceil(low / unit) + i) * unit).map((um, i) => {
      const y = Math.round(at(um) - .5) + .5
      return `<path class="mark" d="M${edge - 9} ${y}h5"/><text x="${edge - 14}" y="${y + 4.5}" text-anchor="end">${um}</text>`
        + (i ? '' : `<text x="${edge - 14}" y="${y + 18.5}" text-anchor="end">µm</text>`)
    })
    const numbers = shanks > 1 ? range(shanks).map(k => `<text data-shank="${k}" x="${middle(k)}" y="${last + END + 18.5}" text-anchor="middle">${k}</text>`) : []
    this.innerHTML = `<svg width="${w}" height="${h}" aria-hidden="true"><path class="shank" d="${range(shanks).map(outline).join('')}"/>`
      + [...boxes, ...marks, ...numbers].join('') + '<rect class="ring" rx="3" visibility="hidden"/></svg>'
    this.#tell()
  }

  // What is under the pointer: the nearest contact, or the number of a shank.
  #point(e) {
    if (!this.#place) return
    const {left, top, wide, tall, middle, half, last} = this.#place, {contacts, shanks, sorted} = this.#map
    const box = this.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top
    let best, far = Infinity
    for (const c of contacts) {
      const dx = Math.abs(left(c) + wide / 2 - x), dy = Math.abs(top(c) + tall / 2 - y)
      if (dx <= wide / 2 + 3 && dy <= tall / 2 + 3 && Math.hypot(dx, dy) < far) [best, far] = [c, Math.hypot(dx, dy)]
    }
    if (best) return this.#tell(best[0], `${+best[3].toFixed(1)} µm`, sorted ? says(best[4], best[5]) : '', best)
    const k = shanks > 1 && y > last + END && y < last + END + 30 ? range(shanks).find(k => Math.abs(middle(k) - x) <= half) : undefined
    if (k === undefined) return this.#tell()
    const mine = contacts.filter(c => c[1] === k), sum = i => mine.reduce((all, c) => all + c[i], 0)
    this.#tell(`Shank ${k}`, '', !mine.length ? 'not recorded' : sorted ? says(sum(4), sum(5)) : `${mine.length} contacts`, null, k)
  }

  // Writes it next to the name of the probe, in place of the number of all units. Without anything, that number comes back.
  #tell(what = '', where = '', much = '', contact = null, shank) {
    const line = this.closest('.mod')?.querySelector('.tell'), ring = this.querySelector('.ring')
    line?.replaceChildren(...[['b', what], ['span', where], ['span', much]].filter(([, words]) => words).map(([kind, words]) =>
      Object.assign(document.createElement(kind), {textContent: words})))
    for (const number of this.querySelectorAll('[data-shank]')) number.classList.toggle('on', +number.dataset.shank === shank)
    ring?.setAttribute('visibility', contact ? 'visible' : 'hidden')
    if (!contact) return
    const {left, top, wide, tall} = this.#place
    for (const [name, value] of Object.entries({x: left(contact) - 2.5, y: top(contact) - 2.5, width: wide + 5, height: tall + 5})) ring.setAttribute(name, value)
  }
})
