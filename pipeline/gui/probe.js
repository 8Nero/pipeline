// Draws a Neuropixels probe the way viz does: <probe-map data-map="...">, with what plots.probe_map() gives.
// The strength of a contact says what the sort has found there: a good unit, only other units, or none. The colours are in style.css.
// The depth goes along the longer side: in a wide place the probe lies on its side, with the tip to the left. So everything is worked
// out for a probe that stands, and turned when it is drawn.
const range = n => [...Array(n).keys()]
const LARGEST = 12, SCALE = 46, FLAT = 22       // the largest a contact gets, and the room for the numbers of µm: on the left, or below
const TOP = 12, SHOULDER = 10, TIP = 16         // how far the outline goes on above the highest contact and below the lowest
const END = SHOULDER + TIP

// Where everything goes in w x h. dot: one pixel of the screen. The rows lie on whole ones, or uneven gaps would look like data.
function layout({shanks, columns, step, row, contacts}, w, h, dot, lies) {
  const heights = contacts.map(c => c[3]), low = Math.min(...heights), high = Math.max(...heights)
  const snap = v => Math.round(v / dot) * dot
  const first = TOP + .5, below = END + (shanks > 1 ? lies ? 16 : 24 : 1), aside = lies ? FLAT : SCALE
  // Never more than 1 pixel for 1 µm, or a short probe looks as long as the others. Only rows closer than usual get the room they need.
  let scale = Math.min(Math.max(1, (LARGEST + 3) / step), (h - first - below) / (high - low || 1))
  const even = Math.floor(row * scale / dot + 1e-6) * dot / row
  if (even >= .8 * scale) scale = even                                  // if that costs little height
  const slot = (w - aside) / shanks, room = .52 * slot / columns, apart = step * scale, gap = columns > 2 ? 2 : 3
  const between = apart < 2 * dot ? 0 : Math.max(dot, snap(Math.max(apart - LARGEST, apart - room, Math.min(1.6, .35 * apart))))
  const tall = Math.max(dot, snap(apart) - between)
  const usual = Math.min((26 - (columns - 1) * gap) / columns, tall < 5 ? 36 / tall : tall + 2)       // wider if they are flat
  const wide = Math.max(dot, snap(Math.min(LARGEST, room, Math.max(tall, usual))))
  const across = columns * (wide + gap) - gap, half = Math.ceil(across / 2 + 5.5), pitch = Math.min(slot, 2 * half + 26)
  const last = snap(first + (high - low) * scale)
  const middle = k => snap((lies ? 0 : SCALE - 9) + pitch * (k + .5)), at = um => last - (um - low) * scale
  return {
    low, high, scale, first, last, half, wide, middle, at, tall: Math.max(tall, Math.floor(Math.min(2, 1.5 * apart) / dot + 1e-6) * dot),
    left: c => snap(middle(c[1]) - across / 2 + c[2] * (wide + gap)),
    top: c => snap(at(c[3]) - apart / 2 + 1e-6) + Math.floor(between / 2 / dot) * dot       // half a pixel always goes the same way
  }
}

const SIDES = ['x', 'y', 'width', 'height'], size = box => box.map((value, i) => `${SIDES[i]}="${value}"`).join(' ')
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
    const w = this.clientWidth, h = this.clientHeight, {shanks, sorted, contacts} = this.#map, lies = w > h
    if (!w || !h) return
    const dot = 1 / devicePixelRatio, all = layout(this.#map, ...(lies ? [h, w] : [w, h]), dot, lies)
    const end = Math.ceil((all.last + END + (shanks > 1 ? 16 : 1)) / dot) * dot         // where the depth begins if it lies, so that the tip is at the left
    this.#place = {...all, lies, end}
    const {low, high, scale, first, last, half, wide, tall, middle, at, left, top} = this.#place
    const put = (x, y) => lies ? `${end - y} ${x}` : `${x} ${y}`            // a point of the probe that stands
    const outline = k => {
      const [l, r] = [middle(k) - half + .5, middle(k) + half - .5], neck = last + SHOULDER
      return `M${put(l, first - TOP)}L${put(r, first - TOP)}L${put(r, neck)}L${put(middle(k), neck + TIP)}L${put(l, neck)}z`
    }
    const round = tall > 6 ? 2 : tall >= 4 ? 1 : 0
    const box = c => `<rect class="${level(c, sorted)}" ${size(this.#box(c))} rx="${round}"/>`
    const ORDER = ['none', 'others', 'good']            // where contacts are so dense that they overlap, the strongest stays in view
    const boxes = [...contacts].sort((a, b) => ORDER.indexOf(level(a, sorted)) - ORDER.indexOf(level(b, sorted))).map(box)
    const unit = [10, 20, 50, 100, 200, 500, 1000, 2000].find(n => n * scale >= 64) ?? 5000
    const edge = lies ? middle(shanks - 1) + half : middle(0) - half
    const whole = range(Math.floor(high / unit) - Math.ceil(low / unit) + 1).map(i => (Math.ceil(low / unit) + i) * unit)
    const marks = (whole.length ? whole : [low]).map((um, i) => {         // a small probe can lie between two of them
      const y = Math.round(at(um) - .5) + .5
      if (lies) return `<path class="mark" d="M${end - y} ${edge + 4}v5"/><text x="${end - y - 3.5 * `${um}`.length}" y="${edge + 20}">${um}${i ? '' : ' µm'}</text>`
      return `<path class="mark" d="M${edge - 9} ${y}h5"/><text x="${edge - 14}" y="${y + 4.5}" text-anchor="end">${um}</text>`
        + (i ? '' : `<text x="${edge - 14}" y="${y + 18.5}" text-anchor="end">µm</text>`)
    })
    const [nx, ny] = lies ? [k => end - last - END - 5, k => middle(k) + 4.5] : [middle, k => last + END + 18.5]
    const numbers = shanks > 1 ? range(shanks).map(k => `<text data-shank="${k}" x="${nx(k)}" y="${ny(k)}" text-anchor="${lies ? 'end' : 'middle'}">${k}</text>`) : []
    // The place on the page can begin between two pixels of the screen
    const page = this.getBoundingClientRect(), [dx, dy] = [page.left, page.top].map(v => Math.round(v / dot) * dot - v)
    this.innerHTML = `<svg width="${w}" height="${h}" style="left:${dx}px;top:${dy}px" aria-hidden="true"><path class="shank" d="${range(shanks).map(outline).join('')}"/>`
      + [...boxes, ...marks, ...numbers].join('') + '<rect class="ring" rx="3" visibility="hidden"/></svg>'
    this.#tell()
  }

  // Where a contact is on the page: left, top, width and height
  #box(c, more = 0) {
    const {left, top, wide, tall, lies, end} = this.#place, x = left(c) - more, y = top(c) - more, w = wide + 2 * more, h = tall + 2 * more
    return lies ? [end - y - h, x, h, w] : [x, y, w, h]
  }

  // What is under the pointer: the nearest contact, or the number of a shank.
  #point(e) {
    if (!this.#place) return
    const {left, top, wide, tall, middle, half, last, lies, end} = this.#place, {contacts, shanks, sorted} = this.#map
    const box = this.firstElementChild.getBoundingClientRect(), right = e.clientX - box.left, down = e.clientY - box.top
    const [x, y] = lies ? [down, end - right] : [right, down]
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

  // Writes it next to the name of the probe. Without anything, what stood there comes back.
  #tell(what = '', where = '', much = '', contact = null, shank) {
    const line = this.closest('.mod')?.querySelector('.tell'), ring = this.querySelector('.ring')
    line?.replaceChildren(...[['b', what], ['span', where], ['span', much]].filter(([, words]) => words).map(([kind, words]) =>
      Object.assign(document.createElement(kind), {textContent: words})))
    for (const number of this.querySelectorAll('[data-shank]')) number.classList.toggle('on', +number.dataset.shank === shank)
    ring?.setAttribute('visibility', contact ? 'visible' : 'hidden')
    if (!contact) return
    this.#box(contact, 2.5).forEach((value, i) => ring.setAttribute(SIDES[i], value))
  }
})
