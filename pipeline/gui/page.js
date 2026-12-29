// The script of the page. The drawing of a probe has a file of its own.
import './probe.js'

document.addEventListener('keydown', e => e.key === 'Escape' && emitEvent('escape'))

// The second click of a double click would hit what the first one has brought. A few buttons are made for quick clicks.
// Not those that move a recording: they are where a plot was before the panel opened
document.addEventListener('click', e => e.detail > 1 && !e.target.closest('.when, .back, .need') && e.stopImmediatePropagation(), true)

// The arrow keys go through the tree: up and down to the next row, right and left to open and fold.
document.addEventListener('keydown', e => {
  const row = e.target.closest?.('.tree .row')
  if (!row || !['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.key) || e.ctrlKey || e.altKey || e.metaKey) return
  e.preventDefault()
  const main = row => [...row.querySelectorAll('button:not(.twist, .sw, :disabled)')].pop() ?? row.querySelector('button:not(:disabled)')
  const twist = row.querySelector('button.twist'), open = twist?.getAttribute('aria-expanded') === 'true'
  if (e.key === 'ArrowRight' && twist && !open || e.key === 'ArrowLeft' && open) return twist.click()
  const rows = [...row.closest('.tree').querySelectorAll('.row')].filter(main), at = rows.indexOf(row)
  const next = e.key === 'ArrowLeft' ? row.closest('ul').closest('li')?.querySelector('.row') : rows[at + (e.key === 'ArrowUp' ? -1 : 1)]
  if (next) main(next)?.focus()
})

// What has the keyboard can vanish, for example when you close a panel. Then the browser would go back to the top of the page. So go to
// what opened it, or to the open session. A text field can also be a new one with the same label, see typed_over() in draw.py.
let keys = false, last = null, opener = null
document.addEventListener('keydown', () => keys = true, true)
document.addEventListener('pointerdown', () => keys = false, true)
document.addEventListener('focusin', e => last = e.target)
document.addEventListener('click', e => {
  const button = e.target.closest?.('button')
  if (button && !button.closest('.mod')) opener = button
}, true)
new MutationObserver(() => {
  if (!last || last.isConnected) return
  const gone = last
  last = null
  if (!keys || document.activeElement !== document.body) return
  const again = gone.matches('input') && [...document.querySelectorAll('input')].find(one => one.ariaLabel === gone.ariaLabel)
  const next = again || (opener?.isConnected ? opener : document.querySelector('.tree .ses[aria-current=true], .tab[aria-current=page]'))
  next?.focus()
}).observe(document.body, {childList: true, subtree: true})

// The open session can be far down in a long list
const seen = setInterval(() => {
  const here = document.querySelector('.tree .open')
  if (!here) return
  clearInterval(seen)
  here.scrollIntoView({block: 'nearest'})
}, 200)

// A line under the pointer with the time, and the value of every plot at that time.
const line = document.createElement('div')
line.className = 'cross'

// How far down a plot is under the pointer, from 0 to 1. The points of its line are 0 to 1000 across and 0 to 100 down
const downAt = (path, x) => {
  const points = path.getAttribute('d').replaceAll('h0', '').match(/-?[\d.]+/g).map(Number)
  let best = 0
  for (let i = 0; i < points.length; i += 2) if (Math.abs(points[i] - x) < Math.abs(points[best] - x)) best = i
  return points[best + 1] / 100
}
const write = (words, top) => {
  const label = document.createElement('b')
  label.textContent = words
  label.style.top = `${top}px`
  line.append(label)
}
const two = n => String(n).padStart(2, '0')

document.addEventListener('pointermove', e => {
  line.remove()
  const rec = e.target.closest?.('.st')?.closest('.rec')
  if (!rec?.dataset.seconds) return
  line.replaceChildren()
  const box = rec.getBoundingClientRect(), at = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width))
  const top = rec.querySelector('.st').getBoundingClientRect().top
  const s = Math.floor(+rec.dataset.start + at * rec.dataset.seconds)
  write(`${Math.floor(s / 3600)}:${two(Math.floor(s / 60) % 60)}:${two(s % 60)}`, -22)
  for (const plot of rec.querySelectorAll('.st[data-top]')) {
    const { low, top: high, unit } = plot.dataset, path = plot.querySelector('.value'), place = plot.getBoundingClientRect()
    if (!path?.getAttribute('d')) continue
    const value = +high - downAt(path, at * 1000) * (high - low)
    write(`${low < 0 && value >= 0 ? '+' : ''}${value.toFixed(unit === 'ms' ? 2 : 0).replace('-', '−')} ${unit}`, place.bottom - top - 24)
  }
  line.style.cssText = `left:${e.clientX}px;top:${top}px;height:${Math.min(box.bottom, rec.closest('.board').getBoundingClientRect().bottom) - top}px`
  line.classList.toggle('left', e.clientX > innerWidth - 90)
  document.body.append(line)
})
for (const ends of ['pointerleave', 'scroll', 'pointerdown']) document.addEventListener(ends, () => line.remove(), true)
