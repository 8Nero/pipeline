// A small renderer. The page is described anew after every answer, and only what differs changes on the screen. So a button stays the
// same button while you press it, and what you are typing stays.
//   h('button.quiet', {title: 'Log', onclick: open}, 'Log')

const SVG = 'http://www.w3.org/2000/svg', DRAWN = new Set(['svg', 'g', 'path', 'circle', 'rect', 'text', 'line', 'clipPath'])

export function h(kind, props, ...children) {
  const [tag, ...classes] = kind.split('.')
  const {class: more, ...rest} = props ?? {}
  return {tag, props: {...rest, class: [...classes, more].filter(Boolean).join(' ')}, children: children.flat(3).filter(child => child != null && child !== false && child !== '')}
}

// Makes the children of an element like these. One with a key stays the same element, wherever it goes.
export function draw(parent, wanted) {
  const keyed = new Map([...parent.childNodes].filter(node => node.key != null).map(node => [node.key, node]))
  let here = parent.firstChild
  for (const one of wanted) {
    const key = one.props?.key
    let node = key != null ? keyed.get(key) : here?.key == null ? here : null
    if (!node || !fits(node, one)) node = make(one)
    if (node !== here) parent.insertBefore(node, here)
    else here = here.nextSibling
    update(node, one)
  }
  while (here) {
    const next = here.nextSibling
    here.remove()
    here = next
  }
}

const fits = (node, one) => one.tag ? node.localName === one.tag : node.nodeType === 3

function make(one) {
  if (!one.tag) return document.createTextNode(one)
  const node = DRAWN.has(one.tag) ? document.createElementNS(SVG, one.tag) : document.createElement(one.tag)
  node.key = one.props.key
  return node
}

function update(node, one) {
  if (!one.tag) return node.data !== String(one) && (node.data = one)
  if (node.was === one) return
  const before = node.was?.props ?? {}
  for (const name of Object.keys(before)) if (!(name in one.props)) set(node, name, null)
  for (const [name, value] of Object.entries(one.props)) if (before[name] !== value || name === 'value' || name === 'checked') set(node, name, value)
  node.was = one
  draw(node, one.children)
}

function set(node, name, value) {
  if (name === 'key') return
  if (name.startsWith('on')) node[name] = value
  else if (name === 'value') document.activeElement !== node && node.value !== String(value ?? '') && (node.value = value ?? '')
  else if (name === 'style') node.style.cssText = value ?? ''        // as an attribute, the browser would refuse it
  else if (name === 'checked') node.checked = Boolean(value)
  else if (value == null || value === false || value === '') node.removeAttribute(name)
  else node.setAttribute(name, value === true ? '' : value)
}
