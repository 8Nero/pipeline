"""How the page is drawn: as nested tags, like HTML, but in Python.

    tag('p.note', "Sorted by ", tag('b', "Kilosort"), title="4.1.7")

The page is described anew every second. draw() compares the description with what is on the screen and changes only what
differs. So a button stays the same button while you press it, and what you are typing stays.
"""
from nicegui import ui

# What the browser tells about an event. For a click: where in the element it was, from 0 to 1. With a key: the middle
TELLS = {
    'click': '(e) => { const r = e.currentTarget.getBoundingClientRect(); emit(e.detail ? (e.clientX - r.left) / r.width : .5) }',
    'change': '(e) => emit(e.target.value)',
    'dragstart': '(e) => { e.dataTransfer.setData("text", ""); emit(0) }',
    'dragover': '(e) => e.preventDefault()',
    'drop': '(e) => { e.preventDefault(); emit(0) }',
}


class Tag:
    """What one element should look like. Made with tag()."""

    def __init__(self, name, children, key, style, attributes):
        self.name, _, classes = name.partition('.')
        self.classes = classes.split('.') if classes else []
        self.key = key
        self.style = style
        self.on = {word.removeprefix('on_'): value for word, value in attributes.items() if word.startswith('on_') and value}
        self.props = {word.replace('_', '-'): value for word, value in attributes.items()
                      if not word.startswith('on_') and value is not None}
        self.text = children[0] if children and isinstance(children[0], str) else None
        self.children = [child if isinstance(child, Tag) else tag('span', child) for child in children[self.text is not None:]]

    def __iter__(self):
        """This tag and everything in it."""
        yield self
        for child in self.children:
            yield from child

    def words(self) -> str:
        """All text in it, for the tests."""
        return ' '.join(part.text for part in self if part.text)


def tag(name: str, *children, key=None, style: str = '', **attributes) -> Tag:
    """One element: tag('button.btn.little', "Start", on_click=start, aria_label="Start the run").
    Children that are None are left out. key: tells apart elements that can move or come and go."""
    return Tag(name, [child for child in children if child is not None], key, style, attributes)


def draw(parent: ui.element, tags: list[Tag]) -> None:
    """Make the content of an element look like these tags."""
    there = {child.key: child for child in parent.default_slot.children}
    wanted, count = [], {}
    for new in tags:
        kind = new.key or new.name
        count[kind] = count.get(kind, 0) + 1
        key = (kind, count[kind])       # the first p, the second p ...
        element = there.pop(key, None)
        if element is not None and (element.tag != new.name or typed_over(element, new)):
            there[key], element = element, None
        if element is None:
            with parent:
                element = ui.element(new.name)
            element.key, element.shown, element.hears = key, Tag(new.name, [], None, '', {}), set()
        wanted.append(element)
        change(element, new)
    for old in there.values():
        parent.remove(old)
    if parent.default_slot.children != wanted:
        parent.default_slot.children[:] = wanted
        parent.update()


def typed_over(element: ui.element, new: Tag) -> bool:
    """Whether a text field shows something else than it should. The browser keeps what was typed, so it needs a new field."""
    return new.name == 'input' and element.typed != new.props.get('^value')


def change(element: ui.element, new: Tag) -> None:
    """Change what differs from the tag that the element shows now."""
    old, element.shown = element.shown, new
    if new.name == 'input':
        element.typed = new.props.get('^value')
    if old.classes != new.classes:
        element.classes(replace=' '.join(new.classes))
    if old.style != new.style:
        element.style(replace=new.style)
    if old.text != new.text:
        element._text = new.text
        element.update()
    for word in old.props.keys() - new.props.keys():
        del element.props[word]
    for word, value in new.props.items():
        if word not in old.props or old.props[word] != value:
            element.props[word] = value
    for event in new.on.keys() - element.hears:
        element.hears.add(event)
        element.on(event, lambda e, event=event: happened(element, event, e.args), js_handler=TELLS.get(event))
    draw(element, new.children)


def happened(element: ui.element, event: str, value):
    """Call what the tag that is on the screen now wants for this event."""
    if event == 'change':
        element.typed = value
    if action := element.shown.on.get(event):
        return action(value)


def folder_field(page, label: str, value: str, on_change, **attributes) -> Tag:
    """A text field for a folder, with a button that opens the window of the system to choose one. on_change: async"""
    off = attributes.get('disabled', False)
    return tag('div.pickable', text_field(value, on_change, aria_label=label, **attributes),
               tag('button.btn.little', 'Browse', disabled=off, aria_label=f'Browse: {label}', on_click=lambda _: page.browse(label, value, on_change)))

def text_field(value, on_change, **attributes) -> Tag:
    """A field to type in. It tells its value when you press Enter or leave it. Without quotes around it, because "Copy as path"
    in Windows adds them."""
    return tag('input', type='text', on_change=lambda text: on_change(text.strip().strip('"')), **{'^value': str(value), 'spellcheck': 'false', **attributes})
