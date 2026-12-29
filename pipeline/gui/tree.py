"""The tree on the left: all sessions, and in the open one its recordings, and its probes with their steps. The marks beside the
steps say how the run is. For a new session it holds the recordings that can be picked instead."""
from pathlib import Path

from ..status import OLD_SYNC
from ..utils import ADC, STEPS, has_step, probe_label
from . import configs
from .board import (DOWN, ERROR, MARKS, RIGHT, TICK, TOLD, brief, colour, day, field, icon, length, looks, mini, plain, unusable)
from .draw import folder_field, tag
from .look import waits

FOLDER, FILE = 'M1.8 12.6V3.4h4.3l1.5 1.8h6.6v7.4z', 'M1.5 8h2l1.5-4 2.6 8 2-5.6L11 8h3.5'      # a recording is a signal
PLUS, MINUS = 'M8 3v10M3 8h10', 'M3 8h10'
DAYS = 12           # new_recordings() looks no further back
STATES = ('running', 'waiting', 'broken off', 'failed')     # what a session in the list says, all else is in its tiny board


def tree(page):
    return tag('nav.side', *(new(page) if page.path is None else [tag('ul.tree', root(page))]), aria_label='Recordings' if page.path is None else 'Sessions')

def branch(page, key: str, row: list, children: list, kind: str = '', about: str = '', style: str = ''):
    """Something with a triangle that folds what is in it. key: how the page remembers that it is folded"""
    folded = key in page.folded
    twist = tag('button.twist', icon(RIGHT if folded else DOWN), on_click=lambda _: page.fold(key), aria_expanded=str(not folded).lower(),
                aria_label=f'Contents of {about}', title='Unfold' if folded else 'Fold')
    return tag(f'li{kind}', tag('div.row', twist, *row), None if folded else tag('ul', *children), key=key, style=style)

def leaf(row: list, key: str, kind: str = '', style: str = ''):
    """Something with nothing in it. The empty place is where others have their triangle."""
    return tag(f'li{kind}', tag('div.row', tag('i.twist'), *row), key=key, style=style)

def quiet(words: str):
    return leaf([tag('small.quiet', words)], 'quiet')


# ── The sessions ──────────────────────────────────────────────

def root(page):
    """The folder with the configs, or only a word if the page keeps the sessions itself."""
    here = Path.cwd()
    name = tag('span.folder', icon(FOLDER), tag('b', 'Sessions')) if page.own else \
        tag('button.folder', icon(FOLDER), tag('b', here.name), title=str(here), on_click=lambda _: page.open_path(here))
    shown = [session(page, run.path, run) for run in page.runs or []]
    if page.path not in [run.path for run in page.runs or []]:      # not read yet, or a run of another folder that only the runner has
        shown.insert(0, session(page, page.path, None))
    return branch(page, 'root', [name], shown, '.root', 'the list')

def session(page, path: Path, seen):
    """seen: what look.glance() has found. More is known about the open session."""
    here = path == page.path
    run = page.run if here and page.run else seen
    state = run.stands if run and run.stands in STATES else \
        'failed' if run and (run.failed or here and seen and seen.stands == 'failed' and run.stands != 'done') else ''
    recorded = configs.day_of(run.config['session_paths'][0]) if run and run.config.get('session_paths') else ''
    name = run.name if run else path.stem
    row = tag('button.ses', tag('span', name), tag(f'small{".wrong" if state == "failed" else ""}', state) if state else None, None if here or not run else mini(run),
              aria_current=str(here).lower(), title=', '.join(filter(None, [name, recorded and day(recorded), state])),
              on_click=lambda _: page.close_all() if here else page.show(path))
    if not here:
        return leaf([row], str(path))
    inside = [recordings(page), *[probe(page, one) for one in page.run.probes]] if page.run else \
        [quiet('It cannot be shown' if page.trouble else 'Reading …')]
    lit = page.tab != 'run' and not page.open['step'] or not any(page.open.values())
    return branch(page, str(path), [row], inside, f'.open{".lit" if lit else ""}', name)

def recordings(page):
    run, rows = page.run, []
    for i, one in enumerate(run.sessions):
        lit = page.tab == 'run' and page.moment is not None and page.moment[0] == i
        rows.append(leaf([tag('button.of', icon(FILE), tag('span', one.name), tag(f'small{".wrong" if one.missing else ""}', unusable(one) or length(one).strip()),
                              title=one.missing or one.path, aria_pressed=str(lit).lower(),
                              on_click=lambda _, one=one: page.open_moment(one.path, (one.seconds or 0) / 2))], one.path, '.lit' if lit else ''))
    if not run.locked:
        rows.append(add(page))
    return branch(page, 'recordings', [tag('span.folder', icon(FOLDER), tag('span', 'Recordings'), tag('small', str(len(run.sessions))))], rows,
                  about='Recordings')

def add(page):
    """The recordings next to those of this session that could be added."""
    button = tag('button.of', icon(MINUS if page.adding else PLUS), tag('span', 'Add a recording'), on_click=page.add_recording,
                 aria_expanded=str(page.adding).lower())
    made = leaf([button], 'add', '.add')
    if page.adding:
        today = {configs.day_of(one.path) for one in page.run.sessions}
        found = sorted(page.fresh or [], key=lambda one: one[0] not in today)       # the same day comes first
        shown = [leaf([tag('button.of', icon(FILE), tag('span', one.name), tag('small', f'{day(date)},{length(one)}'), title=one.path,
                           on_click=lambda _, path=one.path: page.add(path))], one.path) for date, sessions in found for one in sessions][:12]
        made.children.append(tag('ul', *(shown or [quiet('Looking …' if page.fresh is None else 'There are no others in these folders')])))
    return made


# ── The probes and their steps ────────────────────────────────

def probe(page, name: str):
    """The box says whether the probe takes part, and has the colour that the probe has everywhere."""
    run, off, key = page.run, name in page.run.off, f'probe {name}'
    lit = page.tab == 'run' and page.open['probe'] == name and not page.open['step']
    box = tag('i.sw') if name == ADC else \
        tag('button.sw', icon(TICK), role='checkbox', aria_checked=str(not off).lower(), aria_label=name, disabled=run.locked,
            title=f'{"Use" if off else "Leave out"} {name}', on_click=lambda _: page.switch(name, off))
    row = [box, tag('button.nm', tag('span', probe_label(name)), tag('small', 'left out') if off else mini(run, [name]) if key in page.folded else None,
                    aria_pressed=str(lit).lower(), on_click=lambda _: page.open_probe(name))]
    kind, style = f'.probe{".lit" if lit else ""}', colour(run, name)
    if off:
        return leaf(row, key, kind, style)
    return branch(page, key, row, [step(page, one, name) for one in STEPS if has_step(name, one)], kind, probe_label(name), style)

def step(page, step: str, probe: str):
    """How one job stands: a mark, and at the right a number if it says how good the result is or how long it still takes, or a word
    if something is not as it should be. Everything else is in the title."""
    run, job = page.run, page.run.jobs.get((step, probe))
    if job is None:     # only a copy can be off
        off = run.stands != 'empty'
        return tag('li.leaf', tag('div.row', tag('button.cell.none', MARKS['todo'], tag('span', step), tag('span.says.word', 'off') if off else None,
                                                 title='There is no folder for the copy' if off else None, on_click=lambda _: page.go_to('settings'))), key=step)
    look, (in_line, before), state = looks(job), waits(run, step, probe), {'removed': 'deleted'}.get(job.state, job.state)
    if in_line and job.state not in ('done', 'running'):
        look = 'wait'
    left = f'{brief(job.left)} left' if job.left is not None else ''
    if look == 'run':
        shows = left or job.shows or 'running'
    elif look == 'old':
        shows = state if job.state == 'removed' else 'old version' if job.why == OLD_SYNC else 'out of date'
    elif look in ('wait', 'todo'):
        shows = job.state if look == 'todo' else ''
    elif job.state == 'failed':
        shows = 'failed'
    else:
        shows = (f'{job.shows} good' if job.shows.isdigit() else job.shows) if step in TOLD or job.wrong else ''
    number = look in ('run', 'bad') or shows[:1].isdigit()

    says = [state or 'to do'] if look != 'wait' else [state, 'waiting']
    if look == 'run':
        says += [job.shows, job.phases[job.at].lower() if len(job.phases) > 1 else '', left and f'about {left}']
    elif look == 'wait':
        says.append(f'after {before}' if before else 'in line')
    elif look == 'todo':
        says.append(f'needs {before}' if before and not job.state else '')
    elif job.shows and job.state != 'removed':
        about = {'sync': 'clock error {}', 'join': 'size {}', 'sort': 'good units {} {}', 'align': 'spikes {}'}
        says.append(job.shows if job.shows.isalpha() else about[step].format(job.shows, job.of).strip())
    says += [job.note if job.wrong else '', plain(job.why)]
    says = f'{probe_label(probe)}, {step}: {", ".join(filter(None, says))}'
    picked = page.open['step'] == (step, probe) and page.tab != 'settings'
    return tag(f'li.leaf{".lit" if picked else ""}', tag('div.row', tag(
        f'button.cell.{look}', MARKS[look], tag('span', step), tag(f'span.says{"" if number else ".word"}', shows) if shows else None,
        data_step=step, style=f'--part:{100 * (job.part or 0):.0f}' if look == 'run' else '', aria_label=says,
        title=f'{says}. {ERROR}' if step == 'sync' and probe != ADC and look == 'done' else says,
        aria_pressed=str(picked).lower(), on_click=lambda _: page.open_step(step, probe))), key=step)


# ── The recordings for a new session ──────────────────────────

def new(page) -> list:
    """Where the recordings are, and those that are in no session yet. Each one can be picked, or a whole day."""
    found = page.fresh or []
    body = [tag('div.where', field('Recordings', folder_field(page, 'Recordings folder', page.raw, page.set_raw, placeholder='your Open Ephys folder')))]
    if page.away:
        body.append(tag('p.wrong', f'{page.away}.'))
    elif page.raw and page.fresh is None:
        body.append(tag('p.note', 'Looking …'))
    elif page.raw and not found:
        body.append(tag('p.note', 'No new recordings here. Those that are in a session already are not shown.'))
    elif page.raw:
        name = tag('span.folder', icon(FOLDER), tag('b', Path(page.raw).name or page.raw), title=page.raw)
        body.append(tag('ul.tree', branch(page, 'raw', [name], [one_day(page, date, sessions) for date, sessions in found], '.root', 'the folder')))
        if len(found) == DAYS:
            body.append(tag('p.note', f'These are the latest {DAYS} days.'))
    return body

def one_day(page, date: str, sessions: list):
    can = [one for one in sessions if not one.missing]
    many = sum(one.path in page.picked for one in can)
    every = bool(can) and many == len(can)
    row = tag('button.all', tag('i.box', icon(MINUS if many and not every else TICK)), tag('span', day(date)),
              tag('small', f'{many} of {len(can)}') if many else None, disabled=not can, on_click=lambda _: page.pick(sessions), role='checkbox',
              aria_checked='mixed' if many and not every else str(every).lower(), aria_label=f'All of {day(date)}')
    return branch(page, f'day {date}', [row], [take(page, one) for one in sessions], about=day(date))

def take(page, session):
    """One recording that can be picked."""
    on = session.path in page.picked and not session.missing
    return tag('li.leaf', tag('div.row', tag(
        'button.take', tag('i.box', icon(TICK)), tag('span', session.name), tag('small', length(session).strip()), role='checkbox',
        aria_checked=str(on).lower(), disabled=bool(session.missing), title=session.missing or session.path,
        on_click=lambda _: page.pick([session]))), key=session.path)
