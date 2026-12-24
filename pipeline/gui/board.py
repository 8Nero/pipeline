"""The upper part of the page: the title with the list of sessions, start and stop, and the board."""
import re
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path, PureWindowsPath

from ..status import OLD_SYNC
from ..utils import ADC, STEPS, format_size, has_step, probe_label
from . import configs
from .draw import folder_field, tag, text_field
from .look import GONE

DOING = {'sort': 'Sorting', 'join': 'Joining', 'copy': 'Copying', 'align': 'Aligning', 'sync': 'Syncing'}


# ── Small things ──────────────────────────────────────────────

def icon(path: str):
    return tag('svg', tag('path', d=path), viewBox='0 0 16 16', aria_hidden='true')

TICK, CLOSE = 'M2.5 8.5 6.5 12.5 13.5 4', 'M3 3 13 13M13 3 3 13'
LEFT, RIGHT, DOWN = 'M10.5 2.5 5 8l5.5 5.5', 'M5.5 2.5 11 8l-5.5 5.5', 'M2.5 5.5 8 11l5.5-5.5'
UNDO = 'M5.6 2.6 2.4 5.8 5.6 9M2.6 5.8h6.6a3.9 3.9 0 0 1 0 7.8H5.4'
REDO = 'M10.4 2.6l3.2 3.2L10.4 9M13.4 5.8H6.8a3.9 3.9 0 0 0 0 7.8h3.8'

def paths(*drawn):
    """A plot that fills its place: 1000 wide, 100 high. Each part is (class, path)."""
    return tag('svg', *[tag(f'path.{kind}' if kind else 'path', d=path) for kind, path in drawn if path],
               viewBox='0 0 1000 100', preserveAspectRatio='none', aria_hidden='true')

def duration(minutes: float) -> str:
    """20 s, 48 min, 8 h 25 min"""
    if minutes < 1:
        return f'{max(1, round(minutes * 60))} s'
    hours, rest = divmod(round(minutes), 60)
    return ' '.join([f'{hours} h'] * bool(hours) + [f'{rest} min'] * bool(rest))

def about(minutes: float) -> str:
    return duration(minutes if minutes < 20 else round(minutes / 5) * 5)

def brief(minutes: float) -> str:
    """At most one number, for the headers."""
    return duration(minutes) if minutes < 100 else f'{round(minutes / 30) / 2:g} h'

def clock(minutes: float) -> str:
    """The time of day so many minutes from now, with the day if that is not clear."""
    return f'{datetime.now() + timedelta(minutes=minutes):{"%H:%M" if minutes < 20 * 60 else "%a %H:%M"}}'

def day(date: str) -> str:
    """18 Nov, from 2026-11-18"""
    try:
        then = datetime.fromisoformat(date)
        return f'{then.day} {then:%b}' + (f' {then.year}' if then.year != datetime.now().year else '')
    except ValueError:
        return date

def plain(why: str) -> str:
    """A reason without the names that Python gives its errors, and without the place of the log."""
    return re.sub(r' \(see .*\)$|\b\w+(\.\w+)*(Error|Exception): ', '', why)

def colour(run, probe: str) -> str:
    """Every probe has a colour of its own, everywhere on the page."""
    if probe == ADC:
        return '--p:var(--ADC)'
    letter = probe[-1:] if re.fullmatch(r'Probe[A-D]', probe) else 'ABCD'[run.probes.index(probe):][:1] if probe in run.probes else ''
    return f'--p:var(--{letter or "ink"})'


# ── The top ───────────────────────────────────────────────────

def top(page):
    run = page.run
    return tag('header.top',
               tag('h1', tag('button', run.name if run else page.path.stem if page.path else 'New session', icon(DOWN), on_click=page.open_list,
                             aria_expanded=str(page.listing).lower())),
               tag('div.back',
                   tag('button', icon(UNDO), on_click=page.undo, disabled=not page.past, aria_label='Undo', title='Undo'),
                   tag('button', icon(REDO), on_click=page.redo, disabled=not page.future, aria_label='Redo', title='Redo'), key='back')
               if run and not run.locked and (page.past or page.future) else None,
               tag('div.go', *(go(page) if run or page.busy else [] if page.path else ready(page)), key='go'),
               sessions(page) if page.listing else None)

def news(big: str, small: str = '', **more):
    return tag('button.news' if more else 'p.news', tag('b', big), tag('small', small), key='news', **more)

def go(page) -> list:
    """How the run stands, and the one thing to do about it."""
    run, shown = page.run, []
    if page.busy or page.path in page.starting:
        return [news((page.busy or 'Starting') + ' …')]
    if page.asks and page.asks[0] == 'replace':
        probes = [probe for _, probe in page.asks[1]]
        there = [probe for probe in probes if probe in run.only_there]
        which = 'It' if there == probes else f'The one of {names(there)}'
        why = f'{which} is only on the server, maybe from another computer' if there else 'It was made from other recordings'
        kept = 'The server keeps it in the folder old_sorts' if there == probes else 'Your work in phy goes too'
        return [news(f'Replace the sort of {names(probes)}?', f'{why}. {kept}'),
                tag('button.btn', 'Replace', key='replace', disabled=not page.ripe, on_click=lambda _: page.start(again=page.asks[1])),
                tag('button.btn.first-choice', 'Keep both', key='both', disabled=not page.ripe, on_click=page.keep_both),
                tag('button.x', icon(CLOSE), key='no', on_click=lambda _: page.ask(None), aria_label='Cancel', title='Cancel')]
    if run.problems:
        many = len(run.problems)
        shown.append(tag('button.need', f'{many} problem{"s" if many > 1 else ""}', on_click=page.next_problem,
                         title='. '.join(plain(why) for _, _, why in run.problems)))
    other = page.other_run()
    if other and run.stands not in ('running', 'waiting'):
        shown.append(news(f'{other["name"]} is running', f'since {other["since"][11:16]}', on_click=page.open_other,
                          title=f'Show {other["name"]}'))
    after = ' next' if other else ''

    if run.stands == 'running':
        now = next((job for step in DOING for job in run.jobs.items() if job[0][0] == step and job[1].state == 'running'), None)
        says = f'{DOING[now[0][0]]} {probe_label(now[0][1])}' if now else 'Starting'
        ends = f'all done about {clock(run.minutes)}' if run.minutes is not None else f'since {run.place["since"][11:16]}'
        loses = f' loses {duration(run.loses)}' if run.loses >= 1 else None
        shown += [news(says, ends), tag('button.btn', 'Stop', loses and tag('i', loses), key='go', on_click=page.stop)]
    elif run.stands == 'waiting':
        shown += [news('Next' if run.ahead else 'Starting', f'after {", ".join(run.ahead)}' if run.ahead else ''),
                  tag('button.btn', 'Cancel', key='go', on_click=page.stop)]
    elif bad := bad_recording(run):
        shown.append(news(f'{bad.name} cannot be used', bad.missing))
    elif run.stands == 'done':
        rest = [probe for probe in run.probes if any(job.state != 'done' for (_, name), job in run.jobs.items() if name == probe)]
        half = [probe for probe in rest if ('copy', probe) in run.jobs and run.jobs['copy', probe].state not in ('done', 'out of date', '')]
        where = f'But the copy of {names(half)} is not finished' if half else f'The files of {names(rest)} are on the server'
        if any(job.why == OLD_SYNC for job in run.jobs.values()):
            where += '. Their times are from an older version, see the README'
        shown += [news('Nothing left to do here', where) if rest else news('All done'),
                  tag('button.btn', 'Open folder', key='folder', on_click=page.open_folder)]
    elif run.stands == 'empty' and (gone := [session.name for session in run.sessions if session.missing]):
        shown.append(news(f'{", ".join(gone) if len(gone) < len(run.sessions) else "The recordings"} cannot be found',
                          f'Connect the server{", or leave it out" if len(gone) < len(run.sessions) else ""}'))
    elif run.stands != 'empty':
        if run.stands == 'broken off':
            shown.append(news('Broken off', f'the computer or the program stopped, {run.place["since"][5:16]}'))
        elif run.place.get('state') == 'failed' and not any(
                run.place['why'].startswith(f'{probe_label(probe)} {step}: ')
                for (step, probe), job in run.jobs.items() if job.state in ('failed', 'done')):     # no cell shows it, and it still holds
            shown.append(news('The last run failed', plain(run.place['why']).partition('\n')[0].rstrip(':')))
        shown += no_space(page)
        word = 'Start' if run.stands == 'ready' else 'Continue'
        time = f' about {about(run.minutes)}' if run.minutes else None
        shown.append(tag('button.btn.first-choice', word + after, time and tag('i', time), key='go', on_click=page.start))
    return shown

def no_space(page) -> list:
    """A warning for each disk that is too small for what is still to be written. A click shows what needs so much."""
    shown = []
    for side, step, words in (('local', 'join', 'the results'), ('remote', 'copy', 'the copy')):
        seen = page.run.config.get(f'{side}_output') and page.know('disk', side) or {}
        need = sum(size for _, size in seen.get('parts', []))
        if need > seen.get('free', need):
            shown.append(tag('button.need', f'Not enough space for {words}', key=f'space {side}', on_click=lambda _, step=step: page.open_settings(step),
                             title=f'Needs {format_size(need)}, and {format_size(seen["free"])} are free'))
    return shown

def names(probes: list[str]) -> str:
    return ', '.join(map(probe_label, probes))

def bad_recording(run):
    """A recording that is there but cannot be read. Not if the results were made from it, then it does not matter any more."""
    known = {name for job in run.jobs.values() for name, _ in job.record.get('recordings') or []}
    if run.stands == 'done' and not known:      # from before there were status files
        return None
    return next((one for one in run.sessions if one.missing not in ('', GONE) and PureWindowsPath(one.path).name not in known), None)

def sessions(page):
    """The list of sessions. Every one is drawn as a tiny board."""
    def one(run):
        here = run.path == page.path
        paths = run.config.get('session_paths')
        when = ', '.join(filter(None, [day(configs.day_of(paths[0])) if paths else '',
                                       run.stands if run.stands in ('running', 'waiting', 'broken off', 'failed') else '']))
        locked = page.run is None or page.run.locked
        fields = tag('div.fields', tag('label', 'Name', text_field(run.name, page.rename, disabled=locked)),
                     *(removal(page, run, locked) if page.own else
                       [tag('button.place', run.path.name, on_click=lambda _: page.open_path(run.path), title=f'Open {run.path}')]))
        return tag(f'div.ses{".cur" if here else ""}',
                   tag('button', tag('span', run.name), tag('small', when), mini(run), on_click=lambda _: page.show(run.path),
                       aria_current=str(here).lower()),
                   fields if here else None, key=str(run.path))
    listed = [tag('p.note', 'Reading …')] if page.runs is None else [one(run) for run in page.runs] or [tag('p.note', 'Your sessions will be listed here.')]
    return tag('div.runs', tag('div.ses', tag('button', tag('span', '+ New session'), on_click=lambda _: page.show(None)), key='new'), *listed, key='list')

def removal(page, run, locked: bool) -> list:
    """Take a session off the list. Asks first."""
    if page.asks != ('remove', run.path):
        return [tag('button.link', 'Remove from the list', key='remove', disabled=locked, on_click=lambda _: page.ask(('remove', run.path)))]
    return [tag('p', 'The results stay in their folder. Remove this session from the list?'),
            tag('div.acts', tag('button.btn.little', 'Remove', key='yes', disabled=not page.ripe, on_click=lambda _: page.forget(run.path)),
                tag('button.btn.little', 'Keep it', key='no', on_click=lambda _: page.ask(None)))]


# ── A new session ─────────────────────────────────────────────

CORRECT = {'run_name': 'Correct the name', 'local_output': 'Correct the folder for the results', 'remote_output': 'Correct the folder for the copy'}
GIVES = {'sync': 'match clocks', 'join': 'one file', 'sort': 'find units', 'align': 'time spikes', 'copy': 'to a server'}
CHIRP = [.64, .56, .48, .41, .35, .30, .25, .21, .18, .15, .13, .11]        # s between two edges of the sync pulses, then it starts again

def ready(page) -> list:
    """What the new session will be, or what is still to do, and the button that makes it."""
    chosen, results = page.chosen, page.place_for('local_output')
    lacks = 'Choose the folder with your recordings' if not page.raw or page.away else 'Choose your recordings' if not chosen else 'Choose a folder for the results' if not results else next((CORRECT[name] for name in page.unfit), '')
    says = news(lacks) if lacks else news(name_of(page), f'{many(len(chosen), "recording")}, {duration(sum(one.seconds for one in chosen) / 60)}')
    return [says, tag('button.btn.first-choice', 'Create session', key='create', disabled=bool(lacks), on_click=page.create)]

def many(number: int, word: str) -> str:
    return f'{number} {word}{"" if number == 1 else "s"}'

def name_of(page) -> str:
    return page.called or (configs.new_name([one.path for one in page.chosen]) if page.chosen else '')

def new_session(page) -> list:
    """The board as it will be, and below it what it is made of."""
    return [preview(page), tag('section.tray.setup', recordings_panel(page), session_panel(page))]

def preview(page):
    """Until recordings are picked, the sync pulses of two probes and the ADC. They come into line, as they do in every run."""
    chosen = page.chosen
    if chosen:
        found = sorted(dict.fromkeys(probe for one in chosen for probe in one.probes), key=lambda probe: probe == ADC)
        rows = [(probe, probe, probe_label(probe)) for probe in found]
    else:
        rows = [('ProbeA', 'one', 'Probe'), ('ProbeB', 'two', 'Probe'), (ADC, 'adc', 'ADC')]
    letters = iter('ABCD')
    look = {probe: f'--p:var(--{"ADC" if probe == ADC else probe[-1:] if re.fullmatch(r"Probe[A-D]", probe) else next(letters, "ink")})'
            for probe, _, _ in rows}
    band = lambda content, probe, key, more='': tag(f'div.band{".adc" if probe == ADC else ""}{more}', *content, style=look[probe], key=key)

    names = tag('div.names', tag('div.hd'), *[band([tag('b.nm', words)], probe, key, '.name') for probe, key, words in rows])
    columns, start = [], 0
    for session, short in zip(chosen, configs.short_names([one.path for one in chosen])):
        shown = look_ahead(session, start)
        columns.append(tag('div.rec', tag('div.hd', tag('div.rh', short, tag('small', length(session).strip()), title=session.path)),
                           *[band([tag(f'div.st{".has" if probe in session.probes else ""}', *(shown if probe == ADC else []))], probe, key)
                             for probe, key, _ in rows], key=session.path, style=f'flex:{session.seconds or 600:.0f} 1 0'))
        start += session.seconds or 0
    if not chosen:
        pulses = paths(('', chirp()))
        columns = [tag('div.rec.waits', tag('div.hd', tag('div.rh', 'Your recordings', tag('small', 'from left to right, as they were made'))),
                       *[band([tag(f'div.st.{key}', pulses)], probe, key) for probe, key, _ in rows], key='waits')]
    time = tag('div.time', *columns, style=f'--m:{len(columns)}')

    copies = bool(page.place_for('remote_output'))
    on = lambda step, probe: has_step(probe, step) and (step != 'copy' or copies)
    heads = [tag(f'div.sh{"" if step != "copy" or copies else ".off"}', step.capitalize(), tag('small', GIVES[step]), key=step) for step in STEPS]
    pipes = tag('div.pipes', tag('div.hd', tag('b.who', ''), *heads),
                *[band([tag('b.who', words), *[tag(f'div.cell.{"todo" if on(step, probe) else "off"}', key=step) for step in STEPS]], probe, key)
                  for probe, key, words in rows])
    return tag('section.board.ahead', names, time, tag('div.joint'), pipes, style=f'--n:{len(rows)}', key='ahead',
               aria_label='What the session will look like')

def look_ahead(session, start: float) -> list:
    """The time axis of a recording that is not on the board yet."""
    return time_axis(replace(session, start=start))

def chirp() -> str:
    """The sync line, for a plot of 1000 by 100."""
    at, high, drawn = 0., True, 'M0 80'
    scale = 1000 / (3 * sum(CHIRP))
    for gap in CHIRP * 3:
        drawn += f'V{20 if high else 80}H{(at := at + gap * scale):.1f}'
        high = not high
    return drawn

def recordings_panel(page):
    """Where the recordings are, and those that are in no session yet. Each one can be picked, or a whole day."""
    found = page.fresh or []
    body = [field('Folder', folder_field(page, 'Recordings folder', page.raw, page.set_raw, placeholder='the folder with your Open Ephys sessions'))]
    if page.away:
        body.append(tag('p.wrong', f'{page.away}.'))
    elif not page.raw:
        body.append(tag('p.note', 'Every folder in it that holds a Record Node is a recording.'))
    elif page.fresh is None:
        body.append(tag('p.note', 'Looking …'))
    elif not found:
        body.append(tag('p.note', 'There are no new recordings in this folder. Those that are in a session already are not shown.'))
    else:
        body.append(tag('div.days', *[one_day(page, date, sessions) for date, sessions in found], role='group', aria_label='Recordings'))
        if len(found) == 12:
            body.append(tag('p.note', 'These are the latest 12 days.'))
    return tag('section.mod.from', tag('header', tag('h2', 'Recordings')), *body, key='from', aria_label='Recordings')

def one_day(page, date: str, sessions: list):
    can = [one for one in sessions if not one.missing]
    all_in = bool(can) and all(one.path in page.picked for one in can)
    return tag('div.date', tag('button.all', day(date), tag('small', 'none' if all_in else 'all'), disabled=not can, on_click=lambda _: page.pick(sessions),
                               aria_label=f'{"Leave out" if all_in else "Pick"} all of {day(date)}') if len(sessions) > 1 else tag('b.all', day(date)),
               tag('div.takes', *[take(page, one) for one in sessions]), key=date)

def take(page, session):
    """One recording that can be picked."""
    on = session.path in page.picked and not session.missing
    return tag('button.take', tag('i.box', icon(TICK)), tag('span', session.name, tag('small', length(session).strip())), key=session.path, role='checkbox',
               aria_checked=str(on).lower(), disabled=bool(session.missing), title=session.missing or session.path, on_click=lambda _: page.pick([session]))

def session_panel(page):
    """The name of a new session, and where its results go. The folders of the latest session are filled in."""
    why = lambda name: [tag('p.wrong', f'{page.unfit[name]}.', key=f'{name} why')] if name in page.unfit else []
    folder = lambda label, name, more: field(label, folder_field(page, f'{label} folder', page.place_for(name), lambda text: page.set_place(name, text),
                                                                 placeholder=more))
    guess = configs.new_name([one.path for one in page.chosen]) if page.chosen else 'from the recordings'
    return tag('section.mod.to', tag('header', tag('h2', 'Session')),
               field('Name', text_field(page.called, page.call, aria_label='Name', placeholder=guess)), *why('run_name'),
               folder('Results', 'local_output', 'a folder on this computer'), *why('local_output'),
               folder('Copy to', 'remote_output', 'nowhere'), *why('remote_output'),
               tag('p.note', 'Next you see the session on the board. Check its settings there, then start it.'), key='to', aria_label='Session')

def field(label: str, control):
    return tag('div.f', tag('span', label), control, key=label)

def length(session) -> str:
    return ' ' + (duration(session.seconds / 60) if session.seconds else 'not readable')

def mini(run):
    """The board again, one small square for each cell."""
    drawn, width, height = [], 12.5, 8.5
    for y, probe in enumerate(run.probes):
        for x, step in enumerate(STEPS):
            job, look = run.jobs.get((step, probe)), None
            if job:
                look, _ = looks(job, step)
            if look:
                left, up = x * width, y * height
                shape = f'M{left + .9} {up + .9}h9.2v5.2h-9.2z' if look in ('run', 'bad') else f'M{left} {up}h11v7h-11z'
                drawn.append(tag(f'path.{look}', d=shape, style=colour(run, probe)))
    return tag('svg.mini', *drawn, width=len(STEPS) * width, height=len(run.probes) * height, aria_hidden='true') if drawn else None


# ── The board ─────────────────────────────────────────────────

def looks(job, step: str) -> tuple[str, object]:
    """One of the five looks of a cell, and what stands in it."""
    if job.state == 'running':
        return 'run', job.shows
    if job.state == 'failed':
        return 'bad', 'failed'
    if job.state == 'done' and job.wrong:
        return 'bad', job.shows
    if job.state in ('done', 'out of date', 'removed'):
        shows = 'deleted' if job.state == 'removed' else job.shows or icon(TICK)
        return 'done' if job.state == 'done' else 'old', shows
    return 'todo', job.state        # nothing yet, or stopped

def board(page):
    run = page.run
    if not run.sessions:
        return tag('section.board', tag('div.start', tag('p.note', 'There are no recordings in this session.'), plus(page)))
    rows = [(probe, colour(run, probe), '.adc' if probe == ADC else '') for probe in run.probes]
    band = lambda content, probe, style, kind, more='': tag(f'div.band{kind}{more}', *content, style=style, key=probe)
    title, unit = plot_name(page)

    names = tag('div.names', tag('div.hd.what', tag('p', title, tag('small', unit))),
                *[band(name(page, probe), probe, style, kind, '.name') for probe, style, kind in rows])
    time = tag('div.time', *[recording(page, i, rows) for i in range(len(run.sessions))], style=f'--m:{len(run.sessions)}')
    joint = tag('div.joint', tag('div.hd', plus(page)))
    pipes = tag('div.pipes', tag('div.hd', tag('b.who', ''), *[step_header(page, step) for step in STEPS]),
                *[band([tag('b.who', probe_label(probe)), *[cell(page, step, probe) for step in STEPS]], probe, style, kind) for probe, style, kind in rows])
    return tag('section.board', names, time, joint, pipes, style=f'--n:{len(rows)}', aria_label='Recordings and steps of every probe')

def name(page, probe: str) -> list:
    """The switch and the name of a probe."""
    run, lit = page.run, '.lit' if page.open['probe'] == probe else ''
    button = tag(f'button.nm{lit}', tag('span', probe_label(probe)), tag('small', beside(page, probe)) if beside(page, probe) else None,
                 on_click=lambda _: page.open_probe(probe))
    if probe == ADC:
        return [button]
    on = probe not in run.off
    return [tag('button.sw', role='switch', aria_checked=str(on).lower(), aria_label=probe, disabled=run.locked,
                title=f'{"Leave out" if on else "Use"} {probe}', on_click=lambda _: page.switch(probe, not on)), button]

def recording(page, i: int, rows: list):
    """One recording: a column as wide as it is long, with a plot for every probe."""
    run, session = page.run, page.run.sessions[i]
    moment, seconds = page.moment, session.seconds or 0
    lit = moment is not None and moment[0] == i
    head = tag(f'button.rh{".lit" if lit else ""}', session.name,
               tag('small', duration(session.seconds / 60) if session.seconds else unusable(session) or '…'),
               title=session.missing or session.path, on_click=lambda _: page.open_moment(session.path, seconds / 2))
    plots = []
    for probe, style, kind in rows:
        content, look, scale = plot(page, probe, i)
        look += '.off' if probe in run.off else ''
        plots.append(tag(f'div.band{kind}', tag(f'button.st{look}', *content, on_click=lambda x: page.open_moment(session.path, x * seconds),
                                                aria_label=f'{probe_label(probe)} during {session.name}', **scale),
                         style=style, key=probe))
    here = tag('i.now', style=f'left:{moment[1] / session.seconds:.2%}') if lit and session.seconds else None
    return tag('div.rec', tag('div.hd', head), *plots, here, key=session.path, style=f'flex:{session.seconds or 600:.0f} 1 0',
               data_seconds=session.seconds, data_start=session.start, draggable='false' if run.locked else 'true',
               on_dragstart=lambda _: page.drag(session.path), on_dragover=lambda _: None, on_drop=lambda _: page.drop(session.path))

KINDS = {'sync': 'Clock drift', 'sort': 'Spikes', 'align': 'Worst error'}

def kind_of_plot(run, picked) -> str:
    """The plot of the open step if there are results, or else the spikes, or else the clock drift."""
    has = lambda step: any(one == step and job.state in ('done', 'out of date') for (one, _), job in run.jobs.items())
    return picked[0] if picked and picked[0] in KINDS and has(picked[0]) else 'sort' if has('sort') else 'sync'

def plot_name(page) -> tuple[str, str]:
    kind = kind_of_plot(page.run, page.open['step'])
    top = (page.know('strips', kind) or {}).get('top')
    return (KINDS[kind], {'sync': f'±{top:g} ms', 'sort': 'by depth', 'align': '0 to 100 µs'}[kind]) if top else ('', '')

def beside(page, probe: str) -> str:
    """The small line under the name of a probe."""
    if probe == ADC:
        many = max(session.inputs for session in page.run.sessions) if page.run.sessions else 0
        return f'{many} inputs' if many else ''
    seen = page.know('strips', kind_of_plot(page.run, page.open['step'])) or {}
    return 'left out' if probe in page.run.off else 'clock drift' if probe in seen.get('own', []) else ''

def unusable(session) -> str:
    return 'not found' if session.missing == GONE else 'not readable' if session.missing else ''

def plot(page, probe: str, i: int) -> tuple[list, str, dict]:
    """What one probe shows during one recording, a class for it, and its scale for the line under the pointer."""
    session = page.run.sessions[i]
    if session.missing:
        return ([tag('b', unusable(session))] if probe == page.run.probes[0] else []), '.none', {}
    if probe == ADC:
        return time_axis(session), '', {}
    drawn = (page.know('strips', kind_of_plot(page.run, page.open['step'])) or {}).get('rows', {}).get(probe)
    drawn = drawn[i] if drawn and i < len(drawn) else None      # the plots of a new recording come a moment later
    if not drawn:
        return [], '', {}
    if 'picture' in drawn:
        return [tag('i.cloud', style=f'mask:url(/spikes/{drawn["picture"]}.png) {drawn["part"]} no-repeat')], '', {}
    scale = {f'data_{word}': drawn[word] for word in ('low', 'top', 'unit')}
    if 'dots' in drawn:
        return [paths(('dots.value', drawn['dots']))], '', scale
    return [paths(('zero', 'M0 50H1000'), ('value', drawn['line']))], '', scale

def time_axis(session) -> list:
    """All times are times of the ADC, so its row is the axis: a mark every ten minutes, and a number at every hour."""
    if not session.seconds:
        return []
    first = -(-session.start // 600) * 600
    marks = [first + i * 600 for i in range(int((session.start + session.seconds - first) // 600) + 1)]
    across = lambda at: (at - session.start) / session.seconds
    line = 'M0 42H1000' + ''.join(f'M{across(at) * 1000:.1f} 42V{51 if at % 3600 else 60}' for at in marks)
    hours = [tag('small', f'{at / 3600:.0f} h' if at else '0', style=f'left:clamp({14 if at else 8}px,{across(at):.2%},100% - 14px)')
             for at in marks if at % 3600 == 0]
    return [paths(('rule', line)), *hours]

def plus(page):
    if page.run.locked:
        return None
    button = tag('button.plus', '+', on_click=page.add_recording, title='Add a recording', aria_label='Add a recording',
                 aria_expanded=str(page.adding).lower())
    if not page.adding:
        return button
    today = {configs.day_of(session.path) for session in page.run.sessions}
    found = sorted(page.fresh or [], key=lambda one: one[0] not in today)       # the same day comes first
    shown = [tag('div.ses', tag('button', tag('span', session.name), tag('small', f'{day(date)},{length(session)}'),
                                on_click=lambda _, path=session.path: page.add(path)), key=session.path)
             for date, sessions in found for session in sessions][:12]
    return tag('div', button, tag('div.runs.more', *(shown or [tag('p.note', 'Looking …' if page.fresh is None else
                                                                   'There are no other recordings in these folders.')])))

def step_header(page, step: str):
    """The name of a step and how long it takes, for all probes together."""
    run, picked = page.run, page.open['step']
    minutes = [job.minutes for (one, _), job in run.jobs.items() if one == step and job.minutes is not None]
    off = '' if any(one == step for one, _ in run.jobs) or run.stands == 'empty' else '.off'
    says = 'off' if off else brief(sum(minutes)) if minutes else ''
    return tag(f'button.sh{off}{".lit" if picked and picked[0] == step else ""}', step.capitalize(), tag('small', says),
               key=step, on_click=lambda _: page.open_step(step))

def cell(page, step: str, probe: str):
    """How one job stands. See looks()."""
    job = page.run.jobs.get((step, probe))
    if job is None:
        return tag('div.cell.off', key=step)
    look, shows = looks(job, step)
    says = f'{probe_label(probe)}, {step}: {job.state or "to do"}{", " + plain(job.why) if job.why else ""}'
    bar = f'--part:{job.part or 0:.3f};--k:{job.of}' if look == 'run' else ''
    picked = '.pick' if page.open['step'] == (step, probe) else ''
    return tag(f'button.cell.{look}{picked}', shows if not isinstance(shows, str) else tag('span', shows) if shows else None,
               key=step, style=bar, title=says, aria_label=says, on_click=lambda _: page.open_step(step, probe))
