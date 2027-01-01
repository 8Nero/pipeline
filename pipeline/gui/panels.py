"""The panels. On the right is the inspector: what there is to know about the thing that is picked in the tree. Below the plots are a
moment of a recording and the log. The settings and the logs have a tab of their own."""
import json
from pathlib import Path

from ..utils import ADC, probe_label
from .board import (CLOSE, DOWN, LEFT, LIE, RIGHT, STAND, UP, clock, clock_time, colour, day, duration, icon, names, paths, plain)
from .draw import folder_field, tag, text_field
from .look import size

ZOOMS = [(4, '4 s'), (.4, '0.4 s'), (3e-4, '0.3 ms')]
FILES = {'sort': 'kilosort', 'align': 'adc_spike_times.npy'}


def opened(page) -> list[str]:
    """Which panels are open. The recording of a moment may be gone by now."""
    if not page.run.sessions:
        return []
    return [kind for kind in PANELS if (page.moment if kind == 'moment' else page.open[kind]) is not None]

def under(page) -> list[str]:
    """Those below the board: a moment of a recording, and the probe if it lies on its side."""
    return [kind for kind in opened(page) if kind == 'moment' or kind == 'probe' and page.lying and page.open['probe'] != ADC]

def below(page) -> list:
    return [*[PANELS[kind](page) for kind in reversed(under(page))], dock(page)]

def flat(page) -> int:
    """How many pixels a probe needs from side to side if it lies: for its scale, and for the columns of contacts of every shank."""
    seen = page.know('probe', page.open['probe']) if page.open['probe'] not in (None, ADC) else None
    probe = (seen or {}).get('map') or {'shanks': 1, 'columns': 1}
    return 28 + probe['shanks'] * max(37, 8 * probe['columns'])

def beside(page):
    """The inspector. It is always there, so the plots keep their width when something is picked."""
    return tag('aside', *([PANELS[kind](page) for kind in opened(page) if kind not in under(page)] or [session_panel(page)]))


# ── Small things ──────────────────────────────────────────────

def panel(page, kind: str, title: str, tools: list, body: list, foot: list, style: str = ''):
    close = tag('button.x', icon(CLOSE), on_click=lambda _: page.close(kind), aria_label='Close', title='Close') if kind in PANELS else None
    return tag(f'section.mod.{kind}', tag('header', tag('h2', title, title=title), *tools, close), *body, tag('footer', *foot) if any(foot) else None,
               key=kind, style=style, aria_label=title)

def choice(label: str, options: list, picked, choose, off: bool = False, kind: str = ''):
    """A few buttons, one of them pressed. options: (value, text)"""
    return tag(f'div.seg{kind}', *[tag('button', text, key=str(value), aria_pressed=str(value == picked).lower(), disabled=off,
                                       on_click=lambda _, value=value: choose(value)) for value, text in options],
               role='group', aria_label=label)

def setting(label: str, control):
    return tag('div.f', tag('span', label), control, key=label)

def arrow(way: str, label: str, on: bool, action):
    return tag('button', icon(LEFT if way == '<' else RIGHT), aria_label=label, title=label, disabled=not on, on_click=action)

def much(value: str, words: str = '', kind: str = ''):
    return tag(f'p.much{kind}', value, tag('small', words))

def note(text: str, kind: str = '.note'):
    return tag(f'p{kind}', text)

def files(page, folder: Path, rows: list):
    """rows: name, bytes, and what else there is to say"""
    cells = [cell for name, count, more in rows for cell in (place(page, folder / name), tag('b', size(count)), tag('small', more))]
    return tag('div.files', *cells)

def facts(rows: list):
    """rows: what it is, and a text or a tag. Those without anything are left out."""
    return tag('dl.facts', *[tag('div', tag('dt', words), tag('dd', value), key=words) for words, value in rows if value])

def when(moment: str) -> str:
    """22 Dec 18:40, from 2026-12-22 18:40:00+01:00"""
    return f'{day(moment[:10])} {moment[11:16]}'

def place(page, path, shown: str = ''):
    """A path that opens in the file manager."""
    return tag('button.place', shown or path.name, on_click=lambda _: page.open_path(path), title=str(path))


# ── The session ───────────────────────────────────────────────

STANDS = {'empty': '', 'ready': 'not started', 'partly': 'not finished'}

def session_panel(page):
    """As long as nothing else is picked."""
    run, config = page.run, page.run.config
    seconds, taking_part = sum(one.seconds or 0 for one in run.sessions), [probe for probe in run.probes if probe not in run.off]
    done = sum(job.state == 'done' for job in run.jobs.values())
    rows = [('State', tag('span.wrong', 'failed') if run.failed else STANDS.get(run.stands, run.stands)),
            ('Steps', f'{done} of {len(run.jobs)} done' if run.jobs else ''),
            ('Recordings', f'{len(run.sessions)}, {duration(seconds / 60)}' if seconds else str(len(run.sessions))),
            ('Probes', names(taking_part)),
            ('EEG', f'{config["target_fs"]:g} Hz' if config.get('target_fs') else 'off'),
            ('Shanks', 'sorted apart' if config.get('per_shank') else 'sorted together')]
    folders = [('Results', config['local_output']), ('Copies', config.get('remote_output'))] + [('Config', run.path)] * (not page.own)
    return tag('section.mod.session', tag('header', tag('h2', run.name)), facts(rows),
               *[tag('div.path', tag('small', words), place(page, folder, str(folder)), key=words) for words, folder in folders if folder],
               key='session', aria_label='Session')


# ── A probe ───────────────────────────────────────────────────

def probe_panel(page):
    """The contacts of a probe with the units that were found on them, as in viz. For the ADC, its inputs."""
    run, probe = page.run, page.open['probe']
    if probe == ADC:
        return inputs_panel(page)
    seen = page.know('probe', probe) or {}
    sort = run.jobs.get(('sort', probe))
    old = 'out of date' if 'units' in seen and sort and sort.state == 'out of date' else ''
    says = [f'{seen["good"]} good of {seen["units"]} units' if 'units' in seen else f'{seen.get("count")} contacts', old]
    body = []
    if seen.get('map'):     # probe.js draws it, and writes into small.tell what is under the pointer
        body = [tag('probe-map', data_map=json.dumps(seen['map'], separators=(',', ':')), role='img', aria_label=f'{probe}: {", ".join(filter(None, says))}')]
        if 'units' in seen:
            body.append(tag('p.strengths', *[tag(f'span.{kind}', words) for kind, words in
                                             (('good', 'good units'), ('others', 'others'), ('none', 'none'))]))
    elif seen.get('why'):
        body = [note(seen['why'])]
    says_turn = 'Put it on the right, standing' if page.lying else 'Lay it down, below the board'
    turn = tag('button.x.turn', icon(STAND if page.lying else LIE), on_click=page.turn_probe, aria_label=says_turn, title=says_turn)
    return panel(page, 'probe', probe, [tag('small.rest', old), tag('small.tell'), turn], body, [],
                 colour(run, probe))

def inputs_panel(page):
    """Every input of the ADC, around the moment that the panel next to it shows."""
    i, at = page.moment or (0, 2)
    seen = page.know('inputs', page.run.sessions[i].path, at, near=True) or {}
    rows = [tag('div.in', tag('small', str(i)), tag('div.wave', paths(('', drawn)))) for i, drawn in enumerate(seen.get('paths', []))]
    return panel(page, 'probe', 'ADC', [tag('small', '4 s' if page.moment else f'4 s at {clock_time(seen["at"])}') if rows else None],
                 [tag('div.ins', *rows)] if rows else [note(seen['why'])] if seen.get('why') else [], [], colour(page.run, ADC))


# ── A moment of a recording ───────────────────────────────────

def moment_panel(page):
    """The sync pulses of all probes around one moment, with the ADC at the bottom."""
    run, (i, at) = page.run, page.moment
    session = run.sessions[i]
    seen = page.know('moment', session.path, at, page.zoom, near=True) or {}
    last = len(run.sessions) - 1
    what = [] if run.locked or not last else [tag('div.arr.way', tag('span', 'Move'),
                                                  arrow('<', 'Move earlier', i > 0, lambda _: page.move(session.path, -1)),
                                                  arrow('>', 'Move later', i < last, lambda _: page.move(session.path, 1))),
                                              tag('button.link', 'Leave out', on_click=lambda _: page.leave_out(session.path))]
    tools = [tag('div.arr.when', arrow('<', 'Previous pulse', seen.get('before') is not None, lambda _: page.open_moment(session.path, seen['before'])),
                 tag('span', clock_time(session.start + seen.get('at', at), page.zoom < 1)),
                 arrow('>', 'Next pulse', seen.get('after') is not None, lambda _: page.open_moment(session.path, seen['after']))),
             choice('Zoom', ZOOMS, page.zoom, page.set_zoom)]
    lanes = []
    for probe, drawn, says, wrong in seen.get('lanes', []):
        lanes.append(tag('div.lane', tag('span', probe_label(probe)), tag('div.wave', paths(('', drawn)) if drawn else None),
                         tag(f'span{".wrong" if wrong else ""}', says),
                         style=colour(run, probe), key=probe))
    body = [tag('div.lanes', tag('i.mid') if lanes else None, *lanes, note(seen['why'], '.wrong') if seen.get('why') else None)]
    return panel(page, 'moment', session.name, [tag('div.what', place(page, Path(session.path)), *what), *tools], body, [])


# ── A step ────────────────────────────────────────────────────

def step_panel(page):
    """What a job has made, or how far it is. Its log is in the panel below, and its settings have a tab."""
    run, (step, probe) = page.run, page.open['step']
    mine = [name for name in run.probes if (step, name) in run.jobs]
    job = run.jobs.get((step, probe))
    title, ran = f'{probe_label(probe)} {step}', bool(job and job.state)
    if job is None:
        body = [note('This step is off.')]
    elif job.state == 'running':
        body = progress(page, step, probe, job)
    elif not ran:
        body = [note('Not run yet.')]
    else:       # a sort that has failed or was removed would say 0 units
        body = RESULTS[step](page, probe, job) if step == 'sync' or job.state in ('done', 'out of date') else []
    again = []
    if ran and job.state != 'running':
        why = trouble(run, step, mine if step == 'sync' else [probe])       # the pulses are those of all probes
        if step == 'copy' and not run.server:
            why.append(note('The server cannot be reached, so the copy was not checked.'))
        body = why + body
        possible = step == 'sort' or step != 'sync' and probe not in run.elsewhere      # the others need files that are not here
        again = again_button(page, step, probe) if possible and not run.locked else []

    made = None
    if ran and step == 'copy' and run.config.get('remote_output'):
        made = place(page, run.config['remote_output'] / probe, str(run.config['remote_output'] / probe))
    elif ran and step in FILES:
        file = '' if step == 'align' and run.config.get('per_shank') else FILES[step]       # there is one for each shank
        made = place(page, run.config['local_output'] / probe / file)
    record = job.record if ran else {}
    rows = [('Started', when(record['started']) if record.get('started') else ''),
            ('Took', duration(record['seconds'] / 60) if job and job.state != 'running' and record.get('seconds') else ''),
            ('Ends', f'about {clock(job.left)}' if job and job.left is not None else ''),
            ('Computer', record.get('computer')), ('Folder' if step in ('sort', 'copy') else 'File', made)]
    return panel(page, 'step', title, [], [tag('div.face', *body, facts(rows), *again, key=title, style=colour(run, probe))], [], colour(run, probe))

def trouble(run, step: str, probes: list) -> list:
    """What is not right with these jobs. It says of which probe only if not all have it."""
    found = {}
    for probe in probes:
        job = run.jobs[step, probe]
        why, word = plain(job.why), {'removed': 'deleted'}.get(job.state, job.state)
        if job.state == 'failed':
            found.setdefault((why or 'Failed', '.wrong'), []).append(probe)
        elif job.state not in ('done', 'running', ''):
            found.setdefault((word.capitalize() + (f': {why}' if why else ''), '.note'), []).append(probe)
        if job.wrong:
            found.setdefault((f'{job.note[0].upper()}{job.note[1:]}.', '.wrong'), []).append(probe)
    return [note(text if len(those) == len(probes) else f'{names(those)}: {text}', kind) for (text, kind), those in found.items()]

def again_button(page, step: str, probe: str) -> list:
    """Run one job again. A sort can hold work of yours, so that needs a second click. One that has failed goes on where it was."""
    run, whole = page.run, [[step, probe]]
    if page.asks == ('again', step, probe):
        there = ' on the server' if probe in run.elsewhere | run.only_there else ' here and on the server' if run.config.get('remote_output') else ''
        kept = 'The old one is kept in the folder old_sorts.' if there == ' on the server' else 'What you changed in phy here goes too.'
        return [note(f'This replaces the sort{there}. {kept}', ''),
                tag('div.acts', tag('button.btn.little.first-choice', 'Replace', key='replace', disabled=not page.ripe,
                                    on_click=lambda _: page.run_again(step, probe, whole)),
                    tag('button.btn.little', 'Keep it', key='keep', on_click=lambda _: page.ask(None)))]
    if step != 'sort':
        action = lambda _: page.run_again(step, probe, whole)
    elif run.jobs[step, probe].state in ('done', 'out of date') or probe in run.old_sorts:
        action = lambda _: page.ask(('again', step, probe))
    else:
        action = lambda _: page.run_again(step, probe, [])
    return [tag('div.acts', tag('button.btn.little', 'Run again', key='again', on_click=action))]


# ── The settings ──────────────────────────────────────────────

def settings_page(page) -> list:
    """All settings of a session, step by step. They are the same for all probes. Beside them, how much of a disk the run needs."""
    run = page.run
    locked = 'Locked while it runs.' if run.stands == 'running' else 'Locked while it waits. Cancel it to change them.' if run.stands == 'waiting' else \
        'This is the copy of a run, so nothing can change.' if run.locked else ''
    parts = [('Session', '', session_settings(page)), ('Join', 'one file of all recordings, and the EEG', join_settings(page)),
             ('Sort', 'with Kilosort', sort_settings(page)), ('Copy', 'to a server', copy_settings(page))]
    space = [tag('section.mod', tag('header', tag('h2', title)), shown, key=side, aria_label=title) for side, title in
             (('local', 'Space for the results'), ('remote', 'Space for the copy')) if run.config.get(f'{side}_output') and (shown := disk(page, side))]
    return [tag('section.form', note(locked) if locked else None,
                *[tag('section.part', tag('h2', words, tag('small', about) if about else None), *controls, key=words, aria_label=words)
                  for words, about, controls in parts], key='form', aria_label='Settings'),
            tag('aside', *space) if space else None]

def session_settings(page) -> list:
    """The name cannot change if there is a folder with this name."""
    run = page.run
    named = any(job.state in ('done', 'out of date') for job in run.jobs.values())
    return [setting('Name', tag('p', run.name)) if run.locked or named else setting('Name', text_field(run.name, page.rename, aria_label='Name')),
            None if page.own else setting('Config', place(page, run.path)), *(removal(page) if page.own else [])]

def removal(page) -> list:
    """Take a session off the list. Asks first."""
    path = page.run.path
    if page.asks != ('remove', path):
        return [tag('div.acts', tag('button.btn.little', 'Remove from the list', key='remove', disabled=page.run.locked,
                                    on_click=lambda _: page.ask(('remove', path))))]
    return [note('The results stay in their folder. Remove this session from the list?'),
            tag('div.acts', tag('button.btn.little', 'Remove', key='yes', disabled=not page.ripe, on_click=lambda _: page.forget(path)),
                tag('button.btn.little', 'Keep it', key='no', on_click=lambda _: page.ask(None)))]

def join_settings(page) -> list:
    config, locked = page.run.config, page.run.locked
    rates = sorted({None, 1000, 1250, 2500, config.get('target_fs')}, key=lambda rate: rate or 0)
    return [setting('Results', folder_field(page, 'Folder for the results', page.folder_of('local_output'),
                                            lambda text: page.set('local_output', text), disabled=locked)),
            setting('EEG', tag('div.unit', choice('Samples per second of eeg.dat', [(rate, f'{rate:g}' if rate else 'Off') for rate in rates],
                                                  config.get('target_fs'), lambda rate: page.set('target_fs', rate), locked), tag('small', 'Hz')))]

def sort_settings(page) -> list:
    apart = bool(page.run.config.get('per_shank'))
    return [setting('Shanks', choice('Shanks', [(False, 'Together'), (True, 'Apart')], apart,
                                     lambda value: page.set('per_shank', value), page.run.locked)),
            note('A sort of the whole probe is kept.') if apart else None]

def copy_settings(page) -> list:
    config, locked = page.run.config, page.run.locked
    to = setting('To', folder_field(page, 'Folder for the copy', page.folder_of('remote_output'),
                                    lambda text: page.set('remote_output', text or None), disabled=locked, placeholder='nowhere'))
    if config.get('remote_output') is None:
        return [to]
    return [to, setting('Joined files', choice('Joined files', [(True, 'Copy'), (False, 'Leave out')], config.get('copy_joined', True),
                                               lambda value: page.set('copy_joined', value), locked)),
            *others(page)]

def others(page) -> list:
    """What happens to files that are there already. Only if the config wants something unusual."""
    mode = page.run.config.get('copy_mode')
    ways = [('newer', 'If newer'), ('all', 'Always'), ('skip-all', 'Never')]
    return [setting('Replace', choice('Replace files', ways, mode, lambda value: page.set('copy_mode', value), page.run.locked))] \
        if mode != 'newer' else []

def disk(page, where: str):
    """How much this run needs, of what is free."""
    seen = page.know('disk', where)
    if not seen:
        return None
    if seen.get('why'):
        return note(seen['why'], '.wrong')
    parts, free = seen['parts'], seen['free']
    need = sum(count for _, count in parts)
    whole = max(free, need, 1)
    fits = need <= free
    return tag('div', tag('div.disk', *[tag('i', style=f'{colour(page.run, name)};width:{count / whole:.2%}', key=name,
                                            title=f'{probe_label(name)}, {size(count)}') for name, count in parts]),
               tag('p.much-less', tag('small', 'Needs '), tag('b', size(need)), tag('small', f', {size(free)} free'),
                   None if fits else tag('b.wrong', ' Not enough space')), key='disk')


# ── A step while it runs, and what it has made ──────────────────

def progress(page, step: str, probe: str, job) -> list:
    """The phases of a job and how far the present one is, as its log says."""
    share = f'{job.share:.0%}' if job.share is not None else ''
    if len(job.phases) > 1:
        shown = [tag('ol.phases', *[tag(f'li{".past" if i < job.at else ".here" if i == job.at else ""}', words,
                                        tag('b', share) if i == job.at and share else None) for i, words in enumerate(job.phases)])]
    elif share:
        shown = [much(share), tag('div.bar', tag('i', style=f'width:{job.share:.1%}'))]
    else:
        shown = [much('…', 'running')]
    return [*shown, note(job.note[0].upper() + job.note[1:]) if job.note else None]

def sync_result(page, probe, job) -> list:
    seen = page.know('sync') or {}
    found = seen.get('pulses', {})
    every = {name for one, name in page.run.jobs if one == 'sync' and name != ADC}
    if len(set(found.values())) < 2 and every <= set(found):
        fine = found and not any(one == 'sync' and job.wrong for (one, _), job in page.run.jobs.items())
        shown = much(f'{next(iter(found.values())):,}', f'pulses{" in every probe" if len(found) > 1 else ""}') if fine else None
    else:       # some are missing, or not every probe has its pulses yet
        shown = tag('div.tally', *[cell for name, pulses in found.items() for cell in
                                   (tag('b', probe_label(name), style=colour(page.run, name)), tag('span', f'{pulses:,} pulses'))])
    return [shown, *map(note, seen.get('notes', []))]

def join_result(page, probe, job) -> list:
    seen = page.know('files', probe)
    return [files(page, page.run.config['local_output'] / probe, seen)] if seen else []

def sort_result(page, probe, job) -> list:
    seen = page.know('sorted_units', probe)
    if not seen:
        return []
    return [tag('div.plot', paths(('faint', 'M0 50H1000' + seen['cuts']), *[('', line) for line in seen['drift']]),
                 tag('small', f'Moved by up to {seen["moved"]:.0f} µm'))] if seen['drift'] else [note('No drift was measured.')]

def align_result(page, probe, job) -> list:
    seen = page.know('errors', probe)
    if not seen:
        return []
    bars, limit = seen['bars'], seen['limit']
    wide = 2 * limit / len(bars)
    drawn = [tag('i', style=f'--v:{count / max(*bars, 1):.3f}', title=f'{count:,} pulses, {between(i * wide - limit, wide)}')
             for i, count in enumerate(bars)]
    return [much(f'{seen["spikes"]:,}', 'spikes'),
            note(f'Clock error up to {seen["off"]}', '.wrong') if seen['wrong'] else None,
            tag('div', tag('div.hist', *drawn, role='img', aria_label=f'How far the pulses land from the ADC, at most {seen["off"]}'),
                tag('div.axis', *[tag('small', text, style=f'left:{at}%') for text, at in
                                  ((f'−{limit:g}', 4), ('0', 50), (f'+{limit:g} µs', 93))])),
            note(f'Clock error of {seen["pulses"]:,} pulses')]

def between(low: float, wide: float) -> str:
    late, near, far = low >= 0, min(abs(low), abs(low + wide)), max(abs(low), abs(low + wide))
    return f'{near:.0f} to {far:.0f} µs {"late" if late else "early"}'

def copy_result(page, probe, job) -> list:
    seen = page.know('copied', probe)
    return [much(size(seen), 'on the server')] if seen else []

RESULTS = {'sync': sync_result, 'join': join_result, 'sort': sort_result, 'align': align_result, 'copy': copy_result}


# ── The log ───────────────────────────────────────────────────

def log(page) -> tuple:
    """What the panel is about, and its lines: those of the step that is picked, or else those of the whole run."""
    run, there = page.run, page.open['step']
    if there and there in run.jobs:
        title, style = f'{probe_label(there[1])} {there[0]}', colour(run, there[1])
        found = page.know('log', *there)
        lines = [(time, '', '', text, wrong) for time, text, wrong in found or []]
    else:
        title, style, found = 'whole run', '', page.know('run_log')
        lines = found or []
    if page.only_wrong and page.tab == 'logs':
        lines = [line for line in lines if line[-1]]
    labels = {probe_label(probe): colour(run, probe) for probe in run.probes}
    shown = [tag(f'div{".wrong" if wrong else ""}', tag('time', time), tag('b', probe if probe in labels else '', style=labels.get(probe, '')) if not there else None,
                 tag('i', step) if not there else None, tag('span', text)) for time, probe, step, text, wrong in lines]
    if not shown:
        shown = [tag('div.none', '…' if found is None else 'No errors.' if found else 'Nothing has run yet.')]
    return title, style, tag(f'div.log{"" if there else ".all"}', tag('div', *shown), tabindex='0', role='region', aria_label='Log', key=title)

def dock(page):
    """The log below the plots. It can be folded, so that they have more room."""
    title, style, lines = log(page) if page.docked else ('', '', None)
    words = 'Fold the log' if page.docked else 'Show the log'
    return tag(f'section.mod.dock{"" if page.docked else ".folded"}',
               tag('header', tag('h2', 'Log'), tag('small', title, style=style),
                   tag('button.x', icon(DOWN if page.docked else UP), on_click=page.fold_log, aria_label=words, title=words, aria_expanded=str(page.docked).lower())),
               lines, key='dock', aria_label='Log')

def logs_page(page) -> list:
    title, style, lines = log(page)
    return [tag('section.mod.logs', tag('header', tag('h2', title[0].upper() + title[1:], style=style),
                                        choice('Lines', [(False, 'All'), (True, 'Errors')], page.only_wrong, page.set_wrong)),
                lines, key='logs', aria_label='Log')]

PANELS = {'step': step_panel, 'probe': probe_panel, 'moment': moment_panel}
