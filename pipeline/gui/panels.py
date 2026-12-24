"""The panels: on the right one for a step and one for a probe, or for the session if neither is open. Below the board one for a
moment of a recording."""
import json
from pathlib import Path

from ..utils import ADC, format_size, probe_label
from .board import CLOSE, LEFT, RIGHT, about, clock_time, colour, duration, icon, paths, plain
from .draw import folder_field, tag

ZOOMS = [(4, '4 s'), (.4, '0.4 s'), (3e-4, '0.3 ms')]
FILES = {'sync': 'sync_map.npy', 'join': 'concat', 'sort': 'kilosort', 'align': 'adc_spike_times.npy', 'copy': ''}


def opened(page) -> list[str]:
    """Which panels are open. The recording of a moment may be gone by now."""
    if not page.run.sessions:
        return []
    return [kind for kind in PANELS if (page.moment if kind == 'moment' else page.open[kind]) is not None]

def below(page) -> list:
    return [moment_panel(page)] if 'moment' in opened(page) else []

def beside(page):
    """The column on the right. It is always there, so the plots keep their width when something opens."""
    return tag('aside', *([PANELS[kind](page) for kind in opened(page) if kind != 'moment'] or [session_panel(page)]))


# ── Small things ──────────────────────────────────────────────

def panel(page, kind: str, title: str, tools: list, body: list, foot: list, style: str = '', of: str = ''):
    """of: what the title is about, for example a probe"""
    close = tag('button.x', icon(CLOSE), on_click=lambda _: page.close(kind), aria_label='Close', title='Close') if kind in PANELS else None
    head = tag('h2', tag('span', of), tag('i', '›'), title) if of else tag('h2', title, title=title)
    return tag(f'section.mod.{kind}', tag('header', head, *tools, close), *body, tag('footer', *foot) if any(foot) else None,
               key=kind, style=style, aria_label=f'{of}, {title}' if of else title)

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

def files(rows: list):
    """rows: name, bytes, and what else there is to say"""
    cells = [cell for name, size, more in rows for cell in (tag('code', name), tag('b', format_size(size)), tag('small', more))]
    return tag('div.files', *cells)

def place(page, path, shown: str = ''):
    """A path that opens in the file manager."""
    return tag('button.place', shown or path.name, on_click=lambda _: page.open_path(path), title=str(path))


# ── The session ───────────────────────────────────────────────

def session_panel(page):
    """As long as nothing is open: where everything is."""
    config, sessions = page.run.config, page.run.sessions
    seconds = sum(session.seconds or 0 for session in sessions)
    says = f'{len(sessions)} recording{"s" if len(sessions) != 1 else ""}' + (f', {duration(seconds / 60)}' if seconds else '')
    folders = [('Results', config['local_output']), ('Copies', config.get('remote_output'))]
    return panel(page, 'session', page.run.name, [tag('small', says)],
                 [tag('div.face', None if page.own else setting('Config', place(page, page.run.path)),
                      *[setting(words, place(page, folder, str(folder)) if folder else tag('small', 'nowhere')) for words, folder in folders],
                      note('Click a step, a probe or a recording to see more of it.') if sessions else None)], [])


# ── A probe ───────────────────────────────────────────────────

def probe_panel(page):
    """The contacts of a probe with the units that were found on them, as in viz. For the ADC, its inputs."""
    run, probe = page.run, page.open['probe']
    if probe == ADC:
        return inputs_panel(page)
    seen = page.know('probe', probe) or {}
    says = '' if 'count' not in seen else f'{seen["count"]} contacts' if 'units' not in seen else \
        f'{seen["good"]} good of {seen["units"]}' if seen['units'] else 'no units'
    sort = run.jobs.get(('sort', probe))
    if 'units' in seen and sort and sort.state == 'out of date':
        says += ', out of date'
    body = []
    if seen.get('map'):     # probe.js draws it, and writes into small.tell what is under the pointer
        body = [tag('probe-map', data_map=json.dumps(seen['map'], separators=(',', ':')), role='img', aria_label=f'{probe}: {says}')]
        if 'units' in seen:
            body.append(tag('p.strengths', *[tag(f'span.{kind}', words) for kind, words in
                                             (('good', 'good units'), ('others', 'other units'), ('none', 'no units'))]))
    elif seen.get('why'):
        body = [note(seen['why'])]
    return panel(page, 'probe', probe, [tag('small.rest', says), tag('small.tell')], body, [], colour(run, probe))

def inputs_panel(page):
    """Every input of the ADC, around the moment that the panel next to it shows."""
    i, at = page.moment or (0, 2)
    seen = page.know('inputs', page.run.sessions[i].path, at, near=True) or {}
    rows = [tag('div.in', tag('small', str(i)), tag('div.wave', paths(('', drawn)))) for i, drawn in enumerate(seen.get('paths', []))]
    return panel(page, 'probe', 'ADC', [tag('small', f'{len(rows)} inputs, 4 s at {clock_time(seen["at"])}' if rows else '')],
                 [tag('div.ins', *rows)] if rows else [note(seen['why'])] if seen.get('why') else [], [], colour(page.run, ADC))


# ── A moment of a recording ───────────────────────────────────

def moment_panel(page):
    """The sync pulses of all probes around one moment, with the ADC at the bottom."""
    run, (i, at) = page.run, page.moment
    session = run.sessions[i]
    seen = page.know('moment', session.path, at, page.zoom, near=True) or {}
    tools = [tag('div.arr', arrow('<', 'Previous pulse', seen.get('before') is not None, lambda _: page.open_moment(session.path, seen['before'])),
                 tag('span', clock_time(session.start + seen.get('at', at), page.zoom < 1)),
                 arrow('>', 'Next pulse', seen.get('after') is not None, lambda _: page.open_moment(session.path, seen['after']))),
             choice('Zoom', ZOOMS, page.zoom, page.set_zoom)]
    lanes = []
    for probe, drawn, says, wrong in seen.get('lanes', []):
        lanes.append(tag('div.lane', tag('span', probe_label(probe)), tag('div.wave', paths(('', drawn)) if drawn else None),
                         tag(f'span{".wrong" if wrong else ""}', says) if probe != ADC else tag('small', says),
                         style=colour(run, probe), key=probe))
    body = [tag('div.lanes', tag('i.mid') if lanes else None, *lanes, note(seen['why'], '.wrong') if seen.get('why') else None)]
    last = len(run.sessions) - 1
    tools_below = [] if run.locked else [tag('div.arr', tag('span', 'Move'),
                                             arrow('<', 'Move earlier', i > 0, lambda _: page.move(session.path, -1)),
                                             arrow('>', 'Move later', i < last, lambda _: page.move(session.path, 1))),
                                         tag('button.link', 'Leave out', on_click=lambda _: page.leave_out(session.path))] if last else []
    foot = [tag('small', session.hours) if session.hours else None, place(page, Path(session.path)), *tools_below]
    return panel(page, 'moment', session.name, tools, body, foot)


# ── A step ────────────────────────────────────────────────────

def step_panel(page):
    run, (step, probe) = page.run, page.open['step']
    mine = [name for name in run.probes if (step, name) in run.jobs]
    if probe not in mine:
        probe = mine[0] if mine else None
    job = run.jobs.get((step, probe))
    face = page.face_of(step, job)

    tools = []
    if face == 'settings':
        tools = [tag('small', 'All probes')]
    elif len(mine) > 1 and not (step == 'sync' and face == 'result'):
        short = [probe_label(name).removeprefix('Probe') for name in mine]
        labels = short if len(set(short)) == len(short) else [probe_label(name) for name in mine]
        tools = [choice('Probe', list(zip(mine, labels)), probe, lambda name: page.open_step(step, name))]
    of = probe_label(probe) if probe and face != 'settings' and not (step == 'sync' and face == 'result') else ''

    ran = bool(job and job.state)
    tabs = [('settings', 'Settings')] * (step in SETTINGS) + [('result', 'Progress' if ran and job.state == 'running' else 'Result'),
                                                              ('log', 'Log')] * ran
    head = [choice('View', tabs, face, page.set_face, kind='.tabs')] if len(tabs) > 1 else []
    if face == 'settings':
        body = SETTINGS[step](page)
        if run.locked:
            body.append(note('Locked, because this run has started.' if run.stands == 'running' else
                             'Locked, because this run is in the line. Cancel it to change them.'))
    elif face == 'log':
        body = log(page, step, probe, job)
    elif job is None:
        body = [note('This step is off.')]
    elif job.state == 'running':
        body = progress(page, step, probe, job)
    elif not ran:
        body = [note(NOTHING[step])]
    else:       # a sort that has failed or was removed would say 0 units
        body = RESULTS[step](page, probe, job) if step == 'sync' or job.state in ('done', 'out of date') else []
    if face != 'settings' and ran and job.state != 'running':
        why = [note(f'{job.state.capitalize()}: {plain(job.why)}' if job.state in ('failed', 'out of date') else job.state.capitalize(),
                    '.wrong' if job.state == 'failed' else '.note')] if job.state != 'done' else []
        if job.wrong:
            why.append(note(f'{job.note[0].upper()}{job.note[1:]}.', '.wrong'))
        if step == 'copy' and not run.server:
            why.append(note('The server cannot be reached, so the copy was not checked.'))
        possible = step == 'sort' or step != 'sync' and probe not in run.elsewhere      # the others need files that are not here
        again = again_button(page, step, probe) if possible and not run.locked else []
        body = (why + again + body) if face == 'log' else (why + body + again)

    folder = run.config['local_output']
    if step == 'copy':
        foot = [place(page, run.config['remote_output'])] if run.config.get('remote_output') else []
    elif probe:
        file = '' if step == 'align' and run.config.get('per_shank') else FILES[step]       # there is one for each shank
        foot = [place(page, folder / probe / file, f'{probe}/{file}')]
    else:
        foot = []
    return panel(page, 'step', step.capitalize(), tools, head + [tag('div.face', *body, key=face, style=colour(run, probe) if probe else '')],
                 foot, of=of)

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


# Settings

def join_settings(page) -> list:
    config, locked = page.run.config, page.run.locked
    rates = sorted({None, 1000, 1250, 2500, config.get('target_fs')}, key=lambda rate: rate or 0)
    return [disk(page, 'local'),
            setting('Folder', folder_field(page, 'Folder for the results', page.folder_of('local_output'),
                                           lambda text: page.set('local_output', text), disabled=locked)),
            setting('Decimate', choice('Decimate', [(rate, f'{rate:g}' if rate else 'Off') for rate in rates], config.get('target_fs'),
                                       lambda rate: page.set('target_fs', rate), locked)),
            note('Decimate also writes eeg.dat, with so many samples per second.')]

def sort_settings(page) -> list:
    apart = bool(page.run.config.get('per_shank'))
    return [setting('Shanks', choice('Shanks', [(False, 'Together'), (True, 'Apart')], apart,
                                     lambda value: page.set('per_shank', value), page.run.locked)),
            note('One sort for each shank. A sort of the whole probe is kept.' if apart else 'One sort for the whole probe.')]

def copy_settings(page) -> list:
    config, locked = page.run.config, page.run.locked
    on = config.get('remote_output') is not None
    to = setting('To', folder_field(page, 'Folder for the copy', page.folder_of('remote_output'),
                                    lambda text: page.set('remote_output', text or None), disabled=locked, placeholder='nowhere'))
    if not on:
        return [to, note('Give a folder on the server, and every probe is copied when it is done.')]
    return [disk(page, 'remote'), to,
            setting('Joined files', choice('Joined files', [(True, 'Copy'), (False, 'Leave out')], config.get('copy_joined', True),
                                           lambda value: page.set('copy_joined', value), locked)),
            *others(page), note('Copies only what is new.' if config.get('copy_mode') == 'newer' else '')]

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
    need, whole = sum(size for _, size in parts), max(free, sum(size for _, size in parts), 1)
    fits = need <= free
    return tag('div', tag('div.disk', *[tag('i', style=f'{colour(page.run, name)};width:{size / whole:.2%}', key=name,
                                            title=f'{probe_label(name)}, {format_size(size)}') for name, size in parts]),
               tag('p.much-less', tag('b', format_size(need)), tag('small', f' of {format_size(free)} free'),
                   None if fits else tag('b.wrong', ' Not enough space')), key='disk')

SETTINGS = {'join': join_settings, 'sort': sort_settings, 'copy': copy_settings}


# While it runs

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
    says = ', '.join(filter(None, [job.note, f'about {about(job.left)} left' if job.left else '']))
    return [*shown, note(says[0].upper() + says[1:]) if says else None]


# Results

def sync_result(page, probe, job) -> list:
    seen = page.know('sync') or {}
    rows = [tag('small', ''), tag('small', 'Pulses'), tag('small', 'Clock error')]
    for name, pulses, off, wrong in seen.get('rows', []):
        rows += [tag('b', probe_label(name), style=colour(page.run, name)), tag('span', f'{pulses:,}'),
                 tag(f'span{".wrong" if wrong else ""}', off)]
    return [tag('div.tally', *rows), note('How far every pulse of a probe lands from the same pulse on the ADC, once its clock is corrected.'),
            *map(note, seen.get('notes', []))]

def join_result(page, probe, job) -> list:
    seen = page.know('files', probe)
    if not seen:
        return []
    return [much(format_size(sum(size for _, size, _ in seen)), 'on disk'), files(seen)]

def sort_result(page, probe, job) -> list:
    seen = page.know('sorted_units', probe)
    if not seen:
        return []
    drift = [tag('div.plot', paths(('faint', 'M0 50H1000' + seen['cuts']), *[('', line) for line in seen['drift']]),
                 tag('small', f'The probe moved by up to {seen["moved"]:.0f} µm'))] if seen.get('drift') else []
    return [much(str(seen['good']), f'good of {seen["units"]} units')] + drift

def align_result(page, probe, job) -> list:
    seen = page.know('errors', probe)
    if not seen:
        return []
    bars, limit = seen['bars'], seen['limit']
    wide = 2 * limit / len(bars)
    drawn = [tag('i', style=f'--v:{count / max(*bars, 1):.3f}', title=f'{count:,} pulses, {between(i * wide - limit, wide)}')
             for i, count in enumerate(bars)]
    return [much(f'{seen["spikes"]:,}', 'spikes with their ADC time'),
            tag(f'p{".wrong" if seen["wrong"] else ""}', f'Clock error up to {seen["off"]}'),
            tag('div', tag('div.hist', *drawn, role='img', aria_label=f'How far the pulses land from the ADC, at most {seen["off"]}'),
                tag('div.axis', *[tag('small', text, style=f'left:{at}%') for text, at in
                                  ((f'−{limit:g}', 4), ('0', 50), (f'+{limit:g} µs', 93))])),
            note(f'How far each of {seen["pulses"]:,} sync pulses lands from the ADC’s.')]

def between(low: float, wide: float) -> str:
    late, near, far = low >= 0, min(abs(low), abs(low + wide)), max(abs(low), abs(low + wide))
    return f'{near:.0f} to {far:.0f} µs {"late" if late else "early"}'

def copy_result(page, probe, job) -> list:
    seen = page.know('copied', probe)
    return [much(format_size(seen), 'on the server')] if seen else []

RESULTS = {'sync': sync_result, 'join': join_result, 'sort': sort_result, 'align': align_result, 'copy': copy_result}
NOTHING = {'sync': 'Finds the sync pulses of every probe and compares its clock with the ADC.',
           'join': 'Puts all recordings into one file.',
           'sort': 'Finds the units with Kilosort.',
           'align': 'Gives every spike its time on the ADC clock.',
           'copy': 'Copies the results to the server.'}

def log(page, step: str, probe: str, job) -> list:
    """What the job wrote down. The last lines are in view, see .log in style.css."""
    seen = page.know('log', step, probe) or []
    lines = [tag(f'div{".wrong" if wrong else ""}', tag('span', time), text) for time, text, wrong in seen]
    return [tag('div.log', tag('div', *lines), tabindex='0', role='region', aria_label='Log', key=f'{step} {probe}')]

PANELS = {'step': step_panel, 'probe': probe_panel, 'moment': moment_panel}
