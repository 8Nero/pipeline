"""What the page says about a run. look.py finds out how it is, and here that becomes words, so page.js only has to draw them.

A run has up to five steps for each probe, but there are only three things to know about a probe:

    what did it find?           join and sort    the large number
    does it have the right time?    sync and align   Clock
    is it safe?                 copy             Server

Everything has a tone, which gives it its colour: done, run, bad, old (Continue does it again), wait or todo.
"""
import re
from datetime import datetime, timedelta
from itertools import accumulate
from pathlib import PureWindowsPath

from ..status import OLD_SYNC, has_sort
from ..utils import ADC, probe_label
from . import look
from .look import GONE, Run, size

CLOCK = 'How far the sync pulses of this probe land from those of the ADC, once its clock is corrected'


# ── Words ─────────────────────────────────────────────────────

def duration(minutes: float) -> str:
    """20 s, 48 min, 8 h 25 min"""
    if minutes < 1:
        return f'{max(1, round(minutes * 60))} s'
    hours, rest = divmod(round(minutes), 60)
    return ' '.join([f'{hours} h'] * bool(hours) + [f'{rest} min'] * bool(rest))

def about(minutes: float) -> str:
    return duration(minutes if minutes < 20 else round(minutes / 5) * 5)

def clock(minutes: float) -> str:
    """The time of day so many minutes from now, with the day if that is not clear."""
    return f'{datetime.now() + timedelta(minutes=minutes):{"%H:%M" if minutes < 20 * 60 else "%a %H:%M"}}'

def plain(why: str) -> str:
    """The first line of a reason, without the names that Python gives its errors, and without the place of the log."""
    text = re.sub(r' \(see .*\)$|\b\w+(\.\w+)*(Error|Exception): ', '', why.partition('\n')[0]).strip(' :')
    return text[:1].upper() + text[1:]

def names(probes: list[str]) -> str:
    *first, last = map(probe_label, probes)
    return f'{", ".join(first)} and {last}' if first else last

def colour(probes: list[str], probe: str) -> str:
    """Every probe has the colour that it has in viz: A, B, C or D. Nothing for a fifth one."""
    if probe == ADC:
        return ''
    return probe[-1] if re.fullmatch(r'Probe[A-D]', probe) else 'ABCD'[probes.index(probe):][:1]


# ── How far it is ─────────────────────────────────────────────

SQUARES = {'sync': 1, 'join': 4, 'sort': 12, 'align': 1, 'copy': 4}       # about how the time of a run is spread over its steps
STATES = {'done': 'done', 'run': 'now', 'bad': 'failed', 'old': 'will be made again', 'wait': 'waits', 'todo': 'still to do'}

def blocks(run: Run, probe: str) -> list[dict]:
    """A row of squares for a probe or the ADC, in a group for each step. full: how many of them are done."""
    found = []
    for step, squares in SQUARES.items():
        if (step, probe) in run.jobs:
            job, is_now = run.jobs[step, probe], tone(run, step, probe)
            part = 1 if is_now == 'done' else job.part or 0 if is_now == 'run' else 0
            says = f'{100 * part:.0f} %' if is_now == 'run' and job.part is not None else STATES[is_now]
            found.append({'step': step, 'squares': squares, 'full': int(part * squares), 'tone': is_now, 'title': f'{step.capitalize()}: {says}'})
    return found

def share(run: Run) -> float:
    """How much of a run is done, from 0 to 1."""
    rows = [one for probe in run.probes if probe not in run.off for one in blocks(run, probe)]
    done = sum(one['squares'] if one['tone'] == 'done' else one['full'] for one in rows)
    return done / max(sum(one['squares'] for one in rows), 1)


# ── A probe ───────────────────────────────────────────────────

def tone(run: Run, step: str, probe: str) -> str:
    job = run.jobs.get((step, probe))
    if not job:
        return 'todo'
    if look.has_failed(run, step, probe) or job.wrong:
        return 'bad'
    if job.state in ('running', 'done'):
        return 'run' if job.state == 'running' else 'done'
    if look.waits(run, step, probe)[0]:
        return 'wait'
    return 'old' if job.state in ('out of date', 'removed', 'stopped') else 'todo'

def reason(run: Run, step: str, probe: str) -> str:
    """Why a step is not done, in a sentence."""
    job, is_now = run.jobs[step, probe], tone(run, step, probe)
    if is_now == 'bad':
        return plain(job.why if job.state == 'failed' else job.note)
    if is_now == 'old':
        return 'Was broken off' if job.state == 'stopped' else 'Was deleted' if job.state == 'removed' else plain(job.why)
    if is_now == 'todo' and (needs := look.waits(run, step, probe)[1]):
        return f'Needs the {needs} first'
    return ''

def row(run: Run, step: str, probe: str, what: str, done: str, title: str = '') -> dict:
    """One line below the probe."""
    job, is_now = run.jobs[step, probe], tone(run, step, probe)
    says = {'done': done, 'run': job.shows or 'now', 'bad': 'failed' if job.state == 'failed' else job.shows or 'wrong',
            'old': 'stopped' if job.state == 'stopped' else 'deleted' if job.state == 'removed' else 'out of date', 'wait': 'waits', 'todo': '–'}[is_now]
    return {'what': what, 'says': says, 'tone': is_now, 'why': reason(run, step, probe), 'title': title, 'opens': ''}

def found(run: Run, probe: str) -> dict:
    """The large number: what the sort has found, or how far it is."""
    sort, join = (run.jobs.get((step, probe), look.Job()) for step in ('sort', 'join'))
    now, before = tone(run, 'sort', probe), tone(run, 'join', probe)
    step, job = ('join', join) if now != 'done' and before in ('run', 'bad') else ('sort', sort)
    is_now = tone(run, step, probe)
    left = f', {about(job.left)} left' if job.left is not None else ''
    if is_now == 'run':
        doing = 'Joining the recordings' if step == 'join' else ' '.join(filter(None, [job.phases[job.at] if job.phases else 'Sorting', job.note and f'({job.note})']))
        return {'big': job.shows or '…', 'small': doing + left, 'tone': 'run', 'why': ''}
    if is_now == 'bad':
        return {'big': 'Failed' if job.state == 'failed' else 'Unreadable', 'small': 'to join' if step == 'join' else 'to sort' if job.state == 'failed' else '',
                'tone': 'bad', 'why': reason(run, step, probe)}
    if sort.of:
        return {'big': sort.shows, 'small': f'good unit{"s" * (sort.shows != "1")} {sort.of}', 'tone': now, 'why': reason(run, 'sort', probe)}
    small = {'wait': 'Waits for its turn', 'old': 'Not sorted'}.get(now, 'Not sorted yet')
    return {'big': '', 'small': small, 'tone': now, 'why': reason(run, 'sort', probe)}

def filled(run: Run, probe: str) -> float | None:
    """How far up the picture of a probe is filled, from 0 to 1: as far as the large number says. None if it is not joined or sorted now."""
    return next((job.part or 0 for step in ('join', 'sort') if (job := run.jobs.get((step, probe))) and job.state == 'running' and tone(run, 'sort', probe) != 'done'), None)

def probe_of(run: Run, probe: str) -> dict:
    off = probe in run.off
    seen = {'name': probe, 'label': probe_label(probe), 'colour': colour(run.probes, probe), 'off': off, 'part': None, 'plays': False, 'rows': [], 'note': ''}
    if off or not any(name == probe for _, name in run.jobs):
        return seen | {'big': '', 'small': 'Left out' if off else 'Not in these recordings', 'tone': 'todo', 'why': '', 'again': False}
    sync = run.jobs['sync', probe]
    seen |= found(run, probe) | {'part': filled(run, probe), 'plays': tone(run, 'sort', probe) == 'done' and bool(run.jobs['sort', probe].record.get('recordings'))}
    opens = 'clock' if look.has_result(run, 'sync', probe) else ''
    seen['rows'].append(row(run, 'sync', probe, 'Clock', sync.shows or 'synced', CLOCK) | {'opens': opens})
    if tone(run, 'sort', probe) == 'done' and tone(run, 'join', probe) in ('bad', 'old', 'run'):        # the sort is fine without it
        seen['rows'].append(row(run, 'join', probe, 'EEG', 'made'))
    if tone(run, 'align', probe) in ('bad', 'old', 'run') and run.jobs['align', probe].why != OLD_SYNC:
        seen['rows'].append(row(run, 'align', probe, 'Spike times', 'made'))
    if ('copy', probe) in run.jobs:
        seen['rows'].append(row(run, 'copy', probe, 'Server', 'copied'))
    seen['rows'] = [one for one in seen['rows'] if one['tone'] != 'todo' or one['why']]        # before the start there is nothing to say
    try:
        seen['note'] = ' '.join(look.early_ends(run, probe))
    except (OSError, ValueError, LookupError, EOFError):        # the clock says already that it cannot be read
        pass
    if probe in run.elsewhere:
        seen['note'] = 'Only on the server, so it is left alone here.'
    seen['again'] = not run.locked and any(has_sort(probe, {**run.config, 'per_shank': kind}) for kind in (False, True))
    return seen

def adc_of(run: Run) -> dict | None:
    """The ADC has nothing to sort, so it only shows up while it is worked on, or if something is wrong."""
    tones = {step: tone(run, step, ADC) for step in ('sync', 'join', 'copy') if (step, ADC) in run.jobs}
    if not set(tones.values()) & {'bad', 'run', 'old'}:
        return None
    step = min(tones, key=lambda step: ('bad', 'run', 'old', 'wait', 'todo', 'done').index(tones[step]))
    doing = {'sync': 'syncing', 'join': 'joining', 'copy': 'copying'}[step]
    says = {'run': doing, 'bad': f'{step} failed', 'old': 'out of date'}[tones[step]]
    return {'says': says, 'tone': tones[step], 'why': reason(run, step, ADC)}


# ── The run ───────────────────────────────────────────────────

def line_of(run: Run) -> dict:
    """A session in the list. When it is done, its results say so: the good units of each probe, in the colour of the probe."""
    states = {job.state for job in run.jobs.values()}
    counts = []
    if run.stands == 'running':
        tone, says = 'run', f'{about(run.minutes)} left' if run.minutes else 'running'
    elif run.stands in ('waiting', 'broken off'):
        tone, says = ('wait', 'waits') if run.stands == 'waiting' else ('old', 'stopped')
    elif run.stands == 'failed' or 'failed' in states or any(job.wrong for job in run.jobs.values()):
        tone, says = 'bad', 'failed'
    elif not run.config:
        tone, says = 'bad', 'not readable'
    elif not states - {''}:
        tone, says = 'new', 'new'
    elif states == {'done'} or run.stands == 'done' and run.sessions:       # with a copy on the server, not everything has to be here
        tone, says = 'done', ''
        counts = [[colour(run.probes, probe), run.jobs['sort', probe].shows] for probe in run.probes if ('sort', probe) in run.jobs]
        says = '' if all(number for _, number in counts) and counts else 'done'
    else:
        tone, says = 'old', 'unfinished'
    return {'name': run.name, 'tone': tone, 'says': says, 'part': share(run) if run.stands == 'running' else None, 'counts': counts if tone == 'done' and not says else []}

def bad_recording(run: Run):
    """A recording that is there but cannot be read. Not if the results were made from it, then it does not matter any more."""
    known = {name for job in run.jobs.values() for name, _ in job.record.get('recordings') or []}
    if run.stands == 'done' and not known:      # from before there were status files
        return None
    return next((one for one in run.sessions if one.missing not in ('', GONE) and PureWindowsPath(one.path).name not in known), None)

def go(run: Run, line: list[dict]) -> dict:
    """How the run stands in a few words, and the one thing to do about it."""
    says, more, wrong, do = '', '', False, None
    if run.stands == 'running':
        says = f'Done about {clock(run.minutes)}' if run.minutes is not None else 'Running'
        do = ['stop', 'Stop']
        more = f'Stop loses {duration(run.loses)} of work' if run.loses >= 1 else ''
    elif run.stands == 'waiting':
        says, do = f'After {", ".join(run.ahead)}' if run.ahead else 'Starting', ['stop', 'Cancel']
    elif bad := bad_recording(run):
        says, more, wrong = f'{bad.name} cannot be used', bad.missing, True
    elif run.stands == 'done':
        rest = [probe for probe in run.probes if any(job.state != 'done' for (_, name), job in run.jobs.items() if name == probe)]
        half = [probe for probe in rest if ('copy', probe) in run.jobs and run.jobs['copy', probe].state not in ('done', 'out of date', '')]
        says = f'The copy of {names(half)} is not finished' if half else f'{names(rest)} {"is" if len(rest) == 1 else "are"} on the server' if rest else ''
        more = 'With times from an older version, see the README' if any(job.why == OLD_SYNC for job in run.jobs.values()) else ''
        do = ['open', 'Open folder']
    elif run.stands == 'empty':
        gone = [session.name for session in run.sessions if session.missing]
        says, wrong = f'{", ".join(gone) if len(gone) < len(run.sessions) else "The recordings"} cannot be found', bool(gone)
        more = f'Connect the server{", or leave it out" if len(gone) < len(run.sessions) else ""}'
        if not gone:
            says, more = 'Every probe is left out' if run.sessions else 'There are no recordings in this session', ''
    else:
        busy = next((one['name'] for one in line if one['state'] in ('running', 'waiting')), None)
        do = ['start', 'Sort' if run.stands == 'ready' else 'Continue']
        says = ' '.join(filter(None, [f'Takes about {about(run.minutes)}' if run.minutes else '', f'after {busy}' if busy else '']))
        says = says[:1].upper() + says[1:]
        if run.stands == 'broken off':
            more = f'The computer or the program stopped, {run.place["since"][5:16]}'
        elif run.place.get('state') == 'failed' and not any(
                run.place['why'].startswith(f'{probe_label(probe)} {step}: ')
                for (step, probe), job in run.jobs.items() if job.state in ('failed', 'done')):     # no probe shows it, and it still holds
            more, wrong = f'The last run failed. {plain(run.place["why"])}', True
    return {'says': says, 'more': more, 'wrong': wrong, 'do': do}

def question(run: Run) -> dict:
    """What to ask before a run replaces a sort."""
    probes = [*run.old_sorts]
    there = [probe for probe in probes if probe in run.only_there]
    which = 'It' if there == probes else f'The one of {names(there)}' if there else ''
    why = f'{which} is only on the server, maybe from another computer.' if there else 'It was made from other recordings.'
    kept = 'The server keeps it in the folder old_sorts.' if there == probes else 'Your work in phy goes too.'
    return {'title': f'Replace the sort of {names(probes)}?', 'text': f'{why} {kept}', 'replace': [['sort', probe] for probe in probes]}

def space(run: Run) -> list[str]:
    """A warning for each disk that is too small for what is still to be written."""
    shown = []
    for side, words in (('local', 'the results'), ('remote', 'the copy')):
        seen = run.config.get(f'{side}_output') and look.disk(run, side) or {}
        need = sum(count for _, count in seen.get('parts', []))
        if need > seen.get('free', need):
            shown.append(f'Not enough space for {words}: it needs {size(need)}, and {size(seen["free"])} are free')
    return shown

def whole(run: Run, line: list[dict]) -> dict:
    """Everything that the page shows of the open session, apart from the picture of each probe."""
    probes = [probe_of(run, probe) for probe in run.probes if probe != ADC]
    for seen in probes:     # changes when the picture does
        seen['stamp'] = f'{run.jobs.get(("sort", seen["name"]), look.Job()).state} {look.stamp(*look.sort_files(run.config, seen["name"]))}'
    line_says = line_of(run)
    if line_says['tone'] not in ('done', 'new'):        # before, there is nothing to see, and after that the units are the better picture
        for seen in probes:
            seen['blocks'] = blocks(run, seen['name'])
    timed = any(not one.missing for one in run.sessions) or any(look.has_result(run, 'sync', one['name']) and (look.has_result(run, 'sort', one['name']) or look.has_result(run, 'join', one['name'])) for one in probes)
    starts = accumulate((one.seconds or 0 for one in run.sessions), initial=0)       # seconds, once they are joined
    return {'name': run.name, 'locked': run.locked, 'timed': timed and not run.locked, 'line': line_says,
            'adc_blocks': blocks(run, ADC) if line_says['tone'] not in ('done', 'new') and ADC in run.probes else [],
            'go': go(run, line), 'probes': probes, 'adc': adc_of(run), 'has_adc': ADC in run.probes,
            'server': run.server, 'recordings': [{'path': one.path, 'name': one.name, 'missing': one.missing, 'at': at,
                                                  'long': duration(one.seconds / 60) if one.seconds else ''} for one, at in zip(run.sessions, starts)]}
