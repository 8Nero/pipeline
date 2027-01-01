"""What a run looks like right now: read from its config, the recordings, the status files, the results and the logs.
Nothing here changes anything. The page asks in the background, because the recordings can be on a slow server."""
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PureWindowsPath

import numpy as np

from .. import runner
from ..probe import get_layout, is_joined, lacks, streams_in
from ..status import (KEPT, OLD_SYNC, ONLY_THERE, has_sort, is_elsewhere, left_out, old_sorts, old_sync, on_server, sort_results,
                      server_answers, standings, status_file, where)
from ..utils import ADC, STEPS, files_in, has_step, probe_label, read_record
from . import configs, progress, results

GONE = 'This recording cannot be found.'
LARGE = 1000        # µs. A pulse that lands farther away than this is not noise, some pulses must be missing
SILENT = 10         # s. Pulses that end so long before those of the ADC were cut off, for example by a loose cable
QUIET = 60          # s. Pulses can be switched off a little before the end of a recording, but not so long


class Away(FileNotFoundError):
    """Nothing is broken, but a recording that is needed cannot be reached or was left out."""

@dataclass
class Session:
    """One recording session of Open Ephys."""
    path: str
    name: str                       # a short one for the page
    missing: str = ''               # why it cannot be read
    probes: list = field(default_factory=list)      # and the ADC, all that are in it
    seconds: float | None = None    # how long, by the clock of the ADC

@dataclass
class Job:
    """One step for one probe."""
    state: str = ''                 # as in status.py
    why: str = ''
    record: dict = field(default_factory=dict)      # its status file
    shows: str = ''                 # the result in a word or two, or how far it is
    of: str = ''                    # of how many, for the units of a sort
    wrong: bool = False             # it is done, but the result cannot be right
    minutes: float | None = None    # how long it took, or will take
    part: float | None = None       # how far it is, from 0 to 1
    phases: list = field(default_factory=list)      # what it does one after the other
    at: int = 0                     # the number of the phase it is in
    share: float | None = None      # how much of this phase is done
    note: str = ''
    left: float | None = None       # minutes

@dataclass
class Run:
    path: Path
    config: dict
    name: str
    text: str = ''
    place: dict = field(default_factory=dict)       # its entry in the line of the runner
    stands: str = 'empty'           # empty, ready, waiting, running, partly, done or broken off
    ahead: list = field(default_factory=list)       # names of the runs before it
    probes: list = field(default_factory=list)
    off: set = field(default_factory=set)
    sessions: list = field(default_factory=list)
    jobs: dict = field(default_factory=dict)        # {(step, probe): Job}
    before: list = field(default_factory=list)      # how long jobs of all runs took
    elsewhere: set = field(default_factory=set)     # probes that are sorted, but only on the server. They are left alone
    old_sorts: dict = field(default_factory=dict)   # {probe: what is wrong with its sort}, if a new one would replace it
    only_there: set = field(default_factory=set)    # those of them that are only on the server
    server: bool = True             # whether the folder for the copies can be reached
    minutes: float | None = None    # until all is done
    loses: float = 0                # minutes of work that a stop throws away

    @property
    def locked(self) -> bool:
        """Whether its settings cannot change now. The copy that the runner keeps never changes."""
        return self.stands in ('waiting', 'running') or self.path.parent == runner.file(0, 'yaml').parent


def stamp(*files: Path) -> tuple:
    """Changes when one of these files does."""
    found = []
    for file in files:
        try:
            info = file.stat()
            found.append((info.st_mtime_ns, info.st_size))
        except OSError:
            found.append(None)
    return tuple(found)


# ── The recordings ────────────────────────────────────────────

def read_sessions(paths: list[str]) -> tuple[list[Session], list[str]]:
    """The sessions of a run, and the names of all probes in them, with the ADC at the end."""
    sessions, probes = [], []
    for path, short in zip(paths, configs.short_names(paths)):
        session = Session(path, short)
        try:
            streams = streams_in(path)
            main = ADC if ADC in streams else next(iter(streams))
            session.seconds = float(results.raw_periods([path], main)[-1, 2])
        except (OSError, ValueError, LookupError) as exc:
            why = lacks(path, exc) if isinstance(exc, OSError) else str(exc) if isinstance(exc, ValueError) else 'It cannot be read'
            session.missing = why if os.path.isdir(path) else GONE
        else:
            session.probes = [*streams]
            probes += [name for name in streams if name not in probes]
        sessions.append(session)
    return sessions, sorted(probes, key=lambda name: name == ADC)


def new_recordings(folders: list[str], known: set[str], most: int = 12) -> list[tuple[str, list[Session]]]:
    """The recordings in these folders, or one folder deeper, that are in no session yet. Those of one animal on one day belong
    together. The animal is the folder that they are in, and the first word of their names. The latest first."""
    found, known = {}, {Path(path) for path in known}
    for folder in map(Path, folders):
        paths = configs.sessions_in(folder)
        if not paths and folder.is_dir():
            paths = [path for deeper in sorted(folder.iterdir()) if deeper.is_dir() for path in configs.sessions_in(deeper)]
        for path in paths:
            if path not in known:
                together = (configs.day_of(path), *configs.words(path)[:1]) if configs.day_of(path) else (path.name,)
                found.setdefault(f"{' '.join(together)} {path.parent.name}", []).append(str(path))
    latest = sorted(found, key=lambda key: (configs.DAY.match(key) is not None, key), reverse=True)[:most]
    return [(key, read_sessions(sorted(found[key], key=lambda path: (configs.time_of(path), path)))[0]) for key in latest]


# ── The run ───────────────────────────────────────────────────

def in_line(output: Path, line: list[dict]) -> dict:
    """The entry of a run in the line: the one that is active, or else the last one. A run is known by its folder."""
    mine = [run for run in line if run['output'][0] == str(output)]
    return max(mine, key=lambda run: (run['state'] in ('waiting', 'running'), run['number']), default={})

def signs(path: Path, line: list[dict]) -> tuple:
    """Changes when a job begins or ends, when the run moves in the line, and when the config changes. Quick to read."""
    config = configs.check(path)
    place = in_line(config['local_output'], line)
    records = [(str(file), record.get('state'), record.get('started'), record.get('seconds'))
               for file in sorted(config['local_output'].glob('*/status/*.json')) if (record := read_record(file))]
    return stamp(path), place.get('state'), place.get('number'), [run['number'] for run in line], records

def look(path: Path, line: list[dict]) -> Run:
    """Everything about the run of a config."""
    config = configs.check(path)
    place = in_line(config['local_output'], line)
    active = place.get('state') in ('waiting', 'running')
    if active:      # the runner has a copy, so the file could be about another run by now
        path_now = runner.file(place['number'], 'yaml')
        config = configs.check(path_now)
    run = Run(path, config, config['run_name'], configs.read(path_now if active else path), place)
    streams_in.cache_clear()        # a session can still be growing
    run.sessions, run.probes = read_sessions(config['session_paths'])
    run.off = set(config.get('probe_filter') or [])

    found, run.server = standings(config), server_answers(config)
    run.probes += [name for _, name in found if name not in run.probes]
    run.probes = sorted(dict.fromkeys(run.probes), key=lambda name: name == ADC)
    for (step, probe), (state, why, record) in found.items():
        if probe not in run.off:
            run.jobs[step, probe] = finish(Job(state, why, record), step, probe, run)

    run.elsewhere = {probe for probe in run.probes if is_elsewhere(probe, config)}
    stand(run, line)
    if not active and not any(session.missing for session in run.sessions):
        old = {probe: job.why for (step, probe), job in run.jobs.items() if step == 'sort' and job.state == 'out of date'}
        for step, probe in run.jobs:
            if probe not in run.elsewhere:
                old = old_sorts(step, probe, config) | old
        run.old_sorts = dict(sorted(old.items()))
        run.only_there = {probe for probe, why in old.items() if why == ONLY_THERE
                          or not any(has_sort(probe, {**config, 'per_shank': per_shank}) for per_shank in (False, True))}
    run.before = progress.earlier([*config['local_output'].parent.glob('*')])
    set_times(run)
    return run

def stand(run: Run, line: list[dict]) -> None:
    """How the run as a whole stands: what the line says, or else its jobs."""
    run.place = in_line(run.config['local_output'], line)
    word, states = run.place.get('state'), {job.state for (_, probe), job in run.jobs.items() if probe not in run.elsewhere}
    run.ahead = [other['name'] for other in line if word in ('waiting', 'running') and other['number'] < run.place['number']
                 and other['state'] in ('waiting', 'running')]
    if word in ('waiting', 'running', 'broken off'):
        run.stands = word
    elif word in ('done', 'failed') and run.stands == 'running' and 'running' in states:
        pass        # it has ended just now, and its jobs were read before that
    elif run.jobs:
        run.stands = 'done' if states <= {'done'} else 'ready' if states == {''} else 'partly'

SORTED = .02        # how large a sort is, as a part of the joined file

def in_run(run: Run) -> list[tuple[str, str]]:
    """The jobs that this run does, or would do: all of them, or only those that it was started for."""
    active = run.stands in ('waiting', 'running')
    only, probes = (run.place['only'], run.place['probes']) if active else (None, None)
    return [(step, probe) for step, probe in run.jobs if (not only or step in only)
            and (probe in probes or probe_label(probe) in probes if probes else probe not in run.elsewhere)]

def has_failed(run: Run, step: str, probe: str) -> bool:
    """Whether a job has failed. Not if that was in an earlier run and this one does it again."""
    job = run.jobs[step, probe]
    again = {run.stands, run.place.get('state')} <= {'waiting', 'running'} and (step, probe) in in_run(run)      # not if it has ended just now
    return job.state == 'failed' and not (again and datetime.fromisoformat(job.record['started']) < datetime.fromisoformat(run.place['since']))

def held_up(run: Run, step: str, probe: str) -> str:
    """The step of the same probe that has failed, so this one cannot run. Empty if there is none. As in run_script.run(), a step that
    is not in the run holds up nothing."""
    mine = in_run(run) if run.stands in ('waiting', 'running') else run.jobs
    for need in STEPS[step]:
        if (need, probe) in run.jobs and run.jobs[need, probe].state != 'done' and ((need, probe) in mine or (step, probe) not in mine):
            if failed := need if has_failed(run, need, probe) else held_up(run, need, probe):
                return failed
    return ''

def waits(run: Run, step: str, probe: str) -> tuple[bool, str]:
    """Whether a job that is not done has its turn later in this run, and the step of the same probe that stands in its way: one that
    has failed, or else the last one that has to end."""
    failed = held_up(run, step, probe)
    mine = in_run(run) if run.stands in ('waiting', 'running') else []
    if failed or (step, probe) not in mine or has_failed(run, step, probe):
        return False, failed
    before = [need for need in STEPS[step] if (need, probe) in mine and run.jobs[need, probe].state != 'done']
    return True, before[-1] if before else ''

def set_times(run: Run) -> None:
    """How far the running jobs are, how long every job takes, and when all is done."""
    active = run.stands in ('waiting', 'running')
    config = runner.with_again(run.config, run.place.get('again') if active else [])
    printed, now = runner.file(run.place['number'], 'log') if active else None, datetime.now().astimezone()
    usual, seen = {}, {}
    run.loses = 0
    for (step, probe), job in run.jobs.items():
        took = job.record.get('seconds') if job.state == 'done' else None
        usual[step, probe] = seconds = progress.takes(step, probe, config, run.before)
        seconds = seconds if took is None else took
        job.minutes = None if seconds is None else seconds / 60
        if job.state != 'running':
            continue
        if found := progress.progress(step, probe, config, printed):
            seen[step, probe] = found
            job.phases, job.at, job.share, job.note = found['phases'], found['at'], found['share'], found['note']
            job.part, job.shows = found['whole'], f'{found["whole"]:.0%}' if found['whole'] is not None else ''
        still = progress.still(job.record, found, seconds)
        job.left = None if still is None else still / 60
        if step in KEPT:
            run.loses = max(run.loses, (now - datetime.fromisoformat(job.record['started'])).total_seconds() / 60)

    jobs = in_run(run)
    left = progress.time_left(jobs, {job: run.jobs[job].state for job in jobs}, config, run.place if active else {}, usual, seen)
    run.minutes = None if left is None else left / 60

def glance(path: Path, line: list[dict]) -> Run:
    """A run for the list of sessions: only what its status files say, without comparing any recordings. If its folder is not on
    this computer any more, those on the server."""
    try:
        config = configs.check(path)
    except (OSError, ValueError):
        return Run(path, {}, path.stem)
    run = Run(path, config, config['run_name'], place=in_line(config['local_output'], line))
    there = config if config['local_output'].is_dir() or not server_answers(config) else on_server(config)
    for file in sorted(there['local_output'].glob('*/status/*.json')):
        name, step = file.parts[-3], file.stem.partition('_')[0]
        if file == status_file(step, name, there) and name not in (config.get('probe_filter') or []):
            record = read_record(file)
            run.jobs[step, name] = Job(record.get('state', ''), record=record)
            run.probes += [name] * (name not in run.probes)
    run.probes.sort(key=lambda name: name == ADC)
    run.stands = run.place.get('state', '')
    jobs = [(step, name) for name in run.probes for step in STEPS if has_step(name, step) and (step != 'copy' or config.get('remote_output'))]
    if run.stands == 'failed' and jobs and all(job in run.jobs and run.jobs[job].state == 'done' for job in jobs):
        # These can be files of an earlier run. So look whether the job that has failed was done since then, or is not in the run any
        # more. If the reason names no job, whether any was done. After a change of the config, the reason does not count either
        ended = datetime.fromisoformat(run.place['since'])
        named = re.match(rf'(\S+) ({"|".join(STEPS)}): ', run.place['why'])
        since = [datetime.fromisoformat(run.jobs[step, name].record['started']) >= ended for step, name in jobs
                 if not named or (probe_label(name), step) == named.groups()]
        if (all if named else any)(since) or path.stat().st_mtime > ended.timestamp():
            run.stands = 'done'
    for (step, name), job in run.jobs.items():
        if step in ('sync', 'align') and job.state == 'done' and old_sync(name, there):
            job.state = 'out of date'
        if step == 'sort' and job.state == 'done':
            job.shows = str(good(there, name))
    for job in jobs:
        run.jobs.setdefault(job, Job())     # has not begun
    return run

def good(config: dict, probe: str) -> int | str:
    """How many good units a probe has. Nothing if they cannot be read."""
    try:
        return _good(config, probe)
    except (OSError, ValueError, EOFError):
        return ''

def finish(job: Job, step: str, probe: str, run: Run) -> Job:
    """What a job has found, and whether that can be right."""
    try:
        if job.state not in ('done', 'out of date'):
            pass
        elif step == 'sync' and probe != ADC and job.why != OLD_SYNC:
            seen = sync_errors(run, probe, job)
            job.shows, job.note = seen['off'], seen['fault']
            job.wrong = bool(job.note)
        elif step == 'sort':
            found = units(run.config, probe)
            job.shows, job.of = str(sum(unit['good'] for unit in found)), f'of {len(found)}'
    except Exception as exc:        # one broken file must not hide everything else
        job.shows, job.note = 'unreadable', f'the results cannot be read ({type(exc).__name__}: {exc})'
        job.wrong = not isinstance(exc, Away)
    return job

def micro(value: float) -> str:
    """57 µs, 1.2 ms or 3.4 s. A sample is 33 µs long, so nobody needs less than one."""
    if value < 999.5:
        return f'{value:.0f} µs'
    size, unit = (value / 1e3, 'ms') if value < 1e6 else (value / 1e6, 's')
    return f'{size:.1f} {unit}' if size < 9.95 else f'{size:.0f} {unit}'

def short(count: float, units: tuple, step: int) -> str:
    """At most three digits."""
    for unit in units[:-1]:
        if count < 999.5:
            return f'{count:.3g} {unit}'.strip()
        count /= step
    return f'{count:.3g} {units[-1]}'

def size(count: float) -> str:
    """218 GB, 8.51 GB or 640 MB"""
    return short(count, ('B', 'KB', 'MB', 'GB', 'TB'), 1024)


# ── Results. Each is read once and kept until its files change ───

def kept(files):
    """Decorator for a function of a config and a probe. files: gives the files that it reads."""
    def around(fn):
        known = {}
        def wrapper(config, probe, *more):
            key = (str(config['local_output']), probe, bool(config.get('per_shank')), *more)
            now = stamp(*files(config, probe))
            if known.get(key, (None,))[0] != now:
                known[key] = now, fn(config, probe, *more)
            return known[key][1]
        return wrapper
    return around

def _sync_files(config, probe):
    return [where(name, config)['local_output'] / name / 'sync_map.npy' for name in (probe, ADC)]

def sort_files(config, probe):
    return [folder / name for folder in sort_results(probe, where(probe, config))
            for name in ('spike_times.npy', 'spike_clusters.npy', 'cluster_group.tsv', 'cluster_KSLabel.tsv')]

def sync_errors(run: Run, probe: str, job: Job | None = None) -> dict:
    """How the clock of a probe runs, and how far its pulses land from those of the ADC."""
    names, periods, same = by_session(run, probe, job)
    return {'names': names, 'periods': periods, **_errors(run.config, probe, tuple(map(tuple, periods)), same)}

@kept(_sync_files)
def _errors(config: dict, probe: str, periods: tuple, same: bool) -> dict:
    """same: whether the sync of the ADC is about the same recordings."""
    ours, adc = _sync_files(config, probe)
    sync_map, periods, silent = np.load(ours), np.array(periods), 0
    pieces = results.by_recording(sync_map, periods)
    last = np.searchsorted(sync_map[:, 1], periods[:, 2]) - 1
    ends = sync_map[last, 1]        # of the probe or the ADC in every recording
    alone = sync_map[last, 0] - sync_map[np.searchsorted(sync_map[:, 1], ends - 1e-4), 0]     # after the ADC, all at one time
    if same:
        both = zip(pieces, results.by_recording(np.load(adc), periods), ends)
        silent = max((min(theirs[-1, 1], end) - mine[-1, 1] for mine, theirs, end in both if len(mine) and len(theirs)), default=0)
    quiet = max((end - piece[-1, 1] for piece, end in zip(pieces, ends) if len(piece)), default=0)
    early = [(int(i), float(seconds)) for i, seconds in zip(periods[:, 0], periods[:, 2] - ends - alone) if abs(seconds) > SILENT]
    most = results.largest(results.misses(sync_map, periods))
    off = micro(most)
    fault = f'some pulses land {off} away from the ADC, so some must be missing' if most > LARGE else \
        f'the pulses of a recording stop {silent:.0f} s before those of the ADC' if silent > SILENT else \
        f'the pulses of a recording stop {quiet:.0f} s before it ends' if quiet > QUIET else ''
    return {'off': off, 'fault': fault, 'early': early}

@kept(sort_files)
def _good(config: dict, probe: str) -> int:
    return sum(map(results.good_units, sort_results(probe, config)))

@kept(sort_files)
def units(config: dict, probe: str) -> list[dict]:
    found = [folder for folder in sort_results(probe, where(probe, config)) if (folder / 'spike_clusters.npy').exists()]
    if not found:
        raise FileNotFoundError(f'no results of a sort of {probe}')
    return results.units(found)

@kept(lambda config, probe: [*sort_files(config, probe), *(folder / 'ops.npy' for folder in sort_results(probe, where(probe, config)))])
def _replay(config: dict, probe: str, lengths: tuple) -> dict:
    return results.replay(list(sort_results(probe, where(probe, config))), lengths)

# ── What the page shows of it ─────────────────────────────────

def used(run: Run) -> list[str]:
    """The probes that take part, without the ADC."""
    return [probe for probe in run.probes if probe != ADC and probe not in run.off]

def recorded(run: Run, step: str, probe: str, job: Job | None = None) -> list[tuple[str, int | None]]:
    """The names of the sessions that a result was made from, and their samples. A run without status files: those of the config,
    or nothing if the result was made from others, because nobody knows from which."""
    job = job or run.jobs.get((step, probe)) or Job()
    unknown = [] if job.state == 'out of date' else [(PureWindowsPath(session.path).name, None) for session in run.sessions]
    return job.record.get('recordings') or unknown

def place_of(run: Run, names: list[str]) -> list[int | None]:
    """For every recording of the run, where it is in a list of names. Two can have the same name, then their order counts."""
    here = [PureWindowsPath(session.path).name for session in run.sessions]
    numbered = lambda names: [(name, names[:i].count(name)) for i, name in enumerate(names)]
    places = {name: i for i, name in enumerate(numbered(names))}
    return [places.get(name) for name in numbered(here)]

def by_session(run: Run, probe: str, job: Job | None = None) -> tuple[list[str], np.ndarray, bool]:
    """The sessions that the sync of a probe was made from, all their recordings as in results.periods(), and whether the ADC was
    synced for the same ones."""
    names = [name for name, _ in recorded(run, 'sync', probe, job)]
    folder = where(ADC, run.config)['local_output'] / ADC
    record = (run.jobs.get(('sync', ADC)) or Job()).record or read_record(status_file('sync', ADC, where(ADC, run.config)))
    adc = record.get('recordings') or []
    if (folder / 'periods_timestamps.npy').exists() and (not adc or [name for name, _ in adc] == names):
        if adc:
            return names, results.periods(folder, [length for _, length in adc]), True
        times = np.load(folder / 'periods_timestamps.npy')
        counts = [1 if session.missing else len(results.raw_recordings([session.path])) for session in run.sessions] if names else []
        if sum(counts) != len(times):
            names, counts = [], [1] * len(times)
        return names, np.column_stack([np.repeat(np.arange(len(counts)), counts), times]), True
    paths = {place: session.path for session, place in zip(run.sessions, place_of(run, names)) if not session.missing}
    if not names or len({*range(len(names))} & paths.keys()) < len(names):
        raise Away("a recording is missing")
    return names, results.raw_periods([paths[place] for place in range(len(names))]), False

def has_result(run: Run, step: str, probe: str) -> bool:
    job = run.jobs.get((step, probe))
    return bool(job) and job.state in ('done', 'out of date') and job.why != OLD_SYNC

def probe_file(run: Run, name: str) -> dict | None:
    """How a probe is built: from its joined recording, or else from a raw one."""
    concat = where(name, run.config)['local_output'] / name / 'concat'
    if any(concat.glob('probe*.json')):
        return results.read_probe(concat)
    path = next((session.path for session in run.sessions if not session.missing and name in streams_in(session.path)), None)
    return None if path is None else get_layout(path, name).to_dict()

def probe(run: Run, name: str) -> dict:
    """The contacts of a probe and, once it is sorted, its units: [x from the left edge of the shank, height above the tip, shank,
    good, number, spikes, number of its folder]."""
    made = probe_file(run, name)
    if made is None:
        return {'contacts': [], 'units': None}
    seen = results.geometry(made)
    left, tip = seen.pop('left'), seen.pop('tip')
    found = units(run.config, name) if has_result(run, 'sort', name) else None
    folders = [folder.name for folder in sort_results(name, where(name, run.config))]
    return seen | {'units': found and [[round(unit['x'] - left[min(unit['shank'], len(left) - 1)], 1), round(unit['y'] - tip, 1), unit['shank'],
                                        unit['good'], unit['id'], unit['spikes'], folders.index(unit['folder'])] for unit in found]}

def replay(run: Run, name: str) -> dict:
    """See results.replay(), with the names of the recordings. Only for a sort that fits the recordings as they are now, because they are what you see it go through."""
    lengths = [length for _, length in recorded(run, 'sort', name)]
    if run.jobs['sort', name].state != 'done' or not lengths or None in lengths:
        raise ValueError("The sort does not say which recordings it was made from")
    found = _replay(run.config, name, tuple(lengths))
    tip = results.geometry(probe_file(run, name))['tip']
    return found | {'names': [name for name, _ in recorded(run, 'sort', name)], 'moves': [one and one | {'at': [height - tip for height in one['at']]} for one in found['moves']]}

def unit(run: Run, name: str, number: int, folder: int) -> dict:
    """See results.unit(). The contacts are in the same order as in probe()."""
    concat = where(name, run.config)['local_output'] / name / 'concat'
    return results.unit(list(sort_results(name, where(name, run.config)))[folder], number, concat if is_joined(concat) else None,
                        np.array(results.geometry(probe_file(run, name))['contacts']))

def clock(run: Run, name: str) -> list[dict]:
    """See results.spread(). One for each recording, with the name of its session."""
    names, periods, _ = by_session(run, name)
    short = {PureWindowsPath(session.path).name: session.name for session in run.sessions}
    found = results.spread(np.load(where(name, run.config)['local_output'] / name / 'sync_map.npy'), periods)
    return [one | {'name': short.get(names[int(i)], names[int(i)]) if names else str(n + 1)} for n, (one, i) in enumerate(zip(found, periods[:, 0]))]

def early_ends(run: Run, name: str) -> list[str]:
    """Where a probe or the ADC stopped before the other, which is no fault."""
    notes, short = [], {Path(session.path).name: session.name for session in run.sessions}
    if has_result(run, 'sync', name):
        seen = sync_errors(run, name)
        for i, seconds in seen['early']:
            place = seen['names'][i] if seen['names'] else 'one recording'
            first, then = (probe_label(name), 'the ADC') if seconds > 0 else ('The ADC', probe_label(name))
            notes.append(f'{first} stops {abs(seconds):.0f} s before {then} in {short.get(place, place)}.'
                         + (' All spikes after that get the same time.' if seconds < 0 else ''))
    return notes

def disk(run: Run, side: str) -> dict | None:
    """What is still to be written for every probe, and how much is free. side: local or remote"""
    folder = run.config.get(f'{side}_output')
    here, parts = run.config['local_output'], []
    if side == 'remote' and not server_answers(run.config):
        return {'why': f'{folder.parent} is not there yet, or it cannot be reached.'}
    try:
        for name in [name for name in used(run) + [ADC] * (ADC in run.probes) if name not in run.elsewhere]:
            if side == 'remote' and is_joined(here / name / 'concat'):
                need = sum(file.stat().st_size for file in files_in(here / name, left_out(name, run.config)))
            else:
                need = will_need(run, name, side == 'local' or name == ADC or run.config.get('copy_joined', True))
            there = sum(file.stat().st_size for file in files_in(folder / name)) if (folder / name).is_dir() else 0
            parts.append((name, max(need - there, 0)))
        return {'parts': parts, 'free': results.free(folder)} if sum(size for _, size in parts) else None
    except OSError:
        return {'why': f'{folder.parent} cannot be reached.'}

def will_need(run: Run, name: str, joined: bool) -> int:
    """Bytes of everything that a run writes for a probe. joined: with the joined file"""
    there, wanted = [session.path for session in run.sessions if not session.missing], run.config.get('target_fs')
    raw = eeg = 0
    for _, stream in results.raw_recordings(there, name):
        size = stream.samples * len(stream.channels) * 2
        raw += size
        eeg += size // max(int(stream.fs / wanted), 1) if wanted and name != ADC else 0
    sorted_already = name == ADC or run.jobs.get(('sort', name), Job()).state == 'done'
    return raw * joined + eeg + (0 if sorted_already else int(raw * SORTED))

