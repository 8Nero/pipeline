"""What a run looks like right now: read from its config, the recordings, the status files, the results and the logs.
Nothing here changes anything. The page asks in the background, because the recordings can be on a slow server."""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PureWindowsPath

import numpy as np

from .. import runner
from ..probe import get_layout, is_joined, streams_in
from ..sort import kilosort_fs
from ..status import KEPT, has_results, left_out, sort_results, standings, status_file
from ..utils import ADC, files_in, probe_label, read_record
from . import configs, plots, progress

LARGE = 1000        # µs. A pulse that lands farther away than this is not noise, some pulses must be missing


@dataclass
class Session:
    """One recording session of Open Ephys."""
    path: str
    name: str                       # a short one for the page
    missing: bool = False
    inputs: int = 0                 # of the ADC
    seconds: float | None = None    # how long, by the clock of the ADC
    start: float = 0                # where it begins when all are joined
    hours: str = ''                 # 10:02 to 10:19

@dataclass
class Job:
    """One step for one probe."""
    state: str = ''                 # as in status.py
    why: str = ''
    record: dict = field(default_factory=dict)      # its status file
    shows: str = ''                 # the result in a word or two
    wrong: bool = False             # it is done, but the result cannot be right
    minutes: float | None = None    # how long it took, or will take
    part: float | None = None       # how far it is, from 0 to 1, for the bar in the cell
    of: int = 1                     # into how many pieces this bar is cut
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
    problems: list = field(default_factory=list)    # (step, probe, what it is)
    minutes: float | None = None    # until all is done
    loses: float = 0                # minutes of work that a stop throws away

    @property
    def locked(self) -> bool:
        """Whether its settings cannot change now. The copy that the runner keeps never changes."""
        return self.stands in ('waiting', 'running') or self.path.parent == runner.file(0, 'yaml').parent

    def session(self, path: str) -> Session | None:
        """None if it was left out meanwhile."""
        return next((session for session in self.sessions if session.path == path), None)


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
    sessions, probes, start = [], [], 0.0
    for path, short in zip(paths, configs.short_names(paths)):
        session = Session(path, short, start=start)
        try:
            streams = streams_in(path)
            main = ADC if ADC in streams else next(iter(streams))
            session.seconds = float(plots.raw_periods([path], main)[-1, 2])
            session.inputs = len(streams[ADC][0].channels) if ADC in streams else 0
        except (OSError, ValueError, LookupError):
            session.missing = True
        else:
            probes += [name for name in streams if name not in probes]
            session.hours = hours(path, session.seconds)
            start += session.seconds or 0
        sessions.append(session)
    return sessions, sorted(probes, key=lambda name: name == ADC)

def hours(path: str, seconds: float) -> str:
    """10:02 to 10:19"""
    found = configs.DAY.search(PureWindowsPath(path).name)
    if not found or not found[4]:
        return ''
    begins = int(found[4]) * 60 + int(found[5]) + int(found[6]) / 60
    clock = lambda minutes: f'{int(minutes // 60 % 24):02}:{int(minutes % 60):02}'
    return f'{clock(begins)} to {clock(begins + seconds / 60)}'


def new_recordings(folders: list[str], known: set[str]) -> list[tuple[str, list[Session]]]:
    """The sessions in these folders, or one folder deeper, that are in no config yet. By day, the latest first."""
    found = {}
    for folder in map(Path, folders):
        paths = configs.sessions_in(folder)
        if not paths and folder.is_dir():
            paths = [path for deeper in sorted(folder.iterdir()) if deeper.is_dir() for path in configs.sessions_in(deeper)]
        for path in paths:
            if str(path) not in known:
                found.setdefault(configs.day_of(path) or path.name, []).append(str(path))
    latest = sorted(found, reverse=True)[:12]
    return [(day, read_sessions(sorted(found[day], key=lambda path: configs.time_of(path)))[0]) for day in latest]


# ── The board ─────────────────────────────────────────────────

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
    """Everything the board shows about the run of a config."""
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

    found = standings(config)
    run.probes += [name for _, name in found if name not in run.probes]
    run.probes = sorted(dict.fromkeys(run.probes), key=lambda name: name == ADC)
    for (step, probe), (state, why, record) in found.items():
        if probe not in run.off:
            run.jobs[step, probe] = finish(Job(state, why, record), step, probe, run)

    run.ahead = [other['name'] for other in line if active and other['number'] < place['number']
                 and other['state'] in ('waiting', 'running')]
    states = {job.state for job in run.jobs.values()}
    if place.get('state') in ('waiting', 'running', 'broken off'):
        run.stands = place['state']
    elif run.jobs:
        run.stands = 'done' if states == {'done'} else 'ready' if states == {''} else 'partly'
    run.problems = [(step, probe, f'{probe_label(probe)} {step}: {job.why.splitlines()[0] if job.state == "failed" else job.note}')
                    for (step, probe), job in run.jobs.items() if job.state == 'failed' or job.wrong]
    set_times(run)
    return run

SHORT = ['Drift', 'Detect', 'Cluster', 'Extract', 'Cluster', 'Save']        # the phases of a sort, for its cell

def set_times(run: Run) -> None:
    """How far the running jobs are, how long every job takes, and when all is done."""
    config, active = run.config, run.stands in ('waiting', 'running')
    printed, now = runner.file(run.place['number'], 'log') if active else None, datetime.now().astimezone()
    before, usual, seen = progress.earlier([config['local_output'].parent]), {}, {}
    run.loses = 0
    for (step, probe), job in run.jobs.items():
        took = job.record.get('seconds') if job.state == 'done' else None
        usual[step, probe] = seconds = progress.takes(step, probe, config, before)
        seconds = seconds if took is None else took
        job.minutes = None if seconds is None else seconds / 60
        if job.state != 'running':
            continue
        if found := progress.progress(step, probe, config, printed):
            seen[step, probe] = found
            job.phases, job.at, job.share, job.note = found['phases'], found['at'], found['share'], found['note']
            job.of = len(job.phases) if step == 'sort' else 1
            job.part = (job.at + (job.share or 0)) / job.of if step == 'sort' else found['whole']
            job.shows = SHORT[job.at] if step == 'sort' else f'{job.part:.0%}' if job.part is not None else ''
        still = progress.still(job.record, found, seconds)
        job.left = None if still is None else still / 60
        if step in KEPT:
            run.loses = max(run.loses, (now - datetime.fromisoformat(job.record['started'])).total_seconds() / 60)

    only, probes = (run.place['only'], run.place['probes']) if active else (None, None)
    jobs = [(step, probe) for step, probe in run.jobs if (not only or step in only)
            and (not probes or probe in probes or probe_label(probe) in probes)]
    left = progress.time_left(jobs, {job: run.jobs[job].state for job in jobs}, config, run.place if active else {}, usual, seen)
    run.minutes = None if left is None else left / 60

def glance(path: Path, line: list[dict]) -> Run:
    """A run for the list of sessions: only what its status files say, without comparing any recordings."""
    try:
        config = configs.check(path)
    except (OSError, ValueError):
        return Run(path, {}, path.stem)
    run = Run(path, config, config['run_name'], place=in_line(config['local_output'], line))
    for file in sorted(config['local_output'].glob('*/status/*.json')):
        name, step = file.parts[-3], file.stem.partition('_')[0]
        if file == status_file(step, name, config) and name not in (config.get('probe_filter') or []):
            run.jobs[step, name] = Job(read_record(file).get('state', ''))
            run.probes += [name] * (name not in run.probes)
    run.probes.sort(key=lambda name: name == ADC)
    run.stands = run.place.get('state', '')
    return run

def finish(job: Job, step: str, probe: str, run: Run) -> Job:
    """What the cell of a job says."""
    try:
        if job.state not in ('done', 'out of date'):
            pass
        elif step == 'sync' and probe != ADC:
            most = sync_errors(run.config, probe)['most']
            job.shows, job.wrong = micro(most), most > LARGE
            job.note = f'some pulses land {job.shows} away from the ADC, so some must be missing' if job.wrong else ''
        elif step == 'sort':
            job.shows = f'{sum(unit["good"] for unit in units(run.config, probe))} good'
    except Exception as exc:        # one broken file must not hide everything else
        job.shows, job.note = 'unreadable', f'the results cannot be read ({type(exc).__name__}: {exc})'
    return job

def micro(value: float) -> str:
    """57 µs, 1.2 ms or 3.4 s"""
    size, unit = (value, 'µs') if value < 1000 else (value / 1e3, 'ms') if value < 1e6 else (value / 1e6, 's')
    return f'{size:.3g} {unit}' if size < 100 else f'{size:.0f} {unit}'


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
    folder = config['local_output']
    return folder / probe / 'sync_map.npy', folder / ADC / 'periods_samples.npy', folder / ADC / 'periods_timestamps.npy'

def _sort_files(config, probe):
    return [folder / name for folder in sort_results(probe, config)
            for name in ('spike_times.npy', 'spike_clusters.npy', 'cluster_group.tsv', 'cluster_KSLabel.tsv')]

@kept(_sync_files)
def sync_errors(config: dict, probe: str) -> dict:
    """How the clock of a probe runs, and how far its pulses land from those of the ADC."""
    folder = config['local_output']
    sync_map = np.load(folder / probe / 'sync_map.npy')
    periods = np.load(folder / ADC / 'periods_timestamps.npy')
    periods = np.column_stack([np.arange(len(periods)), periods])
    misses = plots.misses(sync_map, periods)
    return {'pulses': len(sync_map), 'most': plots.largest(misses), 'misses': misses, 'drift': plots.drift(sync_map, periods),
            'periods': periods, 'map': sync_map}

@kept(_sort_files)
def units(config: dict, probe: str) -> list[dict]:
    return plots.units([folder for folder in sort_results(probe, config) if (folder / 'spike_clusters.npy').exists()])


# ── What the plots and panels show ────────────────────────────
# Each of these gets the run and what is asked for, and returns what the page draws. None: nothing to show yet.

ASK = {}

def asked(fn):
    ASK[fn.__name__] = fn
    return fn

def used(run: Run) -> list[str]:
    """The probes that take part, without the ADC."""
    return [probe for probe in run.probes if probe != ADC and probe not in run.off]

def recorded(run: Run, step: str, probe: str) -> list[tuple[str, int | None]]:
    """The names of the sessions that a result was made from, and their samples. A run without status files: those of the config."""
    job = run.jobs.get((step, probe))
    return (job and job.record.get('recordings')) or [(PureWindowsPath(session.path).name, None) for session in run.sessions]

def place_of(run: Run, names: list[str]) -> list[int | None]:
    """For every recording on the board, where it is in a list of names."""
    here = [PureWindowsPath(session.path).name for session in run.sessions]
    return [names.index(name) if name in names else None for name in here]

def by_session(run: Run) -> tuple[list[str], np.ndarray]:
    """The sessions that the sync was made from, and all their recordings as in plots.periods()."""
    names, lengths = zip(*recorded(run, 'sync', ADC))
    folder = run.config['local_output'] / ADC
    if None not in lengths:
        return list(names), plots.periods(folder, list(lengths))
    times = np.load(folder / 'periods_timestamps.npy')
    counts = [len(plots.raw_recordings([session.path])) for session in run.sessions]
    return list(names), np.column_stack([np.repeat(np.arange(len(counts)), counts), times])

@asked
def strips(run: Run, kind: str) -> dict:
    """The left half of the board: for every probe and recording a path or a picture. kind: sync, sort or align.
    Until a probe has this plot, its row keeps the clock drift."""
    synced = [probe for probe in used(run) if plots_ready(run, 'sync', probe)]
    if not synced:
        return {'top': None, 'rows': {}, 'own': []}
    names, periods = by_session(run)
    where = place_of(run, names)
    drift = {probe: sync_errors(run.config, probe)['drift'] for probe in synced}
    top = plots.round_up(max(plots.largest(pieces) for pieces in drift.values()))
    rows, own = {}, []
    for probe in synced:
        if kind == 'sort' and (cloud := plots_ready(run, 'sort', probe) and clouds(run, probe)):
            rows[probe] = cloud
        elif kind == 'align' and plots_ready(run, 'align', probe):
            worst = [np.minimum(plots.worst(piece), [np.inf, 100]) for piece in sync_errors(run.config, probe)['misses']]
            drawn = plots.by_session(plots.dots, worst, periods, (0, 100))
            rows[probe] = [i is not None and {'dots': drawn[i], 'low': 0, 'top': 100, 'unit': 'µs'} for i in where]
        else:
            drawn = plots.by_session(plots.line, [plots.thin(piece) for piece in drift[probe]], periods, (-top, top))
            rows[probe] = [i is not None and {'line': drawn[i], 'low': -top, 'top': top, 'unit': 'ms'} for i in where]
            own += [probe] * (kind != 'sync')
    return {'top': top, 'rows': rows, 'own': own}

def plots_ready(run: Run, step: str, probe: str) -> bool:
    job = run.jobs.get((step, probe))
    return bool(job) and job.state in ('done', 'out of date')

PICTURES = {}       # {name: PNG}, for the address /spikes/<name>.png

@kept(_sort_files)
def _cloud(config: dict, probe: str, samples: int) -> str:
    folders = [folder for folder in sort_results(probe, config) if (folder / 'spike_times.npy').exists()]
    picture = plots.cloud(folders, samples)
    name = f'{probe}-{abs(hash(picture)):x}'
    PICTURES[name] = picture
    return name

def clouds(run: Run, probe: str) -> list:
    """All spikes of a probe in one picture, and which part of it belongs to each recording."""
    names, lengths = zip(*recorded(run, 'sort', probe))
    if None in lengths:
        lengths = [session.seconds or 0 for session in run.sessions]
        folder = next(iter(sort_results(probe, run.config)))
        lengths = [int(seconds * kilosort_fs(folder)) for seconds in lengths]
    total, starts = sum(lengths), np.cumsum([0, *lengths])
    try:
        picture = _cloud(run.config, probe, total)
    except Exception:       # the cell says that they cannot be read
        return []
    shown = []
    for i in place_of(run, list(names)):
        wide = i is not None and lengths[i] / total
        shown.append(bool(wide) and {'picture': picture, 'part': plots.part(starts[i] / total, starts[i + 1] / total)})
    return shown

@asked
def probe(run: Run, name: str) -> dict:
    """The contacts of a probe and, once it is sorted, its units."""
    concat = run.config['local_output'] / name / 'concat'
    if (concat / 'probe.json').exists():
        made = plots.read_probe(concat)
    else:
        path = next((session.path for session in run.sessions if not session.missing and name in streams_in(session.path)), None)
        if path is None:
            return {'why': 'This probe is in none of the recordings.'}
        made = get_layout(path, name).to_dict()
    found = units(run.config, name) if plots_ready(run, 'sort', name) else None
    seen = {'count': len(made['contact_positions']), 'map': plots.probe_map(made, found or [])}
    if found is not None:
        seen |= {'units': len(found), 'good': sum(unit['good'] for unit in found)}
    return seen

@asked
def inputs(run: Run, path: str, at: float) -> dict | None:
    """All inputs of the ADC in the four seconds around a moment of a recording."""
    if not (session := run.session(path)):
        return None
    if session.missing:
        return {'why': 'This recording cannot be found.'}
    place, start = plots.raw_place([path], at)
    window = at - start - 2, at - start + 2
    seconds, volts = plots.raw_inputs(place, *window)
    return {'at': session.start + at, 'paths': plots.signals(seconds, volts, window)}

@asked
def moment(run: Run, path: str, at: float, zoom: float) -> dict | None:
    """The sync pulses of all probes around the ADC pulse that is nearest to a moment."""
    if not (session := run.session(path)):
        return None
    if session.missing:
        return {'why': 'This recording cannot be found.'}
    place, start = plots.raw_place([session.path], at)
    times = plots.raw_pulses(place, ADC)[0] + start
    if not len(times):
        return {'why': 'The ADC has no sync pulses in this recording.'}
    here = float(times[np.abs(times - at).argmin()])
    lanes = [(name, *lane(run, name, session, place, here, zoom)) for name in used(run)]
    lanes.append((ADC, plots.sync_line([session.path], ADC, here, zoom)[0], 'reference', False))
    before, after = times[times < here - zoom / 4], times[times > here + zoom / 4]
    return {'at': here, 'lanes': lanes, 'before': float(before[-1]) if len(before) else None,
            'after': float(after[0]) if len(after) else None}

def lane(run: Run, probe: str, session: Session, place: Path, at: float, zoom: float) -> tuple[str, str, bool]:
    """The pulses of a probe on the clock of the ADC, how far the one at this moment is off, and whether that is wrong."""
    if plots.stream(place, probe) is None:
        return '', 'not recorded', False
    if not len(plots.raw_pulses(place, probe)[0]):
        return '', 'no pulses', True
    paths = {PureWindowsPath(one.path).name: one.path for one in run.sessions}
    synced = [paths.get(name) for name, _ in recorded(run, 'sync', probe)]     # in the order of that time
    if not plots_ready(run, 'sync', probe) or None in synced or session.path not in synced:
        return plots.sync_line([session.path], probe, at, zoom)[0], 'not synced', False
    periods = plots.raw_periods(synced)
    start = periods[periods[:, 0] == synced.index(session.path)][0, 1]
    drawn, off = plots.sync_line(synced, probe, start + at, zoom, sync_errors(run.config, probe)['map'])
    return drawn, '' if off is None else f'{"−" if off < 0 else "+"}{micro(abs(off))}', off is not None and abs(off) > LARGE

@asked
def sync(run: Run) -> dict:
    """A row for every probe: its pulses and how far they are off."""
    rows = []
    for name in used(run):
        if plots_ready(run, 'sync', name):
            seen = sync_errors(run.config, name)
            rows.append((name, seen['pulses'], micro(seen['most']), seen['most'] > LARGE))
    return {'rows': rows}

@asked
def files(run: Run, name: str) -> list:
    """What a join wrote."""
    folder, found = run.config['local_output'] / name, []
    if is_joined(folder / 'concat'):
        found.append(('concat', sum(file.stat().st_size for file in files_in(folder / 'concat')), ''))
    if (eeg := folder / 'eeg.dat').exists() and name != ADC:
        rate = run.jobs['join', name].record.get('settings', {}).get('target_fs')
        found.append(('eeg.dat', eeg.stat().st_size, f'{rate:g} Hz' if rate else ''))
    return found

@asked
def sorted_units(run: Run, name: str) -> dict:
    """How many units a sort found, and how far the tissue moved."""
    found = units(run.config, name)
    seen = {'units': len(found), 'good': sum(unit['good'] for unit in found), 'drift': [], 'moved': 0, 'cuts': ''}
    lengths = [length for _, length in recorded(run, 'sort', name)]
    if None not in lengths:
        seen['cuts'] = ''.join(f'M{at * 1000:.1f} 0V100' for at in np.cumsum(lengths)[:-1] / sum(lengths))
    moved = [plots.tissue(folder) for folder in sort_results(name, run.config) if (folder / 'ops.npy').exists()]
    moved = [(seconds, depth - np.median(depth, axis=0)) for seconds, depth in filter(None, moved)]
    if moved:
        top = max(float(np.abs(depth).max()) for _, depth in moved)
        end = max(seconds[-1] for seconds, _ in moved)
        seen['moved'] = max(float(np.ptp(depth, axis=0).max()) for _, depth in moved)
        seen['drift'] = [plots.line(plots.thin(np.column_stack([seconds, part])), (0, end), (-top * 1.1 or -1, top * 1.1 or 1))
                         for seconds, depth in moved for part in depth.T]
    return seen

@asked
def errors(run: Run, name: str) -> dict:
    """How far the pulses of a probe land from the ADC, for the histogram."""
    seen = sync_errors(run.config, name)
    bars, limit = plots.histogram(seen['misses'])
    spikes = sum(plots.length_of(file) for file in sort_results(name, run.config).values() if file.exists())
    return {'bars': bars, 'limit': limit, 'off': micro(seen['most']), 'wrong': seen['most'] > LARGE, 'pulses': seen['pulses'],
            'spikes': spikes}

@asked
def disk(run: Run, where: str) -> dict | None:
    """What is still to be written for every probe, and how much is free. where: local or remote"""
    folder = run.config.get(f'{where}_output')
    here, parts = run.config['local_output'], []
    for name in used(run) + [ADC] * (ADC in run.probes):
        need = raw_size(run, name)
        if where == 'remote':
            joined = here / name / 'concat'
            need = sum(file.stat().st_size for file in files_in(here / name, left_out(name, run.config))) if is_joined(joined) else \
                need if name == ADC or run.config.get('copy_joined', True) else 0
        there = sum(file.stat().st_size for file in files_in(folder / name)) if (folder / name).is_dir() else 0
        parts.append((name, max(need - there, 0)))
    try:
        return {'parts': parts, 'free': plots.free(folder)} if sum(size for _, size in parts) else None
    except (OSError, StopIteration):
        return {'why': f'{folder.parent} cannot be reached.'}

def raw_size(run: Run, name: str) -> int:
    """Bytes of a probe in all recordings."""
    there = [session.path for session in run.sessions if not session.missing]
    return sum((stream.folder / 'continuous.dat').stat().st_size for _, stream in plots.raw_recordings(there, name))

@asked
def copied(run: Run, name: str) -> int:
    return sum(file.stat().st_size for file in files_in(run.config['remote_output'] / name))

@asked
def log(run: Run, step: str, name: str) -> list:
    return progress.job_log(step, name, run.config)
