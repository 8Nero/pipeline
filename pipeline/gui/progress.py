"""How far a running job is, its log, and when a run will be over. Only reads files, and says only what is in them.

    progress(step, name, config, printed)   the phases of a running job, in which one it is, and how much of it is done
    job_log(step, name, config)             the last lines of the log of a job
    run_log(config)                         the last lines of the log of the latest run
    earlier(outputs)                        how long the jobs of earlier runs took
    takes(step, name, config, before)       how long a job takes, going by those
    time_left(jobs, words, ...)             seconds until a run is over

printed is the file with everything that the program of a run has printed: runner.file(number, 'log'). The bars of
SpikeInterface and Kilosort are in there. Without it a join has no percentage, and a sort has a new one only every ten
minutes of recording.
"""
import math
import platform
import re
from datetime import datetime
from pathlib import Path

from ..run_script import LANES
from ..status import SETTINGS, is_replaced, left_out, names_and_lengths, read, sort_results, status_file, where
from ..utils import ADC, STEPS, files_in, probe_label, read_record

# The headings in kilosort4.log. They are the same in all versions from 4.0.8 to 4.1.7
KILOSORT = {
    'Computing drift correction.': 'Drift correction',
    'Extracting spikes using templates': 'Spikes from templates',
    'First clustering': 'First clustering',
    'Extracting spikes using cluster waveforms': 'Spikes from clusters',
    'Final clustering': 'Final clustering',
    'Merging clusters': 'Merge and save',
}
PHASES = {'join': ['Join', 'Decimate'], 'sort': [*KILOSORT.values()], 'copy': ['Copy']}
ENDS = [0, .28, .55, .66, .82, .97, 1]      # about how much of a sort is over after each phase, only to guess the time

LANE = {step: number for number, lane in enumerate(LANES) for step in lane}
LANE |= {'load': LANE['join'], 'eeg': LANE['join'], 'interp': LANE['align']}      # parts of a job with a name of their own in the log

ENTRY = re.compile(r'([\d-]+ [\d:]+) \| (\w+) *\| (.*?) *\| (.*?) *\| (.*)')      # in the log of a run
SAID = re.compile(r'([\d-]+ [\d:]+)(?:,\d+)? kilosort\S* +(\w+) +(.*)')           # in kilosort4.log
COLOUR = re.compile(r'\x1b\[[\d;]*m')
BAR = r' *\d+%\|[^|]*\| (\d+)/(\d+) \['
JOIN_BAR = re.compile(r'[\r\n]write_binary[^\r\n|]*:' + BAR)        # the name is a little different in each version
SORT_BAR = re.compile(r'[\r\n]' + BAR)                              # has no name
NOISE = re.compile(r'[-=*\s]*|(CPU|GPU|Mem) \w+: .*|(Allocated|Max alloc): .*|Resource usage .*')


# ── Reading logs ──────────────────────────────────────────────

def text_of(file: Path) -> str:
    """A log, or nothing if there is none. Without the last line if it is not finished yet."""
    try:
        return file.read_bytes().decode('utf-8', 'replace').replace('\r\n', '\n').rpartition('\n')[0]
    except OSError:
        return ''

def after(mark: str, file: Path | None) -> str:
    """What a program has printed since the last time that this mark was in it. Reads from the end, because such a file
    can have some MB. Nothing if the mark is not there."""
    text, size = '', 2**16
    try:
        with open(file, 'rb') as printed:
            start = length = printed.seek(0, 2)
            while mark not in text and start > 0:
                start = printed.seek(max(length - size, 0))
                text = COLOUR.sub('', printed.read().decode('utf-8', 'replace').replace('\r\n', '\n'))
                size *= 4
    except (OSError, TypeError):
        return ''
    return text.rpartition(mark)[2] if mark in text else ''

def size_and_time(file: Path) -> tuple[int, float]:
    """The size of a file, and when it was changed. Zeros if there is no such file, or not any more."""
    try:
        stat = file.stat()
        return stat.st_size, stat.st_mtime
    except OSError:
        return 0, 0

def entries(text: str, form: re.Pattern) -> list[list[str]]:
    """The entries of a log. A line that does not begin like one, for example in a traceback, belongs to the entry before."""
    found = []
    for line in text.split('\n'):
        if entry := form.fullmatch(line):
            found.append([*entry.groups()])
        elif found:
            found[-1][-1] += '\n' + line
    return found

def last_run(step: str, name: str, config: dict) -> list[list[str]]:
    """What the logs say about a job: the entries of the last run that really did it, and not only found it done.
    In each kind of job there is only one at a time, so everything from its start to the next one belongs to it."""
    found, label = [], probe_label(name)
    for file in sorted((config['local_output'] / 'logs').glob('*.log'), reverse=True):
        if not file.name.startswith(config['run_name'] + '_'):
            continue
        now, mine = {}, []
        for entry in entries(text_of(file), ENTRY):
            _, _, stage, probe, message = entry
            if re.fullmatch(r'Job \d+ of \d+', message):
                now[LANE.get(stage)] = stage, probe
            elif not stage and message.startswith('==='):       # from here on, only the list of what was not done
                now = {}
            if now.get(LANE.get(stage), (stage, probe)) == (step, label):
                mine.append(entry)
        if mine and mine[-1][-1] != 'Already done':
            return mine
        found = found or mine
    return found

def kilosort_logs(name: str, config: dict, since: str) -> list[str]:
    """Kilosort's own log, or one for each shank. Nothing for a log from before that time, it belongs to an earlier sort.
    Goes by what the log says, because Windows can write the time of a file late."""
    texts = [text_of(results_dir / 'kilosort4.log') for results_dir in sort_results(name, config)]
    return [text if text[:19] >= since[:19] else '' for text in texts]


# ── How far a job is ──────────────────────────────────────────

def progress(step: str, name: str, config: dict, printed: Path | None = None) -> dict | None:
    """How far a running job is. None for a sync and an align, because they only take seconds.
        phases, at      the names of its phases, and the number of the one it is in
        share           how much of this phase is done, from 0 to 1, or None if nobody knows
        note            for example "shank 2 of 4"
        whole           about how much of the job is done, from 0 to 1, or None"""
    if step == 'join':
        return join_progress(name, config, printed)
    if step == 'sort':
        return sort_progress(name, config, printed)
    if step == 'copy':
        share = copy_share(name, config)
        return {'phases': PHASES['copy'], 'at': 0, 'share': share, 'note': '', 'whole': share}
    return None

def join_progress(name: str, config: dict, printed: Path | None) -> dict:
    """From the bars that SpikeInterface prints. With progress_bar: False there are none."""
    phases = PHASES['join'] if name != ADC and config.get('target_fs') is not None else PHASES['join'][:1]
    parts = after(f'| join     | {probe_label(name):<8} | Job ', printed).split('(factor=')     # is printed before the EEG
    at, bars = min(len(parts), len(phases)) - 1, JOIN_BAR.findall(parts[-1])
    share = int(bars[-1][0]) / int(bars[-1][1]) if bars else None
    return {'phases': phases, 'at': at, 'share': share, 'note': '',
            'whole': None if share is None and not at else (at + (share or 0)) / len(phases)}

def kilosort_phase(text: str) -> tuple[int, float | None]:
    """The number of the phase that Kilosort is in, and how much of it is done, from kilosort4.log."""
    at, share, batches, headings = 0, None, None, [*KILOSORT]
    for _, _, message in entries(text, SAID):
        if message in headings:
            at, share = headings.index(message), None
        elif found := re.match(r'N batches: (\d+)', message):
            batches = int(found[1])
        elif batches and (found := re.match(r'Batch (\d+)', message)):
            share = int(found[1]) / batches
        elif found := re.match(r'Cluster center: \d+ \((\d+)/(\d+)\)', message):
            share = int(found[1]) / int(found[2])
        elif at < 5 and re.match(r'(drift computed|\d+ spikes extracted|\d+ clusters found,) in ', message):
            share = 1.
        elif message == 'Sorting finished.':
            share = 1.
    return at, share

def sort_progress(name: str, config: dict, printed: Path | None) -> dict:
    """From kilosort4.log. It says something only every ten minutes of recording, the bars that Kilosort prints are finer."""
    texts = kilosort_logs(name, config, read(status_file('sort', name, config)).get('started', ''))
    shank = max((number for number, text in enumerate(texts) if text), default=0)
    at, share = kilosort_phase(texts[shank]) if texts else (0, None)
    heading = [*KILOSORT][at]
    if texts and heading in texts[shank]:       # or the bars could be from the sort before this one
        for n, of in SORT_BAR.findall(after(heading, printed))[-1:]:
            share = max(share or 0, int(n) / int(of))
    whole = ENDS[at] + (ENDS[at + 1] - ENDS[at]) * (share or 0)
    return {'phases': PHASES['sort'], 'at': at, 'share': share, 'note': f'shank {shank + 1} of {len(texts)}' if len(texts) > 1 else '',
            'whole': (shank + whole) / max(len(texts), 1)}

def copy_share(name: str, config: dict) -> float | None:
    """How many of the bytes are on the server. The log says when a file is there, and the .tmp file how far a large one is."""
    folder = config['local_output'] / name
    files = files_in(folder, left_out(name, config))        # in the same order as in copy_to_remote
    sizes, times = zip(*map(size_and_time, files)) if files else ((), ())
    over = [int(found[1]) for *_, message in last_run('copy', name, config) if (found := re.match(r'\[(\d+)/\d+\] ', message))]
    over = min(over[-1], len(files)) if over else 0
    done, total = sum(sizes[:over]), sum(sizes)
    for i in range(over, len(files)):
        if sizes[i] < total / 100:
            continue
        there = config['remote_output'] / name / files[i].relative_to(folder)
        if part := size_and_time(there.with_suffix(there.suffix + '.tmp'))[0]:
            if part >= sizes[i]:
                return None     # Windows gives a file its full size before it copies, so nobody can say
            done = sum(sizes[:i]) + part
            break
        # Copied just now, or left out because it was there already. The log does not say so
        size, time = size_and_time(there)
        if config['copy_mode'] == 'all' or size != sizes[i] or time < times[i]:
            break
        done = sum(sizes[:i + 1])
    return done / total if total else None


# ── The log of one job ────────────────────────────────────────

def plain_error(message: str) -> str:
    """Of a traceback only the error."""
    first, *rest = message.split('\n')
    return '\n'.join([first.strip(), *[line for line in rest if re.match(r'(?!Traceback|During handling|The above)\S', line)]])

def job_log(step: str, name: str, config: dict, last: int = 300) -> list[tuple[str, str, bool]]:
    """The last lines of the log of a job: the time, the text, and whether it is an error. For a sort with those of Kilosort."""
    lines, run = [], last_run(step, name, config)

    def add(time, level, message):
        text = plain_error(message) if level in ('ERROR', 'CRITICAL') else message.split('\n')[0].strip()
        if not lines or lines[-1][1].lower() != text.lower():       # the list at the end of a run says it again
            lines.append((time.split()[1][:5], text, level in ('ERROR', 'CRITICAL')))

    def add_kilosort():
        for text in kilosort_logs(name, config, run[0][0] if run else ''):
            for time, level, message in entries(text.partition('Memory usage by step')[0], SAID):
                if not NOISE.fullmatch(message) and (level != 'DEBUG' or re.match(r'Batch |Cluster center: ', message)):
                    add(time, level, message)

    if step == 'sort' and not run:
        add_kilosort()
    for time, level, _, _, message in run:
        if not NOISE.fullmatch(message) and (level != 'DEBUG' or message.startswith('[')):      # each file of a copy
            add(time, level, message)
        if message.startswith('Running Kilosort'):
            add_kilosort()
    return lines[-last:]


def run_log(config: dict, last: int = 200) -> list[tuple[str, str, str, str, bool]]:
    """The last lines of the log of the latest run: the time, the probe, the step, the text, and whether it is an error."""
    files = [file for file in (config['local_output'] / 'logs').glob('*.log') if file.name.startswith(config['run_name'] + '_')]
    lines = []
    for time, level, step, probe, message in entries(text_of(max(files)), ENTRY) if files else []:
        if level != 'DEBUG' and not NOISE.fullmatch(message):
            lines.append((time.split()[1], probe, step, plain_error(message) if level in ('ERROR', 'CRITICAL') else message.strip().split('\n')[0],
                          level in ('ERROR', 'CRITICAL')))
    return lines[-last:]


# ── When it will be done ──────────────────────────────────────

def earlier(outputs: list[Path | str]) -> list[dict]:
    """How long jobs took, from the status files in the folders of runs, here or on the server: {local_output}/{run_name}."""
    found = {}
    for folder in {folder for output in outputs for folder in Path(output).glob('*/status')}:
        records = {file.stem: read_record(file) for file in folder.glob('*.json')}
        length = max((sum(n for _, n in record['recordings']) for record in records.values() if record.get('recordings')), default=0)
        for stem, record in records.items():        # a copy does not say how long the recordings are, but the join next to it does
            if record.get('state') == 'done' and 'seconds' in record and length:
                name, step = folder.parent.name, stem.partition('_')[0]
                found[step, name, record['started']] = {**record, 'step': step, 'adc': name == ADC, 'length': length}
    return [*found.values()]

def takes(step: str, name: str, config: dict, before: list[dict]) -> float | None:
    """About how many seconds a job takes, going by earlier ones with recordings of about this length. None if there are none.
    A job that only had to do the rest was quick, so this is not the middle one of five but the second slowest."""
    try:
        length = sum(n for _, n in names_and_lengths(name, config))     # remembered, so this does not ask a server every second
    except (OSError, ValueError):
        return None
    settings = {key: config.get(key) for key in SETTINGS.get(step, []) if name != ADC}
    alike = [job for job in before if job['step'] == step and job['adc'] == (name == ADC)]
    alike = [job for job in alike if job.get('computer') == platform.node()] or alike
    alike = [job for job in alike if job.get('settings') == settings] or alike
    near = sorted(alike, key=lambda job: abs(math.log(job['length'] / max(length, 1))))[:5]
    speeds = sorted(job['seconds'] / job['length'] for job in near)
    return length * speeds[round(.75 * (len(speeds) - 1))] if speeds else None

def run_left(jobs: list[tuple[str, str]], left: dict, running: list[tuple[str, str]] = ()) -> float:
    """Seconds until the last job is over, with a join, a sort and a copy side by side as in run_script.run.
    left: seconds that each job still needs, 0 if it is done."""
    ended, busy, now = {job for job in jobs if not left[job]}, {}, 0.
    waiting = [job for job in jobs if job not in ended]
    while waiting or busy:
        for lane in LANES:
            for job in [*running, *waiting]:
                if lane not in busy and job in waiting and job[0] in lane and (
                        job in running or all((need, job[1]) in ended for need in STEPS[job[0]] if (need, job[1]) in jobs)):
                    waiting.remove(job)
                    busy[lane] = now + left[job], job
        lane = min(busy, key=lambda lane: busy[lane][0])
        now, job = busy.pop(lane)
        ended.add(job)
    return now

def time_left(jobs: list[tuple[str, str]], words: dict, config: dict, run: dict, usual: dict, seen: dict) -> float | None:
    """Seconds until a run is over. None as long as there was no job like one of those that are still to come.
        jobs        all of the run
        words       how each job stands, from status.state: {('sort', 'ProbeA'): 'running', ...}
        run         the run, from runner.line. Empty if it is not in the line yet
        usual       how long each job takes, from takes()
        seen        how far each running job is, from progress()"""
    left, running, over = {}, [], set()
    for step, name in jobs:
        job, word, record = (step, name), words[step, name], read(status_file(step, name, where(name, config)))
        since = run.get('added' if word == 'done' else 'since')
        this_time = bool(since) and 'started' in record and datetime.fromisoformat(record['started']) >= datetime.fromisoformat(since)
        if any((need, name) in over for need in STEPS[step]) or word == 'failed' and this_time and run['state'] == 'running':
            over.add(job)       # it has failed, or something that it needs has
        if step == 'copy':      # leaves out what is on the server already, but a new join is not
            again = config['copy_mode'] == 'all' or left.get(('join', name))
        else:
            again = is_replaced(step, name, config) or step in ('sync', 'align')
        if job in over or word == 'done' and (this_time or not again):
            left[job] = 0
            continue
        left[job] = usual.get(job)
        if word == 'running':
            running.append(job)
            left[job] = still(record, seen.get(job), left[job])
        if left[job] is None and step in ('sync', 'align'):
            left[job] = 0       # only seconds
    return None if None in left.values() else run_left(jobs, left, running)

def still(record: dict, now: dict | None, seconds: float | None) -> float | None:
    """How many seconds a running job still needs. seconds: how long it takes going by earlier ones. The further it is, the
    more its own speed counts."""
    gone = (datetime.now().astimezone() - datetime.fromisoformat(record['started'])).total_seconds()
    whole = now and now['whole']
    if not whole:
        return None if seconds is None else max(seconds - gone, 0)
    if seconds is None:
        return gone * (1 - whole) / whole if whole > .05 else None
    return (1 - whole) * (gone + (1 - whole) * seconds)
