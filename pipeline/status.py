"""A small file for every job: {local_output}/{run_name}/{probe}/status/{step}.json

It says how the job goes or went, and which recordings and settings it used. A running job touches its file every few
seconds, so one that has gone silent was broken off.

Wherever the results themselves can show that they are complete and up to date, they decide and not this file. So runs
from before there were status files are understood too. They count as done, with unknown settings.
"""
import filecmp
import os
import platform
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from pathlib import Path

import numpy as np
from loguru import logger

from .decimation import is_decimated
from .probe import (can_read, get_layout, is_joined, list_probes, probe_to_kilosort, same_data, streams_of, to_adc_time,
                    why_unreadable)
from .sort import is_sorted, kilosort_fs, sorted_samples
from .utils import (ADC, STEPS, columns, files_in, format_duration, has_step, patiently, probe_label, read_record, timestamp,
                    unmounted, versions, write_record)

BEAT = 5                    # seconds between two signs of life of a running job
SILENT = 60                 # seconds without one until it counts as stopped
ONLY_THERE = "is only on the server, and the copy would replace it"
OLD_SYNC = "made with an older version, which can be seconds off"
KEPT = ('join', 'sort')     # take long, so they are not done again as long as nothing has changed
SETTINGS = {'join': ['target_fs'], 'sort': ['per_shank'], 'align': ['per_shank'], 'copy': ['copy_joined']}


def operation(fn):
    """Decorator for a function that does one operation on one probe. It stops before results of different recordings
    get mixed up, keeps the status file, and logs under the names of the operation and the probe."""
    step = fn.__name__

    @wraps(fn)
    def wrapper(name: str, config: dict) -> None:
        with logger.contextualize(stage=step, probe=probe_label(name)):
            check_not_running(step, name, config)
            check_sorts(step, name, config)
            check_inputs(step, name, config)
            if step in KEPT and is_replaced(step, name, config):
                discard(step, name, config)
            elif step in KEPT and state(step, name, config)[0] == 'done':
                logger.info("Already done")
                return
            t0 = time.perf_counter()
            with recorded(step, name, config):
                fn(name, config)
            logger.success(f"Done in {format_duration(time.perf_counter() - t0)}")
    return wrapper

def is_replaced(step: str, name: str, config: dict) -> bool:
    """Whether a job makes its results again. overwrite is True, False, or a list of such jobs, as [step, probe]."""
    again = config['overwrite']
    if not ([step, name] in again if isinstance(again, list) else again):
        return False
    begun = read(status_file(step, name, config)).get('started')        # its old results were discarded then
    return not (config.get('since') and begun and datetime.fromisoformat(begun) >= datetime.fromisoformat(config['since']))

def check_not_running(step: str, name: str, config: dict) -> None:
    """Stop if another process does the same job right now."""
    places = [config]
    if step == 'copy' and has_step(name, 'sort') and server_answers(config):
        places.append(on_server(config))        # another workstation can be at it
    file = next((file for place in places if read(file := status_file(step, name, place)).get('state') == 'running'), None)
    if file is None:
        return
    logger.warning(f"Seems to be running already. Watching for {2 * BEAT} s whether it still is")
    before = file.stat().st_mtime_ns
    time.sleep(2 * BEAT)
    record = read(file)
    if record.get('state') == 'running' and file.stat().st_mtime_ns != before:
        raise RuntimeError(f"Already running, {started(record)}")

def old_sorts(step: str, name: str, config: dict) -> dict[str, str]:
    """The probes with a sort of other recordings that a job would replace, here or on the server, or whose joined file and sync
    map it would replace. Each with what is different. Also a sort that is only on the server. It can hold hours of work in phy."""
    if step not in ('sync', 'join', 'sort'):
        return {}
    if step == 'sort':
        if is_only_there(name, config):
            return {name: ONLY_THERE}
        sorts = [(name, config)]
    elif other_recordings('join', name, where(name, config)):
        places = [config, on_server(config)] if server_answers(config) else [config]
        probes = [name] if name != ADC else sorted({d.parent.name for place in places for d in place['local_output'].glob('*/kilosort')})
        sorts = [(probe, {**where(probe, config), 'per_shank': per_shank}) for probe in probes for per_shank in (False, True)]
    else:
        return {}
    return {probe: why for probe, kind in sorts if has_sort(probe, kind) and (why := other_recordings('sort', probe, kind))}

def has_sort(name: str, config: dict) -> bool:
    """Whether there is a complete sort, at least of one shank."""
    return any(is_sorted(d) for d in sort_results(name, config))

def sorts_there(name: str, config: dict) -> dict[Path, Path]:
    """The finished sorts of a probe on the server, one for the probe or for each shank. Each with its folder on this computer."""
    there = on_server(config)
    return {d: config['local_output'] / d.relative_to(there['local_output']) for d in sort_results(name, there) if is_sorted(d)}

def is_only_there(name: str, config: dict) -> bool:
    """Whether the server has a sort, or that of a shank, that this computer does not have. If a sort was broken off here,
    those that it was allowed to replace do not count."""
    only = server_answers(config) and any(not is_sorted(here) for here in sorts_there(name, config).values())
    if only and state('sort', name, config)[0] in ('running', 'stopped', 'failed'):
        return bool(other_sort(name, config))
    return only

def may_replace(name: str, config: dict) -> list[str | None]:
    """The sorts that a new one replaces, here and on the server, by the time when they began. None is a sort from before there
    were status files. One of another workstation only counts if you have said yes."""
    file = status_file('sort', name, config)
    before = read(file) or read(file.with_suffix('.old'))
    found = [before.get('started')] if before or any((d / 'params.old').exists() for d in sort_results(name, config)) else []
    if server_answers(config) and sorts_there(name, config) and (is_replaced('sort', name, config) or not other_sort(name, config)):
        found.append(read(status_file('sort', name, on_server(config))).get('started'))
    return list(dict.fromkeys(found + before.get('replaces', [])))

def other_sort(name: str, config: dict) -> str:
    """Says so if the sort on the server is one that the sort here must not replace: another computer has made it meanwhile,
    or the server was away when the sort here began."""
    found = sorts_there(name, config)
    mine, theirs = (read(status_file('sort', name, place)) for place in (config, on_server(config)))
    if not found or theirs.get('started') in [mine.get('started'), *mine.get('replaces', [])] \
            or any(is_copy(here / 'spike_times.npy', there / 'spike_times.npy') for there, here in found.items()):
        return ''
    return f"another sort of {probe_label(name)}" + (f", {started(theirs)}" if theirs else "")

def is_copy(file: Path, copied: Path) -> bool:
    """Whether a file was copied, going by its size and its time, which a copy keeps. Two sorts can have the very same spikes."""
    try:
        here, there = file.stat(), copied.stat()
    except OSError:
        return False
    return here.st_size == there.st_size and abs(here.st_mtime - there.st_mtime) <= 2

def same_sort(results_dir: Path, folder: Path, name: str, config: dict) -> bool:
    """Whether a folder on the server holds the sort that is here. Also if the copy was broken off, or if your work in phy is
    only there. Not every server keeps the times of the files."""
    mine, theirs = (read(status_file('sort', name, place)).get('started') for place in (config, on_server(config)))
    here, there = results_dir / 'spike_times.npy', folder / 'spike_times.npy'
    if mine and mine == theirs or is_copy(here, there):
        return True
    if not mine and not theirs and there.exists():
        return filecmp.cmp(here, there, shallow=False)
    return all(is_copy(results_dir / file.name, file) for file in folder.iterdir() if file.is_file() and file.suffix != '.tmp')

def check_copy(name: str, config: dict) -> None:
    """Stop before a sort of this computer takes the place of one that another workstation has copied to the server."""
    if not has_step(name, 'sort') or not server_answers(config) or is_replaced('sort', name, config):
        return
    there, mine = on_server(config), read(status_file('sort', name, config))
    kinds = [{**config, 'per_shank': per_shank} for per_shank in (False, True)]        # both go along
    why = next(filter(None, (other_sort(name, kind) for kind in kinds if has_sort(name, kind) or status_file('sort', name, kind).exists())), '')
    if not has_sort(name, config) and has_sort(name, there) \
            and read(status_file('sort', name, there)).get('started') not in mine.get('replaces', []):
        if other := other_recordings('sort', name, there):      # its joined file and sync map would be replaced
            why = f"a sort of {probe_label(name)} that was {other}"
    if why:
        raise ValueError(f"The server has {why}. To replace it, run pipe with --only copy and overwrite: True. "
                         "It is then kept in the folder old_sorts there")

def check_sorts(step: str, name: str, config: dict) -> None:
    """Stop before a sort of other recordings is replaced without a word from you."""
    if step == 'copy':
        check_copy(name, config)
    for probe, why in old_sorts(step, name, config).items():
        if not is_replaced('sort', probe, config):
            raise ValueError(f"The sort of {probe_label(probe)} {why if why == ONLY_THERE else f'does not fit the config: it was {why}'}. "
                             "To keep it, change run_name. To replace it, set overwrite: True for one run")

def check_inputs(step: str, name: str, config: dict) -> None:
    """Stop if a job would use results of other recordings than those in the config, or would copy without the server."""
    if step == 'copy' and config.get('remote_output') is not None and (place := unmounted(config['remote_output'].parent)):
        raise FileNotFoundError(f"The server is not connected: {place} is empty. If this is the server, "
                                f"create {config['remote_output'].parent} first")
    for need in STEPS[step] if step != 'copy' else []:
        if why := other_recordings(need, name, config):
            raise ValueError(f"The {need} does not fit the config: it was {why}. Run {need} again first")
    if step == 'align' and (why := old_sync(name, config)):
        raise ValueError(f"The sync was {why}. Run sync again first")
    if step == 'sort' and not has_results('join', name, config):
        raise FileNotFoundError(f"No joined recording in {config['local_output'] / name / 'concat'}")

def discard(step: str, name: str, config: dict) -> None:
    """From here on, the old results count as unfinished, because the new status file is not about them.
    An old sort is still there if the new one fails early: params.old only needs its old name again."""
    if step == 'join':
        marks = [config['local_output'] / name / 'concat' / 'binary.json']
    else:
        marks = [results_dir / 'params.py' for results_dir in sort_results(name, config)]
        if any(mark.exists() for mark in marks):
            marks.append(status_file(step, name, config))       # says which recordings the old sort is from
    for mark in marks:
        if mark.exists():
            patiently(lambda: mark.replace(mark.with_suffix('.old')))


# ── The files ─────────────────────────────────────────────────

def status_file(step: str, name: str, config: dict) -> Path:
    """Sorting the whole probe and sorting each shank have separate results, so they have separate files too."""
    kind = '_per_shank' if step in ('sort', 'align') and config.get('per_shank') else ''
    return config['local_output'] / name / 'status' / f'{step}{kind}.json'

def read(file: Path) -> dict:
    """What a status file says, or nothing if there is none. A running job that has gone silent counts as stopped."""
    record = read_record(file)
    try:
        if record['state'] == 'running' and time.time() - file.stat().st_mtime > SILENT:
            record['state'] = 'stopped'
        return record
    except (OSError, LookupError):
        return {}

@contextmanager
def recorded(step: str, name: str, config: dict):
    """Keep the status file of a job while it runs, and write down how it ended."""
    places = [config]
    if step == 'copy':      # the file on the server is written directly, a copied one would say "running" for ever
        possible = config.get('remote_output') is not None and (config['local_output'] / name).is_dir()
        places = [config, on_server(config)] if possible else []
    files = [status_file(step, name, place) for place in places]

    record = {'state': 'running', 'started': timestamp(), 'computer': platform.node(), 'pid': os.getpid()}
    if step != 'copy':
        record['recordings'] = names_and_lengths(name, config)
    if step == 'sort':
        record['replaces'] = may_replace(name, config)
    record['settings'] = {key: config.get(key) for key in SETTINGS.get(step, []) if name != ADC}
    record['versions'] = versions()
    t0, ended = time.perf_counter(), threading.Event()

    def write_all():
        for file in files:
            write_record(file, record)

    def beat():
        while not ended.wait(BEAT):
            for file in files:
                try:
                    os.utime(file)
                except OSError:
                    pass

    write_all()
    threading.Thread(target=beat, daemon=True).start()
    try:
        yield
        record['state'] = 'done'
    except Exception as exc:
        record |= {'state': 'failed', 'error': f"{type(exc).__name__}: {exc}"}
        raise
    except BaseException:       # Ctrl+C
        record['state'] = 'stopped'
        raise
    finally:
        ended.set()
        record['seconds'] = round(time.perf_counter() - t0, 1)
        write_all()

def on_server(config: dict) -> dict:
    """The config with the copy on the server in place of the local folder."""
    return {**config, 'local_output': config['remote_output']}

def server_answers(config: dict) -> bool:
    """Whether the folder for the copies can be reached. Path.exists() does not say no in Windows if a server is away, it raises."""
    return config.get('remote_output') is not None and os.path.isdir(config['remote_output'].parent)

def where(name: str, config: dict) -> dict:
    """The config for the place where the results of a probe are: this computer, or the server if they are only there."""
    return config if (config['local_output'] / name).is_dir() or not server_answers(config) else on_server(config)

def is_elsewhere(name: str, config: dict) -> bool:
    """Whether a probe is sorted, but only on the server: by another workstation, or it was deleted here after the copy."""
    steps = ['sort'] if has_step(name, 'sort') else ['sync', 'join']
    return where(name, config) is not config and all(word == 'done' or why == OLD_SYNC for word, why in
                                                     (state(step, name, on_server(config)) for step in steps))

def not_done_there(name: str, config: dict) -> list[str]:
    """The steps of such a probe that are not done on the server. With copy_joined: False, the joined file is not there."""
    return [step for step in STEPS if has_step(name, step) and state(step, name, on_server(config))[0] not in ('done', 'removed')]

def started(record: dict) -> str:
    return f"started on {record['computer']}, {record['started'][:16]}"


# ── Where the results are ─────────────────────────────────────

def sort_results(name: str, config: dict) -> dict[Path, Path]:
    """The folders with the results of a sort, each with the file for its ADC times. One for the probe, or for each shank."""
    folder = config['local_output'] / name
    if not config.get('per_shank'):
        return {folder / 'kilosort': folder / 'adc_spike_times.npy'}
    found = list(streams_of(name, config)) if can_read(config) else []
    if found:
        shanks = {int(k) for k in probe_to_kilosort(get_layout(found[0], name))['kcoords']}
    else:
        shanks = {int(d.name.removeprefix('shank_')) for d in (folder / 'kilosort').glob('shank_*')}
    return {folder / 'kilosort' / f'shank_{k}': folder / f'adc_spike_times_{k}.npy' for k in sorted(shanks)}

def left_out(name: str, config: dict) -> list[str]:
    """What is not copied. The joined ADC is small and holds the analog inputs, so it always goes along."""
    keep_joined = name != ADC and not config.get('copy_joined', True)
    return ['status/copy.json'] + (['concat'] if keep_joined else [])

def has_results(step: str, name: str, config: dict) -> bool:
    folder = config['local_output'] / name
    if step == 'sync':
        return (folder / 'sync_map.npy').exists()
    if step == 'join':
        return is_joined(folder / 'concat')
    if step == 'sort':
        results_dirs = sort_results(name, config)
        return bool(results_dirs) and all(is_sorted(d) for d in results_dirs)
    if step == 'align':
        return any(file.exists() for file in sort_results(name, config).values())
    return config.get('remote_output') is not None and os.path.isdir(config['remote_output'] / name)


# ── Whether the results are up to date ────────────────────────

def names_and_lengths(name: str, config: dict) -> list:
    return [[Path(path).name, sum(stream.samples for stream in found)] for path, found in streams_of(name, config).items()]

def other_recordings(step: str, name: str, config: dict) -> str:
    """Says so if a result was made from other recordings than those in the config."""
    before = read(status_file(step, name, config)).get('recordings')
    try:
        now = names_and_lengths(name, config)
    except (OSError, ValueError):
        return ''
    if not can_read(config):        # they went away while a run goes on, which still knows them
        return '' if before in (None, now) else "made from other recordings"
    if before and not now and [session for session, _ in before] == [Path(path).name for path in config['session_paths']]:
        return ''       # someone has deleted this probe from all sessions since then
    if before == now and step != 'join':
        return ''
    if before is None and step == 'sort':       # without a status file, at least the length can be compared
        lengths = {sorted_samples(d) for d in sort_results(name, config)} - {None}
        if lengths - {sum(length for _, length in now)}:
            return "made from other recordings"

    # The joined file shows best what it was made from, also if a session was renamed or if there is no status file
    concat_dir = config['local_output'] / name / 'concat'
    if is_joined(concat_dir) and before in (None, read(status_file('join', name, config)).get('recordings')):
        if same_data(concat_dir, name, config):
            return ''
    elif before in (None, now):
        return ''

    if before in (None, now):
        return "made from other recordings"
    names, still = [session for session, _ in before], [session for session, _ in now]
    if names == [Path(path).name for path in config['session_paths']] != still:
        return f"made when {probe_label(name)} was still in {', '.join(session for session in names if session not in still)}"
    if names != still:
        return f"made from {', '.join(names)}"
    return f"made when {', '.join(session for session, length in before if [session, length] not in now)} had another length"

def other_eeg(name: str, config: dict) -> str:
    """Says so if the EEG does not have the rate that the config wants."""
    if name == ADC or config.get('target_fs') is None:
        return ''
    eeg_file = config['local_output'] / name / 'eeg.dat'
    if not eeg_file.exists():
        return "there is no eeg.dat yet"
    streams = [stream for found in streams_of(name, config).values() for stream in found] if can_read(config) else []
    if streams and not is_decimated(eeg_file, sum(stream.samples for stream in streams), len(streams[0].channels), streams[0].fs,
                                    config['target_fs']):
        return f"eeg.dat does not have the rate {config['target_fs']}"
    return ''

def old_sync(name: str, config: dict) -> str:
    """Says so if a sync map is from before the samples were counted. It begins with the first pulse and not with the first sample,
    or with a jump of the timestamps."""
    file = config['local_output'] / name / 'sync_map.npy'
    try:
        first, second = np.load(file, mmap_mode='r')[:2]
        probe, adc = second - first
        return OLD_SYNC if first[0] != 0 or name != ADC and abs(adc - probe) > probe / 10 else ''
    except (OSError, ValueError, EOFError, LookupError):        # damaged. Whoever needs it will say so
        return ''

def other_spikes(name: str, config: dict) -> str:
    """Says so if the ADC times do not belong to the spikes and the sync map that are there now."""
    if why := old_sync(name, config):
        return why
    sync_map_file = config['local_output'] / name / 'sync_map.npy'
    for results_dir, adc_file in sort_results(name, config).items():
        if is_sorted(results_dir) and sync_map_file.exists() and not _fits(adc_file, results_dir, sync_map_file):
            return "the sort or the sync has changed since then"
    return ''

def _fits(adc_file: Path, results_dir: Path, sync_map_file: Path) -> bool:
    """Compares 1000 spikes from all over the recording."""
    if not adc_file.exists():
        return False
    try:
        adc_times = np.load(adc_file, mmap_mode='r')
        spike_samples = np.load(results_dir / 'spike_times.npy', mmap_mode='r').squeeze()
        sync_map, fs = np.load(sync_map_file), kilosort_fs(results_dir)
    except (OSError, ValueError, EOFError, TypeError):      # damaged, for example by a power cut
        return False
    if adc_times.shape != spike_samples.shape:
        return False
    some = np.linspace(0, max(spike_samples.size - 50, 0), 20, dtype=int)[:, None] + np.arange(min(spike_samples.size, 50))
    expected = to_adc_time(spike_samples[some] / fs, sync_map)
    return np.allclose(adc_times[some], expected, rtol=0, atol=1e-6)

def phy_caches(folder: Path) -> list[str]:
    """Where phy keeps thousands of small files, in the folder of a probe. It writes there even if one only looks."""
    return [f'{d.relative_to(folder)}/.phy' for d in (folder / 'kilosort', *folder.glob('kilosort/shank_*'))]

def not_copied(name: str, config: dict) -> str:
    """Says so if a file is not on the server, or was changed after the copy, for example in phy."""
    folder, copied = config['local_output'] / name, config['remote_output'] / name
    for file in files_in(folder, left_out(name, config) + phy_caches(folder)):
        path = file.relative_to(folder)
        if path.suffix == '.log':       # phy writes there even if one only looks
            continue
        try:
            changed, copied_at = file.stat().st_mtime, (copied / path).stat().st_mtime
        except OSError:
            if file.exists():       # and not gone since a moment ago
                return f"{path.as_posix()} is not on the server"
            continue
        if changed > copied_at + 2:     # some servers only keep whole seconds
            return f"{path.as_posix()} was changed after the copy"
    return ''


# ── How far everything is ─────────────────────────────────────

def state(step: str, name: str, config: dict) -> tuple[str, str]:
    """How a job stands, and why: running, stopped, failed, out of date, removed, done, or nothing at all yet."""
    record = read(status_file(step, name, config))
    if record.get('state') == 'running':
        return 'running', started(record)

    there = has_results(step, name, config)
    why = '' if step == 'copy' else other_recordings(step, name, config)
    if there and not why:
        why = {'sync': old_sync, 'join': other_eeg, 'align': other_spikes, 'copy': not_copied}.get(step, lambda *_: '')(name, config)

    if record.get('state') in ('failed', 'stopped') and not (step in KEPT and there and not why):
        return record['state'], record.get('error') or started(record)
    if not record and not there:
        return '', ''
    if why:
        return 'out of date', why
    return ('done' if there else 'removed'), ''

def done_since(moment: str, step: str, name: str, config: dict) -> bool:
    """Whether a job was done after this time, and nothing has changed since."""
    started_at = read(status_file(step, name, config)).get('started')
    return bool(started_at) and datetime.fromisoformat(started_at) >= datetime.fromisoformat(moment) \
        and state(step, name, config)[0] == 'done'

def standings(config: dict) -> dict[tuple[str, str], tuple[str, str, dict]]:
    """How every job of a run stands, why, and what its status file says. Probes that are not on this computer are looked up
    on the server. Changes nothing."""
    server = on_server(config) if server_answers(config) else None
    names = list_probes(config) if can_read(config) else []
    for place in (config, server) if server else (config,):
        for folder in sorted(place['local_output'].glob('*')):
            if folder.name not in names and ((folder / 'status').is_dir() or (folder / 'sync_map.npy').exists()):
                names.append(folder.name)

    found = {}
    for name in names:
        place = config if server is None or (config['local_output'] / name).is_dir() else server
        for step in STEPS:
            if not has_step(name, step) or step == 'copy' and config.get('remote_output') is None:
                continue
            record = read(status_file(step, name, place))
            if step == 'copy' and server is None:       # nobody can look, so what is written here has to do
                found[step, name] = record.get('state', ''), record.get('error', ''), record
                continue
            word, why = state(step, name, place)
            if word == 'removed' and place is not config:
                word = 'done'       # with copy_joined: False the joined file is not copied
            found[step, name] = word, why, record
    return found

def table(config: dict) -> str:
    """How far every probe of a run is, as text."""
    found = standings(config)
    steps = [step for step in STEPS if step != 'copy' or config.get('remote_output') is not None]
    rows, notes, unknown = {}, {}, False
    for (step, name), (word, why, record) in found.items():
        if why:
            notes.setdefault(f'{word}: {why.splitlines()[0]}', []).append(f'{probe_label(name)} {step}')
        if word == 'done' and not record:
            word, unknown = 'done*', True
        rows.setdefault(name, {})[step] = word or '-'

    lines = [['', *steps]] + [[probe_label(name), *(row.get(step, ' ') for step in steps)] for name, row in rows.items()]
    text = [config['run_name'], '', *columns(lines)]
    if notes:
        jobs = [', '.join(jobs) if len(jobs) < 3 else f'{len(jobs)} jobs' for jobs in notes.values()]
        text += ['', *columns([*zip(jobs, notes)])]
    if unknown:
        text += ['', "* from before there were status files, so its settings are unknown"]
    if why := why_unreadable(config):
        text += ['', f"{why}. So nothing was compared with the recordings"]
    if config.get('remote_output') is not None and not server_answers(config):
        text += ['', f"{config['remote_output'].parent} is not there yet, or it cannot be reached. So the copies were not checked"]
    return '\n'.join(text)
