"""The operations of the pipeline. Each one works on one probe and can run alone.
They are linked only by files, all in {local_output}/{run_name}/{probe}/:

    operation   reads                             writes
    sync        sync pulses of probe and ADC      sync_map.npy, sync_drift.png
    join        all recordings of the probe       concat/, eeg.dat, probe_geometry.png
    sort        concat/                           kilosort/
    align       kilosort/, sync_map.npy           adc_spike_times.npy
    copy        everything of the probe           the same folder on remote storage

The ADC has no sort and no align. Each job also keeps a status file, see status.py.
"""
from .probe import Probe, is_joined, plot_sync_drift, same_data, to_adc_time
from .sort import FAILED, is_sorted, kilosort_fs
from .status import (is_replaced, left_out, on_server, operation, other_recordings, read, same_sort, sort_results,
                     status_file)
from .utils import ADC, copy_to_remote, format_duration, format_unit, has_step, patiently, timed
from .decimation import decimate, is_decimated

import subprocess
import sys
import numpy as np
from datetime import datetime
from functools import cache
from itertools import count
from pathlib import Path

import spikeinterface as si

from loguru import logger

def interpolate(spike_times, sync_map, output_file):
    log = logger.bind(stage="interp")
    adc_times = to_adc_time(spike_times, sync_map)
    moved = moved_by(adc_times, output_file)
    part_file = Path(output_file).with_suffix('.part')
    with open(part_file, 'wb') as file:
        np.save(file, adc_times)
    patiently(lambda: part_file.replace(output_file))
    log.info(f"{spike_times.shape[0]} spikes → {Path(output_file).name}")
    if moved > 1e-3:
        log.warning(f"The spikes have moved by up to {format_duration(moved)}, compared with the last align")

def moved_by(adc_times: np.ndarray, output_file: Path) -> float:
    """How many seconds the ADC times differ from those that are there already. 0 if those are of other spikes."""
    try:
        before = np.load(output_file)
        return float(np.abs(adc_times - before).max(initial=0)) if before.shape == adc_times.shape else 0
    except (OSError, ValueError, EOFError):
        return 0

def load_probe(name: str, config: dict) -> Probe:
    """One probe, or the ADC, with all its recordings and sync pulses. Read once and then kept."""
    return _load_probe(name, tuple(config['session_paths']))

@cache
def _load_probe(name: str, session_paths: tuple[str, ...]) -> Probe:
    probe = Probe(name)
    probe.load_sessions(list(session_paths))
    return probe

@timed
def downsample(
    rec: si.BaseRecording,
    output_file: str | Path,
    config: dict,
    ):
    log = logger.bind(stage="eeg")

    eeg_file = Path(output_file)
    if is_decimated(eeg_file, rec.get_num_samples(), rec.get_num_channels(), rec.get_sampling_frequency(), config['target_fs']):
        log.info(f"EEG file already exists: {eeg_file}")
        return

    dec_rec = decimate(rec, config['target_fs'])
    fs, actual_fs = rec.get_sampling_frequency(), dec_rec.get_sampling_frequency()
    log.info(f"{format_unit(fs, 'Hz')} → {format_unit(actual_fs, 'Hz')} (factor={round(fs / actual_fs)})")

    # Gets its real name at the end: the file has its full size from the start, so half a file would look finished
    part_file = eeg_file.with_suffix('.part')

    # No parallelization. write_binary_recording seems better than naive downsampling
    si.write_binary_recording(
        recording=dec_rec,
        file_paths=part_file,
        add_file_extension=False,
        verbose=config['verbose'],
        n_jobs=1,
        chunk_duration=5.0,
        progress_bar=config['job_kwargs']['progress_bar'],
        )
    part_file.replace(eeg_file)

    log.info(f"Saved → {eeg_file}")


@operation
def sync(name: str, config: dict) -> None:
    """Map the clock of a probe to the clock of the ADC. For the ADC itself: its samples to seconds."""
    probe, adc = load_probe(name, config), load_probe(ADC, config)
    probe.check_pulses()
    adc.check_pulses()
    output_dir = config['local_output'] / name
    output_dir.mkdir(parents=True, exist_ok=True)

    if name == ADC:
        periods_samples, periods_timestamps = probe.periods()
        np.save(output_dir / 'sync_map.npy', probe.timeline())
        np.save(output_dir / 'periods_samples.npy', periods_samples)
        np.save(output_dir / 'periods_timestamps.npy', periods_timestamps)
    else:
        sync_map = probe.sync_to(adc)
        np.save(output_dir / 'sync_map.npy', sync_map)
        plot_sync_drift(probe, adc, sync_map, save_path=output_dir / 'sync_drift.png')
    logger.info(f"Saved → {output_dir / 'sync_map.npy'}")

@operation
def join(name: str, config: dict) -> None:
    """Join all recordings of a probe into one file. With target_fs also decimate it for the EEG."""
    probe = load_probe(name, config)
    output_dir = config['local_output'] / name
    concat_dir, eeg_file, geometry_file = output_dir / 'concat', output_dir / 'eeg.dat', output_dir / 'probe_geometry.png'

    if is_joined(concat_dir) and same_data(concat_dir, name, config):
        logger.info(f"Already joined: {concat_dir}")
        rec = si.read_binary_folder(concat_dir)
    else:
        if concat_dir.exists() and not is_replaced('join', name, config):
            logger.warning("The joined file is unfinished or holds other recordings, so it is made again")
        for file in (eeg_file, geometry_file):      # belong to the old one
            file.unlink(missing_ok=True)
        rec = probe.concat(output_dir=concat_dir, verbose=config['verbose'], **config['job_kwargs'])

    if name != ADC:
        probe.save_geometry(geometry_file)
        if config.get('target_fs') is not None:
            downsample(rec, eeg_file, config)

@operation
def sort(name: str, config: dict) -> None:
    """Sort the joined recording of a probe with Kilosort, in a process of its own."""
    cmd = [sys.executable, '-m', 'pipeline.sort', str(config['local_output'] / name / 'concat')]
    if config.get('per_shank'):
        cmd.append('--per-shank')
    if config.get('verbose'):
        cmd.append('--verbose')
    if config.get('openblas_threads') is not None:
        cmd.extend(['--openblas-threads', str(config['openblas_threads'])])

    log_file = config['local_output'] / 'logs' / f'kilosort_{name}.log'
    log_file.parent.mkdir(parents=True, exist_ok=True)
    cmd.extend(['--log-file', str(log_file)])

    logger.info(f"Running Kilosort, its log is {log_file}")
    logger.debug(f"  cmd: {' '.join(cmd)}")
    old_size = log_file.stat().st_size if log_file.exists() else 0
    result = subprocess.run(cmd)
    if result.returncode != 0:
        new_text = log_file.read_bytes()[old_size:].decode('utf-8', 'replace') if log_file.exists() else ''
        why = new_text.rpartition(FAILED)[2].strip() if FAILED in new_text else f"exit code {result.returncode}"
        raise RuntimeError(f"Kilosort failed: {why} (see {log_file})")
    for results_dir in sort_results(name, config):
        (results_dir / 'params.old').unlink(missing_ok=True)
    status_file('sort', name, config).with_suffix('.old').unlink(missing_ok=True)

@operation
def align(name: str, config: dict) -> None:
    """Interpolate the spike times of a probe to ADC time. If the whole probe and its shanks were both sorted, those of both."""
    output_dir = config['local_output'] / name
    sync_map = np.load(output_dir / 'sync_map.npy')

    results = sort_results(name, config)
    if not any(is_sorted(d) for d in results):
        raise FileNotFoundError(f"No Kilosort results in {output_dir / 'kilosort'}")

    other = {**config, 'per_shank': not config.get('per_shank')}
    if not other_recordings('sort', name, other):
        results |= {results_dir: file for results_dir, file in sort_results(name, other).items() if is_sorted(results_dir)}
    for results_dir, output_file in results.items():
        if not is_sorted(results_dir):
            logger.warning(f"No Kilosort results in {results_dir}")
            continue
        spike_samples = np.load(results_dir / 'spike_times.npy').squeeze()
        interpolate(spike_samples/kilosort_fs(results_dir),
                    output_file=output_file,
                    sync_map=sync_map)

def in_the_way(name: str, config: dict, place: Path) -> list[Path]:
    """What the sort from here and another one on the server both have: the results, the ADC times and the status. Also if there is
    none here, but the one there does not fit the recordings any more. place: whose files, those of this computer or of the server."""
    local_dir, remote_dir, there = config['local_output'] / name, config['remote_output'] / name, on_server(config)
    files = []
    for results_dir, adc_times in sort_results(name, config).items():
        folder = results_dir.relative_to(local_dir)
        if (remote_dir / folder).is_dir() and (
                not same_sort(results_dir, remote_dir / folder, name, config) if (results_dir / 'spike_times.npy').exists()
                else is_sorted(remote_dir / folder) and other_recordings('sort', name, there)):
            files += [file for file in (place / folder).glob('*') if not file.name.startswith('shank_')] + [place / adc_times.name]
    return files + [place / 'status' / status_file(step, name, config).name for step in ('align', 'sort')] if files else []

def set_aside(name: str, config: dict) -> None:
    """Move a sort on the server to old_sorts, if the one from here takes its place."""
    remote_dir, there = config['remote_output'] / name, on_server(config)
    old = [file for file in in_the_way(name, config, remote_dir) if file.exists()]
    if not old:
        return
    began = read(status_file('sort', name, there)).get('started') or str(datetime.fromtimestamp(old[0].stat().st_mtime))
    place = remote_dir / 'old_sorts' / began[:16].replace(' ', '_').replace(':', '.')
    if place.exists():
        place = next(place for i in count(2) if not (place := place.with_name(f'{place.name[:16]}_{i}')).exists())

    moved = []
    try:
        for file in old:
            target = place / file.relative_to(remote_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            patiently(lambda: file.replace(target))
            moved.append((file, target))
    except OSError:         # phy has one of them open
        for file, target in reversed(moved):
            target.replace(file)
        raise
    logger.info(f"The sort that was there is now in {place}")

@operation
def copy(name: str, config: dict) -> None:
    """Copy everything of a probe to remote storage. With copy_joined: False the joined recording stays here. If there is another
    sort, it goes to old_sorts first, because it can hold hours of work in phy."""
    local_dir = config['local_output'] / name
    if config.get('remote_output') is None:
        raise ValueError("The config has no remote_output")
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Nothing to copy, there is no {local_dir}")

    skip = left_out(name, config)
    for kind in [{**config, 'per_shank': per_shank} for per_shank in (False, True)] if has_step(name, 'sort') else []:     # both go along
        if config['copy_mode'] in ('newer', 'all'):
            set_aside(name, kind)
        elif config['copy_mode'] == 'skip-all':     # not even those files that the other sort does not have
            skip += [file.relative_to(local_dir).as_posix() for file in in_the_way(name, kind, local_dir)]

    # Files there that are newer only stay if they are about the same recordings
    here, there = (read(status_file('join', name, place)).get('recordings') for place in (config, on_server(config)))
    anew = {local_dir, local_dir / 'status', local_dir / 'concat', local_dir / 'concat' / 'properties'} if here and there and here != there else set()

    # In prompt mode, an answer of "all" or "skip-all" also counts for the probes that follow
    config['copy_mode'] = copy_to_remote(
        local_path=local_dir,
        remote_path=config['remote_output'] / name,
        overwrite_mode=config['copy_mode'],
        skip=skip,
        anew=anew,
        )
