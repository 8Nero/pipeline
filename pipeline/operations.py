"""The operations of the pipeline. Each one works on one probe and can run alone.
They are linked only by files, all in {local_output}/{run_name}/{probe}/:

    operation   reads                             writes
    sync        sync pulses of probe and ADC      sync_map.npy, sync_drift.png
    join        all recordings of the probe       concat/, eeg.dat, probe_geometry.png
    sort        concat/                           kilosort/
    align       kilosort/, sync_map.npy           adc_spike_times.npy
    copy        everything of the probe           the same folder on remote storage

The ADC has no sort and no align.
"""
from .probe import Probe, get_streams, is_joined, plot_sync_drift
from .sort import is_sorted
from .utils import ADC, copy_to_remote, format_unit, operation, timed
from .decimation import DecimatedRecording

import re
import subprocess
import sys
import numpy as np
from functools import cache
from pathlib import Path

import spikeinterface as si

from loguru import logger
from scipy.interpolate import make_interp_spline

def interpolate(spike_times, sync_map, output_file):
    log = logger.bind(stage="interp")
    spl = make_interp_spline(sync_map[:, 0], sync_map[:, 1], k=1)
    adc_spike_times = spl(spike_times)
    np.save(output_file, adc_spike_times)
    log.info(f"{spike_times.shape[0]} spikes → {Path(output_file).name}")

def list_probes(config: dict) -> list[str]:
    """Names of the probes and the ADC in the sessions, without those in probe_filter."""
    names = []
    for session_path in config['session_paths']:
        for name in get_streams(session_path):
            if name not in names and name not in (config.get('probe_filter') or []):
                names.append(name)
    return names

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
    if eeg_file.exists() and not config['overwrite']:
        log.info(f"EEG file already exists: {eeg_file}")
        return
    
    fs = rec.get_sampling_frequency()
    decimation_factor = int(fs / config['target_fs'])
    actual_fs = fs / decimation_factor
    
    log.info(f"{format_unit(fs, 'Hz')} → {format_unit(actual_fs, 'Hz')} (factor={decimation_factor})")
    dec_rec = DecimatedRecording(rec, decimation_factor)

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
    """Map the clock of a probe to the clock of the ADC. For the ADC itself: its samples to its timestamps."""
    probe, adc = load_probe(name, config), load_probe(ADC, config)
    probe.check_pulses()
    adc.check_pulses()
    output_dir = config['local_output'] / name
    output_dir.mkdir(parents=True, exist_ok=True)

    if name == ADC:
        samples, periods_samples = probe.build_global_references(mode='sample_number')
        timestamps, periods_timestamps = probe.build_global_references(mode='timestamp')
        np.save(output_dir / 'sync_map.npy', np.column_stack([samples, timestamps]))
        np.save(output_dir / 'periods_samples.npy', np.asarray(periods_samples, dtype=np.int64))
        np.save(output_dir / 'periods_timestamps.npy', np.asarray(periods_timestamps, dtype=np.float64))
    else:
        np.save(output_dir / 'sync_map.npy', probe.sync_to(adc))
        plot_sync_drift(prb=probe, target=adc, save_path=output_dir / 'sync_drift.png')
    logger.info(f"Saved → {output_dir / 'sync_map.npy'}")

@operation
def join(name: str, config: dict) -> None:
    """Join all recordings of a probe into one file. With target_fs also decimate it for the EEG."""
    probe = load_probe(name, config)
    output_dir = config['local_output'] / name
    rec = probe.concat(
        output_dir=output_dir / 'concat',
        verbose=config['verbose'],
        overwrite=config['overwrite'],
        **config['job_kwargs']
        )
    if name != ADC:
        probe.save_geometry(output_dir / 'probe_geometry.png')
        if config.get('target_fs') is not None:
            downsample(rec, output_dir / 'eeg.dat', config)

@operation
def sort(name: str, config: dict) -> None:
    """Sort the joined recording of a probe with Kilosort, in a process of its own."""
    concat_dir = config['local_output'] / name / 'concat'
    if not is_joined(concat_dir):
        raise FileNotFoundError(f"No joined recording in {concat_dir}")

    cmd = [sys.executable, '-m', 'pipeline.sort', str(concat_dir)]
    if config.get('per_shank'):
        cmd.append('--per-shank')
    if config.get('verbose'):
        cmd.append('--verbose')
    if config.get('overwrite'):
        cmd.append('--overwrite')
    if config.get('openblas_threads') is not None:
        cmd.extend(['--openblas-threads', str(config['openblas_threads'])])

    log_file = config['local_output'] / 'logs' / f'kilosort_{name}.log'
    log_file.parent.mkdir(parents=True, exist_ok=True)
    cmd.extend(['--log-file', str(log_file)])

    logger.info(f"Running Kilosort, its log is {log_file}")
    logger.debug(f"  cmd: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Kilosort failed, see {log_file}")

@operation
def align(name: str, config: dict) -> None:
    """Interpolate the spike times of a probe to ADC time."""
    output_dir = config['local_output'] / name
    sync_map = np.load(output_dir / 'sync_map.npy')

    kilosort_dir = output_dir / 'kilosort'
    if config.get('per_shank'):
        results = {d: d.name.replace('shank', 'adc_spike_times') + '.npy' for d in sorted(kilosort_dir.glob('shank_*'))}
    else:
        results = {kilosort_dir: 'adc_spike_times.npy'}

    finished = [d for d in results if is_sorted(d)]
    if not finished:
        raise FileNotFoundError(f"No Kilosort results in {kilosort_dir}")

    for results_dir, output_name in results.items():
        if results_dir not in finished:
            logger.warning(f"No Kilosort results in {results_dir}")
            continue
        spike_samples = np.load(results_dir / 'spike_times.npy').squeeze()
        interpolate(spike_samples/kilosort_fs(results_dir),
                    output_file=output_dir / output_name,
                    sync_map=sync_map)

def kilosort_fs(results_dir: Path) -> float:
    """Sampling frequency of a sort, from the params.py that Kilosort writes for phy."""
    params = (results_dir / 'params.py').read_bytes()
    return float(re.search(rb'^sample_rate\s*=\s*(\S+)', params, re.MULTILINE)[1])

@operation
def copy(name: str, config: dict) -> None:
    """Copy everything of a probe to remote storage. With copy_joined: False the joined recording stays here."""
    local_dir = config['local_output'] / name
    if config.get('remote_output') is None:
        raise ValueError("The config has no remote_output")
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Nothing to copy, there is no {local_dir}")

    # The joined ADC is small and holds the analog inputs, so it always goes along
    leave_joined = name != ADC and not config.get('copy_joined', True)

    # In prompt mode, an answer of "all" or "skip-all" also counts for the probes that follow
    config['copy_mode'] = copy_to_remote(
        local_path=local_dir,
        remote_path=config['remote_output'] / name,
        overwrite_mode=config['copy_mode'],
        skip=['concat'] if leave_joined else [],
        )
