import gc
import json
import os
import re
import shutil
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import matplotlib.pyplot as plt
import spikeinterface as si
import spikeinterface.extractors as se

from loguru import logger

from probeinterface import read_openephys
from probeinterface.plotting import plot_probe
from scipy.interpolate import make_interp_spline

from .pulses import pair, whole
from .utils import timed, patiently, probe_label, format_duration, log_rec

class Stream(NamedTuple):
    """One recording of a probe, or of the ADC, as Open Ephys wrote it down."""
    folder: Path            # with its samples
    samples: int
    fs: float
    channels: list[dict]    # without the SYNC channel, which would be the last one
    in_file: int            # how many channels the file has, with the SYNC channel

    @property
    def recording(self) -> Path:
        return self.folder.parents[1]

@cache
def streams_in(session_path: str) -> dict[str, list[Stream]]:
    """The probes and the ADC in one OpenEphys session, each with its recordings. Quick, also if the session is on a server:
    it only reads structure.oebin and the size of the files, and leaves nothing open."""
    numbers = lambda file: [[int(n) for n in re.findall(r'\d+', part)] for part in file.parts[-4:-1]]
    streams, files = {}, sorted(Path(session_path).glob('Record Node*/experiment*/recording*/structure.oebin'), key=numbers)
    if len({file.parts[-3] for file in files}) > 1:
        raise ValueError(f"{Path(session_path).name} holds more than one experiment, because the acquisition was stopped in between. "
                         "Only one can be read")
    for file in files:
        try:
            found = json.loads(file.read_text(encoding='utf-8'))['continuous']
        except ValueError:
            raise ValueError(f"{file} cannot be read. Maybe the session is still being uploaded") from None
        for about in found:
            folder = file.parent / 'continuous' / about['folder_name'].strip('/')
            if not folder.is_dir():     # someone has deleted this probe
                continue
            channels = [channel for channel in about['channels'] if 'SYNC' not in channel['channel_name']]
            stream = Stream(folder, (folder / 'continuous.dat').stat().st_size // 2 // len(about['channels']),
                            float(about['sample_rate']), channels, len(about['channels']))
            mine = streams.setdefault(folder.name.split('.')[-1], [])
            if not mine or mine[0].folder.parents[3] == folder.parents[3]:     # not the same again from another Record Node
                mine.append(stream)
    if not streams:
        raise ValueError(f"There is no recording of Open Ephys in {session_path}")
    return dict(sorted(streams.items(), key=lambda item: item[1][0].folder.name))

@cache
def get_streams(session_path: str) -> dict[str, str]:
    """Names of the probes and the ADC in one OpenEphys session, each with the ID of its stream."""
    streams = {}
    for stream_name, stream_id in zip(*se.get_neo_streams('openephysbinary', session_path)):
        logger.debug(f"Stream: {stream_name} (ID: {stream_id})")
        if "SYNC" not in stream_name:
            streams.setdefault(stream_name.split('.')[-1], stream_id)
    return streams

def list_probes(config: dict) -> list[str]:
    """Names of the probes and the ADC in the sessions, without those in probe_filter."""
    names = []
    for session_path in config['session_paths']:
        for name in streams_in(session_path):
            if name not in names and name not in (config.get('probe_filter') or []):
                names.append(name)
    return names

def why_unreadable(config: dict) -> str:
    """Why the sessions cannot be read from here. Nothing if all of them are there and complete."""
    away = "The sessions cannot be reached"
    try:
        for path in config['session_paths']:
            if not Path(path).exists():     # streams_in remembers
                return away
            streams_in(path)
    except ValueError as exc:
        return str(exc)
    except OSError as exc:
        return lacks(path, exc) or away
    return ''

def lacks(session_path: str, exc: OSError) -> str:
    """Which file is missing in a session. Nothing if the session itself cannot be reached."""
    return f"{'/'.join(Path(exc.filename or '').parts[-2:])} cannot be read" if os.path.isdir(session_path) else ''

def can_read(config: dict) -> bool:
    return not why_unreadable(config)

def streams_of(name: str, config: dict) -> dict[str, list[Stream]]:
    """What there is of a probe, or of the ADC, in each session."""
    return {path: found[name] for path in config['session_paths'] if name in (found := streams_in(path))}

@cache
def read_recording(session_path: str, name: str) -> si.BaseRecording | None:
    """One probe, or the ADC, in one session. None if it is not in there."""
    stream_id = get_streams(session_path).get(name)     # the same probe can have another ID in another session
    return None if stream_id is None else se.read_openephys(session_path, stream_id=stream_id)

def is_joined(concat_dir: Path) -> bool:
    """Whether a joined recording is complete. SpikeInterface writes binary.json after the last sample. After that it only
    writes si_folder.json, and read_binary_folder does not need that one."""
    return (concat_dir / 'traces_cached_seg0.raw').exists() and (concat_dir / 'binary.json').exists()

def same_data(concat_dir: Path, name: str, config: dict) -> bool:
    """Whether a joined recording holds the recordings of the config in their order. Compares the lengths and the first 10 ms
    of each."""
    file = concat_dir / 'traces_cached_seg0.raw'
    streams = [stream for found in streams_of(name, config).values() for stream in found]
    if file.stat().st_size != sum(stream.samples * len(stream.channels) * 2 for stream in streams):
        return False
    start = 0
    with open(file, 'rb') as joined:
        for stream in streams:
            first = np.fromfile(stream.folder / 'continuous.dat', 'int16', min(stream.samples, 300) * stream.in_file)
            first = first.reshape(-1, stream.in_file)[:, :len(stream.channels)].tobytes()
            joined.seek(start)
            if joined.read(len(first)) != first:
                return False
            start += stream.samples * len(stream.channels) * 2
    return True

def get_layout(session_path: str, name: str):
    """Where the contacts of a probe are, as a Probe of probeinterface."""
    experiment = streams_in(session_path)[name][0].folder.parents[2]
    number = experiment.name.removeprefix('experiment')
    return read_openephys(experiment.parent / ('settings.xml' if number == '1' else f'settings_{number}.xml'), stream_name=name)

def edges_in(found: Stream) -> tuple[np.ndarray, np.ndarray]:
    """The sync pulses of a recording: samples since its start, and whether the line goes up there. They come on the lowest line,
    the others are digital inputs."""
    folder = next((found.recording / 'events' / found.folder.name).glob('TTL*'), None)
    if folder is None:
        return np.empty(0, int), np.empty(0, bool)
    states, at = np.load(folder / 'states.npy'), np.load(folder / 'sample_numbers.npy')
    at = at - np.load(found.folder / 'sample_numbers.npy', mmap_mode='r')[0]
    sync = np.flatnonzero((np.abs(states) == np.abs(states).min(initial=99)) & (at >= 0) & (at < found.samples))
    sync = sync[np.argsort(at[sync], kind='stable')]
    return at[sync], states[sync] > 0

class Probe:
    """Probe with multi-session recordings and synchronization events."""
    
    def __init__(self, name: str):
        self.name = name

        self.fs         = None
        self.recordings = []
        self.sources    = []        # the session of each of the following, as a path
        self.lengths    = []        # samples
        self.seconds    = []        # how long they are by the clock of Open Ephys
        self.starts     = []        # the first timestamp
        self.pulses     = []        # samples since the start, and whether the line goes up there
        self.lost       = []        # samples that are missing

    @timed
    def load_sessions(self, session_paths: str | list[str]):
        """Load recordings and time references from OpenEphys sessions."""
        if not isinstance(session_paths, list):
            session_paths = [session_paths]
        with logger.contextualize(stage="load", probe=probe_label(self.name)):
            logger.info(f"Loading {len(session_paths)} session(s)")
            for session_path in session_paths:
                logger.info('-' * 80)
                logger.info(f"{Path(session_path).name}")

                rec = read_recording(session_path, self.name)
                if rec is None:
                    logger.warning(f"{probe_label(self.name)} is not in this session")
                    continue
                self.recordings.append(rec)
                
                log_rec(rec)
                logger.debug(str(rec))
                self.load_clock(session_path)

            if not self.recordings:
                raise ValueError(f"No recordings of {probe_label(self.name)}")
            self.fs = self.recordings[0].get_sampling_frequency()
            logger.success(f"Loaded {len(self.recordings)} recording(s)")

    def load_clock(self, session_path: str) -> None:
        """The times and sync pulses of each recording in a session. Quick, because it does not read what was recorded."""
        for i, found in enumerate(streams_in(session_path)[self.name]):
            numbers, times = (np.load(found.folder / file, mmap_mode='r') for file in ('sample_numbers.npy', 'timestamps.npy'))
            first, last, start, end = int(numbers[0]), int(numbers[-1]), float(times[0]), float(times[-1])
            samples, fs, (at, up) = found.samples, found.fs, edges_in(found)
            logger.debug(f'    segment {i}:')
            logger.debug(f'      cont timestamp interval: {start:.3f}, {end:.3f}')
            logger.debug(f'      cont sample_number interval: {first}, {last}')
            if len(at):
                logger.debug(f"      sync: {len(at)} edges, {at[0] / fs:.3f} to {at[-1] / fs:.3f} s after the start")
            else:
                logger.warning(f"No sync pulses in segment {i}")

            self.sources.append(session_path)
            self.lengths.append(samples)
            self.seconds.append(true_length(start, end, samples, fs))
            self.starts.append(start)
            self.pulses.append((at, up))
            self.lost.append(last - first + 1 - samples)

    def check_pulses(self) -> None:
        """Stop if a recording has no sync pulses, for example because a cable was loose, or if a part of it is missing."""
        silent = dict.fromkeys(Path(path).name for path, (at, _) in zip(self.sources, self.pulses) if not len(at))
        if silent:
            raise ValueError(f"No sync pulses from {probe_label(self.name)} in {', '.join(silent)}")
        for path, lost in zip(self.sources, self.lost):
            if lost:
                raise ValueError(f"{abs(lost)} samples of {probe_label(self.name)} are missing in {Path(path).name}. They were lost "
                                 "during the recording, or it was not copied completely")

    def periods(self) -> tuple[np.ndarray, np.ndarray]:
        """Start and end of each recording once all are joined, in samples and in seconds."""
        borders = np.cumsum([0, *self.lengths], dtype='int64'), np.cumsum([0.0, *self.seconds])
        return tuple(np.column_stack([border[:-1], border[1:]]) for border in borders)

    def timeline(self) -> np.ndarray:
        """For the ADC: samples of the joined recordings, each with its time. Between two rows, time is a straight line."""
        rows = []
        for i, ((at, _), length) in enumerate(zip(self.pulses, self.lengths)):
            at = np.unique([0, *at, length - 1])
            rows.append(np.column_stack([at + self.periods()[0][i, 0], self.time_of(at, i)]))
        return np.concatenate(rows)

    def time_of(self, samples: np.ndarray, i: int) -> np.ndarray:
        """Samples since the start of a recording as seconds of all recordings. Timestamps of single samples are not used,
        because they jump."""
        return self.periods()[1][i, 0] + samples * (self.seconds[i] / self.lengths[i])

    def pair_with(self, adc, i: int) -> np.ndarray:
        """The sync pulses of a recording that this probe and the ADC have both heard, in samples since its start."""
        (ours, up), (theirs, adc_up) = self.pulses[i], adc.pulses[i]
        rate, adc_rate = (one.lengths[i] / one.seconds[i] / one.fs for one in (self, adc))
        about = {'seconds': self.lengths[i] / self.fs}
        # Only if Open Ephys has compared the clocks. More than 300 ppm cannot be true, so then its timestamps say nothing
        if min(self.starts[i], adc.starts[i]) >= 0 and 1e-9 < max(abs(rate - 1), abs(adc_rate - 1)) < 3e-4:
            about |= {'apart': self.starts[i] - adc.starts[i], 'speed': adc_rate / rate}
        try:
            found = pair(ours / self.fs, theirs / adc.fs, up, adc_up, **about)
        except ValueError as exc:
            raise ValueError(f"The sync pulses of {probe_label(self.name)} and the ADC in {Path(self.sources[i]).name} do not belong "
                             f"together: {exc}") from None
        return np.column_stack([ours[found[:, 0]], theirs[found[:, 1]]])

    def pair_to(self, adc, i: int) -> np.ndarray:
        """Samples since the start of a recording, with the seconds of the ADC. See sync_to()."""
        pairs, last = self.pair_with(adc, i), len(self.pulses) - 1
        log_pairs(pairs, self, adc, i)
        at, there = whole(pairs, (self.lengths[i], adc.lengths[i]), self.fs).T
        # Where the ADC did not record, there is no time between two recordings
        there = np.clip(there, 0 if i > 0 else -np.inf, adc.lengths[i] - 1 if i < last else np.inf)
        return np.column_stack([at, adc.time_of(there, i)])

    @timed
    def sync_to(self, adc) -> np.ndarray:
        """The seconds of this probe with those of the ADC, both with all recordings joined. Between two rows, time is a straight
        line. The rows are the pulses that both have heard, and the moments where one of them starts or ends."""
        if self.sources != adc.sources:
            alone = sorted({Path(path).name for path in {*self.sources} ^ {*adc.sources}})
            raise ValueError(f"{probe_label(self.name)} has {len(self.pulses)} recordings, {probe_label(adc.name)} has "
                             f"{len(adc.pulses)}. Use only sessions that have both" + (f", so not {', '.join(alone)}" if alone else ''))
        with logger.contextualize(stage="sync", probe=probe_label(self.name)):
            logger.info(f"{probe_label(self.name)} → {probe_label(adc.name)} ({len(self.pulses)} recordings)")
            rows = []
            for i in range(len(self.pulses)):
                at, seconds = self.pair_to(adc, i).T
                rows.append(np.column_stack([(at + self.periods()[0][i, 0]) / self.fs, seconds]))
        return np.concatenate(rows)

    @timed
    def concat(
        self,
        output_dir: Path | str,
        verbose: bool = True,
        **job_kwargs
    ) -> si.BaseRecording:
        """Concatenate all recordings. Replaces what is in output_dir."""
        logger.info(f"Concatenating {len(self.recordings)} recordings → {output_dir}")
        if len(self.recordings) == 0:
            raise ValueError("No sessions to concatenate.")
        gc.collect()        # closes the old file if this process has read it. Windows cannot replace an open file
        patiently(lambda: Path(output_dir).exists() and shutil.rmtree(output_dir))

        rec = si.concatenate_recordings(self.recordings)
        log_rec(rec)
        logger.debug(str(rec))
        concat = rec.save(folder=output_dir,
                    verbose=verbose,
                    overwrite=True,
                    **job_kwargs)
        return concat

    def save_geometry(self, output_file: str) -> None:
        """Save probe geometry as png."""
        if Path(output_file).exists():
            logger.info(f"Geometry already exists at {output_file}")
            return
        
        fig, ax = plt.subplots(figsize=(5, 6))
        positions = self.get_probe().to_dict()['contact_positions']
        padding = 100   
        plot_probe(self.get_probe(), ax=ax,
            xlims=(positions[:, 0].min() - padding, positions[:, 0].max() + padding),
            ylims=(positions[:, 1].min() - padding, positions[:, 1].max() + padding)
            )
        part_file = Path(output_file).with_suffix('.part')      # or half a picture could stay
        plt.savefig(part_file, dpi=300, format='png')
        plt.close(fig)
        patiently(lambda: part_file.replace(output_file))
        logger.info(f"Saved probe geometry \u2192 {output_file}")
    
    def get_probe(self, convert_to_kilosort: bool = False):
        """Return either ProbeInterface Probe or Kilosort-compatible dict."""
        if self.recordings:
            if convert_to_kilosort:
                return probe_to_kilosort(self.recordings[0].get_probe())
            else:
                return self.recordings[0].get_probe()
        else:
            raise ValueError(f"{self.name}: No recordings loaded, cannot get probe info")
    
    def get_num_channels(self):
        if self.recordings:
            return self.recordings[0].get_num_channels()
        else:
            raise ValueError(f"{self.name}: No recordings loaded.")

    def get_sampling_frequency(self):
        if self.recordings:
            return self.recordings[0].get_sampling_frequency()
        else:
            raise ValueError(f"{self.name}: No recordings loaded.")

    def __repr__(self):
        return f"Probe('{self.name}', {len(self.recordings)} recordings)"


def true_length(first: float, last: float, samples: int, fs: float) -> float:
    """Seconds of a recording by its first and last timestamp. Open Ephys writes -1 until it has corrected a clock. Then the
    samples have to do."""
    seconds = last - first + 1 / fs
    return seconds if first >= 0 and abs(seconds * fs / samples - 1) < 1e-3 else samples / fs

def log_pairs(pairs: np.ndarray, probe: Probe, adc: Probe, i: int) -> None:
    """How many pulses a probe and the ADC have in common, and how their clocks run."""
    ours, theirs = pairs[:, 0] / probe.fs, pairs[:, 1] / adc.fs
    ppm = ((theirs[-1] - theirs[0]) / (ours[-1] - ours[0]) - 1) * 1e6
    logger.info(f"Recording {i}: {len(pairs)} edges in common, of {len(probe.pulses[i][0])} and {len(adc.pulses[i][0])}. "
                f"The clock of the ADC is {abs(ppm):.1f} ppm {'faster' if ppm > 0 else 'slower'}")
    alone = probe.lengths[i] / probe.fs - adc.lengths[i] / adc.fs
    if alone > 1 and i < len(adc.lengths) - 1:
        logger.warning(f"The ADC stopped {format_duration(alone)} before the probe. All spikes after that get the time at which it stopped")
    for silent, where in ((ours[0], 'first'), (probe.lengths[i] / probe.fs - ours[-1], 'last')):
        if silent > 600:
            logger.warning(f"No pulses in common in its {where} {format_duration(silent)}, so the clocks can drift apart there")

def to_adc_time(spike_times: np.ndarray, sync_map: np.ndarray) -> np.ndarray:
    """Convert times of a probe to times of the ADC, along a straight line between two rows of the sync map."""
    return make_interp_spline(sync_map[:, 0], sync_map[:, 1], k=1)(spike_times)

def pulses_in(sync_map: np.ndarray, periods: np.ndarray) -> list[np.ndarray]:
    """The pulses in a sync map, for each recording. The other rows say where a probe or the ADC starts and ends.
    periods: start and end of each recording, in seconds of the ADC."""
    pieces = np.split(sync_map, np.searchsorted(sync_map[:, 1], periods[1:, 0]))
    return [piece[1:-1][(piece[1:-1, 1] > start + 1e-4) & (piece[1:-1, 1] < end - 1e-4)]
            for piece, (start, end) in zip(pieces, periods)]

def drift_of(pulses: np.ndarray) -> tuple[np.ndarray, float]:
    """How many ms the clock of a probe is ahead at each pulse once the steady part is taken off, and this part in ppm."""
    if len(pulses) < 3:
        return np.zeros(len(pulses)), 0.0
    probe, adc = (pulses - pulses[0]).T
    slope, start = np.polyfit(adc, probe - adc, 1)
    return (probe - adc - slope * adc - start) * 1e3, slope * 1e6

def probe_to_kilosort(probe) -> dict:
    shanks = probe.shank_ids if probe.shank_ids is not None else [''] * probe.get_contact_count()     # with one shank there may be no numbers
    return {
        'chanMap': np.arange(probe.get_contact_count(), dtype=int),
        'xc': probe.contact_positions[:, 0].astype('float32'),
        'yc': probe.contact_positions[:, 1].astype('float32'),
        'kcoords': np.array([int(k or 0) for k in shanks], dtype='float32'),
        'n_chan': probe.get_contact_count(),
    }

def plot_sync_drift(
    prb: Probe,
    adc: Probe,
    sync_map: np.ndarray | None = None,
    ncols: int = 4,
    cell_width: float = 4.0,
    cell_height: float = 2.5,
    dpi: int = 320,
    save_path: str | None = None,
):
    """
    Plot how the clock of a probe drifts against the ADC in each recording, without the difference that is always the same.
    """
    sync_map = prb.sync_to(adc) if sync_map is None else sync_map
    pieces = pulses_in(sync_map, adc.periods()[1])
    n = len(pieces)

    # ── Style ─────────────────────────────────────────────────
    with plt.style.context('dark_background'):
        cmap = plt.get_cmap('Set2')

        ncols_actual = min(n, ncols)
        nrows = int(np.ceil(n / ncols_actual))
        fig, axes = plt.subplots(
            nrows, ncols_actual,
            figsize=(cell_width * ncols_actual, cell_height * nrows),
            squeeze=False,
            dpi=dpi,
        )
        axes_flat = axes.ravel()

        fig.suptitle(
            f'{probe_label(prb.name)}  →  {probe_label(adc.name)}   ({n} recordings)',
            fontsize=14, fontweight='bold', y=1.02,
        )

        for i, piece in enumerate(pieces):
            ax = axes_flat[i]
            drift, ppm = drift_of(piece * [1, adc.lengths[i] / adc.fs / adc.seconds[i]])        # the ADC by its own clock

            # x-axis: elapsed time (minutes)
            ax.plot((piece[:, 1] - adc.periods()[1][i, 0]) / 60.0, drift, color=cmap(i % cmap.N), lw=0.6)
            ax.axhline(0, color='grey', lw=0.4, alpha=0.5)
            ax.set_title(f'Rec {i}  ({format_duration(prb.seconds[i])})', fontsize=10)
            ax.text(
                0.97, 0.95,
                f'{ppm:+.1f} ppm\npk {np.abs(drift).max(initial=0):.2f} ms',
                transform=ax.transAxes, fontsize=7,
                va='top', ha='right',
                bbox=dict(boxstyle='round,pad=0.3', fc='black', alpha=0.5),
            )
            ax.set_xlabel('Time (min)', fontsize=8)
            ax.set_ylabel('Drift (ms)', fontsize=8)
            ax.tick_params(labelsize=7)

        # hide unused axes
        for j in range(n, len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)

    return fig, pieces
