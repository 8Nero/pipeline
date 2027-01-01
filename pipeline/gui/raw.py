"""The recordings as they come from Open Ephys, for viz: nothing is read until it is in sight.

A probe has 30 000 samples of 384 channels each second. So neither the samples nor their times are kept: the samples are read from the
file, and the times are worked out from the rows of the sync map. This is the same clock as after the sort, so what you see before it is
where it stays. It needs no result of the pipeline, only the sessions.
"""
from pathlib import Path

import numpy as np
import pynapple as nap
from loguru import logger

from ..probe import Probe, is_joined, streams_of
from ..utils import ADC

WIDEST = 20             # seconds of a probe that are read at once. That is 460 MB
ADC_SAMPLES = 10_000_000    # of each channel of the ADC. All are shown in an hour and a half at 2 kHz, or in 5 minutes at 30 kHz


class TooWide(ValueError):
    """viz writes this name and why over the plot, and goes on with the others."""


class Times:
    """The time of each sample, between rows that say which sample was when. Stands in for an array of pynapple."""
    dtype, ndim = np.dtype(float), 1

    def __init__(self, rows: np.ndarray, count: int):
        self.at, self.seconds = np.asarray(rows, float).T
        self.count, self.shape, self.size, self.values = count, (count,), count, self

    def __len__(self):
        return self.count

    def __getitem__(self, key):
        if isinstance(key, slice):
            found = np.arange(*key.indices(self.count))
        else:
            found = np.asarray(key)
            found = np.where(found < 0, found + self.count, found)
            if ((found < 0) | (found >= self.count)).any():     # also ends a loop over it
                raise IndexError(key)
        return np.interp(found, self.at, self.seconds)

    def __array__(self, dtype=None, copy=None):
        return self[:].astype(dtype or float)

    def searchsorted(self, times, side='left', sorter=None):
        """As the one of numpy, without looking at the samples in between."""
        times = np.asarray(times, float)
        row = self.seconds.searchsorted(times, side)
        before, after = np.clip(row - 1, 0, None), np.clip(row, None, len(self.at) - 1)
        long = np.where(self.seconds[after] > self.seconds[before], self.seconds[after] - self.seconds[before], 1)
        guess = self.at[before] + (times - self.seconds[before]) / long * (self.at[after] - self.at[before])
        found = np.clip(np.ceil(guess), 0, self.count).astype(np.int64)
        late = (lambda time: time >= times) if side == 'left' else (lambda time: time > times)
        for _ in range(2):      # the guess can be one sample off, because of the rounding
            found = np.where((found > 0) & late(self[np.clip(found - 1, 0, None)]), found - 1, found)
            found = np.where((found < self.count) & ~late(self[np.clip(found, None, self.count - 1)]), found + 1, found)
        found = np.where(row == 0, 0, np.where(row == len(self.at), self.count, found))
        return found if found.ndim else found[()]


class Samples:
    """Every so many samples of files one after the other, each as [samples, channels]. Stands in for one array.

    level       whether to take off the level that each channel rests at, which is larger than what it records
    hidden      says why nothing can be read at the moment"""
    ndim = 2

    def __init__(self, files: list[np.ndarray], every: int = 1, level: bool = False):
        self.files, self.every, self.dtype, self.hidden = files, every, files[0].dtype, lambda: ''
        self.starts = np.cumsum([0, *map(len, files)])
        self.shape = (-(-int(self.starts[-1]) // every), files[0].shape[1])
        self.levels = [rest(file) if level else None for file in files]

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if why := self.hidden():
            raise TooWide(why)
        rows, columns = key if isinstance(key, tuple) else (key, slice(None))
        if not isinstance(rows, slice):
            return self[int(rows):int(rows) + 1, columns][0]
        start, stop, step = rows.indices(len(self))
        start, stop, step = start * self.every, stop * self.every, step * self.every
        parts = []
        for file, first, end, level in zip(self.files, self.starts, self.starts[1:], self.levels):
            begin = max(start, start + -((start - first) // step) * step)       # the first one of this file
            if begin < min(stop, end):
                part = np.asarray(file[begin - first:min(stop, end) - first:step])[:, columns]
                parts.append(part if level is None else part - level[columns])
        return np.concatenate(parts) if len(parts) > 1 else parts[0] if parts else self.files[0][:0, columns]


def rest(file: np.ndarray, places: int = 10, samples: int = 300) -> np.ndarray:
    """The level that each channel rests at: the median of a few moments."""
    starts = np.linspace(0, max(len(file) - samples, 0), places).astype(int)
    return np.median(np.concatenate([file[start:start + samples] for start in starts]), axis=0).astype(file.dtype)


def lazy(times: Times, samples: Samples, parts: np.ndarray, **about) -> nap.TsdFrame:
    """Samples with their times, which are both read only when asked for. parts: start and end of each recording."""
    made = nap.TsdFrame(t=times[[0, -1]], d=np.zeros((2, samples.shape[1]), samples.dtype), time_support=nap.IntervalSet(*parts.T), **about)
    for name, value in (('index', times), ('values', samples)):     # pynapple would want all times in memory
        object.__setattr__(made, name, value)
    return made


# ── The clock ─────────────────────────────────────────────────

def heard(config: dict, names: list[str]) -> dict[str, Probe]:
    """These probes and the ADC with their recordings and the sync pulses in them. Leaves out those that cannot be read."""
    found = {}
    for name in names:
        try:
            probe = Probe(name)
            for path, streams in streams_of(name, config).items():
                probe.fs = streams[0].fs
                probe.load_clock(path)
            if probe.lengths:
                found[name] = probe
        except (OSError, ValueError, LookupError) as exc:
            logger.warning(f'{name}: {exc}')
    return found

def clock(probe, adc) -> np.ndarray:
    """Samples of a probe, or of the ADC, with their seconds of the ADC, as the sync finds them. A recording that cannot be paired is put
    where Open Ephys says that it has begun, or else where the ADC has. That is not exact, but shows what is wrong with its pulses."""
    if adc is None or probe is adc:
        return probe.timeline()
    rows = []
    for i, (source, length) in enumerate(zip(probe.sources, probe.lengths)):
        try:
            if probe.sources != adc.sources:
                raise ValueError('The ADC has other recordings')
            found = probe.pair_to(adc, i)
        except (ValueError, IndexError) as exc:
            logger.warning(f'{probe.name}: {exc}')
            found = roughly(probe, adc, i)
        rows.append(np.column_stack([found[:, 0] + probe.periods()[0][i, 0], found[:, 1]]))
    return np.concatenate(rows)

def roughly(probe, adc, i: int) -> np.ndarray:
    same = [j for j, source in enumerate(adc.sources) if source == probe.sources[i]]
    nth = probe.sources[:i].count(probe.sources[i])
    if nth >= len(same):
        raise LookupError(f'{Path(probe.sources[i]).name} has no ADC')
    j, last = same[nth], len(adc.lengths) - 1
    (first, end), length = adc.periods()[1][j], probe.lengths[i] - 1
    begins = first + (probe.starts[i] - adc.starts[j] if min(probe.starts[i], adc.starts[j]) >= 0 else 0)
    rate = probe.seconds[i] / probe.lengths[i]
    low, high = first if j else -np.inf, end - 1 / adc.fs if j < last else np.inf       # no time between two recordings, as in the sync
    at = np.unique(np.clip([0, (low - begins) / rate, (high - begins) / rate, length], 0, length))
    return np.column_stack([at, np.clip(begins + at * rate, low, high)])


# ── What viz shows ────────────────────────────────────────────

def files_of(name: str, config: dict) -> list[np.ndarray]:
    """The samples of a probe: joined, or else from the sessions."""
    folder = config['local_output'] / name / 'concat'
    streams = [stream for found in streams_of(name, config).values() for stream in found]
    channels = len(streams[0].channels)
    if is_joined(folder) and (folder / 'traces_cached_seg0.raw').stat().st_size == sum(one.samples * len(one.channels) * 2 for one in streams):
        whole = np.memmap(folder / 'traces_cached_seg0.raw', '<i2', 'r').reshape(-1, channels)
        return np.split(whole, np.cumsum([one.samples for one in streams])[:-1])
    return [np.memmap(one.folder / 'continuous.dat', '<i2', 'r', shape=(one.samples, one.in_file))[:, :len(one.channels)] for one in streams]

def frame(probe, rows: np.ndarray, config: dict, most: int | None = None, **about) -> nap.TsdFrame:
    """All samples of a probe, or so few of them that there are at most so many. rows: its clock."""
    every = 1 if most is None else max(-(-sum(probe.lengths) // most), 1)
    samples = Samples(files_of(probe.name, config), every, level=probe.name != ADC)
    times, whole = Times(rows / [every, 1], len(samples)), Times(rows, sum(probe.lengths))
    return lazy(times, samples, np.column_stack([whole[probe.periods()[0][:, 0]], whole[probe.periods()[0][:, 1] - 1]]), **about)

def lines(edges: dict[str, tuple[np.ndarray, np.ndarray]], start: float, stop: float):
    """The sync line of each probe and of the ADC, low or high, as on a scope. One below the other, the same pulses stand in a column.
    edges: for each, the times at which it changes, and whether it goes up there."""
    changes = np.unique(np.concatenate([[start, stop], *(at for at, _ in edges.values())]))
    levels = np.zeros((2 * len(changes), len(edges)), 'float32')
    for column, (at, up) in zip(levels.T, edges.values()):
        if len(at):
            for row, side in enumerate(('left', 'right')):      # just before and just after each change
                last = at.searchsorted(changes, side) - 1
                column[row::2] = np.where(last >= 0, up[last], ~up[0])
    return nap.TsdFrame(t=np.repeat(changes, 2), d=levels, columns=[*edges])

def edges(probe, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """When the sync line of a probe changes, in seconds of the ADC, and whether it goes up."""
    at = np.concatenate([at + start for (at, _), start in zip(probe.pulses, probe.periods()[0][:, 0])])
    return np.interp(at, *rows.T), np.concatenate([up for _, up in probe.pulses]).astype(bool)
