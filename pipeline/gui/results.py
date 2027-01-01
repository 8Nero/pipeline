"""Turns the result files into the numbers that the page draws: how good a sync is, and where the units and contacts of a probe are.

Files are read as a whole or a piece at a time, and closed at once: on Windows, the pipeline cannot replace a file that is still
open here.
"""
import json
import shutil
from functools import cache
from pathlib import Path

import numpy as np

from ..probe import Stream, pulses_in, streams_in, true_length
from ..utils import ADC


# ── Recordings ────────────────────────────────────────────────

def periods(adc_folder: Path, lengths: list[int]) -> np.ndarray:
    """Every recording as a row: number of its session, start, end. From the sync of the ADC, which counts time in the same way
    as the sync map of every probe. lengths: samples of the ADC in each session, from its status file."""
    samples, times = np.load(adc_folder / 'periods_samples.npy'), np.load(adc_folder / 'periods_timestamps.npy')
    return np.column_stack([np.searchsorted(np.cumsum(lengths), samples.mean(axis=1)), times])

def by_recording(sync_map: np.ndarray, periods: np.ndarray) -> list[np.ndarray]:
    """The pulses in a sync map, for each recording."""
    return pulses_in(sync_map, periods[:, 1:])

# ── Sync ──────────────────────────────────────────────────────

def misses(sync_map: np.ndarray, periods: np.ndarray) -> list[np.ndarray]:
    """How far every pulse lands from the straight line between its two neighbours: seconds and µs, for each recording.
    Above 0 is too late. The first and the last pulse of a recording have only one neighbour, so they are left out."""
    pieces = []
    for probe, adc in (pulses.T for pulses in by_recording(sync_map, periods)):
        part = (probe[1:-1] - probe[:-2]) / (probe[2:] - probe[:-2])
        pieces.append(np.column_stack([adc[1:-1], (adc[:-2] + part * (adc[2:] - adc[:-2]) - adc[1:-1]) * 1e6]))
    return pieces

def largest(pieces: list[np.ndarray]) -> float:
    """The number farthest from 0, without its sign."""
    return max((float(np.abs(piece[:, 1]).max()) for piece in pieces if len(piece)), default=0.0)

# ── Spikes ────────────────────────────────────────────────────

def median_of_each(group: np.ndarray, values: np.ndarray, step: float = 2) -> np.ndarray:
    """The median of the values in every group, to the nearest step. It counts and does not sort, so 10 million are fast."""
    low = values.min()
    bins = int((values.max() - low) / step) + 2
    place = group * bins + ((values - low) / step + 0.5).astype(int)
    count = np.bincount(place, minlength=(group.max() + 1) * bins).reshape(-1, bins).cumsum(axis=1)
    return low + step * (2 * count >= count[:, -1:]).argmax(axis=1)

def words(folder: Path) -> dict[int, str]:
    """What each cluster is called: good, mua or noise. Your word in phy counts more than Kilosort's. phy only writes down the
    clusters that you have given a word."""
    found = {}
    for file in (folder / 'cluster_KSLabel.tsv', folder / 'cluster_group.tsv'):
        for row in file.read_text(encoding='utf-8').splitlines()[1:] if file.exists() else []:
            number, _, word = row.partition('\t')
            if word and word != 'unsorted':
                found[int(number)] = word
    return found

def good_units(folder: Path) -> int:
    """How many units are good, for the list of sessions. Reads the spikes only if someone has worked on the sort in phy: merged
    clusters are gone then, but Kilosort's word for them is still there."""
    word, rows = words(folder), lambda name: (folder / name).read_text(encoding='utf-8').splitlines()[1:] if (folder / name).exists() else None
    good = [number for number, said in word.items() if said == 'good']
    if rows('cluster_group.tsv') not in (None, rows('cluster_KSLabel.tsv')):
        good = np.intersect1d(good, np.flatnonzero(np.bincount(np.load(folder / 'spike_clusters.npy').ravel())))
    return len(good)

def units(results: list[Path]) -> list[dict]:
    """The units of a probe, each with its place on it in µm. Noise is not a unit. results: the folder of the sort, or one for each shank."""
    found = []
    for folder in results:
        clusters = np.load(folder / 'spike_clusters.npy').ravel()
        positions = np.nan_to_num(np.load(folder / 'spike_positions.npy'), copy=False)
        if not len(clusters):
            continue
        count = np.bincount(clusters)
        numbers = np.flatnonzero(count)             # after merging in phy, some numbers are gone
        group = np.zeros(len(count), int)
        group[numbers] = range(len(numbers))
        x, y = (median_of_each(group[clusters], positions[:, i]) for i in (0, 1))
        contacts, shanks = np.load(folder / 'channel_positions.npy'), np.load(folder / 'channel_shanks.npy')
        word = words(folder)
        for number, a, b in zip(numbers.tolist(), x.tolist(), y.tolist()):
            if word.get(number) != 'noise':
                shank = int(shanks[np.abs(contacts[:, 0] - a).argmin()])
                found.append({'folder': folder.name, 'id': number, 'good': word.get(number) == 'good',
                              'spikes': int(count[number]), 'x': a, 'y': b, 'shank': shank})
    return found

# ── The probe ─────────────────────────────────────────────────

def read_probe(concat_dir: Path) -> dict:
    """The probe of a joined recording. The same as get_probe().to_dict() of a raw one."""
    file = next(concat_dir.glob('probe*.json'))     # probe.json, since SpikeInterface 0.106 probegroup.json
    return json.loads(file.read_text(encoding='utf-8'))['probes'][0]

def geometry(probe: dict) -> dict:
    """What page.js needs to draw a probe, all in µm.
        contacts    [x from the left edge of its shank, height above the tip, shank]
        shanks      how many the probe has, also those without contacts in use
        wide        how wide a shank is
        left        where each shank begins, to find the place of a unit on it"""
    places = np.asarray(probe['contact_positions'], float)
    shanks = np.array([int(k or 0) for k in probe.get('shank_ids', [''] * len(places))])
    contour = np.asarray(probe['probe_planar_contour'], float)
    tip = contour[:, 1].min()
    tips = np.unique(contour[contour[:, 1] == tip, 0])
    if len(tips) > shanks.max():
        wide = float(np.ptp(contour[:, 0]) - np.ptp(tips))      # all have the same width
        left = tips - wide / 2
    else:           # the outline does not tell, so every shank begins at its first contact
        left = np.array([places[shanks == k, 0].min(initial=np.inf) for k in range(shanks.max() + 1)]) - 20
        wide = max(float(np.ptp(places[shanks == k, 0])) for k in np.unique(shanks)) + 40
    contacts = np.column_stack([places[:, 0] - left[shanks], places[:, 1] - tip, shanks])
    return {'contacts': contacts.round(1).tolist(), 'shanks': len(left), 'wide': round(wide, 1), 'left': left.tolist(), 'tip': float(tip)}


# ── The raw recordings ────────────────────────────────────────

def raw_recordings(sessions: list, name: str = ADC) -> list[tuple[int, Stream]]:
    """All recordings of a probe, or of the ADC, each with the number of its session."""
    return [(number, stream) for number, session in enumerate(sessions) for stream in streams_in(session).get(name, [])]

def seconds_of(found: Stream) -> float:
    """How long a recording is, in the seconds of the sync map: those of Open Ephys for the ADC, samples for a probe."""
    if found.folder.name.split('.')[-1] != ADC:
        return found.samples / found.fs
    return true_length(*first_and_last(found.folder, found.samples), found.samples, found.fs)

@cache
def first_and_last(stream_folder: Path, samples: int) -> tuple[float, float]:
    """The times of the first and the last sample. samples: a recording that has grown is read again."""
    times = np.lib.format.open_memmap(stream_folder / 'timestamps.npy', mode='r')
    return float(times[:samples][0]), float(times[samples - 1])     # an empty recording gives an IndexError

def raw_periods(sessions: list, name: str = ADC) -> np.ndarray:
    """The same as periods(), before any sync. For a probe, in seconds of its samples."""
    rows, offset = [], 0.0
    for number, found in raw_recordings(sessions, name):
        length = seconds_of(found)
        rows.append((number, offset, offset + length))
        offset += length
    return np.array(rows, float).reshape(-1, 3)

# ── The disk ──────────────────────────────────────────────────

def free(folder: Path) -> int:
    """Bytes that are free where this folder is, or will be."""
    return shutil.disk_usage(next((place for place in (folder, *folder.parents) if place.exists()), folder)).free
