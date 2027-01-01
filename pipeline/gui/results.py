"""Turns the result files into the numbers that the page draws: how good a sync is, where the units and contacts of a probe are, when the
units fire, and what the spikes of one unit look like.

Files are read as a whole or a piece at a time, and closed at once: on Windows, the pipeline cannot replace a file that is still
open here.
"""
import json
import re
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

def spread(sync_map: np.ndarray, periods: np.ndarray, columns: int = 41) -> list[dict]:
    """How the pulses of each recording land, for a picture without time.
        pulses      how many were compared
        gains       milliseconds that the clock of the probe gains on the ADC in an hour. None if the recording is too short to tell
        worst       [µs, seconds since the start of the recording, seconds since the start of all] of the one that is farthest off. None
                    without pulses
        limit       µs at the edge of the picture, the same for all recordings
        counts      pulses in each column from -limit to limit
        outside     [before, after] the picture"""
    missed = misses(sync_map, periods)
    everything = np.concatenate([np.abs(piece[:, 1]) for piece in missed])
    limit = next(size for size in (50, 100, 200, 500, 1000) if size >= 1000 or not len(everything) or np.quantile(everything, .99) <= size)
    found = []
    for piece, pulses, (_, start, _) in zip(missed, by_recording(sync_map, periods), periods):
        by = piece[:, 1]
        far = piece[np.abs(by).argmax()] if len(piece) else None
        ours, adc = np.ptp(pulses, axis=0) if len(pulses) else (0, 0)
        found.append({'pulses': len(piece), 'gains': float((ours / adc - 1) * 3.6e6) if adc >= 300 else None,       # a pulse is only known to a sample
                      'limit': limit,
                      'worst': None if far is None else [float(far[1]), float(far[0] - start), float(far[0])],
                      'counts': np.histogram(by, columns, (-limit, limit))[0].tolist(), 'outside': [int((by < -limit).sum()), int((by > limit).sum())]})
    return found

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

def rate_of(folder: Path) -> float:
    """Samples per second of a sort."""
    return float(re.search(r'sample_rate\s*=\s*([\d.]+)', (folder / 'params.py').read_text(encoding='utf-8'))[1])

def replay(results: list[Path], lengths: list[int], bins: int | None = None) -> dict:
    """How much every unit fires from the beginning to the end, and how the tissue moves. lengths: samples of the probe in each recording.
        seconds     how long each recording is
        bins        pieces of each recording, all about as long
        rates       {"0 12": one digit for each piece} by the number of the folder and of the unit. 9 is as much as this unit ever fires,
                    apart from its highest 5 %
        moves       for each folder {at: heights in µm, by: [µm for each of the heights] for each piece}, or None. Above 0 is towards
                    the base of the probe"""
    there = [folder for folder in results if (folder / 'spike_clusters.npy').exists()]      # a shank can be without a sort
    fs, lengths = rate_of(there[0]), np.asarray(lengths, float)
    bins = bins or int(np.clip(lengths.sum() / fs, 400, 3000))      # one for each second, if they are not too many
    parts = np.maximum(np.rint(bins * lengths / lengths.sum()), 1).astype(int)
    starts, first = np.cumsum([0, *lengths[:-1]]), np.cumsum([0, *parts[:-1]])
    rates, moves = {}, []
    for i, folder in enumerate(results):
        if folder not in there:
            moves.append(None)
            continue
        times, clusters = (np.load(folder / f'spike_{name}.npy').ravel() for name in ('times', 'clusters'))
        if len(times):
            where = np.clip(np.searchsorted(starts, times, 'right') - 1, 0, None)
            piece = first[where] + np.clip(((times - starts[where]) / lengths[where] * parts[where]).astype(int), 0, parts[where] - 1)
            count = np.bincount(clusters * parts.sum() + piece, minlength=(clusters.max() + 1) * parts.sum()).reshape(-1, parts.sum())
            numbers = np.flatnonzero(count.any(axis=1))
            most = np.maximum(np.quantile(count[numbers], .95, axis=1), 1)
            digits = np.clip(np.rint(9 * count[numbers] / most[:, None]), 0, 9).astype('uint8') + ord('0')
            rates |= {f'{i} {number}': row.tobytes().decode() for number, row in zip(numbers.tolist(), digits)}
        middle = np.concatenate([start + (np.arange(n) + .5) * length / n for start, length, n in zip(starts, lengths, parts)])
        moves.append(tissue(folder, middle))
    return {'seconds': (lengths / fs).round(2).tolist(), 'bins': parts.tolist(), 'rates': rates, 'moves': moves}

def tissue(folder: Path, samples: np.ndarray) -> dict | None:
    """Where the tissue was at these samples, against where the sort has put it. Kilosort takes what was at y - dshift and calls it y, so
    a unit really was at y - dshift. None if the sort did not correct drift."""
    ops = np.load(folder / 'ops.npy', allow_pickle=True).item()
    if ops.get('dshift') is None:
        return None
    shifts = np.asarray(ops['dshift'], float)
    batch = np.clip(samples // ops['batch_size'], 0, len(shifts) - 1).astype(int)
    return {'at': np.ravel(ops.get('yblk', [0.0]))[:shifts.shape[1]].tolist(), 'by': (-shifts[batch]).round(1).tolist()}

BEFORE, AFTER = .001, .002      # s. What to show around a spike
AROUND = 12                     # contacts

def unit(folder: Path, number: int, concat: Path | None, contacts: np.ndarray) -> dict:
    """What the spikes of a unit look like. concat: the joined recording, None if it is not there. contacts: see geometry().
        spikes, seconds
        early       how many of its spikes come less than 2 ms after the one before, as a part of all
        lags        how many pairs of its spikes are 0 to 1 ms apart, 1 to 2 ms and so on, up to 50 ms
        sizes       for every contact how large the mean of up to 300 spikes is in µV, from its lowest to its highest point. Or None
        waves       {contact: that mean} for the contacts that are around the largest one
        fs          samples per second of it"""
    fs, times = rate_of(folder), np.load(folder / 'spike_times.npy').ravel()
    last = int(times.max(initial=0))
    times = np.sort(times[np.load(folder / 'spike_clusters.npy').ravel() == number])
    lags, step = np.zeros(50, int), 1
    while step < len(times):
        apart = (times[step:] - times[:-step]) / fs * 1000
        if not (apart < 50).any():
            break
        lags += np.histogram(apart, 50, (0, 50))[0]
        step += 1
    seen = wave(concat, times, fs) if concat and len(times) else None
    sizes = np.zeros(len(contacts)) if seen is None else np.ptp(seen, axis=0)
    away = np.where(contacts[:, 2] == contacts[sizes.argmax(), 2], np.hypot(*(contacts - contacts[sizes.argmax()]).T[:2]), np.inf)
    near = [int(i) for i in np.argsort(away, kind='stable')[:AROUND] if away[i] < np.inf]
    return {'spikes': len(times), 'seconds': last / fs, 'early': float((np.diff(times) < .002 * fs).sum() / max(len(times), 1)), 'lags': lags.tolist(),
            'fs': fs, 'sizes': None if seen is None else sizes.round(1).tolist(), 'waves': {} if seen is None else {i: seen[:, i].round(1).tolist() for i in near}}

def wave(concat: Path, times: np.ndarray, fs: float, most: int = 300) -> np.ndarray:
    """The mean waveform of these spikes on every contact in µV, from the joined recording: samples × contacts. What all contacts have
    in common is taken out of each sample, and what was there just before the spike."""
    about = json.loads((concat / 'binary.json').read_text(encoding='utf-8'))['kwargs']
    channels, before, after = about['num_channels'], round(BEFORE * fs), round(AFTER * fs)
    file = concat / 'traces_cached_seg0.raw'
    samples = file.stat().st_size // 2 // channels
    times = times[(times >= before) & (times + after <= samples)]
    total = np.zeros((before + after, channels))
    chosen = times[np.linspace(0, len(times) - 1, min(len(times), most)).astype(int)] if len(times) else times
    with open(file, 'rb') as joined:
        for time in chosen.tolist():
            joined.seek((time - before) * channels * 2)
            piece = np.frombuffer(joined.read((before + after) * channels * 2), '<i2').reshape(-1, channels).astype(float)
            total += piece - np.median(piece, axis=1, keepdims=True)
    total = total / max(len(chosen), 1) * np.ravel(about.get('gain_to_uV') or 1.0)
    return total - total[:before // 2].mean(axis=0)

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
