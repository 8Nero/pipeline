"""Turns the result files into what the page draws: numbers, SVG paths for viewBox="0 0 1000 100", or the bytes of a PNG.

Everything goes across the page in seconds of the ADC, with all recordings joined. Files are read as a whole or a piece at a
time, and closed at once: on Windows, the pipeline cannot replace a file that is still open here.
"""
import json
import shutil
import struct
import zlib
from functools import cache
from pathlib import Path

import numpy as np

from ..probe import Stream, streams_in
from ..utils import ADC, files_in


# ── Lines and dots ────────────────────────────────────────────

def xy(points: np.ndarray, across: tuple, up: tuple) -> list[str]:
    """Points as text for a path. across and up: what the edges of the plot stand for, left and right, bottom and top."""
    x = (points[:, 0] - across[0]) / (across[1] - across[0]) * 1000
    y = 100 - (points[:, 1] - up[0]) / (up[1] - up[0]) * 100
    return [f'{a:.1f} {b:.1f}' for a, b in zip(x.tolist(), y.tolist())]

def line(points: np.ndarray, across: tuple, up: tuple) -> str:
    return 'M' + ' '.join(xy(points, across, up)) if len(points) else ''

def dots(points: np.ndarray, across: tuple, up: tuple) -> str:
    """Needs stroke-linecap: round, then every dot is as large as the line is wide."""
    return ''.join(f'M{at}h0' for at in xy(points, across, up))

def square(times: np.ndarray, high: np.ndarray, before: bool, across: tuple) -> str:
    """A line that is low or high. high: what it is from each of these times on."""
    x = (times - across[0]) / (across[1] - across[0]) * 1000
    steps = ''.join(f'H{at:.1f}V{8 if up else 92}' for at, up in zip(x.tolist(), high.tolist()))
    return f'M0 {8 if before else 92}{steps}H1000'

def thin(points: np.ndarray, most: int = 400) -> np.ndarray:
    """Fewer points that look the same: the lowest and the highest of every short stretch, so no peak gets lost."""
    if len(points) <= most:
        return points
    size = -(-len(points) // (most // 2 - 1))
    stretches = np.pad(points[:, 1], (0, -len(points) % size), 'edge').reshape(-1, size)
    start = np.arange(len(stretches)) * size
    return points[np.unique(np.r_[0, start + stretches.argmin(axis=1), start + stretches.argmax(axis=1), len(points) - 1])]

def round_up(value: float) -> float:
    """The next round number, for a scale."""
    if not 0 < value < np.inf:
        return 1.0
    size = 10 ** np.floor(np.log10(value))
    return float(next(n * size for n in (1, 1.5, 2, 3, 5, 7, 10) if n * size >= value * (1 - 1e-9)))


# ── Recordings ────────────────────────────────────────────────

def periods(adc_folder: Path, lengths: list[int]) -> np.ndarray:
    """Every recording as a row: number of its session, start, end. From the sync of the ADC, which counts time in the same way
    as the sync map of every probe. lengths: samples of the ADC in each session, from its status file."""
    samples, times = np.load(adc_folder / 'periods_samples.npy'), np.load(adc_folder / 'periods_timestamps.npy')
    return np.column_stack([np.searchsorted(np.cumsum(lengths), samples.mean(axis=1)), times])

def by_recording(pulses: np.ndarray, periods: np.ndarray) -> list[np.ndarray]:
    """The rows of a sync map, or anything else with ADC times in its last column, for each recording."""
    return np.split(pulses, np.searchsorted(pulses[:, -1], periods[1:, 1]))

def by_session(draw, pieces: list[np.ndarray], periods: np.ndarray, up: tuple) -> list[str]:
    """One path for each session, drawn with line or dots. A session can hold several recordings."""
    paths = []
    for session in np.unique(periods[:, 0]):
        mine = np.flatnonzero(periods[:, 0] == session)
        across = periods[mine[0], 1], periods[mine[-1], 2]
        paths.append(''.join(draw(pieces[i], across, up) for i in mine))
    return paths


# ── Sync ──────────────────────────────────────────────────────

def drift(sync_map: np.ndarray, periods: np.ndarray) -> list[np.ndarray]:
    """How far the clock of a probe runs away from the ADC, as in sync_drift.png: seconds and ms, for each recording."""
    pieces = []
    for probe, adc in (pulses.T for pulses in by_recording(sync_map, periods)):
        off = (probe - adc) * 1e3
        pieces.append(np.column_stack([adc, off - np.median(off)]) if len(off) else np.empty((0, 2)))
    return pieces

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

def worst(piece: np.ndarray, seconds: float = 20) -> np.ndarray:
    """The largest miss of every 20 seconds, without its sign."""
    if not len(piece):
        return piece
    stretch, size = (piece[:, 0] - piece[0, 0]) // seconds, np.abs(piece[:, 1])
    order = np.lexsort((size, stretch))
    last = order[np.flatnonzero(np.diff(stretch[order], append=np.inf))]
    return np.column_stack([piece[last, 0], size[last]])

def histogram(pieces: list[np.ndarray], bars: int = 14, least: float = 70) -> tuple[list[int], float]:
    """How many pulses land where, from -limit to +limit µs. Returns the bars and the limit."""
    off = np.concatenate([piece[:, 1] for piece in pieces])
    limit = max(least, round_up(largest(pieces)))
    return np.histogram(off, bars, (-limit, limit))[0].tolist(), limit


# ── Spikes ────────────────────────────────────────────────────

def length_of(file: Path) -> int:
    """How many numbers are in a .npy file. Reads only its first line."""
    with open(file, 'rb') as opened:
        np.lib.format.read_magic(opened)
        return np.lib.format.read_array_header_1_0(opened)[0][0]

def png(alpha: np.ndarray) -> bytes:
    """A picture of one byte for each pixel, black, from clear (0) to solid (255). For a CSS mask, which gives it its colour."""
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    height, width = alpha.shape
    rows = np.insert(alpha.astype('uint8'), 0, 0, axis=1).tobytes()       # every row begins with a 0: not filtered
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>2I5B', width, height, 8, 3, 0, 0, 0))
            + chunk(b'PLTE', bytes(768)) + chunk(b'tRNS', bytes(range(256)))
            + chunk(b'IDAT', zlib.compress(rows, 6)) + chunk(b'IEND', b''))

def cloud(results: list[Path], samples: int, width: int = 1200, height: int = 110) -> bytes:
    """All spikes of a probe as a PNG, time across and depth up. results: the folder of the sort, or one for each shank.
    samples: length of the joined recording. The more spikes in a pixel, the more solid it is."""
    depths = np.concatenate([np.load(folder / 'channel_positions.npy')[:, 1] for folder in results])
    top, bottom = depths.max() + 7.5, depths.min() - 7.5        # half a row more, or the outer rows would be cut
    spikes = [(np.load(folder / 'spike_times.npy').ravel(), np.load(folder / 'spike_positions.npy')) for folder in results]
    if sum(len(times) for times, _ in spikes) < 3 * width * height:
        width, height = width // 2, height // 2     # few spikes need larger dots
    count = np.zeros(width * height, int)
    for times, positions in spikes:
        for i in range(0, len(times), 1_000_000):   # a million at a time needs little memory and lets other threads work
            x = times[i:i + 1_000_000].astype(int) * width // samples
            y = (top - np.nan_to_num(positions[i:i + 1_000_000, 1])) / (top - bottom) * height
            count += np.bincount(np.clip(y, 0, height - 1).astype(int) * width + np.clip(x, 0, width - 1), minlength=count.size)
    usual = np.median(count[count > 0]) if count.any() else 1       # not the mean, or one fast unit would make all others pale
    return png(255 * (1 - np.exp(-0.7 * count / usual)).reshape(height, width))

def part(start: float, stop: float) -> str:
    """The CSS mask-position / mask-size with which a box shows only this part of a picture, from 0 (left) to 1 (right)."""
    size = stop - start
    return f'{start / (1 - size) * 100 if size < 0.999999 else 0:.4f}% 0 / {100 / size:.4f}% 100%'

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

def units(results: list[Path]) -> list[dict]:
    """The units of a probe, each with its place on it in µm. Noise is not a unit. results: as in cloud()."""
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

def tissue(folder: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """How far the tissue moved along the probe during a sort: seconds, and µm with a column for each part of the probe.
    None if the sort did not correct drift."""
    ops = np.load(folder / 'ops.npy', allow_pickle=True).item()
    if ops.get('dshift') is None:
        return None
    return (np.arange(len(ops['dshift'])) + 0.5) * ops['batch_size'] / ops['fs'], ops['dshift']


# ── The probe ─────────────────────────────────────────────────

def read_probe(concat_dir: Path) -> dict:
    """The probe of a joined recording. The same as get_probe().to_dict() of a raw one."""
    file = next(concat_dir.glob('probe*.json'))     # probe.json, since SpikeInterface 0.106 probegroup.json
    return json.loads(file.read_text(encoding='utf-8'))['probes'][0]

def probe_map(probe: dict, units: list[dict] = ()) -> dict:
    """The contacts of a probe and its units, for viewBox="0 0 240 298": four shanks next to each other, 64 apart.
    The contacts are one line for each, so give their path the stroke-width that comes along."""
    places = np.asarray(probe['contact_positions'], float)
    shanks = np.array([int(k or 0) for k in probe.get('shank_ids', [''] * len(places))])
    contour = np.asarray(probe['probe_planar_contour'])
    tips = max(int((contour[:, 1] == contour[:, 1].min()).sum()), shanks.max() + 1)     # also the shanks without contacts in use

    rows, base = np.unique(places[:, 1]), 274
    row = np.diff(rows).min() if len(rows) > 1 else 15
    scale = 270 / (rows[-1] - rows[0] + row)
    thick = max(1.7, row * scale - 1.1)
    height = lambda y: base - (y - rows[0] + row / 2) * scale

    contacts, middle = [], {}
    for k in np.unique(shanks):
        columns = np.unique(places[shanks == k, 0])
        wide = 42 / len(columns)
        left = k * 64 + 4 + np.searchsorted(columns, places[shanks == k, 0]) * wide
        contacts += [f'M{x:g} {y:.1f}h{wide - 2:g}' for x, y in zip(left, height(places[shanks == k, 1]))]
        middle[k] = columns, k * 64 + 3 + (np.arange(len(columns)) + 0.5) * wide

    circle = lambda x, y, r: f'M{x:.1f} {y - r:.1f}a{r} {r} 0 1 1-.01 0z'
    drawn = {True: [], False: []}
    for unit in units:
        across = np.interp(unit['x'], *middle[unit['shank']])
        drawn[unit['good']].append(circle(across, height(unit['y']), 3.4 if unit['good'] else 2.2))
    step = next(n for n in (50, 100, 250, 500, 1000, 2500, 5000, 10000) if (rows[-1] - rows[0]) / n <= 4)
    marks = np.arange(np.ceil(rows[0] / step), rows[-1] // step + 1) * step
    return {'shanks': ''.join(f'M{k * 64} 4h48v{base}l-24 18l-24-18z' for k in range(tips)), 'contacts': ''.join(contacts),
            'thick': round(float(thick), 2), 'good': ''.join(drawn[True]), 'others': ''.join(drawn[False]),
            'marks': [(int(y), round(float(298 - height(y)) / 2.98, 1)) for y in marks.tolist()]}       # µm, % from below


# ── A moment in the raw recordings ────────────────────────────

def raw_recordings(sessions: list, name: str = ADC) -> list[tuple[int, Stream]]:
    """All recordings of a probe, or of the ADC, each with the number of its session."""
    return [(number, stream) for number, session in enumerate(sessions) for stream in streams_in(session).get(name, [])]

def stream(recording: Path, name: str) -> Stream | None:
    """A probe, or the ADC, in the folder of one recording. None if it is not in there."""
    return next((stream for stream in streams_in(str(recording.parents[2])).get(name, []) if stream.recording == recording), None)

def piece_of(file: Path, start: int, stop: int) -> np.ndarray:
    """A few numbers from a long .npy file, without reading the rest. Below 0 counts from the end, as in a list."""
    with open(file, 'rb') as f:
        version = np.lib.format.read_magic(f)
        (length,), _, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        start, stop, _ = slice(start, stop).indices(length)
        f.seek(start * dtype.itemsize, 1)
        return np.fromfile(f, dtype, max(stop - start, 0))

@cache
def first_and_last(stream_folder: Path, samples: int) -> tuple[float, float]:
    """The times of the first and the last sample. samples: a recording that has grown is read again."""
    file = stream_folder / 'timestamps.npy'
    return float(piece_of(file, 0, 1)[0]), float(piece_of(file, samples - 1, samples)[0])

def raw_periods(sessions: list, name: str = ADC) -> np.ndarray:
    """The same as periods(), for a probe too and before any sync. Reads only the first and the last time of each recording."""
    rows, offset, step = [], 0.0, None
    for number, found in raw_recordings(sessions, name):
        step = step or 1 / found.fs
        first, last = first_and_last(found.folder, found.samples)
        length = last - first + step
        rows.append((number, offset, offset + length))
        offset += length
    return np.array(rows, float).reshape(-1, 3)

def raw_place(sessions: list, moment: float) -> tuple[Path, float]:
    """The recording in which a moment is, and when this recording starts."""
    starts = raw_periods(sessions)[:, 1]
    i = max(np.searchsorted(starts, moment, 'right') - 1, 0)
    return raw_recordings(sessions)[i][1].recording, starts[i]

def raw_pulses(recording: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """All sync pulses of a probe or the ADC in one recording: seconds since its start, and whether the line goes up."""
    found = stream(recording, name)
    folder = next((recording / 'events' / found.folder.name).glob('TTL*'), None)
    if folder is None:
        return np.empty(0), np.empty(0, bool)
    times = np.load(folder / 'timestamps.npy') - first_and_last(found.folder, found.samples)[0]
    return times, np.load(folder / 'states.npy') > 0

def on_adc(times: np.ndarray, pulses: np.ndarray, missed: np.ndarray) -> np.ndarray:
    """Joined times of a probe as times of the ADC, but every pulse where its neighbours put it, or all of them would be
    exactly right. pulses, missed: what by_recording() and misses() give for this recording."""
    probe, adc = pulses.T
    off = adc - probe
    off[1:-1] += missed[:, 1] * 1e-6
    return times + np.interp(times, probe, off)

def sync_line(sessions: list, name: str, moment: float, width: float, sync_map: np.ndarray | None = None) -> tuple:
    """The sync pulses of a probe or the ADC around a moment, as a path, and by how many µs the nearest pulse misses. Without a
    sync map there is no number, and the probe is drawn as if it had started together with the ADC."""
    place, start = raw_place(sessions, moment)
    folders = [found.recording for _, found in raw_recordings(sessions, name)]
    if place not in folders:
        return '', None
    i, miss = folders.index(place), None
    times, high = raw_pulses(place, name)
    if sync_map is None:
        times = times + start
    else:
        periods = raw_periods(sessions)
        missed = misses(sync_map, periods)[i]
        times = on_adc(times + raw_periods(sessions, name)[i, 1], by_recording(sync_map, periods)[i], missed)
        here = missed[np.abs(missed[:, 0] - moment) < 1e-3, 1]
        miss = float(here[0]) if len(here) else None
    across = moment - width / 2, moment + width / 2
    first, last = np.searchsorted(times, across)
    before = high[first - 1] if first else not high[0] if len(high) else False
    return square(times[first:last], high[first:last], before, across), miss

def raw_inputs(recording: Path, start: float, stop: float, name: str = ADC) -> tuple[np.ndarray, np.ndarray]:
    """All inputs of the ADC between two moments, in seconds since the start of the recording. Returns the seconds and the
    volts, with a column for each input."""
    found = stream(recording, name)
    file, count = found.folder / 'timestamps.npy', found.in_file
    zero, end = first_and_last(found.folder, found.samples)
    rate = (found.samples - 1) / (end - zero)
    first, last = max(int(start * rate) - 1, 0), min(int(stop * rate) + 3, found.samples)
    traces = np.fromfile(found.folder / 'continuous.dat', 'int16', max(last - first, 0) * count, offset=first * count * 2)
    traces = traces.reshape(-1, count)[:, :len(found.channels)]
    volts = traces * np.array([channel['bit_volts'] for channel in found.channels], 'float32')
    return piece_of(file, first, last)[:len(volts)] - zero, volts

def signals(seconds: np.ndarray, volts: np.ndarray, across: tuple, most: int = 400, least: float = 1.0) -> list[str]:
    """One path for each input. An input that moves by less than 1 V stays small, or noise would look like a signal."""
    paths = []
    for trace in volts.T:
        middle, half = (trace.max() + trace.min()) / 2, max(np.ptp(trace), least) / 2 / 0.84
        paths.append(line(thin(np.column_stack([seconds, trace]), most), across, (middle - half, middle + half)))
    return paths


# ── The disk ──────────────────────────────────────────────────

def sizes(folder: Path) -> dict[str, int]:
    """Bytes of everything directly in a folder, the largest first."""
    found = {}
    for file in files_in(folder):
        try:
            part = file.relative_to(folder).parts[0]
            found[part] = found.get(part, 0) + file.stat().st_size
        except FileNotFoundError:       # a running job has just renamed it
            pass
    return dict(sorted(found.items(), key=lambda item: -item[1]))

def free(folder: Path) -> int:
    """Bytes that are free where this folder is, or will be."""
    return shutil.disk_usage(next((place for place in (folder, *folder.parents) if place.exists()), folder)).free
