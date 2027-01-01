"""The numbers and pictures of the page. Everything is compared with what the pipeline itself reads or draws."""
import io
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from fake_session import ADC, write_session
from pipeline.gui import plots
from pipeline.operations import load_probe
from pipeline.probe import plot_sync_drift, read_recording, to_adc_time


@pytest.fixture(scope='module')
def three(tmp_path_factory):
    """Three recordings in two sessions: the first one was stopped and started again."""
    folder = tmp_path_factory.mktemp('three')
    for i in range(3):
        write_session(folder / f'part_{i}', probes=['ProbeA'], seconds=(9.0, 6.0, 12.0)[i], seed=i)
    first = folder / 'part_0/Record Node 101/experiment1'
    shutil.move(folder / 'part_1/Record Node 101/experiment1/recording1', first / 'recording2')
    return [str(folder / 'part_0'), str(folder / 'part_2')]


@pytest.fixture(scope='module')
def synced(three, tmp_path_factory):
    """The sync of these recordings, made with the code of the pipeline. Returns its folder and the length of each session."""
    folder, config = tmp_path_factory.mktemp('synced'), {'session_paths': three}
    probe, adc = load_probe('ProbeA', config), load_probe(ADC, config)
    np.save(folder / 'sync_map.npy', probe.sync_to(adc))
    for file, periods in zip(('periods_samples.npy', 'periods_timestamps.npy'), adc.periods()):
        np.save(folder / file, periods)
    return folder, [rec.get_total_samples() for rec in adc.recordings]


def pixels(picture):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(picture)).convert('RGBA'))


def write_sort(folder, times, x, y, clusters, good=(), mua=(), noise=()):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / 'spike_times.npy', np.asarray(times, 'int64'))
    np.save(folder / 'spike_positions.npy', np.column_stack([x, y]).astype('float32'))
    np.save(folder / 'spike_clusters.npy', np.asarray(clusters, 'int32'))
    shank, row, column = np.meshgrid(range(4), range(48), range(2), indexing='ij')
    np.save(folder / 'channel_positions.npy', np.column_stack([shank.ravel() * 250 + column.ravel() * 32, row.ravel() * 15]).astype('float32'))
    np.save(folder / 'channel_shanks.npy', shank.ravel().astype('float32'))
    text = 'cluster_id\tKSLabel\n' + ''.join(f'{c}\t{"good" if c in good else "mua"}\n' for c in sorted({*good, *mua}))
    (folder / 'cluster_KSLabel.tsv').write_text(text)
    (folder / 'cluster_group.tsv').write_text(text)
    return folder


# ── Sync ──────────────────────────────────────────────────────

def test_every_pulse_belongs_to_its_recording(three, synced):
    folder, lengths = synced
    periods = plots.periods(folder, lengths)
    assert periods[:, 0].tolist() == [0, 0, 1]
    raw = plots.raw_periods(three)
    assert np.array_equal(periods[:, 1], raw[:, 1]) and np.allclose(periods, raw, atol=1e-9)    # the same without any sync
    pieces = plots.by_recording(np.load(folder / 'sync_map.npy'), periods)
    probe, adc = load_probe('ProbeA', {'session_paths': three}), load_probe(ADC, {'session_paths': three})
    assert [len(piece) for piece in pieces] == [min(len(a), len(b)) for (a, _), (b, _) in zip(probe.pulses, adc.pulses)]

def test_drift_is_the_one_of_the_pipeline(three, synced):
    folder, lengths = synced
    config = {'session_paths': three}
    drift = plots.drift(np.load(folder / 'sync_map.npy'), plots.periods(folder, lengths))
    figure, _ = plot_sync_drift(load_probe('ProbeA', config), load_probe(ADC, config), dpi=20)
    assert len(drift) == 3
    for mine, axes in zip(drift, figure.axes):
        assert np.allclose(mine[:, 1], axes.lines[0].get_ydata()) and plots.largest([mine]) < .1        # the steady part is off

def test_a_miss_is_what_it_says():
    adc = np.cumsum([.1, .5, .4, .3, .5, .4, .3, .5, .4, .3])
    pulses = np.column_stack([adc * (1 + 20e-6), adc])      # 20 ppm faster is no miss
    pulses = np.vstack([[0, 0], pulses, [4, 4]])            # the first and the last sample are no pulses
    periods = np.array([[0, 0, 2.0], [1, 2.0, 4.0]])
    assert plots.largest(plots.misses(pulses, periods)) < 1e-6
    pulses[3, 1] -= 50e-6                                    # the ADC hears one pulse 50 µs early, so the probe is late
    missed = plots.misses(pulses, periods)
    assert missed[0][1] == pytest.approx([adc[2] - 50e-6, 50], abs=1e-3)
    assert plots.largest(missed) == pytest.approx(50, abs=1e-3)
    counts, limit = plots.histogram(missed)
    assert (sum(counts), limit) == (sum(map(len, missed)), 70)
    assert plots.worst(missed[0])[:, 1].tolist() == [plots.largest(missed)]

def test_no_miss_across_the_border_of_two_recordings(synced):
    folder, lengths = synced
    missed = plots.misses(np.load(folder / 'sync_map.npy'), plots.periods(folder, lengths))
    assert plots.largest(missed) < 70
    everything = np.array([[0, 0, 1e9]])
    assert plots.largest(plots.misses(np.load(folder / 'sync_map.npy'), everything)) > 1000     # it matters

def test_recordings_with_few_pulses():
    periods = np.array([[0, 0, 1.0], [0, 1.0, 2.0], [1, 2.0, 3.0], [2, 3.0, 4.0]])
    ends = [0, .999, 1, 1.999, 2, 2.999, 3, 3.999]          # of the recordings
    pulses = np.repeat(np.sort([.1, 2.1, 2.2, 3.1, 3.2, 3.3, *ends]), 2).reshape(-1, 2)
    missed = plots.misses(pulses, periods)
    assert [len(piece) for piece in missed] == [0, 0, 0, 1]
    assert [len(piece) for piece in plots.drift(pulses, periods)] == [1, 0, 2, 3]
    assert len(plots.by_session(plots.line, plots.drift(pulses, periods), periods, (-1, 1))) == 3
    assert [len(plots.worst(piece)) for piece in missed] == [0, 0, 0, 1]
    assert plots.histogram(missed[:1]) == ([0] * 14, 70)

def test_large_misses_are_in_the_histogram():
    piece = np.column_stack([np.arange(5.0), [1, -2, 290_000, 3, -70.05]])
    counts, limit = plots.histogram([piece])
    assert (sum(counts), limit) == (5, 300_000)

def test_thin_keeps_the_peaks():
    y = np.sin(np.linspace(0, 20, 30_000))
    y[12_345], y[20_000] = 9, -9
    few = plots.thin(np.column_stack([np.arange(30_000.0), y]))
    assert len(few) <= 400 and {9, -9} <= set(few[:, 1]) and np.all(np.diff(few[:, 0]) > 0)
    assert few[0, 0] == 0 and few[-1, 0] == 29_999

def test_paths():
    points = np.array([[10, 0], [15, 1], [20, -1.0]])
    assert plots.line(points, (10, 20), (-1, 1)) == 'M0.0 50.0 500.0 0.0 1000.0 100.0'
    assert plots.dots(points[:1], (10, 20), (-1, 1)) == 'M0.0 50.0h0'
    assert plots.line(points[:0], (10, 20), (-1, 1)) == plots.dots(points[:0], (10, 20), (-1, 1)) == ''
    assert plots.square(np.array([12, 14.0]), np.array([True, False]), False, (10, 20)) == 'M0 92H200.0V8H400.0V92H1000'
    assert [plots.round_up(v) for v in (0, .47, .7, 1, 57, 101, 290_000)] == pytest.approx([1, .5, .7, 1, 70, 150, 300_000])


# ── Spikes ────────────────────────────────────────────────────

def test_a_spike_is_where_it_belongs(tmp_path):
    times, y = np.tile([0, 500_000, 999_999], 200_000), np.tile([0.0, 352.5, 705.0], 200_000)       # 720 µm with half a row around
    alpha = pixels(plots.cloud([write_sort(tmp_path, times, y * 0, y, y * 0)], 1_000_000, 100, 72))
    assert alpha.shape == (72, 100, 4) and not alpha[:, :, :3].any()
    rows, columns = np.nonzero(alpha[:, :, 3])
    assert set(zip(rows, columns)) == {(71, 0), (36, 50), (0, 99)}

def test_the_picture_of_all_shanks_together(tmp_path):
    g = np.random.default_rng(0)
    times, x, y = np.sort(g.integers(0, 10**6, 5000)), g.choice([0, 250.0], 5000), g.uniform(0, 705, 5000)
    whole = write_sort(tmp_path / 'whole', times, x, y, times * 0)
    parts = [write_sort(tmp_path / f'shank_{k}', times[x == k * 250], x[x == k * 250], y[x == k * 250], times[x == k * 250] * 0) for k in (0, 1)]
    assert plots.cloud([whole], 10**6) == plots.cloud(parts, 10**6)
    assert pixels(plots.cloud([whole], 10**6)).shape == (55, 600, 4)     # few spikes, larger dots

def test_a_box_shows_its_part_of_the_picture():
    assert plots.part(0, 1) == '0.0000% 0 / 100.0000% 100%'
    assert plots.part(.5, .75) == '66.6667% 0 / 400.0000% 100%'
    assert plots.part(.75, 1) == '100.0000% 0 / 400.0000% 100%'

def test_a_sort_without_spikes(tmp_path):
    empty = write_sort(tmp_path, [], [], [], [])
    assert not pixels(plots.cloud([empty], 10**6)).any() and plots.units([empty]) == []

def test_units(tmp_path):
    g = np.random.default_rng(0)
    clusters = g.integers(0, 5, 20_000)
    centre = np.array([[16, 100], [270, 300], [510, 20], [770, 700], [30, 400.0]])
    places = np.clip(centre[clusters] + g.normal(0, 6, (20_000, 2)), 0, [782, 705])
    folder = write_sort(tmp_path, np.arange(20_000), *places.T, clusters, good=[0, 1], mua=[2, 3, 4])
    found = plots.units([folder])
    assert [unit['good'] for unit in found] == [True, True, False, False, False]
    assert [unit['shank'] for unit in found] == [0, 1, 2, 3, 0]
    for unit in found:
        exact = np.median(places[clusters == unit['id']], axis=0)
        assert abs(unit['x'] - exact[0]) <= 1.01 and abs(unit['y'] - exact[1]) <= 1.01
        assert unit['spikes'] == (clusters == unit['id']).sum()

def test_your_words_in_phy_count_more(tmp_path):
    """phy gives a merged cluster a new number, and writes down only the clusters that got a word."""
    y = np.repeat([100, 200, 300, 400, 500.0], 10)
    folder = write_sort(tmp_path, range(50), y * 0, y, np.repeat([5, 5, 2, 3, 4], 10), good=[2, 3], mua=[4, 5])     # 0 and 1 became 5
    (folder / 'cluster_group.tsv').write_text('cluster_id\tgroup\r\n2\tnoise\r\n4\tgood\r\n3\tunsorted\r\n', newline='')
    assert {unit['id']: unit['good'] for unit in plots.units([folder])} == {3: True, 4: True, 5: False}
    assert next(unit['y'] for unit in plots.units([folder]) if unit['id'] == 5) in (100, 150, 200)
    for file in folder.glob('*.tsv'):
        file.unlink()
    assert len(plots.units([folder])) == 4 and not any(unit['good'] for unit in plots.units([folder]))

def test_tissue(tmp_path):
    np.save(tmp_path / 'ops.npy', np.array({'dshift': np.arange(6.0).reshape(3, 2), 'batch_size': 60_000, 'fs': 30_000.0}))
    seconds, moved = plots.tissue(tmp_path)
    assert seconds.tolist() == [1, 3, 5] and moved.shape == (3, 2)
    np.save(tmp_path / 'ops.npy', np.array({'dshift': None, 'batch_size': 60_000, 'fs': 30_000.0}))
    assert plots.tissue(tmp_path) is None


# ── The probe ─────────────────────────────────────────────────

def test_the_probe_is_the_same_from_the_raw_and_the_joined_recording(full, sessions):
    joined = plots.read_probe(full / 'local/test/ProbeA/concat')
    raw = read_recording(sessions[0], 'ProbeA').get_probe().to_dict()
    assert plots.probe_map(joined) == plots.probe_map(raw)
    drawn = plots.probe_map(joined, [{'x': 3, 'y': 1, 'shank': 0, 'good': True}, {'x': 0, 'y': 0, 'shank': 0, 'good': False},
                                     {'x': 282, 'y': 16, 'shank': 1, 'good': False}])
    assert (drawn['shanks'], drawn['columns'], drawn['step'], drawn['row']) == (4, 2, 15, 15)       # two of its four shanks are in use
    places = [(shank, column, height) for _, shank, column, height, *_ in drawn['contacts']]
    assert sorted(places) == [(k, column, height) for k in (0, 1) for column in (0, 1) for height in (0, 15)]
    assert {place: rest[-2:] for place, (*rest,) in zip(places, drawn['contacts']) if rest[-2]} == {(0, 0, 0): [2, 1], (1, 1, 15): [1, 0]}
    assert drawn['sorted'] and not plots.probe_map(joined)['sorted']
    assert json.loads(json.dumps(drawn)) == drawn

def geometry(shanks, x, y, tips, **more):
    outline = [corner for tip in tips for corner in ((tip - 35, 900), (tip - 35, 0), (tip, -175), (tip + 35, 0), (tip + 35, 900))]
    return {'contact_positions': list(zip(x, y)), 'shank_ids': [str(k) for k in shanks], 'probe_planar_contour': outline, **more}

def test_the_columns_of_a_probe():
    # A Neuropixels 1.0 has four in zigzag
    drawn = plots.probe_map(geometry([''] * 8, [43, 11, 59, 27] * 2, [0, 0, 20, 20, 40, 40, 60, 60], [35], contact_ids=[f'e{i}' for i in range(8)]))
    assert (drawn['shanks'], drawn['columns'], drawn['step'], drawn['row']) == (1, 4, 40, 20)
    assert [contact[:4] for contact in drawn['contacts'][:4]] == [['e0', 0, 2, 0], ['e1', 0, 0, 0], ['e2', 0, 3, 20], ['e3', 0, 1, 20]]
    # A shank where only the right column is in use, next to one with both. Not every probe file has names for the contacts
    drawn = plots.probe_map(geometry([0, 0, 2], [8, 40, 540], [0, 15, 30], [24, 274, 524, 774]))
    assert (drawn['shanks'], drawn['columns']) == (4, 2)
    assert [contact[:4] for contact in drawn['contacts']] == [['0', 0, 0, 0], ['1', 0, 1, 15], ['2', 2, 1, 30]]
    # On a Neuropixels Ultra all contacts are 3 µm apart
    drawn = plots.probe_map(geometry([0] * 6, [0, 3, 6] * 2, [0, 0, 0, 3, 3, 3], [3]))
    assert drawn['columns'] == 3 and [contact[2:4] for contact in drawn['contacts']] == [[0, 0], [1, 0], [2, 0], [0, 3], [1, 3], [2, 3]]
    # One contact, and an outline that does not have a tip for every shank
    assert plots.probe_map(geometry([0], [0], [0], [16]), [])['contacts'] == [['0', 0, 0, 0, 0, 0]]
    drawn = plots.probe_map(geometry([0, 1, 1], [0, 250, 282], [0, 0, 0], [16]))
    assert (drawn['shanks'], drawn['columns']) == (2, 2) and [contact[2] for contact in drawn['contacts']] == [0, 0, 1]


# ── A moment in the raw recordings ────────────────────────────

def test_the_raw_files_give_what_the_pipeline_reads(three):
    recordings = [found.recording for _, found in plots.raw_recordings(three)]
    for name in ('ProbeA', ADC):
        probe = load_probe(name, {'session_paths': three})
        for folder, (at, up), seconds, length in zip(recordings, probe.pulses, probe.seconds, probe.lengths, strict=True):
            times, high = plots.raw_pulses(folder, name)
            assert np.allclose(times, at * (seconds / length if name == ADC else 1 / probe.fs), rtol=0, atol=1e-9)
            assert np.array_equal(high, up)

def test_the_inputs_of_the_adc(three):
    folder, rec = plots.raw_recordings(three)[1][1].recording, read_recording(three[0], ADC)
    times = np.load(plots.stream(folder, ADC).folder / 'timestamps.npy')
    for start, stop in ((2.0, 2.4), (-1, .01), (5.9, 9), (3, 3.0003), (50, 51)):
        seconds, volts = plots.raw_inputs(folder, start, stop)
        assert len(seconds) == len(volts)
        if start == 50:
            assert not len(seconds)
            continue
        assert seconds[0] <= max(start, 0) and seconds[-1] >= min(stop, 5.95)       # reaches both edges
        first = np.abs(times - times[0] - seconds[0]).argmin()
        raw = rec.get_traces(1, first, first + len(volts))
        assert np.allclose(volts, raw * .195)
    assert len(plots.signals(*plots.raw_inputs(folder, 2, 4), (2, 4))) == 12

def test_pulses_on_the_clock_of_the_adc(three, synced):
    folder, lengths = synced
    sync_map, periods = np.load(folder / 'sync_map.npy'), plots.periods(folder, lengths)
    own = plots.raw_periods(three, 'ProbeA')
    for i, recording in enumerate(found.recording for _, found in plots.raw_recordings(three)):
        times = plots.raw_pulses(recording, 'ProbeA')[0] + own[i, 1]
        pulses, missed = plots.by_recording(sync_map, periods)[i], plots.misses(sync_map, periods)[i]
        moved = (plots.on_adc(times, pulses, missed) - to_adc_time(times, sync_map))[-len(pulses):] * 1e6    # the first may be cut off
        assert np.allclose(moved, np.r_[0, missed[:, 1], 0], atol=.01)

def test_a_probe_that_is_not_in_a_session(three):
    assert plots.raw_recordings(three, 'ProbeX') == [] and len(plots.raw_periods(three, 'ProbeX')) == 0
    assert plots.sync_line(three, 'ProbeX', 2, 4) == ('', None)

def test_the_sync_line_around_a_moment(three, synced):
    folder, lengths = synced
    sync_map, periods = np.load(folder / 'sync_map.npy'), plots.periods(folder, lengths)
    for i, pulse in ((0, 5), (1, 4), (2, -3)):
        at, miss = plots.misses(sync_map, periods)[i][pulse]
        adc, nothing = plots.sync_line(three, ADC, at, 300e-6)
        assert nothing is None and adc.count('V') == 1 and 'H500.0V' in adc       # the pulse is in the middle
        probe, said = plots.sync_line(three, 'ProbeA', at, 300e-6, sync_map)
        x = float(probe.split('H')[1].split('V')[0])
        assert said == miss and x == pytest.approx(500 + miss / 300 * 1000, abs=.1)     # and the probe's next to it
        assert probe[-7:] == adc[-7:]
        assert plots.sync_line(three, 'ProbeA', at, 4)[0].count('V') > 5           # before any sync


# ── Files ─────────────────────────────────────────────────────

def test_sizes(tmp_path):
    (tmp_path / 'a/b').mkdir(parents=True)
    (tmp_path / 'a/b/c').write_bytes(bytes(1000))
    (tmp_path / 'd').write_bytes(bytes(2000))
    assert list(plots.sizes(tmp_path).items()) == [('d', 2000), ('a', 1000)]
    assert plots.free(tmp_path / 'not/there/yet') == pytest.approx(shutil.disk_usage(tmp_path).free, rel=.2)       # others write too
    assert plots.sizes(tmp_path / 'not') == {}

def test_no_file_stays_open(tmp_path, three, synced, full):
    """On Windows, an open file cannot be replaced or deleted."""
    for source in (synced[0], Path(three[0])):
        shutil.copytree(source, tmp_path / source.name)
    shutil.copytree(full / 'local/test/ProbeA/concat', tmp_path / 'concat')
    write_sort(tmp_path / 'sort', [1, 2], [0, 0], [0, 0], [0, 0], good=[0])
    np.save(tmp_path / 'sort/ops.npy', np.array({'dshift': np.zeros((3, 1)), 'batch_size': 60_000, 'fs': 30_000.0}))
    recording = plots.raw_recordings([tmp_path / Path(three[0]).name])[0][1].recording
    kept = [plots.periods(tmp_path / synced[0].name, synced[1]), plots.cloud([tmp_path / 'sort'], 10), plots.units([tmp_path / 'sort']),
            plots.tissue(tmp_path / 'sort'), plots.read_probe(tmp_path / 'concat'), plots.raw_pulses(recording, 'ProbeA'),
            plots.raw_inputs(recording, 1, 2), plots.raw_periods([tmp_path / Path(three[0]).name]), plots.sizes(tmp_path)]
    if sys.platform == 'linux':
        links = [f'/proc/self/fd/{n}' for n in os.listdir('/proc/self/fd')]
        in_use = Path('/proc/self/maps').read_text() + ' '.join(os.readlink(link) for link in links if os.path.exists(link))
        assert str(tmp_path) not in in_use
    for file in [file for file in tmp_path.rglob('*') if file.is_file()]:
        file.rename(file.with_suffix('.away'))          # fails on Windows if it is open
    shutil.rmtree(tmp_path)
    assert len(kept) == 9
