"""The numbers that the page draws. Everything is compared with what the pipeline itself reads."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from fake_session import ADC, write_session
from pipeline.gui import results
from pipeline.operations import load_probe
from pipeline.probe import read_recording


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
    periods = results.periods(folder, lengths)
    assert periods[:, 0].tolist() == [0, 0, 1]
    raw = results.raw_periods(three)
    assert np.array_equal(periods[:, 1], raw[:, 1]) and np.allclose(periods, raw, atol=1e-9)    # the same without any sync
    pieces = results.by_recording(np.load(folder / 'sync_map.npy'), periods)
    probe, adc = load_probe('ProbeA', {'session_paths': three}), load_probe(ADC, {'session_paths': three})
    assert [len(piece) for piece in pieces] == [min(len(a), len(b)) for (a, _), (b, _) in zip(probe.pulses, adc.pulses)]

def test_a_miss_is_what_it_says():
    adc = np.cumsum([.1, .5, .4, .3, .5, .4, .3, .5, .4, .3])
    pulses = np.column_stack([adc * (1 + 20e-6), adc])      # 20 ppm faster is no miss
    pulses = np.vstack([[0, 0], pulses, [4, 4]])            # the first and the last sample are no pulses
    periods = np.array([[0, 0, 2.0], [1, 2.0, 4.0]])
    assert results.largest(results.misses(pulses, periods)) < 1e-6
    pulses[3, 1] -= 50e-6                                    # the ADC hears one pulse 50 µs early, so the probe is late
    missed = results.misses(pulses, periods)
    assert missed[0][1] == pytest.approx([adc[2] - 50e-6, 50], abs=1e-3)
    assert results.largest(missed) == pytest.approx(50, abs=1e-3)

def test_no_miss_across_the_border_of_two_recordings(synced):
    folder, lengths = synced
    missed = results.misses(np.load(folder / 'sync_map.npy'), results.periods(folder, lengths))
    assert results.largest(missed) < 70
    everything = np.array([[0, 0, 1e9]])
    assert results.largest(results.misses(np.load(folder / 'sync_map.npy'), everything)) > 1000     # it matters

def test_recordings_with_few_pulses():
    periods = np.array([[0, 0, 1.0], [0, 1.0, 2.0], [1, 2.0, 3.0], [2, 3.0, 4.0]])
    ends = [0, .999, 1, 1.999, 2, 2.999, 3, 3.999]          # of the recordings
    pulses = np.repeat(np.sort([.1, 2.1, 2.2, 3.1, 3.2, 3.3, *ends]), 2).reshape(-1, 2)
    missed = results.misses(pulses, periods)
    assert [len(piece) for piece in missed] == [0, 0, 0, 1]
    assert results.largest(missed[:1]) == 0


# ── Spikes ────────────────────────────────────────────────────

def test_a_sort_without_spikes(tmp_path):
    empty = write_sort(tmp_path, [], [], [], [])
    assert results.units([empty]) == [] and results.good_units(empty) == 0

def test_units(tmp_path):
    g = np.random.default_rng(0)
    clusters = g.integers(0, 5, 20_000)
    centre = np.array([[16, 100], [270, 300], [510, 20], [770, 700], [30, 400.0]])
    places = np.clip(centre[clusters] + g.normal(0, 6, (20_000, 2)), 0, [782, 705])
    folder = write_sort(tmp_path, np.arange(20_000), *places.T, clusters, good=[0, 1], mua=[2, 3, 4])
    found = results.units([folder])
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
    assert {unit['id']: unit['good'] for unit in results.units([folder])} == {3: True, 4: True, 5: False}
    assert results.good_units(folder) == 2
    assert next(unit['y'] for unit in results.units([folder]) if unit['id'] == 5) in (100, 150, 200)
    (folder / 'spike_clusters.npy').write_bytes(b'')        # without your word, nothing has to be read for the list
    (folder / 'cluster_group.tsv').write_text((folder / 'cluster_KSLabel.tsv').read_text())
    assert results.good_units(folder) == 2
    np.save(folder / 'spike_clusters.npy', np.repeat([5, 5, 2, 3, 4], 10))
    for file in folder.glob('*.tsv'):
        file.unlink()
    assert len(results.units([folder])) == 4 and not any(unit['good'] for unit in results.units([folder]))


# ── The probe ─────────────────────────────────────────────────

def test_the_probe_is_the_same_from_the_raw_and_the_joined_recording(full, sessions):
    joined = results.geometry(results.read_probe(full / 'local/test/ProbeA/concat'))
    assert joined == results.geometry(read_recording(sessions[0], 'ProbeA').get_probe().to_dict()) == json.loads(json.dumps(joined))
    assert joined['shanks'] == 4 and np.allclose(joined['left'], 250 * np.arange(4) + joined['left'][0])     # two of its four shanks are in use
    x, y, shanks = np.transpose(joined['contacts'])
    assert sorted(zip(shanks, x - x.min(), y - y.min())) == [(k, side, height) for k in (0, 1) for side in (0, 32) for height in (0, 15)]
    assert 0 < x.min() and x.max() < joined['wide'] and y.min() > 100       # the tip has no contacts

def a_probe(shanks, x, y, tips):
    outline = [corner for tip in tips for corner in ((tip - 35, 900), (tip - 35, 0), (tip, -175), (tip + 35, 0), (tip + 35, 900))]
    return {'contact_positions': list(zip(x, y)), 'shank_ids': [str(k) for k in shanks], 'probe_planar_contour': outline}

def test_where_the_contacts_of_a_probe_are():
    # A Neuropixels 1.0 has one shank without a number
    found = results.geometry(a_probe([''] * 4, [43, 11, 59, 27], [0, 0, 20, 20], [35]))
    assert found['contacts'] == [[43, 175, 0], [11, 175, 0], [59, 195, 0], [27, 195, 0]] and (found['shanks'], found['wide']) == (1, 70)
    # Two of four shanks are in use
    found = results.geometry(a_probe([0, 0, 2], [8, 40, 540], [0, 15, 30], [24, 274, 524, 774]))
    assert found['contacts'] == [[19, 175, 0], [51, 190, 0], [51, 205, 2]] and (found['shanks'], found['wide']) == (4, 70)
    # An outline that does not have a tip for every shank, and a single contact
    found = results.geometry(a_probe([0, 1, 1], [0, 250, 282], [0, 0, 0], [16]))
    assert [contact[::2] for contact in found['contacts']] == [[20, 0], [20, 1], [52, 1]] and (found['shanks'], found['wide']) == (2, 72)
    assert results.geometry(a_probe([0], [0], [0], [16]))['shanks'] == 1


# ── The raw recordings ────────────────────────────────────────

def test_a_probe_that_is_not_in_a_session(three):
    assert results.raw_recordings(three, 'ProbeX') == [] and len(results.raw_periods(three, 'ProbeX')) == 0


# ── Files ─────────────────────────────────────────────────────

def test_the_space_of_a_folder_that_is_not_there_yet(tmp_path):
    assert results.free(tmp_path / 'not/there/yet') == pytest.approx(shutil.disk_usage(tmp_path).free, rel=.2)       # others write too

def test_no_file_stays_open(tmp_path, three, synced, full):
    """On Windows, an open file cannot be replaced or deleted."""
    for source in (synced[0], Path(three[0])):
        shutil.copytree(source, tmp_path / source.name)
    shutil.copytree(full / 'local/test/ProbeA/concat', tmp_path / 'concat')
    write_sort(tmp_path / 'sort', [1, 2], [0, 0], [0, 0], [0, 0], good=[0])
    kept = [results.periods(tmp_path / synced[0].name, synced[1]), results.units([tmp_path / 'sort']), results.good_units(tmp_path / 'sort'),
            results.read_probe(tmp_path / 'concat'), results.raw_periods([tmp_path / Path(three[0]).name])]
    if sys.platform == 'linux':
        links = [f'/proc/self/fd/{n}' for n in os.listdir('/proc/self/fd')]
        in_use = Path('/proc/self/maps').read_text() + ' '.join(os.readlink(link) for link in links if os.path.exists(link))
        assert str(tmp_path) not in in_use
    for file in [file for file in tmp_path.rglob('*') if file.is_file()]:
        file.rename(file.with_suffix('.away'))          # fails on Windows if it is open
    shutil.rmtree(tmp_path)
    assert len(kept) == 5


# ── A closer look ─────────────────────────────────────────────

def test_how_the_pulses_land(synced):
    """One pulse of the second recording is heard 300 µs too late, so the other two beside it seem to be early."""
    folder, lengths = synced
    periods, pulses = results.periods(folder, lengths), np.load(folder / 'sync_map.npy')
    before = results.spread(pulses, periods)
    assert [sum(one['counts']) + sum(one['outside']) for one in before] == [one['pulses'] for one in before]
    assert all(one['gains'] is None and one['limit'] == 50 and abs(one['worst'][0]) < 50 for one in before)      # too short for a speed
    inside = np.flatnonzero((pulses[:, 1] > periods[1, 1]) & (pulses[:, 1] < periods[1, 2]))
    moved = inside[len(inside) // 2]
    pulses[moved, 0] += 300e-6
    after = results.spread(pulses, periods)
    assert after[0]['counts'] == before[0]['counts'] or after[0]['limit'] > 50
    by, at, of_all = after[1]['worst']
    assert by == pytest.approx(300, abs=50) and at == pytest.approx(pulses[moved, 1] - periods[1, 1]) and of_all == pytest.approx(pulses[moved, 1])


def test_how_fast_the_clock_runs():
    """A probe that is 10 ppm fast gains 36 ms in an hour."""
    adc = np.arange(0, 3600, 1.0)
    one, = results.spread(np.column_stack([adc * (1 + 1e-5), adc]), np.array([[0, 0.0, 3600.0]]))
    assert one['gains'] == pytest.approx(36) and one['worst'][0] == pytest.approx(0, abs=.01) and one['pulses'] == 3596      # without the edges


def sort_at(folder, times, clusters, **ops):
    write_sort(folder, times, np.zeros(len(times)), np.full(len(times), 300.0), clusters, good=[0])
    (folder / 'params.py').write_text("dat_path = r'C:\\data.raw'\nsample_rate = 30000.0\n")
    np.save(folder / 'ops.npy', {'dshift': None, **ops}, allow_pickle=True)
    return folder


def test_a_replay(tmp_path):
    """Two recordings of 30 and 10 s. Unit 0 fires only in the second one, unit 3 from the 15th to the 20th second. The tissue is pushed
    up by 20 µm in the middle of it."""
    times = np.r_[np.linspace(30.01, 39.99, 500), np.linspace(15.01, 19.99, 100)] * 30000
    shift = np.zeros((20, 3))
    shift[10:] = [-10, -20, -30]
    folder = sort_at(tmp_path / 'sort', times, [0] * 500 + [3] * 100, dshift=shift, yblk=np.array([100.0, 300, 500]), batch_size=60000)
    seen = results.replay([folder, tmp_path / 'nothing'], [900_000, 300_000], bins=40)
    assert seen['seconds'] == [30, 10] and seen['bins'] == [30, 10] and seen['rates'].keys() == {'0 0', '0 3'}
    assert seen['rates']['0 0'][:30] == '0' * 30 and set(seen['rates']['0 0'][30:]) <= {'8', '9'}
    assert seen['rates']['0 3'] == '0' * 15 + '9' * 5 + '0' * 20
    moves, nothing = seen['moves']
    assert nothing is None and moves['at'] == [100, 300, 500]
    assert moves['by'][19] == [0, 0, 0] and moves['by'][20] == [10, 20, 30] and len(moves['by']) == 40
    assert results.replay([sort_at(tmp_path / 'still', times, [0] * 600)], [1_200_000])['moves'] == [None]


def test_the_spikes_of_a_unit(tmp_path):
    """A spike of 100 µV on contact 10 and of 40 µV on the one beside it, in a recording where all contacts hum together."""
    folder, concat = tmp_path / 'sort', tmp_path / 'concat'
    concat.mkdir()
    (concat / 'binary.json').write_text(json.dumps({'kwargs': {'num_channels': 384, 'gain_to_uV': [.5] * 384}}))
    traces = np.repeat(np.rint(500 * np.sin(np.arange(60000) / 40))[:, None], 384, axis=1).astype('<i2')
    times = np.r_[20, np.arange(1000, 59000, 300), 1030, 59999]      # 10 ms apart, one 1 ms after another, two at the edges
    for time in times[1:-1]:
        traces[time:time + 5, 10] -= 200
        traces[time:time + 5, 11] -= 80
    traces.tofile(concat / 'traces_cached_seg0.raw')
    order = np.argsort(times)
    sort_at(folder, np.r_[times[order], 5000], [0] * len(times) + [1])
    positions, shanks = np.load(folder / 'channel_positions.npy'), np.load(folder / 'channel_shanks.npy')
    contacts = np.column_stack([positions[:, 0] - shanks * 250, positions[:, 1], shanks])
    unit = results.unit(folder, 0, concat, contacts)
    assert unit['spikes'] == len(times) and unit['early'] == pytest.approx(1 / len(times))
    assert unit['lags'][:12] == [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, unit['lags'][10], 0] and unit['lags'][10] > 180
    assert unit['sizes'][10] == pytest.approx(100, abs=2) and unit['sizes'][11] == pytest.approx(40, abs=1) and max(unit['sizes'][12:]) < 1
    assert len(unit['waves']) == results.AROUND and {10, 11} < unit['waves'].keys()
    assert np.argmin(unit['waves'][10]) == pytest.approx(30, abs=5) and min(unit['waves'][10]) == pytest.approx(-100, abs=2)
    away = results.unit(folder, 0, None, contacts)
    assert away['sizes'] is None and away['waves'] == {} and away['lags'] == unit['lags']
