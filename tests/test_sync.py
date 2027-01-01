"""Every spike gets the time that the ADC has at this moment, whichever clock Open Ephys counted with and whatever happened to the
sync pulses."""
import shutil

import numpy as np
import pytest

from conftest import pipe, write_config
from fake_session import ADC, CHIRP, write_session
from pipeline import pulses
from pipeline.gui import look
from pipeline.probe import Probe, pulses_in, to_adc_time, true_length
from pipeline.status import OLD_SYNC, on_server, state
from pipeline.utils import load_config


# ── Which pulse is which ──────────────────────────────────────

SLOW = .3516 / np.linspace(.5, 5, 110)      # another chirp of 20 s, with 110 edges
TRAINS = {'chirp': CHIRP, 'slow chirp': SLOW, 'even': [.5], 'fast': [.05], 'random': None}
ALWAYS = (0, 0)

def heard(seed, train, seconds=400.0, lost=0, glitches=0, late=0.0, silent=(ALWAYS, ALWAYS), stray=0, stops=None):
    """What a probe and the ADC hear of the same sync line, and which edge each of theirs is. The clocks differ by 85 ppm, and
    this changes a little all the time.
        late        how much later the probe starts
        silent      from when to when the probe hears nothing, and the ADC
        stray       noise edges in this time, one by one
        stops       when the ADC stops"""
    rng = np.random.default_rng(seed)
    gaps = rng.uniform(.05, .6, int(seconds * 4)) if TRAINS[train] is None else np.tile(TRAINS[train], int(seconds / sum(TRAINS[train])) + 3)
    edges = np.cumsum(gaps) - rng.uniform(0, 3)
    up = np.arange(len(edges)) % 2 == 0
    streams = []
    for start, fs, ppm, (quiet, again), end in ((late, 30000, 0, silent[0], seconds), (0, 30300.5, 85, silent[1], stops or seconds)):
        there = (edges > start) & (edges < end)
        gone = rng.choice(np.flatnonzero(there), lost, replace=False)
        there[gone] = False
        there &= (edges < quiet) | (edges >= again)
        at, high, number = edges[there], up[there], np.flatnonzero(there)
        # 2 ms long, somewhere between two edges, or right after a lost one
        for moment in [*rng.uniform(1, seconds - 1, glitches), *edges[gone[:glitches]] + rng.uniform(.002, .008)]:
            i = np.searchsorted(at, moment)
            if 0 < i < len(at) and at[i] > moment + .01:
                at, number = np.insert(at, i, [moment, moment + .002]), np.insert(number, i, [-1, -1])
                high = np.insert(high, i, [not high[i - 1], high[i - 1]])
        for moment in np.sort(rng.uniform(quiet, again, stray if again > quiet else 0)):
            if np.abs(edges - moment).min() < .001:
                continue        # as good as a pulse
            i = np.searchsorted(at, moment)
            at, number, high = np.insert(at, i, moment), np.insert(number, i, -1), np.insert(high, i, rng.random() < .5)
        clock = (at - start) * (1 + ppm * 1e-6) + (1e-9 * (at - start) ** 2 if ppm else 0)
        streams.append((np.ceil(clock * fs) / fs, high, number))
    return streams

@pytest.mark.parametrize('train', TRAINS)
@pytest.mark.parametrize('trouble', [
    {}, {'lost': 1}, {'lost': 8}, {'lost': 8, 'glitches': 8}, {'late': .02}, {'late': -.02, 'lost': 3}, {'stops': 177},
    {'silent': ((0, 150), ALWAYS)}, {'silent': (ALWAYS, (0, 65))}, {'silent': ((100, 390), ALWAYS)}, {'silent': ((30, 1000), ALWAYS), 'lost': 4},
    {'silent': ((0, 160), (240, 400))}, {'silent': (ALWAYS, (100, 300)), 'stray': 1}, {'silent': ((100, 300), ALWAYS), 'stray': 20},
    {'silent': ((30, 80), ALWAYS), 'stops': 200}, {'silent': ((200, 4770), ALWAYS), 'seconds': 5010.0}])
def test_every_pulse_finds_its_partner(train, trouble):
    for seed in range(5):
        (probe, probe_up, ours), (adc, adc_up, theirs) = heard(seed, train, **trouble)
        pairs = pulses.pair(probe, adc, probe_up, adc_up)
        assert np.array_equal(ours[pairs[:, 0]], theirs[pairs[:, 1]])
        assert (ours[pairs[:, 0]] >= 0).all()
        assert len(pairs) >= len(np.intersect1d(ours[ours >= 0], theirs)) - (5 if 'silent' in trouble else 0)

@pytest.mark.parametrize('quiet', [(0, 120), (150, 300)])
@pytest.mark.parametrize('train', ['chirp', 'even'])
def test_hum_is_not_taken_for_pulses(train, quiet):
    """A loose cable hears the mains, so there is always an edge near the place of a pulse."""
    for seed in range(5):
        (probe, probe_up, _), (adc, adc_up, _) = heard(seed, train, silent=(ALWAYS, quiet))
        hum = np.arange(*quiet, .5 / 50.07)
        order = np.argsort(np.r_[adc, hum])
        adc, adc_up = np.r_[adc, hum][order], np.r_[adc_up, np.arange(len(hum)) % 2 == 0][order]
        ours, theirs = pulses.pair(probe, adc, probe_up, adc_up).T
        assert np.abs(adc[theirs] - probe[ours] * (1 + 85e-6)).max() < 1e-3

def test_a_burst_at_the_start():
    """A cable bounces next to a few pulses. This must not spoil the rest of the recording."""
    for seed, gap in ((43, .01), (51, .01), (120, .0003)):
        (probe, probe_up, ours), (adc, adc_up, theirs) = heard(seed, 'chirp', silent=((0, 120), ALWAYS))
        rng = np.random.default_rng(seed)
        noise = np.sort(np.concatenate([start + np.cumsum(rng.exponential(gap, 90)) for start in rng.uniform(0, 100, 3)]))
        pairs = pulses.pair(np.r_[noise, probe], adc, np.r_[np.arange(270) % 2 == 0, probe_up], adc_up) - (270, 0)
        good = pairs[pairs[:, 0] >= 0]
        assert np.array_equal(ours[good[:, 0]], theirs[good[:, 1]]) and len(good) > .9 * len(ours)

def test_not_one_chirp_later():
    """The ADC stops early and the probe is silent for a while. So more edges would fit 20 s later, but this is too far."""
    (probe, probe_up, ours), (adc, adc_up, theirs) = heard(0, 'slow chirp', seconds=60.0, silent=((12, 20), ALWAYS), stops=36)
    pairs = pulses.pair(probe, adc, probe_up, adc_up)
    assert np.array_equal(ours[pairs[:, 0]], theirs[pairs[:, 1]])

@pytest.mark.parametrize('train, late', [('chirp', 3.4), ('even', 1.0), ('slow chirp', -7.7)])
def test_a_probe_that_starts_much_later(train, late):
    """Open Ephys knows by how much, about."""
    (probe, probe_up, ours), (adc, adc_up, theirs) = heard(1, train, late=late)
    pairs = pulses.pair(probe, adc, probe_up, adc_up, apart=late + .004)
    assert np.array_equal(ours[pairs[:, 0]], theirs[pairs[:, 1]]) and len(pairs) > 700

def test_a_recording_of_a_few_seconds():
    """It has only a few pulses. In a longer one, so few could be noise."""
    for seed, seconds in enumerate(np.linspace(2, 6, 20)):
        (probe, probe_up, ours), (adc, adc_up, theirs) = heard(seed, 'even', seconds=seconds, late=.02)
        pairs = pulses.pair(probe, adc, probe_up, adc_up, seconds=seconds)
        assert np.array_equal(ours[pairs[:, 0]], theirs[pairs[:, 1]]) and len(pairs) == len(np.intersect1d(ours, theirs))
    (probe, probe_up, _), (adc, adc_up, _) = heard(0, 'even', seconds=4.0)
    with pytest.raises(ValueError, match='only 0 of'):
        pulses.pair(probe, adc, probe_up, adc_up)

def test_pulses_that_begin_after_hours():
    """The clocks have run apart by 1 s until then. Even pulses fit there too, so it needs the speed that Open Ephys has found."""
    for train in ('even', 'chirp'):
        (probe, probe_up, ours), (adc, adc_up, theirs) = heard(1, train, seconds=12_000.0, silent=(ALWAYS, (0, 11_000)))
        pairs = pulses.pair(probe, adc, probe_up, adc_up, speed=1 + 90e-6)
        assert np.array_equal(ours[pairs[:, 0]], theirs[pairs[:, 1]]) and len(pairs) > 1900
    pairs = pulses.pair(probe, adc, probe_up, adc_up)       # there is only one place for a chirp
    assert np.array_equal(ours[pairs[:, 0]], theirs[pairs[:, 1]])
    noise = np.sort(np.random.default_rng(1).uniform(5000, 5050, 20))       # which fits nowhere
    assert np.array_equal(pulses.pair(probe, np.r_[noise, adc], probe_up, np.r_[np.arange(20) % 2 == 0, adc_up]), pairs + (0, 20))
    (probe, probe_up, _), (adc, adc_up, _) = heard(1, 'even', seconds=12_000.0, silent=(ALWAYS, (0, 11_000)))
    with pytest.raises(ValueError, match='several places'):
        pulses.pair(probe, adc, probe_up, adc_up)

def test_it_does_not_guess():
    """If nobody knows that the probe started much later, if the pulses are others, or if there are only a few stray edges."""
    for seed in range(20):
        for train, trouble in (('even', {'late': .4}), ('slow chirp', {'late': 2.0}), ('slow chirp', {'silent': (ALWAYS, (0, 400)), 'stray': 4})):
            (probe, probe_up, _), (adc, adc_up, _) = heard(seed, train, **trouble)
            with pytest.raises(ValueError, match='only 0 of .* fit together'):
                pulses.pair(probe, adc, probe_up, adc_up)
        (other, other_up, _), (adc, adc_up, _) = heard(seed, 'random')[0], heard(seed, 'even')[1]
        with pytest.raises(ValueError, match='only .* fit together'):
            pulses.pair(other, adc, other_up, adc_up)
        same, same_up, _ = heard(seed, 'random')[1]
        with pytest.raises(ValueError, match='only [1-9].* fit together'):       # it is the same line for a quarter of the time
            pulses.pair(other, np.r_[same[same < 100], adc[adc > 100]], other_up, np.r_[same_up[same < 100], adc_up[adc > 100]])

def test_open_ephys_says_where_to_look():
    """Its timestamps say by how much later the probe started and how fast both clocks run. Without them, even pulses would fit at
    other places too."""
    (probe_at, probe_up, ours), (adc_at, adc_up, theirs) = heard(1, 'even', seconds=12_000.0, late=1.0, silent=(ALWAYS, (0, 11_000)))
    probe, adc = Probe('ProbeA'), Probe(ADC)
    for one, fs, at, up, start, ends in ((probe, 30000, probe_at, probe_up, 6.0, 11_999), (adc, 30300.5, adc_at, adc_up, 5.0, 12_000)):
        one.fs, one.pulses, one.starts, one.seconds, one.sources = fs, [((at * fs).round().astype(int), up)], [start], [ends], ['mouse']
    probe.lengths, adc.lengths = [11_999 * 30000], [int(12_000 * (1 + 97e-6) * 30300.5)]
    pairs = probe.pair_with(adc, 0)
    partner = dict(zip((adc_at * 30300.5).round().astype(int), theirs))
    assert [partner[at] for at in pairs[:, 1]] == ours[np.searchsorted(probe_at * 30000, pairs[:, 0] - .5)].tolist() and len(pairs) > 1900

def test_timestamps_that_are_far_off():
    """No clock is 800 ppm fast, so the timestamps do not say where to look."""
    (probe_at, probe_up, ours), (adc_at, adc_up, theirs) = heard(0, 'chirp', seconds=60.0)
    probe, adc = Probe('ProbeA'), Probe(ADC)
    for one, fs, at, up, seconds in ((probe, 30000, probe_at, probe_up, 60), (adc, 30300.5, adc_at, adc_up, 60 * (1 - 8e-4))):
        one.fs, one.pulses, one.starts, one.seconds, one.sources = fs, [((at * fs).round().astype(int), up)], [5.0], [seconds], ['mouse']
        one.lengths = [int(60 * fs)]
    assert len(probe.pair_with(adc, 0)) == len(np.intersect1d(ours, theirs))

def test_a_glitch_is_not_the_last_pulse():
    """It would move all times after it."""
    probe = np.arange(0, 300, .5)
    for wrong in (0, 1, 300, 598, 599):
        adc = probe * (1 + 85e-6)
        adc[wrong] += .004
        assert np.flatnonzero(~pulses.in_line(probe, adc)).tolist() == [wrong]

@pytest.mark.parametrize('late_edges', [[], [45_000_000, 45_000_030]], ids=['', 'two more edges 15 minutes later'])
def test_the_clocks_run_on_where_there_are_no_pulses(late_edges):
    """The pulses go from 100 to 600 s, the probe from 0 to 3000 s, the ADC from 0.02 to 2475 s."""
    probe, speed = np.r_[np.arange(3_000_000, 18_000_000, 15_000), late_edges].astype(int), 30300.5 / 30000 * (1 + 85e-6)
    rows = pulses.whole(np.column_stack([probe, np.floor(probe * speed - 606)]), (90_000_000, 75_000_000), 30000)
    assert rows[[0, -1], 0].tolist() == [0, 89_999_999] and np.allclose(rows[[1, -2], 1], [0, 74_999_999], atol=.01)
    assert np.abs(rows[:, 1] - (rows[:, 0] * speed - 606)).max() < 6        # samples, that is 0.2 ms


# ── From the files of Open Ephys to the time of a spike ───────

RATES = {'ProbeA': 30000.0, ADC: 30300.5}

def synced(folder, paths):
    """Runs the sync of ProbeA and the ADC. Returns their sync maps and the start and end of each recording."""
    assert pipe(write_config(folder, paths, remote_output=None), '--only', 'sync') == 0
    place = folder / 'local' / 'test'
    return np.load(place / 'ProbeA' / 'sync_map.npy'), np.load(place / ADC / 'sync_map.npy'), np.load(place / ADC / 'periods_timestamps.npy')

@pytest.mark.parametrize('about', [
    {'main': ADC}, {'main': 'ProbeA'}, {'main': ''}, {'main': ADC, 'edges': np.arange(.27, 9, .5)},
    {'main': ADC, 'lost': {ADC: [6, 7, 8, 9]}}, {'main': 'ProbeA', 'lost': {ADC: [6, 7, 8], 'ProbeA': [14]}},
    {'main': ADC, 'stops': {'ProbeA': 5.0}}, {'main': ADC, 'stops': {ADC: 5.0}}, {'main': ADC, 'edges': np.arange(.03, 9, .5)},
], ids=['ADC counts', 'probe counts', 'nobody counts', 'even', 'four lost', 'three and one lost', 'probe stops', 'ADC stops',
        'one hears one more'])
def test_the_time_of_a_spike(tmp_path, about):
    """Twice the same recording. The clock of the ADC is 850 ppm faster, that is 7 ms after 8 s. Real ones differ by less."""
    ppm, stops = {'ProbeA': -20, ADC: 850}, {'ProbeA': 8.0, ADC: 8.0, **about.get('stops', {})}
    for i in range(2):
        write_session(tmp_path / str(i), probes=['ProbeA'], ppm=ppm, **about)
    sync_map, adc_map, periods = synced(tmp_path, [str(tmp_path / '0'), str(tmp_path / '1')])

    clocks = {name: rate * (1 + ppm[name] * 1e-6) for name, rate in RATES.items()}
    lengths = {ADC: int((stops[ADC] - .02) * clocks[ADC]), 'ProbeA': int(stops['ProbeA'] * clocks['ProbeA'])}
    for i in range(2):
        samples = np.arange(0, lengths['ProbeA'], 7)
        on_adc = (samples / clocks['ProbeA'] - .02) * clocks[ADC]        # it starts 20 ms later
        there = (on_adc >= 0) & (on_adc <= lengths[ADC] - 1)
        times = to_adc_time((samples + i * lengths['ProbeA']) / 30000, sync_map)
        assert np.abs(times - np.interp(on_adc + i * lengths[ADC], *adc_map.T))[there].max() < 5e-5
        assert np.diff(times).min() > -1e-12        # sorted, but for rounding
        assert times[0] > periods[1, 0] - 1e-12 if i else times[0] < -.01 and times[-1] < periods[1, 0]     # none in the other recording

    seconds = (stops[ADC] - .02) * (1 if about['main'] == '' else 1 + ppm[about['main']] * 1e-6) * (1 + (about['main'] == '') * ppm[ADC] * 1e-6)
    assert np.allclose(periods[:, 1] - periods[:, 0], seconds, atol=1.1e-3)        # the timestamps jump by up to 1 ms

@pytest.mark.parametrize('main, first', [('ProbeB', -1), ('', 7.3)], ids=['compared too late', 'never compared'])
def test_timestamps_that_say_nothing(tmp_path, main, first):
    """Then all streams started together, about. Even pulses would fit at any other second as well."""
    write_session(tmp_path / '0', edges=np.arange(.27, 9, .5), main=main)
    file = next((tmp_path / '0').rglob('continuous/*ProbeA/timestamps.npy'))
    times = np.load(file)
    times[:9000] = -1
    np.save(file, times if main else first + np.arange(len(times)) / 30000)
    if not main:
        file = next((tmp_path / '0').rglob(f'continuous/*{ADC}/timestamps.npy'))
        np.save(file, np.arange(len(np.load(file))) / 30300.5)
    sync_map = synced(tmp_path, [str(tmp_path / '0')])[0]
    assert to_adc_time(np.array([4.0]), sync_map) == pytest.approx(4 - .04, abs=1e-3)

def test_the_map_of_the_adc_goes_from_end_to_end(tmp_path):
    """So np.interp gives the time of every sample."""
    write_session(tmp_path / '0', probes=['ProbeA'], main='ProbeA')
    _, adc_map, periods = synced(tmp_path, [str(tmp_path / '0')])
    samples = np.load(tmp_path / 'local' / 'test' / ADC / 'periods_samples.npy')
    assert adc_map[[0, -1], 0].tolist() == [0, samples[0, 1] - 1] and adc_map[0, 1] == 0
    assert adc_map[-1, 1] == pytest.approx(periods[0, 1] - 1 / 30300.5, abs=1e-7)
    assert np.ptp(np.diff(adc_map[:, 1]) / np.diff(adc_map[:, 0])) < 1e-11      # no jumps

def test_other_inputs_are_no_sync_pulses(tmp_path):
    """The ADC can report edges of its inputs too, as other lines. And edges from just before the recording."""
    write_session(tmp_path / '0', probes=['ProbeA'])
    expected = synced(tmp_path, [str(tmp_path / '0')])
    shutil.copytree(tmp_path / '0', tmp_path / '1')
    folder = next((tmp_path / '1').rglob(f'events/*{ADC}/TTL'))
    camera = np.arange(4000, 200_000, 500)
    numbers, states, times = (np.load(folder / f'{what}.npy') for what in ('sample_numbers', 'states', 'timestamps'))
    before = np.load(next((tmp_path / '1').rglob(f'continuous/*{ADC}/sample_numbers.npy')))[0] - [900, 300]      # it can hear those too
    order = np.argsort(np.r_[before, numbers, camera], kind='stable')
    np.save(folder / 'sample_numbers.npy', np.r_[before, numbers, camera][order])
    np.save(folder / 'states.npy', np.r_[1, -1, states, np.where(np.arange(len(camera)) % 2, -4, 4)][order].astype('int16'))
    np.save(folder / 'timestamps.npy', np.r_[4.9, 4.95, times, 5.02 + (camera - numbers[0]) / 30300.5][order])
    assert all(map(np.array_equal, synced(tmp_path, [str(tmp_path / '1')]), expected))

def test_missing_samples(tmp_path, capfd):
    """What comes after them has another time, so nothing is guessed."""
    write_session(tmp_path / 'broken', probes=['ProbeA'])
    file = next((tmp_path / 'broken').rglob('continuous/*ProbeA/sample_numbers.npy'))
    numbers = np.load(file)
    numbers[100_000:] += 60
    np.save(file, numbers)
    assert pipe(write_config(tmp_path, [str(tmp_path / 'broken')]), '--only', 'sync') == 1
    assert '60 samples of ProbeA are missing in broken' in capfd.readouterr().err

def test_no_pulses_at_all(tmp_path, capfd):
    write_session(tmp_path / 'silent', probes=['ProbeA'])
    shutil.rmtree(next((tmp_path / 'silent').rglob('events')))
    assert pipe(write_config(tmp_path, [str(tmp_path / 'silent')]), '--only', 'sync') == 1
    assert 'No sync pulses from ProbeA in silent' in capfd.readouterr().err

def test_the_adc_stops_first(tmp_path, monkeypatch):
    """The spikes after that have no time of their own, so the log and the page say so. In the last recording their time goes on."""
    for name in ('one', 'two'):
        write_session(tmp_path / name, probes=['ProbeA'], seconds=20.0, stops={ADC: 12.0}, main=ADC)
    config = write_config(tmp_path, [str(tmp_path / 'one'), str(tmp_path / 'two')])
    assert pipe(config, '--only', 'sync') == 0
    log = next((tmp_path / 'local' / 'test' / 'logs').glob('*.log')).read_text(encoding='utf-8')
    assert log.count('The ADC stopped 8.0') == 1
    monkeypatch.setattr(look, 'SILENT', 2)
    monkeypatch.setattr(look, 'QUIET', 2)
    run = look.look(config, [])
    assert look.early_ends(run, 'ProbeA') == ['The ADC stops 8 s before ProbeA in one. All spikes after that get the same time.']
    assert not any(job.wrong for job in run.jobs.values())

def test_a_probe_and_the_adc_from_other_sessions():
    """Both have two recordings, but not the same two."""
    probe, adc = Probe('ProbeA'), Probe(ADC)
    probe.sources, adc.sources = ['/day1/mouse', '/day2/mouse'], ['/day2/mouse', '/day3/mouse3']
    with pytest.raises(ValueError, match='Use only sessions that have both, so not mouse, mouse3'):
        probe.sync_to(adc)

def test_other_pulses(tmp_path, capfd):
    write_session(tmp_path / 'mixed', probes=['ProbeA'], seconds=30.0)
    write_session(tmp_path / 'other', probes=['ProbeA'], seconds=30.0, edges=np.cumsum(np.random.default_rng(0).uniform(.1, .9, 60)))
    ours, theirs = (next((tmp_path / name).rglob('events/*ProbeA/TTL')) for name in ('mixed', 'other'))
    shutil.rmtree(ours)
    shutil.copytree(theirs, ours)
    assert pipe(write_config(tmp_path, [str(tmp_path / 'mixed')]), '--only', 'sync') == 1
    assert 'The sync pulses of ProbeA and the ADC in mixed do not belong together' in capfd.readouterr().err


# ── Results from before ───────────────────────────────────────

def test_an_old_sync_is_out_of_date(finished, capfd):
    """It has no row for the first sample. Its spikes get another time, and the log says how far they move."""
    folder, config = finished / 'local' / 'test' / 'ProbeA', finished / 'config.yaml'
    new, times = np.load(folder / 'sync_map.npy'), np.load(folder / 'adc_spike_times.npy')
    np.save(folder / 'sync_map.npy', np.concatenate(pulses_in(new, np.load(folder.parent / ADC / 'periods_timestamps.npy'))))
    np.save(folder / 'adc_spike_times.npy', times + 2.5)
    for step in ('sync', 'align'):
        assert state(step, 'ProbeA', load_config(config)) == ('out of date', OLD_SYNC)
        assert state(step, 'ProbeB', load_config(config)) == ('done', '')
        assert [look.glance(config, []).jobs[step, name].state for name in ('ProbeA', 'ProbeB')] == ['out of date', 'done']
    assert pipe(config, '--only', 'align', '--probes', 'ProbeA') == 1
    assert 'Run sync again first' in capfd.readouterr().err

    assert pipe(config, '--only', 'sync', 'align') == 0
    said = capfd.readouterr().err
    assert 'The spikes have moved by up to 2.50s' in said and said.count('have moved') == 1
    assert np.array_equal(np.load(folder / 'adc_spike_times.npy'), times) and np.array_equal(np.load(folder / 'sync_map.npy'), new)
    assert state('align', 'ProbeA', load_config(config)) == ('done', '')

def test_an_old_sync_that_begins_with_0(finished):
    """If the timestamps jumped after the first pulse, its map begins like a new one."""
    file = finished / 'local' / 'test' / 'ProbeA' / 'sync_map.npy'
    rows = np.load(file)[1:-1]
    rows[:, 0] -= rows[0, 0]
    rows[1:, 0] += 6
    np.save(file, rows)
    assert state('sync', 'ProbeA', load_config(finished / 'config.yaml')) == ('out of date', OLD_SYNC)

def test_align_does_both_kinds_of_sort(finished, sessions):
    """If a probe was sorted as a whole and by its shanks, a new sync changes the times of both."""
    folder = finished / 'local' / 'test' / 'ProbeA'
    assert pipe(write_config(finished, sessions, per_shank=True)) == 0
    good = {file: np.load(file) for file in folder.glob('adc_spike_times*.npy')}
    assert len(good) == 3
    for file, times in good.items():
        np.save(file, times + 2.5)
    assert pipe(write_config(finished, sessions), '--only', 'sync', 'align') == 0
    assert all(np.array_equal(np.load(file), times) for file, times in good.items())

def test_an_old_sync_on_the_server(finished, sessions, capfd):
    """It is left alone like everything there, but `pipe` says what to do. And this works."""
    config, there = finished / 'config.yaml', finished / 'remote' / 'test'
    new, times = np.load(there / 'ProbeA' / 'sync_map.npy'), np.load(there / 'ProbeA' / 'adc_spike_times.npy')
    np.save(there / 'ProbeA' / 'sync_map.npy', np.concatenate(pulses_in(new, np.load(there / ADC / 'periods_timestamps.npy'))))
    np.save(there / 'ProbeA' / 'adc_spike_times.npy', times - 1)
    shutil.rmtree(finished / 'local' / 'test')
    assert pipe(config) == 0
    said = capfd.readouterr().err
    assert f'The sync of ProbeA there was {OLD_SYNC}' in said and 'is not done there' not in said
    assert f"set local_output to {finished / 'remote'} for one run, with --only sync align" in said
    assert not (finished / 'local' / 'test' / 'ProbeA').exists()

    assert pipe(write_config(finished / 'repair', sessions, local_output=str(finished / 'remote'), remote_output=None),
                '--only', 'sync', 'align') == 0
    assert np.array_equal(np.load(there / 'ProbeA' / 'adc_spike_times.npy'), times)
    assert state('align', 'ProbeA', on_server(load_config(config))) == ('done', '')

def test_a_clock_that_was_never_corrected():
    """Open Ephys writes -1 until it has compared the clocks. Then the samples have to do."""
    assert true_length(5.0, 15.0 - 1 / 30000, 300_026, 30000) == pytest.approx(10)      # 87 ppm fast
    for first, last, seconds in ((-1.0, -1.0, 10), (-1.0, 14.0, 10), (5.0, 14.0, 10), (-1.0, 3600.0, 3600)):
        assert true_length(first, last, seconds * 30000, 30000) == seconds
