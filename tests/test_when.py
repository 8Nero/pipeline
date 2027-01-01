"""What viz gets from a run, and who may ask for it. Without viz only its times are tested."""
import asyncio
import json

import numpy as np
import pytest

from pipeline import runner
from pipeline.decimation import decimate
from pipeline.gui import look, when

from conftest import write_config
from fake_session import write_session

pytestmark = pytest.mark.usefixtures('own_line')


def test_times_of_the_adc():
    """As the spikes get them, but also before the first pulse and after the last one."""
    sync_map = np.array([[1., 2.], [3., 4.], [5., 8.]])
    assert when.on_adc(sync_map, np.array([0., 1., 2., 4., 5., 6.])).tolist() == [1, 2, 3, 6, 8, 10]


def test_everything_of_a_session_in_viz(finished):
    viz = pytest.importorskip('viz')
    run = look.look(finished / 'config.yaml', runner.line())
    shown, plots = when.session(run)
    assert [name for name in plots if isinstance(name, str)] == ['ProbeA EEG', 'ProbeA units', 'ProbeB EEG', 'ProbeB units', 'ADC', 'Sync']
    assert {*shown} - {*plots} == {'ProbeA raw', 'ProbeB raw'}
    assert isinstance(shown['ProbeA EEG'], viz.Image) and isinstance(shown['ADC'], viz.Traces)

    # Every spike has the time that the pipeline has written down for it
    folder = finished / 'local' / 'test' / 'ProbeA'
    clusters, times = np.load(folder / 'kilosort' / 'spike_clusters.npy').ravel(), np.load(folder / 'adc_spike_times.npy')
    units = shown['ProbeA units'].data
    good = [unit[4] for unit in look.probe(run, 'ProbeA')['units'] if unit[3]]
    assert sorted(units.keys()) == sorted(good)
    for unit in good:
        np.testing.assert_allclose(units[unit].t, np.sort(times[clusters == unit]), atol=2e-6)

    # The EEG is as long as the recording, and each column is the contact that it says
    eeg = shown['ProbeA EEG'].data
    import spikeinterface as si
    joined = si.read_binary_folder(folder / 'concat')
    np.testing.assert_array_equal(np.asarray(eeg.d[:50]), decimate(joined, 1250).get_traces(end_frame=50))
    assert abs(eeg.t[-1] - np.load(folder / 'sync_map.npy')[-1, 1]) < .1 and (np.diff(eeg.t) > 0).all()
    assert sorted(eeg.metadata['row']) == list(range(joined.get_num_channels()))


def test_only_what_is_there(finished):
    pytest.importorskip('viz')
    (finished / 'local' / 'test' / 'ProbeA' / 'eeg.dat').unlink()
    (finished / 'local' / 'test' / 'ProbeB' / 'sync_map.npy').unlink()
    _, plots = when.session(look.look(finished / 'config.yaml', runner.line()))
    assert [name for name in plots if 'Probe' in str(name)] == ['ProbeA units', 'ProbeA raw', 'ProbeB raw']


@pytest.fixture
def unsorted(tmp_path):
    """Two sessions that nothing was done with, and ProbeB hears no pulses in the second one."""
    write_session(tmp_path / 'raw' / 'one', seconds=6, seed=1)
    write_session(tmp_path / 'raw' / 'two', seconds=5, seed=2, silent=('ProbeB',))
    write_config(tmp_path, [str(tmp_path / 'raw' / name) for name in ('one', 'two')])
    return look.look(tmp_path / 'config.yaml', runner.line())


def test_before_the_sort(unsorted):
    """The recordings as they are, at the times that the sync will find."""
    pytest.importorskip('viz')
    from pipeline.operations import load_probe
    from pipeline.probe import to_adc_time
    shown, plots = when.session(unsorted)
    assert [name for name in plots if isinstance(name, str)] == ['ProbeA raw', 'ProbeB raw', 'ADC', 'Sync']
    probe, adc = (load_probe(name, unsorted.config) for name in ('ProbeA', look.ADC))
    data = shown['ProbeA raw'].data
    assert data.shape == (sum(probe.lengths), 8) and not (unsorted.config['local_output']).exists()
    np.testing.assert_allclose(data.t[::100], to_adc_time(np.arange(len(data))[::100] / probe.fs, probe.sync_to(adc)), atol=1e-6)

    # Across the border between the recordings, without the level of each channel
    border = probe.lengths[0]
    first, second = (one.get_traces() for one in probe.recordings)
    found = data.d[border - 20:border + 30] - np.concatenate([first[-20:], second[:30]])
    assert (found[:20] == found[0]).all() and (found[20:] == found[20]).all()
    np.testing.assert_array_equal(shown['ADC'].data.d[:], np.concatenate([one.get_traces() for one in adc.recordings]))


def test_results_of_other_recordings(finished, sessions):
    """Their times begin elsewhere, so they are not shown together with these recordings."""
    pytest.importorskip('viz')
    write_config(finished, sessions[1:])
    shown, plots = when.session(look.look(finished / 'config.yaml', runner.line()))
    assert [name for name in plots if isinstance(name, str)] == ['ProbeA raw', 'ProbeB raw', 'ADC', 'Sync'] and not [name for name in shown if 'units' in name]
    assert shown['ADC'].data.t[-1] < 9


def test_without_the_sessions(finished, tmp_path):
    """They can be on a server that is away. The results are enough."""
    pytest.importorskip('viz')
    write_config(finished, [str(tmp_path / 'away' / 'recording_0'), str(tmp_path / 'away' / 'recording_1')])
    shown, plots = when.session(look.look(finished / 'config.yaml', runner.line()))
    assert [*shown] == ['ProbeA EEG', 'ProbeA units', 'ProbeB EEG', 'ProbeB units', 'ADC', 'Sync'] and {*shown['Sync'].data.d[:, 0]} == {0, 1}


def test_sync_lines(unsorted):
    """The same pulses stand below each other, and a probe that hears none is named."""
    pytest.importorskip('viz')
    from pipeline.gui import raw
    lines = when.session(unsorted)[0]['Sync'].data
    assert [*lines.columns] == ['ProbeA', 'ProbeB', look.ADC]        # it hears them in the first session
    early = lines.get(.5, 5.5)
    np.testing.assert_array_equal(early.d[:, 0], early.d[:, 2])
    assert {*early.d[:, 0]} == {0, 1} and not np.diff(lines.get(6.5, 10).d[:, 1]).any()

    run = look.look(unsorted.path, runner.line())
    run.sessions, run.config = run.sessions[1:], run.config | {'session_paths': run.config['session_paths'][1:]}
    assert [*when.session(run)[0]['Sync'].data.columns] == ['ProbeA', f'ProbeB: {when.SILENT}', look.ADC]
    probe, adc = (raw.heard(run.config, [name])[name] for name in ('ProbeB', look.ADC))
    assert abs(raw.clock(probe, adc)[0, 1]) < .03       # where Open Ephys says that it has begun


def test_times_without_an_array():
    """Found in the rows of the clock, as numpy finds them in all times. Some samples can have the same one."""
    pytest.importorskip('pynapple')
    from pipeline.gui.raw import Times
    times = Times(np.array([[0, -.04], [1200, .0], [30_000.5, .96], [60_000, .96], [60_001, .97], [90_000, 1.97]]), 90_001)
    every = np.asarray(times)
    assert len(every) == len(times) and times[-1] == every[-1] and (times[[0, 5, -2]] == every[[0, 5, -2]]).all() and (times[7:900:3] == every[7:900:3]).all()
    asked = np.concatenate([every[::7], np.nextafter(every[::7], 9), np.nextafter(every[::7], -9), np.linspace(-1, 3, 5000)])
    for side in ('left', 'right'):
        np.testing.assert_array_equal(times.searchsorted(asked, side), every.searchsorted(asked, side))
    with pytest.raises(IndexError):
        times[90_001]


def test_every_so_many_samples():
    pytest.importorskip('pynapple')
    from pipeline.gui.raw import Samples
    whole = np.arange(3 * 1000, dtype='int16').reshape(-1, 3)
    samples = Samples([whole[:101], whole[101:105], whole[105:]], every=7)
    assert samples.shape == whole[::7].shape
    for rows in (slice(None), slice(3, 40), slice(2, 90, 5), slice(14, 15), slice(9, 9)):
        np.testing.assert_array_equal(samples[rows], whole[::7][rows])
        np.testing.assert_array_equal(samples[rows, [0, 2]], whole[::7][rows][:, [0, 2]])
    np.testing.assert_array_equal(samples[20], whole[140])
    samples.hidden = lambda: 'Zoom in'
    with pytest.raises(ValueError, match='Zoom in'):
        samples[:5]


class Viewer:
    """Stands in for the figure, and remembers what it was told."""
    time = 1.5

    def __init__(self):
        self.told = []

    def __getattr__(self, name):
        return lambda *args, **more: self.told.append((name, *args, *more.values()))


def answer(figure, path='/', method='GET', body=b'', kind='http', **headers):
    """What the figure sends back: [status, body]"""
    sent = []

    async def receive():
        return {'type': 'http.request', 'body': body}

    async def send(said):
        sent.append(said)
    scope = {'type': kind, 'path': path, 'method': method, 'headers': [(name.encode(), value.encode()) for name, value in {'host': '127.0.0.1:8200', **headers}.items()]}
    asyncio.run(figure(scope, receive, send))
    return [sent[0].get('status', sent[0]['type']), sent[-1].get('body')]


def test_only_the_page_may_ask(monkeypatch):
    """Another website in the same browser could try it too."""
    pytest.importorskip('viz')
    monkeypatch.setenv('RENDERCANVAS_BACKEND', 'offscreen')
    import pandas as pd
    from types import SimpleNamespace
    units = SimpleNamespace(data=SimpleNamespace(index=pd.Index([3, 7])), color_by='shank')
    figure = when.Figure(viewer := Viewer(), {'ProbeA units': units, 'Sync': None}, 8200, light=False)
    viewer.told.clear()
    assert answer(figure)[0] == 200 and b'renderview' in answer(figure)[1]
    for wrong in ({'host': 'evil.com'}, {'origin': 'http://evil.com'}, {'origin': 'null'}):
        assert answer(figure, **wrong)[0] == 403 and answer(figure, kind='websocket', **wrong)[0] == 'websocket.close'

    def do(**said):
        return answer(figure, '/do', 'POST', json.dumps(said).encode(), **{'content-type': 'application/json'})[0]
    assert answer(figure, '/do', 'POST', b'{"time": 3}', **{'content-type': 'text/plain'})[0] != 200 and not viewer.told
    assert do(unit=['ProbeA units', 7]) == 200 and viewer.told.pop() == ('set_color', 'ProbeA units', {7: figure.bright})
    viewer.told.clear()
    assert do(unit=['ProbeA units', 8]) == 200 and viewer.told == [('set_color', 'ProbeA units', 'shank')]        # not in the plot, so none stands out
    assert do(time=12.5, span=.5, sync=True) == 200 and viewer.told[1:] == [('show', 'Sync'), ('jump', 12.5, .5)]
    assert do(nonsense=1) == 400
