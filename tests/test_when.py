"""What viz gets from a run, and who may ask for it. Without viz only its times are tested."""
import asyncio
import json

import numpy as np
import pytest

from pipeline import runner
from pipeline.decimation import decimate
from pipeline.gui import look, when

pytestmark = pytest.mark.usefixtures('own_line')


def test_times_of_the_adc():
    """As the spikes get them, but also before the first pulse and after the last one."""
    sync_map = np.array([[1., 2.], [3., 4.], [5., 8.]])
    assert when.on_adc(sync_map, np.array([0., 1., 2., 4., 5., 6.])).tolist() == [1, 2, 3, 6, 8, 10]


def test_everything_of_a_session_in_viz(finished):
    viz = pytest.importorskip('viz')
    run = look.look(finished / 'config.yaml', runner.line())
    shown, plots = when.session(run)
    assert plots == ['ProbeA EEG', 'ProbeA units', 'ProbeB EEG', 'ProbeB units', 'ADC'] and {*shown} - {*plots} == {'ProbeA sync', 'ProbeB sync'}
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
    assert 'ProbeA EEG' not in plots and 'ProbeA units' in plots and not [name for name in plots if 'ProbeB' in name]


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
    figure = when.Figure(viewer := Viewer(), {'ProbeA units': units}, 8200, light=False)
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
    assert do(time=12.5, span=.5, sync='ProbeA') == 200 and viewer.told[1:] == [('show', 'ProbeA sync'), ('jump', 12.5, .5)]
    assert do(nonsense=1) == 400
