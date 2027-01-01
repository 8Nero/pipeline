"""The page: what its server says about a session, and what the buttons do to the config and the line. These tests ask the server as
the browser does. test_browser.py looks at the page itself."""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import write_config
from fake_session import write_session
from pipeline import runner
from pipeline.gui import look, server, setup, view, when
from pipeline.utils import load_config, write_record

pytestmark = pytest.mark.usefixtures('own_line')


class Page:
    """Asks the server of a folder what the page would ask, and presses its buttons."""

    def __init__(self, folder):
        os.chdir(folder)
        self.server = server.serve(0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def send(self, kind: str, address: str, body=None, **headers):
        asked = HTTPConnection('127.0.0.1', self.port, timeout=60)
        asked.request(kind, address, body, {name.replace('_', '-'): value for name, value in headers.items()})
        answer = asked.getresponse()
        return answer.status, answer.read(), answer.headers

    def ask(self, what: str, **said):
        answer = json.loads(self.send('GET', f'/{what}?' + '&'.join(f'{name}={value}' for name, value in said.items()).replace(' ', '%20'))[1])
        assert 'error' not in answer, answer
        return answer['found']

    def click(self, verb: str, of: str = 'config.yaml', **said) -> dict:
        return json.loads(self.send('POST', f'/{verb}', json.dumps({'of': of, **said}), Content_Type='application/json')[1])

    def list(self) -> dict:
        """{name: what the list says about it}"""
        return {one['name']: ' '.join(number for _, number in one['counts']) or one['says'] for one in self.ask('sessions')['sessions']}

    def seen(self, of: str = 'config.yaml') -> dict:
        return self.ask('session', of=of)

    def probe(self, name: str, of: str = 'config.yaml') -> dict:
        """What is written about a probe: {'sort': the large number and the words beside it, 'Clock': ..., 'Server': ...}"""
        one = next(one for one in self.seen(of)['probes'] if one['name'] == name)
        return {'sort': f'{one["big"]} {one["small"]}'.strip()} | {row['what']: row['says'] for row in one['rows']}

    def until(self, true, seconds=60):
        """Wait until something holds, and return it."""
        end = time.monotonic() + seconds
        while not (found := true()):
            assert time.monotonic() < end, f'waited too long. The line: {runner.line()}'
            time.sleep(.05)
        return found

    def until_done(self, of: str = 'config.yaml', button='Open folder'):
        return self.until(lambda: (seen := self.seen(of))['go']['do'] and seen['go']['do'][1] == button and seen)


@pytest.fixture
def opened(monkeypatch):
    """Opens the page for a folder. Nothing is known from before, as after a start of the program."""
    monkeypatch.setattr(server, 'READER', server.Reader())
    for known in (server.RUNS, server.AWAY, server.DRAFTS):
        known.clear()
    pages = []
    yield lambda folder: pages.append(Page(folder)) or pages[-1]
    for page in pages:
        page.server.shutdown()
        page.server.server_close()


def says(folder) -> dict:
    return yaml.safe_load((folder / 'config.yaml').read_text(encoding='utf-8'))


# ── What it shows ─────────────────────────────────────────────

def test_a_finished_run(finished, opened):
    page = opened(finished)
    assert page.list() == {'test': '2 2'}
    seen = page.until_done()
    assert page.probe('ProbeA') == {'sort': '2 good units of 4', 'Clock': seen['probes'][0]['rows'][0]['says'], 'Server': 'copied'}
    assert seen['probes'][0]['rows'][0]['says'].endswith('µs') and seen['adc'] is None      # it is done, so there is nothing to say
    assert [(one['colour'], one['again'], one['part']) for one in seen['probes']] == [('A', True, None), ('B', True, None)]
    assert [(one['name'], one['long']) for one in seen['recordings']] == [('0', '8 s'), ('1', '8 s')]

    drawn = page.ask('probe', of='config.yaml', probe='ProbeA')
    assert len(drawn['contacts']) == 8 and drawn['shanks'] == 4 and [unit[3] for unit in drawn['units']] == [True, False, True, False]
    for x, y, shank, *_ in drawn['units']:      # each is at one of the contacts
        assert min(abs(x - a) + abs(y - b) for a, b, k in drawn['contacts'] if k == shank) < 3
    assert 'All jobs done' in [line[2] for line in page.ask('log', of='config.yaml')[0]['lines']]
    parts = page.ask('log', of='config.yaml', probe='ProbeA')
    assert [part['step'] for part in parts] == ['sync', 'join', 'sort', 'align', 'copy'] and all('Done in' in part['lines'][-1][2] for part in parts)


def test_a_closer_look(finished, sessions, opened):
    """The replay, one unit, and how the pulses land."""
    page = opened(finished)
    assert all(probe['plays'] and probe['rows'][0]['opens'] == 'clock' for probe in page.until_done()['probes'])
    seen = page.ask('replay', of='config.yaml', probe='ProbeA')
    assert seen['names'] == [Path(path).name for path in sessions] and sum(seen['bins']) == 400 and len(seen['rates']) == 5
    drawn = page.ask('probe', of='config.yaml', probe='ProbeA')['units']
    assert {f'{unit[6]} {unit[4]}' for unit in drawn} < seen['rates'].keys()
    unit = page.ask('unit', of='config.yaml', probe='ProbeA', unit=drawn[0][4], folder=drawn[0][6])
    assert unit['spikes'] == drawn[0][5] == 100 and len(unit['sizes']) == 8 and unit['waves']
    clock = page.ask('clock', of='config.yaml', probe='ProbeA')
    assert [one['name'] for one in clock['recordings']] == ['0', '1'] and clock['plot'] and all(one['pulses'] for one in clock['recordings'])
    worst = max(abs(one['worst'][0]) for one in clock['recordings'])
    assert page.probe('ProbeA')['Clock'] == f'{worst:.0f} µs'       # the same number as on the page
    status, picture, headers = page.send('GET', '/drift.png?of=config.yaml&probe=ProbeA')
    assert status == 200 and headers['Content-Type'] == 'image/png' and picture == (finished / 'local/test/ProbeA/sync_drift.png').read_bytes()
    for wrong in ('of=config.yaml&probe=../ProbeA', 'of=nothing.yaml&probe=ProbeA', ''):
        assert page.send('GET', f'/drift.png?{wrong}')[0] == 404

    shutil.rmtree(finished / 'local/test/ProbeA/concat')        # some delete it, because it is large. The rest still works
    unit = page.ask('unit', of='config.yaml', probe='ProbeA', unit=0, folder=0)
    assert unit['sizes'] is None and unit['spikes'] == 100


def test_a_closer_look_at_each_shank(tmp_path, sessions, opened):
    """Each shank has a sort of its own, so there are many units with the same number."""
    write_config(tmp_path / 'new', sessions, per_shank=True)
    page = opened(tmp_path / 'new')
    page.click('start')
    page.until_done()
    units, seen = page.ask('probe', of='config.yaml', probe='ProbeA')['units'], page.ask('replay', of='config.yaml', probe='ProbeA')
    assert len({(unit[4], unit[6]) for unit in units}) == len(units) and {f'{unit[6]} {unit[4]}' for unit in units} < seen['rates'].keys()
    assert len(seen['moves']) == len({unit[6] for unit in units}) > 1
    assert page.ask('unit', of='config.yaml', probe='ProbeA', unit=units[-1][4], folder=units[-1][6])['spikes'] == units[-1][5]


def test_what_is_wrong(finished, sessions, opened):
    """An unreadable file, one that was deleted, a recording that is not there, and a config that cannot be read."""
    run, page = finished / 'local' / 'test', opened(finished)
    (run / 'ProbeA' / 'kilosort' / 'spike_clusters.npy').write_bytes(b'')
    shutil.rmtree(run / 'ProbeB' / 'kilosort')
    server.RUNS.clear()         # it compares everything only now and then
    seen = page.until_done(button='Continue')
    assert seen['probes'][0]['big'] == 'Unreadable' and seen['probes'][0]['why'].startswith('The results cannot be read')
    assert page.probe('ProbeB')['sort'] == 'Not sorted' and seen['probes'][1]['why'] == 'Was deleted'

    write_config(finished, [sessions[0], '/not/here'])
    assert page.seen()['recordings'][1]['missing'] == 'This recording cannot be found.'
    (finished / 'config.yaml').write_text('session_paths: ["a', encoding='utf-8')
    assert page.list() == {'config': 'not readable'}
    assert 'config.yaml, line ' in json.loads(page.send('GET', '/session?of=config.yaml')[1])['error']
    write_config(finished, sessions)
    page.until_done(button='Continue')


def test_a_sync_that_cannot_be_right(finished, monkeypatch, opened):
    file, page = finished / 'local' / 'test' / 'ProbeA' / 'sync_map.npy', opened(finished)
    monkeypatch.setattr(server, 'FULL', 0)
    good = np.load(file)
    lost = good.copy()
    lost[20:, 0] = np.r_[good[21:, 0], good[-1, 0] + .3]
    np.save(file, lost)
    seen = page.seen()
    assert seen['probes'][0]['rows'][0]['tone'] == 'bad' and seen['probes'][0]['rows'][0]['why'].startswith('Some pulses land')
    assert seen['line']['says'] == 'failed' and seen['probes'][1]['rows'][0]['tone'] == 'done'
    np.save(file, good)
    assert page.probe('ProbeA')['Clock'].endswith('µs') and page.seen()['line']['says'] != 'failed'

    # A step that has failed in a terminal, so the line knows nothing of it. What needs it has to wait
    record = finished / 'local' / 'test' / 'ProbeB' / 'status' / 'sync.json'
    write_record(record, json.loads(record.read_text(encoding='utf-8')) | {'state': 'failed', 'error': 'ValueError: no sync pulses'})
    page.until(lambda: page.list() == {'test': 'failed'})
    rows = {row['what']: (row['says'], row['why']) for row in page.seen()['probes'][1]['rows']}
    assert rows['Clock'] == ('failed', 'No sync pulses') and page.probe('ProbeB')['sort'] == '2 good units of 4'


def test_a_file_that_vanishes_while_it_is_read(finished, monkeypatch, opened):
    """That can happen while another program copies or deletes. The next look is right again."""
    page, real, seen = opened(finished), server.look.look, []

    def look(*args):
        seen.append(1)
        if len(seen) == 1:
            raise FileNotFoundError('gone')
        return real(*args)
    monkeypatch.setattr(server.look, 'look', look)
    page.until_done()
    assert len(seen) == 2


def test_the_words_for_a_time():
    assert [view.duration(minutes) for minutes in (.001, .5, 48, 60, 505)] == ['1 s', '30 s', '48 min', '1 h', '8 h 25 min']
    assert [view.about(minutes) for minutes in (12, 48, 61)] == ['12 min', '50 min', '1 h']
    assert view.plain('ProbeA sort: ValueError: no spikes (see D:\\x.log)\nmore') == 'ProbeA sort: no spikes'
    assert [view.colour(['ProbeA', 'ProbeX', 'ProbeD', 'Probe7', 'Probe8'], name) for name in ('ProbeA', 'ProbeX', 'ProbeD', 'Probe8')] == ['A', 'B', 'D', '']


# ── Before a run ──────────────────────────────────────────────

def test_change_a_session(tmp_path, sessions, opened):
    """Every change is in the config at once. Your own comments in it stay."""
    folder = tmp_path / 'new'
    config = write_config(folder, sessions)
    config.write_text('# mine\n' + config.read_text(encoding='utf-8'), encoding='utf-8')
    page = opened(folder)
    page.click('recording', recording=sessions[0], to=1)
    assert says(folder)['session_paths'] == sessions[::-1] == [one['path'] for one in page.seen()['recordings']]
    page.click('recording', recording=sessions[0])
    assert says(folder)['session_paths'] == sessions[1:]
    assert 'A session needs a recording' in page.click('recording', recording=sessions[1])['error']
    page.click('recording', recording=sessions[0], to='time')
    assert sorted(says(folder)['session_paths']) == sessions

    page.click('probe', probe='ProbeB', on=False)
    assert says(folder)['probe_filter'] == ['ProbeB'] and page.probe('ProbeB') == {'sort': 'Left out'}
    page.click('probe', probe='ProbeB', on=True)
    assert says(folder)['probe_filter'] is None
    page.click('set', name='target_fs', value=2500)
    assert says(folder)['target_fs'] == 2500
    for folder_said, why in ((str(tmp_path / 'nowhere'), 'There is no folder'), ('', 'The results need a folder')):
        assert why in page.click('set', name='local_output', value=folder_said)['error']
    page.click('set', name='local_output', value=str(tmp_path))
    page.click('set', name='per_shank', value=True)
    page.click('set', name='remote_output', value='')
    assert says(folder) | {'local_output': str(tmp_path), 'per_shank': True, 'remote_output': None} == says(folder)
    assert page.seen()['settings']['remote_output'] == '' and 'Server' not in page.probe('ProbeA')
    assert 'There is no setting' in page.click('set', name='overwrite', value=True)['error']
    assert config.read_text(encoding='utf-8').startswith('# mine\n')


def test_choosing_a_folder(tmp_path, sessions, opened):
    raw = tmp_path / 'raw'
    for path, name in zip(sessions, ('m12_2026-12-15_10-12-00', 'm12_2026-12-16_13-40-00')):
        shutil.copytree(path, raw / 'm12' / name)
    (raw / 'm13').mkdir()
    (raw / '.hidden').mkdir()
    page = opened(tmp_path)
    begin = page.ask('places', at='', name='raw')
    assert begin['inside'][0] == {'name': 'Home', 'path': str(Path.home())} and begin['up'] is None and not begin['good']
    assert 'There is no folder' in page.ask('places', at=str(tmp_path / 'nowhere'), name='raw')['says']
    assert 'whole path' in page.ask('places', at='raw', name='raw')['says']

    above = page.ask('places', at=str(raw), name='raw')         # the recordings of each animal can be in a folder of their own
    assert [one['name'] for one in above['inside']] == ['m12', 'm13'] and above['up'] == str(tmp_path) and above['recordings'] == []
    assert above['good'] and above['says'] == '2 recordings, the latest from 2026-12-16'
    inside = page.ask('places', at=str(raw / 'm12'), name='raw')
    assert inside['recordings'] == ['m12_2026-12-16_13-40-00', 'm12_2026-12-15_10-12-00'] and inside['inside'] == []
    assert 'No recordings' in page.ask('places', at=str(raw / 'm13'), name='raw')['says']
    assert page.ask('places', at=str(raw), name='local_output')['says'].endswith('B free')

    assert page.click('make', at=str(raw), name=' sorted ') == {'folder': str(raw / 'sorted')} and (raw / 'sorted').is_dir()
    for name, why in (('sorted', 'already'), ('', 'needs a name'), ('a/b', 'cannot have /'), ('..', 'needs a name')):
        assert why in page.click('make', at=str(raw), name=name)['error']
    page.click('folders', raw=str(raw), local_output=str(raw / 'sorted'))
    said = page.ask('chosen')
    assert said['raw'].startswith('2 recordings') and said['local_output'].endswith('free') and 'remote_output' not in said


def test_whether_this_computer_can_sort(monkeypatch):
    for asks, good, says in (("print('{\"card\": \"RTX 4090\", \"memory\": 25757220864, \"kilosort\": \"4.1.7\"}')", True, 'Kilosort 4.1.7 sorts on the RTX 4090 with 24 GB'),
                             ("print('{\"card\": \"\", \"memory\": 0, \"kilosort\": \"4.1.7\"}')", False, 'no graphics card'),
                             ("import nothing_like_this", False, "No module named 'nothing_like_this'")):
        monkeypatch.setattr(setup, 'ASKS', asks)
        monkeypatch.setattr(setup, 'KNOWN', {})
        said = setup.computer()
        assert said['good'] == good and says in said['says']


def test_a_square_for_every_piece_of_a_run(finished, opened):
    """They are only there as long as something is to do."""
    page = opened(finished)
    assert page.seen()['adc_blocks'] == [] and 'blocks' not in page.seen()['probes'][0]
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeB' / 'kilosort')
    (finished / 'local' / 'test' / 'ProbeB' / 'adc_spike_times.npy').unlink()
    shutil.rmtree(finished / 'remote')
    server.RUNS.clear()
    rows = {one['name']: {block['step']: (block['tone'], block['full'] / block['squares']) for block in one['blocks']} for one in page.seen()['probes']}
    assert list(rows['ProbeA']) == ['sync', 'join', 'sort', 'align', 'copy'] and rows['ProbeA']['sort'] == ('done', 1)
    assert rows['ProbeB']['join'] == ('done', 1) and rows['ProbeB']['sort'][1] == 0 and rows['ProbeB']['sort'][0] != 'done'
    assert [block['step'] for block in page.seen()['adc_blocks']] == ['sync', 'join', 'copy']

    run = view.Run(finished / 'config.yaml', {}, 'Test', stands='running', probes=['ProbeA'],
                   jobs={('sync', 'ProbeA'): look.Job('done'), ('sort', 'ProbeA'): look.Job('running', part=.5)})
    assert [(one['full'], one['title']) for one in view.blocks(run, 'ProbeA')] == [(1, 'Sync: done'), (6, 'Sort: 50 %')] and view.share(run) == 7 / 13


def test_without_viz(finished, opened, monkeypatch):
    page = opened(finished)
    assert page.seen()['timed']
    monkeypatch.setattr(when, 'find_spec', lambda name: None)
    assert 'pipeline[viz]' in json.loads(page.send('GET', '/time?of=config.yaml&theme=dark')[1])['error']


def test_new_recordings_are_a_session_as_soon_as_you_start(tmp_path, sessions, opened):
    """Nobody has to write a config, or see one: choose the folders, press Sort, and take it off the list."""
    raw, results = tmp_path / 'raw', tmp_path / 'results'
    results.mkdir()
    for path, name in zip(sessions, ('m12_2026-12-15_10-12-00', 'm12_2026-12-15_13-40-00')):
        shutil.copytree(path, raw / name)
    server.home().mkdir(parents=True)
    page = opened(server.home())
    assert page.ask('sessions')['sessions'] == [] and not page.ask('sessions')['ready']
    assert 'There is no folder' in page.click('folders', raw=str(tmp_path / 'nowhere'))['error']
    page.click('folders', raw=str(raw))
    page.click('folders', local_output=str(results))
    (name, new), = page.list().items()
    assert new == 'new' and not [*server.home().glob('*.yaml')]
    of = page.ask('sessions')['sessions'][0]['id']
    seen = page.seen(of)
    assert seen['fresh'] and seen['go']['do'] == ['start', 'Sort'] and len(seen['recordings']) == 2 and len(page.ask('probe', of=of, probe='ProbeA')['contacts']) == 8

    # The first change makes it a session. It can be one that is refused
    answer = page.click('set', of, name='run_name', value='a/b')
    assert 'A name cannot have / in it' in answer['error'] and answer['id'] == f'{name}.yaml'
    assert page.click('set', answer['id'], name='run_name', value='Mouse 12') == {'id': answer['id']}
    assert page.list() == {'mouse_12': 'new'}
    page.click('recording', answer['id'], recording=str(raw / 'm12_2026-12-15_10-12-00'))
    assert {*page.list().values()} == {'new'} and len(page.list()) == 2         # what is left out is new again
    assert [one['name'] for one in page.ask('sessions')['loose']] == ['m12_2026-12-15_10-12-00']
    page.click('start', answer['id'])
    page.until_done(answer['id'])
    assert (results / 'mouse_12' / 'ProbeA' / 'kilosort').is_dir()

    page.click('remove', answer['id'])
    assert 'mouse_12' not in page.list() and (results / 'mouse_12' / 'ProbeA').is_dir() and len([*(server.home() / 'removed').iterdir()]) == 1
    assert 'not in the list any more' in page.click('start', answer['id'])['error']


def test_new_recordings_beside_your_own_configs(tmp_path, sessions, opened):
    """They get the settings of your latest config that can be read."""
    folder = tmp_path / 'configs'
    write_config(folder, sessions[:1], target_fs=2500.0).rename(folder / 'good.yaml')
    (folder / 'broken.yaml').write_text('run_name: x\nsession_paths: []\nlocal_output: "D:\\data"\n', encoding='utf-8')
    page = opened(folder)
    assert sorted(page.list().values()) == ['new', 'new', 'not readable']
    of = next(one['id'] for one in page.ask('sessions')['sessions'] if one['id'].startswith('new:'))
    answer = page.click('probe', of, probe='ProbeB', on=False)
    assert 'error' not in answer, answer
    made = load_config(folder / answer['id'])
    assert made['session_paths'] == sessions[1:] and made['target_fs'] == 2500 and made['probe_filter'] == ['ProbeB']
    assert made['local_output'].parent == (folder / 'local').resolve()


def test_two_sessions_never_share_their_results(tmp_path, sessions, opened):
    """A run is known by its folder. With the same one, a session would show the other run, stop it and replace its files."""
    folder = tmp_path / 'new'
    for name in ('one', 'two'):
        write_config(folder, sessions, run_name=name).rename(folder / f'{name}.yaml')
    (folder / 'local' / 'old' / 'ProbeA').mkdir(parents=True)       # results of a session that is not on the list any more
    before, page = (folder / 'two.yaml').read_bytes(), opened(folder)
    for name, why in (('One', 'Another session is called one'), ('old', 'There are results called old')):
        assert why in page.click('set', 'two.yaml', name='run_name', value=name)['error']
    assert (folder / 'two.yaml').read_bytes() == before
    page.click('set', 'two.yaml', name='run_name', value='three')
    assert load_config(folder / 'two.yaml')['run_name'] == 'three'


def test_not_enough_space_is_said_before_the_start(tmp_path, sessions, monkeypatch, opened):
    folder, room = tmp_path / 'new', [10**15]
    write_config(folder, sessions, remote_output=None)
    monkeypatch.setattr(server.look.results, 'free', lambda place: room[0])
    page = opened(folder)
    assert page.ask('space', of='config.yaml') == []
    room[0] = 1000
    assert re.fullmatch(r'Not enough space for the results: it needs [\d.]+ MB, and 0.977 KB are free', page.ask('space', of='config.yaml')[0])


# ── A run ─────────────────────────────────────────────────────

def test_start_stop_and_go_on(tmp_path, sessions, monkeypatch, opened):
    monkeypatch.setenv('KILOSORT_TAKES', '30')
    folder = tmp_path / 'new'
    write_config(folder, sessions, probe_filter=['ProbeB'])
    page = opened(folder)
    page.click('start')
    seen = page.until(lambda: 'Drift correction' in (seen := page.seen())['probes'][0]['small'] and seen['probes'][0]['part'] and seen)
    assert seen['go']['do'] == ['stop', 'Stop'] and seen['locked']
    assert abs(int(seen['probes'][0]['big'][:-1]) / 100 - seen['probes'][0]['part']) < .02         # the picture says the same as the number
    assert page.probe('ProbeA')['Server'] == 'waits' and not seen['probes'][0]['again']
    assert 'Computing drift correction.' in [line[2] for line in page.ask('log', of='config.yaml', probe='ProbeA')[-1]['lines']]
    for verb, said in (('set', {'name': 'target_fs', 'value': 2500}), ('remove', {})):
        assert 'Stop it first' in page.click(verb, **said)['error']
    assert 'is in the line already' in page.click('start')['error']
    page.click('stop')
    seen = page.until_done(button='Continue')
    assert page.probe('ProbeA')['sort'] == 'Not sorted' and seen['probes'][0]['why'] == 'Was broken off' and page.list() == {'test': 'unfinished'}
    monkeypatch.delenv('KILOSORT_TAKES')
    page.click('start')
    page.until_done()
    assert [run['state'] for run in runner.line()] == ['done']
    assert 'not in the line any more' in page.click('stop')['error']


def test_a_sort_that_fails_or_no_longer_fits(finished, sessions, monkeypatch, opened):
    """A sort is replaced only after a second click, and all else stays as it is."""
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'ProbeA')
    sort, page = finished / 'local' / 'test' / 'ProbeB' / 'kilosort' / 'spike_times.npy', opened(finished)
    before = sort.stat().st_mtime_ns
    asked = page.click('again', probe='ProbeA')['question']
    assert asked == {'title': 'Sort ProbeA again?', 'text': 'This replaces its sort, with your work in phy.', 'again': 'ProbeA'} and runner.line() == []
    page.click('again', probe='ProbeA', sure=True)
    page.until(lambda: page.list() == {'test': 'failed'} and page.probe('ProbeA')['sort'] == 'Failed to sort')
    assert page.seen()['probes'][0]['why'] == 'Kilosort failed: No spikes detected, cannot continue sorting.'
    lines = page.ask('log', of='config.yaml', probe='ProbeA')[2]['lines']
    assert any(wrong and 'No spikes detected' in text for _, _, text, wrong in lines) and sort.stat().st_mtime_ns == before

    # Other recordings: replace, or keep both
    monkeypatch.delenv('KILOSORT_FAILS_FOR')
    write_config(finished, sessions[:1])
    assert page.seen()['probes'][1]['tone'] == 'old'
    asked = page.click('start')['question']
    assert asked['title'] == 'Replace the sort of ProbeB?' and asked['replace'] == [['sort', 'ProbeB']]
    answer = page.click('both')
    assert answer == {'id': 'test_run2.yaml'}
    page.until_done('test_run2.yaml')
    new = load_config(finished / 'test_run2.yaml')
    assert new['run_name'] == 'test_run2' and new['session_paths'] == sessions[:1] and sort.stat().st_mtime_ns == before
    assert (finished / 'local' / 'test_run2' / 'ProbeB' / 'kilosort' / 'spike_times.npy').exists()
    assert says(finished)['run_name'] == 'Test' and says(finished)['session_paths'] == sessions      # as it was when it ran


def test_an_answer_counts_only_for_what_was_asked(finished, sessions, opened):
    """Between the question and the answer, another sort can get in the way."""
    page = opened(finished)
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeB' / 'kilosort')
    said = page.click('start')['question']['replace']
    assert said == [['sort', 'ProbeB']]
    write_config(finished, sessions[:1])
    assert page.click('start', replace=said)['question']['title'] == 'Replace the sort of ProbeA and ProbeB?' and runner.line() == []
    write_config(finished, sessions)
    page.click('start', replace=said)
    page.until_done()
    assert [run['again'] for run in runner.line()] == [said]


def test_a_session_with_results_keeps_its_name(finished, monkeypatch, opened):
    monkeypatch.setattr(server, 'FULL', 0)
    page = opened(finished)
    shutil.rmtree(finished / 'local' / 'test')
    assert page.seen()['settings']['keeps_name']        # also if they are only on the server
    assert 'so this session keeps its name' in page.click('set', name='run_name', value='another')['error']
    shutil.move(finished / 'remote' / 'test', finished / 'moved')
    assert not page.seen()['settings']['keeps_name']
    assert 'error' not in page.click('set', name='run_name', value='another')


def test_what_is_only_on_the_server_stays_as_it_is(finished, sessions, monkeypatch, opened):
    """ProbeA was sorted on another workstation, and someone has worked on it in phy."""
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeA')
    mine = finished / 'remote' / 'test' / 'ProbeA' / 'kilosort' / 'cluster_group.tsv'
    mine.write_text(mine.read_text() + '99\tgood\n')
    here = finished / 'local' / 'test' / 'ProbeB' / 'kilosort' / 'cluster_group.tsv'
    os.utime(here, (time.time() + 60,) * 2)     # changed in phy since the copy
    monkeypatch.setattr(server, 'FULL', 0)
    page = opened(finished)
    page.until_done(button='Continue')
    page.click('start')
    seen = page.until_done()
    assert not (finished / 'local' / 'test' / 'ProbeA').exists() and seen['probes'][0]['note'] == 'Only on the server, so it is left alone here.'
    assert 'This replaces its sort on the server' in page.click('again', probe='ProbeA')['question']['text']
    assert len(runner.line()) == 1 and '99\tgood' in mine.read_text()

    shutil.rmtree(finished / 'local' / 'test' / 'ProbeB' / 'kilosort')
    assert page.click('start')['question']['text'].startswith('It is only on the server')
    shutil.copytree(finished / 'remote' / 'test' / 'ProbeB' / 'kilosort', finished / 'local' / 'test' / 'ProbeB' / 'kilosort')
    write_config(finished, sessions[:1])
    assert page.click('start')['question']['text'].startswith('The one of ProbeA is only on the server, maybe from another computer')

    shutil.rmtree(finished / 'local' / 'test')
    write_config(finished, sessions, target_fs=2500.0)
    assert page.seen()['go']['says'] == 'ProbeA and ProbeB are on the server' and page.list() == {'test': '2 2'}
    file = finished / 'remote' / 'test' / 'ProbeA' / 'sync_map.npy'      # as an older version made it
    np.save(file, np.load(file)[1:])
    assert page.seen()['go']['more'] == 'With times from an older version, see the README'


def test_another_workstation_copies_its_probe(finished, monkeypatch, opened):
    """Its joined file takes long. Until its sort is there, the time that is left cannot be known."""
    there, page = finished / 'remote' / 'test' / 'ProbeB', opened(finished)
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeB')
    for folder in ('kilosort', 'status'):
        shutil.rmtree(there / folder)
    record = {'state': 'running', 'started': '2026-01-01 10:00:00+01:00', 'computer': 'RIG-2', 'settings': {}}
    write_record(there / 'status' / 'copy.json', record)
    monkeypatch.setattr(server, 'FULL', 0)
    page.until_done(button='Continue')
    write_record(there / 'status' / 'copy.json', record | {'state': 'stopped'})
    for folder in ('kilosort', 'status'):
        shutil.copytree(finished / 'remote' / 'test' / 'ProbeA' / folder, there / folder, dirs_exist_ok=True, ignore=lambda *_: ['copy.json'])
    page.until(lambda: page.seen()['go']['says'] == 'The copy of ProbeB is not finished')


def test_a_run_that_does_not_get_to_its_first_step(tmp_path, sessions, opened):
    folder, raw = tmp_path / 'new', tmp_path / 'raw'
    shutil.copytree(sessions[0], raw / 'one')
    config = write_config(folder, [str(raw / 'one')])
    page, number = opened(folder), runner.add(str(config), again=[])
    runner.stop(number)
    raw.rename(tmp_path / 'away')
    runner.start(number)
    page.until(lambda: runner.line()[0]['state'] == 'failed')
    (tmp_path / 'away').rename(raw)
    go = page.seen()['go']
    assert go['more'] == 'The last run failed. Sessions not found' and go['wrong'] and page.list() == {'test': 'failed'}


def test_only_what_is_missing_is_done_again(tmp_path, sessions, monkeypatch, opened):
    """Your work in phy stays in every shank that was sorted, also if the config says overwrite: True."""
    monkeypatch.setenv('KILOSORT_FAILS_FOR', 'shank_1')
    folder = tmp_path / 'new'
    write_config(folder, sessions, probe_filter=['ProbeB'], per_shank=True, overwrite=True)
    mine, page = folder / 'local' / 'test' / 'ProbeA' / 'kilosort' / 'shank_0' / 'cluster_group.tsv', opened(folder)
    page.click('start')
    page.until(lambda: page.probe('ProbeA')['sort'] == 'Failed to sort' and page.list() == {'test': 'failed'})
    assert next(row for row in page.seen()['probes'][0]['rows'] if row['what'] == 'Server')['why'] == 'Needs the sort first'
    mine.write_text(mine.read_text() + '99\tgood\n')
    monkeypatch.delenv('KILOSORT_FAILS_FOR')
    page.click('start')
    page.until_done()
    assert '99\tgood' in mine.read_text()


def test_an_old_yes_does_not_count_for_ever(finished, monkeypatch, opened):
    """You let a sort be replaced, change your mind, stop, and copy the old one back from the server."""
    monkeypatch.setenv('KILOSORT_TAKES', '30')
    here, there = finished / 'local' / 'test' / 'ProbeB', finished / 'remote' / 'test' / 'ProbeB'
    shutil.rmtree(here / 'kilosort')
    page = opened(finished)
    page.click('start', replace=page.click('start')['question']['replace'])
    page.until(lambda: page.seen()['probes'][1]['part'])
    page.click('stop')
    page.until_done(button='Continue')
    shutil.copytree(there / 'kilosort', here / 'kilosort', dirs_exist_ok=True)
    shutil.copy2(there / 'status' / 'sort.json', here / 'status' / 'sort.json')
    (here / 'kilosort' / 'cluster_group.tsv').write_text('cluster_id\tgroup\n77\tgood\n')
    assert 'question' not in page.click('start')
    page.until_done()
    assert all('77' in (place / 'kilosort' / 'cluster_group.tsv').read_text() for place in (here, there))


def test_a_run_from_another_folder_is_in_the_list(tmp_path, sessions, monkeypatch, opened):
    """Someone has started it in a terminal. It can be watched and stopped, but not changed."""
    monkeypatch.setenv('KILOSORT_TAKES', '30')
    (tmp_path / 'mine').mkdir()
    page = opened(tmp_path / 'mine')
    number = runner.add(str(write_config(tmp_path / 'other', sessions)))
    page.until(lambda: runner.line()[0]['state'] == 'running')
    assert [one['id'] for one in page.ask('sessions')['sessions']] == [f'line:{number}']
    assert page.seen(f'line:{number}')['locked'] and page.seen(f'line:{number}')['go']['do'] == ['stop', 'Stop']
    page.click('stop', f'line:{number}')
    page.until(lambda: page.list() == {})


# ── A slow server ─────────────────────────────────────────────

def test_a_start_waits_for_the_folder_before_it(tmp_path, sessions, monkeypatch, opened):
    """Both are on their way at the same time, and the folder takes longer. Another session does not wait for it."""
    folder, answer, real = tmp_path / 'new', threading.Event(), server.configs.wrong_folder
    for name in ('first', 'second'):
        write_config(folder, sessions, run_name=name).rename(folder / f'{name}.yaml')
    (tmp_path / 'slow').mkdir()
    monkeypatch.setattr(server.configs, 'wrong_folder', lambda path: 'slow' in path and not answer.wait(60) or real(path))
    page = opened(folder)
    clicks = [threading.Thread(target=page.click, args=('set', 'first.yaml'), kwargs={'name': 'remote_output', 'value': str(tmp_path / 'slow')}),
              threading.Thread(target=page.click, args=('start', 'first.yaml'))]
    for click in clicks:
        click.start()
        time.sleep(.3)
    page.click('start', 'second.yaml')
    assert [run['name'] for run in runner.line()] == ['second']
    answer.set()
    for click in clicks:
        click.join()
    assert [run['output'][1] for run in runner.line()][1] == str(tmp_path / 'slow' / 'first')
    page.until_done('first.yaml')


def test_a_server_that_does_not_answer(tmp_path, sessions, monkeypatch, opened):
    """It stops one session, and not the page. What was there before still shows, and a change is never answered with it."""
    folder, answer, real = tmp_path / 'new', threading.Event(), server.look.look
    for name in ('good', 'bad'):
        write_config(folder, sessions, run_name=name).rename(folder / f'{name}.yaml')
    monkeypatch.setattr(server, 'PATIENCE', .3)
    page = opened(folder)
    bad = lambda: json.loads(page.send('GET', '/session?of=bad.yaml')[1])
    page.until(lambda: not bad()['late'])
    server.RUNS.clear()
    monkeypatch.setattr(server.look, 'look', lambda path, line: path.stem == 'bad' and not answer.wait(60) or real(path, line))
    try:
        seen = bad()
        assert seen['late'] and seen['found']['name'] == 'bad'
        page.click('start', 'good.yaml')
        page.until(lambda: page.list()['good'] == '2 2')
    finally:
        answer.set()
    page.until(lambda: not bad()['late'])


def test_nobody_waits_for_ever():
    """An error in the background comes out where it was asked for, and the next question starts anew."""
    reader, answers = server.Reader(), iter([LookupError('gone'), 5])
    def fn():
        if isinstance(found := next(answers), Exception):
            raise found
        return found
    with pytest.raises(LookupError, match='gone'):
        reader.read('a', fn)
    assert reader.read('a', fn) == (5, False)
    with pytest.raises(StopIteration):
        reader.read('a', fn)


def test_what_was_read_before_a_click_does_not_count(monkeypatch):
    monkeypatch.setattr(server, 'PATIENCE', .2)
    reader, go = server.Reader(), threading.Event()
    assert reader.read('a', lambda: go.wait(10) and 'before') == (None, True)
    reader.forget()
    assert reader.read('a', lambda: 'after') == ('after', False)
    go.set()
    time.sleep(.1)
    assert reader.known['a'] == ('after', None)


# ── The server of the page ────────────────────────────────────

def test_it_answers_only_its_own_page(finished, opened):
    """Any website in the same browser can send something to this address."""
    page, before = opened(finished), (finished / 'config.yaml').read_bytes()
    body, kind = json.dumps({'of': 'config.yaml', 'name': 'target_fs', 'value': 5}), 'application/json'
    assert page.send('GET', '/', Host='a-website.com')[0] == 403
    assert page.send('GET', '/sessions', Host='a-website.com')[0] == 403
    assert page.send('POST', '/set', body, Content_Type=kind, Origin='http://a-website.com')[0] == 403
    assert page.send('POST', '/set', body, Content_Type='text/plain')[0] == 403        # the kind that a website can send without asking
    assert page.send('GET', '/../server.py')[0] == page.send('GET', '/server.py')[0] == 404
    assert (finished / 'config.yaml').read_bytes() == before
    assert page.send('POST', '/set', body, Content_Type=kind, Origin=f'http://127.0.0.1:{page.port}')[0] == 200
    assert (finished / 'config.yaml').read_bytes() != before
    for address in ('/session?of=../config.yaml', '/session?of=line:1', '/session?of=new:x'):
        assert 'error' in json.loads(page.send('GET', address)[1])


def test_the_command(finished):
    """A second start does not make a second page."""
    command = [sys.executable, '-c', 'from pipeline.gui import main; main()', str(finished), '--no-browser']
    program = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, cwd=Path(__file__).parents[1])
    try:
        said = ''
        while not (found := re.search(r'127.0.0.1:(\d+)', said)):
            said = program.stdout.readline()
            assert said or program.poll() is None
        for file, kind in (('', 'text/html'), ('page.js', 'text/javascript'), ('draw.js', 'text/javascript'), ('probe.js', 'text/javascript'),
                           ('style.css', 'text/css'), ('archivo.woff2', 'font/woff2'), ('icon.svg', 'image/svg+xml')):
            asked = HTTPConnection('127.0.0.1', int(found[1]), timeout=20)
            asked.request('GET', f'/{file}')
            answer = asked.getresponse()
            assert answer.status == 200 and answer.headers['Content-Type'].startswith(kind) and answer.headers['X-Frame-Options'] == 'DENY'
        again = subprocess.run(command, capture_output=True, text=True, timeout=60, cwd=Path(__file__).parents[1])
        assert f'open already: http://127.0.0.1:{found[1]}' in again.stdout
    finally:
        program.kill()
        program.wait()


def test_a_port_that_is_taken(monkeypatch, tmp_path):
    with socket.create_server(('127.0.0.1', 0)) as taken, socket.create_server(('127.0.0.1', 0)) as free:
        ports = [taken.getsockname()[1], free.getsockname()[1]]
        monkeypatch.setattr(server, 'PORTS', ports)
        free.close()
        assert server.find_port() == (ports[1], False)


def test_a_probe_that_is_in_one_recording_only(tmp_path, sessions, opened):
    """It goes when you leave out this recording, and comes back with it."""
    write_session(tmp_path / 'other', probes=['ProbeA', 'Probe7'])
    write_config(tmp_path / 'new', [sessions[0], str(tmp_path / 'other')])
    page = opened(tmp_path / 'new')
    names = lambda: [one['name'] for one in page.seen()['probes']]
    assert names() == ['ProbeA', 'ProbeB', 'Probe7'] and len(page.ask('probe', of='config.yaml', probe='Probe7')['contacts']) == 8
    page.click('recording', recording=str(tmp_path / 'other'))
    assert names() == ['ProbeA', 'ProbeB']
