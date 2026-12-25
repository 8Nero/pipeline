"""What the page finds out about a run, also if something is missing, damaged or somewhere else."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from conftest import pipe, write_config
from fake_session import write_session
from pipeline.gui import look
from pipeline.status import ONLY_THERE
from pipeline.utils import ADC, STEPS


def seen(folder) -> look.Run:
    return look.look(folder / 'config.yaml', [])

def states(run, probe='ProbeA') -> dict:
    return {step: run.jobs[step, probe].state for step in STEPS}

ALL_DONE = dict.fromkeys(STEPS, 'done')


# ── Where the results are ─────────────────────────────────────

def test_results_that_are_only_on_the_server(finished):
    shutil.rmtree(finished / 'local' / 'test')
    run = seen(finished)
    assert states(run) == ALL_DONE and run.stands == 'done'
    assert (run.jobs['sort', 'ProbeA'].shows, run.jobs['sort', 'ProbeA'].of) == ('2', 'of 4')
    for kind in ('sync', 'sort', 'align'):
        rows = look.strips(run, kind)['rows']
        assert rows.keys() == {'ProbeA', 'ProbeB'} and all(all(row) for row in rows.values())
    assert look.probe(run, 'ProbeA')['units'] == 4
    assert look.moment(run, run.sessions[1].path, 3.0, .3)['lanes'][0][2].endswith('µs')


def test_what_every_step_has_made(finished):
    run, here = seen(finished), finished / 'local' / 'test'
    shows = {probe: [run.jobs[step, probe].shows for step in STEPS if (step, probe) in run.jobs] for probe in run.probes}
    concat = lambda probe: sum(file.stat().st_size for file in (here / probe / 'concat').rglob('*') if file.is_file())
    assert shows['ProbeA'][0].endswith('µs') and shows['ProbeA'][2:] == ['2', '500', '']      # to add up a copy takes longer, so only its panel does it
    assert shows['ProbeA'][1] == look.size(concat('ProbeA') + (here / 'ProbeA' / 'eeg.dat').stat().st_size)
    assert shows[ADC] == ['', look.size(concat(ADC)), '']
    assert [look.size(count) for count in (0, 999, 1023, 8.51 * 1024 ** 3, 218.4 * 1024 ** 3)] == \
        ['0 B', '999 B', '0.999 KB', '8.51 GB', '218 GB']
    assert [look.micro(count) for count in (.2, 28.2, 999.4, 999.6, 1234, 9960, 99.6e3, 359e3, 3.4e6)] == \
        ['0 µs', '28 µs', '999 µs', '1.0 ms', '1.2 ms', '10 ms', '100 ms', '359 ms', '3.4 s']      # less than a sample says nothing


def test_what_a_step_waits_for(finished):
    """A failed step holds up only those that need it, and without a run nothing has its turn."""
    run = seen(finished)
    waits = lambda *steps, probe='ProbeA': [look.waits(run, step, probe) for step in steps]
    for step in ('sort', 'align', 'copy'):
        run.jobs[step, 'ProbeA'].state = ''
    assert waits('align') == [(False, '')]
    early, late = '2020-01-01T00:00:00+00:00', '2100-01-01T00:00:00+00:00'      # the jobs of this run began in between
    run.stands, run.place = 'running', {'state': 'running', 'only': None, 'probes': None, 'since': early}
    run.jobs['sort', 'ProbeA'].state = 'running'
    assert waits('align', 'copy') == [(True, 'sort'), (True, 'align')] and waits('copy', probe='ProbeB') == [(True, '')]
    run.place |= {'only': ['sort'], 'probes': ['ProbeA']}
    assert waits('align') == waits('sort', probe='ProbeB') == [(False, '')]

    run.place |= {'only': None, 'probes': None}
    run.jobs['sort', 'ProbeA'].state = 'failed'
    assert waits('sort', 'align', 'copy') == [(False, ''), (False, 'sort'), (False, 'sort')]
    run.place['since'] = late       # it failed in an earlier run, and this one does it again
    assert waits('sort', 'align', 'copy') == [(True, ''), (True, 'sort'), (True, 'align')]
    run.place['state'] = 'failed'   # this run has ended just now, so that is when it failed
    assert look.has_failed(run, 'sort', 'ProbeA') and waits('align') == [(False, 'sort')]
    run.place |= {'state': 'running', 'only': ['align', 'copy']}        # to go on without that sort
    assert waits('sort', 'align', 'copy') == [(False, ''), (True, ''), (True, 'align')]
    run.stands = 'partly'
    assert waits('sort', 'align', 'copy') == [(False, ''), (False, 'sort'), (False, 'sort')]

    # What needs the sort needs the join too
    run.stands = 'running'
    run.place |= {'only': None, 'since': early}
    run.jobs['join', 'ProbeA'].state, run.jobs['sort', 'ProbeA'].state = 'failed', ''
    assert waits('sort', 'align', 'copy') == [(False, 'join')] * 3


def test_who_has_the_sort(finished):
    """A probe that is finished on the server is left alone. If a part of it is here, a new sort would replace the one there."""
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeA')
    run = seen(finished)
    assert run.stands == 'done' and run.elsewhere == {'ProbeA'} and run.old_sorts == {}
    assert look.disk(run, 'local') is None
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeB' / 'kilosort')
    run = seen(finished)
    assert run.jobs['sort', 'ProbeB'].state == 'removed' and run.elsewhere == {'ProbeA'}
    assert run.old_sorts == {'ProbeB': ONLY_THERE}


def test_what_another_workstation_has_is_not_done_here(finished, sessions):
    """There is no more to do on this computer, although a step of ProbeA is out of date."""
    shutil.rmtree(finished / 'local' / 'test' / 'ProbeA')
    write_config(finished, sessions, target_fs=2500.0)
    run = seen(finished)
    assert run.jobs['join', 'ProbeA'].state == 'out of date' and run.stands == 'partly'
    for name in ('ProbeB', 'OneBox-ADC'):
        shutil.rmtree(finished / 'local' / 'test' / name)
    assert seen(finished).stands == 'done'

    # With other recordings, it is asked about like every other sort
    write_config(finished, sessions[:1])
    run = seen(finished)
    assert run.stands == 'partly' and [*run.old_sorts] == ['ProbeA', 'ProbeB'] and run.only_there == {'ProbeA', 'ProbeB'}


def test_a_file_is_missing_in_a_recording(finished, sessions, tmp_path):
    """So the server is there."""
    raw = shutil.copytree(sessions[0], tmp_path / 'raw' / 'recording_0')
    write_config(finished, [str(raw)])
    next(raw.rglob('*ProbeA/continuous.dat')).unlink()
    assert 'ProbeA/continuous.dat cannot be read' in seen(finished).sessions[0].missing


def test_a_failed_run_in_the_list(finished, sessions):
    line = [{'number': 1, 'state': 'failed', 'why': '', 'since': '2001-01-01 10:00:00+01:00', 'output': [str(finished / 'local' / 'test')]}]
    assert look.glance(finished / 'config.yaml', line).stands == 'done'         # by now
    line[0] |= {'why': 'ProbeB sort: no more disk space', 'since': '2037-01-01 10:00:00+01:00'}
    assert look.glance(finished / 'config.yaml', line).stands == 'failed'       # the files are from the run before
    line[0]['why'] = 'ProbeC sort: no more disk space'
    assert look.glance(finished / 'config.yaml', line).stands == 'done'         # it was deleted
    line[0]['why'] = 'Sessions not found'
    assert look.glance(finished / 'config.yaml', line).stands == 'failed'
    os.utime(finished / 'config.yaml', (2.14e9, 2.14e9))
    assert look.glance(finished / 'config.yaml', line).stands == 'done'         # you have changed the config since then
    line[0]['since'] = '2001-01-01 10:00:00+01:00'
    (finished / 'local' / 'test' / 'ProbeB' / 'status' / 'copy.json').unlink()      # it was refused, so there is no file
    assert look.glance(finished / 'config.yaml', line).stands == 'failed'
    write_config(finished, sessions, probe_filter=['ProbeB'])
    assert look.glance(finished / 'config.yaml', line).stands == 'done'


def test_the_end_of_a_run(finished):
    """The line says so first. Until the jobs are read again, nothing else shows."""
    run = seen(finished)
    run.stands, run.jobs['copy', 'ProbeA'].state = 'running', 'running'
    line = [{'number': 1, 'state': 'done', 'output': [str(run.config['local_output'])]}]
    look.stand(run, line)
    assert run.stands == 'running'
    run.jobs['copy', 'ProbeA'].state = 'done'
    look.stand(run, line)
    assert run.stands == 'done'


def test_the_server_is_away(finished, capsys):
    """The status files on this computer still say what was copied. The rest goes on as usual."""
    (finished / 'remote').rename(finished / 'gone')
    run = seen(finished)
    assert states(run) == ALL_DONE and not run.server
    assert 'cannot be reached' in look.disk(run, 'remote')['why']
    pipe(finished / 'config.yaml', '--status')
    assert 'remote is not there yet, or it cannot be reached. So the copies were not checked' in capsys.readouterr().out


def test_earlier_runs_say_how_long_it_takes(finished, sessions):
    write_config(finished, sessions, run_name='second')
    run = seen(finished)
    assert run.stands == 'ready' and run.minutes > 0
    assert all(run.jobs[step, 'ProbeB'].minutes is not None for step in ('join', 'sort'))


def test_the_disk(finished, sessions, tmp_path):
    raw = sum(file.stat().st_size for path in sessions for file in Path(path).rglob('continuous.dat'))
    assert look.disk(seen(finished), 'local') is None           # all is there
    write_config(finished, sessions, run_name='second')
    need = sum(size for _, size in look.disk(seen(finished), 'local')['parts'])
    assert raw < need < 1.1 * raw           # the joined files, a little for the EEG and the sorts
    write_config(finished, sessions, run_name='second', copy_joined=False)
    assert sum(size for _, size in look.disk(seen(finished), 'remote')['parts']) < need


# ── Recordings ────────────────────────────────────────────────

def test_two_sessions_with_the_same_name(tmp_path):
    for day, seconds in (('monday', 6.0), ('tuesday', 9.0)):
        write_session(tmp_path / day / 'sleep', probes=['ProbeA'], seconds=seconds)
    paths = [str(tmp_path / day / 'sleep') for day in ('monday', 'tuesday')]
    assert pipe(write_config(tmp_path, paths), '--only', 'sync') == 0
    run = seen(tmp_path)
    assert [session.name for session in run.sessions] == ['monday/sleep', 'tuesday/sleep']
    first, second = look.strips(run, 'sync')['rows']['ProbeA']
    assert first['line'] != second['line']
    assert [look.moment(run, path, 3.0, .3)['lanes'][0][2][-2:] for path in paths] == ['µs', 'µs']

    write_config(tmp_path, paths[1:])           # and now one of them is left out
    assert look.place_of(seen(tmp_path), ['sleep', 'sleep']) == [0]


def test_a_session_that_cannot_be_read(tmp_path, sessions):
    """One is not there, one was stopped in between, and in one a probe was deleted."""
    write_session(tmp_path / 'stopped')
    node = tmp_path / 'stopped' / 'Record Node 101'
    shutil.copytree(node / 'experiment1', node / 'experiment2')
    write_config(tmp_path, [sessions[0], '/not/here', str(tmp_path / 'stopped')])
    run = seen(tmp_path)
    assert run.sessions[0].missing == '' and run.sessions[1].missing == look.GONE
    assert 'more than one experiment' in run.sessions[2].missing
    assert 'more than one experiment' in look.moment(run, str(tmp_path / 'stopped'), 1.0, .3)['why']

    write_session(tmp_path / 'less')
    shutil.rmtree(next((tmp_path / 'less').rglob('continuous/OneBox-100.ProbeB')))
    write_config(tmp_path, [str(tmp_path / 'less')])
    run = seen(tmp_path)
    assert run.probes == ['ProbeA', ADC] and not run.sessions[0].missing
    assert run.stands == 'ready'


def test_a_recording_without_the_adc(tmp_path):
    write_session(tmp_path / 'raw')
    shutil.rmtree(next((tmp_path / 'raw').rglob(f'continuous/OneBox-100.{ADC}')))
    write_config(tmp_path, [str(tmp_path / 'raw')])
    run = seen(tmp_path)
    for what in (look.inputs(run, run.sessions[0].path, 1.0), look.moment(run, run.sessions[0].path, 1.0, .3)):
        assert what == {'why': 'The ADC is not in this recording.'}


def test_which_recordings_are_new(sessions):
    """A path can be written in more than one way."""
    known = {sessions[0].replace('recording_0', '/recording_0')}
    found = look.new_recordings([str(Path(sessions[0]).parent)], known)
    assert [session.path for _, day in found for session in day] == sessions[1:]


# ── What is wrong ─────────────────────────────────────────────

@pytest.mark.parametrize('file, step, state, shows', [
    ('sync_map.npy', 'sync', 'done', 'unreadable'), ('adc_spike_times.npy', 'align', 'out of date', 'unreadable'),
    ('kilosort/spike_clusters.npy', 'sort', 'done', 'unreadable'), ('kilosort/cluster_KSLabel.tsv', 'sort', 'done', 'unreadable'),
    ('status/sort.json', 'copy', 'done', ''),
])
def test_one_damaged_file_does_not_hide_the_rest(finished, file, step, state, shows):
    damaged = finished / 'local' / 'test' / 'ProbeA' / file
    for content in (b'\xff\xfe\n\xff\t\xff\n', b''):
        damaged.write_bytes(content)
        run = seen(finished)
        assert run.jobs[step, 'ProbeA'].state in (state, 'out of date')
        assert run.jobs[step, 'ProbeA'].shows == shows or not content
        assert run.jobs[step, 'ProbeA'].wrong == (run.jobs[step, 'ProbeA'].shows == 'unreadable') == any('cannot be read' in why for *_, why in run.problems)
        assert states(run, 'ProbeB') == ALL_DONE
        for ask in ('sync', 'sort', 'align'):
            assert 'ProbeB' in look.strips(run, ask)['rows']


def test_a_sync_that_cannot_be_right(finished, monkeypatch):
    file = finished / 'local' / 'test' / 'ProbeA' / 'sync_map.npy'
    good = np.load(file)

    def problem(sync_map):
        np.save(file, sync_map)
        run = seen(finished)
        assert run.jobs['sync', 'ProbeA'].wrong and [what[:2] for what in run.problems] == [('sync', 'ProbeA')]
        assert not run.jobs['sync', 'ProbeB'].wrong
        return run.problems[0][2]
    lost = good.copy()
    lost[20:, 0] = np.r_[good[21:, 0], good[-1, 0] + .3]
    assert 'some must be missing' in problem(lost)
    monkeypatch.setattr(look, 'SILENT', 2)
    early = (good[:, 1] < good[-1, 1] - 3)
    np.save(file, good[early])      # it stopped, so there is nothing wrong with its pulses
    assert not seen(finished).problems and look.sync(seen(finished))['notes'] == ['ProbeA stops 3 s before the ADC in 1.']      # the short name of the page
    early[-2:] = True               # it went on, and the last sample of it and of the ADC are no pulses
    assert 'pulses of a recording stop 3 s before those of the ADC' in problem(good[early])

    monkeypatch.setattr(look, 'QUIET', 2)
    adc = finished / 'local' / 'test' / ADC / 'sync_map.npy'        # its cable is loose, so the map of every probe ends there
    whole = np.load(adc)
    np.save(adc, whole[whole[:, 1] < whole[-1, 1] - 3])
    np.save(file, good[early])
    assert [what[1] for what in seen(finished).problems][0] == 'ProbeA' and 'before it ends' in seen(finished).problems[0][2]

    np.save(adc, whole)
    good[-1] += 5       # the ADC stopped first, which is no fault either
    np.save(file, good)
    assert not seen(finished).problems


# ── What it reads from the status files ───────────────────────

def test_a_damaged_status_file(finished):
    file = finished / 'local' / 'test' / 'ProbeA' / 'status' / 'join.json'
    file.write_text('{"state": "do', encoding='utf-8')
    assert states(seen(finished))['join'] == 'done'
    record = json.loads((file.parent / 'sync.json').read_text(encoding='utf-8'))
    assert record['recordings'] == [['recording_0', 240000], ['recording_1', 240000]]
